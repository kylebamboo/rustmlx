//! The 16-bit KV store (docs/FP_CONTRACT_KV_DTYPE.md): under f32 activations, keys and values
//! are rounded to bf16 (the default of an unquantised cache) or f16 when written into the cache
//! ([`KvCacheConfig::store_dtype`]; `Some(F32)` opts back into the f32 cache) and widened exactly
//! wherever attention reads them. Attention ops accept such K and V with
//! f32 queries: each is defined as the f32 op over `k.astype(F32)`, `v.astype(F32)`, and its
//! kernels read the 16-bit rows in place (pipeline names from [`kernel_dt`]).

use super::{KvCache, KvCacheConfig, KvQuant};
use crate::array::{Array, invalid};
use crate::{Dtype, Result};

/// Parse a KV storage dtype as the `generate` CLI takes it (`--kv-dtype`): `bf16` or `f16` (or
/// `fp16`, `half`; a 16-bit store, f32 activations only), `f32` (or `fp32`: the f32 cache of an
/// f32-activation model), or `default` (or `none`: bf16 for an unquantised cache under f32
/// activations, else the activation dtype; [`KvCacheConfig::store_dt`]).
pub fn parse_kv_dtype(s: &str) -> Result<Option<Dtype>> {
    match s {
        "default" | "none" => Ok(None),
        "f16" | "fp16" | "half" => Ok(Some(Dtype::F16)),
        "bf16" => Ok(Some(Dtype::BF16)),
        "f32" | "fp32" => Ok(Some(Dtype::F32)),
        _ => Err(invalid(format!("KV dtype {s:?}: expected bf16, f16, f32 or default"))),
    }
}

/// The K/V store of an unquantised cache under f32 activations when `store_dtype` is `None`
/// (docs/FP_CONTRACT_KV_DTYPE.md: half the f32 cache's bytes; `Some(F32)` opts out).
pub const DEFAULT_F32_STORE: Dtype = Dtype::BF16;

/// Parse a KV quantisation as the `generate` CLI takes it (`--kv-quant`): `none` (unquantised:
/// rows in the store dtype, [`KvCacheConfig::store_dt`]), `q8`, or `q4` (an experiment). Dtype
/// names are refused here: the store dtype is `--kv-dtype` ([`parse_kv_dtype`]: bf16, f16, f32).
pub fn parse_kv_quant(s: &str) -> Result<Option<KvQuant>> {
    match s {
        "none" => Ok(None),
        "q8" => Ok(Some(KvQuant::Q8)),
        "q4" => Ok(Some(KvQuant::Q4)),
        "bf16" | "f16" | "fp16" | "half" | "f32" | "fp32" | "float" => Err(invalid(format!(
            "KV storage {s:?}: not a quantisation; use \"none\" (unquantised; or q8, or the q4 experiment), and choose the store dtype with --kv-dtype (bf16, the default under f32 activations; f16; f32, the activation dtype of f32-activation models)"
        ))),
        _ => Err(invalid(format!("KV storage {s:?}: expected none or q8 (or the q4 experiment)"))),
    }
}

/// Whether attention with `dt` activations reads K and V stored in `kv`: the activation dtype
/// itself, or a 16-bit store under f32 activations.
pub(crate) fn kv_dtype_ok(dt: Dtype, kv: Dtype) -> bool {
    kv == dt || (dt == Dtype::F32 && matches!(kv, Dtype::F16 | Dtype::BF16))
}

/// An attention op's K or V operand `a` next to `q` and `k`: rank 4, q's device, a dtype
/// [`kv_dtype_ok`] for q's, and k's dtype (K and V share one store dtype).
pub(crate) fn operand_ok(q: &Array, k: &Array, a: &Array) -> bool {
    a.ndim() == 4 && a.device() == q.device() && a.dtype() == k.dtype() && kv_dtype_ok(q.dtype(), a.dtype())
}

/// The dtype part of an attention pipeline name for activations `dt` over K and V in `kv`:
/// `dt`'s name, or `f32_kv{f16,bf16}` for a 16-bit store (the mixed instantiations; the
/// kernel choice is otherwise the activation dtype's rule).
pub(crate) fn kernel_dt(dt: Dtype, kv: Dtype) -> String {
    if kv == dt { dt.name().to_string() } else { format!("{}_kv{}", dt.name(), kv.name()) }
}

/// `rows` (a gathered key range of the store) as `dt` values: the exact widening of a 16-bit
/// store (a cast), else the rows themselves, contiguous.
pub(crate) fn widened(rows: &Array, dt: Dtype) -> Result<Array> {
    if rows.dtype() == dt { rows.try_contiguous() } else { rows.try_astype(dt) }
}

impl KvCacheConfig {
    /// The dtype of a stored K or V value under `act` activations (unquantised cache).
    /// `store_dtype` if set; else [`DEFAULT_F32_STORE`] (bf16) for an unquantised cache under
    /// f32 activations; else the activation dtype (16-bit models, and a quantised cache, whose
    /// packed rows are its representation).
    pub fn store_dt(&self, act: Dtype) -> Dtype {
        match self.store_dtype {
            Some(dt) => dt,
            None if self.quant.is_none() && act == Dtype::F32 => DEFAULT_F32_STORE,
            None => act,
        }
    }

    /// The storage dtype on its own (`validate`): a float dtype.
    pub(crate) fn check_store_dtype(&self) -> Result<()> {
        match self.store_dtype {
            Some(dt) if !dt.is_float() => Err(invalid(format!("KV store dtype {dt:?}: expected bf16, f16 or f32"))),
            _ => Ok(()),
        }
    }

    /// The storage dtype against the model's activation dtype `act` (at cache creation): `None`
    /// ([`KvCacheConfig::store_dt`]: bf16 for an unquantised cache under f32 activations), the
    /// activation dtype itself (with or without quantisation), or f16/bf16 under f32
    /// activations, a 16-bit store, which is never combined with a quantised cache (both define
    /// the stored row; FP_CONTRACT_KV_DTYPE.md, "Rule: exclusive with quantised storage").
    pub fn check_activation(&self, act: Dtype) -> Result<()> {
        match (self.store_dtype, self.quant) {
            (Some(Dtype::F32), _) if act != Dtype::F32 => Err(invalid(format!(
                "KV store dtype F32 under {act:?} activations: an f32 store needs f32 activations (the embedding's dtype; f32 for a quantised GGUF embedding); this model's cache stores {act:?}"
            ))),
            (Some(dt), _) if !kv_dtype_ok(act, dt) => Err(invalid(format!(
                "KV store dtype {dt:?} under {act:?} activations: a {dt:?} store needs f32 activations (the embedding's dtype; f32 for a quantised GGUF embedding) or {dt:?} ones; this model's cache stores {act:?}"
            ))),
            (Some(dt), Some(q)) if dt != act => Err(invalid(format!(
                "KV store dtype {dt:?} with a quantised cache ({q:?}): both define how a cached row is stored, so they are mutually exclusive; use one"
            ))),
            _ => Ok(()),
        }
    }
}

impl crate::nn::LlamaModel {
    /// The activation dtype: the embedding's dtype (f32 for a GGUF model whose embedding is
    /// quantised, F16/BF16 for an F16/BF16 embedding; the weights' or scales' dtype for
    /// safetensors). With `KvCacheConfig { store_dtype: Some(m.activation_dtype()),
    /// ..Default::default() }` and `AttnImpl::Exact`, a cached forward's rows equal the
    /// cacheless [`crate::nn::LlamaModel::hidden_states`] path bit for bit.
    pub fn activation_dtype(&self) -> Dtype {
        // Nemotron-H computes its mixers and routing in f32: its residual stream is f32 whatever the file's dtype
        if self.f32_residual || self.nemotron_h.is_some() { Dtype::F32 } else { crate::linear::activation_dtype(self.embed.linear()) }
    }
}

impl KvCache {
    /// An empty cache for model `m` in mode `config` (`LlamaModel::new_cache_with`): the mode
    /// validated against the model's head dim and activation dtype.
    pub(crate) fn for_model(m: &crate::nn::LlamaModel, config: KvCacheConfig) -> Result<KvCache> {
        if m.qwen4.is_some() && (config.window.is_some() || config.quant.is_some()) {
            return Err(crate::Error::Unsupported(
                "Qwen4 lightning-indexer sparse attention (QSA) does not support sliding-window or quantised KV cache modes".into(),
            ));
        }
        if m.llama4.as_ref().is_some_and(|l4| l4.config.attn_chunk_size > 0) && (config.window.is_some() || config.quant.is_some()) {
            return Err(crate::Error::Unsupported(
                "Llama 4 chunked iRoPE does not support sliding-window or quantised KV cache modes".into(),
            ));
        }
        if m.inkling2.is_some() && (config.window.is_some() || config.quant.is_some()) {
            return Err(crate::Error::Unsupported(
                "Inkling 2 hybrid local/global relative attention does not support external sliding-window or quantised KV cache modes".into(),
            ));
        }
        if m.muse.as_ref().is_some_and(|mu| mu.config.sliding_window > 0 && mu.config.is_swa.iter().any(|&s| s))
            && (config.window.is_some() || config.quant.is_some())
        {
            return Err(crate::Error::Unsupported(
                "Muse-Glimmer per-layer sliding-window attention does not support --kv-window or --kv-quant cache overrides".into(),
            ));
        }
        if m.gemma4.is_some() && (config.window.is_some() || config.quant.is_some()) {
            return Err(crate::Error::Unsupported(
                "Gemma 4 heterogeneous SWA / global-512 attention does not support --kv-window or --kv-quant cache overrides".into(),
            ));
        }
        if let Some(why) = m.swa_cache_unsupported(&config) {
            return Err(crate::Error::Unsupported(why));
        }
        config.validate(m.config.head_dim)?;
        config.check_activation(m.activation_dtype())?;
        Ok(KvCache::new(m.cache_layers(), config))
    }

    /// A call's new K or V rows as the cache stores them: rounded to a 16-bit store dtype
    /// (`astype`, the contract's RNE; the bf16 default under f32 activations), or unchanged (no
    /// node) when the store dtype is the activation dtype.
    pub(crate) fn store_rows(&self, x: &Array) -> Result<Array> {
        x.try_astype(self.config().store_dt(x.dtype()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kvcache::KvQuant;

    #[test]
    fn parse_and_names() {
        assert_eq!(parse_kv_dtype("bf16").unwrap(), Some(Dtype::BF16));
        assert_eq!(parse_kv_dtype("f16").unwrap(), Some(Dtype::F16));
        assert_eq!(parse_kv_dtype("none").unwrap(), None);
        assert_eq!((parse_kv_dtype("fp16").unwrap(), parse_kv_dtype("half").unwrap()), (Some(Dtype::F16), Some(Dtype::F16)));
        assert_eq!((parse_kv_dtype("f32").unwrap(), parse_kv_dtype("default").unwrap()), (Some(Dtype::F32), None));
        assert!(parse_kv_dtype("q8").is_err() && parse_kv_dtype("f64").is_err());
        // the default: bf16 for an unquantised f32-activation cache; Some(F32) opts out; a
        // quantised cache and 16-bit models keep the activation dtype
        let d = KvCacheConfig::default();
        assert_eq!((d.store_dt(Dtype::F32), d.store_dt(Dtype::BF16), d.store_dt(Dtype::F16)), (Dtype::BF16, Dtype::BF16, Dtype::F16));
        assert_eq!(KvCacheConfig { store_dtype: Some(Dtype::F32), ..d }.store_dt(Dtype::F32), Dtype::F32);
        assert_eq!(KvCacheConfig { quant: Some(KvQuant::Q8), ..d }.store_dt(Dtype::F32), Dtype::F32);
        assert_eq!(kernel_dt(Dtype::F32, Dtype::F32), "f32");
        assert_eq!(kernel_dt(Dtype::BF16, Dtype::BF16), "bf16");
        assert_eq!(kernel_dt(Dtype::F32, Dtype::BF16), "f32_kvbf16");
        assert_eq!(kernel_dt(Dtype::F32, Dtype::F16), "f32_kvf16");
        assert!(kv_dtype_ok(Dtype::F32, Dtype::F16) && kv_dtype_ok(Dtype::BF16, Dtype::BF16));
        assert!(!kv_dtype_ok(Dtype::BF16, Dtype::F16) && !kv_dtype_ok(Dtype::F16, Dtype::F32) && !kv_dtype_ok(Dtype::F32, Dtype::U32));
    }

    /// The user's rule: an explicit 16-bit store is mutually exclusive with every quantised
    /// cache (Q8, and the Q4 experiment), refused at cache creation with the reason; a store
    /// dtype equal to the activation dtype combines with quantisation (whose packed rows are
    /// the representation); a 16-bit store needs f32 activations or its own.
    #[test]
    fn refusals() {
        for dt in [Dtype::F16, Dtype::BF16] {
            for q in [KvQuant::Q8, KvQuant::Q4] {
                for window in [None, Some(64)] {
                    let cfg = KvCacheConfig { store_dtype: Some(dt), quant: Some(q), window, ..Default::default() };
                    cfg.validate(128).unwrap();
                    let e = cfg.check_activation(Dtype::F32).unwrap_err().to_string();
                    assert!(e.contains("mutually exclusive"), "{e}");
                    cfg.check_activation(dt).unwrap(); // the activation dtype: the default mode
                }
            }
            let ok = KvCacheConfig { store_dtype: Some(dt), ..Default::default() };
            ok.validate(128).unwrap();
            ok.check_activation(Dtype::F32).unwrap();
            for act in [Dtype::F16, Dtype::BF16] {
                let r = ok.check_activation(act);
                assert_eq!(r.is_ok(), act == dt, "{dt:?} under {act:?}");
            }
            assert!(KvCacheConfig { store_dtype: Some(Dtype::F32), ..Default::default() }.check_activation(dt).is_err());
        }
        let u = KvCacheConfig { store_dtype: Some(Dtype::U32), ..Default::default() };
        assert!(u.validate(128).is_err());
        KvCacheConfig::default().validate(128).unwrap();
    }
}
