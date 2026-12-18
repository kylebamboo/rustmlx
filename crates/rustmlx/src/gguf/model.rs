//! Model configuration and loading: `Arch`, `RopeScaling`, `ModelConfig`, `Gguf::model_config`
//! and `Gguf::load_model`, and the Hugging Face names and Q/K row unpermutation.

use super::names::{layer_part, unpermute_raw_rows};
pub use super::names::{hf_name, hf_name_for, unpermute_rows};
use super::{Gguf, SUPPORTED_QUANT, Value};
use crate::nn::{Config, LlamaModel, Weights};
use crate::{Array, Dtype, Error, Result};
use std::collections::HashMap;

// ---- model configuration -------------------------------------------------------------

/// Architectures [`Gguf::load_model`] maps onto [`LlamaModel`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Arch {
    Llama,
    Qwen2,
    Qwen3,
    Qwen3Moe,
    Qwen2Moe,
    Qwen35,
    Qwen35Moe,
    Qwen4Exp,
    Llama4,
    Inkling2,
    Inkling2Loop,
    MuseGlimmer,
    Gemma4,
    Phi3,
    DeepSeek2,
    Glm5Next,
}

/// llama.cpp's `general.architecture` names, in [`Arch`] order (each has a partial-RoPE factor
/// in `rope::DEFAULT_PARTIAL_FACTORS`).
const ARCH_NAMES: [(&str, Arch); 22] = [
    ("llama", Arch::Llama),
    ("mistral3", Arch::Llama),
    ("ministral3", Arch::Llama),
    ("qwen2", Arch::Qwen2),
    ("qwen3", Arch::Qwen3),
    ("qwen3moe", Arch::Qwen3Moe),
    ("qwen2moe", Arch::Qwen2Moe),
    ("qwen35", Arch::Qwen35),
    ("qwen35moe", Arch::Qwen35Moe),
    ("qwen4exp", Arch::Qwen4Exp),
    ("llama4", Arch::Llama4),
    ("inkling2", Arch::Inkling2),
    ("inkling2_loop", Arch::Inkling2Loop),
    ("muse-glimmer", Arch::MuseGlimmer),
    ("gemma4", Arch::Gemma4),
    ("phi3", Arch::Phi3),
    ("deepseek2", Arch::DeepSeek2),
    ("kimi_k2", Arch::DeepSeek2),
    ("glm_moe_dsa", Arch::DeepSeek2),
    ("glm4_moe_lite", Arch::DeepSeek2),
    ("glm5next", Arch::Glm5Next),
    ("glm5-next", Arch::Glm5Next),
];

impl Arch {
    fn from_name(name: &str) -> Option<Arch> {
        ARCH_NAMES.iter().find(|(n, _)| *n == name).map(|&(_, a)| a)
    }

    /// Single canonical supported-architecture check for GGUF `general.architecture` tags.
    pub fn check_supported(name: &str) -> Result<Arch> {
        if let Some(arch) = Self::from_name(name) {
            return Ok(arch);
        }
        let supported = ARCH_NAMES.iter().map(|(n, _)| *n).collect::<Vec<_>>().join(", ");
        let hint = if name == "qwen4" { "; expected llama.cpp's \"qwen4exp\" tag" } else { "" };
        Err(Error::Unsupported(format!(
            "unsupported GGUF architecture {name:?}{hint} (supported: {supported})"
        )))
    }

    /// Whether the architecture has sparse MoE layers.
    pub fn is_moe(self) -> bool {
        matches!(self, Arch::Qwen3Moe | Arch::Qwen2Moe | Arch::Qwen35Moe | Arch::Qwen4Exp | Arch::Llama4 | Arch::Inkling2 | Arch::Inkling2Loop | Arch::DeepSeek2 | Arch::Glm5Next)
    }

    /// Whether the architecture is `inkling2` or `inkling2_loop`.
    pub fn is_inkling2(self) -> bool {
        matches!(self, Arch::Inkling2 | Arch::Inkling2Loop)
    }

    /// Whether the architecture has Qwen3.5/Qwen4 Gated DeltaNet + gated partial-RoPE attention layers.
    pub fn is_hybrid(self) -> bool {
        matches!(self, Arch::Qwen35 | Arch::Qwen35Moe | Arch::Qwen4Exp)
    }
}

/// RoPE scaling metadata, recorded as found (`{arch}.rope.scaling.*`, the older
/// `{arch}.rope.scale_linear`, and a `rope_freqs.weight` tensor, which is how llama.cpp's
/// converter stores Llama-3.1 frequency factors).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RopeScaling {
    pub kind: Option<String>,
    pub factor: Option<f64>,
    pub original_context_length: Option<u64>,
    pub attn_factor: Option<f64>,
    pub yarn_beta_fast: Option<f64>,
    pub yarn_beta_slow: Option<f64>,
    pub yarn_log_mul: Option<f64>,
    pub finetuned: Option<bool>,
    pub scale_linear: Option<f64>,
    /// A `rope_freqs.weight` tensor exists.
    pub freq_factors: bool,
}

impl RopeScaling {
    /// Whether the scaling leaves plain RoPE unchanged.
    pub fn is_identity(&self) -> bool {
        let kind_ok = match self.kind.as_deref() {
            None | Some("none") => true,
            Some("linear") => self.factor.is_none_or(|f| f == 1.0),
            Some(_) => false,
        };
        kind_ok && self.scale_linear.is_none_or(|s| s == 1.0) && !self.freq_factors
    }
}

/// Hyper-parameters of a GGUF model.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelConfig {
    pub arch: Arch,
    /// The decoder configuration ([`Config::quantization`] is always `None`; tied
    /// embeddings = no `output.weight` tensor).
    pub config: Config,
    /// `{arch}.context_length` (training context), if present.
    pub context_length: Option<u64>,
    pub rope_scaling: RopeScaling,
    /// Multi-token-prediction blocks stored after the decoder (`{arch}.nextn_predict_layers`):
    /// not loaded.
    pub mtp_layers: usize,
    /// Qwen4 (`qwen4exp`) hyper-connection, QSA indexer, and PLE hyper-parameters.
    pub qwen4: Option<crate::qwen4::Qwen4Config>,
    /// Llama 4 (`llama4`) iRoPE and attention temperature hyper-parameters.
    pub llama4: Option<crate::llama4::Llama4Config>,
    /// Inkling 2 (`inkling2` / `inkling2_loop`) relative-attention, shortconv, and loop schedule.
    pub inkling2: Option<crate::inkling2::Inkling2Config>,
    /// Muse-Glimmer (`muse-glimmer`) 3:1 SWA + RoPE/NoPE schedule and logit scaling / softcap.
    pub muse: Option<crate::muse::MuseConfig>,
    /// Gemma 4 (`gemma4`) 5:1 SWA / global `k_eq_v` attention and optional parallel MoE config.
    pub gemma4: Option<crate::gemma4::Gemma4Config>,
    /// DeepSeek-V2 / V3 / R1 & Kimi K2 (`deepseek2` / `kimi_k2`) native MLA config.
    pub deepseek2: Option<crate::deepseek2::DeepSeek2Config>,
    /// GLM-5.3 / `Glm5Next` (`glm5next` / `glm5-next`) hybrid 3:1 KDA + DSA + 4-stream mHC config.
    pub glm5: Option<crate::glm5::Glm5Config>,
}

/// Opt-in loading mode for [`Gguf::load_model_with`] (`docs/FP_CONTRACT_GGUF_F32_RESIDUAL.md`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct GgufLoadOptions {
    /// Run an `F32` residual stream while keeping 2-D and 3-D `F16`/`BF16` projection and expert
    /// weights in their native file dtype (`--f32-residual`).
    pub f32_residual: bool,
}

pub(super) fn md_err(m: impl std::fmt::Display) -> Error {
    Error::Format(format!("GGUF metadata: {m}"))
}

impl Gguf {
    pub(super) fn usize_key(&self, key: &str) -> Result<Option<usize>> {
        match self.get(key) {
            None => Ok(None),
            Some(v) => v.as_u64().and_then(|x| usize::try_from(x).ok()).map(Some).ok_or_else(|| {
                if v.as_array().is_some() {
                    Error::Unsupported(format!("GGUF metadata: {key} is an array (per-layer values are not supported)"))
                } else {
                    md_err(format!("{key} must be a non-negative integer, got {}", v.type_name()))
                }
            }),
        }
    }

    pub(super) fn f64_key(&self, key: &str) -> Result<Option<f64>> {
        match self.get(key) {
            None => Ok(None),
            Some(v) => v.as_f64().map(Some).ok_or_else(|| md_err(format!("{key} must be a float, got {}", v.type_name()))),
        }
    }

    /// The model hyper-parameters (`general.architecture` one of [`Arch`]'s: `llama`, `llama4`,
    /// `qwen2`, `qwen3`, `qwen3moe`, `qwen2moe`, `qwen35`, `qwen35moe`, `qwen4exp`). Missing keys follow llama.cpp's defaults where it has one (RoPE base
    /// 10000, KV heads = heads, head dim = hidden / heads); scaling is recorded, not
    /// judged (see [`Gguf::load_model`]).
    /// Validate `general.architecture` against [`Arch`]'s contracted set before loading tokenizer or weights.
    pub fn check_arch(&self) -> Result<Arch> {
        let name = self.get("general.architecture").and_then(Value::as_str).ok_or_else(|| md_err("missing general.architecture"))?;
        Arch::check_supported(name)
    }

    pub fn model_config(&self) -> Result<ModelConfig> {
        let name = self.get("general.architecture").and_then(Value::as_str).ok_or_else(|| md_err("missing general.architecture"))?;
        let arch = Arch::check_supported(name)?;
        let k = |s: &str| format!("{name}.{s}");
        let need = |s: &str| self.usize_key(&k(s))?.ok_or_else(|| md_err(format!("missing {}", k(s))));
        let hidden_size = need("embedding_length")?;
        let mtp_layers = self.usize_key(&k("nextn_predict_layers"))?.unwrap_or(0);
        let num_layers = need("block_count")?.checked_sub(mtp_layers).filter(|&l| l > 0).ok_or_else(|| md_err("block_count must exceed nextn_predict_layers"))?;
        let num_heads = if arch.is_inkling2() {
            self.uniform_usize_key(&k("attention.head_count"), Some(num_layers))?
                .ok_or_else(|| md_err(format!("missing {}", k("attention.head_count"))))?
        } else {
            need("attention.head_count")?
        };
        if num_heads == 0 || hidden_size == 0 {
            return Err(md_err("embedding_length and attention.head_count must be positive"));
        }
        let g4_kv_heads = if arch == Arch::Gemma4 {
            Some(self.gemma4_kv_heads(name, num_layers, num_heads)?)
        } else {
            None
        };
        let num_kv_heads = if let Some(ref kv_list) = g4_kv_heads {
            kv_list[0]
        } else if arch.is_inkling2() {
            self.uniform_usize_key(&k("attention.head_count_kv"), Some(num_layers))?.unwrap_or(num_heads)
        } else {
            self.usize_key(&k("attention.head_count_kv"))?.unwrap_or(num_heads)
        };
        if num_kv_heads == 0 || !num_heads.is_multiple_of(num_kv_heads) {
            return Err(md_err(format!("attention.head_count_kv {num_kv_heads} must be positive and divide head_count {num_heads}")));
        }
        let head_dim = match self.usize_key(&k("attention.key_length"))? {
            Some(0) => return Err(md_err("attention.key_length must be positive")),
            Some(d) => d,
            None if hidden_size.is_multiple_of(num_heads) => hidden_size / num_heads,
            None => return Err(md_err(format!("no attention.key_length and embedding_length {hidden_size} is not a multiple of head_count {num_heads}"))),
        };
        if !matches!(arch, Arch::DeepSeek2 | Arch::Glm5Next)
            && let Some(vl) = self.usize_key(&k("attention.value_length"))?
            && vl != head_dim
        {
            return Err(Error::Unsupported(format!("value head size {vl} != key head size {head_dim}")));
        }
        let rotary = self.usize_key(&k("rope.dimension_count"))?;
        if !matches!(arch, Arch::DeepSeek2 | Arch::Glm5Next)
            && let Some(rd) = rotary
            && rd != head_dim
            && !arch.is_hybrid()
            && !(arch.is_inkling2() && rd == 0)
        {
            return Err(Error::Unsupported(format!("partial RoPE ({rd} of {head_dim} dimensions)")));
        }
        if !arch.is_moe() && !matches!(arch, Arch::Llama | Arch::Gemma4) && self.usize_key(&k("expert_count"))?.is_some_and(|e| e > 0) {
            return Err(Error::Unsupported(format!("mixture-of-experts layers in a {name:?} GGUF file")));
        }
        let ff = self.usize_key(&k("feed_forward_length"))?;
        let moe = if matches!(arch, Arch::Llama | Arch::Qwen4Exp | Arch::Glm5Next) {
            if self.usize_key(&k("expert_count"))?.is_some_and(|e| e > 0) {
                Some(self.moe_config(arch, name, num_layers, ff)?)
            } else {
                None
            }
        } else if arch.is_moe() {
            Some(self.moe_config(arch, name, num_layers, ff)?)
        } else {
            None
        };
        let hybrid = if arch.is_hybrid() { Some(self.hybrid_config(name, num_layers, head_dim, rotary)?) } else { None };
        let qwen4 = match (arch, &hybrid) {
            (Arch::Qwen4Exp, Some(hy)) => Some(self.qwen4_config(name, hidden_size, num_layers, hy.rotary_dim, &hy.layer_types)?),
            _ => None,
        };
        let llama4 = if arch == Arch::Llama4 {
            let swa = self.usize_key(&k("attention.sliding_window"))?;
            let (no_rope_layer_step, attn_chunk_size) = match swa {
                Some(0) => (0, 0),
                Some(w) => (4, w),
                None => (4, 8192),
            };
            let ne = moe.as_ref().map_or(0, |m| m.num_experts);
            Some(crate::llama4::Llama4Config {
                no_rope_layer_step,
                attn_chunk_size,
                use_qk_norm: ne != 128,
                attn_temp_floor_scale: self.usize_key(&k("attention.temperature_floor_scale"))?.unwrap_or(8192),
                attn_temp_scale: self.f64_key(&k("attention.temperature_scale"))?.map_or(0.1, |x| x as f32),
            })
        } else {
            None
        };
        let vocab_size = match self.usize_key(&k("vocab_size"))? {
            Some(v) => v,
            None => match self.get("tokenizer.ggml.tokens").and_then(Value::as_array) {
                Some(t) => t.len(),
                None => self.info("token_embd.weight").and_then(|t| t.dims.get(1).copied()).ok_or_else(|| md_err("cannot tell the vocabulary size"))?,
            },
        };
        let inkling2 = if arch.is_inkling2() {
            Some(self.inkling2_config(arch, name, hidden_size, num_layers, num_heads, num_kv_heads, head_dim, vocab_size)?)
        } else {
            None
        };
        let eps = self.f64_key(&k("attention.layer_norm_rms_epsilon"))?.ok_or_else(|| md_err(format!("missing {}", k("attention.layer_norm_rms_epsilon"))))?;
        let rope_theta = self.f64_key(&k("rope.freq_base"))?.unwrap_or(10000.0);
        let muse = if arch == Arch::MuseGlimmer {
            Some(self.muse_config(name, num_layers, rope_theta)?)
        } else {
            None
        };
        let gemma4 = match (arch, g4_kv_heads) {
            (Arch::Gemma4, Some(kv_list)) => Some(self.gemma4_config(name, num_layers, num_heads, head_dim, kv_list, rope_theta)?),
            _ => None,
        };
        let rope_scaling = RopeScaling {
            kind: match self.get(&k("rope.scaling.type")) {
                None => None,
                Some(v) => Some(v.as_str().ok_or_else(|| md_err("rope.scaling.type must be a string"))?.to_string()),
            },
            factor: self.f64_key(&k("rope.scaling.factor"))?,
            original_context_length: self.usize_key(&k("rope.scaling.original_context_length"))?.map(|x| x as u64),
            attn_factor: self.f64_key(&k("rope.scaling.attn_factor"))?,
            yarn_beta_fast: self.f64_key(&k("rope.scaling.yarn_beta_fast"))?,
            yarn_beta_slow: self.f64_key(&k("rope.scaling.yarn_beta_slow"))?,
            yarn_log_mul: self.f64_key(&k("rope.scaling.yarn_log_multiplier"))?,
            finetuned: self.get(&k("rope.scaling.finetuned")).and_then(Value::as_bool),
            scale_linear: self.f64_key(&k("rope.scale_linear"))?,
            freq_factors: self.info("rope_freqs.weight").is_some()
                || self.info("rope_factors_long.weight").is_some()
                || self.info("rope_factors_short.weight").is_some()
                || (0..num_layers).any(|i| {
                    self.info(&format!("blk.{i}.rope_freqs.weight")).is_some()
                        || self.info(&format!("blk.{i}.rope_factors_long.weight")).is_some()
                        || self.info(&format!("blk.{i}.rope_factors_short.weight")).is_some()
                }),
        };
        let deepseek2 = if arch == Arch::DeepSeek2 {
            Some(self.deepseek2_config(name, num_heads, head_dim, &rope_scaling)?)
        } else {
            None
        };
        let glm5 = if arch == Arch::Glm5Next {
            Some(self.glm5_config(name, num_layers, num_heads, head_dim, &rope_scaling)?)
        } else {
            None
        };
        let resolved_rope_scaling = if rope_scaling.kind.as_deref() == Some("yarn")
            && let Some(factor) = rope_scaling.factor.filter(|&f| f.is_finite() && f > 1.0)
        {
            let orig = rope_scaling.original_context_length.filter(|&n| n > 0).unwrap_or(4096) as f64;
            let beta_fast = rope_scaling.yarn_beta_fast.filter(|&b| b.is_finite() && b > 0.0).unwrap_or(32.0);
            let beta_slow = rope_scaling.yarn_beta_slow.filter(|&b| b.is_finite() && b > 0.0).unwrap_or(1.0);
            let attention_factor = if matches!(arch, Arch::DeepSeek2 | Arch::Glm5Next) {
                // DeepSeek2/Glm5Next fold YaRN mscale^2 into `attn_scale` in `deepseek2_config`.
                1.0
            } else {
                // Match llama.cpp: yarn_log_mul carries mscale_all_dim (nets 1.0 on Mistral3).
                let base_af = match rope_scaling.yarn_log_mul.filter(|&v| v.is_finite() && v > 0.0) {
                    Some(m) => reference::rope::yarn_mscale(factor, 1.0) / reference::rope::yarn_mscale(factor, m),
                    None => reference::rope::yarn_mscale(factor, 1.0),
                };
                base_af * rope_scaling.attn_factor.filter(|&v| v.is_finite() && v > 0.0).unwrap_or(1.0)
            };
            crate::rope::Scaling::Yarn {
                factor,
                original_max_position_embeddings: orig,
                beta_fast,
                beta_slow,
                truncate: true,
                attention_factor,
            }
        } else {
            crate::rope::Scaling::default()
        };
        let config = Config {
            hidden_size,
            num_layers,
            num_heads,
            num_kv_heads,
            head_dim,
            intermediate_size: match (ff, &moe) {
                (Some(f), _) => f,
                (None, Some(m)) => m.moe_intermediate_size,
                (None, None) => need("feed_forward_length")?,
            },
            vocab_size,
            rms_norm_eps: eps as f32,
            rope_theta,
            rope_scaling: resolved_rope_scaling,
            tie_word_embeddings: Some(self.info("output.weight").is_none()),
            quantization: None,
            moe,
            // a qwen35 file is converted from Qwen3_5ForConditionalGeneration (llama.cpp's converter)
            language_model_prefix: hybrid.is_some() || arch == Arch::Llama4 || arch.is_inkling2() || arch == Arch::MuseGlimmer || arch == Arch::Gemma4,
            hybrid,
            layer_attn: (arch == Arch::MuseGlimmer || arch.is_inkling2()).then(|| {
                vec![
                    crate::nn::LayerAttnLayout {
                        head_dim,
                        num_kv_heads,
                        has_v_proj: true,
                        has_attn_gate: true,
                    };
                    num_layers
                ]
            }),
        };
        let context_length = self.usize_key(&k("context_length"))?.map(|x| x as u64);
        if !matches!(
            arch,
            Arch::Llama4 | Arch::Inkling2 | Arch::Inkling2Loop | Arch::MuseGlimmer | Arch::Gemma4
        ) && let Some(sw) = self.usize_key(&k("attention.sliding_window"))?.filter(|&w| w > 0)
            && context_length.is_none_or(|ctx| (sw as u64) < ctx)
        {
            return Err(Error::Unsupported(format!(
                "GGUF {name}.attention.sliding_window = {sw} (< context_length {context_length:?})"
            )));
        }
        Ok(ModelConfig { arch, config, context_length, rope_scaling, mtp_layers, qwen4, llama4, inkling2, muse, gemma4, deepseek2, glm5 })
    }

    /// Load the decoder as a [`LlamaModel`] on the file's device. Tensors are mapped from
    /// llama.cpp names (`token_embd`, `blk.N.attn_q`, ...) to the Hugging Face names
    /// [`LlamaModel::from_weights`] expects; unknown tensors are refused. Architectures:
    /// [`Arch`] (dense `llama`/`qwen2`/`qwen3`, MoE `qwen3moe`/`qwen2moe`/`llama4`, Qwen3.5
    /// hybrid `qwen35`/`qwen35moe`, and Qwen4 `qwen4exp`). Activations take the embedding's dtype; any F32/F16/BF16 tensor of
    /// another dtype (e.g. llama.cpp's F32 norms in an F16 file) is converted to it (exact when
    /// widening, rounded to nearest even when narrowing), except in `qwen35` files, whose 1-D
    /// tensors (the norms stored as w + 1, A, dt_bias) and `ssm_conv1d` keep their stored dtype
    /// (the safetensors path computes them in f32). Tensors of the block-quantised types in
    /// [`SUPPORTED_QUANT`] become GGUF block-quantised layers (a quantised embedding makes
    /// activations f32). `llama` Q/K rows are un-permuted (exact, also for quantised rows).
    /// Other quantised types (IQ1-IQ3, TQ1_0/TQ2_0, MXFP4, Q8_1, Q8_K, integer types) and
    /// RoPE scaling other than the identity are `Error::Unsupported`.
    pub fn load_model(&self) -> Result<LlamaModel> {
        self.load_model_with(GgufLoadOptions::default())
    }

    /// Load the decoder with explicit [`GgufLoadOptions`] (e.g. `f32_residual: true`).
    pub fn load_model_with(&self, opts: GgufLoadOptions) -> Result<LlamaModel> {
        let mc = self.model_config()?;
        let rs_check = if matches!(mc.arch, Arch::Llama4 | Arch::Gemma4) {
            RopeScaling { freq_factors: false, ..mc.rope_scaling.clone() }
        } else if matches!(mc.arch, Arch::Llama | Arch::DeepSeek2 | Arch::Glm5Next)
            && mc.rope_scaling.kind.as_deref() == Some("yarn")
        {
            // Keep `scale_linear` and `freq_factors` intact so unsupported combined scaling is still rejected.
            RopeScaling {
                scale_linear: mc.rope_scaling.scale_linear,
                freq_factors: mc.rope_scaling.freq_factors,
                ..RopeScaling::default()
            }
        } else {
            mc.rope_scaling.clone()
        };
        if !rs_check.is_identity() {
            return Err(Error::Unsupported(format!("GGUF RoPE scaling {:?}", mc.rope_scaling)));
        }
        if mc.arch.is_inkling2() {
            return self.load_inkling2_model(&mc, opts);
        }
        if mc.arch == Arch::Gemma4 {
            return self.load_gemma4_model(&mc, opts);
        }
        if mc.arch == Arch::DeepSeek2 {
            return self.load_deepseek2_model(&mc, opts);
        }
        if mc.arch == Arch::Glm5Next {
            return self.load_glm5_model(&mc, opts);
        }
        let c = &mc.config;
        let embd = self.need("token_embd.weight")?;
        // activations: the embedding's dtype; f32 if the embedding is quantised (llama.cpp's
        // activation dtype) or if --f32-residual is requested
        let act = if opts.f32_residual { Dtype::F32 } else { embd.ty.dtype().unwrap_or(Dtype::F32) };
        let lin = c.hybrid.as_ref().map(|h| h.linear.clone());
        let lin = lin.as_ref();
        struct PendingQuant<'a> {
            hf: String,
            fmt: crate::GgufFormat,
            shape: Vec<usize>,
            raw_slice: &'a [u8],
            owned_raw: Option<Vec<u8>>,
        }
        let mut arrays = HashMap::new();
        let mut quantised = HashMap::new();
        let mut pending_small_q: Vec<PendingQuant<'_>> = Vec::new();
        // layers whose block-quantised ssm_out keeps the tiled column order (per layer: a file
        // may mix quantised and float ssm_out tensors, and a float one is un-tiled)
        let mut out_tiled = std::collections::HashSet::new();
        for t in self.tensors() {
            let (layer, part) = layer_part(&t.name);
            if layer.is_some_and(|i| i >= c.num_layers) && mc.mtp_layers > 0 {
                continue; // multi-token-prediction blocks after the decoder (not run)
            }
            if mc.arch == Arch::Qwen4Exp && super::qwen4::is_qwen4_tensor(&t.name, c.num_layers) {
                continue; // loaded and validated in `load_qwen4_extra`
            }
            if mc.arch == Arch::MuseGlimmer && super::muse::is_muse_tensor(&t.name, c.num_layers) {
                continue; // loaded and validated in `load_muse_extra`
            }
            if mc.arch == Arch::Llama && c.moe.is_some() && super::moe::parse_split_expert(&t.name, c.num_layers).is_some() {
                continue; // stacked into 3-D switch_mlp experts by `load_split_moe_experts`
            }
            if mc.arch == Arch::Llama4
                && (t.name == "rope_freqs.weight"
                    || layer.is_some_and(|i| i < c.num_layers && t.name == format!("blk.{i}.rope_freqs.weight")))
            {
                continue; // validated and loaded into `Llama4Extra::rope_freqs`
            }
            // the newer converter stacks some Qwen3.5 projections: split them back (whole rows)
            let rows = t.shape().first().copied().unwrap_or(0);
            let pieces: Vec<(&str, usize, usize)> = match lin.and_then(|l| super::hybrid::stacked_parts(part, l)) {
                Some([(a, na), (b, nb)]) if na + nb == rows => vec![(a, 0, na), (b, na, rows)],
                Some(_) => return Err(Error::Format(format!("GGUF tensor {:?} of shape {:?} does not stack the expected projections", t.name, t.shape()))),
                None => vec![(part, 0, rows)],
            };
            let whole = pieces.len() == 1;
            for (part, lo, hi) in pieces {
                let name = if whole { t.name.clone() } else { format!("blk.{}.{part}.weight", layer.unwrap_or(0)) };
                let hf = hf_name_for(mc.arch, &name, c.num_layers).ok_or_else(|| Error::Unsupported(format!("GGUF tensor {name:?} has no counterpart in LlamaModel")))?;
                // Qwen3.5 value heads stored tiled (Hk < Hv): (first row, head size)
                let tiled = lin.and_then(|l| super::hybrid::tiled_rows(part, l).map(|r| (l, r)));
                if t.ty.dtype().is_none() {
                    let format = crate::GgufFormat::from_ggml_type(t.ty.id()).ok_or_else(|| {
                        Error::Unsupported(format!("GGUF tensor {:?} is {}: supported quantised types are {SUPPORTED_QUANT}", t.name, t.ty.name()))
                    })?;
                    let mut shape = t.shape();
                    if shape.len() != 2 && !(shape.len() == 3 && part.ends_with("_exps")) {
                        return Err(Error::Unsupported(format!("GGUF quantised tensor {:?} of shape {shape:?}", t.name)));
                    }
                    let rb = t.nbytes / rows.max(1); // bytes per leading-axis row
                    let raw_slice = self.tensor_slice(&t.name, t.offset + lo * rb, t.offset + hi * rb)?;
                    let mut owned_raw: Option<Vec<u8>> = None;
                    shape[0] = hi - lo;
                    if mc.arch == Arch::Llama {
                        if t.name.ends_with("attn_q.weight") {
                            owned_raw = Some(unpermute_raw_rows(raw_slice, t.row_bytes(), c.num_heads, c.head_dim)?);
                        } else if t.name.ends_with("attn_k.weight") {
                            owned_raw = Some(unpermute_raw_rows(raw_slice, t.row_bytes(), c.num_kv_heads, c.head_dim)?);
                        }
                    }
                    match tiled {
                        // a quantised out_proj's columns cannot move: its input heads are tiled instead
                        Some(_) if part == "ssm_out" => {
                            out_tiled.insert(layer.unwrap_or(usize::MAX));
                        }
                        Some((l, (start, hd))) => {
                            let src = owned_raw.as_deref().unwrap_or(raw_slice);
                            owned_raw = Some(super::hybrid::untile_raw_rows(src, t.row_bytes(), start, hd, l)?);
                        }
                        None => {}
                    }
                    let raw = owned_raw.as_deref().unwrap_or(raw_slice);
                    if raw.len() < (8 << 20) {
                        pending_small_q.push(PendingQuant { hf, fmt: format, shape, raw_slice, owned_raw });
                    } else {
                        quantised.insert(hf, crate::GgufWeight::from_blocks(raw, format, &shape, self.device)?);
                    }
                    continue;
                }
                let a = self.array(&t.name)?;
                let mut a = if whole { a } else { a.try_slice(0, lo, hi)? };
                if part == "ffn_gate_inp_shexp" && a.ndim() == 1 {
                    a = a.try_reshape(&[1, a.size()])?; // llama.cpp's {n_embd}: a [1, D] Linear
                }
                if opts.f32_residual {
                    if a.ndim() <= 1 || part == "ssm_conv1d" {
                        a = a.try_astype(Dtype::F32)?;
                    }
                } else {
                    // Qwen3.5 / Qwen3.5-MoE: 1-D tensors (the norms, stored as w + 1 in f32; A; dt_bias)
                    // and the conv keep their stored dtype, as the safetensors path computes them in f32
                    let keep = (mc.arch.is_hybrid() || mc.arch == Arch::MuseGlimmer) && (a.ndim() <= 1 || part == "ssm_conv1d");
                    if !keep {
                        a = a.try_astype(act)?;
                    }
                }
                if mc.arch == Arch::Llama {
                    if t.name.ends_with("attn_q.weight") || t.name.ends_with("attn_q.bias") {
                        a = unpermute_rows(&a, c.num_heads, c.head_dim)?;
                    } else if t.name.ends_with("attn_k.weight") || t.name.ends_with("attn_k.bias") {
                        a = unpermute_rows(&a, c.num_kv_heads, c.head_dim)?;
                    }
                }
                if let Some((l, (start, hd))) = tiled {
                    a = super::hybrid::untile(&a, usize::from(part == "ssm_out"), start, hd, l)?;
                }
                arrays.insert(hf, a);
            }
        }
        if !pending_small_q.is_empty() {
            let n_jobs = pending_small_q.len();
            let dev = self.device;
            let n_threads = std::thread::available_parallelism().map_or(1, |p| p.get()).clamp(1, 16).min(n_jobs);
            let next_idx = std::sync::atomic::AtomicUsize::new(0);
            let res_slots: Vec<std::sync::Mutex<Option<Result<crate::GgufWeight>>>> =
                (0..n_jobs).map(|_| std::sync::Mutex::new(None)).collect();
            std::thread::scope(|s| -> Result<()> {
                let mut handles = Vec::with_capacity(n_threads);
                for _ in 0..n_threads {
                    handles.push(s.spawn(|| loop {
                        let i = next_idx.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if i >= n_jobs {
                            break;
                        }
                        let job = &pending_small_q[i];
                        let raw = job.owned_raw.as_deref().unwrap_or(job.raw_slice);
                        let r = crate::GgufWeight::from_blocks_serial(raw, job.fmt, &job.shape, dev);
                        if let Ok(mut g) = res_slots[i].lock() {
                            *g = Some(r);
                        }
                    }));
                }
                for h in handles {
                    h.join().map_err(|_| Error::Internal("GGUF parallel repack worker panicked".into()))?;
                }
                Ok(())
            })?;
            for (job, slot) in pending_small_q.into_iter().zip(res_slots) {
                let res_opt = slot.into_inner().ok().flatten();
                let w = res_opt.ok_or_else(|| Error::Internal("GGUF parallel repack missed tensor".into()))??;
                quantised.insert(job.hf, w);
            }
        }
        if mc.arch == Arch::Llama && c.moe.is_some() {
            self.load_split_moe_experts(&mc, act, opts.f32_residual, &mut arrays, &mut quantised)?;
        }
        // When quantised weights have been repacked into their own buffers, detach the small
        // float tensors (norms, routers, biases) from the multi-GB raw GGUF file mapping so
        // dropping `Gguf` unmaps the raw file buffers.
        if (!quantised.is_empty() || mc.qwen4.is_some()) && !arrays.is_empty() {
            for a in arrays.values_mut() {
                *a = a.try_copy()?;
            }
            let refs: Vec<&Array> = arrays.values().collect();
            crate::eval(&refs)?;
        }
        let q4_extra = match &mc.qwen4 {
            Some(q4) => {
                let extra = self.load_qwen4_extra(c, q4, mc.mtp_layers, act, opts.f32_residual)?;
                let unit = Array::scalar(1.0, self.device)?.try_broadcast_to(&[c.hidden_size])?.try_contiguous()?;
                crate::eval(&[&unit])?;
                arrays.insert("model.norm.weight".into(), unit.clone());
                for i in 0..c.num_layers {
                    arrays.insert(format!("model.layers.{i}.input_layernorm.weight"), unit.clone());
                    arrays.insert(format!("model.layers.{i}.post_attention_layernorm.weight"), unit.clone());
                }
                Some(Box::new(extra))
            }
            None => None,
        };
        let l4_extra = match &mc.llama4 {
            Some(l4) => {
                let read_rf = |name: &str| -> Result<Option<Vec<f32>>> {
                    let Some(rt) = self.info(name) else { return Ok(None) };
                    if rt.ty != super::GgmlType::F32 || rt.shape() != [c.head_dim / 2] {
                        return Err(Error::Format(format!("{name} must be F32 [{}], got {:?} {}", c.head_dim / 2, rt.shape(), rt.ty.name())));
                    }
                    Ok(Some(self.array(name)?.to_vec()?))
                };
                let mut rope_freqs = read_rf("rope_freqs.weight")?;
                for i in 0..c.num_layers {
                    if let Some(v) = read_rf(&format!("blk.{i}.rope_freqs.weight"))? {
                        match &rope_freqs {
                            None => rope_freqs = Some(v),
                            Some(prev) if prev.iter().zip(&v).all(|(a, b)| a.to_bits() == b.to_bits()) => {}
                            Some(_) => {
                                return Err(Error::Unsupported(format!(
                                    "blk.{i}.rope_freqs.weight differs from earlier RoPE frequency factors"
                                )));
                            }
                        }
                    }
                }
                Some(Box::new(crate::llama4::Llama4Extra { config: l4.clone(), rope_freqs }))
            }
            None => None,
        };
        let muse_extra = match &mc.muse {
            Some(mu) => Some(Box::new(self.load_muse_extra(c, mu, act, opts.f32_residual, !quantised.is_empty())?)),
            None => None,
        };
        let mut m = LlamaModel::from_weights(mc.config, &Weights::from_parts(arrays, quantised), self.device)?;
        m.qwen4 = q4_extra;
        m.llama4 = l4_extra;
        m.muse = muse_extra;
        // Fuse Muse-Glimmer `attn_gate` into each layer's `a.qkv` (`[Q, K, V, AttnGate]`) so
        // pre-attention normed `h` is read once and Q/K/AttnGate share a single GEMM/GEMV.
        if let Some(mu) = m.muse.as_mut() {
            for (blk, ml) in m.layers.iter_mut().zip(&mut mu.layers) {
                if let (crate::nn::Mixer::Attention(a), Some(ag)) = (&mut blk.mixer, ml.attn_gate.take()) {
                    let prev = std::mem::replace(&mut a.qkv, crate::nn::Projections::Separate(Vec::new()));
                    a.qkv = prev.append(ag)?;
                }
            }
        }
        if let Some(l) = lin {
            for (i, b) in m.layers.iter_mut().enumerate() {
                if let crate::nn::Mixer::Linear(g) = &mut b.mixer
                    && out_tiled.contains(&i)
                {
                    g.out_tiled = Some(l.num_k_heads);
                }
            }
        }
        if opts.f32_residual {
            m.f32_residual = true;
            m.embed.1 = true;
        }
        Ok(m)
    }
}
