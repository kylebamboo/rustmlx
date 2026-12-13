//! Gemma 4 (`general.architecture = "gemma4"`, e.g. `gemma-4-26B-A4B-it` parallel Dense + 128E MoE
//! and `gemma-4-31B-it` dense) decoder forward, owned `gelu_tanh_f32` / `geglu_f32`, heterogeneous
//! 5:1 SWA / global `k_eq_v` unit-scale attention (`head_dim = 256 / 512`), proportional RoPE,
//! and custom pre-router MoE branch (`docs/FP_CONTRACT_GEMMA4.md`).

use crate::inkling2::tanh_f32;
use crate::kvcache::{KV_PREFILL_SCRATCH, KvCache, KvCacheConfig, KvDims, KvEstimate, KvUse, store};
use crate::llama4::scaled_tables_with_freqs;
use crate::moe::{Experts, combine, route};
use crate::nn::{Config, FeedForward, Linear, LlamaModel, Mixer, RmsNorm};
use crate::steer;
use crate::{Array, AttnImpl, AttnMask, BinaryOp, Device, Dtype, Error, MatmulImpl, Result};

/// `0.044715_f32` (`ggml` `GELU_COEF_A`, `docs/FP_CONTRACT_GEMMA4.md` §1).
pub const GELU_COEF_A: f32 = 0.044_715;
/// `sqrt(2 / pi)` in `f32` (`0x3f4c422a`, `ggml` `SQRT_2_OVER_PI`, `docs/FP_CONTRACT_GEMMA4.md` §1).
pub const SQRT_2_OVER_PI: f32 = 0.797_884_6;

/// Owned `tanh`-approximated GELU on an `F32` array (`docs/FP_CONTRACT_GEMMA4.md` §1):
/// `(0.5 * x) * (1.0 + tanh_f32((SQRT_2_OVER_PI * x) * (1.0 + GELU_COEF_A * (x * x))))`.
pub fn gelu_tanh_f32(x: &Array) -> Result<Array> {
    let dev = x.device();
    let s = |v: f32| Array::scalar(v, dev);
    let x2 = x.try_binary(x, BinaryOp::Mul)?;
    let poly = s(1.0)?.try_binary(&s(GELU_COEF_A)?.try_binary(&x2, BinaryOp::Mul)?, BinaryOp::Add)?;
    let arg = s(SQRT_2_OVER_PI)?.try_binary(x, BinaryOp::Mul)?.try_binary(&poly, BinaryOp::Mul)?;
    let one_plus_t = s(1.0)?.try_binary(&tanh_f32(&arg)?, BinaryOp::Add)?;
    s(0.5)?.try_binary(x, BinaryOp::Mul)?.try_binary(&one_plus_t, BinaryOp::Mul)
}

/// `R_dt(gelu_tanh_f32(f32(gate)) * f32(up))` (`docs/FP_CONTRACT_GEMMA4.md` §1).
pub fn geglu(gate: &Array, up: &Array) -> Result<Array> {
    let dt = gate.dtype();
    let g = gelu_tanh_f32(&gate.try_astype(Dtype::F32)?)?;
    g.try_binary(&up.try_astype(Dtype::F32)?, BinaryOp::Mul)?.try_astype(dt)
}

/// Gemma 4 (`gemma4`) architecture hyper-parameters beyond [`Config`].
#[derive(Clone, Debug, PartialEq)]
pub struct Gemma4Config {
    pub sliding_window: usize,
    pub is_swa: Vec<bool>,
    pub head_dim_global: usize,
    pub head_dim_swa: usize,
    pub num_kv_heads_per_layer: Vec<usize>,
    pub rope_freq_base_global: f64,
    pub rope_freq_base_swa: f64,
    pub final_logit_softcapping: f32,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub expert_intermediate_size: usize,
}

/// Parallel 128-expert GeGLU MoE branch on a Gemma 4 layer (`gemma-4-26B-A4B-it`).
pub struct Gemma4MoeBranch {
    /// `blk.{i}.ffn_gate_inp.weight` (`[E, D]`).
    pub router: Linear,
    /// `blk.{i}.ffn_gate_inp.scale` (`F32 [D]`).
    pub router_scale: Array,
    pub gate_exps: Experts,
    pub up_exps: Experts,
    pub down_exps: Experts,
    /// Optional `blk.{i}.ffn_down_exps.scale` (`F32 [E]`).
    pub down_exps_scale: Option<Array>,
    /// `blk.{i}.pre_ffw_norm_2.weight` (`[D]`).
    pub pre_ffw_norm_2: RmsNorm,
    /// `blk.{i}.post_ffw_norm_1.weight` (`[D]`, applied to the dense shared MLP branch).
    pub post_ffw_norm_1: RmsNorm,
    /// `blk.{i}.post_ffw_norm_2.weight` (`[D]`, applied to the MoE branch).
    pub post_ffw_norm_2: RmsNorm,
}

/// Per-layer Gemma 4 norms, optional MoE branch, and optional output scalar beyond [`crate::nn::Block`].
pub struct Gemma4LayerExtra {
    pub head_dim: usize,
    pub num_kv_heads: usize,
    pub has_v_proj: bool,
    /// `blk.{i}.post_attention_norm.weight` (`[D]`).
    pub post_attn_norm: RmsNorm,
    /// `blk.{i}.post_ffw_norm.weight` (`[D]`).
    pub post_ffn_norm: RmsNorm,
    /// Optional `blk.{i}.layer_output_scale.weight` (`F32 [1]`).
    pub layer_output_scale: Option<Array>,
    /// Optional parallel MoE branch (`Some` on `26B-A4B`, `None` on dense `31B`).
    pub moe: Option<Gemma4MoeBranch>,
}

/// Extra Gemma 4 configuration, proportional `rope_freqs`, and per-layer weights on [`LlamaModel`].
pub struct Gemma4Extra {
    pub config: Gemma4Config,
    /// `rope_freqs.weight` (`F32 [head_dim_global / 2]`) applied to global (`!is_swa`) layers.
    pub rope_freqs_global: Option<Vec<f32>>,
    pub layers: Vec<Gemma4LayerExtra>,
}

/// Query-chunked contracted unfused attention for `head_dim > 256` (`docs/FP_CONTRACT_GEMMA4.md` §2.3):
/// bit-identical to `reference::attention::attention_row` for any `head_dim`, bounded by
/// [`KV_PREFILL_SCRATCH`] and natively differentiable.
pub(crate) fn attend_large_head_dim(
    q: &Array,
    k_store: &Array,
    v_store: &Array,
    scale: f32,
    mask: AttnMask,
) -> Result<Array> {
    let (b, h, tq, d) = (q.shape()[0], q.shape()[1], q.shape()[2], q.shape()[3]);
    let (hkv, tk) = (k_store.shape()[1], k_store.shape()[2]);
    if k_store.shape()[0] != b || k_store.shape()[3] != d || v_store.shape() != k_store.shape() || hkv == 0 || !h.is_multiple_of(hkv) {
        return Err(Error::InvalidArgument(format!(
            "large-head attention shape mismatch q {:?}, k {:?}, v {:?}",
            q.shape(),
            k_store.shape(),
            v_store.shape()
        )));
    }
    let dt = q.dtype();
    let dev = q.device();
    let ku = if k_store.dtype() == dt { k_store.clone() } else { store::widened(k_store, dt)? };
    let vu = if v_store.dtype() == dt { v_store.clone() } else { store::widened(v_store, dt)? };
    let gq = h / hkv;
    let kt = ku.try_reshape(&[b, hkv, 1, tk, d])?.try_transpose(&[0, 1, 2, 4, 3])?;
    let v5 = vu.try_reshape(&[b, hkv, 1, tk, d])?;
    let sc = Array::scalar(scale, dev)?.try_astype(dt)?;
    let row_bytes = (b * h * tk * dt.size()).max(1);
    let block = (KV_PREFILL_SCRATCH / row_bytes).clamp(1, tq.max(1));
    let mut outs = Vec::with_capacity(tq.div_ceil(block));
    for i0 in (0..tq).step_by(block) {
        let tb = block.min(tq - i0);
        let qc = if tb == tq { q.clone() } else { q.try_slice(2, i0, i0 + tb)? };
        let q5 = qc.try_reshape(&[b, hkv, gq, tb, d])?;
        let mut s = q5.try_matmul(&kt)?.try_binary(&sc, BinaryOp::Mul)?;
        if let AttnMask::Causal { offset, window } = mask {
            let sub_off = u32::try_from(offset as usize + i0).map_err(|_| Error::Unsupported("attention offset beyond 2^32".into()))?;
            let sub_mask = AttnMask::Causal { offset: sub_off, window };
            let m: Vec<f32> = (0..tb * tk)
                .map(|e| if sub_mask.visible(e / tk, e % tk).unwrap_or(false) { 0.0 } else { f32::NEG_INFINITY })
                .collect();
            s = s.try_binary(&Array::from_slice(&m, &[tb, tk], dev)?.try_astype(dt)?, BinaryOp::Add)?;
        }
        let o5 = s.try_softmax(-1)?.try_matmul(&v5)?;
        outs.push(o5.try_reshape(&[b, h, tb, d])?);
    }
    if outs.len() == 1 {
        Ok(outs.swap_remove(0))
    } else {
        let refs: Vec<&Array> = outs.iter().collect();
        Array::try_concatenate(&refs, 2)
    }
}

/// Adjust [`KvEstimate`] for Gemma 4's heterogeneous SWA (`head_dim_swa`, `H_kv_swa`) and global
/// (`head_dim_global`, `H_kv_global`) KV cache layers.
#[allow(clippy::too_many_arguments)]
pub(crate) fn adjust_kv_estimate(
    est: &mut KvEstimate,
    g4: &Gemma4Extra,
    c: &Config,
    dt: Dtype,
    device: Device,
    prompt: usize,
    context: usize,
    config: &KvCacheConfig,
    usage: KvUse,
) {
    let mut n_swa = 0usize;
    let mut hkv_swa = 0usize;
    let mut n_glo = 0usize;
    let mut hkv_glo = 0usize;
    for (i, &swa) in g4.config.is_swa.iter().enumerate() {
        if swa {
            n_swa += 1;
            hkv_swa = g4.config.num_kv_heads_per_layer[i];
        } else {
            n_glo += 1;
            hkv_glo = g4.config.num_kv_heads_per_layer[i];
        }
    }
    let e_swa = crate::kvcache::estimate(
        &KvDims {
            layers: n_swa,
            heads: c.num_heads,
            kv_heads: hkv_swa.max(1),
            head_dim: g4.config.head_dim_swa,
            dt,
            device,
            attn: AttnImpl::Exact,
        },
        prompt,
        context,
        config,
        usage,
    );
    let e_glo = crate::kvcache::estimate(
        &KvDims {
            layers: n_glo,
            heads: c.num_heads,
            kv_heads: hkv_glo.max(1),
            head_dim: g4.config.head_dim_global,
            dt,
            device,
            attn: AttnImpl::Exact,
        },
        prompt,
        context,
        config,
        usage,
    );
    est.bytes_per_token = (if n_swa > 0 { e_swa.bytes_per_token } else { 0 }) + (if n_glo > 0 { e_glo.bytes_per_token } else { 0 });
    est.bytes = (if n_swa > 0 { e_swa.bytes } else { 0 }) + (if n_glo > 0 { e_glo.bytes } else { 0 });
    est.checkpoint_bytes = (if n_swa > 0 { e_swa.checkpoint_bytes } else { 0 }) + (if n_glo > 0 { e_glo.checkpoint_bytes } else { 0 });
    est.transient_bytes = e_swa.transient_bytes.max(e_glo.transient_bytes);
    est.peak_bytes = est.bytes.saturating_add(est.checkpoint_bytes).saturating_add(est.transient_bytes);
}

/// Gemma 4 decoder hidden forward returning pre-final-norm `[b * T, hidden_size]`.
pub(crate) fn forward_hidden(
    model: &LlamaModel,
    g4: &Gemma4Extra,
    tokens: &[u32],
    b: usize,
    cache: Option<&mut KvCache>,
    rope_len: Option<u64>,
) -> Result<Array> {
    Ok(forward_hidden_tapped(model, g4, tokens, b, cache, rope_len, None)?.0)
}

/// Gemma 4 decoder hidden forward with optional `(stop_at, tap_mask)` residual tapping.
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_hidden_tapped(
    model: &LlamaModel,
    g4: &Gemma4Extra,
    tokens: &[u32],
    b: usize,
    cache: Option<&mut KvCache>,
    rope_len: Option<u64>,
    tap: Option<(usize, &[bool])>,
) -> Result<(Array, Vec<Option<Array>>)> {
    let has_swa = g4.config.sliding_window > 0 && g4.config.is_swa.iter().any(|&s| s);
    if has_swa
        && let Some(ca) = cache.as_deref()
        && (ca.config().window.is_some() || ca.config().quant.is_some())
    {
        return Err(Error::Unsupported(
            "Gemma 4 per-layer sliding-window attention does not support --kv-window or --kv-quant cache overrides".into(),
        ));
    }
    let c = &model.config;
    let t = tokens.len() / b;
    let n = model.layers.len();
    if g4.layers.len() != n || g4.config.is_swa.len() != n {
        return Err(Error::Internal("Gemma 4 extra layer count mismatch".into()));
    }
    let stop_at = tap.map_or(n.saturating_sub(1), |(s, _)| s);
    let offset = cache.as_deref().map_or(0, KvCache::len);
    let need = offset + t;
    let dev = model.device;
    let off32 = u32::try_from(offset).map_err(|_| Error::Unsupported("context beyond 2^32 tokens".into()))?;
    let swa_w = u32::try_from(g4.config.sliding_window).map_err(|_| Error::Unsupported("sliding_window beyond 2^32".into()))?;
    let end = rope_len.unwrap_or(need as u64);

    let rope_swa = if g4.config.is_swa.iter().any(|&s| s) {
        Some(crate::rope::scaled_tables(off32, t, g4.config.head_dim_swa, g4.config.rope_freq_base_swa, &c.rope_scaling, end, dev)?)
    } else {
        None
    };
    let rope_glo = if g4.config.is_swa.iter().any(|&s| !s) {
        Some(scaled_tables_with_freqs(
            off32,
            t,
            g4.config.head_dim_global,
            g4.config.rope_freq_base_global,
            &c.rope_scaling,
            g4.rope_freqs_global.as_deref(),
            end,
            dev,
        )?)
    } else {
        None
    };

    // Post-embedding sqrt(D) scaling (docs/FP_CONTRACT_GEMMA4.md §2.2)
    let emb = model.embed.forward(tokens, dev)?.try_reshape(&[b, t, c.hidden_size])?;
    let dt = emb.dtype();
    let sqrt_d = reference::ops::sqrt(c.hidden_size as f32);
    let mut x = emb
        .try_astype(Dtype::F32)?
        .try_binary(&Array::scalar(sqrt_d, dev)?, BinaryOp::Mul)?
        .try_astype(dt)?;

    let unit_v_swa = Array::scalar(1.0, dev)?.try_astype(dt)?.try_broadcast_to(&[g4.config.head_dim_swa])?;
    let unit_v_glo = Array::scalar(1.0, dev)?.try_astype(dt)?.try_broadcast_to(&[g4.config.head_dim_global])?;
    let unit_d_f32 = Array::scalar(1.0, dev)?.try_broadcast_to(&[c.hidden_size])?;
    let inv_sqrt_d = Array::scalar(reference::ops::div(1.0, sqrt_d), dev)?;

    let mut new_kv = Vec::with_capacity(n);
    let new_lin = vec![None; n];
    let mut captured: Vec<Option<Array>> = vec![None; n];
    steer::check(&model.steer, n, b)?;
    let add = |a: &Array, b: &Array| a.try_binary(b, BinaryOp::Add);
    let mm = model.matmul_impl;

    for (i, (layer, gl)) in model.layers.iter().zip(&g4.layers).enumerate().take(stop_at + 1) {
        let lora = |m: crate::lora::Module| model.adapter.as_ref().and_then(|ad| ad.get(i, m));
        use crate::lora::Module as M;
        let Mixer::Attention(a) = &layer.mixer else {
            return Err(Error::Internal("Gemma 4 layer has non-attention mixer".into()));
        };
        let (hd, hkv) = (gl.head_dim, gl.num_kv_heads);
        let h_in = layer.input_norm.forward(&x)?;

        let (yq, yk, yv) = if gl.has_v_proj {
            let qkv = crate::lora::adapt_all(a.qkv.forward_with(&h_in, mm)?, &h_in, &[lora(M::Q), lora(M::K), lora(M::V)])?;
            let [yq, yk, yv] = qkv.as_slice() else {
                return Err(Error::Internal("SWA qkv yields three outputs".into()));
            };
            (yq.clone(), yk.clone(), yv.clone())
        } else {
            let qk = crate::lora::adapt_all(a.qkv.forward_with(&h_in, mm)?, &h_in, &[lora(M::Q), lora(M::K)])?;
            let [yq, yk] = qk.as_slice() else {
                return Err(Error::Internal("k_eq_v qk yields two outputs".into()));
            };
            (yq.clone(), yk.clone(), yk.clone())
        };

        let q_norm = a.q_norm.as_ref().ok_or_else(|| Error::Internal("Gemma 4 missing q_norm".into()))?;
        let k_norm = a.k_norm.as_ref().ok_or_else(|| Error::Internal("Gemma 4 missing k_norm".into()))?;
        let mut q = q_norm.forward(&yq.try_reshape(&[b, t, c.num_heads, hd])?)?.try_transpose(&[0, 2, 1, 3])?;
        let mut k = k_norm.forward(&yk.try_reshape(&[b, t, hkv, hd])?)?.try_transpose(&[0, 2, 1, 3])?;
        let is_swa = g4.config.is_swa[i];
        let unit_v = if is_swa { &unit_v_swa } else { &unit_v_glo };
        let v = yv.try_reshape(&[b, t, hkv, hd])?.try_rms_norm(unit_v, c.rms_norm_eps)?.try_transpose(&[0, 2, 1, 3])?;

        let (cos, sin) = if is_swa {
            rope_swa.as_ref().ok_or_else(|| Error::Internal("missing SWA RoPE tables".into()))?
        } else {
            rope_glo.as_ref().ok_or_else(|| Error::Internal("missing global RoPE tables".into()))?
        };
        q = q.try_rope(cos, sin, false)?;
        k = k.try_rope(cos, sin, false)?;

        let window = if is_swa { swa_w } else { 0 };
        let o = match cache.as_deref() {
            None if hd > 256 => attend_large_head_dim(&q, &k, &v, 1.0, AttnMask::Causal { offset: off32, window })?,
            None => AttnImpl::Exact.attend(&q, &k, &v, 1.0, AttnMask::Causal { offset: off32, window })?,
            Some(ca) => {
                let (o, kv) = ca.attend_window(i, &q, &k, &v, 1.0, window, model.attn_impl)?;
                new_kv.push(Some(kv));
                o
            }
        };
        let o = o.try_transpose(&[0, 2, 1, 3])?.try_reshape(&[b, t, c.num_heads * hd])?;
        let [yo] = crate::lora::adapt_all(vec![a.o.forward_with(&o, mm)?], &o, &[lora(M::O)])?
            .try_into()
            .map_err(|_| Error::Internal("o yields one output".into()))?;
        let u = add(&x, &gl.post_attn_norm.forward(&yo)?)?;

        // Dense GeGLU branch (Block.mlp)
        let FeedForward::Dense(mlp) = &layer.mlp else {
            return Err(Error::Internal("Gemma 4 Block.mlp must be Dense".into()));
        };
        let h_mlp = layer.post_attn_norm.forward(&u)?;
        let gu = crate::lora::adapt_all(mlp.gate_up.forward_with(&h_mlp, mm)?, &h_mlp, &[lora(M::Gate), lora(M::Up)])?;
        let [yg, yu] = gu.as_slice() else {
            return Err(Error::Internal("gate_up yields two outputs".into()));
        };
        let act_mlp = geglu(yg, yu)?;
        let [yd_mlp] = crate::lora::adapt_all(vec![mlp.down.forward_with(&act_mlp, mm)?], &act_mlp, &[lora(M::Down)])?
            .try_into()
            .map_err(|_| Error::Internal("down yields one output".into()))?;

        let y_ffn = match &gl.moe {
            None => gl.post_ffn_norm.forward(&yd_mlp)?,
            Some(moe) => {
                let y1 = moe.post_ffw_norm_1.forward(&yd_mlp)?;
                let y2 = run_gemma4_moe(moe, &u, b * t, c.hidden_size, c.rms_norm_eps, g4.config.num_experts_per_tok, &unit_d_f32, &inv_sqrt_d, mm)?;
                gl.post_ffn_norm.forward(&add(&y1, &y2)?)?
            }
        };

        let mut z = add(&u, &y_ffn)?;
        if let Some(ls) = &gl.layer_output_scale {
            z = z.try_astype(Dtype::F32)?.try_binary(ls, BinaryOp::Mul)?.try_astype(dt)?;
        }
        x = steer::hook(&model.steer, i, z, offset, end as usize)?;
        if let Some((_, mask)) = tap
            && mask[i]
        {
            captured[i] = Some(x.try_reshape(&[b * t, c.hidden_size])?);
        }
    }
    if let Some(ca) = cache {
        ca.commit(new_kv, new_lin, t);
    }
    Ok((x.try_reshape(&[b * t, c.hidden_size])?, captured))
}

#[allow(clippy::too_many_arguments)]
fn run_gemma4_moe(
    moe: &Gemma4MoeBranch,
    u: &Array,
    rows: usize,
    d: usize,
    eps: f32,
    top_k: usize,
    unit_d_f32: &Array,
    inv_sqrt_d: &Array,
    mm: MatmulImpl,
) -> Result<Array> {
    let dt = u.dtype();
    let u2 = u.try_reshape(&[rows, d])?;
    // Router operates on post-attention residual `u` in f32 (docs/FP_CONTRACT_GEMMA4.md §3.2 step 2)
    let r_in = u2
        .try_astype(Dtype::F32)?
        .try_rms_norm(unit_d_f32, eps)?
        .try_binary(inv_sqrt_d, BinaryOp::Mul)?
        .try_binary(&moe.router_scale, BinaryOp::Mul)?;
    let logits = moe.router.forward_with(&r_in, mm)?;
    let (idx, w_route) = route(&logits, top_k, true, dt)?;

    let h2 = moe.pre_ffw_norm_2.forward(&u2)?.try_reshape(&[rows, 1, d])?.try_broadcast_to(&[rows, top_k, d])?;
    let g_exp = moe.gate_exps.forward_with(&h2, &idx, mm)?;
    let u_exp = moe.up_exps.forward_with(&h2, &idx, mm)?;
    let a_exp = geglu(&g_exp, &u_exp)?;
    let mut d_exp = moe.down_exps.forward_with(&a_exp, &idx, mm)?;
    if let Some(ds) = &moe.down_exps_scale {
        let idx_flat = idx.try_reshape(&[rows * top_k])?;
        let s_exp = ds.try_reshape(&[ds.size(), 1])?.try_take_rows(&idx_flat)?.try_reshape(&[rows, top_k, 1])?;
        d_exp = d_exp.try_astype(Dtype::F32)?.try_binary(&s_exp, BinaryOp::Mul)?.try_astype(dt)?;
    }
    let combined = combine(&w_route, &d_exp)?;
    moe.post_ffw_norm_2.forward(&combined)?.try_reshape(u.shape())
}
