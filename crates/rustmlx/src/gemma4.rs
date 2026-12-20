//! Gemma 4 (`general.architecture = "gemma4"`, e.g. `gemma-4-26B-A4B-it` parallel Dense + 128E MoE
//! and `gemma-4-31B-it` dense) decoder forward, owned `gelu_tanh_f32` / `geglu_f32`, heterogeneous
//! 5:1 SWA / global `k_eq_v` unit-scale attention (`head_dim = 256 / 512`), proportional RoPE,
//! and custom pre-router MoE branch (`docs/FP_CONTRACT_GEMMA4.md`).

mod batch_decode;
pub(crate) use batch_decode::forward_batch_tokens_selected;

use crate::inkling2::tanh_f32;
use crate::kvcache::{KvCache, KvCacheConfig, KvDims, KvEstimate, KvUse};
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

/// Adjust [`KvEstimate`] for Gemma 4's heterogeneous SWA (`head_dim_swa`, `H_kv_swa`) and global
/// (`head_dim_global`, `H_kv_global`) KV cache layers.
#[allow(clippy::too_many_arguments)]
pub(crate) fn adjust_kv_estimate(
    est: &mut KvEstimate,
    g4: &Gemma4Extra,
    c: &Config,
    dt: Dtype,
    device: Device,
    attn: AttnImpl,
    prompt: usize,
    context: usize,
    reserve: usize,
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
    let swa_dims = KvDims {
        layers: n_swa,
        heads: c.num_heads,
        kv_heads: hkv_swa.max(1),
        head_dim: g4.config.head_dim_swa,
        dt,
        device,
        attn,
    };
    let e_swa = crate::kvcache::estimate_reserved(&swa_dims, prompt, context, reserve, config, usage);
    let swa_scratch = if device == Device::Gpu && g4.config.sliding_window > 0 && config.window.is_none() && config.quant.is_none() {
        let align_pad = if attn == AttnImpl::Flash { 127 } else { 255 };
        let call_max = config.chunk().unwrap_or(if usage == KvUse::PromptThenDecode { prompt } else { context }).max(1);
        let swa_ctx = context.min(g4.config.sliding_window.saturating_add(align_pad).saturating_add(call_max));
        let swa_usage = if prompt > swa_ctx { KvUse::MultiTurn } else { usage };
        crate::kvcache::estimate(&swa_dims, prompt.min(swa_ctx), swa_ctx, config, swa_usage).attention_scratch_bytes
    } else {
        e_swa.attention_scratch_bytes
    };
    let e_glo = crate::kvcache::estimate_reserved(
        &KvDims {
            layers: n_glo,
            heads: c.num_heads,
            kv_heads: hkv_glo.max(1),
            head_dim: g4.config.head_dim_global,
            dt,
            device,
            attn,
        },
        prompt,
        context,
        reserve,
        config,
        usage,
    );
    est.bytes_per_token = (if n_swa > 0 { e_swa.bytes_per_token } else { 0 }) + (if n_glo > 0 { e_glo.bytes_per_token } else { 0 });
    est.bytes = (if n_swa > 0 { e_swa.bytes } else { 0 }) + (if n_glo > 0 { e_glo.bytes } else { 0 });
    est.growth_bytes = (if n_swa > 0 { e_swa.growth_bytes } else { 0 }) + (if n_glo > 0 { e_glo.growth_bytes } else { 0 });
    est.checkpoint_bytes = (if n_swa > 0 { e_swa.checkpoint_bytes } else { 0 }) + (if n_glo > 0 { e_glo.checkpoint_bytes } else { 0 });
    est.transient_bytes = (if n_swa > 0 { e_swa.transient_bytes } else { 0 }).max(if n_glo > 0 { e_glo.transient_bytes } else { 0 });
    est.attention_scratch_bytes = (if n_swa > 0 { swa_scratch } else { 0 })
        .max(if n_glo > 0 { e_glo.attention_scratch_bytes } else { 0 });
    est.peak_bytes = est
        .bytes
        .saturating_add(est.growth_bytes)
        .saturating_add(est.checkpoint_bytes)
        .saturating_add(est.transient_bytes)
        .saturating_add(est.attention_scratch_bytes);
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
    let any_large_hd = g4.layers.iter().any(|l| l.head_dim > 256);
    if (has_swa || any_large_hd)
        && let Some(ca) = cache.as_deref()
        && (ca.config().window.is_some() || ca.config().quant.is_some())
    {
        return Err(Error::Unsupported(
            "Gemma 4 heterogeneous SWA / global-512 attention does not support --kv-window or --kv-quant cache overrides".into(),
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
    let tokens_in = tokens;
    let model_toks = crate::qwen4::mm::model_tokens(model, tokens)?;
    let tokens: &[u32] = &model_toks;
    let emb = model.embed.forward(tokens, dev)?.try_reshape(&[b, t, c.hidden_size])?;
    let dt = emb.dtype();
    let sqrt_d = reference::ops::sqrt(c.hidden_size as f32);
    let mut x = emb
        .try_astype(Dtype::F32)?
        .try_binary(&Array::scalar(sqrt_d, dev)?, BinaryOp::Mul)?
        .try_astype(dt)?;
    // image rows (docs/VISION.md §5.3): projector rows, not scaled, decoded non-causally
    let img_spans = image_spans(model, tokens_in)?;
    if !img_spans.is_empty() {
        if b != 1 {
            return Err(Error::Unsupported("image tokens in a padded multi-sequence Gemma 4 forward".into()));
        }
        x = crate::qwen4::mm::splice_rows(model, tokens_in, &x.try_reshape(&[t, c.hidden_size])?)?.try_reshape(&[b, t, c.hidden_size])?;
    }

    let unit_v_swa = Array::scalar(1.0, dev)?.try_astype(dt)?.try_broadcast_to(&[g4.config.head_dim_swa])?;
    let unit_v_glo = Array::scalar(1.0, dev)?.try_astype(dt)?.try_broadcast_to(&[g4.config.head_dim_global])?;
    let unit_d_f32 = Array::scalar(1.0, dev)?.try_broadcast_to(&[c.hidden_size])?;
    let inv_sqrt_d = Array::scalar(reference::ops::div(1.0, sqrt_d), dev)?;

    let mut new_kv = Vec::with_capacity(n);
    let new_lin = vec![None; n];
    let mut captured: Vec<Option<Array>> = vec![None; n];
    steer::check(&model.steer, n, b)?;
    let add = |a: &Array, b: &Array| a.try_binary(b, BinaryOp::Add);
    let mm = model.effective_matmul();

    for (i, (layer, gl)) in model.layers.iter().zip(&g4.layers).enumerate().take(stop_at + 1) {
        let lora_ad = model.active_adapter();
        let lora = |m: crate::lora::Module| lora_ad.get(i, m);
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
            None => {
                let o = AttnImpl::Exact.attend(&q, &k, &v, 1.0, AttnMask::Causal { offset: off32, window })?;
                image_rows_noncausal(o, &q, &k, &v, &img_spans, offset, window)?
            }
            Some(ca) => {
                let (o, kv) = ca.attend_window_mode(i, &q, &k, &v, 1.0, window, model.attn_impl, model.exec_mode == crate::ExecMode::Fast)?;
                let o = if img_spans.is_empty() {
                    o
                } else {
                    image_rows_noncausal(o, &q, &kv.0.try_slice(2, 0, need)?, &kv.1.try_slice(2, 0, need)?, &img_spans, offset, window)?
                };
                new_kv.push(Some(kv));
                o
            }
        };
        let o = o.try_transpose(&[0, 2, 1, 3])?.try_reshape(&[b, t, c.num_heads * hd])?;
        let yo = crate::lora::linear_adapted(&a.o, &o, lora(M::O), mm)?;
        // `u = x + post_attn_norm(yo)` and the dense branch's pre-FFN norm of `u`: one fused dispatch on a
        // decode row in the Fast tier (the norm pair Muse-Glimmer uses), else the separate ops
        let (u, h_mlp) = match crate::muse::norm_pair(model, &yo, &gl.post_attn_norm, &x, &layer.post_attn_norm)? {
            Some(p) => p,
            None => {
                let u = add(&x, &gl.post_attn_norm.forward(&yo)?)?;
                let h = layer.post_attn_norm.forward(&u)?;
                (u, h)
            }
        };

        // Dense GeGLU branch (Block.mlp)
        let FeedForward::Dense(mlp) = &layer.mlp else {
            return Err(Error::Internal("Gemma 4 Block.mlp must be Dense".into()));
        };
        let act_mlp = if lora(M::Gate).is_none()
            && lora(M::Up).is_none()
            && let Some(fused) = mlp.gate_up.try_fast_gguf_act(&h_mlp, true, mm)?
        {
            fused
        } else {
            let gu = crate::lora::adapt_all(mlp.gate_up.forward_with(&h_mlp, mm)?, &h_mlp, &[lora(M::Gate), lora(M::Up)])?;
            let [yg, yu] = gu.as_slice() else {
                return Err(Error::Internal("gate_up yields two outputs".into()));
            };
            geglu(yg, yu)?
        };
        let yd_mlp = crate::lora::linear_adapted(&mlp.down, &act_mlp, lora(M::Down), mm)?;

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
pub(super) fn run_gemma4_moe(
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
    let a_exp = match (&moe.gate_exps, &moe.up_exps) {
        (Experts::Gguf { w: g }, Experts::Gguf { w: u }) => h2.try_gather_gguf_geglu(&idx, g, u, mm)?,
        _ => {
            let g_exp = moe.gate_exps.forward_with(&h2, &idx, mm)?;
            let u_exp = moe.up_exps.forward_with(&h2, &idx, mm)?;
            geglu(&g_exp, &u_exp)?
        }
    };
    let mut d_exp = moe.down_exps.forward_with(&a_exp, &idx, mm)?;
    if let Some(ds) = &moe.down_exps_scale {
        let idx_flat = idx.try_reshape(&[rows * top_k])?;
        let s_exp = ds.try_reshape(&[ds.size(), 1])?.try_take_rows(&idx_flat)?.try_reshape(&[rows, top_k, 1])?;
        d_exp = d_exp.try_astype(Dtype::F32)?.try_binary(&s_exp, BinaryOp::Mul)?.try_astype(dt)?;
    }
    let combined = combine(&w_route, &d_exp)?;
    moe.post_ffw_norm_2.forward(&combined)?.try_reshape(u.shape())
}

/// The chunk-relative `[start, end)` of each image in `tokens`; an image must lie wholly inside
/// one forward (its rows attend to each other in both directions).
fn image_spans(model: &LlamaModel, tokens: &[u32]) -> Result<Vec<(usize, usize)>> {
    let mut v = Vec::new();
    for (a, e, h) in crate::vision::media::image_runs(tokens)? {
        let n = model.media.as_ref().ok_or_else(|| Error::InvalidArgument(crate::vision::media::NO_PROJECTOR.into()))?.get(h)?.n_tokens();
        if e - a != n {
            return Err(Error::Unsupported("an image split across Gemma 4 forward calls (its block is decoded non-causally)".into()));
        }
        v.push((a, e));
    }
    Ok(v)
}

/// Recompute the attention rows of each image span with the image block visible in both
/// directions (the reference decodes Gemma 4 26B image tokens non-causally): row `r` at kv index
/// `p` sees key `j` iff `j < offset + end` and (`j <= p` or `j` in the image), and, on sliding-window
/// layers, `p - j < window` for `j <= p`. `k` / `v` hold every key `0 .. offset + T`; F32 maths.
fn image_rows_noncausal(o: Array, q: &Array, k: &Array, v: &Array, spans: &[(usize, usize)], offset: usize, window: u32) -> Result<Array> {
    if spans.is_empty() {
        return Ok(o);
    }
    let (t, need, dev) = (q.shape()[2], k.shape()[2], q.device());
    let mut parts = Vec::new();
    let mut prev = 0;
    for &(ra, re) in spans {
        let n = re - ra;
        let mut bias = vec![f32::NEG_INFINITY; n * need];
        for r in 0..n {
            let p = offset + ra + r;
            for j in 0..(offset + re).min(need) {
                let in_window = window == 0 || j > p || p - j < window as usize;
                if (j <= p || j >= offset + ra) && in_window {
                    bias[r * need + j] = 0.0;
                }
            }
        }
        let bias = Array::from_slice(&bias, &[1, 1, n, need], dev)?;
        let rows = crate::bert::ops::bidirectional_attention(&q.try_slice(2, ra, re)?, k, v, 1.0, AttnMask::None, Some(&bias), None)?;
        if ra > prev {
            parts.push(o.try_slice(2, prev, ra)?);
        }
        parts.push(rows);
        prev = re;
    }
    if prev < t {
        parts.push(o.try_slice(2, prev, t)?);
    }
    let refs: Vec<&Array> = parts.iter().collect();
    Array::try_concatenate(&refs, 2)
}
