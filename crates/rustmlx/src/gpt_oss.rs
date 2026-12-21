//! gpt-oss (`general.architecture = "gpt-oss"`, OpenAI gpt-oss-20b / -120b) decoder forward,
//! mirroring the GGUF reference's `llm_build_openai_moe`:
//!
//! - attention: biased q/k/v/o projections, NEOX RoPE (YaRN from `rope.scaling.*`), scale
//!   `1/sqrt(head_dim)`, a learned per-head sink logit `s_h` (`blk.N.attn_sinks.weight`) joining
//!   every softmax with a zero value row, and sliding-window (`attention.sliding_window`, 128)
//!   attention on even layers / full causal attention on odd layers;
//! - MoE FFN: biased router, top-k on the raw logits, softmax over the k selected logits
//!   (`SOFTMAX_WEIGHT` gating), biased gate/up/down experts, and the clamped `swiglu_oai`
//!   activation `(min(g, L) * sigmoid(alpha * min(g, L))) * (clamp(u, -L, L) + 1)`.
//!
//! The sink is carried by `Prim::RelSinkAttention`'s zero-sink softmax: with a constant
//! relative table `-s_h`, `softmax([0, x_i - s_h]) == softmax([s_h, x_i])` on the key columns.

use crate::kvcache::KvCache;
use crate::moe::{Experts, combine};
use crate::nn::{FeedForward, LlamaModel, Mixer};
use crate::{Array, BinaryOp, Dtype, Error, MatmulImpl, Result};

/// `swiglu_oai` alpha (the GGUF reference's `LLM_FFN_SWIGLU_OAI_MOE`, `1.702f`).
pub const SWIGLU_OAI_ALPHA: f32 = 1.702;
/// `swiglu_oai` clamp limit (`7.0f`).
pub const SWIGLU_OAI_LIMIT: f32 = 7.0;

/// gpt-oss hyper-parameters beyond [`crate::nn::Config`].
#[derive(Clone, Debug, PartialEq)]
pub struct GptOssConfig {
    /// Keys visible to a sliding-window layer (the query's own position included).
    pub sliding_window: usize,
    /// Layer `i` is a sliding-window layer (`i % 2 == 0` in the GGUF reference).
    pub is_swa: Vec<bool>,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub expert_intermediate_size: usize,
}

/// Per-layer tensors beyond [`crate::nn::Block`] (whose `mlp` is a [`crate::moe::SparseMoe`]
/// holding the router with its bias and the three expert stacks).
pub struct GptOssLayerExtra {
    /// `blk.N.attn_sinks.weight` (`F32 [H]`).
    pub sinks: Array,
    /// `blk.N.ffn_{gate,up,down}_exps.bias` (`[E, F]`, `[E, F]`, `[E, D]`), in the activation dtype.
    pub gate_bias: Array,
    pub up_bias: Array,
    pub down_bias: Array,
}

/// gpt-oss configuration and per-layer tensors on [`LlamaModel`].
pub struct GptOssExtra {
    pub config: GptOssConfig,
    pub layers: Vec<GptOssLayerExtra>,
}

/// `R_dt(swiglu_oai(f32(gate), f32(up)))`: `x = min(g, L)`, `y = max(min(u, L), -L)`,
/// `(x / (1 + exp(-(alpha * x)))) * (y + 1)` (the GGUF reference's `ggml_swiglu_oai` op order).
pub fn swiglu_oai(gate: &Array, up: &Array, alpha: f32, limit: f32) -> Result<Array> {
    let dt = gate.dtype();
    let dev = gate.device();
    let s = |v: f32| Array::scalar(v, dev);
    let x = gate.try_astype(Dtype::F32)?.try_binary(&s(limit)?, BinaryOp::Minimum)?;
    let y = up.try_astype(Dtype::F32)?.try_binary(&s(limit)?, BinaryOp::Minimum)?.try_binary(&s(-limit)?, BinaryOp::Maximum)?;
    let e = s(alpha)?.try_binary(&x, BinaryOp::Mul)?.try_neg()?.try_exp()?;
    let glu = x.try_binary(&s(1.0)?.try_binary(&e, BinaryOp::Add)?, BinaryOp::Div)?;
    glu.try_binary(&y.try_binary(&s(1.0)?, BinaryOp::Add)?, BinaryOp::Mul)?.try_astype(dt)
}

/// gpt-oss routing over `logits` (`[T, E]`): `top_k` of the f32 logits (indices in ascending
/// order) and the softmax over the selected logits, rounded to `dt`.
pub fn route_softmax_selected(logits: &Array, top_k: usize, dt: Dtype) -> Result<(Array, Array)> {
    let l32 = logits.try_astype(Dtype::F32)?;
    let idx = l32.try_top_k(top_k)?;
    let w = l32.try_gather_last(&idx)?.try_softmax(-1)?.try_astype(dt)?;
    Ok((idx, w))
}

/// `y [T, k, N] + bias[idx]` with `bias [E, N]`.
pub(crate) fn add_expert_bias(y: &Array, bias: &Array, idx: &Array) -> Result<Array> {
    let &[t, k, n] = y.shape() else {
        return Err(Error::Internal(format!("expert output {:?} is not [T, k, N]", y.shape())));
    };
    let b = bias.try_take_rows(&idx.try_reshape(&[t * k])?)?.try_reshape(&[t, k, n])?;
    y.try_binary(&b.try_astype(y.dtype())?, BinaryOp::Add)
}

/// The MoE FFN of one layer on `h` (`[rows, D]`): `[rows, D]`.
fn moe_ffn(model: &LlamaModel, layer: usize, ex: &GptOssLayerExtra, h: &Array, top_k: usize, mm: MatmulImpl) -> Result<Array> {
    let FeedForward::Moe(moe) = &model.layers[layer].mlp else {
        return Err(Error::Internal("gpt-oss layer mlp must be a sparse MoE".into()));
    };
    let (rows, d) = (h.shape()[0], h.shape()[1]);
    let logits = moe.router.forward_with(h, mm)?;
    let (idx, w) = route_softmax_selected(&logits, top_k, h.dtype())?;
    let hb = h.try_reshape(&[rows, 1, d])?.try_broadcast_to(&[rows, top_k, d])?;
    let a = match (mm, &moe.gate, &moe.up) {
        (MatmulImpl::Fast, Experts::Gguf { w: gw }, Experts::Gguf { w: uw }) => {
            hb.try_fast_gather_gguf_swiglu_oai(
                &idx,
                gw,
                uw,
                &ex.gate_bias,
                &ex.up_bias,
                SWIGLU_OAI_ALPHA,
                SWIGLU_OAI_LIMIT,
            )?
        }
        _ => {
            let g = add_expert_bias(&moe.gate.forward_with(&hb, &idx, mm)?, &ex.gate_bias, &idx)?;
            let u = add_expert_bias(&moe.up.forward_with(&hb, &idx, mm)?, &ex.up_bias, &idx)?;
            swiglu_oai(&g, &u, SWIGLU_OAI_ALPHA, SWIGLU_OAI_LIMIT)?
        }
    };
    let y = match (mm, &moe.down) {
        (MatmulImpl::Fast, Experts::Gguf { w: dw }) => {
            a.try_fast_gather_gguf_matmul_bias(&idx, dw, &ex.down_bias)?
        }
        _ => add_expert_bias(&moe.down.forward_with(&a, &idx, mm)?, &ex.down_bias, &idx)?,
    };
    combine(&w, &y)
}

/// The expert stacks of a gpt-oss layer (tests, diagnostics).
pub fn layer_experts(model: &LlamaModel, layer: usize) -> Option<[&Experts; 3]> {
    match &model.layers.get(layer)?.mlp {
        FeedForward::Moe(m) => Some([&m.gate, &m.up, &m.down]),
        FeedForward::Dense(_) => None,
    }
}

/// gpt-oss decoder hidden forward returning pre-final-norm `[b * T, hidden_size]`.
pub(crate) fn forward_hidden(model: &LlamaModel, go: &GptOssExtra, tokens: &[u32], b: usize, cache: Option<&mut KvCache>, rope_len: Option<u64>) -> Result<Array> {
    Ok(forward_hidden_tapped(model, go, tokens, b, cache, rope_len, None)?.0)
}

/// gpt-oss decoder hidden forward with optional `(stop_at, tap_mask)` residual tapping for
/// [`LlamaModel::hidden_states_at`] and [`LlamaModel::forward_tapped`]: the tapped tensor of
/// block `i` is its post-block residual after the [`LlamaModel::steer`] hook (`[b * T, D]`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_hidden_tapped(
    model: &LlamaModel,
    go: &GptOssExtra,
    tokens: &[u32],
    b: usize,
    cache: Option<&mut KvCache>,
    rope_len: Option<u64>,
    tap: Option<(usize, &[bool])>,
) -> Result<(Array, Vec<Option<Array>>)> {
    if let Some(ca) = cache.as_deref() {
        if ca.config().window.is_some() || ca.config().quant.is_some() {
            return Err(Error::Unsupported("gpt-oss sink attention does not support --kv-window or --kv-quant cache overrides".into()));
        }
        if ca.poisoned {
            return Err(Error::Unsupported("this KV cache was left inconsistent by a failed forward whose rollback also failed: start a new cache".into()));
        }
    }
    if model.active_adapter().is_some() {
        return Err(Error::Unsupported("LoRA adapters are not yet supported on gpt-oss models".into()));
    }
    let c = &model.config;
    let (n, t, dev) = (model.layers.len(), tokens.len() / b, model.device);
    if go.layers.len() != n || go.config.is_swa.len() != n {
        return Err(Error::Internal("gpt-oss extra layer count mismatch".into()));
    }
    let offset = cache.as_deref().map_or(0, KvCache::len);
    let need = offset + t;
    let off32 = u32::try_from(offset).map_err(|_| Error::Unsupported("context beyond 2^32 tokens".into()))?;
    let swa_w = u32::try_from(go.config.sliding_window).map_err(|_| Error::Unsupported("sliding_window beyond 2^32".into()))?;
    let end = rope_len.unwrap_or(need as u64);
    let (cos, sin) = crate::rope::scaled_tables(off32, t, c.head_dim, c.rope_theta, &c.rope_scaling, end, dev)?;
    let (h, hkv, hd) = (c.num_heads, c.num_kv_heads, c.head_dim);
    let mm = model.effective_matmul();
    let fast_attn = model.exec_mode == crate::ExecMode::Fast && (t >= 16 || t <= 4); // decode (t <= 4) takes the split-K rel-sink kernel; 5..15 keeps the differentiable exact prim

    let mut x = model.embed.forward(tokens, dev)?.try_reshape(&[b, t, c.hidden_size])?;
    let dt = x.dtype();
    let mut new_kv = Vec::with_capacity(n);
    let stop_at = tap.map_or(n.saturating_sub(1), |(s, _)| s);
    let mut captured: Vec<Option<Array>> = vec![None; n];
    crate::steer::check(&model.steer, n, b)?;
    for (i, (layer, ex)) in model.layers.iter().zip(&go.layers).enumerate().take(stop_at + 1) {
        let Mixer::Attention(a) = &layer.mixer else {
            return Err(Error::Internal("gpt-oss layer has a non-attention mixer".into()));
        };
        let hn = layer.input_norm.forward(&x)?;
        let qkv = a.qkv.forward_with(&hn, mm)?;
        let [yq, yk, yv] = qkv.as_slice() else {
            return Err(Error::Internal("gpt-oss qkv yields three outputs".into()));
        };
        let q = yq.try_reshape(&[b, t, h, hd])?.try_transpose(&[0, 2, 1, 3])?.try_rope(&cos, &sin, false)?;
        let k = yk.try_reshape(&[b, t, hkv, hd])?.try_transpose(&[0, 2, 1, 3])?.try_rope(&cos, &sin, false)?;
        let v = yv.try_reshape(&[b, t, hkv, hd])?.try_transpose(&[0, 2, 1, 3])?;
        // constant relative table -s_h ([B, H, T, 2]: extent 1, every bucket the same)
        let rel = ex.sinks.try_neg()?.try_reshape(&[1, h, 1, 1])?.try_broadcast_to(&[b, h, t, 2])?;
        let window = if go.config.is_swa[i] { swa_w } else { 0 };
        let attend = |kb: &Array, vb: &Array, tk: usize| {
            if fast_attn {
                crate::inkling2::try_fast_rel_sink_attention(&q, kb, vb, &rel, tk, off32, window, 1)
            } else {
                crate::inkling2::try_rel_sink_attention(&q, kb, vb, &rel, tk, off32, window, 1)
            }
        };
        let o = match cache.as_deref() {
            None => attend(&k, &v, t)?,
            Some(ca) => {
                let (kb, vb) = ca.append_kv_raw(i, &k, &v)?;
                let o = attend(&kb, &vb, need)?;
                new_kv.push(Some((kb, vb)));
                o
            }
        };
        let o = o.try_transpose(&[0, 2, 1, 3])?.try_reshape(&[b, t, h * hd])?;
        let u = x.try_binary(&a.o.forward_with(&o, mm)?, BinaryOp::Add)?;
        let h2 = layer.post_attn_norm.forward(&u)?.try_reshape(&[b * t, c.hidden_size])?;
        let y = moe_ffn(model, i, ex, &h2, go.config.num_experts_per_tok, mm)?;
        x = u.try_binary(&y.try_reshape(&[b, t, c.hidden_size])?.try_astype(dt)?, BinaryOp::Add)?;
        x = crate::steer::hook(&model.steer, i, x, offset, end as usize)?;
        if let Some((_, mask)) = tap
            && mask[i]
        {
            captured[i] = Some(x.try_reshape(&[b * t, c.hidden_size])?);
        }
    }
    if let Some(ca) = cache {
        ca.commit(new_kv, vec![None; n], t);
    }
    Ok((x.try_reshape(&[b * t, c.hidden_size])?, captured))
}
