//! Muse-Glimmer (`general.architecture = "muse-glimmer"`, e.g. `Muse-Glimmer-30B`) decoder forward,
//! 4-norm sandwich, 3:1 SWA + interleaved-RoPE / NoPE schedule, pre-`o_proj` attention output gate,
//! and scaled + `tanh` softcapped vocabulary logits (`docs/FP_CONTRACT_MUSE_GLIMMER.md`).

use crate::linear::sigmoid_f32;
use crate::nn::{KvCache, Linear, LlamaModel, Mixer, RmsNorm};
use crate::steer;
use crate::{Array, AttnImpl, AttnMask, BinaryOp, Dtype, Error, Result};

/// Fixed post-attention / post-FFN RMSNorm epsilon in Muse-Glimmer (`1e-8`,
/// `docs/FP_CONTRACT_MUSE_GLIMMER.md` §2.2).
pub const POST_NORM_EPS: f32 = 1e-8;

/// Muse-Glimmer (`muse-glimmer`) architecture hyper-parameters beyond [`crate::nn::Config`].
#[derive(Clone, Debug, PartialEq)]
pub struct MuseConfig {
    /// Sliding-window width `W` on SWA layers (`2048` on `Muse-Glimmer-30B`; `0`: disabled).
    pub sliding_window: usize,
    /// Per-layer flag (`length == num_layers`): `true` = SWA `sliding_window` + interleaved RoPE,
    /// `false` = full causal attention + NoPE (`rope_pattern == is_swa`).
    pub is_swa: Vec<bool>,
    /// RoPE base frequency on SWA layers (`{arch}.rope.freq_base_swa` if set, else `rope_theta`).
    pub rope_freq_base_swa: f64,
    /// Post-attention and post-FFN RMSNorm epsilon (`1e-8`).
    pub post_norm_eps: f32,
    /// Optional vocabulary output scale (`{arch}.logit_scale`, `0.1961161345` on `Muse-Glimmer-30B`).
    pub logit_scale: Option<f32>,
    /// Final logit `tanh` softcap (`{arch}.final_logit_softcapping`, `20.0` on `Muse-Glimmer-30B`; `0.0`: off).
    pub final_logit_softcapping: f32,
}

/// Per-layer Muse-Glimmer projections and post-branch norms beyond [`crate::nn::Block`].
pub struct MuseLayerExtra {
    /// `blk.{i}.attn_gate.weight` (`model.layers.{i}.self_attn.gate_proj`, `[H * head_dim, D]`);
    /// `None` once fused into `a.qkv` as the 4th output (`[Q, K, V, AttnGate]`).
    pub attn_gate: Option<Linear>,
    /// `blk.{i}.post_attention_norm.weight` (`eps = 1e-8`).
    pub post_attn_norm: RmsNorm,
    /// `blk.{i}.post_ffw_norm.weight` (`eps = 1e-8`).
    pub post_ffn_norm: RmsNorm,
}

/// Extra Muse-Glimmer configuration and per-layer weights attached to [`LlamaModel`].
pub struct MuseExtra {
    pub config: MuseConfig,
    pub layers: Vec<MuseLayerExtra>,
}

/// Differentiable post-`lm_head` logit transform shared by inference (`logits_from_hidden`) and
/// chunked / unchunked training cross-entropy (`lora::train::target_nlls`).
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub(crate) struct HeadPost {
    pub logit_scale: Option<f32>,
    pub final_logit_softcap: f32,
    pub vocab_slice: Option<usize>,
}

impl HeadPost {
    pub fn is_identity(self) -> bool {
        self.logit_scale.is_none() && self.final_logit_softcap <= 0.0 && self.vocab_slice.is_none()
    }

    pub fn apply(self, raw: &Array) -> Result<Array> {
        if self.is_identity() {
            return Ok(raw.clone());
        }
        let dt = raw.dtype();
        let mut out = if self.logit_scale.is_some() || self.final_logit_softcap > 0.0 {
            let mut z = raw.try_astype(Dtype::F32)?;
            if let Some(s) = self.logit_scale {
                z = z.try_binary(&Array::scalar(s, z.device())?, BinaryOp::Mul)?;
            }
            if self.final_logit_softcap > 0.0 {
                z = crate::inkling2::softcap_f32(&z, self.final_logit_softcap)?;
            }
            z.try_astype(dt)?
        } else {
            raw.clone()
        };
        if let Some(v) = self.vocab_slice {
            out = out.try_slice(-1, 0, v)?;
        }
        Ok(out)
    }
}

/// Whether `norm_a`, the add of `x` and `norm_b` over the rows `yo` can be one `FastNormAddNorm` dispatch.
pub(crate) fn can_fuse_norm_pair(model: &LlamaModel, yo: &Array, a: &RmsNorm, x: &Array, b: &RmsNorm) -> bool {
    let (dt, n) = (yo.dtype(), yo.shape().last().copied().unwrap_or(0));
    n > 0
        && model.exec_mode == crate::ExecMode::Fast
        && yo.device() == crate::Device::Gpu
        && yo.size() / n <= crate::array::FAST_NORM_PAIR_MAX_ROWS
        && x.shape() == yo.shape()
        && x.dtype() == dt
        && x.device() == yo.device()
        && [a, b].iter().all(|w| w.weight.shape() == [n] && w.weight.device() == yo.device())
        && a.weight.dtype() == b.weight.dtype()
        && (a.weight.dtype() == dt || a.weight.dtype() == Dtype::F32)
}

/// `(R(x + R(norm_a(yo))), R(norm_b(that)))` as one fused dispatch (Tier T1, `ExecMode::Fast`; see
/// [`can_fuse_norm_pair`]), or `None` for the separate ops.
pub(crate) fn norm_pair(model: &LlamaModel, yo: &Array, a: &RmsNorm, x: &Array, b: &RmsNorm) -> Result<Option<(Array, Array)>> {
    if !can_fuse_norm_pair(model, yo, a, x, b) {
        return Ok(None);
    }
    yo.try_fast_norm_add_norm(&a.weight, x, &b.weight, a.eps, b.eps).map(Some)
}

/// Muse-Glimmer decoder hidden forward returning pre-final-norm `[b * T, hidden_size]`.
pub(crate) fn forward_hidden(
    model: &LlamaModel,
    mu: &MuseExtra,
    tokens: &[u32],
    b: usize,
    cache: Option<&mut KvCache>,
    rope_len: Option<u64>,
) -> Result<Array> {
    Ok(forward_hidden_tapped(model, mu, tokens, b, cache, rope_len, None)?.0)
}

/// Muse-Glimmer decoder hidden forward with optional `(stop_at, tap_mask)` residual tapping for
/// [`LlamaModel::hidden_states_at`] and [`LlamaModel::forward_tapped`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_hidden_tapped(
    model: &LlamaModel,
    mu: &MuseExtra,
    tokens: &[u32],
    b: usize,
    cache: Option<&mut KvCache>,
    rope_len: Option<u64>,
    tap: Option<(usize, &[bool])>,
) -> Result<(Array, Vec<Option<Array>>)> {
    let has_swa = mu.config.sliding_window > 0 && mu.config.is_swa.iter().any(|&s| s);
    if has_swa
        && let Some(ca) = cache.as_deref()
        && (ca.config().window.is_some() || ca.config().quant.is_some())
    {
        return Err(Error::Unsupported(
            "Muse-Glimmer per-layer sliding-window attention does not support --kv-window or --kv-quant cache overrides".into(),
        ));
    }
    let c = &model.config;
    let t = tokens.len() / b;
    let n = model.layers.len();
    if mu.layers.len() != n || mu.config.is_swa.len() != n {
        return Err(Error::Internal("Muse-Glimmer extra layer count mismatch".into()));
    }
    let stop_at = tap.map_or(n.saturating_sub(1), |(s, _)| s);
    let offset = cache.as_deref().map_or(0, KvCache::len);
    let need = offset + t;
    let dev = model.device;
    let off32 = u32::try_from(offset).map_err(|_| Error::Unsupported("context beyond 2^32 tokens".into()))?;
    let swa_w = u32::try_from(mu.config.sliding_window).map_err(|_| Error::Unsupported("sliding_window beyond 2^32".into()))?;
    let end = rope_len.unwrap_or(need as u64);
    let rope_tables = if mu.config.is_swa.iter().any(|&s| s) {
        Some(crate::rope::scaled_tables(off32, t, c.head_dim, mu.config.rope_freq_base_swa, &c.rope_scaling, end, dev)?)
    } else {
        None
    };
    let scale = 1.0 / (c.head_dim as f32).sqrt();

    // Post-embedding parameterless RMSNorm (docs/FP_CONTRACT_MUSE_GLIMMER.md §2.1)
    // Image rows (media ids) replace the embedding rows before the norm, as in the reference graph.
    let emb = if tokens.iter().any(|&t| crate::vision::media::is_media(t)) {
        if b != 1 {
            return Err(Error::Unsupported("image tokens in a batched Muse-Glimmer forward".into()));
        }
        crate::qwen4::mm::embed(model, tokens, dev)?.try_reshape(&[1, t, c.hidden_size])?
    } else {
        model.embed.forward(tokens, dev)?.try_reshape(&[b, t, c.hidden_size])?
    };
    let dt = emb.dtype();
    let unit_emb = Array::scalar(1.0, dev)?.try_astype(dt)?.try_broadcast_to(&[c.hidden_size])?;
    let mut x = emb.try_rms_norm(&unit_emb, c.rms_norm_eps)?;

    let mut new_kv = Vec::with_capacity(n);
    let new_lin = vec![None; n];
    let mut captured: Vec<Option<Array>> = vec![None; n];
    steer::check(&model.steer, n, b)?;
    let add = |a: &Array, b: &Array| a.try_binary(b, BinaryOp::Add);
    // the previous layer's closing norm pair already produced this layer's `input_norm(x)`
    let mut next_h: Option<Array> = None;

    for (i, (layer, ml)) in model.layers.iter().zip(&mu.layers).enumerate().take(stop_at + 1) {
        let lora_ad = model.active_adapter();
        let lora = |m: crate::lora::Module| lora_ad.get(i, m);
        use crate::lora::Module as M;
        let Mixer::Attention(a) = &layer.mixer else {
            return Err(Error::Internal("Muse-Glimmer layer has non-attention mixer".into()));
        };
        let h = match next_h.take() {
            Some(h) => h,
            None => layer.input_norm.forward(&x)?,
        };
        let qkv_raw = a.qkv.forward_with(&h, model.effective_matmul())?;
        let (yq, yk, yv, fused_gate) = if qkv_raw.len() == 4 {
            let mut qkv = crate::lora::adapt_all(
                qkv_raw,
                &h,
                &[lora(M::Q), lora(M::K), lora(M::V), lora(M::AttnGate)],
            )?;
            let g_raw = qkv.pop().ok_or_else(|| Error::Internal("qkv_gate yields four outputs".into()))?;
            let [yq, yk, yv]: [Array; 3] = qkv
                .try_into()
                .map_err(|_| Error::Internal("qkv_gate yields four outputs".into()))?;
            (yq, yk, yv, Some(g_raw))
        } else {
            let qkv = crate::lora::adapt_all(qkv_raw, &h, &[lora(M::Q), lora(M::K), lora(M::V)])?;
            let [yq, yk, yv]: [Array; 3] = qkv
                .try_into()
                .map_err(|_| Error::Internal("qkv yields three outputs".into()))?;
            (yq, yk, yv, None)
        };

        let heads = |y: &Array, nh: usize, norm: &Option<RmsNorm>| -> Result<Array> {
            let y = y.try_reshape(&[b, t, nh, c.head_dim])?;
            let y = match norm {
                Some(nm) => nm.forward(&y)?,
                None => y,
            };
            y.try_transpose(&[0, 2, 1, 3])
        };
        let mut q = heads(&yq, c.num_heads, &a.q_norm)?;
        let mut k = heads(&yk, c.num_kv_heads, &a.k_norm)?;
        let v = heads(&yv, c.num_kv_heads, &None)?;

        let is_swa = mu.config.is_swa[i];
        let window = if is_swa { swa_w } else { 0 };
        if is_swa
            && let Some((cos, sin)) = &rope_tables
        {
            q = q.try_rope(cos, sin, true)?;
            k = k.try_rope(cos, sin, true)?;
        }

        // Pre-o_proj sigmoid attention gate from pre-attention normed `h` (§2.2 step 5)
        let g_raw = match fused_gate {
            Some(g) => g,
            None => {
                let ag = ml.attn_gate.as_ref().ok_or_else(|| Error::Internal("Muse attn_gate missing".into()))?;
                let [g] = crate::lora::adapt_all(
                    vec![ag.forward_with(&h, model.effective_matmul())?],
                    &h,
                    &[lora(M::AttnGate)],
                )?
                .try_into()
                .map_err(|_| Error::Internal("attn_gate yields one output".into()))?;
                g
            }
        };
        // One-row decode in the Fast tier: the gate folds into the split-K reduce (`FastFlashDecodeGated`)
        let folded = match cache.as_deref() {
            Some(ca) if model.exec_mode == crate::ExecMode::Fast && b == 1 && t == 1 && g_raw.dtype() == q.dtype() => {
                ca.attend_gated_decode(i, &q, &k, &v, scale, window, model.attn_impl, &g_raw)?
            }
            _ => None,
        };
        let o_gated = if let Some((o_g, kv)) = folded {
            new_kv.push(Some(kv));
            o_g
        } else {
            let o = match cache.as_deref() {
                None => AttnImpl::Exact.attend(&q, &k, &v, scale, AttnMask::Causal { offset: off32, window })?,
                Some(ca) => {
                    let (o, kv) = ca.attend_window_mode(i, &q, &k, &v, scale, window, model.attn_impl, model.exec_mode == crate::ExecMode::Fast)?;
                    new_kv.push(Some(kv));
                    o
                }
            };
            let o = o.try_transpose(&[0, 2, 1, 3])?.try_reshape(&[b, t, c.num_heads * c.head_dim])?;
            let gate = sigmoid_f32(&g_raw.try_astype(Dtype::F32)?)?.try_astype(dt)?;
            o.try_binary(&gate, BinaryOp::Mul)?
        };

        let yo = crate::lora::linear_adapted(&a.o, &o_gated, lora(M::O), model.effective_matmul())?;
        // Pre-FFN norm (`layer.post_attn_norm` holds `blk.{i}.ffn_norm.weight`, eps = 1e-5),
        // SwiGLU FFN, and post-FFN norm (`ml.post_ffn_norm`, eps = 1e-8) (§2.2 step 7)
        let (x1, h_ffn) = match norm_pair(model, &yo, &ml.post_attn_norm, &x, &layer.post_attn_norm)? {
            Some(p) => p,
            None => {
                let x1 = add(&x, &ml.post_attn_norm.forward(&yo)?)?;
                let h_ffn = layer.post_attn_norm.forward(&x1)?;
                (x1, h_ffn)
            }
        };
        let yf = crate::lora::feed_forward(model, i, layer, &h_ffn)?;
        // the next layer's input norm joins this layer's closing norm and add when nothing reads `x` in between
        let chain = i < stop_at && model.steer.is_none() && tap.is_none();
        x = match chain.then(|| norm_pair(model, &yf, &ml.post_ffn_norm, &x1, &model.layers[i + 1].input_norm)).transpose()?.flatten() {
            Some((x2, h)) => {
                next_h = Some(h);
                x2
            }
            None => add(&x1, &ml.post_ffn_norm.forward(&yf)?)?,
        };
        x = steer::hook(&model.steer, i, x, offset, end as usize)?;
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
