//! Llama 4 (`general.architecture = "llama4"`, Scout & Maverick) iRoPE decoder forward and
//! per-frequency RoPE table helper (docs/FP_CONTRACT_LLAMA4.md).

use crate::nn::{KvCache, LlamaModel, Mixer, RmsNorm};
use crate::qwen4::{append_kv_4d, sparse_gqa_attention};
use crate::steer;
use crate::{Array, AttnImpl, AttnMask, BinaryOp, Device, Dtype, Error, Result};

/// Llama 4 (`llama4`) iRoPE and attention temperature hyper-parameters.
#[derive(Clone, Debug, PartialEq)]
pub struct Llama4Config {
    /// Every `no_rope_layer_step`-th layer (`(i + 1) % step == 0`) skips RoPE and uses full
    /// causal attention with temperature scaling (`0`: every layer uses RoPE).
    pub no_rope_layer_step: usize,
    /// Disjoint chunked local attention size on RoPE layers (`8192` on Scout/Maverick; `0`: full).
    pub attn_chunk_size: usize,
    /// Post-RoPE parameterless Q/K RMSNorm (`true` on Scout 16E, `false` on Maverick 128E).
    pub use_qk_norm: bool,
    /// Temperature scaling floor divisor (`8192`) on NoPE layers.
    pub attn_temp_floor_scale: usize,
    /// Temperature scaling slope (`0.1`) on NoPE layers.
    pub attn_temp_scale: f32,
}

/// Extra Llama 4 configuration and optional `rope_freqs.weight` attached to [`LlamaModel`].
pub struct Llama4Extra {
    pub config: Llama4Config,
    /// Precomputed per-frequency RoPE denominators (`rope_freqs.weight`, `[head_dim / 2]` f32).
    pub rope_freqs: Option<Vec<f32>>,
}

/// RoPE cos/sin tables `[t, dims / 2]` with optional per-frequency `rope_freqs` denominators
/// (`inv_freq[j] /= rope_freqs[j]`, docs/FP_CONTRACT_LLAMA4.md §1.1).
#[allow(clippy::too_many_arguments)]
pub fn scaled_tables_with_freqs(
    offset: u32,
    t: usize,
    dims: usize,
    base: f64,
    scaling: &crate::rope::Scaling,
    rope_freqs: Option<&[f32]>,
    seq_len: u64,
    device: Device,
) -> Result<(Array, Array)> {
    let Some(ff) = rope_freqs else {
        return crate::rope::scaled_tables(offset, t, dims, base, scaling, seq_len, device);
    };
    if dims == 0 || !dims.is_multiple_of(2) || ff.len() != dims / 2 {
        return Err(Error::InvalidArgument(format!("rope_freqs length {} != rotary_dim / 2 ({})", ff.len(), dims / 2)));
    }
    crate::rope::check_dims(scaling, dims)?;
    let mut inv = reference::rope::inv_freq(dims, base, scaling, seq_len);
    for (iv, &f) in inv.iter_mut().zip(ff) {
        let fd = f64::from(f);
        if !(fd.is_finite() && fd > 0.0) {
            return Err(Error::Format(format!("rope_freqs entry {f} must be finite and > 0")));
        }
        *iv /= fd;
    }
    crate::rope::upload(offset, t, &inv, 1.0, scaling.attention_factor(), device)
}

/// Attention temperature factor on NoPE layers at absolute position `pos`
/// (docs/FP_CONTRACT_LLAMA4.md §1.3): `1.0 + attn_scale * log_f32(floor((pos + 1) / floor_scale) + 1)`.
pub fn nope_temp_scale(pos: usize, floor_scale: usize, attn_scale: f32) -> f32 {
    if floor_scale == 0 {
        return 1.0;
    }
    let bucket = ((pos as f32 + 1.0) / (floor_scale as f32)).floor() + 1.0;
    reference::ops::add(1.0, reference::ops::mul(attn_scale, reference::math::log_f32(bucket)))
}

fn chunked_causal_mask(b: usize, t_q: usize, t_k: usize, offset: usize, chunk: usize, dt: Dtype, dev: Device) -> Result<Array> {
    let mut m = vec![f32::NEG_INFINITY; t_q * t_k];
    for r in 0..t_q {
        let p = offset + r;
        let lo = (p / chunk) * chunk;
        for j in lo..=p.min(t_k.saturating_sub(1)) {
            m[r * t_k + j] = 0.0;
        }
    }
    Array::from_slice(&m, &[1, t_q, t_k], dev)?.try_astype(dt)?.try_broadcast_to(&[b, t_q, t_k])
}

/// Llama 4 decoder hidden forward returning pre-final-norm `[b * T, hidden_size]`.
pub(crate) fn forward_hidden(
    model: &LlamaModel,
    l4: &Llama4Extra,
    tokens: &[u32],
    b: usize,
    cache: Option<&mut KvCache>,
    rope_len: Option<u64>,
) -> Result<Array> {
    let c = &model.config;
    let t = tokens.len() / b;
    let n = model.layers.len();
    let offset = cache.as_deref().map_or(0, KvCache::len);
    let need = offset + t;
    let dev = model.device;
    let off32 = u32::try_from(offset).map_err(|_| Error::Unsupported("context beyond 2^32 tokens".into()))?;
    let end = rope_len.unwrap_or(need as u64);
    let (cos, sin) = scaled_tables_with_freqs(off32, t, c.head_dim, c.rope_theta, &c.rope_scaling, l4.rope_freqs.as_deref(), end, dev)?;
    let scale = 1.0 / (c.head_dim as f32).sqrt();
    let causal_mask = AttnMask::Causal { offset: off32, window: 0 };

    let mut x = model.embed.forward(tokens, dev)?.try_reshape(&[b, t, c.hidden_size])?;
    let dt = x.dtype();
    let unit_qk = Array::scalar(1.0, dev)?.try_astype(dt)?.try_broadcast_to(&[c.head_dim])?;
    let temp_arr = if l4.config.no_rope_layer_step > 0 && l4.config.attn_temp_floor_scale > 0 && need >= l4.config.attn_temp_floor_scale {
        let vals: Vec<f32> = (0..t).map(|r| nope_temp_scale(offset + r, l4.config.attn_temp_floor_scale, l4.config.attn_temp_scale)).collect();
        Some(Array::from_slice(&vals, &[1, 1, t, 1], dev)?.try_astype(dt)?)
    } else {
        None
    };

    let mut new_kv = Vec::with_capacity(n);
    let new_lin = vec![None; n];
    steer::check(&model.steer, n, b)?;
    let add = |a: &Array, b: &Array| a.try_binary(b, BinaryOp::Add);

    for (i, layer) in model.layers.iter().enumerate() {
        let lora = |m: crate::lora::Module| model.adapter.as_ref().and_then(|ad| ad.get(i, m));
        use crate::lora::Module as M;
        let Mixer::Attention(a) = &layer.mixer else {
            return Err(Error::Internal("Llama 4 layer has non-attention mixer".into()));
        };
        let h = layer.input_norm.forward(&x)?;
        let qkv = crate::lora::adapt_all(a.qkv.forward(&h)?, &h, &[lora(M::Q), lora(M::K), lora(M::V)])?;
        let [yq, yk, yv] = qkv.as_slice() else { return Err(Error::Internal("qkv yields three outputs".into())) };

        let heads = |y: &Array, nh: usize, norm: &Option<RmsNorm>| -> Result<Array> {
            let y = y.try_reshape(&[b, t, nh, c.head_dim])?;
            let y = match norm {
                Some(nm) => nm.forward(&y)?,
                None => y,
            };
            y.try_transpose(&[0, 2, 1, 3])
        };
        let mut q = heads(yq, c.num_heads, &a.q_norm)?;
        let mut k = heads(yk, c.num_kv_heads, &a.k_norm)?;
        let v = heads(yv, c.num_kv_heads, &None)?;

        let use_rope = l4.config.no_rope_layer_step == 0 || !(i + 1).is_multiple_of(l4.config.no_rope_layer_step);
        if use_rope {
            q = q.try_rope(&cos, &sin, true)?;
            k = k.try_rope(&cos, &sin, true)?;
            if l4.config.use_qk_norm {
                q = q.try_rms_norm(&unit_qk, c.rms_norm_eps)?;
                k = k.try_rms_norm(&unit_qk, c.rms_norm_eps)?;
            }
        } else if let Some(tp) = &temp_arr {
            q = q.try_binary(tp, BinaryOp::Mul)?;
        }

        let chunk_sz = if use_rope { l4.config.attn_chunk_size } else { 0 };
        let o = if chunk_sz > 0 && need > chunk_sz {
            let sm = chunked_causal_mask(b, t, need, offset, chunk_sz, dt, dev)?;
            match cache.as_deref() {
                None => sparse_gqa_attention(&q, &k, &v, scale, &sm)?,
                Some(ca) => {
                    if ca.poisoned {
                        return Err(Error::Unsupported("this KV cache was left inconsistent by a failed forward whose rollback also failed: start a new cache".into()));
                    }
                    if ca.config().window.is_some() || ca.config().quant.is_some() || model.attn_impl == AttnImpl::Flash {
                        return Err(Error::Unsupported("Llama 4 chunked iRoPE past 8192 tokens requires exact unquantised full KV cache".into()));
                    }
                    let target = ca.config().rows_at(need);
                    let (kn, vn) = (ca.store_rows(&k)?, ca.store_rows(&v)?);
                    let (pk, pv) = ca.stores(i).map_or((None, None), |(ak, av)| (Some(ak), Some(av)));
                    let (kb, vb) = (append_kv_4d(pk, &kn, offset, target)?, append_kv_4d(pv, &vn, offset, target)?);
                    let ku = crate::kvcache::store::widened(&kb.try_slice(2, 0, need)?, dt)?;
                    let vu = crate::kvcache::store::widened(&vb.try_slice(2, 0, need)?, dt)?;
                    new_kv.push(Some((kb, vb)));
                    sparse_gqa_attention(&q, &ku, &vu, scale, &sm)?
                }
            }
        } else {
            match cache.as_deref() {
                None => AttnImpl::Exact.attend(&q, &k, &v, scale, causal_mask)?,
                Some(ca) => {
                    let (o, kv) = ca.attend(i, &q, &k, &v, scale, model.attn_impl)?;
                    new_kv.push(Some(kv));
                    o
                }
            }
        };

        let o = o.try_transpose(&[0, 2, 1, 3])?.try_reshape(&[b, t, c.num_heads * c.head_dim])?;
        let [yo] = crate::lora::adapt_all(vec![a.o.forward(&o)?], &o, &[lora(M::O)])?.try_into().map_err(|_| Error::Internal("o yields one output".into()))?;
        x = add(&x, &yo)?;
        let yd = crate::lora::feed_forward(model, i, layer, &layer.post_attn_norm.forward(&x)?)?;
        x = add(&x, &yd)?;
        x = steer::hook(&model.steer, i, x, offset, end as usize)?;
    }
    if let Some(ca) = cache {
        ca.commit(new_kv, new_lin, t);
    }
    x.try_reshape(&[b * t, c.hidden_size])
}
