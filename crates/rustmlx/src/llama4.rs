//! Llama 4 (`general.architecture = "llama4"`, Scout & Maverick) iRoPE decoder forward and
//! per-frequency RoPE table helper (docs/FP_CONTRACT_LLAMA4.md).

use crate::nn::{KvCache, LlamaModel, Mixer, RmsNorm};
use crate::qwen4::append_kv_4d;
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
#[derive(Clone, Debug, PartialEq)]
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
    if !(base.is_finite() && base > 1.0) {
        return Err(Error::InvalidArgument(format!("rope base {base} must be finite and > 1")));
    }
    crate::rope::check_dims(scaling, dims)?;
    let mut inv = reference::rope::inv_freq(dims, base, scaling, seq_len);
    for (iv, &f) in inv.iter_mut().zip(ff) {
        let fd = f64::from(f);
        if fd.is_infinite() && fd.is_sign_positive() {
            *iv = 0.0;
            continue;
        }
        if !(fd.is_finite() && fd > 0.0) {
            return Err(Error::Format(format!("rope_freqs entry {f} must be finite and > 0")));
        }
        *iv /= fd;
    }
    if inv.contains(&0.0) {
        let amp = scaling.attention_factor();
        if !(amp.is_finite() && amp > 0.0) {
            return Err(Error::InvalidArgument(format!("rope attention factor {amp} must be finite and > 0")));
        }
        if let Some((j, &x)) = inv.iter().enumerate().find(|&(_, &x)| !(x.is_finite() && x >= 0.0)) {
            return Err(Error::InvalidArgument(format!("rope inverse frequency {j} is {x}: must be finite and >= 0")));
        }
        let max_inv = inv.iter().fold(0.0f64, |m, &x| if x > m { x } else { m });
        let last = if t == 0 { 0.0 } else { offset as f64 + (t - 1) as f64 };
        let angle = last * max_inv;
        if !(angle.is_finite() && angle <= reference::rope::SIN_COS_MAX_ARG) {
            return Err(Error::InvalidArgument("rope angle out of range".into()));
        }
        let (c, s) = reference::rope::tables_from_inv_freq(offset, t, &inv, 1.0, amp);
        let half = inv.len();
        return Ok((Array::from_slice(&c, &[t, half], device)?, Array::from_slice(&s, &[t, half], device)?));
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

/// Exact disjoint-chunked local causal attention over `[offset .. offset + t_q)` with chunk span
/// `chunk`: each chunk `c` attends only to keys `[c * chunk .. min((c + 1) * chunk, need))` via
/// fused `AttnImpl::Exact` (zero mask/score tensor explosion, bounded `<= chunk` widened K/V slice;
/// docs/FP_CONTRACT_LLAMA4.md §1.2).
#[allow(clippy::too_many_arguments)]
fn attend_disjoint_chunks(
    q: &Array,
    k_store: &Array,
    v_store: &Array,
    scale: f32,
    offset: usize,
    chunk: usize,
    dt: Dtype,
    fast_attn: bool,
) -> Result<Array> {
    let t_q = q.shape()[2];
    let d = q.shape()[3];
    let need = offset + t_q;
    let first_c = offset / chunk;
    let last_c = (need - 1) / chunk;
    let mut parts = Vec::with_capacity(last_c - first_c + 1);
    for ch in first_c..=last_c {
        let c_start = ch * chunk;
        let c_end = ((ch + 1) * chunk).min(need);
        let q_lo = c_start.saturating_sub(offset);
        let q_hi = c_end - offset;
        let local_off = u32::try_from(offset + q_lo - c_start).map_err(|_| Error::Unsupported("chunk offset beyond 2^32".into()))?;
        let q_sub = if q_lo == 0 && q_hi == t_q { q.clone() } else { q.try_slice(2, q_lo, q_hi)? };
        let ks = k_store.try_slice(2, c_start, c_end)?;
        let vs = v_store.try_slice(2, c_start, c_end)?;
        let ku = if ks.dtype() == dt { ks } else { crate::kvcache::store::widened(&ks, dt)? };
        let vu = if vs.dtype() == dt { vs } else { crate::kvcache::store::widened(&vs, dt)? };
        let mask = AttnMask::Causal { offset: local_off, window: 0 };
        let use_t1 = fast_attn
            && q_sub.device() == crate::Device::Gpu
            && matches!(d, 64 | 128 | 256 | 512)
            && (crate::eval::params::use_t1_flash_prefill(q_sub.shape()[2])
                || crate::eval::params::use_t1_flash_decode(q_sub.shape()[2], ku.shape()[2], false));
        let part = if use_t1 {
            Array::try_fast_flash_attention(&q_sub, &ku, &vu, scale, mask)?
        } else {
            AttnImpl::Exact.attend(&q_sub, &ku, &vu, scale, mask)?
        };
        parts.push(part);
    }
    if parts.len() == 1 {
        Ok(parts.swap_remove(0))
    } else {
        let refs: Vec<&Array> = parts.iter().collect();
        Array::try_concatenate(&refs, 2)
    }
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
    Ok(forward_hidden_tapped(model, l4, tokens, b, cache, rope_len, None)?.0)
}

/// Llama 4 decoder hidden forward with optional `(stop_at, tap_mask, pre_mlp)` tapping for
/// [`LlamaModel::hidden_states_at`] and [`LlamaModel::forward_tapped`] (post-block residual), or,
/// with `pre_mlp`, the MoE routing probes' pre-MLP normed state `post_attn_norm(x_mid)` (the
/// forward then stops after block `stop_at`'s capture).
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_hidden_tapped(
    model: &LlamaModel,
    l4: &Llama4Extra,
    tokens: &[u32],
    b: usize,
    cache: Option<&mut KvCache>,
    rope_len: Option<u64>,
    tap: Option<(usize, &[bool], bool)>,
) -> Result<(Array, Vec<Option<Array>>)> {
    if l4.config.attn_chunk_size > 0 {
        if model.attn_impl == AttnImpl::Flash {
            return Err(Error::Unsupported("Llama 4 chunked iRoPE does not support AttnImpl::Flash".into()));
        }
        if let Some(ca) = cache.as_deref()
            && (ca.config().window.is_some() || ca.config().quant.is_some())
        {
            return Err(Error::Unsupported("Llama 4 chunked iRoPE does not support sliding-window or quantised KV cache modes".into()));
        }
    }
    let c = &model.config;
    let t = tokens.len() / b;
    let n = model.layers.len();
    let stop_at = tap.map_or(n.saturating_sub(1), |(s, _, _)| s);
    let pre_mlp = tap.is_some_and(|(_, _, p)| p);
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
    let mut captured: Vec<Option<Array>> = vec![None; n];
    steer::check(&model.steer, n, b)?;
    let add = |a: &Array, b: &Array| a.try_binary(b, BinaryOp::Add);

    for (i, layer) in model.layers.iter().enumerate().take(stop_at + 1) {
        let lora_ad = model.active_adapter();
        let lora = |m: crate::lora::Module| lora_ad.get(i, m);
        use crate::lora::Module as M;
        let Mixer::Attention(a) = &layer.mixer else {
            return Err(Error::Internal("Llama 4 layer has non-attention mixer".into()));
        };
        let h = layer.input_norm.forward(&x)?;
        let qkv = crate::lora::adapt_all(a.qkv.forward_with(&h, model.effective_matmul())?, &h, &[lora(M::Q), lora(M::K), lora(M::V)])?;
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

        let fast_attn = model.exec_mode == crate::ExecMode::Fast;
        let chunk_sz = if use_rope { l4.config.attn_chunk_size } else { 0 };
        let o = if chunk_sz > 0 && need > chunk_sz {
            match cache.as_deref() {
                None => attend_disjoint_chunks(&q, &k, &v, scale, offset, chunk_sz, dt, fast_attn)?,
                Some(ca) => {
                    if ca.poisoned {
                        return Err(Error::Unsupported("this KV cache was left inconsistent by a failed forward whose rollback also failed: start a new cache".into()));
                    }
                    let target = ca.rows_at(need);
                    let (kn, vn) = (ca.store_rows(&k)?, ca.store_rows(&v)?);
                    let (pk, pv) = ca.stores(i).map_or((None, None), |(ak, av)| (Some(ak), Some(av)));
                    let (kb, vb) = (append_kv_4d(pk, &kn, offset, target)?, append_kv_4d(pv, &vn, offset, target)?);
                    let o = attend_disjoint_chunks(&q, &kb, &vb, scale, offset, chunk_sz, dt, fast_attn)?;
                    new_kv.push(Some((kb, vb)));
                    o
                }
            }
        } else {
            match cache.as_deref() {
                None => AttnImpl::Exact.attend(&q, &k, &v, scale, causal_mask)?,
                Some(ca) => {
                    let (o, kv) = ca.attend_mode(i, &q, &k, &v, scale, model.attn_impl, fast_attn)?;
                    new_kv.push(Some(kv));
                    o
                }
            }
        };

        let o = o.try_transpose(&[0, 2, 1, 3])?.try_reshape(&[b, t, c.num_heads * c.head_dim])?;
        let yo = crate::lora::linear_adapted(&a.o, &o, lora(M::O), model.effective_matmul())?;
        x = add(&x, &yo)?;
        let hm = layer.post_attn_norm.forward(&x)?;
        if pre_mlp {
            if let Some((_, mask, _)) = tap
                && mask[i]
            {
                captured[i] = Some(hm.try_reshape(&[b * t, c.hidden_size])?);
            }
            if i == stop_at {
                break;
            }
        }
        let yd = crate::lora::feed_forward(model, i, layer, &hm)?;
        x = add(&x, &yd)?;
        x = steer::hook(&model.steer, i, x, offset, end as usize)?;
        if let Some((_, mask, false)) = tap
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
