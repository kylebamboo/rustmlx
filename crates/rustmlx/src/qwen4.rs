//! Qwen4 (`qwen4exp` / `qwen4_moe`) decoder subsystems (docs/FP_CONTRACT_QWEN4.md):
//! - multi-stream low-rank Hyper-Connections ([`HcMixer`], [`hc_combine`]),
//! - Lightning-Indexer Sparse Attention (QSA) ([`QsaIndexer`], [`sparse_gqa_attention`]),
//! - N-gram hashed Per-Layer Embeddings (PLE) with sliced memory-mapped lookup ([`PleTable`], [`PleLayer`]).

use crate::kvcache::KvCacheConfig;
use crate::linear::{sigmoid_f32, silu_f32};
use crate::nn::{KvCache, Linear, LlamaModel, Mixer, RmsNorm};
use crate::{Array, AttnImpl, AttnMask, BinaryOp, Dtype, Error, Result};

mod batch_decode;
pub(crate) mod hc;
mod mtp;
mod mtp_batch;
mod mtp_draft;
mod ple;
mod qsa;
mod qsa_attn;
mod qsa_select;
mod qsa_sparse;
pub(crate) mod mm;
pub(crate) use batch_decode::forward_batch_tokens_selected;
pub use mtp::{QWEN4_MTP_DEFAULT_K, Qwen4MtpHead, Qwen4MtpState};
pub use mtp_draft::{DraftPolicy, DraftSampling, MtpRequestStats};
pub use ple::*;
pub use qsa::*;
pub use qsa_sparse::*;
pub use qsa_attn::try_fast_qsa_attention;
pub(crate) use qsa_attn::{choose_qsa_gc, encode_gpu as encode_qsa_gpu, run_cpu as run_qsa_cpu};
pub(crate) use qsa_select::{encode_gpu as encode_qsa_select_gpu, run_cpu as run_qsa_select_cpu};

/// Qwen4 (`qwen4exp`) architecture hyper-parameters beyond `nn::Config`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen4Config {
    pub hc_count: usize,
    pub hc_low_rank: usize,
    pub indexer_head_count: usize,
    pub indexer_key_length: usize,
    pub indexer_top_k: usize,
    pub compress_ratios: Vec<usize>,
    pub mtp_compress_ratio: Option<usize>,
    pub ple: Option<PleConfig>,
    /// Interleaved M-RoPE sections (`rope.dimension_sections`, pairs per t / h / w / e axis); used
    /// only to place image tokens (docs/VISION.md §5.2).
    pub rope_sections: Option<[usize; 4]>,
}

/// Grouped per-stream RMSNorm over `[B, T, H_c, D]` with `w_norm` `[H_c, D]` in `f32`
/// (docs/FP_CONTRACT_QWEN4.md §1).
pub fn grouped_rms_norm(x: &Array, w_norm: &Array, eps: f32) -> Result<Array> {
    grouped_rms_norm_with(x, w_norm, eps, None)
}

pub(crate) fn grouped_rms_norm_with(x: &Array, w_norm: &Array, eps: f32, unit_d: Option<&Array>) -> Result<Array> {
    let dt = x.dtype();
    let d = x.shape().get(3).copied().ok_or_else(|| Error::InvalidArgument(format!("grouped_rms_norm expects [B, T, Hc, D], got {:?}", x.shape())))?;
    let owned_ones;
    let ones = match unit_d {
        Some(u) if u.dtype() == dt && u.device() == x.device() && u.shape() == [d] => u,
        _ => {
            owned_ones = Array::scalar(1.0, x.device())?.try_astype(dt)?.try_broadcast_to(&[d])?;
            &owned_ones
        }
    };
    let u = x.try_rms_norm(ones, eps)?;
    u.try_astype(Dtype::F32)?.try_binary(&w_norm.try_astype(Dtype::F32)?, BinaryOp::Mul)?.try_astype(dt)
}

/// Low-rank multi-stream Hyper-Connection mixer (`hc_attn`, `hc_ffn`, or final `output_hc`).
pub struct HcMixer {
    pub norm_w: Array,
    pub down_inject: Option<Linear>,
    pub down: Option<Linear>,
    pub inject: Option<Linear>,
    pub up: Linear,
    pub hc_count: usize,
    pub low_rank: usize,
    pub eps: f32,
}

impl HcMixer {
    /// Mix `[B, T, H_c, D]` into `([B, T, D], Option<[B, T, H_c]>)` (docs/FP_CONTRACT_QWEN4.md §1).
    pub fn forward(&self, res_hc: &Array) -> Result<(Array, Option<Array>)> {
        self.forward_with(res_hc, crate::MatmulImpl::Exact)
    }

    pub fn forward_with(&self, res_hc: &Array, mm: crate::MatmulImpl) -> Result<(Array, Option<Array>)> {
        self.forward_with_opts(res_hc, mm, None, false)
    }

    pub(crate) fn forward_with_unit(&self, res_hc: &Array, mm: crate::MatmulImpl, unit_d: Option<&Array>) -> Result<(Array, Option<Array>)> {
        self.forward_with_opts(res_hc, mm, unit_d, true)
    }

    pub(crate) fn forward_with_opts(&self, res_hc: &Array, mm: crate::MatmulImpl, unit_d: Option<&Array>, fuse_hc: bool) -> Result<(Array, Option<Array>)> {
        let &[b, t, hc, d] = res_hc.shape() else {
            return Err(Error::InvalidArgument(format!("HcMixer expects [B, T, Hc, D], got {:?}", res_hc.shape())));
        };
        let (dt, dev) = (res_hc.dtype(), res_hc.device());
        let (hc_dim, lr) = (hc * d, self.low_rank);
        let xn = grouped_rms_norm_with(res_hc, &self.norm_w, self.eps, unit_d)?.try_reshape(&[b, t, hc_dim])?;
        let inv_hc = Array::scalar(1.0 / (hc as f32), dev)?.try_astype(dt)?;
        let (lo, inj) = match &self.down_inject {
            Some(di) => {
                let p = di.forward_with(&xn, mm)?;
                (
                    p.try_slice(-1, 0, lr)?.try_binary(&inv_hc, BinaryOp::Mul)?,
                    Some(p.try_slice(-1, lr, lr + hc)?.try_binary(&inv_hc, BinaryOp::Mul)?),
                )
            }
            None => {
                let dw = self.down.as_ref().ok_or_else(|| Error::Internal("HcMixer missing down projection".into()))?;
                let lo = dw.forward_with(&xn, mm)?.try_binary(&inv_hc, BinaryOp::Mul)?;
                let inj = match &self.inject {
                    Some(iw) => Some(iw.forward_with(&xn, mm)?.try_binary(&inv_hc, BinaryOp::Mul)?),
                    None => None,
                };
                (lo, inj)
            }
        };
        let lo_act = silu_f32(&lo.try_astype(Dtype::F32)?)?.try_astype(dt)?;
        let gate = self.up.forward_with(&lo_act, mm)?;
        if fuse_hc && hc >= 1 && dt.is_float() {
            return Ok((hc::try_hc_reduce(&xn, &gate, b, t, hc, d)?, inj));
        }
        let sig = sigmoid_f32(&gate.try_astype(Dtype::F32)?)?.try_astype(dt)?;
        let gated = xn.try_binary(&sig, BinaryOp::Mul)?.try_reshape(&[b, t, hc, d])?;
        let stream = |s: usize| gated.try_slice(2, s, s + 1)?.try_reshape(&[b, t, d]);
        let mut acc = stream(0)?;
        for s in 1..hc {
            acc = acc.try_binary(&stream(s)?, BinaryOp::Add)?;
        }
        Ok((acc.try_binary(&inv_hc, BinaryOp::Mul)?, inj))
    }
}

/// Post-layer Hyper-Connection combine: `res_hc + block_out * (2 * sigmoid(inject))`
/// (docs/FP_CONTRACT_QWEN4.md §1).
pub fn hc_combine(res_hc: &Array, block_out: &Array, inject: &Array) -> Result<Array> {
    hc_combine_with(res_hc, block_out, inject, false)
}

pub(crate) fn hc_combine_fused(res_hc: &Array, block_out: &Array, inject: &Array) -> Result<Array> {
    hc_combine_with(res_hc, block_out, inject, true)
}

pub(crate) fn hc_combine_with(res_hc: &Array, block_out: &Array, inject: &Array, fuse_hc: bool) -> Result<Array> {
    let &[b, t, hc, d] = res_hc.shape() else {
        return Err(Error::InvalidArgument(format!("hc_combine expects [B, T, Hc, D], got {:?}", res_hc.shape())));
    };
    let (dt, dev) = (res_hc.dtype(), res_hc.device());
    if fuse_hc && hc >= 1 && dt.is_float() {
        return hc::try_hc_combine(res_hc, block_out, inject, b, t, hc, d);
    }
    let two = Array::scalar(2.0, dev)?.try_astype(dt)?;
    let w = sigmoid_f32(&inject.try_astype(Dtype::F32)?)?.try_astype(dt)?.try_binary(&two, BinaryOp::Mul)?.try_reshape(&[b, t, hc, 1])?;
    let scaled = block_out.try_reshape(&[b, t, 1, d])?.try_binary(&w, BinaryOp::Mul)?;
    res_hc.try_binary(&scaled, BinaryOp::Add)
}

/// Per-block Qwen4 components paired with `LlamaModel::layers[i]`.
pub struct Qwen4Layer {
    pub hc_attn: HcMixer,
    pub hc_ffn: HcMixer,
    pub indexer: Option<QsaIndexer>,
    pub ple: Option<PleLayer>,
}

/// Extra Qwen4 modules attached to [`LlamaModel`].
pub struct Qwen4Extra {
    pub config: Qwen4Config,
    pub layers: Vec<Qwen4Layer>,
    pub head_hc: HcMixer,
    pub ple_table: Option<PleTable>,
    pub mtp: Option<Box<Qwen4MtpHead>>,
    pub(crate) unit_d: Array,
}

pub(crate) fn append_kv_4d(buf: Option<&Array>, new_rows: &Array, offset: usize, target: usize) -> Result<Array> {
    let (b_sz, hkv, t, d, dt, dev) = (
        new_rows.shape()[0],
        new_rows.shape()[1],
        new_rows.shape()[2],
        new_rows.shape()[3],
        new_rows.dtype(),
        new_rows.device(),
    );
    let need = offset + t;
    match buf {
        Some(b) if b.shape()[2] >= target && (b.shape()[2] == target || !b.is_shared_storage()) => Array::try_write_slice(b, new_rows, 2, offset),
        _ => {
            let zero = Array::scalar(0.0, dev)?.try_astype(dt)?;
            let old = buf.map_or(0, |b| offset.min(b.shape()[2]));
            let mut parts = vec![];
            if let Some(b) = buf.filter(|_| old > 0) {
                parts.push(b.try_slice(2, 0, old)?);
            }
            parts.push(new_rows.clone());
            if target > need {
                parts.push(zero.try_broadcast_to(&[b_sz, hkv, target - need, d])?);
            }
            let refs: Vec<&Array> = parts.iter().collect();
            Array::try_concatenate(&refs, 2)
        }
    }
}

/// Qwen4 multi-stream decoder forward returning post-`output_hc` `[b * T, hidden_size]`.
pub(crate) fn forward_hidden(
    model: &LlamaModel,
    q4: &Qwen4Extra,
    tokens: &[u32],
    b: usize,
    cache: Option<&mut KvCache>,
    rope_len: Option<u64>,
) -> Result<Array> {
    if model.steer.is_some() {
        return Err(Error::Unsupported("residual steering on Qwen4 multi-stream hyper-connection models is not supported".into()));
    }
    if model.attn_impl == AttnImpl::Flash {
        return Err(Error::Unsupported("Qwen4 lightning-indexer sparse attention (QSA) uses its own sparse block mask and does not support AttnImpl::Flash".into()));
    }
    if b == 0 || tokens.is_empty() || !tokens.len().is_multiple_of(b) {
        return Err(Error::InvalidArgument(format!("Qwen4 forward: tokens len {} must be positive and divisible by batch {b}", tokens.len())));
    }
    let tokens_in = tokens;
    if let Some(c) = cache.as_deref() {
        if c.poisoned {
            return Err(Error::Unsupported("this KV cache was left inconsistent by a failed forward whose rollback also failed: start a new cache".into()));
        }
        if c.config().window.is_some() || c.config().quant.is_some() {
            return Err(Error::Unsupported("Qwen4 lightning-indexer sparse attention (QSA) does not support sliding-window or quantised KV cache modes".into()));
        }
    }
    let c = &model.config;
    let t = tokens.len() / b;
    let n = model.layers.len();
    let offset = cache.as_deref().map_or(0, KvCache::len);
    let dev = model.device;
    let off32 = u32::try_from(offset).map_err(|_| Error::Unsupported("context beyond 2^32 tokens".into()))?;
    let rotary = c.hybrid.as_ref().map_or(c.head_dim, |h| h.rotary_dim);
    let end = rope_len.unwrap_or((offset + t) as u64);
    // image tokens (docs/VISION.md §5.2): multi-axis positions, projector rows, placeholder ids
    let mm_pos = mm::positions(model, cache.as_deref(), tokens)?;
    if mm_pos.is_some() && b != 1 {
        return Err(Error::Unsupported("image tokens in a padded multi-sequence Qwen4 forward".into()));
    }
    let (cos, sin) = mm::rope_for(model, mm_pos.as_deref(), off32, t, rotary, end, dev)?;
    let _mm_pool = mm_pos.as_ref().map(|p| {
        mm::MmPoolScope::new(Some(mm::MmPool {
            cached: cache.as_deref().map(|ca| ca.mm_pos.clone()).unwrap_or_default(),
            cached_len: offset,
            new: p.clone(),
            sections: q4.config.rope_sections.unwrap_or([0; 4]),
        }))
    });
    let model_toks = mm::model_tokens(model, tokens)?;
    let tokens: &[u32] = &model_toks;
    let scale = 1.0 / (c.head_dim as f32).sqrt();
    let causal_mask = AttnMask::Causal { offset: off32, window: 0 };

    let emb = if mm_pos.is_some() { mm::embed(model, tokens_in, dev)? } else { model.embed.forward(tokens, dev)? };
    let dt = emb.dtype();
    let hc = q4.config.hc_count;
    let mut res_hc = emb.try_reshape(&[b, t, 1, c.hidden_size])?.try_broadcast_to(&[b, t, hc, c.hidden_size])?.try_contiguous()?;

    let ple_emb = match (&q4.config.ple, &q4.ple_table) {
        (Some(pc), Some(tbl)) => {
            let prev = cache.as_deref().map_or(&[][..], |ca| ca.qwen4_prev_tokens.as_slice());
            Some(tbl.gather(prev, tokens, b, pc, dt, dev)?)
        }
        (Some(_), None) => return Err(Error::Format("Qwen4 PLE configured without per_layer_token_embd".into())),
        _ => None,
    };

    let cap_steps = cache.as_deref().is_some_and(|ca| ca.capture_spec_steps && t > 1);
    let mut new_kv = Vec::with_capacity(n);
    let mut new_lin = Vec::with_capacity(n);
    let mut new_idx_k = Vec::with_capacity(n);
    let mut new_idx_pool = Vec::with_capacity(n);
    let mut new_ple_conv = Vec::with_capacity(n);
    let mut spec_lin: Vec<Vec<Option<crate::linear::LinearState>>> = if cap_steps {
        (0..t - 1).map(|_| Vec::with_capacity(n)).collect()
    } else {
        Vec::new()
    };
    let mut spec_ple: Vec<Vec<Option<Array>>> = if cap_steps {
        (0..t - 1).map(|_| Vec::with_capacity(n)).collect()
    } else {
        Vec::new()
    };
    let mut spec_lazy: Vec<Array> = Vec::new();
    let mut all_lin_lazy = true;

    for (i, (layer, ql)) in model.layers.iter().zip(&q4.layers).enumerate() {
        let lora_ad = model.active_adapter();
        let lora = |m: crate::lora::Module| lora_ad.get(i, m);
        use crate::lora::Module as M;

        if let Some(ple) = &ql.ple {
            let pe = ple_emb.as_ref().ok_or_else(|| Error::Internal("PLE layer without gathered embeddings".into()))?;
            let prev_c = cache.as_deref().and_then(|ca| ca.qwen4_ple_conv.get(i).and_then(Option::as_ref));
            let (r1, next_c, step_cs) = ple.forward_with_spec(&res_hc, pe, prev_c, model.effective_matmul(), cap_steps, Some(&q4.unit_d))?;
            res_hc = r1;
            new_ple_conv.push(Some(next_c));
            for (dst, sc) in spec_ple.iter_mut().zip(step_cs) {
                dst.push(Some(sc));
            }
        } else {
            new_ple_conv.push(None);
            for dst in &mut spec_ple {
                dst.push(None);
            }
        }

        let fuse_hc = cache.is_some();
        let (h_attn, inj_attn) = ql.hc_attn.forward_with_opts(&res_hc, model.effective_matmul(), Some(&q4.unit_d), fuse_hc)?;
        let inj_attn = inj_attn.ok_or_else(|| Error::Internal("layer hc_attn missing inject".into()))?;

        let y_attn = match &layer.mixer {
            Mixer::Linear(la) => {
                let prev = cache.as_deref().and_then(|ca| ca.linear_state(i)).cloned();
                let ads = [M::InProjQkv, M::InProjZ, M::InProjB, M::InProjA, M::OutProj].map(lora);
                let (y, st, step_sts, lazy_keep) = la.forward_adapted_spec(&h_attn, prev.as_ref(), &ads, model.effective_matmul(), cap_steps)?;
                new_kv.push(None);
                new_lin.push(Some(st));
                new_idx_k.push(None);
                new_idx_pool.push(None);
                for (dst, sl) in spec_lin.iter_mut().zip(step_sts) {
                    dst.push(Some(sl));
                }
                if cap_steps {
                    if !lazy_keep.is_empty() {
                        spec_lazy.extend(lazy_keep);
                    } else {
                        all_lin_lazy = false;
                    }
                }
                y
            }
            Mixer::Attention(a) => {
                let (sel, idx_buf, pool_buf) = match &ql.indexer {
                    Some(idx) => {
                        let prev_ik = cache.as_deref().and_then(|ca| ca.qwen4_idx_k.get(i).and_then(Option::as_ref));
                        let prev_ip = cache.as_deref().and_then(|ca| ca.qwen4_idx_pool.get(i).and_then(Option::as_ref));
                        let ccfg = cache.as_deref().map(KvCache::config);
                        let (s, ik, ip) = idx.select_keys_with(
                            &h_attn,
                            prev_ik,
                            prev_ip,
                            ccfg,
                            offset,
                            &cos,
                            &sin,
                            rotary,
                            c.rope_theta,
                            &c.rope_scaling,
                            end,
                            model.effective_matmul(),
                        )?;
                        (Some(s), ik, ip)
                    }
                    None => (None, None, None),
                };
                let qkv = crate::lora::adapt_all(a.qkv.forward_with(&h_attn, model.effective_matmul())?, &h_attn, &[lora(M::Q), lora(M::K), lora(M::V)])?;
                let [yq, yk, yv] = qkv.as_slice() else { return Err(Error::Internal("qkv yields three outputs".into())) };
                let (yq, gate) = if a.output_gate {
                    let qg = yq.try_reshape(&[b, t, c.num_heads, 2 * c.head_dim])?;
                    let gate = qg.try_slice(-1, c.head_dim, 2 * c.head_dim)?.try_reshape(&[b, t, c.num_heads * c.head_dim])?;
                    (qg.try_slice(-1, 0, c.head_dim)?, Some(gate))
                } else {
                    (yq.clone(), None)
                };
                let heads = |y: &Array, nh: usize, norm: &Option<RmsNorm>| -> Result<Array> {
                    let y = y.try_reshape(&[b, t, nh, c.head_dim])?.try_transpose(&[0, 2, 1, 3])?;
                    match norm {
                        Some(nm) => nm.forward(&y),
                        None => Ok(y),
                    }
                };
                let q = heads(&yq, c.num_heads, &a.q_norm)?.try_rope(&cos, &sin, false)?;
                let k = heads(yk, c.num_kv_heads, &a.k_norm)?.try_rope(&cos, &sin, false)?;
                let v = heads(yv, c.num_kv_heads, &None)?;
                let fast_attn = model.exec_mode == crate::ExecMode::Fast;
                let o = match cache.as_deref() {
                    None => match &sel {
                        Some(sm) => sparse_gqa_attention_gathered(&q, &k, &v, t, scale, sm, off32)?,
                        None if fast_attn => Array::try_fast_flash_attention(&q, &k, &v, scale, causal_mask)?,
                        None => AttnImpl::Exact.attend(&q, &k, &v, scale, causal_mask)?,
                    },
                    Some(ca) => {
                        let need = offset + t;
                        let target = ca.rows_at(need);
                        let (kn, vn) = (ca.store_rows(&k)?, ca.store_rows(&v)?);
                        let (pk, pv) = ca.stores(i).map_or((None, None), |(ak, av)| (Some(ak), Some(av)));
                        let (kb, vb) = (append_kv_4d(pk, &kn, offset, target)?, append_kv_4d(pv, &vn, offset, target)?);
                        let out = match &sel {
                            Some(sm) => sparse_gqa_attention_cached_with(&q, &kb, &vb, need, scale, sm, off32, fast_attn)?,
                            None if fast_attn => Array::try_fast_flash_attention(
                                &q,
                                &kb.try_slice(2, 0, need)?,
                                &vb.try_slice(2, 0, need)?,
                                scale,
                                causal_mask,
                            )?,
                            None => AttnImpl::Exact.attend(
                                &q,
                                &kb.try_slice(2, 0, need)?,
                                &vb.try_slice(2, 0, need)?,
                                scale,
                                causal_mask,
                            )?,
                        };
                        new_kv.push(Some((kb, vb)));
                        new_lin.push(None);
                        for dst in &mut spec_lin {
                            dst.push(None);
                        }
                        out
                    }
                };
                new_idx_k.push(idx_buf);
                new_idx_pool.push(pool_buf);
                let o = o.try_transpose(&[0, 2, 1, 3])?.try_reshape(&[b, t, c.num_heads * c.head_dim])?;
                let o = match &gate {
                    Some(g) => o.try_binary(&sigmoid_f32(&g.try_astype(Dtype::F32)?)?.try_astype(o.dtype())?, BinaryOp::Mul)?,
                    None => o,
                };
                crate::lora::linear_adapted(&a.o, &o, lora(M::O), model.effective_matmul())?
            }
        };
        res_hc = hc_combine_with(&res_hc, &y_attn, &inj_attn, fuse_hc)?;

        let (h_ffn, inj_ffn) = ql.hc_ffn.forward_with_opts(&res_hc, model.effective_matmul(), Some(&q4.unit_d), fuse_hc)?;
        let inj_ffn = inj_ffn.ok_or_else(|| Error::Internal("layer hc_ffn missing inject".into()))?;
        let y_ffn = crate::lora::feed_forward(model, i, layer, &h_ffn)?;
        res_hc = hc_combine_with(&res_hc, &y_ffn, &inj_ffn, fuse_hc)?;
    }

    let (head_out, _) = q4.head_hc.forward_with_opts(&res_hc, model.effective_matmul(), Some(&q4.unit_d), cache.is_some())?;
    if let Some(ca) = cache {
        if let Some(p) = &mm_pos {
            ca.mm_record(p);
        }
        if ca.qwen4_capture_res_hc {
            ca.qwen4_last_res_hc = Some(res_hc);
        }
        let hist_toks = q4.config.ple.as_ref().map_or(0, |p| p.ngram_size.saturating_sub(1));
        ca.commit_qwen4(
            new_kv,
            new_lin,
            new_idx_k,
            new_idx_pool,
            new_ple_conv,
            tokens,
            hist_toks,
            spec_lin,
            spec_ple,
        );
        if all_lin_lazy && !spec_lazy.is_empty() {
            ca.set_spec_lazy_keep(spec_lazy);
        }
    }
    head_out.try_reshape(&[b * t, c.hidden_size])
}

#[doc(hidden)]
pub fn set_capture_res_hc_for_tests(cache: &mut KvCache, enable: bool) {
    cache.qwen4_capture_res_hc = enable;
}

#[doc(hidden)]
pub fn take_last_res_hc_for_tests(cache: &mut KvCache) -> Option<Array> {
    cache.qwen4_last_res_hc.take()
}

/// Adjust `KvEstimate` for Qwen4's cached QSA raw indexer keys, PLE dilated conv window,
/// checkpoint rollback clone, and tiled `sparse_gqa_attention` temporaries.
#[allow(clippy::too_many_arguments)]
pub(crate) fn adjust_kv_estimate(
    est: &mut crate::kvcache::KvEstimate,
    q4: &Qwen4Extra,
    c: &crate::nn::Config,
    dt: Dtype,
    prompt: usize,
    context: usize,
    config: &KvCacheConfig,
    usage: crate::kvcache::KvUse,
) {
    let bucket = crate::alloc::bucket;
    let rows = config.rows_at(context);
    let call = if usage == crate::kvcache::KvUse::MultiTurn { prompt.max(context.saturating_sub(prompt)) } else { prompt };
    let t_call = config.chunk().map_or(call, |ch| ch.min(call)).max(1);
    let tile_q = t_call.min(SPARSE_GATHER_Q_TILE);
    let first_rows = config.rows_at(config.chunk().map_or(prompt, |ch| ch.min(prompt)).max(1));
    let grew = rows > first_rows;
    let prev_rows = if grew { (rows / 2).max(first_rows) } else { 0 };
    let can_cache_pool = !matches!(c.rope_scaling, crate::rope::Scaling::Dynamic { .. });

    let mut max_sel_keys = 0usize;
    let mut max_idx_scores = 0usize;
    let mut add_indexer = |idx: &QsaIndexer, est: &mut crate::kvcache::KvEstimate| {
        let r = idx.kpool.max(1);
        let row_b = idx.head_dim.saturating_mul(4);
        est.bytes_per_token = est.bytes_per_token.saturating_add(row_b);
        est.bytes = est.bytes.saturating_add(bucket(rows.saturating_mul(row_b)));
        if grew {
            est.growth_bytes = est
                .growth_bytes
                .saturating_add(bucket(prev_rows.saturating_mul(row_b)));
        }
        if can_cache_pool {
            let pool_rows = rows.div_ceil(r);
            let first_pool = first_rows.div_ceil(r);
            est.bytes_per_token = est.bytes_per_token.saturating_add(row_b.div_ceil(r));
            est.bytes = est
                .bytes
                .saturating_add(bucket(pool_rows.saturating_mul(row_b)));
            if pool_rows > first_pool {
                let prev_pool = prev_rows.div_ceil(r).max(first_pool);
                est.growth_bytes = est
                    .growth_bytes
                    .saturating_add(bucket(prev_pool.saturating_mul(row_b)));
            }
        }
        let n_pool = context / r;
        if n_pool > idx.top_k / r {
            max_sel_keys = max_sel_keys.max((idx.top_k + r - 1).min(context));
            let idx_sc = 2usize.saturating_mul(bucket(
                idx.num_heads
                    .saturating_mul(t_call)
                    .saturating_mul(n_pool)
                    .saturating_mul(4),
            ));
            max_idx_scores = max_idx_scores.max(idx_sc);
        }
    };
    for (i, ql) in q4.layers.iter().enumerate() {
        if let Some(idx) = &ql.indexer {
            add_indexer(idx, est);
        }
        if ql.ple.is_some()
            && let Some(pc) = q4.config.ple.as_ref().filter(|p| p.layer == i)
        {
            let hc_dim = ql.hc_attn.norm_w.size();
            let ple_b = bucket(pc.hist_rows().saturating_mul(hc_dim).saturating_mul(dt.size()));
            est.bytes = est.bytes.saturating_add(ple_b);
            if usage == crate::kvcache::KvUse::MultiTurn {
                est.checkpoint_bytes = est.checkpoint_bytes.saturating_add(ple_b);
            }
        }
    }
    if let Some(mtp) = &q4.mtp {
        let kv_row_b = c.num_kv_heads.saturating_mul(config.row_bytes(c.head_dim, dt));
        est.bytes_per_token = est.bytes_per_token.saturating_add(2usize.saturating_mul(kv_row_b));
        est.bytes = est
            .bytes
            .saturating_add(2usize.saturating_mul(bucket(rows.saturating_mul(kv_row_b))));
        if grew {
            est.growth_bytes = est
                .growth_bytes
                .saturating_add(2usize.saturating_mul(bucket(prev_rows.saturating_mul(kv_row_b))));
        }
        if let Some(idx) = &mtp.indexer {
            add_indexer(idx, est);
        }
    }
    if max_sel_keys > 0 && context > 0 {
        let decode_cap = crate::context().map_or(128 << 20, |ctx| crate::eval::attention_decode_cap(ctx.max_buffer_length));
        let full_scores = bucket(c.num_heads.saturating_mul(t_call).saturating_mul(max_sel_keys).saturating_mul(dt.size()));
        let qsa_scores = if c.head_dim <= qsa_attn::QSA_ATTN_MAX_D {
            full_scores.min(decode_cap)
        } else {
            let g_kv = 2usize.saturating_mul(bucket(tile_q.saturating_mul(max_sel_keys).saturating_mul(c.head_dim).saturating_mul(dt.size())));
            let g_sc = 2usize.saturating_mul(bucket(c.num_heads.saturating_mul(tile_q).saturating_mul(max_sel_keys).saturating_mul(dt.size())));
            g_kv.saturating_add(g_sc)
        };
        let qsa_scratch = max_idx_scores.saturating_add(qsa_scores);
        if qsa_scratch > est.attention_scratch_bytes {
            est.attention_scratch_bytes = qsa_scratch;
        }
    }
    est.peak_bytes = est
        .bytes
        .saturating_add(est.growth_bytes)
        .saturating_add(est.checkpoint_bytes)
        .saturating_add(est.transient_bytes)
        .saturating_add(est.attention_scratch_bytes);
}
