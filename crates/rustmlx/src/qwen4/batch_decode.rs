//! Ragged `B > 1` batched single-token decode for Qwen4 (`qwen4exp` / `qwen4_moe`) hybrid models.
//!
//! Batches all weight-heavy projections across `[1, B, D]` / `[1, B, H_c, D]` so every model
//! weight is read **once** across all `B` slots (embedding, PLE `key`/`value`, `hc_attn`/`hc_ffn`/
//! `head_hc`, QSA indexer `qk_proj`/`q_proj`/`k_proj`, main `a.qkv`/`a.o`, `gdn_batch_decode_step`,
//! MoE/MLP, and LM head), while running per-slot stateful mixers independently at each slot's
//! arbitrary context offset (`0-ULP` identical to `B` independent `forward()` calls under `Exact`).

use super::{
    PleLayer, QsaIndexer, QsaSelection, Qwen4Extra, append_kv_4d, grouped_rms_norm_with, hc_combine,
    qsa::MAX_EXACT_F32_POOLS, sparse_gqa_attention_cached_with,
};
use crate::linear::{conv_of_rows, sigmoid_f32, silu_f32};
use crate::nn::{KvCache, LlamaModel, Mixer, RmsNorm};
use crate::{Array, AttnImpl, AttnMask, BinaryOp, CompareOp, Dtype, Error, Result};

struct SlotRope {
    off: usize,
    off32: u32,
    end: u64,
    cos: Array,
    sin: Array,
}

#[allow(clippy::too_many_arguments)]
fn ple_batch_step(
    ple: &PleLayer,
    res_hc: &Array,
    ple_emb: &Array,
    caches: &[&mut KvCache],
    layer_idx: usize,
    hc: usize,
    d: usize,
    mm: crate::MatmulImpl,
    unit_d: &Array,
) -> Result<(Array, Vec<Array>)> {
    let b = caches.len();
    let (dt, dev) = (res_hc.dtype(), res_hc.device());
    let hc_dim = hc * d;

    // Batched projections across [1, B, ...] read ple.key and ple.value weights once.
    let key = grouped_rms_norm_with(
        &ple.key.forward_with(ple_emb, mm)?.try_reshape(&[1, b, hc, d])?,
        &ple.norm_key,
        ple.eps,
        Some(unit_d),
    )?;
    let val = ple.value.forward_with(ple_emb, mm)?;
    let query = grouped_rms_norm_with(res_hc, &ple.norm_query, ple.eps, Some(unit_d))?;
    let scale = Array::scalar(reference::ops::rsqrt(d as f32), dev)?.try_astype(dt)?;
    let s = key.try_binary(&query, BinaryOp::Mul)?.try_sum_axes(&[-1], true)?.try_binary(&scale, BinaryOp::Mul)?;
    let zero = Array::scalar(0.0, dev)?.try_astype(dt)?;
    let one = Array::scalar(1.0, dev)?.try_astype(dt)?;
    let neg_one = Array::scalar(-1.0, dev)?.try_astype(dt)?;
    let floor = Array::scalar(1e-6, dev)?.try_astype(dt)?;
    let mag = s.try_abs()?.try_binary(&floor, BinaryOp::Maximum)?.try_sqrt()?;
    let neg_or_zero = Array::try_where(&s.try_compare(&zero, CompareOp::Lt)?, &neg_one, &zero)?;
    let sgn = Array::try_where(&s.try_compare(&zero, CompareOp::Gt)?, &one, &neg_or_zero)?;
    let gate = sigmoid_f32(&sgn.try_binary(&mag, BinaryOp::Mul)?.try_astype(Dtype::F32)?)?.try_astype(dt)?;
    let gated = val.try_reshape(&[1, b, 1, d])?.try_binary(&gate, BinaryOp::Mul)?;
    let normed = grouped_rms_norm_with(&gated, &ple.norm_conv, ple.eps, Some(unit_d))?.try_reshape(&[1, b, hc_dim])?;

    let hist = ple.conv_kernel.saturating_sub(1) * ple.ngram_size;
    let mut conv_outs = Vec::with_capacity(b);
    let mut next_hists = Vec::with_capacity(b);
    for (slot_i, ca) in caches.iter().enumerate() {
        let normed_s = normed.try_slice(1, slot_i, slot_i + 1)?;
        let prev_c = ca.qwen4_ple_conv.get(layer_idx).and_then(Option::as_ref);
        let padded = if hist == 0 {
            normed_s
        } else {
            let zero_h;
            let h0 = match prev_c {
                Some(p) => p,
                None => {
                    zero_h = zero.try_broadcast_to(&[1, hist, hc_dim])?.try_contiguous()?;
                    &zero_h
                }
            };
            Array::try_concatenate(&[h0, &normed_s], 1)?
        };
        let rows: Vec<Array> = (0..ple.conv_kernel)
            .map(|k| padded.try_slice(1, k * ple.ngram_size, k * ple.ngram_size + 1))
            .collect::<Result<_>>()?;
        let conv_raw = conv_of_rows(&rows, &ple.conv_taps, dt)?;
        let conv_out_s = silu_f32(&conv_raw.try_astype(Dtype::F32)?)?.try_astype(dt)?.try_reshape(&[1, 1, hc, d])?;
        let next_hist = if hist == 0 {
            zero.try_broadcast_to(&[1, 0, hc_dim])?
        } else {
            padded.try_slice(1, 1, 1 + hist)?.try_copy()?
        };
        conv_outs.push(conv_out_s);
        next_hists.push(next_hist);
    }
    let refs: Vec<&Array> = conv_outs.iter().collect();
    let delta = gated.try_binary(&Array::try_concatenate(&refs, 1)?, BinaryOp::Add)?;
    Ok((res_hc.try_binary(&delta, BinaryOp::Add)?, next_hists))
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn qsa_batch_select(
    idx: &QsaIndexer,
    h_attn: &Array,
    caches: &[&mut KvCache],
    slots: &[SlotRope],
    layer_idx: usize,
    rotary: usize,
    rope_theta: f64,
    rope_scaling: &crate::rope::Scaling,
    mm: crate::MatmulImpl,
) -> Result<(Vec<QsaSelection>, Vec<Option<Array>>, Vec<Option<Array>>)> {
    idx.check_params()?;
    let (b, r) = (caches.len(), idx.kpool);
    let b_top = idx.top_k / r;
    let mut any_sparse = false;
    for sl in slots {
        let t_k = sl.off + 1;
        let n_pool = t_k / r;
        if n_pool > MAX_EXACT_F32_POOLS {
            return Err(Error::Unsupported("QSA pool count exceeds 2^24 exact f32 index limit".into()));
        }
        u32::try_from(t_k).map_err(|_| Error::Unsupported("QSA key length beyond 2^32-1".into()))?;
        any_sparse |= n_pool > b_top;
    }

    // Batched indexer projections across [1, B, D] read qk_proj / q_proj / k_proj weights once.
    let q_out = idx.num_heads * idx.head_dim;
    let (q_all, k_all) = if any_sparse {
        if let Some(qk) = &idx.qk_proj {
            let qk_f32 = qk.forward_with(h_attn, mm)?.try_astype(Dtype::F32)?;
            (Some(qk_f32.try_slice(-1, 0, q_out)?), qk_f32.try_slice(-1, q_out, q_out + idx.head_dim)?)
        } else {
            (
                Some(idx.q_proj.forward_with(h_attn, mm)?.try_astype(Dtype::F32)?),
                idx.k_proj.forward_with(h_attn, mm)?.try_astype(Dtype::F32)?,
            )
        }
    } else {
        (None, idx.k_proj.forward_with(h_attn, mm)?.try_astype(Dtype::F32)?)
    };

    let mut sels = Vec::with_capacity(b);
    let mut next_ks = Vec::with_capacity(b);
    let mut next_pools = Vec::with_capacity(b);
    for (s, (ca, sl)) in caches.iter().zip(slots).enumerate() {
        let cur_s = h_attn.try_slice(1, s, s + 1)?;
        let k_pre_s = k_all.try_slice(1, s, s + 1)?;
        let prev_ik = ca.qwen4_idx_k.get(layer_idx).and_then(Option::as_ref);
        let prev_ip = ca.qwen4_idx_pool.get(layer_idx).and_then(Option::as_ref);
        let (k_pool, next_k, next_pool) = idx.update_caches_and_pool(
            &cur_s,
            Some(k_pre_s),
            prev_ik,
            prev_ip,
            Some(ca.config()),
            sl.off,
            rotary,
            rope_theta,
            rope_scaling,
            sl.end,
            mm,
        )?;
        next_ks.push(next_k);
        next_pools.push(next_pool);
        let n_pool = (sl.off + 1) / r;
        let sel_s = match k_pool.filter(|_| n_pool > b_top) {
            None => QsaSelection::AllCausal,
            Some(kp) => {
                let q_pre_s = q_all.as_ref().map(|qa| qa.try_slice(1, s, s + 1)).transpose()?;
                let s_vis = idx.head_scores(&cur_s, q_pre_s, &kp, &sl.cos, &sl.sin, mm)?;
                let p1 = sl.off + 1;
                let nv = (p1 / r).min(n_pool);
                let m0 = nv.min(b_top) * r + (p1 - nv * r);
                let max_keys = (b_top * r).max(m0);
                let (key_idx, counts) = super::qsa_select::try_qsa_select(&s_vis, sl.off, n_pool, r, b_top, max_keys)?;
                QsaSelection::Gathered { key_idx, counts, row_counts: vec![m0], max_keys }
            }
        };
        sels.push(sel_s);
    }
    Ok((sels, next_ks, next_pools))
}

/// Ragged `B > 1` batched single-token decode for Qwen4 hybrid models, returning `[B, vocab_size]`.
pub(crate) fn forward_batch_decode(
    model: &LlamaModel,
    q4: &Qwen4Extra,
    tokens: &[u32],
    caches: &mut [&mut KvCache],
) -> Result<Array> {
    let b = tokens.len();
    if b == 0 || b != caches.len() {
        return Err(Error::InvalidArgument(format!(
            "Qwen4 forward_batch_decode: tokens ({b}) must be non-empty and match caches ({})",
            caches.len()
        )));
    }
    if model.steer.is_some() {
        return Err(Error::Unsupported("residual steering on Qwen4 multi-stream hyper-connection models is not supported".into()));
    }
    if model.attn_impl == AttnImpl::Flash {
        return Err(Error::Unsupported("Qwen4 lightning-indexer sparse attention (QSA) uses its own sparse block mask and does not support AttnImpl::Flash".into()));
    }
    let n = model.layers.len();
    for (s, ca) in caches.iter().enumerate() {
        if ca.poisoned {
            return Err(Error::Unsupported("this KV cache was left inconsistent by a failed forward whose rollback also failed: start a new cache".into()));
        }
        if ca.num_layers() != n {
            return Err(Error::InvalidArgument(format!(
                "Qwen4 forward_batch_decode: cache[{s}] has {} layers, model has {n}",
                ca.num_layers()
            )));
        }
        if ca.config().window.is_some() || ca.config().quant.is_some() {
            return Err(Error::Unsupported("Qwen4 lightning-indexer sparse attention (QSA) does not support sliding-window or quantised KV cache modes".into()));
        }
    }

    let (c, dev) = (&model.config, model.device);
    let rotary = c.hybrid.as_ref().map_or(c.head_dim, |h| h.rotary_dim);
    let scale = 1.0 / (c.head_dim as f32).sqrt();
    let mm = model.effective_matmul();
    let fast_attn = model.exec_mode == crate::ExecMode::Fast;

    let mut slots = Vec::with_capacity(b);
    for ca in caches.iter() {
        let off = ca.len();
        let off32 = u32::try_from(off).map_err(|_| Error::Unsupported("context beyond 2^32 tokens".into()))?;
        let end = (off + 1) as u64;
        let (cos, sin) = crate::rope::scaled_tables(off32, 1, rotary, c.rope_theta, &c.rope_scaling, end, dev)?;
        slots.push(SlotRope { off, off32, end, cos, sin });
    }

    let emb = model.embed.forward(tokens, dev)?;
    let (dt, hc) = (emb.dtype(), q4.config.hc_count);
    let mut res_hc = emb.try_reshape(&[1, b, 1, c.hidden_size])?.try_broadcast_to(&[1, b, hc, c.hidden_size])?.try_contiguous()?;

    let ple_emb = match (&q4.config.ple, &q4.ple_table) {
        (Some(pc), Some(tbl)) => {
            let mut parts = Vec::with_capacity(b);
            for (s, ca) in caches.iter().enumerate() {
                parts.push(tbl.gather(&ca.qwen4_prev_tokens, &tokens[s..s + 1], 1, pc, dt, dev)?);
            }
            let refs: Vec<&Array> = parts.iter().collect();
            Some(Array::try_concatenate(&refs, 1)?)
        }
        (Some(_), None) => return Err(Error::Format("Qwen4 PLE configured without per_layer_token_embd".into())),
        _ => None,
    };

    let mut new_kv: Vec<Vec<Option<(Array, Array)>>> = (0..b).map(|_| Vec::with_capacity(n)).collect();
    let mut new_lin: Vec<Vec<Option<crate::linear::LinearState>>> = (0..b).map(|_| Vec::with_capacity(n)).collect();
    let mut new_idx_k: Vec<Vec<Option<Array>>> = (0..b).map(|_| Vec::with_capacity(n)).collect();
    let mut new_idx_pool: Vec<Vec<Option<Array>>> = (0..b).map(|_| Vec::with_capacity(n)).collect();
    let mut new_ple_conv: Vec<Vec<Option<Array>>> = (0..b).map(|_| Vec::with_capacity(n)).collect();

    let heads = |y: &Array, nh: usize, norm: &Option<RmsNorm>| -> Result<Array> {
        let y = y.try_reshape(&[1, 1, nh, c.head_dim])?.try_transpose(&[0, 2, 1, 3])?;
        match norm {
            Some(nm) => nm.forward(&y),
            None => Ok(y),
        }
    };

    for (i, (layer, ql)) in model.layers.iter().zip(&q4.layers).enumerate() {
        if let Some(ple) = &ql.ple {
            let pe = ple_emb.as_ref().ok_or_else(|| Error::Internal("PLE layer without gathered embeddings".into()))?;
            let (r1, next_cs) = ple_batch_step(ple, &res_hc, pe, caches, i, hc, c.hidden_size, mm, &q4.unit_d)?;
            res_hc = r1;
            for (dst, nc) in new_ple_conv.iter_mut().zip(next_cs) {
                dst.push(Some(nc));
            }
        } else {
            for dst in &mut new_ple_conv {
                dst.push(None);
            }
        }

        let (h_attn, inj_attn) = ql.hc_attn.forward_with_unit(&res_hc, mm, Some(&q4.unit_d))?;
        let inj_attn = inj_attn.ok_or_else(|| Error::Internal("layer hc_attn missing inject".into()))?;

        let y_attn = match &layer.mixer {
            Mixer::Linear(la) => {
                let prev_states: Vec<Option<&crate::linear::LinearState>> = caches.iter().map(|ca| ca.linear_state(i)).collect();
                let (y, next_sts) = la.batch_decode_step(&h_attn, &prev_states, mm)?;
                for (s, st) in next_sts.into_iter().enumerate() {
                    new_kv[s].push(None);
                    new_lin[s].push(Some(st));
                    new_idx_k[s].push(None);
                    new_idx_pool[s].push(None);
                }
                y
            }
            Mixer::Attention(a) => {
                let sels = match &ql.indexer {
                    Some(idx) => {
                        let (sels, next_ks, next_pools) = qsa_batch_select(
                            idx, &h_attn, caches, &slots, i, rotary, c.rope_theta, &c.rope_scaling, mm,
                        )?;
                        for ((dk, dp), (nk, np)) in new_idx_k.iter_mut().zip(&mut new_idx_pool).zip(next_ks.into_iter().zip(next_pools)) {
                            dk.push(nk);
                            dp.push(np);
                        }
                        Some(sels)
                    }
                    None => {
                        for (dk, dp) in new_idx_k.iter_mut().zip(&mut new_idx_pool) {
                            dk.push(None);
                            dp.push(None);
                        }
                        None
                    }
                };
                let qkv = a.qkv.forward_with(&h_attn, mm)?;
                let [yq, yk, yv] = qkv.as_slice() else { return Err(Error::Internal("qkv yields three outputs".into())) };
                let (yq, gate) = if a.output_gate {
                    let qg = yq.try_reshape(&[1, b, c.num_heads, 2 * c.head_dim])?;
                    let gate = qg.try_slice(-1, c.head_dim, 2 * c.head_dim)?.try_reshape(&[1, b, c.num_heads * c.head_dim])?;
                    (qg.try_slice(-1, 0, c.head_dim)?, Some(gate))
                } else {
                    (yq.clone(), None)
                };

                let mut slot_outs = Vec::with_capacity(b);
                for (s, (ca, sl)) in caches.iter().zip(&slots).enumerate() {
                    let q_s = heads(&yq.try_slice(1, s, s + 1)?, c.num_heads, &a.q_norm)?.try_rope(&sl.cos, &sl.sin, false)?;
                    let k_s = heads(&yk.try_slice(1, s, s + 1)?, c.num_kv_heads, &a.k_norm)?.try_rope(&sl.cos, &sl.sin, false)?;
                    let v_s = heads(&yv.try_slice(1, s, s + 1)?, c.num_kv_heads, &None)?;
                    let need = sl.off + 1;
                    let target = ca.config().rows_at(need);
                    let (kn, vn) = (ca.store_rows(&k_s)?, ca.store_rows(&v_s)?);
                    let (pk, pv) = ca.stores(i).map_or((None, None), |(ak, av)| (Some(ak), Some(av)));
                    let (kb, vb) = (append_kv_4d(pk, &kn, sl.off, target)?, append_kv_4d(pv, &vn, sl.off, target)?);
                    let causal_mask = AttnMask::Causal { offset: sl.off32, window: 0 };
                    let o_s = match sels.as_ref().map(|v| &v[s]) {
                        Some(sm) => sparse_gqa_attention_cached_with(&q_s, &kb, &vb, need, scale, sm, sl.off32, fast_attn)?,
                        None if fast_attn => Array::try_fast_flash_attention(&q_s, &kb.try_slice(2, 0, need)?, &vb.try_slice(2, 0, need)?, scale, causal_mask)?,
                        None => AttnImpl::Exact.attend(&q_s, &kb.try_slice(2, 0, need)?, &vb.try_slice(2, 0, need)?, scale, causal_mask)?,
                    };
                    new_kv[s].push(Some((kb, vb)));
                    new_lin[s].push(None);
                    slot_outs.push(o_s.try_transpose(&[0, 2, 1, 3])?.try_reshape(&[1, 1, c.num_heads * c.head_dim])?);
                }
                let o_refs: Vec<&Array> = slot_outs.iter().collect();
                let o = Array::try_concatenate(&o_refs, 1)?;
                let o = match &gate {
                    Some(g) => o.try_binary(&sigmoid_f32(&g.try_astype(Dtype::F32)?)?.try_astype(o.dtype())?, BinaryOp::Mul)?,
                    None => o,
                };
                a.o.forward_with(&o, mm)?
            }
        };
        res_hc = hc_combine(&res_hc, &y_attn, &inj_attn)?;

        let (h_ffn, inj_ffn) = ql.hc_ffn.forward_with_unit(&res_hc, mm, Some(&q4.unit_d))?;
        let inj_ffn = inj_ffn.ok_or_else(|| Error::Internal("layer hc_ffn missing inject".into()))?;
        let y_ffn = layer.mlp.forward_with(&h_ffn, mm)?;
        res_hc = hc_combine(&res_hc, &y_ffn, &inj_ffn)?;
    }

    // Build head_hc, logits, and captured res_hc slices BEFORE committing any cache (atomic error).
    let (head_out, _) = q4.head_hc.forward_with_unit(&res_hc, mm, Some(&q4.unit_d))?;
    let logits = model.logits_from_hidden(&head_out.try_reshape(&[b, c.hidden_size])?)?;
    let captured_hc: Vec<Option<Array>> = caches
        .iter()
        .enumerate()
        .map(|(s, ca)| {
            if ca.qwen4_capture_res_hc {
                Ok(Some(res_hc.try_slice(1, s, s + 1)?.try_copy()?))
            } else {
                Ok(None)
            }
        })
        .collect::<Result<_>>()?;

    let hist_toks = q4.config.ple.as_ref().map_or(0, |p| p.ngram_size.saturating_sub(1));
    for (s, (ca, hc_opt)) in caches.iter_mut().zip(captured_hc).enumerate() {
        if let Some(hc_s) = hc_opt {
            ca.qwen4_last_res_hc = Some(hc_s);
        }
        ca.commit_qwen4(
            std::mem::take(&mut new_kv[s]),
            std::mem::take(&mut new_lin[s]),
            std::mem::take(&mut new_idx_k[s]),
            std::mem::take(&mut new_idx_pool[s]),
            std::mem::take(&mut new_ple_conv[s]),
            &tokens[s..s + 1],
            hist_toks,
            Vec::new(),
            Vec::new(),
        );
    }
    Ok(logits)
}
