//! Sparse GQA attention over a [`QsaSelection`]: the cached indirect-indexed path, the gathered
//! path and the dense-mask reference (docs/FP_CONTRACT_QWEN4.md §3.5). Split from `qsa.rs`.

use super::qsa::QsaSelection;
use crate::{Array, AttnImpl, AttnMask, BinaryOp, Error, Result};


/// Query-row tile size for dense-mask [`sparse_gqa_attention`].
pub const SPARSE_Q_TILE: usize = 256;

/// Query-row tile size for [`sparse_gqa_attention_gathered`]: bounds per-tile `[sub_q, M_max, D]`
/// gathered K/V temporaries well below the 256 MiB batch-flush threshold while changing zero bits.
pub const SPARSE_GATHER_Q_TILE: usize = 16;

/// Cached inference sparse GQA attention: uses indirect-indexed [`Prim::QsaAttention`] (zero
/// `TakeRows` K/V copies, 3 dispatches per QSA layer) whenever `head_dim <= 256`, falling back to
/// [`sparse_gqa_attention_gathered`] otherwise.
pub fn sparse_gqa_attention_cached(
    q: &Array,
    k_store: &Array,
    v_store: &Array,
    t_k: usize,
    scale: f32,
    sel: &QsaSelection,
    offset: u32,
) -> Result<Array> {
    sparse_gqa_attention_cached_with(q, k_store, v_store, t_k, scale, sel, offset, false)
}

/// Cached inference sparse GQA attention with explicit `fast` (Tier T1 `simdgroup_matrix`) toggle.
#[allow(clippy::too_many_arguments)]
pub fn sparse_gqa_attention_cached_with(
    q: &Array,
    k_store: &Array,
    v_store: &Array,
    t_k: usize,
    scale: f32,
    sel: &QsaSelection,
    offset: u32,
    fast: bool,
) -> Result<Array> {
    match sel {
        QsaSelection::AllCausal => {
            let ks = k_store.try_slice(2, 0, t_k)?;
            let vs = v_store.try_slice(2, 0, t_k)?;
            let mask = AttnMask::Causal { offset, window: 0 };
            return if fast {
                Array::try_fast_flash_attention(q, &ks, &vs, scale, mask)
            } else {
                AttnImpl::Exact.attend(q, &ks, &vs, scale, mask)
            };
        }
        QsaSelection::Gathered { key_idx, counts, .. }
            if q.shape().get(3).is_some_and(|&d| d > 0 && d <= super::qsa_attn::QSA_ATTN_MAX_D) =>
        {
            let (&[b, h, _, d], &[bk, hkv, cap, dk]) = (q.shape(), k_store.shape()) else {
                return Err(Error::InvalidArgument("sparse_gqa_attention_cached expects 4-D Q/K/V".into()));
            };
            if bk != b || dk != d || v_store.shape() != [b, hkv, cap, d] || cap < t_k {
                return Err(Error::InvalidArgument("sparse_gqa_attention_cached shape mismatch".into()));
            }
            let ks = if cap == t_k { k_store.clone() } else { k_store.try_slice(2, 0, t_k)? };
            let vs = if cap == t_k { v_store.clone() } else { v_store.try_slice(2, 0, t_k)? };
            let _ = h;
            return if fast {
                super::qsa_attn::try_fast_qsa_attention(q, &ks, &vs, scale, key_idx, counts)
            } else {
                super::qsa_attn::try_qsa_attention(q, &ks, &vs, scale, key_idx, counts)
            };
        }
        _ => {}
    }
    sparse_gqa_attention_gathered(q, k_store, v_store, t_k, scale, sel, offset)
}

/// Gathered sparse GQA softmax attention over [`QsaSelection`] (docs/FP_CONTRACT_QWEN4.md §3.5).
/// `k_store` and `v_store` have shape `[B, H_kv, cap, D]` (`cap >= t_k`) in either `q.dtype()` or
/// a 16-bit KV-cache store dtype (`bf16`/`f16`), and only the `<= K_budget + r - 1` selected rows
/// per query are gathered and widened. Differentiable via `value_and_grad`.
pub fn sparse_gqa_attention_gathered(
    q: &Array,
    k_store: &Array,
    v_store: &Array,
    t_k: usize,
    scale: f32,
    sel: &QsaSelection,
    offset: u32,
) -> Result<Array> {
    let (&[b, h, tq, d], &[bk, hkv, cap, dk]) = (q.shape(), k_store.shape()) else {
        return Err(Error::InvalidArgument(format!(
            "sparse_gqa_attention_gathered expects 4-D Q/K/V, got Q {:?}, K {:?}",
            q.shape(),
            k_store.shape()
        )));
    };
    if bk != b || dk != d || v_store.shape() != [b, hkv, cap, d] || cap < t_k || h == 0 || hkv == 0 || !h.is_multiple_of(hkv) {
        return Err(Error::InvalidArgument(format!(
            "sparse_gqa_attention_gathered shape mismatch: Q {:?}, K {:?}, V {:?}, t_k={t_k}",
            q.shape(),
            k_store.shape(),
            v_store.shape()
        )));
    }
    match sel {
        QsaSelection::AllCausal => {
            let ks = k_store.try_slice(2, 0, t_k)?;
            let vs = v_store.try_slice(2, 0, t_k)?;
            AttnImpl::Exact.attend(q, &ks, &vs, scale, AttnMask::Causal { offset, window: 0 })
        }
        QsaSelection::Gathered { key_idx, row_counts, max_keys, .. } => {
            if key_idx.shape() != [b, tq, *max_keys] || row_counts.len() != tq {
                return Err(Error::InvalidArgument("QsaSelection::Gathered shape mismatch".into()));
            }
            let gq = h / hkv;
            let (dt, dev) = (q.dtype(), q.device());
            let sc = Array::scalar(scale, dev)?.try_astype(dt)?;

            let run_tile = |start: usize, end: usize| -> Result<Array> {
                let sub_q = end - start;
                let tile_counts = &row_counts[start..end];
                let tile_max = tile_counts.iter().copied().max().unwrap_or(0);
                if tile_max == 0 {
                    return Err(Error::Internal("QsaSelection tile has 0 selected keys".into()));
                }
                let all_full = tile_counts.iter().all(|&m| m == tile_max);
                let valid_masks = if all_full {
                    None
                } else {
                    let mut vm = vec![0u32; sub_q * tile_max];
                    for (ri, &cnt) in tile_counts.iter().enumerate() {
                        for cell in vm[ri * tile_max..ri * tile_max + cnt].iter_mut() {
                            *cell = 1;
                        }
                    }
                    let base_vm = Array::from_indices(&vm, &[sub_q, 1, tile_max], dev)?;
                    let vm_s = base_vm.try_broadcast_to(&[sub_q, gq, tile_max])?;
                    let vm_v = base_vm
                        .try_reshape(&[sub_q, tile_max, 1])?
                        .try_broadcast_to(&[sub_q, tile_max, d])?;
                    let ninf_s = Array::scalar(f32::NEG_INFINITY, dev)?
                        .try_astype(dt)?
                        .try_broadcast_to(&[sub_q, gq, tile_max])?;
                    let zero_v = Array::scalar(-0.0, dev)?
                        .try_astype(dt)?
                        .try_broadcast_to(&[sub_q, tile_max, d])?;
                    Some((vm_s, ninf_s, vm_v, zero_v))
                };

                let mut batch_outs = Vec::with_capacity(b);
                for bi in 0..b {
                    let idx_bi = key_idx
                        .try_slice(0, bi, bi + 1)?
                        .try_slice(1, start, end)?
                        .try_slice(2, 0, tile_max)?
                        .try_reshape(&[sub_q, tile_max])?;
                    let mut head_outs = Vec::with_capacity(hkv);
                    for hi in 0..hkv {
                        let k_head = k_store
                            .try_slice(0, bi, bi + 1)?
                            .try_slice(1, hi, hi + 1)?
                            .try_reshape(&[cap, d])?;
                        let v_head = v_store
                            .try_slice(0, bi, bi + 1)?
                            .try_slice(1, hi, hi + 1)?
                            .try_reshape(&[cap, d])?;
                        let k_sel = crate::kvcache::store::widened(&k_head.try_take_rows(&idx_bi)?, dt)?;
                        let mut v_sel = crate::kvcache::store::widened(&v_head.try_take_rows(&idx_bi)?, dt)?;
                        let q_bh = q
                            .try_slice(0, bi, bi + 1)?
                            .try_slice(1, hi * gq, (hi + 1) * gq)?
                            .try_slice(2, start, end)?
                            .try_reshape(&[gq, sub_q, d])?
                            .try_transpose(&[1, 0, 2])?;
                        let mut s = q_bh
                            .try_matmul(&k_sel.try_transpose(&[0, 2, 1])?)?
                            .try_binary(&sc, BinaryOp::Mul)?;
                        if let Some((vm_s, ninf_s, vm_v, zero_v)) = &valid_masks {
                            s = Array::try_where(vm_s, &s, ninf_s)?;
                            v_sel = Array::try_where(vm_v, &v_sel, zero_v)?;
                        }
                        let out_bh = s
                            .try_softmax(-1)?
                            .try_matmul(&v_sel)?
                            .try_transpose(&[1, 0, 2])?
                            .try_reshape(&[1, gq, sub_q, d])?;
                        head_outs.push(out_bh);
                    }
                    let hrefs: Vec<&Array> = head_outs.iter().collect();
                    let b_out = if hrefs.len() == 1 {
                        head_outs.swap_remove(0)
                    } else {
                        Array::try_concatenate(&hrefs, 1)?
                    };
                    batch_outs.push(b_out);
                }
                let brefs: Vec<&Array> = batch_outs.iter().collect();
                if brefs.len() == 1 {
                    Ok(batch_outs.swap_remove(0))
                } else {
                    Array::try_concatenate(&brefs, 0)
                }
            };

            if tq <= SPARSE_GATHER_Q_TILE {
                return run_tile(0, tq);
            }
            let mut tiles = Vec::with_capacity(tq.div_ceil(SPARSE_GATHER_Q_TILE));
            let mut start = 0usize;
            while start < tq {
                let end = (start + SPARSE_GATHER_Q_TILE).min(tq);
                tiles.push(run_tile(start, end)?);
                start = end;
            }
            let refs: Vec<&Array> = tiles.iter().collect();
            Array::try_concatenate(&refs, 2)
        }
    }
}

/// GQA softmax attention over an explicit `[B, T_q, T_k]` additive selection mask
/// (`0.0` kept, `-inf` masked).
pub fn sparse_gqa_attention(q: &Array, k: &Array, v: &Array, scale: f32, sel_mask: &Array) -> Result<Array> {
    let (&[b, h, tq, d], &[bk, hkv, tk, dk]) = (q.shape(), k.shape()) else {
        return Err(Error::InvalidArgument(format!(
            "sparse_gqa_attention expects 4-D Q/K/V, got Q {:?}, K {:?}",
            q.shape(),
            k.shape()
        )));
    };
    if bk != b || dk != d || v.shape() != [b, hkv, tk, d] || h == 0 || hkv == 0 || !h.is_multiple_of(hkv) || sel_mask.shape() != [b, tq, tk] {
        return Err(Error::InvalidArgument(format!(
            "sparse_gqa_attention shape mismatch: Q {:?}, K {:?}, V {:?}, mask {:?}",
            q.shape(),
            k.shape(),
            v.shape(),
            sel_mask.shape()
        )));
    }
    let gq = h / hkv;
    let (dt, dev) = (q.dtype(), q.device());
    let k5t = k.try_reshape(&[b, hkv, 1, tk, d])?.try_transpose(&[0, 1, 2, 4, 3])?;
    let v5 = v.try_reshape(&[b, hkv, 1, tk, d])?;
    let sc = Array::scalar(scale, dev)?.try_astype(dt)?;
    let run_tile = |q_sub: &Array, m_sub: &Array, sub_q: usize| -> Result<Array> {
        let q5 = q_sub.try_reshape(&[b, hkv, gq, sub_q, d])?;
        let s = q5.try_matmul(&k5t)?.try_binary(&sc, BinaryOp::Mul)?;
        let s = s.try_binary(&m_sub.try_reshape(&[b, 1, 1, sub_q, tk])?, BinaryOp::Add)?;
        s.try_softmax(-1)?.try_matmul(&v5)?.try_reshape(&[b, h, sub_q, d])
    };
    if tq <= SPARSE_Q_TILE {
        return run_tile(q, sel_mask, tq);
    }
    let mut tiles = Vec::with_capacity(tq.div_ceil(SPARSE_Q_TILE));
    let mut start = 0usize;
    while start < tq {
        let end = (start + SPARSE_Q_TILE).min(tq);
        let qs = q.try_slice(2, start, end)?;
        let ms = sel_mask.try_slice(1, start, end)?;
        tiles.push(run_tile(&qs, &ms, end - start)?);
        start = end;
    }
    let refs: Vec<&Array> = tiles.iter().collect();
    Array::try_concatenate(&refs, 2)
}
