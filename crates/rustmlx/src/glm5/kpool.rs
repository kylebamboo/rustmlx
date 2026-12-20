//! Compressed `index_kpool` DSA indexer (`index_kpool=4`, `index_kpool_compress`,
//! `index_kpool_always_select_tail`) and `index_share_for_mtp_iteration` (`0-ULP` GPU == CPU).

use crate::{Array, BinaryOp, CompareOp, Dtype, Error, Result};

/// Default KPool compression factor for GLM-5.3 / `Glm5Next` DSA indexers.
pub const GLM5_DEFAULT_INDEX_KPOOL: usize = 4;

/// Sentinel key index for unused/padded tail slots in ragged `kpool` top-k index tensors;
/// [`crate::glm5::dsa_sparse_mla`] masks any index `>= T_kv` (including this sentinel) to `-inf`.
pub const DSA_INVALID_IDX: u32 = u32::MAX;

/// Compress raw indexer keys `k_raw: [B, T_kv, D_idx]` into `n_pool = T_kv / kpool` pooled
/// block keys `[B, 1, n_pool, D_idx]` by averaging every `kpool` consecutive tokens in `F32`,
/// optionally applying `k_norm` RMSNorm and strided RoPE (`0-ULP` GPU == CPU).
///
/// Returns `Ok(None)` when `T_kv < kpool` (no complete pools yet; only tail tokens exist).
pub fn index_kpool_compress(
    k_raw: &Array,
    kpool: usize,
    k_norm: Option<(&Array, f32)>,
    rope: Option<(&Array, &Array, bool)>,
) -> Result<Option<Array>> {
    let &[b, t_kv, d_idx] = k_raw.shape() else {
        return Err(Error::InvalidArgument(format!(
            "index_kpool_compress: expected k_raw [B, T_kv, D_idx], got {:?}",
            k_raw.shape()
        )));
    };
    if b == 0 || d_idx == 0 || kpool == 0 {
        return Err(Error::InvalidArgument(
            "index_kpool_compress: batch, dim, and kpool must be > 0".into(),
        ));
    }
    let n_pool = t_kv / kpool;
    if n_pool == 0 {
        return Ok(None);
    }
    let dev = k_raw.device();
    let k32 = k_raw.try_astype(Dtype::F32)?;
    let pooled = if kpool == 1 {
        k32.try_reshape(&[b, n_pool, d_idx])?
    } else {
        let kc = k32.try_slice(1, 0, n_pool * kpool)?.try_reshape(&[b, n_pool, kpool, d_idx])?;
        let mut sum = kc.try_slice(2, 0, 1)?.try_reshape(&[b, n_pool, d_idx])?;
        for m in 1..kpool {
            let km = kc.try_slice(2, m, m + 1)?.try_reshape(&[b, n_pool, d_idx])?;
            sum = sum.try_binary(&km, BinaryOp::Add)?;
        }
        sum.try_binary(&Array::scalar(1.0f32 / (kpool as f32), dev)?, BinaryOp::Mul)?
    };
    let normed = match k_norm {
        Some((w, eps)) => pooled.try_rms_norm(w, eps)?,
        None => pooled,
    };
    let out = normed.try_reshape(&[b, 1, n_pool, d_idx])?;
    match rope {
        Some((cos, sin, traditional)) => Ok(Some(out.try_rope(cos, sin, traditional)?)),
        None => Ok(Some(out)),
    }
}

/// Lightning Indexer top-k selection over `kpool`-compressed pool keys (`0-ULP` GPU == CPU).
///
/// - `q_idx`: `[B, H_idx, T_q, D_idx]`
/// - `k_pool`: `Some([B, 1, n_pool, D_idx])` where `n_pool = t_kv / kpool`, or `None` when `n_pool == 0`
/// - `head_weights`: `[B, H_idx, T_q, 1]`
/// - `t_kv`: total raw cached key length (`>= 1`)
/// - `kpool`: pool compression ratio (e.g. `4`)
/// - `top_k`: target token budget (pools selected: `b_sel = (top_k / kpool).max(1).min(n_pool)`)
/// - `always_select_tail`: when `true`, appends the incomplete local tail tokens
///   `(nv * kpool)..` so every query attends its current incomplete pool block without leaking
///   future tokens into pool scores
/// - Returns `U32` token indices `[B, T_q, K_eff]` ready for [`crate::glm5::dsa_sparse_mla`].
#[allow(clippy::too_many_arguments)]
pub fn dsa_select_topk_kpool(
    q_idx: &Array,
    k_pool: Option<&Array>,
    head_weights: &Array,
    t_kv: usize,
    kpool: usize,
    top_k: usize,
    always_select_tail: bool,
    offset: usize,
    causal: bool,
) -> Result<Array> {
    let &[b, h_idx, tq, d_idx] = q_idx.shape() else {
        return Err(Error::InvalidArgument(format!(
            "dsa_select_topk_kpool: expected q_idx [B, H_idx, Tq, D_idx], got {:?}",
            q_idx.shape()
        )));
    };
    if b == 0 || h_idx == 0 || tq == 0 || d_idx == 0 || t_kv == 0 || kpool == 0 || top_k == 0 {
        return Err(Error::InvalidArgument(
            "dsa_select_topk_kpool: dimensions, t_kv, kpool, and top_k must be > 0".into(),
        ));
    }
    if head_weights.shape() != [b, h_idx, tq, 1] {
        return Err(Error::InvalidArgument(format!(
            "dsa_select_topk_kpool: expected head_weights [{b}, {h_idx}, {tq}, 1], got {:?}",
            head_weights.shape()
        )));
    }
    let dev = q_idx.device();
    let n_pool = t_kv / kpool;
    let tail_len = t_kv - n_pool * kpool;

    // When no complete pool exists yet (T_kv < kpool), return all raw tail indices 0..t_kv.
    if n_pool == 0 {
        let mut raw = Vec::with_capacity(b * tq * t_kv);
        for _ in 0..(b * tq) {
            for j in 0..t_kv {
                raw.push(j as u32);
            }
        }
        return Array::from_indices(&raw, &[b, tq, t_kv], dev);
    }

    let kp = k_pool.ok_or_else(|| {
        Error::InvalidArgument(format!(
            "dsa_select_topk_kpool: k_pool is None but n_pool = {n_pool} (t_kv={t_kv}, kpool={kpool})"
        ))
    })?;
    if kp.shape() != [b, 1, n_pool, d_idx] {
        return Err(Error::InvalidArgument(format!(
            "dsa_select_topk_kpool: expected k_pool [{b}, 1, {n_pool}, {d_idx}], got {:?}",
            kp.shape()
        )));
    }

    // Score queries against compressed pools: sum_h(ReLU(q @ k_pool^T) * head_weights).
    let q32 = q_idx.try_astype(Dtype::F32)?;
    let k32 = kp.try_astype(Dtype::F32)?.try_broadcast_to(&[b, h_idx, n_pool, d_idx])?;
    let raw = q32.try_matmul(&k32.try_transpose(&[0, 1, 3, 2])?)?; // [B, H_idx, Tq, n_pool]
    let zero = Array::from_slice(&[0.0f32], &[1], dev)?;
    let pos = raw.try_compare(&zero, CompareOp::Gt)?;
    let relu = Array::try_where(&pos, &raw, &zero.try_broadcast_to(raw.shape())?)?;
    let hw = head_weights.try_astype(Dtype::F32)?;
    let mut scores = relu.try_binary(&hw, BinaryOp::Mul)?.try_sum_axes(&[1], false)?; // [B, Tq, n_pool]

    // Strict causal pool mask: query at p = offset + i only scores complete pools
    // whose last token (blk + 1) * kpool - 1 <= p, i.e., blk < (p + 1) / kpool.
    if causal {
        let nv_vec: Vec<f32> = (0..tq).map(|i| ((offset + i + 1) / kpool) as f32).collect();
        let blk_vec: Vec<f32> = (0..n_pool).map(|j| j as f32).collect();
        let nv_a = Array::from_slice(&nv_vec, &[1, tq, 1], dev)?;
        let blk_a = Array::from_slice(&blk_vec, &[1, 1, n_pool], dev)?;
        let future = blk_a.try_compare(&nv_a, CompareOp::Ge)?.try_broadcast_to(&[b, tq, n_pool])?;
        let neg_inf = Array::from_slice(&[f32::NEG_INFINITY], &[1], dev)?.try_broadcast_to(&[b, tq, n_pool])?;
        scores = Array::try_where(&future, &neg_inf, &scores)?;
    }

    let b_top = (top_k / kpool).max(1);
    let b_sel = b_top.min(n_pool);
    let mut pool_idx = scores.try_top_k(b_sel)?; // [B, Tq, b_sel] U32

    // When causal, queries with fewer than `b_sel` complete pools (nv < b_sel) would otherwise
    // pick `-inf` future/incomplete pools via tie-break, duplicating tail tokens or leaking
    // incomplete-pool tokens. Replace any selected pool `>= nv` with sentinel row `n_pool`.
    if causal {
        let nv_vec: Vec<f32> = (0..tq).map(|i| ((offset + i + 1) / kpool) as f32).collect();
        let nv_a = Array::from_slice(&nv_vec, &[1, tq, 1], dev)?;
        let ppos_v: Vec<f32> = (0..n_pool).map(|j| j as f32).collect();
        let ppos_tbl = Array::from_slice(&ppos_v, &[n_pool, 1], dev)?;
        let pf = ppos_tbl
            .try_take_rows(&pool_idx.try_reshape(&[b * tq * b_sel])?)?
            .try_reshape(&[b, tq, b_sel])?;
        let valid_p = pf.try_compare(&nv_a, CompareOp::Lt)?;
        let sent_p = Array::from_indices(&[n_pool as u32], &[1, 1, 1], dev)?.try_broadcast_to(&[b, tq, b_sel])?;
        pool_idx = Array::try_where(&valid_p, &pool_idx, &sent_p)?;
    }

    // Expand pool_idx -> token indices [B, Tq, b_sel * kpool] via a U32 gather table.
    // Row `n_pool` maps invalid/masked pools to the `t_kv` sentinel.
    let expanded = if kpool == 1 {
        if causal {
            let mut tbl: Vec<u32> = (0..n_pool).map(|blk| blk as u32).collect();
            tbl.push(t_kv as u32);
            let tbl_a = Array::from_indices(&tbl, &[n_pool + 1, 1], dev)?;
            tbl_a.try_take_rows(&pool_idx.try_reshape(&[b * tq * b_sel])?)?.try_reshape(&[b, tq, b_sel])?
        } else {
            pool_idx
        }
    } else {
        let mut tbl = Vec::with_capacity((n_pool + 1) * kpool);
        for blk in 0..n_pool {
            for m in 0..kpool {
                tbl.push((blk * kpool + m) as u32);
            }
        }
        for _ in 0..kpool {
            tbl.push(t_kv as u32);
        }
        let tbl_a = Array::from_indices(&tbl, &[n_pool + 1, kpool], dev)?;
        let flat = pool_idx.try_reshape(&[b * tq * b_sel])?;
        tbl_a.try_take_rows(&flat)?.try_reshape(&[b, tq, b_sel * kpool])?
    };

    if !always_select_tail || kpool == 1 {
        // When `causal && !always_select_tail && kpool > 1`, early queries with `offset + i + 1 < kpool`
        // have zero complete pools (`nv == 0`), so every selected slot is the `t_kv` sentinel -> all-`-inf`
        // softmax -> NaN. Give those queries the raw tokens `0..=offset + i`, which is what one-token
        // decode attends at the same position (the `n_pool == 0` branch above); `n_sel >= kpool` slots fit.
        if causal && kpool > 1 && offset + 1 < kpool {
            let n_sel = b_sel * kpool;
            let mut raw = Vec::with_capacity(tq * n_sel);
            let mut need = Vec::with_capacity(tq);
            for i in 0..tq {
                let p = offset + i;
                need.push(if p + 1 < kpool { 1.0f32 } else { 0.0 });
                raw.extend((0..n_sel).map(|j| if j <= p { j as u32 } else { t_kv as u32 }));
            }
            let zero_f = Array::from_slice(&[0.0f32], &[1, 1, 1], dev)?;
            let replace = Array::from_slice(&need, &[1, tq, 1], dev)?.try_compare(&zero_f, CompareOp::Gt)?;
            let raw_a = Array::from_indices(&raw, &[1, tq, n_sel], dev)?.try_broadcast_to(&[b, tq, n_sel])?;
            return Array::try_where(&replace.try_broadcast_to(&[b, tq, n_sel])?, &raw_a, &expanded);
        }
        return Ok(expanded);
    }

    // Determine tail width: for single-token decode (tq == 1), exact local tail length for the
    // queried position; for multi-token prefill, up to (kpool - 1) local tail tokens per query.
    let tail_slots = if tq == 1 {
        if causal { (offset + 1) % kpool } else { tail_len }
    } else {
        (kpool - 1).min(t_kv)
    };
    if tail_slots == 0 {
        return Ok(expanded);
    }

    let mut tail_v = Vec::with_capacity(b * tq * tail_slots);
    for _ in 0..b {
        for i in 0..tq {
            let (base, limit) = if causal {
                let p = offset + i;
                let nv = ((p + 1) / kpool).min(n_pool);
                (nv * kpool, (p + 1).min(t_kv))
            } else {
                (n_pool * kpool, t_kv)
            };
            for m in 0..tail_slots {
                let pos = base + m;
                tail_v.push(if pos < limit { pos as u32 } else { t_kv as u32 });
            }
        }
    }
    let tail_idx = Array::from_indices(&tail_v, &[b, tq, tail_slots], dev)?;
    Array::try_concatenate(&[&expanded, &tail_idx], 2)
}
