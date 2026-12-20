//! GLM-5 / GLM-5.3 / GLM-5.3-Flash (`Glm5Next` / `GlmMoeDsa`) architecture & building blocks:
//! - **mHC** (Manifold-Constrained Hyper-Connections): Sinkhorn-Knopp projection onto the
//!   `n x n` Birkhoff polytope (`sinkhorn_knopp`) + `n`-stream residual pre/post mixing (both
//!   `0-ULP` T2 exact and fused T1 Metal kernels).
//! - **DSA + KPool + IndexShare** (Dynamic Sparse Latent Attention): `index_kpool=4` compressed
//!   Lightning Indexer (`index_kpool_compress`, `dsa_select_topk_kpool`), cross-layer & MTP
//!   `IndexShare` reuse (`DsaIndexShareCache`), and sparse latent attention (`dsa_sparse_mla`).
//! - **End-to-end `Glm5Next` hybrid model**: 3:1 KDA + DSA layers + 4-stream mHC with hybrid
//!   recurrent + latent KV cache checkpointing.

pub mod kpool;
pub mod mhc_t1;
pub mod model;
pub mod mtp;
pub use kpool::{
    DSA_INVALID_IDX, GLM5_DEFAULT_INDEX_KPOOL, dsa_select_topk_kpool, index_kpool_compress,
};
pub use mhc_t1::{
    T1_MHC_MAX_STREAMS, kda_recurrence_mode, mhc_pre_mix_mode, mhc_sinkhorn_post_mix_mode,
};
pub use model::{Glm5Config, Glm5Extra, Glm5LayerKind};
pub use mtp::{GLM5_MTP_DEFAULT_K, Glm5MtpBlock, Glm5MtpHead, Glm5MtpHnorm, Glm5MtpState};

use crate::{Array, BinaryOp, CompareOp, Dtype, Error, Result};

/// Default Sinkhorn-Knopp normalization iterations (DeepSeek mHC paper uses 20).
pub const MHC_DEFAULT_SINKHORN_ITERS: usize = 20;

/// Project raw mixing logits `[..., n, n]` onto the Birkhoff polytope of doubly stochastic
/// matrices via `iters` alternating row/column normalizations (`0-ULP` GPU == CPU).
pub fn sinkhorn_knopp(logits: &Array, iters: usize) -> Result<Array> {
    if logits.ndim() < 2 {
        return Err(Error::InvalidArgument(format!(
            "sinkhorn_knopp: expected rank >= 2 [..., n, n], got {:?}",
            logits.shape()
        )));
    }
    let nd = logits.ndim();
    let (r, c) = (logits.shape()[nd - 2], logits.shape()[nd - 1]);
    if r == 0 || r != c {
        return Err(Error::InvalidArgument(format!(
            "sinkhorn_knopp: expected square last two dims, got [{r}, {c}]"
        )));
    }
    let dev = logits.device();
    let x = logits.try_astype(Dtype::F32)?;
    // Shift by per-matrix max for numerical stability without changing the Sinkhorn fixed point.
    let m_row = x.try_max_axes(&[-1], true)?;
    let m_mat = m_row.try_max_axes(&[-2], true)?;
    let shifted = x.try_binary(&m_mat, BinaryOp::Sub)?;
    let mut m = shifted.try_exp()?;
    let eps = Array::from_slice(&[1e-20f32], &[1], dev)?;
    for _ in 0..iters {
        let rsum = m.try_sum_axes(&[-1], true)?.try_binary(&eps, BinaryOp::Add)?;
        m = m.try_binary(&rsum, BinaryOp::Div)?;
        let csum = m.try_sum_axes(&[-2], true)?.try_binary(&eps, BinaryOp::Add)?;
        m = m.try_binary(&csum, BinaryOp::Div)?;
    }
    Ok(m)
}

/// mHC pre-sublayer stream aggregation: `h_pre @ x_streams` (`[B, T, 1, n] @ [B, T, n, C] -> [B, T, C]`).
pub fn mhc_pre_mix(x_streams: &Array, h_pre: &Array) -> Result<Array> {
    let &[b, t, n, c] = x_streams.shape() else {
        return Err(Error::InvalidArgument(format!(
            "mhc_pre_mix: expected x_streams [B, T, n, C], got {:?}",
            x_streams.shape()
        )));
    };
    let hp = h_pre.try_reshape(&[b, t, 1, n])?.try_astype(x_streams.dtype())?;
    hp.try_matmul(x_streams)?.try_reshape(&[b, t, c])
}

/// mHC post-sublayer doubly-stochastic residual update:
/// `x_{l+1} = H_res @ x_l + H_post * sub_out` (`[B, T, n, C]`).
pub fn mhc_post_mix(
    x_streams: &Array,
    sub_out: &Array,
    h_res: &Array,
    h_post: &Array,
) -> Result<Array> {
    let &[b, t, n, c] = x_streams.shape() else {
        return Err(Error::InvalidArgument(format!(
            "mhc_post_mix: expected x_streams [B, T, n, C], got {:?}",
            x_streams.shape()
        )));
    };
    let dt = x_streams.dtype();
    let hr = h_res.try_astype(dt)?;
    let hp = h_post.try_reshape(&[b, t, n, 1])?.try_astype(dt)?;
    let res_mix = hr.try_matmul(x_streams)?;
    let sub_exp = sub_out.try_reshape(&[b, t, 1, c])?.try_binary(&hp, BinaryOp::Mul)?;
    res_mix.try_binary(&sub_exp, BinaryOp::Add)
}

/// Cross-layer & MTP-iteration `IndexShare` cache (GLM-5.2 / GLM-5.3 / `Glm5Next`): maps an
/// indexer `(share_group_id, mtp_iter)` to the selected top-k key indices (`[B, T_q, K_sel]` `U32`)
/// so subsequent layers in the same group — and, when `share_for_mtp` is enabled
/// (`index_share_for_mtp_iteration`), subsequent MTP draft/verify iterations — skip redundant
/// Lightning Indexer scoring.
#[derive(Default)]
pub struct DsaIndexShareCache {
    groups: std::collections::HashMap<(usize, usize), Array>,
    share_for_mtp: bool,
}

impl DsaIndexShareCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// Create an `IndexShare` cache with explicit `index_share_for_mtp_iteration` policy.
    pub fn with_mtp_sharing(share_for_mtp: bool) -> Self {
        Self { groups: std::collections::HashMap::new(), share_for_mtp }
    }

    pub fn set_share_for_mtp(&mut self, share_for_mtp: bool) {
        self.share_for_mtp = share_for_mtp;
    }

    pub fn share_for_mtp(&self) -> bool {
        self.share_for_mtp
    }

    pub fn get(&self, group_id: usize) -> Option<&Array> {
        self.get_for_mtp(group_id, 0)
    }

    /// Look up cached top-k indices for `(group_id, mtp_iter)`. When `share_for_mtp` is enabled
    /// and `mtp_iter > 0`, falls back to the base step's (`mtp_iter == 0`) indices for `group_id`.
    pub fn get_for_mtp(&self, group_id: usize, mtp_iter: usize) -> Option<&Array> {
        self.groups.get(&(group_id, mtp_iter)).or_else(|| {
            if self.share_for_mtp && mtp_iter > 0 {
                self.groups.get(&(group_id, 0))
            } else {
                None
            }
        })
    }

    pub fn insert(&mut self, group_id: usize, indices: Array) {
        self.insert_for_mtp(group_id, 0, indices);
    }

    pub fn insert_for_mtp(&mut self, group_id: usize, mtp_iter: usize, indices: Array) {
        self.groups.insert((group_id, mtp_iter), indices);
    }

    pub fn clear(&mut self) {
        self.groups.clear();
    }
}

/// Lightning Indexer top-k selection for DeepSeek / GLM-5.3 DSA (`0-ULP` GPU == CPU).
///
/// - `q_idx`: `[B, H_idx, T_q, D_idx]`
/// - `k_idx`: `[B, 1, T_kv, D_idx]` (compressed KPool / indexer keys)
/// - `head_weights`: `[B, H_idx, T_q, 1]` (per-head indexer combination weights)
/// - Returns `U32` selected key indices `[B, T_q, k_eff]` where `k_eff = top_k.min(T_kv)`.
pub fn dsa_select_topk(
    q_idx: &Array,
    k_idx: &Array,
    head_weights: &Array,
    top_k: usize,
    offset: usize,
    causal: bool,
) -> Result<Array> {
    let &[b, h_idx, tq, d_idx] = q_idx.shape() else {
        return Err(Error::InvalidArgument(format!(
            "dsa_select_topk: expected q_idx [B, H_idx, Tq, D_idx], got {:?}",
            q_idx.shape()
        )));
    };
    let &[bk, hk, tk, dk] = k_idx.shape() else {
        return Err(Error::InvalidArgument(format!(
            "dsa_select_topk: expected k_idx [B, 1, Tk, D_idx], got {:?}",
            k_idx.shape()
        )));
    };
    if bk != b || hk != 1 || dk != d_idx || b == 0 || h_idx == 0 || tq == 0 || tk == 0 || top_k == 0 {
        return Err(Error::InvalidArgument("dsa_select_topk: incompatible shapes or empty dim".into()));
    }
    if head_weights.shape() != [b, h_idx, tq, 1] {
        return Err(Error::InvalidArgument(format!(
            "dsa_select_topk: expected head_weights [{b}, {h_idx}, {tq}, 1], got {:?}",
            head_weights.shape()
        )));
    }
    let dev = q_idx.device();
    let q32 = q_idx.try_astype(Dtype::F32)?;
    let k32 = k_idx.try_astype(Dtype::F32)?.try_broadcast_to(&[b, h_idx, tk, d_idx])?;
    let raw = q32.try_matmul(&k32.try_transpose(&[0, 1, 3, 2])?)?; // [B, H_idx, Tq, Tk]
    let zero = Array::from_slice(&[0.0f32], &[1], dev)?;
    let pos = raw.try_compare(&zero, CompareOp::Gt)?;
    let relu = Array::try_where(&pos, &raw, &zero.try_broadcast_to(raw.shape())?)?;
    let hw = head_weights.try_astype(Dtype::F32)?;
    let mut scores = relu.try_binary(&hw, BinaryOp::Mul)?.try_sum_axes(&[1], false)?; // [B, Tq, Tk]

    if causal {
        let q_vec: Vec<f32> = (offset..offset + tq).map(|i| i as f32).collect();
        let k_vec: Vec<f32> = (0..tk).map(|j| j as f32).collect();
        let q_pos = Array::from_slice(&q_vec, &[1, tq, 1], dev)?;
        let k_pos = Array::from_slice(&k_vec, &[1, 1, tk], dev)?;
        let future = k_pos.try_compare(&q_pos, CompareOp::Gt)?.try_broadcast_to(&[b, tq, tk])?;
        let neg_inf = Array::from_slice(&[f32::NEG_INFINITY], &[1], dev)?.try_broadcast_to(&[b, tq, tk])?;
        scores = Array::try_where(&future, &neg_inf, &scores)?;
    }

    let k_eff = top_k.min(tk);
    scores.try_top_k(k_eff)
}

/// Sparse latent attention over top-k selected indices (`topk_idx: [B, T_q, K_sel]` `U32`)
/// reading directly from the compressed latent cache `kv_lat: [B, 1, T_kv, D_k]` (`0-ULP` GPU == CPU).
///
/// When `causal` is true, any selected index `j > offset + i` (which occurs when `offset + i + 1 < K_sel`)
/// is masked to `-inf` prior to softmax so future tokens are never attended.
pub fn dsa_sparse_mla(
    q_lat: &Array,
    kv_lat: &Array,
    topk_idx: &Array,
    dv: usize,
    scale: f32,
    offset: usize,
    causal: bool,
) -> Result<Array> {
    let &[b, h, tq, dk] = q_lat.shape() else {
        return Err(Error::InvalidArgument(format!("dsa_sparse_mla: Q {:?} not 4-D", q_lat.shape())));
    };
    let &[bk, hk, tk, dk_kv] = kv_lat.shape() else {
        return Err(Error::InvalidArgument(format!("dsa_sparse_mla: kv_lat {:?} not 4-D", kv_lat.shape())));
    };
    let &[bi, tqi, k_sel] = topk_idx.shape() else {
        return Err(Error::InvalidArgument(format!("dsa_sparse_mla: topk_idx {:?} not 3-D", topk_idx.shape())));
    };
    if bk != b || hk != 1 || dk_kv != dk || bi != b || tqi != tq
        || b == 0 || h == 0 || tq == 0 || tk == 0 || k_sel == 0 || dv == 0 || dv > dk
    {
        return Err(Error::InvalidArgument("dsa_sparse_mla: incompatible shapes".into()));
    }
    let dt = q_lat.dtype();
    let dev = q_lat.device();
    let mut batch_outs = Vec::with_capacity(b);
    let scale_a = Array::from_slice(&[scale], &[1], dev)?.try_astype(Dtype::F32)?;
    let q_pos = if causal {
        let q_vec: Vec<f32> = (offset..offset + tq).map(|i| i as f32).collect();
        Some(Array::from_slice(&q_vec, &[1, tq, 1, 1], dev)?)
    } else {
        None
    };
    // Table of key positions [0..tk] with row `tk` = +inf so padded/invalid tail indices (`== tk`)
    // are safely gathered and masked to `-inf` without U32 arithmetic.
    let mut k_vec: Vec<f32> = (0..tk).map(|j| j as f32).collect();
    k_vec.push(f32::INFINITY);
    let k_pos_tbl = Array::from_slice(&k_vec, &[tk + 1, 1], dev)?;
    let neg_inf = Array::from_slice(&[f32::NEG_INFINITY], &[1], dev)?.try_broadcast_to(&[h, tq, 1, k_sel])?;
    let tk_f32 = Array::from_slice(&[tk as f32], &[1], dev)?;
    let zero_v = Array::from_slice(&[0.0f32], &[1], dev)?.try_broadcast_to(&[h, tq, k_sel, dv])?;
    let pad_row = Array::from_slice(&vec![0.0f32; dk], &[1, dk], dev)?;
    for bi_i in 0..b {
        let kv_b = kv_lat.try_slice(0, bi_i, bi_i + 1)?.try_reshape(&[tk, dk])?.try_astype(Dtype::F32)?;
        let kv_pad = Array::try_concatenate(&[&kv_b, &pad_row], 0)?; // [tk + 1, dk]
        let idx_b_flat = topk_idx.try_slice(0, bi_i, bi_i + 1)?.try_reshape(&[tq * k_sel])?;
        let gathered = kv_pad.try_take_rows(&idx_b_flat)?.try_reshape(&[1, tq, k_sel, dk])?; // [1, Tq, K_sel, Dk]
        let q_b = q_lat
            .try_slice(0, bi_i, bi_i + 1)?
            .try_reshape(&[h, tq, 1, dk])?
            .try_astype(Dtype::F32)?;
        let g_b = gathered.try_broadcast_to(&[h, tq, k_sel, dk])?;
        let mut scores = q_b
            .try_matmul(&g_b.try_transpose(&[0, 1, 3, 2])?)? // [H, Tq, 1, K_sel]
            .try_binary(&scale_a, BinaryOp::Mul)?;
        // `idx_f < tk` is false for both `idx == tk` (+inf) and `idx > tk` (NaN, e.g. DSA_INVALID_IDX).
        let idx_f = k_pos_tbl.try_take_rows(&idx_b_flat)?.try_reshape(&[1, tq, 1, k_sel])?;
        let valid_s = idx_f.try_compare(&tk_f32, CompareOp::Lt)?.try_broadcast_to(&[h, tq, 1, k_sel])?;
        scores = Array::try_where(&valid_s, &scores, &neg_inf)?;
        if let Some(qp) = &q_pos {
            let ok_causal = idx_f.try_compare(qp, CompareOp::Le)?.try_broadcast_to(&[h, tq, 1, k_sel])?;
            scores = Array::try_where(&ok_causal, &scores, &neg_inf)?;
        }
        let probs = scores.try_softmax(-1)?;
        let valid_v = idx_f
            .try_compare(&tk_f32, CompareOp::Lt)?
            .try_reshape(&[1, tq, k_sel, 1])?
            .try_broadcast_to(&[h, tq, k_sel, dv])?;
        let v_b = Array::try_where(&valid_v, &g_b.try_slice(3, 0, dv)?, &zero_v)?; // [H, Tq, K_sel, Dv]
        let o_b = probs.try_matmul(&v_b)?.try_reshape(&[1, h, tq, dv])?.try_astype(dt)?;
        batch_outs.push(o_b);
    }
    let refs: Vec<&Array> = batch_outs.iter().collect();
    Array::try_concatenate(&refs, 0)
}
