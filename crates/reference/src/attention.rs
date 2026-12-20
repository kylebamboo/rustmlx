//! Scaled dot-product attention: the spec of `attention.metal`.
//!
//! Defined as the unfused graph, op for op, including the dtype rounding of every
//! intermediate the graph would store (so the fused kernel provably equals
//! `softmax((q @ k^T) * scale + mask) @ v` built from the individual ops):
//!   s_j  = R(dot_chain_d(q_d, k_jd))           R = round to dtype and widen back (store/load)
//!   s_j  = R(s_j * scale_t)                    scale_t = R(scale)
//!   s_j  = R(s_j + mask_j)  (masked modes only; mask_j = +0 if visible else -inf)
//!   p    = R(softmax_row(s))                   fixed-tree max/sum (norm::softmax_row)
//!   o_d  = dot_chain_j(p_j, v_jd)              FMA chain over keys in order, stored once
//! Visibility with a mask: key j is visible to query i iff j <= offset + i and, with a
//! window w > 0, (offset + i) - j < w.

use crate::dtype::Dtype;
use crate::linalg::dot_chain;
use crate::norm::softmax_row;
use crate::ops::{add, mul};

/// Masking mode for one attention call.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Mask {
    None,
    /// Causal with query positions starting at `offset` (KV-cache continuation); `window`
    /// = 0 means unlimited, otherwise a sliding window of that many keys.
    Causal { offset: u32, window: u32 },
    /// Symmetric bidirectional sliding window: key `j` is visible to query `i` iff
    /// `|i - j| <= half_window` (e.g. ModernBERT `local_attention / 2`, EmbeddingGemma SWA).
    BidirectionalWindow { half_window: u32 },
}

impl Mask {
    pub fn visible(self, i: usize, j: usize) -> Option<bool> {
        match self {
            Mask::None => None,
            Mask::Causal { offset, window } => {
                let pos = offset as usize + i;
                Some(j <= pos && (window == 0 || pos - j < window as usize))
            }
            Mask::BidirectionalWindow { half_window } => {
                Some(i.abs_diff(j) <= half_window as usize)
            }
        }
    }
}

/// Per-call constants of an attention row computation.
#[derive(Copy, Clone, Debug)]
pub struct AttnSpec {
    pub tk: usize,
    pub d: usize,
    /// Already rounded to the dtype: R(scale).
    pub scale_t: f32,
    pub mask: Mask,
    pub dt: Dtype,
}

/// Query row `i`. `k`, `v` are row-major [tk, d] (already loaded). Returns f32 outputs to be
/// stored with `spec.dt.store`.
pub fn attention_row(spec: &AttnSpec, q: &[f32], k: &[f32], v: &[f32], i: usize) -> Vec<f32> {
    let AttnSpec { tk, d, scale_t, mask, dt } = *spec;
    let r = |x: f32| dt.load(dt.store(x));
    let s: Vec<f32> = (0..tk)
        .map(|j| {
            let mut sj = r(dot_chain(d, |dd| q[dd], |dd| k[j * d + dd]));
            sj = r(mul(sj, scale_t));
            match mask.visible(i, j) {
                None => sj,
                Some(vis) => r(add(sj, if vis { 0.0 } else { f32::NEG_INFINITY })),
            }
        })
        .collect();
    let p: Vec<f32> = softmax_row(&s).into_iter().map(r).collect();
    (0..d).map(|dd| dot_chain(tk, |j| p[j], |j| v[j * d + dd])).collect()
}
