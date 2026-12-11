//! The gated delta rule (linear attention): the spec of `linear_attention.metal`
//! (docs/FP_CONTRACT.md, "Linear attention (gated delta rule)"). For one value column j of one
//! value head, with state row `s = S[j, 0..Dk]` (f32), per token in order:
//!   s_i = s_i * a                                   (decay first)
//!   kv  = lane_sum(s, k)                            (S^T k)
//!   d   = (v_j - kv) * beta
//!   s_i = fma(k_i, d, s_i)                          (update)
//!   y_j = lane_sum(s, q)                            (output with the updated state)
//! where `lane_sum(s, x)`: lane l (0..32) owns i = l, l + 32, ... (< Dk) and chains
//! `p_l = fma(s_i, x_i, p_l)` in ascending i from +0; then the xor butterfly over the lanes,
//! offsets 16, 8, 4, 2, 1 (`p[l] = p[l] + p[l ^ off]`), lane 0's value.

use crate::ops::{add, fma, mul, sub};

/// Lanes of the per-column reduction (one simdgroup).
pub const LANES: usize = 32;

/// Largest key head dimension the kernels take (8 state elements per lane).
pub const MAX_DK: usize = 256;

/// The 32-lane xor butterfly sum (offsets 16, 8, 4, 2, 1); lane 0's value.
pub fn butterfly_sum(mut v: [f32; LANES]) -> f32 {
    for off in [16, 8, 4, 2, 1] {
        let prev = v;
        for (l, x) in v.iter_mut().enumerate() {
            *x = add(prev[l], prev[l ^ off]);
        }
    }
    v[0]
}

/// `Σ_i s_i · x_i` in the lane order: per-lane FMA chains (lane l: i = l, l + 32, ...), then
/// [`butterfly_sum`].
pub fn lane_sum(s: &[f32], x: &[f32]) -> f32 {
    let mut p = [0.0f32; LANES];
    for (l, pl) in p.iter_mut().enumerate() {
        let mut i = l;
        while i < s.len() {
            *pl = fma(s[i], x[i], *pl);
            i += LANES;
        }
    }
    butterfly_sum(p)
}

/// One token's step on one state row `s` (Dk values): decay `a`, key `k`, query `q` (Dk
/// each), value `v` (this column's), `beta`. Returns the column's output.
pub fn step(s: &mut [f32], q: &[f32], k: &[f32], v: f32, a: f32, beta: f32) -> f32 {
    for x in s.iter_mut() {
        *x = mul(*x, a);
    }
    let kv = lane_sum(s, k);
    let d = mul(sub(v, kv), beta);
    for (x, &ki) in s.iter_mut().zip(k) {
        *x = fma(ki, d, *x);
    }
    lane_sum(s, q)
}

/// Shape of one `gated_delta_rule` call.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct GdrDims {
    pub b: usize,
    pub t: usize,
    pub hk: usize,
    pub hv: usize,
    pub dk: usize,
    pub dv: usize,
}

impl GdrDims {
    /// State elements: B·Hv·Dv·Dk.
    pub fn state_len(&self) -> usize {
        self.b * self.hv * self.dv * self.dk
    }
    /// Output elements: B·T·Hv·Dv.
    pub fn y_len(&self) -> usize {
        self.b * self.t * self.hv * self.dv
    }
}

/// The recurrence for one column `(b, h, j)` over all T tokens. Inputs are f32 values, row-major:
/// q, k [B, T, Hk, Dk]; v [B, T, Hv, Dv]; alpha (= exp(g)), beta [B, T, Hv]. `s` is the column's
/// state row (Dk values), updated in place. Returns y[b, t, h, j] for t = 0..T.
#[allow(clippy::too_many_arguments)]
pub fn column(d: &GdrDims, q: &[f32], k: &[f32], v: &[f32], alpha: &[f32], beta: &[f32], b: usize, h: usize, j: usize, s: &mut [f32]) -> Vec<f32> {
    let kh = h / (d.hv / d.hk);
    (0..d.t)
        .map(|t| {
            let qk = ((b * d.t + t) * d.hk + kh) * d.dk;
            let g = (b * d.t + t) * d.hv + h;
            step(s, &q[qk..qk + d.dk], &k[qk..qk + d.dk], v[g * d.dv + j], alpha[g], beta[g])
        })
        .collect()
}

/// The whole call: returns (new state [B, Hv, Dv, Dk], y [B, T, Hv, Dv]) as f32 values (the
/// caller stores them, canonicalising NaN).
pub fn gated_delta_rule(d: &GdrDims, q: &[f32], k: &[f32], v: &[f32], alpha: &[f32], beta: &[f32], state: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let mut st = state.to_vec();
    let mut y = vec![0.0f32; d.y_len()];
    for b in 0..d.b {
        for h in 0..d.hv {
            for j in 0..d.dv {
                let row = ((b * d.hv + h) * d.dv + j) * d.dk;
                let ys = column(d, q, k, v, alpha, beta, b, h, j, &mut st[row..row + d.dk]);
                for (t, yv) in ys.into_iter().enumerate() {
                    y[((b * d.t + t) * d.hv + h) * d.dv + j] = yv;
                }
            }
        }
    }
    (st, y)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lane_sum_is_chains_then_butterfly() {
        // Dk = 40: lanes 0..8 own two elements, the rest one
        let s: Vec<f32> = (0..40).map(|i| 1.0 + i as f32 * 0.125).collect();
        let x: Vec<f32> = (0..40).map(|i| if i % 3 == 0 { -0.5 } else { 0.75 }).collect();
        let mut p = [0.0f32; LANES];
        for i in 0..40 {
            p[i % 32] = fma(s[i], x[i], p[i % 32]);
        }
        assert_eq!(lane_sum(&s, &x).to_bits(), butterfly_sum(p).to_bits());
    }

    #[test]
    fn zero_beta_only_decays() {
        let mut s = vec![2.0f32; 8];
        let y = step(&mut s, &[1.0; 8], &[1.0; 8], 5.0, 0.5, 0.0);
        assert!(s.iter().all(|&x| x == 1.0));
        assert_eq!(y, 8.0);
    }
}
