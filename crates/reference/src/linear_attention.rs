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

/// The sign-bit flip (`neg` of the contract).
fn neg(x: f32) -> f32 {
    f32::from_bits(x.to_bits() ^ 0x8000_0000)
}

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

/// Kimi Delta Attention (KDA) step: fine-grained channel-wise diagonal decay `a[0..Dk]`
/// (`s_i = s_i * a_i`), followed by the exact same delta-rule update and `lane_sum` output.
pub fn step_kda(s: &mut [f32], q: &[f32], k: &[f32], v: f32, a: &[f32], beta: f32) -> f32 {
    for (x, &ai) in s.iter_mut().zip(a) {
        *x = mul(*x, ai);
    }
    let kv = lane_sum(s, k);
    let d = mul(sub(v, kv), beta);
    for (x, &ki) in s.iter_mut().zip(k) {
        *x = fma(ki, d, *x);
    }
    lane_sum(s, q)
}

/// KDA recurrence for one column `(b, h, j)` over all T tokens (`alpha: [B, T, Hv, Dk]`).
#[allow(clippy::too_many_arguments)]
pub fn kda_column(
    d: GdrDims,
    b: usize,
    h: usize,
    j: usize,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    alpha: &[f32],
    beta: &[f32],
    s: &mut [f32],
) -> Vec<f32> {
    let kh = h / (d.hv / d.hk);
    let mut y = Vec::with_capacity(d.t);
    for t in 0..d.t {
        let qk = ((b * d.t + t) * d.hk + kh) * d.dk;
        let g = (b * d.t + t) * d.hv + h;
        let a_off = g * d.dk;
        y.push(step_kda(
            s,
            &q[qk..qk + d.dk],
            &k[qk..qk + d.dk],
            v[g * d.dv + j],
            &alpha[a_off..a_off + d.dk],
            beta[g],
        ));
    }
    y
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

/// One column's results of the gated delta rule's VJP over a chunk of T tokens
/// (docs/FP_CONTRACT_LINEAR_ATTENTION_GRAD.md): per token t the Dk-vectors `kc`, `qc`
/// (`[t * Dk + i]`) and the scalars `dv`, `dbeta`, `dalpha` (this column's contributions), and
/// `ds0`, the cotangent of the start state row.
#[derive(Clone, Debug, PartialEq)]
pub struct ColumnVjp {
    pub kc: Vec<f32>,
    pub qc: Vec<f32>,
    pub dv: Vec<f32>,
    pub dbeta: Vec<f32>,
    pub dalpha: Vec<f32>,
    pub ds0: Vec<f32>,
}

/// The VJP of [`column`] for column `(b, h, j)`: `s0` is the start state row, `dy` [B, T, Hv, Dv]
/// the output cotangent, `ds` the cotangent row of the final state. Phase 1 recomputes the states
/// with [`step`] (the forward's bits); phase 2 runs the pinned backward steps for t = T-1..0.
#[allow(clippy::too_many_arguments)]
pub fn column_vjp(d: &GdrDims, q: &[f32], k: &[f32], v: &[f32], alpha: &[f32], beta: &[f32], dy: &[f32], b: usize, h: usize, j: usize, s0: &[f32], ds: &[f32]) -> ColumnVjp {
    let (dk, kh) = (d.dk, h / (d.hv / d.hk));
    let at = |t: usize| ((b * d.t + t) * d.hk + kh) * dk;
    let g_of = |t: usize| (b * d.t + t) * d.hv + h;
    // phase 1: S_t after every token
    let mut states = Vec::with_capacity(d.t * dk);
    let mut s = s0.to_vec();
    let mut qc = Vec::with_capacity(d.t * dk);
    for t in 0..d.t {
        let (o, g) = (at(t), g_of(t));
        step(&mut s, &q[o..o + dk], &k[o..o + dk], v[g * d.dv + j], alpha[g], beta[g]);
        let dyt = dy[g * d.dv + j];
        qc.extend(s.iter().map(|&x| mul(dyt, x)));
        states.extend_from_slice(&s);
    }
    // phase 2
    let mut dd = ds.to_vec();
    let (mut kc, mut dv, mut dbeta, mut dalpha) = (vec![0.0; d.t * dk], vec![0.0; d.t], vec![0.0; d.t], vec![0.0; d.t]);
    let mut gg = vec![0.0f32; dk];
    let mut sp = vec![0.0f32; dk];
    let mut pp = vec![0.0f32; dk];
    for t in (0..d.t).rev() {
        let (o, g) = (at(t), g_of(t));
        let (kk, qq) = (&k[o..o + dk], &q[o..o + dk]);
        let prev = if t == 0 { s0 } else { &states[(t - 1) * dk..t * dk] };
        let (a, bt, dyt) = (alpha[g], beta[g], dy[g * d.dv + j]);
        for (x, &p) in sp.iter_mut().zip(prev) {
            *x = mul(p, a);
        }
        let kv = lane_sum(&sp, kk);
        let r = sub(v[g * d.dv + j], kv);
        let delta = mul(r, bt);
        for i in 0..dk {
            gg[i] = fma(qq[i], dyt, dd[i]);
        }
        let ddelta = lane_sum(&gg, kk);
        let dvt = mul(ddelta, bt);
        let dkv = neg(dvt);
        dv[t] = dvt;
        dbeta[t] = mul(ddelta, r);
        for i in 0..dk {
            pp[i] = fma(kk[i], dkv, gg[i]);
        }
        dalpha[t] = lane_sum(&pp, prev);
        for i in 0..dk {
            kc[t * dk + i] = fma(delta, gg[i], mul(dkv, sp[i]));
            dd[i] = mul(pp[i], a);
        }
    }
    ColumnVjp { kc, qc, dv, dbeta, dalpha, ds0: dd }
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
