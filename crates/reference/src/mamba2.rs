//! The Mamba2 selective state-space recurrence (Nemotron-H): the spec of `mamba2.metal`
//! (docs/FP_CONTRACT_NEMOTRON_H.md). For one column `(b, h, p)` (one channel of one head),
//! with state row `s = S[b, h, p, 0..N]` (f32), per token in order:
//!   x_dt = x * dt                                    (dt is already `softplus(dt_raw + bias)`)
//!   s_n  = (s_n * da) + (B_n * x_dt)                 (both products rounded, then the sum)
//!   y    = lane_sum(s, C)                            (output with the updated state)
//! where `da = exp(dt * A)` is computed by the caller, `B` and `C` are the token's group row
//! (`g = h / (H / G)`) and `lane_sum` is the gated delta rule's: lane `l` (0..32) owns
//! `n = l, l + 32, ...` and chains `p_l = fma(s_n, c_n, p_l)` in ascending `n`, then the xor
//! butterfly over the lanes. The skip `D * x`, the gate and the norm are separate ops.

use crate::linear_attention::lane_sum;
use crate::ops::{add, mul};

/// Shape of one `mamba2_scan` call.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ScanDims {
    pub b: usize,
    pub t: usize,
    /// B / C groups.
    pub g: usize,
    pub h: usize,
    /// State size per channel.
    pub n: usize,
    /// Channels per head.
    pub p: usize,
}

impl ScanDims {
    /// State elements: B·H·P·N.
    pub fn state_len(&self) -> usize {
        self.b * self.h * self.p * self.n
    }
    /// Output elements: B·T·H·P.
    pub fn y_len(&self) -> usize {
        self.b * self.t * self.h * self.p
    }
}

/// One token's step on one state row `s` (N values): `b`, `c` the token's group rows, `x_dt`
/// this channel's `x * dt`, `da` the head's decay. Returns the channel's output.
pub fn step(s: &mut [f32], b: &[f32], c: &[f32], x_dt: f32, da: f32) -> f32 {
    for (sn, &bn) in s.iter_mut().zip(b) {
        *sn = add(mul(*sn, da), mul(bn, x_dt));
    }
    lane_sum(s, c)
}

/// The recurrence of column `(b, h, p)` over all T tokens. Row-major f32 inputs: `x`
/// `[B, T, H, P]`, `dt` and `da` `[B, T, H]`, `bm` and `cm` `[B, T, G, N]`. `s` is the
/// column's state row, updated in place; returns `y[b, t, h, p]` for each t.
#[allow(clippy::too_many_arguments)]
pub fn column(d: &ScanDims, x: &[f32], dt: &[f32], da: &[f32], bm: &[f32], cm: &[f32], b: usize, h: usize, p: usize, s: &mut [f32]) -> Vec<f32> {
    let g = h / (d.h / d.g);
    (0..d.t)
        .map(|t| {
            let bt = b * d.t + t;
            let gh = bt * d.h + h;
            let bc = (bt * d.g + g) * d.n;
            step(s, &bm[bc..bc + d.n], &cm[bc..bc + d.n], mul(x[gh * d.p + p], dt[gh]), da[gh])
        })
        .collect()
}

/// The whole call: (new state `[B, H, P, N]`, y `[B, T, H, P]`) as f32 values.
pub fn mamba2_scan(d: &ScanDims, x: &[f32], dt: &[f32], da: &[f32], bm: &[f32], cm: &[f32], state: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let mut st = state.to_vec();
    let mut y = vec![0.0f32; d.y_len()];
    for b in 0..d.b {
        for h in 0..d.h {
            for p in 0..d.p {
                let row = ((b * d.h + h) * d.p + p) * d.n;
                let ys = column(d, x, dt, da, bm, cm, b, h, p, &mut st[row..row + d.n]);
                for (t, yv) in ys.into_iter().enumerate() {
                    y[((b * d.t + t) * d.h + h) * d.p + p] = yv;
                }
            }
        }
    }
    (st, y)
}
