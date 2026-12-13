//! Gemma 4 (`gemma4`) scalar reference specification (`docs/FP_CONTRACT_GEMMA4.md`):
//!
//! 1. Owned `gelu_tanh_f32` and `geglu_f32` (zero Metal math-library transcendentals).
//! 2. Post-embedding `sqrt(D)` scaling (`embed_scale_row`).
//! 3. Custom pre-router normalisation & scaling over post-attention residual `u` (`router_input_row`).

use crate::dtype::Dtype;
use crate::fp::canon;
use crate::inkling2::tanh_f32;
use crate::norm::rms_norm_row;
use crate::ops::{add, div, mul, sqrt};

/// `0.044715_f32` (`ggml` `GELU_COEF_A`).
pub const GELU_COEF_A: f32 = 0.044_715;
/// `sqrt(2 / pi)` in `f32` (`0x3f4c422a`, `ggml` `SQRT_2_OVER_PI`).
pub const SQRT_2_OVER_PI: f32 = 0.797_884_6;

#[inline]
fn round_dt(dt: Dtype, v: f32) -> f32 {
    dt.load(dt.store(v))
}

/// Owned `tanh`-approximated GELU in `f32` (`docs/FP_CONTRACT_GEMMA4.md` §1):
/// `(0.5 * x) * (1.0 + tanh_f32((SQRT_2_OVER_PI * x) * (1.0 + GELU_COEF_A * (x * x))))`.
pub fn gelu_tanh_f32(x: f32) -> f32 {
    let x = canon(x);
    let x2 = canon(mul(x, x));
    let ax2 = canon(mul(GELU_COEF_A, x2));
    let poly = canon(add(1.0, ax2));
    let cx = canon(mul(SQRT_2_OVER_PI, x));
    let arg = canon(mul(cx, poly));
    let t = tanh_f32(arg);
    let one_plus_t = canon(add(1.0, t));
    let half_x = canon(mul(0.5, x));
    canon(mul(half_x, one_plus_t))
}

/// `R_dt(gelu_tanh_f32(f32(R_dt(gate))) * f32(R_dt(up)))` (`docs/FP_CONTRACT_GEMMA4.md` §1).
pub fn geglu_f32(gate: f32, up: f32, dt: Dtype) -> f32 {
    let g = gelu_tanh_f32(round_dt(dt, gate));
    let u = canon(round_dt(dt, up));
    round_dt(dt, canon(mul(g, u)))
}

/// `R_dt(f32(R_dt(e)) * sqrt_f32(d as f32))` (`docs/FP_CONTRACT_GEMMA4.md` §2.2).
pub fn embed_scale_row(row: &[f32], dt: Dtype) -> Vec<f32> {
    let s = canon(sqrt(row.len() as f32));
    row.iter().map(|&v| round_dt(dt, canon(mul(round_dt(dt, v), s)))).collect()
}

/// Pre-router input over post-attention residual `u` (`docs/FP_CONTRACT_GEMMA4.md` §3.2 step 2):
/// `(rms_norm(f32(u), 1_D, eps) * (1 / sqrt(D))) * gate_inp_scale`.
pub fn router_input_row(u: &[f32], gate_inp_scale: &[f32], eps: f32, dt: Dtype) -> Vec<f32> {
    assert_eq!(u.len(), gate_inp_scale.len());
    let u32: Vec<f32> = u.iter().map(|&v| round_dt(dt, v)).collect();
    let ones = vec![1.0f32; u.len()];
    let normed = rms_norm_row(&u32, &ones, eps);
    let inv_sqrt_d = canon(div(1.0, canon(sqrt(u.len() as f32))));
    normed
        .into_iter()
        .zip(gate_inp_scale)
        .map(|(n, &sc)| {
            let scaled = canon(mul(n, inv_sqrt_d));
            canon(mul(scaled, canon(sc)))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gelu_tanh_values_and_asymptotics() {
        assert_eq!(gelu_tanh_f32(0.0).to_bits(), 0.0_f32.to_bits());
        assert!((gelu_tanh_f32(1.0) - 0.841_192).abs() < 1e-5);
        assert!((gelu_tanh_f32(-1.0) - (-0.158_808)).abs() < 1e-5);
        assert_eq!(gelu_tanh_f32(-20.0).to_bits(), (-0.0_f32).to_bits());
        assert_eq!(gelu_tanh_f32(20.0), 20.0);
        assert_eq!(geglu_f32(1.0, 2.0, Dtype::F32), mul(gelu_tanh_f32(1.0), 2.0));
    }
}
