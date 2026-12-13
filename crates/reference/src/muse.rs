//! Muse-Glimmer (`muse-glimmer`) scalar reference specification
//! (`docs/FP_CONTRACT_MUSE_GLIMMER.md`):
//!
//! 1. Per-layer SWA + interleaved-RoPE / NoPE schedule resolution (`swa_pattern_from_period`).
//! 2. Pre-`o_proj` sigmoid attention output gating (`attn_gate_row`).
//! 3. Scaled + `tanh` softcapped vocabulary logits (`post_logits_row`).

use crate::dtype::Dtype;
use crate::elementwise::{CompareOp, compare};
use crate::fp::canon;
use crate::inkling2::{sigmoid_f32, softcap_f32};
use crate::ops::mul;

#[inline]
fn round_dt(dt: Dtype, v: f32) -> f32 {
    dt.load(dt.store(v))
}

/// Resolve `is_swa[0..num_layers]` from a repeating integer period `period` (`period == 0`:
/// all global `false`; `period > 0`: `(i % period) + 1 < period`, e.g. `4 -> [T, T, T, F, ...]`,
/// `docs/FP_CONTRACT_MUSE_GLIMMER.md` §1.1).
pub fn swa_pattern_from_period(num_layers: usize, period: usize) -> Vec<bool> {
    if period <= 1 {
        return vec![false; num_layers];
    }
    (0..num_layers).map(|i| (i % period) + 1 < period).collect()
}

/// `a_gated[d] = R_dt(R_dt(attn[d]) * R_dt(sigmoid_f32(f32(R_dt(gate_proj[d])))))`
/// (`docs/FP_CONTRACT_MUSE_GLIMMER.md` §2.2 step 5).
pub fn attn_gate_row(attn: &[f32], gate_proj: &[f32], dt: Dtype) -> Vec<f32> {
    assert_eq!(attn.len(), gate_proj.len());
    attn.iter()
        .zip(gate_proj)
        .map(|(&a, &g_raw)| {
            let a_dt = round_dt(dt, a);
            let g_sig = round_dt(dt, sigmoid_f32(round_dt(dt, g_raw)));
            round_dt(dt, canon(mul(a_dt, g_sig)))
        })
        .collect()
}

/// Post-head logit scaling and optional `tanh` softcap (`docs/FP_CONTRACT_MUSE_GLIMMER.md` §2.3):
/// `z1 = f32(R_dt(raw)) * logit_scale`, `z2 = softcap_f32(z1, cap)` when `cap > 0` else `z1`,
/// rounded to `dt`.
pub fn post_logits_row(raw: &[f32], logit_scale: Option<f32>, softcap: f32, dt: Dtype) -> Vec<f32> {
    raw.iter()
        .map(|&z0| {
            let mut z = canon(round_dt(dt, z0));
            if let Some(s) = logit_scale {
                z = canon(mul(z, canon(s)));
            }
            if compare(CompareOp::Gt, softcap, 0.0) {
                z = softcap_f32(z, softcap);
            }
            round_dt(dt, z)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn swa_period_4_matches_muse_3_to_1_schedule() {
        let p = swa_pattern_from_period(8, 4);
        assert_eq!(p, vec![true, true, true, false, true, true, true, false]);
        assert_eq!(swa_pattern_from_period(4, 0), vec![false; 4]);
    }

    #[test]
    fn post_logits_scales_and_softcaps_within_bound() {
        let raw = [-500.0_f32, -10.0, 0.0, 10.0, 500.0];
        let out = post_logits_row(&raw, Some(0.196_116_13), 20.0, Dtype::F32);
        assert_eq!(out[2].to_bits(), 0.0_f32.to_bits());
        assert!(out[0] >= -20.0 && out[0] < -19.99);
        assert!(out[4] <= 20.0 && out[4] > 19.99);
        assert_eq!((-out[1]).to_bits(), out[3].to_bits());
    }
}
