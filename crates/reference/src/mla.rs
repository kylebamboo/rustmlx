//! Pure-Rust T2 reference specification for Multi-head Latent Attention (MLA) over a compressed
//! single-head latent KV cache (`H_kv = 1`, `K_lat: [B, 1, T_kv, D_k]`, `V = K_lat[..., :D_v]`).
//!
//! Matches `crates/kernels/src/msl/mla_attention.metal` op-for-op and `0-ULP` bit-for-bit.

use crate::dtype::Dtype;
use crate::linalg::dot_chain;
use crate::norm::softmax_row;
use crate::fp::CANONICAL_NAN_F32;
use crate::ops::mul;

/// Maximum supported MLA key dimension (`d_c + d_r`, e.g. `512 + 64 = 576 <= 640`).
pub const MLA_MAX_DK: usize = 640;

#[inline]
fn round_dt(dt: Dtype, v: f32) -> f32 {
    dt.load(dt.store(v))
}

/// Exact T2 Multi-head Latent Attention reference.
///
/// - `q`: `[B, H, T_q, D_k]` in `q_dt` (already loaded as `f32`)
/// - `kv_lat`: `[B, 1, T_kv, D_k]` in `kv_dt` (already loaded as `f32`), where the first `d_v`
///   columns are the compressed value latent `C_kv` and the remaining `D_k - d_v` columns are
///   the decoupled RoPE key `k_pe` (which are ignored during `P @ V`).
/// - Returns `[B, H, T_q, d_v]` rounded to `q_dt`.
#[allow(clippy::too_many_arguments)]
pub fn mla_attention(
    q: &[f32],
    kv_lat: &[f32],
    b: usize,
    h: usize,
    tq: usize,
    tk: usize,
    dk: usize,
    dv: usize,
    scale: f32,
    offset: usize,
    causal: bool,
    q_dt: Dtype,
) -> Vec<f32> {
    let scale_r = round_dt(q_dt, scale);
    let mut out = vec![0.0f32; b * h * tq * dv];
    let mut scores = vec![0.0f32; tk];
    for bi in 0..b {
        let kv_b = &kv_lat[bi * tk * dk..(bi + 1) * tk * dk];
        for hi in 0..h {
            for i in 0..tq {
                let n_vis = if causal { (offset + i + 1).min(tk) } else { tk };
                let out_row = &mut out[((bi * h + hi) * tq + i) * dv..((bi * h + hi) * tq + i + 1) * dv];
                if n_vis == 0 {
                    out_row.fill(round_dt(q_dt, f32::from_bits(CANONICAL_NAN_F32)));
                    continue;
                }
                let q_row = &q[((bi * h + hi) * tq + i) * dk..((bi * h + hi) * tq + i + 1) * dk];
                for (j, slot) in scores.iter_mut().enumerate().take(n_vis) {
                    let k_row = &kv_b[j * dk..(j + 1) * dk];
                    let dot = round_dt(q_dt, dot_chain(dk, |dd| q_row[dd], |dd| k_row[dd]));
                    *slot = round_dt(q_dt, mul(dot, scale_r));
                }
                let probs: Vec<f32> = softmax_row(&scores[..n_vis])
                    .into_iter()
                    .map(|p| round_dt(q_dt, p))
                    .collect();
                for (dd, dst) in out_row.iter_mut().enumerate() {
                    let acc = dot_chain(n_vis, |j| probs[j], |j| kv_b[j * dk + dd]);
                    *dst = round_dt(q_dt, acc);
                }
            }
        }
    }
    out
}
