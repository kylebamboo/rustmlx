//! Inkling 2 (`inkling2` / `inkling2_loop`) scalar reference specification
//! (`docs/FP_CONTRACT_INKLING2.md`):
//!
//! 1. Owned `tanh_f32`, `softcap_f32`, and `situ_f32` (zero Metal math-library transcendentals).
//! 2. Per-head `l2_clip_row` and logarithmic position scale `tau_pos`.
//! 3. Causal short convolution `shortconv_seq` (static + optional dynamic per-head taps).
//! 4. Depth-wise block attention residual mixing `depth_mix_token`.
//! 5. Rank-`R` cross-pass loop forget/gain gate math `loop_control_combine`.

use crate::dtype::Dtype;
use crate::elementwise::{CompareOp, UnaryOp, compare, unary};
use crate::fp::{canon, flush};
use crate::math::{exp_f32, log_f32};
use crate::norm::softmax_row;
use crate::ops::{add, div, mul, rsqrt, sqrt, sub};
use crate::reduce::{max_combine, tree};

const TANH_SPLIT: f32 = 0.625;
const TANH_P0: f32 = -3.333_328e-1;
const TANH_P1: f32 = 1.333_144_2e-1;
const TANH_P2: f32 = -5.373_971_6e-2;
const TANH_P3: f32 = 2.063_909e-2;
const TANH_P4: f32 = -5.704_988_7e-3;
const MIX_RMS_EPS: f32 = 1e-6;

#[inline]
fn round_dt(dt: Dtype, v: f32) -> f32 {
    dt.load(dt.store(v))
}

/// `1 / (1 + exp(-x))` in `f32` (`docs/FP_CONTRACT_INKLING2.md` §1).
#[inline]
pub fn sigmoid_f32(x: f32) -> f32 {
    let neg = canon(mul(canon(x), -1.0));
    let e = exp_f32(neg);
    let d = canon(add(1.0, e));
    canon(div(1.0, d))
}

/// Owned `tanh(x)` in `f32` (`docs/FP_CONTRACT_INKLING2.md` §1): Cephes minimax polynomial on
/// `|x| < 0.625` and overflow-free `(1 - exp(-2|x|)) / (1 + exp(-2|x|))` on `|x| >= 0.625`.
pub fn tanh_f32(x: f32) -> f32 {
    let x = canon(x);
    let a = unary(UnaryOp::Abs, x);
    let z = canon(mul(x, x));
    let p = canon(add(canon(mul(TANH_P4, z)), TANH_P3));
    let p = canon(add(canon(mul(p, z)), TANH_P2));
    let p = canon(add(canon(mul(p, z)), TANH_P1));
    let p = canon(add(canon(mul(p, z)), TANH_P0));
    let zp = canon(mul(z, p));
    let xzp = canon(mul(x, zp));
    let poly = canon(add(x, xzp));

    let neg2a = canon(mul(a, -2.0));
    let e = exp_f32(neg2a);
    let num = canon(sub(1.0, e));
    let den = canon(add(1.0, e));
    let mag = canon(div(num, den));
    let neg_mag = unary(UnaryOp::Neg, mag);
    let rat = if compare(CompareOp::Lt, x, 0.0) { neg_mag } else { mag };

    if compare(CompareOp::Lt, a, TANH_SPLIT) { poly } else { rat }
}

/// `tanh_f32(x * (1 / cap)) * cap` in `f32` (`docs/FP_CONTRACT_INKLING2.md` §1).
#[inline]
pub fn softcap_f32(x: f32, cap: f32) -> f32 {
    let inv = canon(div(1.0, cap));
    let scaled = canon(mul(canon(x), inv));
    canon(mul(tanh_f32(scaled), cap))
}

/// `SiTU(gate, up) = (softcap(gate, beta) * sigmoid(gate)) * softcap(up, linear_beta)` (`§1`).
pub fn situ_f32(gate: f32, up: f32, beta: f32, linear_beta: f32) -> f32 {
    let g_cap = softcap_f32(gate, beta);
    let g_sig = sigmoid_f32(gate);
    let g_act = canon(mul(g_cap, g_sig));
    let u_act = if compare(CompareOp::Gt, linear_beta, 0.0) {
        softcap_f32(up, linear_beta)
    } else {
        canon(up)
    };
    canon(mul(g_act, u_act))
}

/// Per-head L2 clip (`§2.1`): `u = x * scale` (if present), `denom = max(sqrt(sum(u^2)), thr)`,
/// `(u / denom) * thr`.
pub fn l2_clip_row(x: &[f32], scale: Option<&[f32]>, threshold: f32) -> Vec<f32> {
    let u: Vec<f32> = match scale {
        Some(s) => {
            assert_eq!(x.len(), s.len());
            x.iter().zip(s).map(|(&xi, &si)| canon(mul(xi, si))).collect()
        }
        None => x.iter().map(|&xi| canon(xi)).collect(),
    };
    let sq: Vec<f32> = u.iter().map(|&ui| mul(ui, ui)).collect();
    let ss = canon(tree(&sq, 0.0, add));
    let norm = canon(sqrt(ss));
    let denom = max_combine(flush(norm), flush(threshold));
    u.iter().map(|&ui| canon(mul(canon(div(ui, denom)), threshold))).collect()
}

/// Unit-gamma `RMSNorm(x, 1_D, eps)` (`u_i = x_i * rsqrt(mean(x^2) + eps)`).
pub fn rms_norm_unit_row(x: &[f32], eps: f32) -> Vec<f32> {
    let sq: Vec<f32> = x.iter().map(|&v| mul(v, v)).collect();
    let ms = div(tree(&sq, 0.0, add), x.len() as f32);
    let r = rsqrt(add(ms, eps));
    x.iter().map(|&v| canon(mul(v, r))).collect()
}

/// Logarithmic position scale `tau(pos) = 1 + alpha * ln(max(1, (pos + 1) / floor))` (`§2.2`).
pub fn tau_pos(pos: u32, floor: u32, alpha: f32) -> f32 {
    let p1 = canon(add(pos as f32, 1.0));
    let inv_f = canon(div(1.0, floor as f32));
    let ratio = max_combine(flush(canon(mul(p1, inv_f))), 1.0);
    let lg = log_f32(ratio);
    canon(add(canon(mul(lg, alpha)), 1.0))
}

/// Depth-wise block attention residual mix for one token (`§4.1`):
/// `states = [norm(blocks[n-1]), ..., norm(blocks[0]), norm(cur)]`,
/// `probs = softmax((queries @ states^T) * rsqrt(D))`, returns `R_dt(probs @ states)` (`[Q, D]`).
pub fn depth_mix_token(
    blocks: &[&[f32]],
    cur: &[f32],
    queries: &[f32],
    q_cnt: usize,
    dt: Dtype,
) -> Vec<f32> {
    let d = cur.len();
    assert_eq!(queries.len(), q_cnt * d);
    let mut states: Vec<Vec<f32>> = Vec::with_capacity(blocks.len() + 1);
    for b in blocks.iter().rev() {
        assert_eq!(b.len(), d);
        states.push(rms_norm_unit_row(b, MIX_RMS_EPS));
    }
    states.push(rms_norm_unit_row(cur, MIX_RMS_EPS));
    let m = states.len();
    let scale = canon(rsqrt(d as f32));

    // Flatten states^T as [d, m] so `matmul_f32(queries [q_cnt, d], states_t [d, m])` matches the
    // Array matmul FMA accumulation chain bit-for-bit.
    let mut states_t = vec![0.0f32; d * m];
    for (mi, row) in states.iter().enumerate() {
        for (di, &val) in row.iter().enumerate() {
            states_t[di * m + mi] = val;
        }
    }
    let raw = crate::linalg::matmul(queries, &states_t, q_cnt, d, m);
    let mut probs = Vec::with_capacity(q_cnt * m);
    for q in 0..q_cnt {
        let scaled: Vec<f32> = (0..m).map(|mi| canon(mul(raw[q * m + mi], scale))).collect();
        probs.extend_from_slice(&softmax_row(&scaled));
    }
    let flat_states: Vec<f32> = states.into_iter().flatten().collect();
    let out = crate::linalg::matmul(&probs, &flat_states, q_cnt, m, d);
    out.into_iter().map(|v| round_dt(dt, canon(v))).collect()
}

/// Causal short convolution over a single sequence (`§3`):
/// `past` `[(K-1)*C]` (`f32`), `cur` `[T*C]` (`dt`), `weight` `[C*K]` (`[C, K]` row-major `f32`),
/// optional `dynamic` `[T * H_kv * K]` (`f32`); returns `(output [T*C] in dt, new_past [(K-1)*C] in f32)`.
pub fn shortconv_seq(
    past: &[f32],
    cur: &[f32],
    weight: &[f32],
    dynamic: Option<(&[f32], usize)>,
    k_conv: usize,
    c: usize,
    dt: Dtype,
) -> (Vec<f32>, Vec<f32>) {
    assert!(k_conv >= 2 && c > 0);
    assert_eq!(past.len(), (k_conv - 1) * c);
    assert_eq!(weight.len(), c * k_conv);
    assert_eq!(cur.len() % c, 0);
    let t = cur.len() / c;
    let total_t = (k_conv - 1) + t;
    let mut x = Vec::with_capacity(total_t * c);
    x.extend(past.iter().map(|&v| canon(v)));
    x.extend(cur.iter().map(|&v| canon(round_dt(dt, v))));

    let new_past = x[t * c..(t + k_conv - 1) * c].to_vec();

    let mut out = vec![0.0f32; t * c];
    for j in 0..k_conv {
        for ti in 0..t {
            for ci in 0..c {
                let x_val = x[(j + ti) * c + ci];
                let w_val = canon(weight[ci * k_conv + j]);
                let prod = canon(mul(x_val, w_val));
                out[ti * c + ci] = if j == 0 { prod } else { canon(add(out[ti * c + ci], prod)) };
            }
        }
    }

    if let Some((dyn_taps, h_kv)) = dynamic {
        assert_eq!(c % h_kv, 0);
        assert_eq!(dyn_taps.len(), t * h_kv * k_conv);
        let d_h = c / h_kv;
        for lag in 0..k_conv {
            let off = k_conv - 1 - lag;
            for ti in 0..t {
                for h in 0..h_kv {
                    let tap = canon(dyn_taps[(ti * h_kv + h) * k_conv + lag]);
                    for d in 0..d_h {
                        let ci = h * d_h + d;
                        let term = canon(mul(x[(off + ti) * c + ci], tap));
                        out[ti * c + ci] = canon(add(out[ti * c + ci], term));
                    }
                }
            }
        }
    }

    let n_eff = ((if dynamic.is_some() { 2 } else { 1 }) * k_conv + 1) as f32;
    let scale = canon(rsqrt(n_eff));
    let mut y = vec![0.0f32; t * c];
    for i in 0..t * c {
        let cur_f = canon(round_dt(dt, cur[i]));
        let sum = canon(add(cur_f, out[i]));
        y[i] = round_dt(dt, canon(mul(sum, scale)));
    }
    (y, new_past)
}

/// Cross-pass loop controller combine (`§6.3`): `(cur - forget * cur) + gain * msg` in `dt`,
/// given pre-projected `gain_pre` and `forget_pre` (`f32`).
pub fn loop_control_combine(
    cur: &[f32],
    msg: &[f32],
    gain_pre: &[f32],
    forget_pre: &[f32],
    dt: Dtype,
) -> Vec<f32> {
    assert_eq!(cur.len(), msg.len());
    assert_eq!(cur.len(), gain_pre.len());
    assert_eq!(cur.len(), forget_pre.len());
    cur.iter()
        .zip(msg)
        .zip(gain_pre.iter().zip(forget_pre))
        .map(|((&c_in, &m_in), (&gp, &fp))| {
            let c_v = round_dt(dt, c_in);
            let m_v = round_dt(dt, m_in);
            let gain = round_dt(dt, tanh_f32(gp));
            let forget = round_dt(dt, tanh_f32(fp));
            let fc = round_dt(dt, canon(mul(forget, c_v)));
            let kept = round_dt(dt, canon(sub(c_v, fc)));
            let gm = round_dt(dt, canon(mul(gain, m_v)));
            round_dt(dt, canon(add(kept, gm)))
        })
        .collect()
}

/// Fused Inkling 2 relative-position + dynamic zero-sink + causal/SWA attention row specification
/// (`rel_sink_attention.metal`, `docs/FP_CONTRACT_INKLING2.md` §2.3):
/// - `q`: `[d]` (`f32` widened from `dt`)
/// - `k_at(pk)`, `v_at(pk)`: key/value rows `[d]` (`f32` widened from `kv_dt`) for visible
///   positions `pk in w0 ..= min(pq, tk - 1)`
/// - `rel_row`: `[extent + 1]` (`f32` `rel_table[b, h, i, :]`)
///
/// Returns `d` `f32` values to be stored once with `dt.store`.
#[allow(clippy::too_many_arguments)]
pub fn rel_sink_attention_row<'a>(
    q: &[f32],
    tk: usize,
    pq: usize,
    window: usize,
    extent: usize,
    rel_row: &[f32],
    dt: Dtype,
    k_at: impl Fn(usize) -> &'a [f32],
    v_at: impl Fn(usize) -> &'a [f32],
) -> Vec<f32> {
    let d = q.len();
    assert_eq!(rel_row.len(), extent + 1);
    let w0 = if window != 0 && pq + 1 > window { pq + 1 - window } else { 0 };
    if tk == 0 || w0 >= tk {
        return vec![0.0f32; d];
    }
    let pq_end = pq.min(tk - 1);
    if pq_end < w0 {
        return vec![0.0f32; d];
    }
    let n_vis = pq_end - w0 + 1;
    let scale = canon(rsqrt(d as f32));
    let mut scores = Vec::with_capacity(n_vis);
    let mut m = 0.0f32; // lane 0 holds the `0.0_f32` zero-sink column
    for l in 0..n_vis {
        let pk = w0 + l;
        let kj = k_at(pk);
        let dot_t = round_dt(dt, crate::linalg::dot_chain(d, |dd| q[dd], |dd| kj[dd]));
        let qk = canon(mul(dot_t, scale));
        let dist = pq - pk;
        let bucket = dist.min(extent);
        let s = canon(add(canon(add(qk, canon(rel_row[bucket]))), 0.0));
        m = max_combine(m, flush(s));
        scores.push(s);
    }

    let mut pos = Vec::with_capacity(1 + n_vis);
    let mut exps = Vec::with_capacity(1 + n_vis);
    pos.push(0);
    exps.push(exp_f32(sub(0.0, m)));
    for (l, &s) in scores.iter().enumerate() {
        pos.push((w0 + l) + 1);
        exps.push(exp_f32(sub(s, m)));
    }
    let sum = tree(&crate::kvcache::slotted(&pos, &exps), 0.0, add);
    let probs: Vec<f32> = exps[1..].iter().map(|&e| round_dt(dt, div(e, sum))).collect();
    (0..d)
        .map(|dd| crate::linalg::dot_chain(n_vis, |l| probs[l], |l| v_at(w0 + l)[dd]))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tanh_accuracy_and_specials() {
        assert_eq!(tanh_f32(0.0).to_bits(), 0.0f32.to_bits());
        assert_eq!(tanh_f32(-0.0), 0.0);
        assert_eq!(tanh_f32(f32::INFINITY), 1.0);
        assert_eq!(tanh_f32(f32::NEG_INFINITY), -1.0);
        assert!(tanh_f32(f32::NAN).is_nan());
        for i in -2000..=2000 {
            let x = (i as f32) * 0.01;
            let got = tanh_f32(x);
            let want = (x as f64).tanh() as f32;
            let ulp = (got.to_bits() as i64 - want.to_bits() as i64).unsigned_abs();
            assert!(ulp <= 2, "x={x}: got={got} want={want} ulp={ulp}");
        }
    }

    #[test]
    fn l2_clip_caps_norm_to_threshold() {
        let y = l2_clip_row(&[30.0, 40.0], None, 10.0);
        assert!((y[0] - 6.0).abs() < 1e-5 && (y[1] - 8.0).abs() < 1e-5);
        let small = l2_clip_row(&[1.5, -2.0], None, 8.0);
        assert_eq!(small, vec![1.5, -2.0]);
    }
}
