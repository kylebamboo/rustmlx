//! Affine group quantisation in the MLX checkpoint format, and its dequantisation spec.
//!
//! Format (MLX-compatible): W [n, k] quantised along k in groups of `group`; `bits` in {4, 8};
//! values packed little-endian into u32 words (value j of a word at bits [j*bits, (j+1)*bits));
//! packed shape [n, k*bits/32]; `scales` and `biases` [n, k/group] in the model dtype.
//!
//! Dequantisation (the spec; mirrored by `quant.metal`):
//!   w[n, k] = R(fma(scale[n, k/group], q[n, k], bias[n, k/group]))   R = round to dtype
//! `quantized_matmul` uses the f32 value [`dequant_f32`] (no R) in the segmented chains of
//! [`crate::linalg::seg_dot`] (docs/FP_CONTRACT.md "Quantised matmul family"). This is MLX
//! *format* compatibility, not MLX bit compatibility.

use crate::dtype::Dtype;
use crate::elementwise::min_combine;
use crate::fp::flush;
use crate::ops::{div, fma, sub};
use crate::reduce::max_combine;

pub fn check(k: usize, group: usize, bits: u32) -> Result<(), String> {
    if !matches!(bits, 4 | 8) {
        return Err(format!("bits must be 4 or 8, got {bits}"));
    }
    if !matches!(group, 32 | 64 | 128) {
        return Err(format!("group must be 32, 64 or 128, got {group}"));
    }
    if k == 0 || !k.is_multiple_of(group) {
        return Err(format!("k = {k} must be a positive multiple of group {group}"));
    }
    Ok(())
}

/// Packed u32 words per row.
pub fn words_per_row(k: usize, bits: u32) -> usize {
    k * bits as usize / 32
}

/// The quantised integer q[n, k] from packed words.
#[inline]
pub fn q_at(packed: &[u32], k_total: usize, bits: u32, n: usize, k: usize) -> u32 {
    let per = 32 / bits as usize;
    let w = packed[n * words_per_row(k_total, bits) + k / per];
    (w >> ((k % per) as u32 * bits)) & ((1u32 << bits) - 1)
}

/// Layout of one quantised weight matrix.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct QuantSpec {
    /// Input features (the quantised axis).
    pub k: usize,
    pub group: usize,
    pub bits: u32,
    /// Dtype of scales, biases and the dequantised values.
    pub dt: Dtype,
}

/// Dequantised value w[n, k] in f32 before the rounding R: fma(scale, q, bias) with the
/// parameters widened exactly from `spec.dt`. The weight value of `quantized_matmul`
/// (docs/FP_CONTRACT.md "Quantised matmul family": weights stay f32 in the chain).
#[inline]
pub fn dequant_f32(spec: &QuantSpec, packed: &[u32], scales: &[u32], biases: &[u32], n: usize, k: usize) -> f32 {
    let QuantSpec { k: k_total, group, bits, dt } = *spec;
    let g = n * (k_total / group) + k / group;
    let q = q_at(packed, k_total, bits, n, k) as f32; // exact (< 256)
    fma(dt.load(scales[g]), q, dt.load(biases[g]))
}

/// Dequantised value w[n, k] (the spec of `dequantize`): R(fma(scale, q, bias)).
/// `scales`/`biases` are stored bits.
#[inline]
pub fn dequant_at(spec: &QuantSpec, packed: &[u32], scales: &[u32], biases: &[u32], n: usize, k: usize) -> f32 {
    spec.dt.load(spec.dt.store(dequant_f32(spec, packed, scales, biases, n, k)))
}

/// (packed u32 words, scale bits, bias bits) as produced by [`quantize`].
pub type Quantized = (Vec<u32>, Vec<u32>, Vec<u32>);

/// Quantise W [n, k] (f32 values) to (packed, scales bits, biases bits). Per group:
/// bias = min, scale = (max - min) / (2^bits - 1) (or 1 if the group is constant), both
/// rounded to `dt`; q = clamp(rint((w - bias_t) / scale_t), 0, 2^bits - 1) using the rounded
/// parameters. Host-side preparation; deterministic (only `ops`). Errors on invalid
/// (k, group, bits), `w.len() != n * k`, a non-finite weight, or a group whose range (or
/// rounded scale/bias) is not finite in `dt`.
pub fn quantize(w: &[f32], n: usize, k: usize, group: usize, bits: u32, dt: Dtype) -> Result<Quantized, String> {
    check(k, group, bits)?;
    if n.checked_mul(k) != Some(w.len()) {
        return Err(format!("quantize: {} weights for [{n}, {k}]", w.len()));
    }
    if let Some(i) = w.iter().position(|v| !v.is_finite()) {
        return Err(format!("quantize: non-finite weight {} at index {i}", w[i]));
    }
    let levels = ((1u32 << bits) - 1) as f32;
    let per = 32 / bits as usize;
    let mut packed = vec![0u32; n * words_per_row(k, bits)];
    let (mut scales, mut biases) = (vec![], vec![]);
    for row in 0..n {
        for g0 in (0..k).step_by(group) {
            let vals: Vec<f32> = w[row * k + g0..row * k + g0 + group].iter().map(|&v| flush(v)).collect();
            // Explicit selections, not `f32::min`/`max`: std leaves the ±0 tie unspecified, and
            // the bias bits would follow it. Here -0 < +0, as AArch64 `fminnm`/`fmaxnm` give.
            let (lo, hi) = vals.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), &v| (min_combine(a, v), max_combine(b, v)));
            let range = sub(hi, lo);
            let scale = if range > 0.0 { div(range, levels) } else { 1.0 };
            let (s_bits, b_bits) = (dt.store(scale), dt.store(lo));
            let (s, b) = (dt.load(s_bits), dt.load(b_bits));
            if !range.is_finite() || !s.is_finite() || !b.is_finite() {
                return Err(format!("quantize: row {row} group at {g0} has range {range}, not representable in {}", dt.name()));
            }
            scales.push(s_bits);
            biases.push(b_bits);
            for (j, &v) in vals.iter().enumerate() {
                let q = crate::ops::rint(div(sub(v, b), s)).clamp(0.0, levels) as u32;
                let kk = g0 + j;
                packed[row * words_per_row(k, bits) + kk / per] |= q << ((kk % per) as u32 * bits);
            }
        }
    }
    Ok((packed, scales, biases))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Bound (FP_CONTRACT): s/2, plus for 16-bit parameters the clamp error
    /// (2^bits - 1)·|range/levels - s| + |lo - b|, plus rounding the result to the dtype.
    /// For f32 the extra terms are ~0 and the bound is half a step.
    #[test]
    fn roundtrip_error_is_bounded() {
        // random data: 8-bit bf16 reaches ~0.8 steps here (the clamp case), so the
        // 16-bit terms are exercised, not just stated
        let (n, k) = (64, 128);
        let mut r = crate::rng::Rng::new(5);
        let w: Vec<f32> = (0..n * k).map(|_| r.uniform(-1.0, 1.0)).collect();
        for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
            let rel_out = match dt {
                Dtype::F32 => 2f64.powi(-24),
                Dtype::F16 => 2f64.powi(-11),
                _ => 2f64.powi(-8),
            };
            for bits in [4u32, 8] {
                let levels = ((1u32 << bits) - 1) as f64;
                for group in [32usize, 64, 128] {
                    let (p, s, b) = quantize(&w, n, k, group, bits, dt).unwrap();
                    let spec = QuantSpec { k, group, bits, dt };
                    let mut worst_steps: f64 = 0.0;
                    for row in 0..n {
                        for kk in 0..k {
                            let gi = row * (k / group) + kk / group;
                            let g = &w[row * k + kk / group * group..][..group];
                            let lo = g.iter().fold(f32::INFINITY, |a, &v| a.min(v)) as f64;
                            let hi = g.iter().fold(f32::NEG_INFINITY, |a, &v| a.max(v)) as f64;
                            let (st, bt) = (dt.load(s[gi]) as f64, dt.load(b[gi]) as f64);
                            let d = dequant_at(&spec, &p, &s, &b, row, kk) as f64;
                            let bound = 0.5 * st + levels * ((hi - lo) / levels - st).abs() + (lo - bt).abs() + d.abs() * rel_out;
                            let err = (d - w[row * k + kk] as f64).abs();
                            assert!(err <= bound * 1.0001, "{dt:?} bits {bits} group {group}: err {err} > bound {bound}");
                            worst_steps = worst_steps.max(err / st);
                        }
                    }
                    if dt == Dtype::F32 {
                        assert!(worst_steps <= 0.5001, "f32 is half a step: {worst_steps}");
                    }
                }
            }
        }
    }

    #[test]
    fn quantize_rejects_bad_input() {
        let w = vec![0.5f32; 2 * 64];
        assert!(quantize(&w, 2, 100, 32, 4, Dtype::F32).is_err(), "k not a multiple / length mismatch");
        assert!(quantize(&w, 2, 64, 32, 0, Dtype::F32).is_err());
        assert!(quantize(&w, 2, 64, 32, 32, Dtype::F32).is_err());
        assert!(quantize(&w, 3, 64, 32, 4, Dtype::F32).is_err(), "length mismatch");
        for bad in [f32::INFINITY, f32::NAN] {
            let mut v = w.clone();
            v[5] = bad;
            assert!(quantize(&v, 2, 64, 32, 4, Dtype::F32).is_err(), "{bad}");
        }
        let mut v = w.clone();
        v[0] = f32::MAX;
        v[1] = -f32::MAX; // range overflows
        assert!(quantize(&v, 2, 64, 32, 4, Dtype::F32).is_err());
        let mut v = w;
        v[0] = 1e6; // fine in f32, bias/scale overflow f16
        v[1] = -1e6;
        assert!(quantize(&v, 2, 64, 32, 4, Dtype::F32).is_ok());
        assert!(quantize(&v, 2, 64, 32, 4, Dtype::F16).is_err());
        assert!(check(100, 32, 4).is_err() && check(128, 48, 4).is_err() && check(128, 32, 3).is_err());
    }
}
