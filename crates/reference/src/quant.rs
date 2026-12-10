//! Affine group quantisation in the MLX checkpoint format, and its dequantisation spec.
//!
//! Format (MLX-compatible): W [n, k] quantised along k in groups of `group`; `bits` in {4, 8};
//! values packed little-endian into u32 words (value j of a word at bits [j*bits, (j+1)*bits));
//! packed shape [n, k*bits/32]; `scales` and `biases` [n, k/group] in the model dtype.
//!
//! Dequantisation (the spec; mirrored by `quant.metal`):
//!   w[n, k] = R(fma(scale[n, k/group], q[n, k], bias[n, k/group]))   R = round to dtype
//! `quantized_matmul(x, w) := matmul(x, dequantize(w).T)`, so the fused kernel must equal the
//! unfused graph bit for bit. This is MLX *format* compatibility, not MLX bit compatibility.

use crate::dtype::Dtype;
use crate::fp::flush;
use crate::ops::{div, fma, sub};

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

/// Dequantised value w[n, k] (the spec): R(fma(scale, q, bias)). `scales`/`biases` are
/// stored bits.
#[inline]
pub fn dequant_at(spec: &QuantSpec, packed: &[u32], scales: &[u32], biases: &[u32], n: usize, k: usize) -> f32 {
    let QuantSpec { k: k_total, group, bits, dt } = *spec;
    let g = n * (k_total / group) + k / group;
    let q = q_at(packed, k_total, bits, n, k) as f32; // exact (< 256)
    dt.load(dt.store(fma(dt.load(scales[g]), q, dt.load(biases[g]))))
}

/// Quantise W [n, k] (f32 values) to (packed, scales bits, biases bits). Per group:
/// bias = min, scale = (max - min) / (2^bits - 1) (or 1 if the group is constant), both
/// rounded to `dt`; q = clamp(rint((w - bias_t) / scale_t), 0, 2^bits - 1) using the rounded
/// parameters. Host-side preparation; deterministic (only `ops`).
pub fn quantize(w: &[f32], n: usize, k: usize, group: usize, bits: u32, dt: Dtype) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
    let levels = ((1u32 << bits) - 1) as f32;
    let per = 32 / bits as usize;
    let mut packed = vec![0u32; n * words_per_row(k, bits)];
    let (mut scales, mut biases) = (vec![], vec![]);
    for row in 0..n {
        for g0 in (0..k).step_by(group) {
            let vals: Vec<f32> = w[row * k + g0..row * k + g0 + group].iter().map(|&v| flush(v)).collect();
            let (lo, hi) = vals.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), &v| (a.min(v), b.max(v)));
            let range = sub(hi, lo);
            let scale = if range > 0.0 { div(range, levels) } else { 1.0 };
            let (s_bits, b_bits) = (dt.store(scale), dt.store(lo));
            let (s, b) = (dt.load(s_bits), dt.load(b_bits));
            scales.push(s_bits);
            biases.push(b_bits);
            for (j, &v) in vals.iter().enumerate() {
                let q = crate::ops::rint(div(sub(v, b), s)).clamp(0.0, levels) as u32;
                let kk = g0 + j;
                packed[row * words_per_row(k, bits) + kk / per] |= q << ((kk % per) as u32 * bits);
            }
        }
    }
    (packed, scales, biases)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_error_is_bounded_by_half_a_step() {
        let (n, k) = (3, 128);
        let w: Vec<f32> = (0..n * k).map(|i| ((i * 37) % 101) as f32 / 50.0 - 1.0).collect();
        for bits in [4u32, 8] {
            for group in [32usize, 64, 128] {
                let (p, s, b) = quantize(&w, n, k, group, bits, Dtype::F32);
                let spec = QuantSpec { k, group, bits, dt: Dtype::F32 };
                for row in 0..n {
                    for kk in 0..k {
                        let d = dequant_at(&spec, &p, &s, &b, row, kk);
                        let step = f32::from_bits(s[row * (k / group) + kk / group]);
                        assert!((d - w[row * k + kk]).abs() <= 0.5 * step * 1.0001, "bits {bits} group {group}");
                    }
                }
            }
        }
        assert!(check(100, 32, 4).is_err() && check(128, 48, 4).is_err() && check(128, 32, 3).is_err());
    }
}
