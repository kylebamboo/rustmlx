//! Rotary position embeddings.
//!
//! Two parts:
//! 1. **Tables (host only, f64):** `inv_freq_i = base^(-2i/dims)`, `angle = (pos * scale) *
//!    inv_freq_i`, then cos/sin rounded to f32. Computed with the owned f64 `exp`/`ln`/
//!    `sin_cos` below, which use only IEEE + - * / (no libm, no fma), so the tables are
//!    bit-identical on every IEEE-754 platform and OS. They are uploaded as input data.
//!    Frequency scaling (linear, dynamic NTK, llama3, YaRN) changes `inv_freq_i`, and YaRN
//!    multiplies the tables by its attention factor (docs/FP_CONTRACT_ROPE.md).
//! 2. **Rotation (the GPU-mirrored spec, f32 `ops`):** for each pair (x1, x2) with table
//!    (c, s): `y1 = x1*c - x2*s`, `y2 = x2*c + x1*s`, each product separately rounded.
//!    Pairs are (i, i + dims/2) (split-half) or (2i, 2i+1) (traditional/interleaved);
//!    features at index >= dims pass through. Twin of `rope.metal`.

use crate::ops::{add, mul, sub};

// ---------------------------------------------------------------------------------------
// Owned f64 elementary functions (host-side table generation only)

/// 1.5 * 2^52: adding and subtracting it rounds to the nearest integer (ties to even) for
/// |x| < 2^51, using only IEEE addition.
const ROUND_MAGIC: f64 = 6_755_399_441_055_744.0;

fn rint_f64(x: f64) -> f64 {
    (x + ROUND_MAGIC) - ROUND_MAGIC
}

const LN2_HI: f64 = f64::from_bits(0x3fe6_2e42_fee0_0000); // ln 2, high 32 bits (k*LN2_HI exact)
const LN2_LO: f64 = f64::from_bits(0x3dea_39ef_3579_3c76);
const INV_LN2: f64 = f64::from_bits(0x3ff7_1547_652b_82fe);

/// 2^k for k in [-1022, 1023] by construction of the exponent bits.
fn pow2i_f64(k: i64) -> f64 {
    f64::from_bits(((k + 1023) as u64) << 52)
}

/// exp(x) for f64, |x| <= 700: Cody-Waite reduction by ln 2, Taylor to degree 17.
pub fn exp_f64(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x > 700.0 {
        return f64::INFINITY;
    }
    if x < -700.0 {
        return 0.0;
    }
    let k = rint_f64(x * INV_LN2);
    let r = (x - k * LN2_HI) - k * LN2_LO;
    let mut p = 1.0;
    let mut term = 1.0;
    for i in 1..=17 {
        term *= r; // (term * r) / i: keep the original evaluation order
        term /= i as f64;
        p += term;
    }
    let ki = k as i64;
    let k1 = ki / 2;
    (p * pow2i_f64(k1)) * pow2i_f64(ki - k1)
}

/// ln(x) for finite x > 0 (normal f64): x = m * 2^e with m in [sqrt(1/2), sqrt(2)),
/// ln x = e*ln2 + 2*atanh(s), s = (m-1)/(m+1), odd series to s^27.
pub fn ln_f64(x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x.is_infinite() {
        return x;
    }
    let bits = x.to_bits();
    let mut e = ((bits >> 52) & 0x7ff) as i64 - 1023;
    let mut m = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000); // [1, 2)
    if m > f64::from_bits(0x3ff6_a09e_667f_3bcd) {
        // > sqrt(2): halve the mantissa (exact) and bump the exponent
        m *= 0.5;
        e += 1;
    }
    let s = (m - 1.0) / (m + 1.0);
    let s2 = s * s;
    let mut sum = 0.0;
    let mut pw = s;
    for i in 0..14 {
        sum += pw / (2 * i + 1) as f64;
        pw *= s2;
    }
    let ef = e as f64;
    ef * LN2_HI + (ef * LN2_LO + 2.0 * sum)
}

// pi/2 split into pieces with trailing zeros (fdlibm __ieee754_rem_pio2 constants):
// n * PIO2_1/2/3 are exact for |n| < 2^20.
const PIO2_1: f64 = f64::from_bits(0x3ff9_21fb_5440_0000);
const PIO2_2: f64 = f64::from_bits(0x3dd0_b461_1a60_0000);
const PIO2_3: f64 = f64::from_bits(0x3ba3_198a_2e00_0000);
const PIO2_3T: f64 = f64::from_bits(0x397b_839a_2520_49c1);
const INV_PIO2: f64 = f64::from_bits(0x3fe4_5f30_6dc9_c883);

/// Largest |x| for which the reduction below is accurate (n < 2^20 quarter turns).
pub const SIN_COS_MAX_ARG: f64 = 1_600_000.0;

/// (sin x, cos x) for |x| <= SIN_COS_MAX_ARG: 4-piece Cody-Waite reduction by pi/2, then
/// Taylor series on |r| <= pi/4 (degree 21/20) and quadrant selection.
pub fn sin_cos_f64(x: f64) -> (f64, f64) {
    if !x.is_finite() || x.abs() > SIN_COS_MAX_ARG {
        return (f64::NAN, f64::NAN);
    }
    let n = rint_f64(x * INV_PIO2);
    let r = (((x - n * PIO2_1) - n * PIO2_2) - n * PIO2_3) - n * PIO2_3T;
    let r2 = r * r;
    // sin r = r - r^3/3! + ..., cos r = 1 - r^2/2! + ...
    let (mut s, mut c) = (0.0, 0.0);
    let (mut ts, mut tc) = (r, 1.0);
    for i in 0..11 {
        s += ts;
        c += tc;
        let k = (2 * i + 2) as f64;
        ts = -ts * r2 / (k * (k + 1.0));
        tc = -tc * r2 / ((k - 1.0) * k);
    }
    match (n as i64).rem_euclid(4) {
        0 => (s, c),
        1 => (c, -s),
        2 => (-s, -c),
        _ => (-c, s),
    }
}

/// floor(x) for |x| < 2^51 (exact; NaN propagates).
pub fn floor_f64(x: f64) -> f64 {
    let r = rint_f64(x);
    if r > x { r - 1.0 } else { r }
}

/// ceil(x) for |x| < 2^51 (exact; NaN propagates).
pub fn ceil_f64(x: f64) -> f64 {
    let r = rint_f64(x);
    if r < x { r + 1.0 } else { r }
}

/// The f64 nearest pi.
pub const PI: f64 = f64::from_bits(0x4009_21fb_5444_2d18);

// ---------------------------------------------------------------------------------------
// Frequency scaling (docs/FP_CONTRACT_ROPE.md, "Inverse frequencies")

/// A RoPE frequency-scaling scheme with its parameters resolved from a config (see
/// `rustmlx::rope::scaling_from_config`). Each variant's inverse frequencies and attention
/// factor are pinned op for op in docs/FP_CONTRACT_ROPE.md.
#[derive(Clone, Debug, PartialEq, Default)]
pub enum Scaling {
    /// Plain RoPE (`rope_type` `default`, which includes multimodal `mrope_section`s).
    #[default]
    None,
    /// `inv_j = e_j / factor`.
    Linear { factor: f64 },
    /// Dynamic NTK-aware: the base grows with the sequence length once it exceeds
    /// `max_position_embeddings`.
    Dynamic { factor: f64, max_position_embeddings: f64 },
    /// Llama 3.1: smooth per-frequency interpolation.
    Llama3 { factor: f64, low_freq_factor: f64, high_freq_factor: f64, original_max_position_embeddings: f64 },
    /// Per-frequency divisors, llama.cpp's `freq_factors` (a GGUF `rope_freqs.weight`, e.g. the
    /// converter's Llama 3.1 factors): `inv_j = e_j / f64(divisors[j])`, `divisors.len() == d / 2`.
    FreqDivisors { divisors: Vec<f32> },
    /// YaRN: a ramp between interpolated and extrapolated frequencies, and an attention
    /// factor applied to the tables.
    Yarn { factor: f64, original_max_position_embeddings: f64, beta_fast: f64, beta_slow: f64, truncate: bool, attention_factor: f64 },
}

impl Scaling {
    /// The factor cos and sin are multiplied by (YaRN's `mscale`); 1 for every other scheme.
    pub fn attention_factor(&self) -> f64 {
        match self {
            Scaling::Yarn { attention_factor, .. } => *attention_factor,
            _ => 1.0,
        }
    }
}

/// YaRN's `g(s, m)`: 1 for s <= 1, else `((0.1 * m) * ln s) + 1`.
pub fn yarn_mscale(s: f64, m: f64) -> f64 {
    if s <= 1.0 { 1.0 } else { ((0.1 * m) * ln_f64(s)) + 1.0 }
}

/// The default inverse frequencies `e_j = exp(-((2j) / d) * ln base)`, j < d/2.
pub fn default_inv_freq(dims: usize, base: f64) -> Vec<f64> {
    let ln_base = ln_f64(base);
    (0..dims / 2).map(|j| exp_f64(-((2 * j) as f64 / dims as f64) * ln_base)).collect()
}

/// The inverse frequencies of `scaling` for `dims` rotary features. `seq_len` is the
/// sequence length L of the forward (read by `Dynamic` only).
pub fn inv_freq(dims: usize, base: f64, scaling: &Scaling, seq_len: u64) -> Vec<f64> {
    let e = default_inv_freq(dims, base);
    let d = dims as f64;
    if let Scaling::FreqDivisors { divisors } = scaling {
        return e.iter().zip(divisors).map(|(&x, &f)| x / f64::from(f)).collect();
    }
    match *scaling {
        Scaling::None | Scaling::FreqDivisors { .. } => e,
        Scaling::Linear { factor } => e.iter().map(|&x| x / factor).collect(),
        Scaling::Dynamic { factor, max_position_embeddings: m } => {
            let l = seq_len as f64;
            if l <= m {
                return e;
            }
            let r = ((factor * l) / m) - (factor - 1.0);
            let b = base * exp_f64((d / (d - 2.0)) * ln_f64(r));
            default_inv_freq(dims, b)
        }
        Scaling::Llama3 { factor, low_freq_factor: lo, high_freq_factor: hi, original_max_position_embeddings: l0 } => {
            let (w_lo, w_hi) = (l0 / lo, l0 / hi);
            e.iter()
                .map(|&x| {
                    let wl = (2.0 * PI) / x;
                    if wl < w_hi {
                        x
                    } else if wl > w_lo {
                        x / factor
                    } else {
                        let s = ((l0 / wl) - lo) / (hi - lo);
                        (((1.0 - s) * x) / factor) + (s * x)
                    }
                })
                .collect()
        }
        Scaling::Yarn { factor, original_max_position_embeddings: l0, beta_fast, beta_slow, truncate, .. } => {
            let two_ln_base = 2.0 * ln_f64(base);
            let corr = |b: f64| (d * ln_f64(l0 / ((b * 2.0) * PI))) / two_ln_base;
            let (mut lo, mut hi) = (corr(beta_fast), corr(beta_slow));
            if truncate {
                (lo, hi) = (floor_f64(lo), ceil_f64(hi));
            }
            let lo = if lo > 0.0 { lo } else { 0.0 };
            if hi > d - 1.0 {
                hi = d - 1.0;
            }
            if lo == hi {
                hi += 0.001;
            }
            e.iter()
                .enumerate()
                .map(|(j, &x)| {
                    let lin = (j as f64 - lo) / (hi - lo);
                    let ramp = lin.clamp(0.0, 1.0); // NaN-propagating, as torch.clamp
                    let xf = 1.0 - ramp;
                    ((x / factor) * (1.0 - xf)) + (x * xf)
                })
                .collect()
        }
    }
}

// ---------------------------------------------------------------------------------------
// Tables and rotation

/// cos/sin tables for positions `offset .. offset + t` from the inverse frequencies `inv`
/// (one per rotary pair): `angle = (pos * scale) * inv_j`, then `flush(f32(amp * cos))`
/// and `flush(f32(amp * sin))`. Each table is [t, inv.len()], row-major, f32.
pub fn tables_from_inv_freq(offset: u32, t: usize, inv: &[f64], scale: f64, amp: f64) -> (Vec<f32>, Vec<f32>) {
    let mut cos = Vec::with_capacity(t * inv.len());
    let mut sin = Vec::with_capacity(t * inv.len());
    for p in 0..t {
        let pos = (offset as f64 + p as f64) * scale;
        for &f in inv {
            let (s, c) = sin_cos_f64(pos * f);
            cos.push(crate::fp::flush((amp * c) as f32)); // RNE; flushed to match GPU operand DAZ
            sin.push(crate::fp::flush((amp * s) as f32));
        }
    }
    (cos, sin)
}

/// cos/sin tables in which every (row, pair) has its own integer position (multi-axis RoPE:
/// M-RoPE / vision RoPE): `angle = (pos[r * n + j] * scale) * inv_j` with `n = inv.len()`, then
/// as [`tables_from_inv_freq`]. With `pos[r * n + j] = offset + r` this is exactly
/// `tables_from_inv_freq(offset, rows, ..)`, bit for bit. `pos.len()` must be a multiple of `n`.
pub fn tables_from_positions(pos: &[u32], inv: &[f64], scale: f64, amp: f64) -> (Vec<f32>, Vec<f32>) {
    let n = inv.len().max(1);
    let mut cos = Vec::with_capacity(pos.len());
    let mut sin = Vec::with_capacity(pos.len());
    for row in pos.chunks(n) {
        for (&p, &f) in row.iter().zip(inv) {
            let (s, c) = sin_cos_f64((p as f64 * scale) * f);
            cos.push(crate::fp::flush((amp * c) as f32));
            sin.push(crate::fp::flush((amp * s) as f32));
        }
    }
    (cos, sin)
}

/// cos/sin tables for positions `offset .. offset + t` and `dims` rotary features
/// (`dims` even). Each table is [t, dims/2], row-major, f32. `scale` multiplies positions
/// (linear position scaling); use 1.0 for none.
pub fn tables(offset: u32, t: usize, dims: usize, base: f64, scale: f64) -> (Vec<f32>, Vec<f32>) {
    tables_from_inv_freq(offset, t, &default_inv_freq(dims, base), scale, 1.0)
}

/// The tables of a scaling scheme: [`inv_freq`] and the scheme's attention factor, with
/// position scale 1. `seq_len` as in [`inv_freq`].
pub fn scaled_tables(offset: u32, t: usize, dims: usize, base: f64, scaling: &Scaling, seq_len: u64) -> (Vec<f32>, Vec<f32>) {
    tables_from_inv_freq(offset, t, &inv_freq(dims, base, scaling, seq_len), 1.0, scaling.attention_factor())
}

/// Rotate one position's feature vector `x` (length d >= dims) with table rows `c`, `s`
/// (length dims/2). Returns f32 values to be stored in the array dtype.
pub fn rotate(x: &[f32], c: &[f32], s: &[f32], dims: usize, traditional: bool) -> Vec<f32> {
    let half = dims / 2;
    let mut y = x.to_vec();
    for j in 0..half {
        let (i1, i2) = if traditional { (2 * j, 2 * j + 1) } else { (j, j + half) };
        let (x1, x2) = (x[i1], x[i2]);
        y[i1] = sub(mul(x1, c[j]), mul(x2, s[j]));
        y[i2] = add(mul(x2, c[j]), mul(x1, s[j]));
    }
    y
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rel(a: f64, b: f64) -> f64 {
        if a == b { 0.0 } else { (a - b).abs() / b.abs().max(1e-300) }
    }

    /// Accuracy against the platform libm (test-only comparison; the tables never use it).
    #[test]
    fn owned_f64_functions_are_accurate() {
        let mut worst: f64 = 0.0;
        for i in 0..20_000 {
            let x = -690.0 + i as f64 * 0.0691;
            worst = worst.max(rel(exp_f64(x), x.exp()));
        }
        assert!(worst < 1e-14, "exp rel err {worst:e}");
        let mut worst: f64 = 0.0;
        for i in 1..20_000 {
            let x = (i as f64 * 0.37).powi(3) * 1e-6 + 1e-300 * i as f64;
            worst = worst.max((ln_f64(x) - x.ln()).abs() / x.ln().abs().max(1.0));
        }
        assert!(worst < 1e-14, "ln err {worst:e}");
        let mut worst: f64 = 0.0;
        for i in 0..200_000 {
            let x = (i as f64 - 100_000.0) * 7.919; // up to ~8e5 rad
            let (s, c) = sin_cos_f64(x);
            worst = worst.max((s - x.sin()).abs()).max((c - x.cos()).abs());
        }
        assert!(worst < 1e-12, "sin/cos abs err {worst:e}");
    }

    #[test]
    fn tables_match_libm_after_rounding_to_f32() {
        let (c, s) = tables(0, 4096, 128, 10_000.0, 1.0);
        let half = 64;
        let mut differ = 0;
        for p in 0..4096 {
            for i in 0..half {
                let f = 10_000f64.powf(-((2 * i) as f64) / 128.0);
                let a = p as f64 * f;
                let (wc, ws) = (a.cos() as f32, a.sin() as f32);
                let (gc, gs) = (c[p * half + i], s[p * half + i]);
                assert!(crate::fp::ulp_diff(gc, wc) <= 1 && crate::fp::ulp_diff(gs, ws) <= 1, "p={p} i={i}");
                differ += (gc != wc) as usize + (gs != ws) as usize;
            }
        }
        assert!(differ < 64, "{differ} table entries differ from libm by 1 ulp");
    }

    #[test]
    fn rotation_layouts_and_passthrough() {
        let x = [1.0, 2.0, 3.0, 4.0, 9.0];
        let (c, s) = ([0.0, 1.0], [1.0, 0.0]); // pair 0 rotated by 90 deg, pair 1 by 0
        assert_eq!(rotate(&x, &c, &s, 4, false), vec![-3.0, 2.0, 1.0, 4.0, 9.0]);
        assert_eq!(rotate(&x, &c, &s, 4, true), vec![-2.0, 1.0, 3.0, 4.0, 9.0]);
    }

    #[test]
    fn owned_floor_and_ceil_are_exact() {
        for x in [-3.0, -2.5, -0.5, -0.0, 0.0, 0.25, 0.5, 1.0, 1.5, 2.5, 3.0, 7.999_999_999, 1e15 + 0.5, -1e15 - 0.5] {
            assert_eq!(floor_f64(x), x.floor(), "floor {x}");
            assert_eq!(ceil_f64(x), x.ceil(), "ceil {x}"); // values: the sign of a zero may differ
        }
        assert!(floor_f64(f64::NAN).is_nan() && ceil_f64(f64::NAN).is_nan());
        assert_eq!(PI, std::f64::consts::PI);
    }
}
