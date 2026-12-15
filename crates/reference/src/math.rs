//! Owned transcendentals. Each function is a line-for-line spec of its MSL twin in
//! `crates/kernels/src/msl/math.metal`. Any change here MUST be mirrored there.

use crate::fp::{CANONICAL_NAN_F32, flush};
use crate::ops::{add, div, fma, mul, rint, sub};

pub const LOG2E: f32 = f32::from_bits(0x3fb8_aa3b); // 1.44269502
const LN2_HI: f32 = f32::from_bits(0x3f31_7200); // 0.693145752 (low 12 bits zero)
const LN2_LO: f32 = f32::from_bits(0x35bf_be8e); // 1.42860677e-6
const EXP_OVERFLOW: f32 = 89.0;
const EXP_UNDERFLOW: f32 = -104.0;

// Taylor coefficients 1/n!, n = 2..7 (rounded to f32)
const C2: f32 = 0.5;
const C3: f32 = f32::from_bits(0x3e2a_aaab);
const C4: f32 = f32::from_bits(0x3d2a_aaab);
const C5: f32 = f32::from_bits(0x3c08_8889);
const C6: f32 = f32::from_bits(0x3ab6_0b61);
const C7: f32 = f32::from_bits(0x3950_0d01);

#[inline]
fn pow2i(k: i32) -> f32 {
    // valid for k in [-126, 127]
    f32::from_bits(((k + 127) as u32) << 23)
}

/// exp(x) for f32. Spec (order matters):
/// 1. NaN -> canonical NaN; x > 89 -> +inf; x < -104 -> +0
/// 2. k = rint(x * LOG2E)                        (ties-to-even)
/// 3. r = fma(-k, LN2_HI, x); r = fma(-k, LN2_LO, r)
/// 4. p = Horner(C7..C2, 1, 1) with fma
/// 5. k1 = k >> 1 (floor), k2 = k - k1; return (p * 2^k1) * 2^k2
///
/// All arithmetic uses [`crate::ops`] (GPU FTZ semantics), so results below 2^-126 are 0.
#[inline]
pub fn exp_f32(x: f32) -> f32 {
    if x.is_nan() {
        return f32::from_bits(CANONICAL_NAN_F32);
    }
    if x > EXP_OVERFLOW {
        return f32::INFINITY;
    }
    if x < EXP_UNDERFLOW {
        return 0.0;
    }
    let k = rint(mul(x, LOG2E));
    let mut r = fma(-k, LN2_HI, x);
    r = fma(-k, LN2_LO, r);
    let mut p = C7;
    p = fma(p, r, C6);
    p = fma(p, r, C5);
    p = fma(p, r, C4);
    p = fma(p, r, C3);
    p = fma(p, r, C2);
    p = fma(p, r, 1.0);
    p = fma(p, r, 1.0);
    let ki = k as i32;
    let k1 = ki >> 1;
    let k2 = ki - k1;
    mul(mul(p, pow2i(k1)), pow2i(k2))
}

// log: musl/fdlibm logf reduction and polynomial (< 1 ulp), as an exact op sequence.
const LOG_LN2_HI: f32 = f32::from_bits(0x3f31_7180); // 0.693138123 (17-bit significand)
const LOG_LN2_LO: f32 = f32::from_bits(0x3717_f7d1); // 9.05800061e-6
const LG1: f32 = f32::from_bits(0x3f2a_aaaa); // 0.666666627
const LG2: f32 = f32::from_bits(0x3ecc_ce13); // 0.400009722
const LG3: f32 = f32::from_bits(0x3e91_e9ee); // 0.284987867
const LG4: f32 = f32::from_bits(0x3e78_9e26); // 0.242790788

/// log(x) for f32 (natural logarithm). Spec (order matters):
/// 1. NaN -> canonical NaN; x is flushed (DAZ, as GPU arithmetic does), so ±0 and
///    subnormals -> -inf; x < 0 -> canonical NaN; +inf -> +inf
/// 2. bits ix = x + (0x3f800000 - 0x3f3504f3) (wrapping); k = (ix >> 23) - 127;
///    m = bits((ix & 0x7fffff) + 0x3f3504f3), so x = 2^k * m with m in [sqrt(2)/2, sqrt(2))
/// 3. f = m - 1; s = f / (2 + f); z = s*s; w = z*z
///    R = z*(LG1 + w*LG3) + w*(LG2 + w*LG4); hfsq = (0.5*f)*f
/// 4. return ((((s*(hfsq + R)) + k*LN2_LO) - hfsq) + f) + k*LN2_HI
///
/// Every step uses [`crate::ops`] (GPU FTZ semantics); separate roundings, no fma.
/// (Mutation note: replacing the last `d + k*LN2_HI` by `fma(k, LN2_HI, d)` is an
/// *equivalent* mutant, since `k*LN2_HI` is exact: LN2_HI = 0x3f317180 has a 17-bit
/// significand (7 trailing zero mantissa bits) and |k| <= 127 needs 7 bits (k = ±128 is a power
/// of two), so the product fits in 24 bits. All 2^32 inputs agree. Fusing
/// `s*(hfsq+R) + k*LN2_LO` instead is caught.)
#[inline]
pub fn log_f32(x: f32) -> f32 {
    if x.is_nan() {
        return f32::from_bits(CANONICAL_NAN_F32);
    }
    let x = flush(x);
    if x == 0.0 {
        return f32::NEG_INFINITY;
    }
    if x < 0.0 {
        return f32::from_bits(CANONICAL_NAN_F32);
    }
    if x == f32::INFINITY {
        return f32::INFINITY;
    }
    let ix = x.to_bits().wrapping_add(0x3f80_0000 - 0x3f35_04f3);
    let k = (ix >> 23) as i32 - 0x7f;
    let m = f32::from_bits((ix & 0x007f_ffff) + 0x3f35_04f3);
    let f = sub(m, 1.0);
    let s = div(f, add(2.0, f));
    let z = mul(s, s);
    let w = mul(z, z);
    let t1 = mul(w, add(LG2, mul(w, LG4)));
    let t2 = mul(z, add(LG1, mul(w, LG3)));
    let r = add(t2, t1);
    let hfsq = mul(mul(0.5, f), f);
    let dk = k as f32; // exact (|k| <= 128)
    let a = mul(s, add(hfsq, r));
    let b = add(a, mul(dk, LOG_LN2_LO));
    let c = sub(b, hfsq);
    let d = add(c, f);
    add(d, mul(dk, LOG_LN2_HI))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fp::ulp_diff;

    #[test]
    fn exp_special_values() {
        assert_eq!(exp_f32(0.0), 1.0);
        assert_eq!(exp_f32(-0.0), 1.0);
        assert_eq!(exp_f32(f32::INFINITY), f32::INFINITY);
        assert_eq!(exp_f32(f32::NEG_INFINITY).to_bits(), 0);
        assert_eq!(exp_f32(f32::NAN).to_bits(), CANONICAL_NAN_F32);
        assert!(exp_f32(f32::from_bits(0x42b1_7217)).is_finite()); // largest x with finite exp
        assert!(exp_f32(f32::from_bits(0x42b1_7218)).is_infinite());
    }

    #[test]
    fn log_special_values() {
        assert_eq!(log_f32(1.0).to_bits(), 0);
        assert_eq!(log_f32(0.0), f32::NEG_INFINITY);
        assert_eq!(log_f32(-0.0), f32::NEG_INFINITY);
        assert_eq!(log_f32(f32::from_bits(1)), f32::NEG_INFINITY, "subnormal input flushes (DAZ)");
        assert_eq!(log_f32(-1.0).to_bits(), CANONICAL_NAN_F32);
        assert_eq!(log_f32(f32::NEG_INFINITY).to_bits(), CANONICAL_NAN_F32);
        assert_eq!(log_f32(f32::INFINITY), f32::INFINITY);
        assert_eq!(log_f32(f32::NAN).to_bits(), CANONICAL_NAN_F32);
        assert_eq!(log_f32(std::f32::consts::E).to_bits(), 1.0f32.to_bits());
    }

    /// Every normal positive input (2^31 - 2^23 of them, ~1 s release): <= 1 ulp from the
    /// correctly rounded f64 result.
    #[test]
    #[ignore]
    fn log_accuracy_all_normal_inputs() {
        let mut worst = (0u64, 0u32);
        for b in 0x0080_0000u32..0x7f80_0000 {
            let x = f32::from_bits(b);
            let d = ulp_diff(log_f32(x), (x as f64).ln() as f32);
            if d > worst.0 {
                worst = (d, b);
            }
        }
        assert!(worst.0 <= 1, "log_f32 worst error {} ulp at {:#010x}", worst.0, worst.1);
    }

    #[test]
    fn log_accuracy_sampled() {
        let mut worst = 0u64;
        let mut b = 0x0080_0000u32;
        while b < 0x7f80_0000 {
            let x = f32::from_bits(b);
            worst = worst.max(ulp_diff(log_f32(x), (x as f64).ln() as f32));
            b += 9973;
        }
        assert!(worst <= 1, "log_f32 worst error {worst} ulp");
    }

    /// Accuracy is not the contract (bit-identity with the GPU is), but track it.
    #[test]
    fn exp_accuracy_sampled() {
        let mut worst = 0u64;
        let mut x = -87.3f32; // exp(-87.3) > 2^-126: stay in the normal output range
        while x < 88.0 {
            let got = exp_f32(x);
            let want = (x as f64).exp() as f32;
            worst = worst.max(ulp_diff(got, want));
            x += 0.000_731;
        }
        assert!(worst <= 3, "exp_f32 worst error {worst} ulp");
    }
}
