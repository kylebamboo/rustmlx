//! f32 primitives with *Apple GPU semantics* (measured on M3 by kernels/tests/fp_probe.rs):
//!
//! - DAZ: subnormal inputs are treated as same-signed zero.
//! - IEEE-754 round-to-nearest-even for + - * / sqrt fma (in `math_mode(safe)`).
//! - FTZ with tininess detected BEFORE rounding: if the exact result has magnitude
//!   < 2^-126 the result is a same-signed zero, even when IEEE rounding would round
//!   it up to 2^-126.
//!
//! Every reference op must be built only from these functions (plus exact operations:
//! comparisons, `rint`, bit manipulation, int<->float of exactly representable values). The
//! exception is the GGUF block encoder (`gguf_quant`), which reproduces a CPU library and uses
//! [`ieee`]: plain IEEE-754 binary32 with subnormals kept.

use crate::fp::{CANONICAL_NAN_F32, flush};

const MIN: f64 = f32::MIN_POSITIVE as f64;

#[inline]
fn zero_like(r: f32) -> f32 {
    f32::from_bits(r.to_bits() & 0x8000_0000)
}

#[inline]
pub fn add(a: f32, b: f32) -> f32 {
    // Tiny sums of normals are exact on the subnormal grid, so before/after-rounding agree.
    flush(flush(a) + flush(b))
}

#[inline]
pub fn sub(a: f32, b: f32) -> f32 {
    flush(flush(a) - flush(b))
}

#[inline]
pub fn mul(a: f32, b: f32) -> f32 {
    let (a, b) = (flush(a), flush(b));
    let r = a * b;
    let exact = a as f64 * b as f64; // exact: 24+24 bits < 53
    if exact != 0.0 && exact.abs() < MIN { zero_like(r) } else { r }
}

#[inline]
pub fn div(a: f32, b: f32) -> f32 {
    let (a, b) = (flush(a), flush(b));
    let r = a / b;
    if r.is_finite() && r != 0.0 && (a as f64).abs() < MIN * (b as f64).abs() {
        zero_like(r) // |a/b| < 2^-126 exactly (MIN*|b| is exact in f64)
    } else {
        flush(r)
    }
}

/// True when sqrt(x) is NaN (x already flushed): x is NaN or negative nonzero. Decided on the
/// input bits, so the NaN case never depends on what the host `fsqrt` does with a NaN.
#[inline]
fn sqrt_is_nan(x: f32) -> bool {
    let b = x.to_bits();
    b > 0x7f80_0000 && b != 0x8000_0000
}

/// sqrt(a), correctly rounded; the canonical NaN for NaN or negative nonzero a.
///
/// The NaN case is chosen from the input and the host sqrt only ever sees a non-NaN-producing
/// operand. `canon(flush(a).sqrt())` was not enough: after inlining, LLVM rewrites
/// `isnan(sqrt(x))` to `x < 0 || isnan(x)` and SelectionDAG then folds
/// `select(x < 0, NaN, fsqrt x)` to `fsqrt x` (treating all NaNs as equal), while AArch64
/// `fsqrt` keeps the input payload. Whether that fired depended on inlining and codegen-unit
/// split, so a debug (incremental) build gave `sqrt(0x7fc01234) = 0x7fc01234` and release gave
/// the canonical NaN. The final choice is an integer select, which that fold cannot match.
#[inline]
pub fn sqrt(a: f32) -> f32 {
    let x = flush(a);
    let nan = sqrt_is_nan(x);
    let r = (if nan { 1.0 } else { x }).sqrt().to_bits(); // sqrt of a normal is never tiny
    f32::from_bits(if nan { CANONICAL_NAN_F32 } else { r })
}

/// 1/sqrt(a), correctly rounded; the canonical NaN for NaN or negative nonzero a (decided on
/// the input bits, as in [`sqrt`]). Apple's `rsqrt` in precise mode was verified to equal this
/// for all 2^32 inputs on M3 (kernels::probe::exhaustive). The f64 route is exact enough
/// here because that sweep proves agreement on every input.
#[inline]
pub fn rsqrt(a: f32) -> f32 {
    let x = flush(a);
    if x == 0.0 {
        return f32::INFINITY.copysign(x);
    }
    let nan = sqrt_is_nan(x);
    let r = flush((1.0 / ((if nan { 1.0 } else { x }) as f64).sqrt()) as f32).to_bits();
    f32::from_bits(if nan { CANONICAL_NAN_F32 } else { r })
}

/// fma(a, b, c) = a*b + c with a single rounding.
#[inline]
pub fn fma(a: f32, b: f32, c: f32) -> f32 {
    let (a, b, c) = (flush(a), flush(b), flush(c));
    let r = a.mul_add(b, c);
    if !r.is_finite() || r == 0.0 || r.abs() > f32::MIN_POSITIVE {
        return flush(r);
    }
    // |r| <= MIN: decide |exact| < MIN exactly. p = a*b exact in f64; s + e = p + c exactly.
    let p = a as f64 * b as f64;
    let cc = c as f64;
    let s = p + cc;
    let bb = s - p;
    let e = (p - (s - bb)) + (cc - bb); // TwoSum error term
    // Rounding is monotonic and MIN is representable, so |s| != MIN decides; on a tie use e.
    let tiny = if s.abs() != MIN { s.abs() < MIN } else { (s > 0.0 && e < 0.0) || (s < 0.0 && e > 0.0) };
    if tiny { zero_like(r) } else { r }
}

/// Round to nearest integer, ties to even (exact operation).
#[inline]
pub fn rint(a: f32) -> f32 {
    flush(a).round_ties_even()
}

/// Round to nearest integer, ties away from zero (C `roundf`; exact operation).
#[inline]
pub fn round(a: f32) -> f32 {
    flush(a).round()
}

/// IEEE-754 correctly rounded `f64` square root (host-only T0 algorithms, e.g. Procrustes).
#[inline]
pub fn sqrt_f64(a: f64) -> f64 {
    a.sqrt()
}

/// Plain IEEE-754 binary32 arithmetic with subnormals kept (no DAZ/FTZ): the CPU semantics of
/// llama.cpp's quantiser (macOS arm64 leaves `FPCR.FZ` off). Used by `gguf_quant` only.
pub mod ieee {
    #[inline]
    pub fn add(a: f32, b: f32) -> f32 {
        a + b
    }
    #[inline]
    pub fn sub(a: f32, b: f32) -> f32 {
        a - b
    }
    #[inline]
    pub fn mul(a: f32, b: f32) -> f32 {
        a * b
    }
    #[inline]
    pub fn div(a: f32, b: f32) -> f32 {
        a / b
    }
    #[inline]
    pub fn fma(a: f32, b: f32, c: f32) -> f32 {
        a.mul_add(b, c)
    }
    #[inline]
    pub fn sqrt(a: f32) -> f32 {
        a.sqrt()
    }
    /// C `roundf`: ties away from zero.
    #[inline]
    pub fn round(a: f32) -> f32 {
        a.round()
    }
}
