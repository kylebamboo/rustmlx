//! Elementwise ops: the per-element spec of `elementwise.metal`.
//! (Index/stride handling is integer-exact and lives in the array backends.)

use crate::fp::{canon, flush};
use crate::ops;
use crate::reduce::max_combine;

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    /// Selection on bit-flushed operands; NaN wins; tie (+0/-0) -> +0.
    Maximum,
    /// Selection on bit-flushed operands; NaN wins; tie (+0/-0) -> -0.
    Minimum,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum UnaryOp {
    Exp,
    /// Sign-bit flip (no arithmetic: a subnormal stays subnormal).
    Neg,
    /// Sign-bit clear.
    Abs,
    /// `maximum(x, +0)`.
    Relu,
    /// Owned natural log (`math::log_f32`).
    Log,
    /// Hardware sqrt: correctly rounded under the FTZ model (measured exhaustively).
    Sqrt,
    /// Hardware rsqrt: correctly rounded under the FTZ model (measured exhaustively).
    Rsqrt,
}

/// Comparisons on bit-flushed operands (IEEE: -0 == +0, NaN unordered); u32 0/1 result.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum CompareOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

/// `minimum` combine (mirror of `reduce::max_combine`): NaN -> canonical NaN; the smaller
/// value; on a tie (incl. +0 vs -0) the negative one.
#[inline]
pub fn min_combine(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        return f32::from_bits(crate::fp::CANONICAL_NAN_F32);
    }
    if b < a || (a == b && b.is_sign_negative()) { b } else { a }
}

/// The comparison result for (a, b) after flushing both.
#[inline]
pub fn compare(op: CompareOp, a: f32, b: f32) -> bool {
    let (a, b) = (flush(a), flush(b));
    match op {
        CompareOp::Eq => a == b,
        CompareOp::Ne => a != b,
        CompareOp::Lt => a < b,
        CompareOp::Le => a <= b,
        CompareOp::Gt => a > b,
        CompareOp::Ge => a >= b,
    }
}

/// op(a, b) in f32 with GPU primitive semantics (no NaN canonicalisation: the store does it).
#[inline]
pub fn binary_f32(op: BinaryOp, a: f32, b: f32) -> f32 {
    match op {
        BinaryOp::Add => ops::add(a, b),
        BinaryOp::Sub => ops::sub(a, b),
        BinaryOp::Mul => ops::mul(a, b),
        BinaryOp::Div => ops::div(a, b),
        BinaryOp::Maximum => max_combine(flush(a), flush(b)),
        BinaryOp::Minimum => min_combine(flush(a), flush(b)),
    }
}

/// SwiGLU as the graph `astype(silu(g32) * u32, dt)` evaluates it, op for op, with every
/// intermediate stored as f32 (canonical NaN): g32 = g, u32 = u (exact widening loads),
/// neg = g32 * -1, e = exp(neg), d = 1 + e, s = g32 / d, p = s * u32. Returns p; the
/// caller stores it in the output dtype. Twin of the `swiglu` kernel.
pub fn swiglu_f32(g: f32, u: f32) -> f32 {
    let (g, u) = (canon(g), canon(u));
    let neg = binary(BinaryOp::Mul, g, -1.0);
    let e = unary(UnaryOp::Exp, neg);
    let d = binary(BinaryOp::Add, 1.0, e);
    let s = binary(BinaryOp::Div, g, d);
    binary(BinaryOp::Mul, s, u)
}

/// y = canon(op(a, b)): the f32 kernel's per-element result.
#[inline]
pub fn binary(op: BinaryOp, a: f32, b: f32) -> f32 {
    canon(binary_f32(op, a, b))
}

#[inline]
pub fn unary(op: UnaryOp, a: f32) -> f32 {
    match op {
        UnaryOp::Exp => crate::math::exp_f32(a), // already canonical
        UnaryOp::Neg => canon(f32::from_bits(a.to_bits() ^ 0x8000_0000)),
        UnaryOp::Abs => canon(f32::from_bits(a.to_bits() & 0x7fff_ffff)),
        UnaryOp::Relu => max_combine(flush(a), 0.0),
        UnaryOp::Log => crate::math::log_f32(a),
        UnaryOp::Sqrt => canon(ops::sqrt(a)),
        UnaryOp::Rsqrt => canon(ops::rsqrt(a)),
    }
}
