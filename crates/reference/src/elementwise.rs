//! Elementwise ops: the per-element spec of `elementwise.metal`.
//! (Index/stride handling is integer-exact and lives in the array backends.)

use crate::fp::canon;
use crate::ops;

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum UnaryOp {
    Exp,
}

/// op(a, b) in f32 with GPU primitive semantics (no NaN canonicalisation: the store does it).
#[inline]
pub fn binary_f32(op: BinaryOp, a: f32, b: f32) -> f32 {
    match op {
        BinaryOp::Add => ops::add(a, b),
        BinaryOp::Sub => ops::sub(a, b),
        BinaryOp::Mul => ops::mul(a, b),
        BinaryOp::Div => ops::div(a, b),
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
    }
}
