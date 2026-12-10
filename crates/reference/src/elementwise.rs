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
