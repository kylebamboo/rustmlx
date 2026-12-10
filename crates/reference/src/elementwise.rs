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

/// y = canon(op(a, b)) with GPU primitive semantics.
#[inline]
pub fn binary(op: BinaryOp, a: f32, b: f32) -> f32 {
    canon(match op {
        BinaryOp::Add => ops::add(a, b),
        BinaryOp::Sub => ops::sub(a, b),
        BinaryOp::Mul => ops::mul(a, b),
        BinaryOp::Div => ops::div(a, b),
    })
}

#[inline]
pub fn unary(op: UnaryOp, a: f32) -> f32 {
    match op {
        UnaryOp::Exp => crate::math::exp_f32(a), // already canonical
    }
}
