//! Elementwise unary, binary, comparison, selection, and log-sum-exp compositions.

use super::{Array, Dtype, Prim, invalid, or_panic};
use crate::layout::broadcast_shapes;
use kernels::metal::Result;
use reference::elementwise::{BinaryOp, CompareOp, UnaryOp};

impl Array {
    pub fn try_binary(&self, other: &Array, op: BinaryOp) -> Result<Array> {
        if self.device() != other.device() {
            return Err(invalid(format!(
                "{op:?} inputs are on {:?} and {:?}; move one with .on(device)",
                self.device(),
                other.device()
            )));
        }
        self.require_float(&format!("{op:?}"))?;
        if self.dtype() != other.dtype() {
            return Err(invalid(format!(
                "{op:?} inputs are {:?} and {:?}; convert one with .astype(dtype)",
                self.dtype(),
                other.dtype()
            )));
        }
        let shape = broadcast_shapes(self.shape(), other.shape())?;
        Array::op(Prim::Binary(op), self.dtype(), shape, self.device(), vec![self.clone(), other.clone()])
    }

    /// # Panics
    /// If the shapes do not broadcast, or the inputs differ in device or dtype.
    pub fn binary(&self, other: &Array, op: BinaryOp) -> Array {
        or_panic(self.try_binary(other, op))
    }

    fn unary_op(&self, op: UnaryOp) -> Result<Array> {
        self.require_float(&format!("{op:?}"))?;
        Array::op(Prim::Unary(op), self.dtype(), self.shape().to_vec(), self.device(), vec![self.clone()])
    }

    /// `-x` by sign-bit flip (exact; docs/FP_CONTRACT.md "Sign, selection and comparison ops").
    pub fn try_neg(&self) -> Result<Array> {
        self.unary_op(UnaryOp::Neg)
    }
    /// `|x|` by sign-bit clear (exact).
    pub fn try_abs(&self) -> Result<Array> {
        self.unary_op(UnaryOp::Abs)
    }
    /// Owned natural log (docs/FP_CONTRACT.md; <= 1 ulp, exact bits on both streams).
    pub fn try_log(&self) -> Result<Array> {
        self.unary_op(UnaryOp::Log)
    }
    /// Square root (hardware, correctly rounded under the FTZ model; measured).
    pub fn try_sqrt(&self) -> Result<Array> {
        self.unary_op(UnaryOp::Sqrt)
    }
    /// Reciprocal square root (hardware, correctly rounded under the FTZ model; measured).
    pub fn try_rsqrt(&self) -> Result<Array> {
        self.unary_op(UnaryOp::Rsqrt)
    }

    /// The max-shift used by `logsumexp` / `log_softmax`: the max over `axis` (kept), with
    /// infinite maxima replaced by 0, so `logsumexp` never computes inf - inf (all -inf rows
    /// give -inf, rows with +inf give +inf). `log_softmax` of an all -inf row is still NaN
    /// (docs/FP_CONTRACT.md).
    fn lse_shift(&self, axis: isize) -> Result<Array> {
        let m = self.try_max_axes(&[axis], true)?;
        let dev = self.device();
        let inf = Array::scalar(f32::INFINITY, dev)?.try_astype(self.dtype())?;
        let zero = Array::scalar(0.0, dev)?.try_astype(self.dtype())?;
        Array::try_where(&m.try_abs()?.try_compare(&inf, CompareOp::Eq)?, &zero, &m)
    }

    /// `log(sum(exp(x)))` over `axis` (removed), computed as the graph
    /// `m + log(sum(exp(x - m)))` with `m` the max-shift (docs/FP_CONTRACT.md).
    pub fn try_logsumexp(&self, axis: isize) -> Result<Array> {
        let m = self.lse_shift(axis)?;
        let s = self.try_binary(&m, BinaryOp::Sub)?.try_exp()?.try_sum_axes(&[axis], true)?;
        let out = m.try_binary(&s.try_log()?, BinaryOp::Add)?;
        let ax = if axis < 0 { (axis + self.ndim() as isize) as usize } else { axis as usize };
        let shape: Vec<usize> = self.shape().iter().enumerate().filter(|&(d, _)| d != ax).map(|(_, &v)| v).collect();
        out.try_reshape(&shape)
    }

    /// `x - logsumexp(x)` over `axis`, as the graph `(x - m) - log(sum(exp(x - m)))`.
    pub fn try_log_softmax(&self, axis: isize) -> Result<Array> {
        let m = self.lse_shift(axis)?;
        let y = self.try_binary(&m, BinaryOp::Sub)?;
        let l = y.try_exp()?.try_sum_axes(&[axis], true)?.try_log()?;
        y.try_binary(&l, BinaryOp::Sub)
    }

    /// `maximum(x, +0)` (flushed selection; NaN propagates).
    pub fn try_relu(&self) -> Result<Array> {
        self.unary_op(UnaryOp::Relu)
    }
    /// Elementwise maximum (flushed selection; NaN wins; +0 beats -0).
    pub fn try_maximum(&self, other: &Array) -> Result<Array> {
        self.try_binary(other, BinaryOp::Maximum)
    }
    /// Elementwise minimum (flushed selection; NaN wins; -0 beats +0).
    pub fn try_minimum(&self, other: &Array) -> Result<Array> {
        self.try_binary(other, BinaryOp::Minimum)
    }
    /// `minimum(maximum(x, lo), hi)`.
    pub fn try_clamp(&self, lo: &Array, hi: &Array) -> Result<Array> {
        self.try_maximum(lo)?.try_minimum(hi)
    }

    /// Comparison of bit-flushed operands (IEEE: -0 == +0, NaN unordered), broadcast, as a
    /// `u32` 0/1 mask.
    pub fn try_compare(&self, other: &Array, op: CompareOp) -> Result<Array> {
        self.require_float(&format!("{op:?}"))?;
        if self.dtype() != other.dtype() || self.device() != other.device() {
            return Err(invalid(format!("{op:?}: inputs {:?} on {:?} and {:?} on {:?}", self.dtype(), self.device(), other.dtype(), other.device())));
        }
        let shape = broadcast_shapes(self.shape(), other.shape())?;
        Array::op(Prim::Compare(op), Dtype::U32, shape, self.device(), vec![self.clone(), other.clone()])
    }

    /// `cond ? a : b` per element (cond `u32`, non-zero = true), all three broadcast; a bit
    /// move of the chosen value. `a` and `b` share a dtype.
    pub fn try_where(cond: &Array, a: &Array, b: &Array) -> Result<Array> {
        if cond.dtype() != Dtype::U32 || a.dtype() != b.dtype() || cond.device() != a.device() || a.device() != b.device() {
            return Err(invalid(format!(
                "where needs a u32 condition and two values of one dtype on one device: {:?} on {:?}, {:?} on {:?}, {:?} on {:?}",
                cond.dtype(),
                cond.device(),
                a.dtype(),
                a.device(),
                b.dtype(),
                b.device()
            )));
        }
        let shape = broadcast_shapes(&broadcast_shapes(cond.shape(), a.shape())?, b.shape())?;
        Array::op(Prim::Where, a.dtype(), shape, a.device(), vec![cond.clone(), a.clone(), b.clone()])
    }

    /// Elementwise owned `exp` (docs/FP_CONTRACT.md).
    pub fn try_exp(&self) -> Result<Array> {
        self.require_float("exp")?;
        Array::op(Prim::Unary(UnaryOp::Exp), self.dtype(), self.shape().to_vec(), self.device(), vec![self.clone()])
    }

    /// # Panics
    /// As [`Array::try_exp`] (integer dtype, or an output larger than the largest buffer).
    pub fn exp(&self) -> Array {
        or_panic(self.try_exp())
    }
}
