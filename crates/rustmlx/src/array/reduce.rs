//! Reduction operations along single or multiple axes.

use super::{Array, Dtype, Prim, ReduceOp, invalid, or_panic};
use crate::layout::broadcast_shapes;
use kernels::metal::{Error, Result};

impl Array {
    /// Sum over several axes at once (one flattened row per output, in row-major order of
    /// the original axes; one fixed tree). `keepdims` keeps reduced axes as size 1.
    pub fn try_sum_axes(&self, axes: &[isize], keepdims: bool) -> Result<Array> {
        self.reduce_axes(axes, keepdims, ReduceOp::Sum)
    }
    /// Mean over several axes (as `try_sum_axes`, divided once by the element count).
    pub fn try_mean_axes(&self, axes: &[isize], keepdims: bool) -> Result<Array> {
        self.reduce_axes(axes, keepdims, ReduceOp::Mean)
    }
    /// Max over several axes (as `try_sum_axes`, flushed selection). An empty axis list is
    /// the identity (no reduction, so no flush).
    pub fn try_max_axes(&self, axes: &[isize], keepdims: bool) -> Result<Array> {
        self.reduce_axes(axes, keepdims, ReduceOp::Max)
    }

    fn reduce_axes(&self, axes: &[isize], keepdims: bool, op: ReduceOp) -> Result<Array> {
        self.require_float(&format!("{op:?}"))?;
        if axes.is_empty() {
            return Ok(self.clone()); // reducing over no axes is the identity
        }
        let n = self.ndim() as isize;
        let mut red: Vec<usize> = vec![];
        for &a in axes {
            let ax = if a < 0 { a + n } else { a };
            if !(0..n).contains(&ax) || red.contains(&(ax as usize)) {
                return Err(invalid(format!("axes {axes:?} invalid for rank {n}")));
            }
            red.push(ax as usize);
        }
        red.sort_unstable();
        let kept: Vec<usize> = (0..self.ndim()).filter(|d| !red.contains(d)).collect();
        // kept axes first, then the reduced axes in their original order: one flat row
        let perm: Vec<usize> = kept.iter().chain(red.iter()).copied().collect();
        let mut shape: Vec<usize> = kept.iter().map(|&d| self.shape()[d]).collect();
        let row: usize = red.iter().map(|&d| self.shape()[d]).product();
        shape.push(row);
        let flat = self.try_transpose(&perm)?.try_reshape(&shape)?;
        let r = Array::op(Prim::Reduce(op), self.dtype(), shape[..shape.len() - 1].to_vec(), self.device(), vec![flat.try_contiguous()?])?;
        if keepdims {
            let full: Vec<usize> = (0..self.ndim()).map(|d| if red.contains(&d) { 1 } else { self.shape()[d] }).collect();
            r.try_reshape(&full)
        } else {
            Ok(r)
        }
    }

    /// Sum of this array down to `shape`, the shape it was broadcast from (the VJP of
    /// broadcasting): every broadcast axis (leading extra axes, and axes where `shape` has
    /// 1) is summed at once with `try_sum_axes`.
    pub fn try_sum_to_shape(&self, shape: &[usize]) -> Result<Array> {
        if broadcast_shapes(shape, self.shape())? != self.shape() {
            return Err(invalid(format!("{:?} is not a broadcast of {shape:?}", self.shape())));
        }
        let extra = self.ndim() - shape.len();
        let axes: Vec<isize> = (0..self.ndim()).filter(|&d| d < extra || (shape[d - extra] == 1 && self.shape()[d] != 1)).map(|d| d as isize).collect();
        if axes.is_empty() {
            return self.try_reshape(shape);
        }
        self.try_sum_axes(&axes, true)?.try_reshape(shape)
    }

    pub(crate) fn require_float(&self, what: &str) -> Result<()> {
        if self.dtype().is_float() {
            Ok(())
        } else {
            Err(Error::Unsupported(format!("{what} on a {:?} array", self.dtype())))
        }
    }

    /// Normalise `axis` and return (axis, view with that axis moved last and made row-major).
    pub(super) fn axis_last(&self, axis: isize) -> Result<(usize, Array)> {
        let n = self.ndim() as isize;
        let ax = if axis < 0 { axis + n } else { axis };
        if !(0..n).contains(&ax) {
            return Err(invalid(format!("axis {axis} out of range for rank {n}")));
        }
        let ax = ax as usize;
        let moved = if ax + 1 == self.ndim() {
            self.clone()
        } else {
            let mut perm: Vec<usize> = (0..self.ndim()).filter(|&d| d != ax).collect();
            perm.push(ax);
            self.try_transpose(&perm)?
        };
        Ok((ax, moved.try_contiguous()?))
    }

    fn try_reduce(&self, axis: isize, op: ReduceOp) -> Result<Array> {
        self.require_float(&format!("{op:?}"))?;
        let (_, src) = self.axis_last(axis)?;
        let len = src.shape()[src.ndim() - 1];
        if op == ReduceOp::Argmax && len == 0 {
            return Err(invalid("argmax over an empty axis".into()));
        }
        let out_shape = src.shape()[..src.ndim() - 1].to_vec();
        let dtype = if op == ReduceOp::Argmax { Dtype::U32 } else { src.dtype() };
        Array::op(Prim::Reduce(op), dtype, out_shape, src.device(), vec![src])
    }

    /// Sum over `axis` (negative counts from the end) with the fixed reduction tree.
    pub fn try_sum(&self, axis: isize) -> Result<Array> {
        self.try_reduce(axis, ReduceOp::Sum)
    }

    /// Mean over `axis`: fixed-tree sum, then one division by n (rounded once).
    pub fn try_mean(&self, axis: isize) -> Result<Array> {
        self.try_reduce(axis, ReduceOp::Mean)
    }

    /// Max over `axis`. NaN propagates; +0 beats -0; subnormals compare as zero (FTZ).
    pub fn try_max(&self, axis: isize) -> Result<Array> {
        self.try_reduce(axis, ReduceOp::Max)
    }

    /// Index (u32) of the first maximum along `axis` (the first NaN, if any).
    pub fn try_argmax(&self, axis: isize) -> Result<Array> {
        self.try_reduce(axis, ReduceOp::Argmax)
    }

    /// # Panics
    /// If `axis` is out of range (including any axis of a 0-d array) or the dtype is not float.
    pub fn sum(&self, axis: isize) -> Array {
        or_panic(self.try_sum(axis))
    }

    /// # Panics
    /// As [`Array::sum`].
    pub fn mean(&self, axis: isize) -> Array {
        or_panic(self.try_mean(axis))
    }

    /// # Panics
    /// As [`Array::sum`].
    pub fn max(&self, axis: isize) -> Array {
        or_panic(self.try_max(axis))
    }

    /// # Panics
    /// As [`Array::sum`], or if the axis is empty.
    pub fn argmax(&self, axis: isize) -> Array {
        or_panic(self.try_argmax(axis))
    }
}
