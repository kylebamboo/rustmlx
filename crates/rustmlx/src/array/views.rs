//! Array shape/stride views, concatenation, row gather, contiguity, and dtype conversion.

use super::{Array, Dtype, Prim, ViewKind, invalid, or_panic};
use crate::layout::{broadcast_strides, row_major_strides, validate_shape};
use kernels::metal::{Error, Result};

impl Array {
    /// Permute axes (no data movement).
    pub fn try_transpose(&self, perm: &[usize]) -> Result<Array> {
        let n = self.ndim();
        let mut seen = vec![false; n];
        if perm.len() != n || !perm.iter().all(|&p| p < n && !std::mem::replace(&mut seen[p], true)) {
            return Err(invalid(format!("invalid permutation {perm:?} for rank {n}")));
        }
        let shape = perm.iter().map(|&p| self.0.shape[p]).collect();
        let strides = perm.iter().map(|&p| self.0.strides[p]).collect();
        self.view(shape, strides, self.0.offset, self.device(), ViewKind::Transpose(perm.to_vec()))
    }

    /// # Panics
    /// If `perm` is not a permutation of `0..ndim` (see [`Array::try_transpose`]).
    pub fn transpose(&self, perm: &[usize]) -> Array {
        or_panic(self.try_transpose(perm))
    }

    /// Reverse all axes (no data movement).
    pub fn try_t(&self) -> Result<Array> {
        let perm: Vec<usize> = (0..self.ndim()).rev().collect();
        self.try_transpose(&perm)
    }

    /// Reverse all axes.
    pub fn t(&self) -> Array {
        or_panic(self.try_t())
    }

    pub fn try_broadcast_to(&self, shape: &[usize]) -> Result<Array> {
        let strides = broadcast_strides(&self.0.shape, &self.0.strides, shape)?;
        self.view(shape.to_vec(), strides, self.0.offset, self.device(), ViewKind::Broadcast)
    }

    /// # Panics
    /// If `self` cannot broadcast to `shape`.
    pub fn broadcast_to(&self, shape: &[usize]) -> Array {
        or_panic(self.try_broadcast_to(shape))
    }

    /// Reshape (a view when row-major, otherwise copies first).
    pub fn try_reshape(&self, shape: &[usize]) -> Result<Array> {
        if validate_shape(shape)? != self.size() {
            return Err(invalid(format!("cannot reshape {:?} to {shape:?}", self.shape())));
        }
        let src = self.try_contiguous()?;
        src.view(shape.to_vec(), row_major_strides(shape), src.0.offset, src.device(), ViewKind::Reshape)
    }

    /// # Panics
    /// If the element counts differ.
    pub fn reshape(&self, shape: &[usize]) -> Array {
        or_panic(self.try_reshape(shape))
    }

    /// View of `start..stop` along `axis` (no copy). Negative `axis` counts from the end.
    pub fn try_slice(&self, axis: isize, start: usize, stop: usize) -> Result<Array> {
        let n = self.ndim() as isize;
        let ax = if axis < 0 { axis + n } else { axis };
        if !(0..n).contains(&ax) {
            return Err(invalid(format!("axis {axis} out of range for rank {n}")));
        }
        let ax = ax as usize;
        if start > stop || stop > self.shape()[ax] {
            return Err(invalid(format!("slice {start}..{stop} out of range for axis of length {}", self.shape()[ax])));
        }
        let mut shape = self.shape().to_vec();
        shape[ax] = stop - start;
        // `view` applies the zero-element offset rule
        let offset = (self.offset() as isize + start as isize * self.strides()[ax]) as usize;
        self.view(shape, self.strides().to_vec(), offset, self.device(), ViewKind::Slice { axis: ax, start })
    }

    /// # Panics
    /// If `axis` or the range is out of bounds.
    pub fn slice(&self, axis: isize, start: usize, stop: usize) -> Array {
        or_panic(self.try_slice(axis, start, stop))
    }

    /// Concatenate along `axis`. All inputs share dtype, device and every other dim.
    pub fn try_concatenate(arrays: &[&Array], axis: isize) -> Result<Array> {
        let first = arrays.first().ok_or_else(|| invalid("concatenate of no arrays".into()))?;
        let n = first.ndim() as isize;
        let ax = if axis < 0 { axis + n } else { axis };
        if !(0..n).contains(&ax) {
            return Err(invalid(format!("axis {axis} out of range for rank {n}")));
        }
        let ax = ax as usize;
        let mut shape = first.shape().to_vec();
        shape[ax] = 0;
        for a in arrays {
            let same_other_dims = a.ndim() == first.ndim() && (0..a.ndim()).all(|d| d == ax || a.shape()[d] == first.shape()[d]);
            if !same_other_dims || a.dtype() != first.dtype() || a.device() != first.device() {
                return Err(invalid(format!(
                    "concatenate: {:?} {:?} on {:?} does not match {:?} {:?} on {:?} outside axis {ax}",
                    a.shape(),
                    a.dtype(),
                    a.device(),
                    first.shape(),
                    first.dtype(),
                    first.device()
                )));
            }
            shape[ax] += a.shape()[ax];
        }
        let inputs = arrays.iter().map(|a| (*a).clone()).collect();
        Array::op(Prim::Concat { axis: ax }, first.dtype(), shape, first.device(), inputs)
    }

    /// # Panics
    /// As [`Array::try_concatenate`].
    pub fn concatenate(arrays: &[&Array], axis: isize) -> Array {
        or_panic(Array::try_concatenate(arrays, axis))
    }

    /// Embedding-style row gather: `self` is a [V, D] table, `indices` a u32 array of any
    /// shape; the result has shape `indices.shape + [D]`. An index >= V yields a row of the
    /// dtype's canonical NaN (kernels never read out of bounds).
    pub fn try_take_rows(&self, indices: &Array) -> Result<Array> {
        if self.ndim() != 2 {
            return Err(invalid(format!("take_rows needs a [V, D] table, got {:?}", self.shape())));
        }
        if indices.dtype() != Dtype::U32 || indices.device() != self.device() {
            return Err(invalid(format!("take_rows indices must be U32 on {:?}", self.device())));
        }
        let mut shape = indices.shape().to_vec();
        shape.push(self.shape()[1]);
        Array::op(Prim::TakeRows, self.dtype(), shape, self.device(), vec![self.try_contiguous()?, indices.try_contiguous()?])
    }

    /// # Panics
    /// As [`Array::try_take_rows`].
    pub fn take_rows(&self, indices: &Array) -> Array {
        or_panic(self.try_take_rows(indices))
    }

    /// Row-major version of this array (no-op if already row-major).
    pub fn try_contiguous(&self) -> Result<Array> {
        if self.is_row_major() {
            return Ok(self.clone());
        }
        Array::op(Prim::Copy, self.dtype(), self.shape().to_vec(), self.device(), vec![self.clone()])
    }

    /// # Panics
    /// As [`Array::try_contiguous`] (an output larger than the device's largest buffer).
    pub fn contiguous(&self) -> Array {
        or_panic(self.try_contiguous())
    }

    /// Convert to `dtype` (exact widening; round-to-nearest-even narrowing; canonical NaN).
    /// # Panics
    /// On integer dtypes (only `argmax` produces them; read them with `to_bits`).
    pub fn astype(&self, dtype: Dtype) -> Array {
        or_panic(self.try_astype(dtype))
    }

    /// As [`Array::astype`], returning `Err` instead of panicking.
    pub fn try_astype(&self, dtype: Dtype) -> Result<Array> {
        if dtype == self.dtype() {
            return Ok(self.clone());
        }
        self.require_float("astype")?;
        if !dtype.is_float() {
            return Err(Error::Unsupported(format!("astype to {dtype:?}")));
        }
        Array::op(Prim::Cast, dtype, self.shape().to_vec(), self.device(), vec![self.clone()])
    }
}
