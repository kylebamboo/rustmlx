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

    /// Reshape (a zero-copy view when strides are compatible, otherwise copies first).
    pub fn try_reshape(&self, shape: &[usize]) -> Result<Array> {
        let total = validate_shape(shape)?;
        if total != self.size() {
            return Err(invalid(format!("cannot reshape {:?} to {shape:?}", self.shape())));
        }
        if total == 0 {
            return self.view(shape.to_vec(), row_major_strides(shape), self.0.offset, self.device(), ViewKind::Reshape);
        }
        if let Some(strides) = reshape_strides(self.shape(), self.strides(), shape) {
            return self.view(shape.to_vec(), strides, self.0.offset, self.device(), ViewKind::Reshape);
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

/// Compute zero-copy strides for reshaping `(old_shape, old_strides)` to `new_shape` (same
/// non-zero element count), or `None` when a contiguous copy is required.
fn reshape_strides(old_shape: &[usize], old_strides: &[isize], new_shape: &[usize]) -> Option<Vec<isize>> {
    // Collapse size-1 dimensions and merge adjacent contiguous dimensions into `(size, stride)`.
    let mut chunks: Vec<(usize, isize)> = Vec::with_capacity(old_shape.len());
    for (&d, &s) in old_shape.iter().zip(old_strides) {
        if d == 1 {
            continue;
        }
        if let Some(prev) = chunks.last_mut()
            && prev.1 == s.checked_mul(d as isize)?
        {
            prev.0 = prev.0.checked_mul(d)?;
            prev.1 = s;
        } else {
            chunks.push((d, s));
        }
    }
    let mut out = vec![0isize; new_shape.len()];
    let mut ci = chunks.len();
    let mut rem_size = 1usize;
    let mut rem_stride = 1isize;
    let mut last_extent_stride = 1isize;
    for (idx, &d) in new_shape.iter().enumerate().rev() {
        if d == 1 {
            out[idx] = last_extent_stride;
            continue;
        }
        if rem_size == 1 {
            ci = ci.checked_sub(1)?;
            let (cs, st) = chunks[ci];
            rem_size = cs;
            rem_stride = st;
        }
        if !rem_size.is_multiple_of(d) {
            return None;
        }
        out[idx] = rem_stride;
        rem_size /= d;
        rem_stride = rem_stride.checked_mul(d as isize)?;
        last_extent_stride = rem_stride;
    }
    (rem_size == 1 && ci == 0).then_some(out)
}

#[cfg(test)]
mod reshape_tests {
    use super::reshape_strides;

    #[test]
    fn zero_copy_strided_reshape_cases() {
        // Split trailing contiguous dim on a strided slice `[1, 4, 1024]` of `[1, 4, 2048]`.
        assert_eq!(reshape_strides(&[1, 4, 1024], &[8192, 2048, 1], &[1, 4, 8, 128]), Some(vec![8192, 2048, 128, 1]));
        // Squeeze size-1 dim on strided slice (`HcMixer` pattern).
        assert_eq!(reshape_strides(&[1, 4, 1, 2048], &[32768, 8192, 2048, 1], &[1, 4, 2048]), Some(vec![32768, 8192, 1]));
        // Cannot merge across non-contiguous boundary -> None (falls back to copy).
        assert_eq!(reshape_strides(&[4, 2048], &[8192, 1], &[8, 1024]), None);
        assert_eq!(reshape_strides(&[4, 8], &[16, 1], &[2, 16]), None);
        // Broadcast scalar reshape stays zero-copy with stride 0.
        assert_eq!(reshape_strides(&[2, 3], &[0, 0], &[6]), Some(vec![0]));
        // Broadcast split stays zero-copy; non-mergeable broadcast falls back to copy.
        assert_eq!(reshape_strides(&[4, 2], &[0, 1], &[2, 2, 2]), Some(vec![0, 0, 1]));
        assert_eq!(reshape_strides(&[2, 3], &[0, 1], &[6]), None);
        assert_eq!(reshape_strides(&[2, 3], &[1, 0], &[6]), None);
        // Negative stride split and 0-D scalar <-> [1, 1].
        assert_eq!(reshape_strides(&[4, 2], &[-2, 1], &[2, 2, 2]), Some(vec![-4, -2, 1]));
        assert_eq!(reshape_strides(&[], &[], &[1, 1]), Some(vec![1, 1]));
        assert_eq!(reshape_strides(&[1, 1], &[1, 1], &[]), Some(vec![]));
        // All-ones reshape.
        assert_eq!(reshape_strides(&[1, 1], &[1, 1], &[1]), Some(vec![1]));
    }
}
