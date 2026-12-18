//! Indexing, scatter/gather, cross-entropy, sorting, prefix sums, and in-place slice writes.

use super::{Array, Device, Dtype, Prim, State, invalid, or_panic};
use kernels::metal::{Error, Result};
use std::sync::Arc;

impl Array {
    /// `x[..., idx[...]]`: for each position of `idx` (the shape of `x` without its last
    /// axis), the element of that row at `idx`. A bit move; an index past the last axis
    /// gives the dtype's canonical NaN (u32: 0).
    pub fn try_take_along_last(&self, idx: &Array) -> Result<Array> {
        let nd = self.ndim();
        if nd == 0 || idx.dtype() != Dtype::U32 || idx.device() != self.device() || idx.shape() != &self.shape()[..nd - 1] {
            return Err(invalid(format!(
                "take_along_last needs u32 indices shaped like x without its last axis: x {:?}, idx {:?} {:?}",
                self.shape(),
                idx.shape(),
                idx.dtype()
            )));
        }
        Array::op(Prim::TakeAlongLast, self.dtype(), idx.shape().to_vec(), self.device(), vec![self.try_contiguous()?, idx.try_contiguous()?])
    }

    /// The VJP placement of [`Array::try_take_along_last`]: an array shaped like `idx` plus
    /// a last axis of length `v`, zero except `out[..., idx[...]] = g[...]`.
    pub fn try_scatter_along_last(g: &Array, idx: &Array, v: usize) -> Result<Array> {
        if idx.dtype() != Dtype::U32 || g.shape() != idx.shape() || g.device() != idx.device() {
            return Err(invalid(format!("scatter_along_last: g {:?}, idx {:?} {:?}", g.shape(), idx.shape(), idx.dtype())));
        }
        let mut shape = idx.shape().to_vec();
        shape.push(v);
        Array::op(Prim::ScatterAlongLast { v }, g.dtype(), shape, g.device(), vec![g.try_contiguous()?, idx.try_contiguous()?])
    }

    /// `base` with `src` rows added into the rows named by `idx` (the VJP of `take_rows`):
    /// `base` [V, D], `idx` u32 (N indices, any shape), `src` [idx shape.., D]. Each touched
    /// row is `base` plus its contributions in index order, accumulated in f32 and rounded
    /// once; indices >= V are skipped (docs/FP_CONTRACT.md).
    pub fn try_scatter_add_rows(base: &Array, idx: &Array, src: &Array) -> Result<Array> {
        base.require_float("scatter_add_rows")?;
        let ok = base.ndim() == 2
            && idx.dtype() == Dtype::U32
            && src.dtype() == base.dtype()
            && src.ndim() == idx.ndim() + 1
            && src.shape()[..idx.ndim()] == *idx.shape()
            && src.shape()[idx.ndim()] == base.shape()[1]
            && idx.device() == base.device()
            && src.device() == base.device();
        if !ok {
            return Err(invalid(format!(
                "scatter_add_rows: base {:?} {:?}, idx {:?} {:?}, src {:?} {:?}",
                base.shape(),
                base.dtype(),
                idx.shape(),
                idx.dtype(),
                src.shape(),
                src.dtype()
            )));
        }
        let n = idx.size();
        let (idx, src) = (
            idx.try_reshape(&[n])?.try_contiguous()?,
            src.try_reshape(&[n, base.shape()[1]])?.try_contiguous()?,
        );
        Array::op(Prim::ScatterAddRows, base.dtype(), base.shape().to_vec(), base.device(), vec![base.try_contiguous()?, idx, src])
    }

    /// Mean negative log-likelihood: `-mean(take_along_last(log_softmax(logits), targets))`
    /// over all positions; `logits` [.., V], `targets` u32 [..]. A scalar (0-d).
    pub fn try_cross_entropy(logits: &Array, targets: &Array) -> Result<Array> {
        let picked = logits.try_log_softmax(-1)?.try_take_along_last(targets)?;
        let axes: Vec<isize> = (0..picked.ndim() as isize).collect();
        picked.try_mean_axes(&axes, false)?.try_neg()
    }

    // ---- sorting, gathers, prefix sums (docs/FP_CONTRACT.md "Sampling") ------------------

    /// Philox words (`uniform == false`, U32) or uniforms in (0, 1) (F32) of `shape`.
    pub(crate) fn random(key: [u32; 2], uniform: bool, shape: &[usize], device: Device) -> Result<Array> {
        let dtype = if uniform { Dtype::F32 } else { Dtype::U32 };
        Array::op(Prim::Random { key, uniform }, dtype, shape.to_vec(), device, vec![])
    }

    /// Apply a last-axis op `f` along `axis`: move the axis last (row-major), apply, and
    /// move it back (a transpose view).
    fn along_axis(&self, axis: isize, f: impl FnOnce(&Array) -> Result<Array>) -> Result<Array> {
        let (ax, src) = self.axis_last(axis)?;
        let y = f(&src)?;
        let nd = self.ndim();
        if ax + 1 == nd {
            return Ok(y);
        }
        // y's axes are [others.., ax]; put ax back at its place
        let mut inv: Vec<usize> = (0..nd - 1).collect();
        inv.insert(ax, nd - 1);
        y.try_transpose(&inv)
    }

    /// Row length and sort padding for a sort of `src`'s last axis: the GPU sorts rows of
    /// npow2 64-bit keys, so npow2 <= 2^30 and rows * npow2 < 2^32.
    fn check_sortable(src: &Array) -> Result<()> {
        src.require_float("argsort")?;
        let row = src.shape().last().copied().unwrap_or(1);
        let rows = src.size().checked_div(row).unwrap_or(0);
        let npow2 = row.max(1).next_power_of_two();
        if npow2 > 1 << 30 || rows.checked_mul(npow2).is_none_or(|t| t > u32::MAX as usize) {
            return Err(Error::Unsupported(format!("argsort of {:?}: rows too long or too many to sort", src.shape())));
        }
        Ok(())
    }

    /// Indices (U32) that sort `axis` ascending, stably: subnormals compare as zero,
    /// -0 == +0, NaN after +inf; ties go to the lower index. Descending: `x.neg().argsort()`.
    pub fn try_argsort(&self, axis: isize) -> Result<Array> {
        if self.ndim() == 0 {
            return Err(invalid("argsort of a 0-d array".into()));
        }
        self.along_axis(axis, |src| {
            Array::check_sortable(src)?;
            Array::op(Prim::Argsort, Dtype::U32, src.shape().to_vec(), src.device(), vec![src.clone()])
        })
    }

    /// `(order, ranks)` along the last axis: `order = argsort(-1)` and its inverse
    /// permutation, `ranks[.., order[.., j]] = j` (the position of each element in the order).
    pub fn try_argsort_ranks(&self) -> Result<(Array, Array)> {
        let order = self.try_argsort(-1)?;
        let ranks = Array::op(Prim::InvertPermutation, Dtype::U32, order.shape().to_vec(), order.device(), vec![order.clone()])?;
        Ok((order, ranks))
    }

    /// The values of `axis` in [`Array::try_argsort`] order (a bit move).
    pub fn try_sort(&self, axis: isize) -> Result<Array> {
        if self.ndim() == 0 {
            return Err(invalid("sort of a 0-d array".into()));
        }
        self.along_axis(axis, |src| src.try_gather_last(&src.try_argsort(-1)?))
    }

    /// `out[.., j] = x[.., idx[.., j]]` along the last axis: `idx` is U32 with x's leading
    /// dims and any last dim m. A bit move; an index past the axis gives the canonical NaN.
    pub fn try_gather_last(&self, idx: &Array) -> Result<Array> {
        let nd = self.ndim();
        if nd == 0 || idx.dtype() != Dtype::U32 || idx.device() != self.device() || idx.ndim() != nd || idx.shape()[..nd - 1] != self.shape()[..nd - 1] {
            return Err(invalid(format!(
                "gather_last needs u32 indices with x's leading dims on its device: x {:?}, idx {:?} {:?}",
                self.shape(),
                idx.shape(),
                idx.dtype()
            )));
        }
        Array::op(Prim::GatherLast, self.dtype(), idx.shape().to_vec(), self.device(), vec![self.try_contiguous()?, idx.try_contiguous()?])
    }

    /// Inclusive prefix sum along `axis`, accumulated sequentially in f32 from +0 (one
    /// rounding per add); each output is stored once in the dtype.
    pub fn try_cumsum(&self, axis: isize) -> Result<Array> {
        self.require_float("cumsum")?;
        if self.ndim() == 0 {
            return Err(invalid("cumsum of a 0-d array".into()));
        }
        self.along_axis(axis, |src| Array::op(Prim::Cumsum, src.dtype(), src.shape().to_vec(), src.device(), vec![src.clone()]))
    }

    /// # Panics
    /// As [`Array::try_argsort`].
    pub fn argsort(&self, axis: isize) -> Array {
        or_panic(self.try_argsort(axis))
    }

    /// # Panics
    /// As [`Array::try_sort`].
    pub fn sort(&self, axis: isize) -> Array {
        or_panic(self.try_sort(axis))
    }

    /// # Panics
    /// As [`Array::try_cumsum`].
    pub fn cumsum(&self, axis: isize) -> Array {
        or_panic(self.try_cumsum(axis))
    }

    /// `dest` with `src` written at index `at` along `axis` (the rest of dest unchanged):
    /// pure bit movement. Arrays stay immutable: if at evaluation time `dest` is evaluated,
    /// row-major, unshared (no other array, view or pending op refers to it or its buffer)
    /// and on the GPU, the result takes over dest's buffer and only `src` is written (no
    /// copy of dest). Otherwise dest is copied first. This is how a preallocated KV cache
    /// grows by one token per step without copying the cache.
    pub fn try_write_slice(dest: &Array, src: &Array, axis: isize, at: usize) -> Result<Array> {
        let n = dest.ndim() as isize;
        let ax = if axis < 0 { axis + n } else { axis };
        if !(0..n).contains(&ax) {
            return Err(invalid(format!("axis {axis} out of range for rank {n}")));
        }
        let ax = ax as usize;
        let fits = src.ndim() == dest.ndim()
            && (0..dest.ndim()).all(|d| d == ax || src.shape()[d] == dest.shape()[d])
            && at.checked_add(src.shape()[ax]).is_some_and(|end| end <= dest.shape()[ax]);
        if !fits || src.dtype() != dest.dtype() || src.device() != dest.device() {
            return Err(invalid(format!(
                "write_slice: {:?} {:?} at {at} along axis {ax} does not fit {:?} {:?}",
                src.shape(),
                src.dtype(),
                dest.shape(),
                dest.dtype()
            )));
        }
        Array::op(Prim::WriteSlice { axis: ax, at }, dest.dtype(), dest.shape().to_vec(), dest.device(), vec![dest.clone(), src.clone()])
    }

    /// # Panics
    /// As [`Array::try_write_slice`].
    pub fn write_slice(dest: &Array, src: &Array, axis: isize, at: usize) -> Array {
        or_panic(Array::try_write_slice(dest, src, axis, at))
    }

    /// Whether this array could donate its buffer to an op consuming it now: evaluated,
    /// row-major from offset 0, and referenced only by `holders` handles (the consuming
    /// op's input list plus the evaluator's copy) with a buffer nobody else shares.
    pub(crate) fn donatable(&self, holders: usize, storage_holders: usize) -> bool {
        self.offset() == 0
            && self.is_row_major()
            && Arc::strong_count(&self.0) == holders
            && matches!(&*self.0.state(), State::Ready(st) if Arc::strong_count(st) == storage_holders)
    }
}
