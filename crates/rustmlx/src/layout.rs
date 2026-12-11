//! Shapes, strides and broadcasting (pure integer logic).

use kernels::metal::{Error, Result};

/// Row-major strides (in elements) for `shape`.
pub(crate) fn row_major_strides(shape: &[usize]) -> Vec<isize> {
    let mut s = vec![0isize; shape.len()];
    let mut acc = 1isize;
    for d in (0..shape.len()).rev() {
        s[d] = acc;
        acc *= shape[d].max(1) as isize;
    }
    s
}

/// True if the layout addresses memory exactly like a row-major array of `shape`
/// (dimensions of size 1 may have any stride).
pub(crate) fn is_row_major(shape: &[usize], strides: &[isize]) -> bool {
    let mut expect = 1isize;
    for d in (0..shape.len()).rev() {
        if shape[d] == 1 {
            continue;
        }
        if strides[d] != expect {
            return false;
        }
        expect *= shape[d] as isize;
    }
    true
}

/// Element count of an already-validated shape (see [`validate_shape`]).
pub(crate) fn numel(shape: &[usize]) -> usize {
    shape.iter().product()
}

/// Largest extent a shape may address: kernels index with `uint`, and strides are computed
/// from the product of the dims (with 0-sized dims counted as 1).
pub(crate) const MAX_ELEMENTS: usize = u32::MAX as usize;

/// Checked element count: `InvalidArgument` on overflow or if any extent exceeds [`MAX_ELEMENTS`].
/// Guarantees that `numel` and `row_major_strides` cannot overflow for this shape.
pub(crate) fn validate_shape(shape: &[usize]) -> Result<usize> {
    let err = || Error::InvalidArgument(format!("shape {shape:?} exceeds 2^32-1 elements"));
    // product with 0-dims counted as 1 bounds every stride; the real count is <= it
    let span = shape.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d.max(1))).ok_or_else(err)?;
    if span > MAX_ELEMENTS {
        return Err(err());
    }
    Ok(numel(shape))
}

/// The row length of a row op's input (its last dim; sum/mean/max/argmax, softmax, the norms),
/// refused past `kernels::MAX_ROW` (`kernels::row_len`) on every device: the GPU's 32-bit row
/// indices would wrap there, and the CPU refuses the same rows so both give the same result.
pub(crate) fn row_of(shape: &[usize]) -> Result<usize> {
    let row = shape.last().copied().ok_or_else(|| Error::Internal("row op on a 0-d array".into()))?;
    kernels::row_len(row)?;
    Ok(row)
}

/// NumPy broadcasting of two shapes.
pub(crate) fn broadcast_shapes(a: &[usize], b: &[usize]) -> Result<Vec<usize>> {
    let n = a.len().max(b.len());
    let mut out = vec![0; n];
    for i in 0..n {
        let da = if i < n - a.len() { 1 } else { a[i - (n - a.len())] };
        let db = if i < n - b.len() { 1 } else { b[i - (n - b.len())] };
        out[i] = match (da, db) {
            (x, y) if x == y => x,
            (1, y) => y,
            (x, 1) => x,
            _ => return Err(Error::InvalidArgument(format!("shapes {a:?} and {b:?} do not broadcast"))),
        };
    }
    Ok(out)
}

/// Strides that view an array of (`shape`, `strides`) as broadcast to `out`
/// (broadcast dimensions get stride 0).
pub(crate) fn broadcast_strides(shape: &[usize], strides: &[isize], out: &[usize]) -> Result<Vec<isize>> {
    let err = || Error::InvalidArgument(format!("cannot broadcast {shape:?} to {out:?}"));
    if shape.len() > out.len() {
        return Err(err());
    }
    let lead = out.len() - shape.len();
    (0..out.len())
        .map(|i| {
            if i < lead {
                return Ok(0);
            }
            let (d, s) = (shape[i - lead], strides[i - lead]);
            match d {
                _ if d == out[i] => Ok(if d == 1 { 0 } else { s }),
                1 => Ok(0),
                _ => Err(err()),
            }
        })
        .collect()
}

/// If the leading `batch` dims of a strided view enumerate (in row-major order) with a
/// single stride, return it. Size-1 dims are ignored; all-zero strides (broadcast) give 0.
pub(crate) fn collapse_batch(shape: &[usize], strides: &[isize]) -> Option<isize> {
    let dims: Vec<(usize, isize)> = shape.iter().copied().zip(strides.iter().copied()).filter(|&(d, _)| d != 1).collect();
    let Some(&(_, last)) = dims.last() else { return Some(0) };
    for w in dims.windows(2) {
        if w[0].1 != w[1].1 * w[1].0 as isize {
            return None;
        }
    }
    Some(last)
}

/// Element offset of the `i`-th element (row-major order over `shape`) of a strided view.
/// Same decomposition as the MSL kernels.
#[inline]
pub(crate) fn strided_offset(mut i: usize, shape: &[usize], strides: &[isize], offset: usize) -> usize {
    let mut off = offset as isize;
    for d in (0..shape.len()).rev() {
        let c = i % shape[d];
        i /= shape[d];
        off += c as isize * strides[d];
    }
    off as usize
}

/// One past the largest element offset a strided view can touch (0 for empty views).
pub(crate) fn extent(shape: &[usize], strides: &[isize], offset: usize) -> usize {
    if numel(shape) == 0 {
        return 0;
    }
    let max: isize = shape.iter().zip(strides).map(|(&d, &s)| (d as isize - 1) * s.max(0)).sum();
    (offset as isize + max + 1) as usize
}

/// For a rank-4 [B, H, T, D] view whose rows (T, D) are contiguous and whose heads are
/// evenly spaced without overlap (a contiguous array, or a T-slice of a larger cache
/// buffer): the element stride between consecutive heads (>= T * D). Batch stride must be
/// H times that. `None` otherwise.
pub(crate) fn kv_head_stride(shape: &[usize], strides: &[isize]) -> Option<usize> {
    let [b, h, t, d] = *shape else { return None };
    let [sb, sh, st, sd] = *strides else { return None };
    if b * h * t * d == 0 {
        return Some(0); // nothing is addressed
    }
    if (d > 1 && sd != 1) || (t > 1 && st != d as isize) {
        return None;
    }
    let hs = if h > 1 {
        sh
    } else if b > 1 {
        sb
    } else {
        (t * d) as isize
    };
    if hs < (t * d) as isize || (b > 1 && h > 1 && sb != h as isize * hs) {
        return None;
    }
    usize::try_from(hs).ok()
}

/// Half-open element range `[lo, hi)` a view can address (`hi` = [`extent`]); `(offset,
/// offset)` for an empty view.
pub(crate) fn span(shape: &[usize], strides: &[isize], offset: usize) -> (usize, usize) {
    if numel(shape) == 0 {
        return (offset, offset);
    }
    let neg: isize = shape.iter().zip(strides).map(|(&d, &s)| (d as isize - 1) * s.min(0)).sum();
    ((offset as isize + neg).max(0) as usize, extent(shape, strides, offset))
}

/// The elements of a storage a view addresses, indexed by absolute element position (so
/// index arithmetic written against the whole storage is unchanged).
pub(crate) struct Win<T> {
    data: Vec<T>,
    base: usize,
}

impl<T> Win<T> {
    pub(crate) fn new(data: Vec<T>, base: usize) -> Self {
        Win { data, base }
    }
    /// One past the highest absolute position held.
    pub(crate) fn len(&self) -> usize {
        self.base + self.data.len()
    }
}

impl<T> std::ops::Index<usize> for Win<T> {
    type Output = T;
    fn index(&self, i: usize) -> &T {
        &self.data[i - self.base]
    }
}

impl<T> std::ops::Index<std::ops::Range<usize>> for Win<T> {
    type Output = [T];
    fn index(&self, r: std::ops::Range<usize>) -> &[T] {
        &self.data[r.start - self.base..r.end - self.base]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn broadcasting() {
        assert_eq!(broadcast_shapes(&[3, 1, 5], &[4, 5]).unwrap(), vec![3, 4, 5]);
        assert!(broadcast_shapes(&[2], &[3]).is_err());
        assert_eq!(broadcast_shapes(&[], &[2, 2]).unwrap(), vec![2, 2]);
        assert_eq!(broadcast_strides(&[4, 1], &[1, 1], &[2, 4, 3]).unwrap(), vec![0, 1, 0]);
        assert!(broadcast_strides(&[4], &[1], &[3]).is_err());
    }

    #[test]
    fn huge_shapes_are_rejected_not_wrapped() {
        assert!(validate_shape(&[1 << 63, 2]).is_err());
        assert!(validate_shape(&[0, 1 << 40]).is_err(), "0-sized but unaddressable strides");
        assert!(validate_shape(&[1 << 16, 1 << 16]).is_err());
        assert_eq!(validate_shape(&[3, 0, 5]).unwrap(), 0);
        assert_eq!(validate_shape(&[]).unwrap(), 1);
    }

    #[test]
    fn batch_collapse() {
        assert_eq!(collapse_batch(&[2, 3], &[30, 10]), Some(10));
        assert_eq!(collapse_batch(&[2, 3], &[0, 0]), Some(0));
        assert_eq!(collapse_batch(&[2, 1, 3], &[30, 7, 10]), Some(10));
        assert_eq!(collapse_batch(&[2, 3], &[0, 10]), None);
        assert_eq!(collapse_batch(&[], &[]), Some(0));
    }

    /// Review finding: the two-stage argmax ran before the row-length guard, so a row past
    /// `kernels::MAX_ROW` reached `argmax_blocks`, whose `i += RX_TG` could wrap (a GPU hang).
    /// Every row op, GPU and CPU, now takes its row length through `row_of`. Broadcast views:
    /// nothing is allocated.
    #[test]
    fn rows_past_the_index_bound_are_refused() {
        use crate::{Array, Device};
        let row_in = |n: usize| row_of(Array::scalar(1.0, Device::Gpu).unwrap().try_broadcast_to(&[1, n]).unwrap().shape());
        assert_eq!(row_in(kernels::MAX_ROW), Ok(kernels::MAX_ROW));
        for bad in [kernels::MAX_ROW + 1, u32::MAX as usize] {
            assert!(matches!(row_in(bad), Err(Error::Unsupported(_))), "{bad}");
        }
        assert!(matches!(row_of(&[]), Err(Error::Internal(_))));
    }

    #[test]
    fn row_major() {
        assert_eq!(row_major_strides(&[2, 3, 4]), vec![12, 4, 1]);
        assert!(is_row_major(&[2, 1, 4], &[4, 99, 1]));
        assert!(!is_row_major(&[2, 3], &[1, 2]));
        assert_eq!(extent(&[2, 3], &[1, 2], 5), 5 + 1 + 4 + 1);
    }
}
