//! Shapes, strides and broadcasting (pure integer logic).

/// Row-major strides (in elements) for `shape`.
pub fn row_major_strides(shape: &[usize]) -> Vec<isize> {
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
pub fn is_row_major(shape: &[usize], strides: &[isize]) -> bool {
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

pub fn numel(shape: &[usize]) -> usize {
    shape.iter().product()
}

/// NumPy broadcasting of two shapes.
pub fn broadcast_shapes(a: &[usize], b: &[usize]) -> Option<Vec<usize>> {
    let n = a.len().max(b.len());
    let mut out = vec![0; n];
    for i in 0..n {
        let da = if i < n - a.len() { 1 } else { a[i - (n - a.len())] };
        let db = if i < n - b.len() { 1 } else { b[i - (n - b.len())] };
        out[i] = match (da, db) {
            (x, y) if x == y => x,
            (1, y) => y,
            (x, 1) => x,
            _ => return None,
        };
    }
    Some(out)
}

/// Strides that view an array of (`shape`, `strides`) as broadcast to `out`
/// (broadcast dimensions get stride 0). Panics if not broadcastable.
pub fn broadcast_strides(shape: &[usize], strides: &[isize], out: &[usize]) -> Vec<isize> {
    assert!(shape.len() <= out.len(), "cannot broadcast {shape:?} to {out:?}");
    let lead = out.len() - shape.len();
    (0..out.len())
        .map(|i| {
            if i < lead {
                0
            } else {
                let (d, s) = (shape[i - lead], strides[i - lead]);
                assert!(d == out[i] || d == 1, "cannot broadcast {shape:?} to {out:?}");
                if d == 1 && out[i] != 1 { 0 } else { s }
            }
        })
        .collect()
}

/// Element offset of the `i`-th element (row-major order over `shape`) of a strided view.
/// Same decomposition as the MSL kernels.
#[inline]
pub fn strided_offset(mut i: usize, shape: &[usize], strides: &[isize], offset: usize) -> usize {
    let mut off = offset as isize;
    for d in (0..shape.len()).rev() {
        let c = i % shape[d];
        i /= shape[d];
        off += c as isize * strides[d];
    }
    off as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn broadcasting() {
        assert_eq!(broadcast_shapes(&[3, 1, 5], &[4, 5]), Some(vec![3, 4, 5]));
        assert_eq!(broadcast_shapes(&[2], &[3]), None);
        assert_eq!(broadcast_shapes(&[], &[2, 2]), Some(vec![2, 2]));
        assert_eq!(broadcast_strides(&[4, 1], &[1, 1], &[2, 4, 3]), vec![0, 1, 0]);
    }

    #[test]
    fn row_major() {
        assert_eq!(row_major_strides(&[2, 3, 4]), vec![12, 4, 1]);
        assert!(is_row_major(&[2, 1, 4], &[4, 99, 1]));
        assert!(!is_row_major(&[2, 3], &[1, 2]));
    }
}
