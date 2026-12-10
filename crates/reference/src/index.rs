//! Indexing semantics (bit moves, no arithmetic): the spec of the indexing kernels.

use crate::dtype::Dtype;

/// Row gather: out[r] = table[idx[r]] for a row-major [v, d] table of stored bits.
/// An index >= v yields a row of the dtype's canonical NaN (never an out-of-bounds read).
pub fn take_rows(table: &[u32], v: usize, d: usize, idx: &[u32], dtype: Dtype) -> Vec<u32> {
    let oob = dtype.canonical_nan().unwrap_or(0);
    idx.iter()
        .flat_map(|&row| {
            let row = row as usize;
            (0..d).map(move |c| if row < v { table[row * d + c] } else { oob })
        })
        .collect()
}
