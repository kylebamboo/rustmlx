//! Indexing semantics (bit moves, no arithmetic): the spec of the indexing kernels.

use crate::dtype::Dtype;

/// Row gather: out[r] = table[idx[r]] for a row-major [v, d] table of stored bits.
/// An index >= v yields a row of the dtype's canonical NaN (never an out-of-bounds read).
/// Gather along the last axis: out[r] = x[r, idx[r]] for row-major [rows, v] stored bits.
/// An index >= v yields the dtype's canonical NaN (u32: 0).
pub fn take_along_last(x: &[u32], rows: usize, v: usize, idx: &[u32], dtype: Dtype) -> Vec<u32> {
    let oob = dtype.canonical_nan().unwrap_or(0);
    (0..rows)
        .map(|r| {
            let j = idx[r] as usize;
            if j < v { x[r * v + j] } else { oob }
        })
        .collect()
}

/// Row scatter-add (the VJP of `take_rows`): `out = base`, then for every i in index order
/// with idx[i] < v, row idx[i] accumulates src[i] in f32 (one rounding per add, starting
/// from the loaded base value); each touched row is stored once at the end. Untouched rows
/// are a bit copy of `base`. Indices >= v are skipped.
pub fn scatter_add_rows(base: &[u32], v: usize, d: usize, idx: &[u32], src: &[u32], dtype: Dtype) -> Vec<u32> {
    let mut acc: Vec<Option<f32>> = vec![None; v * d];
    for (i, &row) in idx.iter().enumerate() {
        let r = row as usize;
        if r >= v {
            continue;
        }
        for c in 0..d {
            let e = r * d + c;
            let a = acc[e].unwrap_or_else(|| dtype.load(base[e]));
            acc[e] = Some(crate::ops::add(a, dtype.load(src[i * d + c])));
        }
    }
    acc.iter().zip(base).map(|(a, &b)| a.map_or(b, |x| dtype.store(x))).collect()
}

pub fn take_rows(table: &[u32], v: usize, d: usize, idx: &[u32], dtype: Dtype) -> Vec<u32> {
    let oob = dtype.canonical_nan().unwrap_or(0);
    idx.iter()
        .flat_map(|&row| {
            let row = row as usize;
            (0..d).map(move |c| if row < v { table[row * d + c] } else { oob })
        })
        .collect()
}
