//! The quantised matmul family's definition (docs/FP_CONTRACT.md "Quantised matmul family") in
//! two independent forms for tests: the unfused graph of existing T2 ops, and a host oracle
//! written out with `reference::ops` (not `reference::linalg::seg_dot`).
#![allow(dead_code, clippy::unwrap_used, clippy::expect_used)]

use reference::dtype::Dtype;
use reference::ops::{add, fma};
use rustmlx::Array;

/// The pinned segment size, written out here (not read from `reference`).
pub const SEG: usize = 256;

/// The unfused graph: `astype(fold_s(matmul(f32(x)[.., seg s], w32[:, seg s].T)), dt)` with
/// the f32 adds in segment order. `x` [.., M, K] in its dtype, `w32` [N, K] the f32 dequantised
/// weights (no rounding to `dt`).
pub fn unfused(x: &Array, w32: &Array, dt: Dtype) -> Array {
    let k = *x.shape().last().unwrap();
    let ax = -1isize;
    let x32 = x.astype(Dtype::F32);
    let mut acc: Option<Array> = None;
    for lo in (0..k).step_by(SEG) {
        let hi = k.min(lo + SEG);
        let p = x32.slice(ax, lo, hi).matmul(&w32.slice(1, lo, hi).t());
        acc = Some(match acc {
            None => p,
            Some(a) => &a + &p,
        });
    }
    acc.unwrap().astype(dt)
}

/// Host oracle for one output: per segment an FMA chain from +0, then the left fold from the
/// first partial; the caller rounds once.
pub fn oracle_dot(x: &[f32], w: &[f32]) -> f32 {
    assert_eq!(x.len(), w.len());
    let mut parts = vec![];
    let mut lo = 0;
    while lo < x.len() {
        let hi = x.len().min(lo + SEG);
        let mut p = 0.0f32;
        for k in lo..hi {
            p = fma(x[k], w[k], p);
        }
        parts.push(p);
        lo = hi;
    }
    let mut acc = parts.first().copied().unwrap_or(0.0);
    for &p in parts.iter().skip(1) {
        acc = add(acc, p);
    }
    acc
}

/// Host oracle bits of `x [rows, K] @ w32 [N, K]^T` stored in `dt` (x given as f32 values,
/// already loaded from `dt`).
pub fn oracle(x: &[f32], w32: &[f32], k: usize, dt: Dtype) -> Vec<u32> {
    let (rows, n) = (x.len() / k, w32.len() / k);
    let mut y = Vec::with_capacity(rows * n);
    for i in 0..rows {
        for j in 0..n {
            y.push(dt.store(oracle_dot(&x[i * k..(i + 1) * k], &w32[j * k..(j + 1) * k])));
        }
    }
    y
}
