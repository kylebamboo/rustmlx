//! Matrix multiply: the spec of `matmul.metal`.
//!
//! C[i, j] = one FMA chain in k order: acc = +0.0; for k in 0..K { acc = fma(A[i,k], B[k,j], acc) }
//! with `ops::fma` semantics (single rounding per step, DAZ/FTZ). Tiling and parallelism in
//! the kernel never change this per-output order, so the tiled GPU kernel is T2.

use crate::ops::fma;

/// One output element: the FMA chain over `k` (a_row[k] * b_col[k]).
#[inline]
pub fn dot_chain(k: usize, a: impl Fn(usize) -> f32, b: impl Fn(usize) -> f32) -> f32 {
    let mut acc = 0.0f32;
    for kk in 0..k {
        acc = fma(a(kk), b(kk), acc);
    }
    acc
}

/// Row-major [m, k] x [k, n] -> [m, n] (values already loaded to f32; result not yet stored).
pub fn matmul(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut c = vec![0.0; m * n];
    for i in 0..m {
        for j in 0..n {
            c[i * n + j] = dot_chain(k, |kk| a[i * k + kk], |kk| b[kk * n + j]);
        }
    }
    c
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_matmul_and_chain_order() {
        let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]; // 2x3
        let b = [7.0, 8.0, 9.0, 10.0, 11.0, 12.0]; // 3x2
        assert_eq!(matmul(&a, &b, 2, 3, 2), vec![58.0, 64.0, 139.0, 154.0]);
        // order matters: big + small - big
        let x = [1e8, 1.0, -1e8];
        let y = [1.0, 1.0, 1.0];
        assert_eq!(dot_chain(3, |i| x[i], |i| y[i]), 0.0, "1e8 + 1 rounds back to 1e8");
        assert_eq!(dot_chain(0, |_| 0.0, |_| 0.0).to_bits(), 0, "empty K gives +0");
    }
}
