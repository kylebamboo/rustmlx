//! Matrix multiply: the spec of `matmul.metal`.
//!
//! C[i, j] = one FMA chain in k order: acc = +0.0; for k in 0..K { acc = fma(A[i,k], B[k,j], acc) }
//! with `ops::fma` semantics (single rounding per step, DAZ/FTZ). Tiling and parallelism in
//! the kernel never change this per-output order, so the tiled GPU kernel is T2.
//!
//! The quantised matmul family (docs/FP_CONTRACT.md "Quantised matmul family") uses
//! [`seg_dot`] instead: chains over pinned [`QSEG`]-element K segments, folded in order.

use crate::ops::{add, fma};

/// One output element: the FMA chain over `k` (a_row[k] * b_col[k]).
#[inline]
pub fn dot_chain(k: usize, a: impl Fn(usize) -> f32, b: impl Fn(usize) -> f32) -> f32 {
    let mut acc = 0.0f32;
    for kk in 0..k {
        acc = fma(a(kk), b(kk), acc);
    }
    acc
}

/// K-segment size of the quantised matmul family (one K-quant super-block; every affine group
/// and GGUF block divides it). Pinned: part of the definition of the bits.
pub const QSEG: usize = 256;

/// One output of a quantised matmul (docs/FP_CONTRACT.md "Quantised matmul family"): for each
/// K segment `[s*QSEG, min(k, (s+1)*QSEG))` an FMA chain from +0 in k order (`p_s`), then the
/// sequential left fold `acc = p_0; acc = add(acc, p_s)` in segment order. `b` yields the
/// dequantised weights in f32 (no rounding to the activation dtype). k = 0 gives +0; k <= QSEG
/// is exactly [`dot_chain`].
#[inline]
pub fn seg_dot(k: usize, a: impl Fn(usize) -> f32, b: impl Fn(usize) -> f32) -> f32 {
    let mut acc = 0.0f32;
    for (s, k0) in (0..k).step_by(QSEG).enumerate() {
        let mut p = 0.0f32;
        for kk in k0..k.min(k0 + QSEG) {
            p = fma(a(kk), b(kk), p);
        }
        acc = if s == 0 { p } else { add(acc, p) };
    }
    acc
}

/// Minimum total scalar inner-loop steps (`total * work_per_elem`) before spawning scoped
/// CPU worker threads (`std::thread::scope`). Each output slot is computed independently with
/// zero cross-slot reduction, so parallel execution is bit-for-bit identical (`0 ULP`) to serial.
const PAR_MIN_WORK: usize = 131_072;

/// Generate `total` independent elements in parallel across `std::thread::scope` workers when
/// `total * work_per_elem >= PAR_MIN_WORK` (preserving exact T0/T2 bits).
pub fn par_generate<T: Copy + Default + Send>(
    total: usize,
    work_per_elem: usize,
    f: impl Fn(usize) -> T + Sync,
) -> Vec<T> {
    if total <= 1 || total.saturating_mul(work_per_elem) < PAR_MIN_WORK {
        return (0..total).map(&f).collect();
    }
    let nw = std::thread::available_parallelism().map_or(1, |n| n.get()).min(total);
    if nw <= 1 {
        return (0..total).map(&f).collect();
    }
    let chunk = total.div_ceil(nw);
    let mut out = vec![T::default(); total];
    std::thread::scope(|s| {
        for (ci, slice) in out.chunks_mut(chunk).enumerate() {
            let base = ci * chunk;
            let f_ref = &f;
            s.spawn(move || {
                for (off, slot) in slice.iter_mut().enumerate() {
                    *slot = f_ref(base + off);
                }
            });
        }
    });
    out
}

/// Row-major [m, k] x [k, n] -> [m, n] (values already loaded to f32; result not yet stored).
pub fn matmul(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    if n == 0 {
        return vec![];
    }
    par_generate(m * n, k, |idx| {
        let (i, j) = (idx / n, idx % n);
        dot_chain(k, |kk| a[i * k + kk], |kk| b[kk * n + j])
    })
}

/// CPU reference helper for `x [rows, k] @ w [nrows, k]^T` using [`seg_dot`] and storing to `odt`.
pub fn seg_matmul_wt_store(xr: &[f32], w: &[f32], rows: usize, nrows: usize, k: usize, odt: crate::dtype::Dtype) -> Vec<u32> {
    if nrows == 0 {
        return vec![];
    }
    par_generate(rows * nrows, k, |idx| {
        let (r, j) = (idx / nrows, idx % nrows);
        odt.store(seg_dot(k, |kk| xr[r * k + kk], |kk| w[j * k + kk]))
    })
}

/// CPU reference helper for `g [rows, nrows] @ round_odt(w [nrows, k_cols])` using [`dot_chain`].
pub fn matmul_w_t_store(gr: &[f32], w_f32: &[f32], rows: usize, nrows: usize, k_cols: usize, odt: crate::dtype::Dtype) -> Vec<u32> {
    if k_cols == 0 {
        return vec![];
    }
    let w = par_generate(w_f32.len(), 2, |i| odt.load(odt.store(w_f32[i])));
    par_generate(rows * k_cols, nrows, |idx| {
        let (r, c) = (idx / k_cols, idx % k_cols);
        odt.store(dot_chain(nrows, |nn| gr[r * nrows + nn], |nn| w[nn * k_cols + c]))
    })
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

    #[test]
    fn seg_dot_segments_and_fold() {
        // k <= QSEG: the plain chain
        let a: Vec<f32> = (0..700).map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.37).collect();
        let b: Vec<f32> = (0..700).map(|i| ((i * 53 % 97) as f32 - 48.0) * 1.3e-3).collect();
        for k in [1, 17, 255, 256] {
            assert_eq!(seg_dot(k, |i| a[i], |i| b[i]).to_bits(), dot_chain(k, |i| a[i], |i| b[i]).to_bits(), "k {k}");
        }
        assert_eq!(seg_dot(0, |_| 1.0, |_| 1.0).to_bits(), 0, "empty K gives +0");
        // k = 700: chains over [0,256), [256,512), [512,700) from +0, folded left
        let p: Vec<f32> = [(0, 256), (256, 512), (512, 700)].iter().map(|&(lo, hi)| dot_chain(hi - lo, |i| a[lo + i], |i| b[lo + i])).collect();
        assert_eq!(seg_dot(700, |i| a[i], |i| b[i]).to_bits(), add(add(p[0], p[1]), p[2]).to_bits());
        // the fold differs from one chain: ulp(1e8) = 8, so 1e8 + 4 ties back to 1e8 (even) twice in
        // one chain, while segment 1's own chain keeps 4 + 4 = 8 and the fold adds it exactly
        let y = |i: usize| match i {
            0 => 1e8,
            256 | 257 => 4.0,
            512 => -1e8,
            _ => 0.0,
        };
        assert_eq!(dot_chain(513, y, |_| 1.0), 0.0);
        assert_eq!(seg_dot(513, y, |_| 1.0), 8.0);
        // the fold order: partials 1e8, -1e8, 4 give (1e8 - 1e8) + 4 = 4 left to right, while any
        // order adding 4 next to 1e8 loses it (1e8 - 4 ties to 1e8): a reversed fold gives 0
        let o = |i: usize| match i {
            0 => 1e8,
            256 => -1e8,
            512 => 4.0,
            _ => 0.0,
        };
        assert_eq!(seg_dot(513, o, |_| 1.0), 4.0);
        // a -0 partial (a flushed tiny negative product) is kept: the fold starts at p_0, and
        // -0 + -0 = -0
        let z = |i: usize| if i == 0 || i == 255 || i == 256 { -1e-30 } else { 0.0 };
        assert_eq!(seg_dot(1, z, |_| 1e-10).to_bits(), (-0.0f32).to_bits());
        assert_eq!(seg_dot(257, z, |_| 1e-10).to_bits(), (-0.0f32).to_bits());
    }
}
