//! Deterministic row reductions. The tree shape is part of each op's specification.
//!
//! Tree (mirrors `rx_tg_*` in reduce.metal):
//! - TG = 256 threads, SIMD = 32 lanes, 8 simdgroups.
//! - Thread t: acc = identity; for i in (t..n).step_by(TG) { acc = combine(acc, x[i]) }
//! - Per simdgroup: xor butterfly, offsets 16,8,4,2,1: v[l] = combine(v[l], v[l ^ off])
//! - Lane l of the second stage takes partial[l] (l < 8) else identity; same butterfly.
//!
//! `combine` is commutative for every op here, so both lanes of a butterfly pair agree.

use crate::fp::{CANONICAL_NAN_F32, canon, flush};
use crate::ops::{add, div};

pub const TG: usize = 256;
pub const SIMD: usize = 32;

/// The fixed reduction tree over `xs` with `identity` and `combine`.
pub fn tree<T: Copy>(xs: &[T], identity: T, combine: impl Fn(T, T) -> T) -> T {
    let butterfly = |v: &mut [T; SIMD]| {
        for off in [16, 8, 4, 2, 1] {
            let prev = *v;
            for l in 0..SIMD {
                v[l] = combine(prev[l], prev[l ^ off]);
            }
        }
    };
    let mut acc = [identity; TG];
    for (t, a) in acc.iter_mut().enumerate() {
        let mut i = t;
        while i < xs.len() {
            *a = combine(*a, xs[i]);
            i += TG;
        }
    }
    let mut partial = [identity; TG / SIMD];
    for (s, p) in partial.iter_mut().enumerate() {
        let mut v = [identity; SIMD];
        v.copy_from_slice(&acc[s * SIMD..(s + 1) * SIMD]);
        butterfly(&mut v);
        *p = v[0];
    }
    let mut v = [identity; SIMD];
    v[..partial.len()].copy_from_slice(&partial);
    butterfly(&mut v);
    v[0]
}

/// Sum with the fixed tree (identity +0.0, combine `ops::add`), NaN canonicalised.
pub fn sum_row_f32(x: &[f32]) -> f32 {
    canon(tree(x, 0.0, add))
}

/// Mean = sum (fixed tree) / n, one rounding each; `n` converted to f32 with RNE.
/// An empty row gives NaN (0/0).
pub fn mean_row_f32(x: &[f32]) -> f32 {
    canon(div(tree(x, 0.0, add), x.len() as f32))
}

/// `max` combine (mirrors `rx_max`): NaN wins (canonical); otherwise the larger value; on a
/// tie (incl. +0 vs -0) the non-negative one. Operands must already be flushed.
#[inline]
pub fn max_combine(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        return f32::from_bits(CANONICAL_NAN_F32);
    }
    // b wins if strictly larger, or on a tie (incl. +0 vs -0) when a is negative
    if b > a || (a == b && a.is_sign_negative()) { b } else { a }
}

/// Max of a row: values are flushed first (comparisons follow the FTZ model), then the
/// tree with identity -inf. An empty row gives -inf.
pub fn max_row_f32(x: &[f32]) -> f32 {
    let v: Vec<f32> = x.iter().map(|&e| flush(e)).collect();
    tree(&v, f32::NEG_INFINITY, max_combine)
}

/// `argmax` combine on (flushed value, index): NaN beats numbers (the lowest NaN index
/// wins); otherwise the larger value; ties (incl. +0 vs -0) go to the lower index.
#[inline]
pub fn argmax_combine(a: (f32, u32), b: (f32, u32)) -> (f32, u32) {
    let lower = if a.1 <= b.1 { a } else { b };
    match (a.0.is_nan(), b.0.is_nan()) {
        (true, true) => lower,
        (true, false) => a,
        (false, true) => b,
        _ if a.0 > b.0 => a,
        _ if b.0 > a.0 => b,
        _ => lower,
    }
}

/// Index of the first maximum (first NaN if any). Identity (-inf, u32::MAX) loses every
/// comparison. Callers reject empty rows.
pub fn argmax_row_f32(x: &[f32]) -> u32 {
    let mut best = (f32::NEG_INFINITY, u32::MAX);
    for (i, &e) in x.iter().enumerate() {
        if best.1 != u32::MAX && e <= best.0 {
            continue;
        }
        let f = flush(e);
        if f.is_nan() {
            return i as u32;
        }
        if best.1 == u32::MAX || f > best.0 {
            best = (f, i as u32);
        }
    }
    best.1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selections_are_order_independent_and_follow_tie_rules() {
        assert_eq!(max_row_f32(&[-0.0, 0.0]).to_bits(), 0);
        assert_eq!(max_row_f32(&[0.0, -0.0]).to_bits(), 0);
        assert!(max_row_f32(&[1.0, f32::NAN, 2.0]).is_nan());
        assert_eq!(max_row_f32(&[]), f32::NEG_INFINITY);
        assert_eq!(argmax_row_f32(&[1.0, 3.0, 3.0, 2.0]), 1);
        assert_eq!(argmax_row_f32(&[1.0, f32::NAN, 5.0, f32::NAN]), 1);
        assert_eq!(argmax_row_f32(&[-0.0, 0.0]), 0, "+0 and -0 tie: lowest index");
        // subnormals are flushed before comparing: these all tie at zero
        assert_eq!(argmax_row_f32(&[f32::from_bits(1), f32::from_bits(5), 0.0]), 0);
        let long: Vec<f32> = (0..5000).map(|i| ((i * 37) % 1001) as f32).collect();
        assert_eq!(argmax_row_f32(&long), long.iter().position(|&v| v == 1000.0).unwrap() as u32);
    }

    #[test]
    fn mean_rounds_once() {
        assert_eq!(mean_row_f32(&[1.0, 2.0, 4.0]), div(7.0, 3.0));
        assert!(mean_row_f32(&[]).is_nan());
    }
}
