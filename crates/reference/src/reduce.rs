//! Deterministic reductions. The tree shape is part of the op's specification.
//!
//! `sum_row_f32` spec (mirrors `sum_rows_f32` in reduce.metal):
//! - TG = 256 threads, SIMD = 32 lanes, 8 simdgroups.
//! - Thread t: acc = +0.0; for i in (t..n).step_by(TG) { acc = acc + x[i] }
//! - Per simdgroup: xor-butterfly with offsets 16,8,4,2,1: v[l] = v[l] + v[l ^ off]
//! - Simdgroup 0 lane l takes partial[l] (l < 8) else +0.0, then the same butterfly.
//! - Output = lane 0 value, NaN canonicalised.

use crate::fp::canon;
use crate::ops::add;

pub const TG: usize = 256;
pub const SIMD: usize = 32;

fn butterfly(v: &mut [f32; SIMD]) {
    for off in [16, 8, 4, 2, 1] {
        let prev = *v;
        for l in 0..SIMD {
            v[l] = add(prev[l], prev[l ^ off]);
        }
    }
}

pub fn sum_row_f32(x: &[f32]) -> f32 {
    let mut acc = [0.0f32; TG];
    for (t, a) in acc.iter_mut().enumerate() {
        let mut i = t;
        while i < x.len() {
            *a = add(*a, x[i]);
            i += TG;
        }
    }
    let mut partial = [0.0f32; TG / SIMD];
    for (s, p) in partial.iter_mut().enumerate() {
        let mut v = [0.0f32; SIMD];
        v.copy_from_slice(&acc[s * SIMD..(s + 1) * SIMD]);
        butterfly(&mut v);
        *p = v[0];
    }
    let mut v = [0.0f32; SIMD];
    v[..partial.len()].copy_from_slice(&partial);
    butterfly(&mut v);
    canon(v[0])
}
