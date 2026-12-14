#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Multi-threadgroup argmax (rows longer than one block: blocks select candidates, a merge
//! selects among them). GPU == CPU == `reference::reduce::argmax_row_f32` for every input:
//! ties across block and threadgroup boundaries, NaN anywhere, +-inf, -0/+0, subnormals,
//! all-equal rows, and lengths around each candidate block size.

use reference::dtype::Dtype;
use reference::reduce;
use reference::rng::Rng;
use rustmlx::{Array, Device};

const FLOATS: [Dtype; 3] = [Dtype::F32, Dtype::F16, Dtype::BF16];
/// Block sizes the boundaries are placed around: the current one (`eval::argmax::BLOCK`,
/// 2048) and its neighbours, so a retuned block stays covered.
const BLOCKS: [usize; 4] = [1024, 2048, 4096, 8192];
/// The Qwen3.5 vocabulary.
const VOCAB: usize = 248_320;

fn make(bits: &[u32], shape: &[usize], dt: Dtype, d: Device) -> Array {
    match dt {
        Dtype::F32 => Array::from_slice(&bits.iter().map(|&b| f32::from_bits(b)).collect::<Vec<_>>(), shape, d).unwrap(),
        _ => Array::from_bits16(&bits.iter().map(|&b| b as u16).collect::<Vec<_>>(), shape, dt, d).unwrap(),
    }
}

/// argmax over the last axis of `rows` rows of `row` stored values: GPU, CPU and the reference
/// row function must agree; returns the indices.
fn check(bits: &[u32], row: usize, dt: Dtype, what: &str) -> Vec<u32> {
    let rows = bits.len() / row;
    let shape = [rows, row];
    let g = make(bits, &shape, dt, Device::Gpu).argmax(-1).to_bits().unwrap();
    let c = make(bits, &shape, dt, Device::Cpu).argmax(-1).to_bits().unwrap();
    let want: Vec<u32> = bits.chunks(row).map(|r| reduce::argmax_row_f32(&r.iter().map(|&b| dt.load(b)).collect::<Vec<_>>())).collect();
    assert_eq!(c, want, "CPU vs reference: {what} {dt:?} row={row}");
    assert_eq!(g, want, "GPU vs reference: {what} {dt:?} row={row}");
    g
}

/// One row of `n` values below every special value used here (so placed values decide).
fn low_row(r: &mut Rng, n: usize, dt: Dtype) -> Vec<u32> {
    (0..n).map(|_| dt.store(r.uniform(-8.0, -1.0))).collect()
}

/// Row lengths around every candidate block boundary, plus small and odd sizes.
fn lens() -> Vec<usize> {
    let mut v = vec![1, 2, 255, 256, 257, 3 * 4096 + 17, VOCAB];
    for b in BLOCKS {
        v.extend([b - 1, b, b + 1, 2 * b - 1, 2 * b, 2 * b + 1]);
    }
    v.sort_unstable();
    v.dedup();
    v
}

#[test]
fn random_rows_every_length() {
    let mut r = Rng::new(7);
    for dt in FLOATS {
        for n in lens() {
            let rows = if n >= VOCAB { 2 } else { 3 };
            let x: Vec<u32> = (0..rows * n).map(|_| dt.store(r.uniform(-30.0, 30.0))).collect();
            check(&x, n, dt, "random");
            // coarse values: many exact ties scattered over blocks
            let x: Vec<u32> = (0..rows * n).map(|_| dt.store((r.next_u32() % 7) as f32)).collect();
            check(&x, n, dt, "coarse ties");
        }
    }
}

#[test]
fn ties_across_block_and_threadgroup_boundaries() {
    let mut r = Rng::new(11);
    for dt in FLOATS {
        for b in BLOCKS {
            let n = 3 * b + 5;
            // pairs (first, second) of equal maxima: the first index must win in each case
            let pairs = [
                (b - 1, b),         // straddling a block boundary
                (0, n - 1),         // first and last element
                (b, 2 * b),         // first elements of two later blocks
                (b - 1, 3 * b + 4), // last of block 0, last of the partial block
                (b + 255, b + 256), // a 256-thread stride boundary inside a block
                (2 * b + 31, 2 * b + 32), // a simdgroup boundary inside a block
                (5, 6),
            ];
            let mut batch_x = Vec::with_capacity(30 * n);
            let mut batch_want = Vec::with_capacity(30);
            for (i, j) in pairs {
                for v in [3.0f32, 0.0, f32::INFINITY, -1.0e-3] {
                    let mut x = low_row(&mut r, n, dt);
                    x[i] = dt.store(v);
                    x[j] = dt.store(v);
                    batch_x.extend_from_slice(&x);
                    batch_want.push(i as u32);
                }
            }
            // a tie in every block, at a different offset in each: block 0's must win
            let mut x = low_row(&mut r, n, dt);
            for k in 0..4 {
                x[k * b + (b - 1 - 37 * k).min(n - 1 - k * b)] = dt.store(5.0);
            }
            batch_x.extend_from_slice(&x);
            batch_want.push((b - 1) as u32);
            // a smaller value earlier does not win
            let mut x = low_row(&mut r, n, dt);
            x[3] = dt.store(4.0);
            x[2 * b + 3] = dt.store(4.5);
            batch_x.extend_from_slice(&x);
            batch_want.push((2 * b + 3) as u32);
            assert_eq!(check(&batch_x, n, dt, "tie batch"), batch_want, "{dt:?} b={b}");
        }
    }
}

#[test]
fn all_equal_rows() {
    for dt in FLOATS {
        for n in [1, 4095, 4096, 4097, 3 * 4096 + 1, VOCAB] {
            for v in [0.0f32, -0.0, 1.5, f32::NEG_INFINITY, f32::INFINITY, f32::from_bits(1)] {
                let x = vec![dt.store(v); 2 * n];
                assert_eq!(check(&x, n, dt, "all equal"), [0, 0], "{dt:?} n={n} {v}");
            }
        }
    }
}

#[test]
fn nan_anywhere_selects_the_first_nan() {
    let mut r = Rng::new(13);
    for dt in FLOATS {
        for b in BLOCKS {
            let n = 3 * b + 5;
            let cases: [&[usize]; 7] =
                [&[0], &[n - 1], &[b], &[b - 1, b], &[2 * b + 7, b + 9, n - 1], &[n - 1, 3 * b], &[b + 256, b + 255]];
            let mut batch_x = Vec::with_capacity(8 * n);
            let mut batch_want = Vec::with_capacity(8);
            for nans in cases {
                let mut x = low_row(&mut r, n, dt);
                // +inf and a large value elsewhere must not beat a NaN
                x[(b / 2).min(n - 1)] = dt.store(f32::INFINITY);
                x[2 * b] = dt.store(1e4);
                for &i in nans {
                    x[i] = dt.store(f32::NAN);
                }
                batch_x.extend_from_slice(&x);
                batch_want.push(*nans.iter().min().unwrap() as u32);
            }
            // a negative-sign NaN payload is still NaN
            let mut x = low_row(&mut r, n, dt);
            x[2 * b + 1] = dt.store(f32::from_bits(0xffc0_0001));
            batch_x.extend_from_slice(&x);
            batch_want.push((2 * b + 1) as u32);
            assert_eq!(check(&batch_x, n, dt, "nan batch"), batch_want, "{dt:?} b={b}");
        }
        // every row a NaN in a different block (rows are independent)
        let n = VOCAB;
        let mut x = low_row(&mut r, 3 * n, dt);
        for (row, i) in [(0, n - 1), (1, 0), (2, 4096 * 30 + 1)] {
            x[row * n + i] = dt.store(f32::NAN);
        }
        assert_eq!(check(&x, n, dt, "nan per row"), [(n - 1) as u32, 0, 4096 * 30 + 1]);
    }
}

#[test]
fn infinities() {
    let mut r = Rng::new(17);
    for dt in FLOATS {
        for b in BLOCKS {
            let n = 2 * b + 3;
            // +inf beats every number; the first +inf wins
            let mut x = low_row(&mut r, n, dt);
            x[b + 1] = dt.store(f32::INFINITY);
            x[b - 2] = dt.store(6.0e4); // finite in every dtype
            x[n - 1] = dt.store(f32::INFINITY);
            assert_eq!(check(&x, n, dt, "+inf"), [(b + 1) as u32]);
            // -inf everywhere but one finite value in the last (partial) block
            let mut x = vec![dt.store(f32::NEG_INFINITY); n];
            x[n - 2] = dt.store(-6.0e4);
            assert_eq!(check(&x, n, dt, "-inf"), [(n - 2) as u32]);
        }
    }
}

#[test]
fn signed_zeros_and_subnormals_tie() {
    let mut r = Rng::new(19);
    for dt in FLOATS {
        for b in BLOCKS {
            let n = 3 * b + 1;
            // -0 earlier, +0 later: they tie, the earlier wins (and vice versa)
            for (early, late) in [(-0.0f32, 0.0f32), (0.0, -0.0)] {
                let mut x = low_row(&mut r, n, dt);
                x[b + 5] = dt.store(early);
                x[2 * b] = dt.store(late);
                assert_eq!(check(&x, n, dt, "signed zeros"), [(b + 5) as u32], "{dt:?} b={b} {early} {late}");
            }
            // subnormals flush to zeros of their sign: a later positive subnormal ties with an
            // earlier -0 (the earlier wins); an earlier subnormal ties with a later +0
            let subs = match dt {
                Dtype::F32 => [f32::from_bits(1), f32::from_bits(0x007f_ffff)],
                // f16 subnormals are normal in f32 (not flushed): only bf16 / f32 carry f32 subnormals
                Dtype::BF16 => [f32::from_bits(0x0001_0000), f32::from_bits(0x007f_0000)],
                _ => continue,
            };
            for s in subs {
                let mut x = low_row(&mut r, n, dt);
                x[b - 1] = dt.store(-0.0);
                x[2 * b + 9] = dt.store(s);
                assert_eq!(check(&x, n, dt, "subnormal later"), [(b - 1) as u32], "{dt:?} b={b} {s:e}");
                let mut x = low_row(&mut r, n, dt);
                x[b] = dt.store(-s);
                x[3 * b] = dt.store(0.0);
                assert_eq!(check(&x, n, dt, "subnormal earlier"), [b as u32], "{dt:?} b={b} {s:e}");
            }
        }
    }
}

#[test]
fn offset_views_and_many_rows() {
    let mut r = Rng::new(23);
    for dt in FLOATS {
        let n = 2 * 4096 + 77;
        let rows = 9;
        let mut x: Vec<u32> = (0..rows * n).map(|_| dt.store(r.uniform(-30.0, 30.0))).collect();
        x[4 * n + 4096] = dt.store(100.0);
        x[4 * n + 4095] = dt.store(100.0);
        let full = check(&x, n, dt, "many rows");
        assert_eq!(full[4], 4095);
        // a row slice starts at a nonzero offset in its storage
        for d in [Device::Gpu, Device::Cpu] {
            let got = make(&x, &[rows, n], dt, d).slice(0, 3, 6).argmax(-1).to_bits().unwrap();
            assert_eq!(got, full[3..6], "{dt:?} {d:?} sliced rows");
        }
    }
}
