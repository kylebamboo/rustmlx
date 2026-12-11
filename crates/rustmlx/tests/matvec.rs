#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! The dense matrix-vector schedule (`matvec1`/`matvec4`, matmuls with M <= 4 rows per batch
//! entry): the same definition as the tiled kernel, one FMA chain per output in k order from
//! +0 and one rounding (docs/FP_CONTRACT.md, "Matmul"). GPU (fused, as every eval runs) ==
//! CPU stream == `reference::linalg::matmul`, and each row equals the same row computed by
//! the tiled kernel inside a matmul with more rows. Shapes off the 32-column / 128-k (64 for
//! f32) tile grid, M = 1..5 (5 runs tiled), every weight layout the kernel distinguishes
//! (k unit-stride vectors, column unit-stride vectors, scalar reads of either, neither unit
//! stride), offsets, batches, and values that make the order and the start visible.

use reference::dtype::Dtype;
use reference::linalg;
use reference::rng::Rng;
use rustmlx::{Array, Device};

const FLOATS: [Dtype; 3] = [Dtype::F32, Dtype::F16, Dtype::BF16];

fn on_both(build: impl Fn(Device) -> Array) -> Vec<u32> {
    let g = build(Device::Gpu).to_bits().unwrap();
    let c = build(Device::Cpu).to_bits().unwrap();
    assert_eq!(g, c, "GPU and CPU streams differ");
    g
}

/// Stored bits with heavy cancellation (large terms of both signs next to small ones), so the
/// accumulation order, a split of K or an intermediate rounding changes the result.
fn data(r: &mut Rng, n: usize, dt: Dtype) -> Vec<u32> {
    (0..n)
        .map(|i| {
            dt.store(match i % 5 {
                0 => r.uniform(-1e3, 1e3),
                1 => r.uniform(-1.0, 1.0),
                2 => r.uniform(-1e-3, 1e-3),
                3 => -r.uniform(0.0, 1e3),
                _ => r.uniform(-8.0, 8.0),
            })
        })
        .collect()
}

/// `data` with NaN, +-inf, +-0, subnormals of the dtype and values whose products overflow
/// mixed in (each about one element in 800: most outputs stay finite, so the order still
/// shows, and some meet a special value).
fn adversarial(r: &mut Rng, n: usize, dt: Dtype) -> Vec<u32> {
    let big = if dt == Dtype::F16 { 6e4 } else { 3e38 };
    let sub = match dt {
        Dtype::F16 => 3e-6,
        _ => 2e-39,
    };
    let mut v = data(r, n, dt);
    for x in v.iter_mut() {
        let special = match r.next_u32() % 800 {
            0 => Some(f32::NAN),
            1 => Some(f32::INFINITY),
            2 => Some(f32::NEG_INFINITY),
            3 => Some(-0.0),
            4 => Some(sub),
            5 => Some(-sub),
            6 => Some(big),
            7 => Some(-big),
            _ => None,
        };
        if let Some(s) = special {
            *x = dt.store(s);
        }
    }
    v
}

fn make(bits: &[u32], shape: &[usize], dt: Dtype, d: Device) -> Array {
    match dt {
        Dtype::F32 => Array::from_slice(&bits.iter().map(|&b| f32::from_bits(b)).collect::<Vec<_>>(), shape, d).unwrap(),
        _ => Array::from_bits16(&bits.iter().map(|&b| b as u16).collect::<Vec<_>>(), shape, dt, d).unwrap(),
    }
}

fn load(bits: &[u32], dt: Dtype) -> Vec<f32> {
    bits.iter().map(|&b| dt.load(b)).collect()
}

/// The oracle: x [M, K] row-major times W.T for W [N, K] row-major, rounded to dt.
fn oracle(x: &[u32], w: &[u32], m: usize, k: usize, n: usize, dt: Dtype) -> Vec<u32> {
    let wf = load(w, dt);
    let wt: Vec<f32> = (0..k * n).map(|i| wf[(i % n) * k + i / n]).collect(); // [K, N]
    linalg::matmul(&load(x, dt), &wt, m, k, n).into_iter().map(|v| dt.store(v)).collect()
}

/// x [M, K] against W [N, K] (bits) through every weight layout; each must equal the oracle.
/// Also the same rows inside an 8-row matmul (the tiled kernel).
fn check_layouts(x: &[u32], w: &[u32], m: usize, k: usize, n: usize, dt: Dtype, what: &str) {
    let want = oracle(x, w, m, k, n, dt);
    let xa = |d| make(x, &[m, k], dt, d);
    // W [N, K] read transposed in place: k unit-stride (vector reads when K and the base allow)
    let got = on_both(|d| xa(d).matmul(&make(w, &[n, k], dt, d).t()));
    assert_eq!(got, want, "{what} {dt:?} M {m} K {k} N {n}: W.T");
    // B stored [K, N] row-major: columns unit-stride
    let b: Vec<u32> = (0..k * n).map(|i| w[(i % n) * k + i / n]).collect();
    let got = on_both(|d| xa(d).matmul(&make(&b, &[k, n], dt, d)));
    assert_eq!(got, want, "{what} {dt:?} M {m} K {k} N {n}: B [K, N]");
    // W at an element offset with a padded row pitch (scalar reads along k): W [N, K + 3][.., 3..]
    let wp: Vec<u32> = (0..n * (k + 3)).map(|i| if i % (k + 3) < 3 { dt.store(7.0) } else { w[(i / (k + 3)) * k + i % (k + 3) - 3] }).collect();
    let got = on_both(|d| xa(d).matmul(&make(&wp, &[n, k + 3], dt, d).slice(1, 3, k + 3).t()));
    assert_eq!(got, want, "{what} {dt:?} M {m} K {k} N {n}: offset W.T");
    // B [K, N + 1][.., 1..]: columns unit-stride but unaligned (scalar reads along the columns)
    let bp: Vec<u32> = (0..k * (n + 1)).map(|i| if i % (n + 1) == 0 { dt.store(-5.0) } else { b[(i / (n + 1)) * n + i % (n + 1) - 1] }).collect();
    let got = on_both(|d| xa(d).matmul(&make(&bp, &[k, n + 1], dt, d).slice(1, 1, n + 1)));
    assert_eq!(got, want, "{what} {dt:?} M {m} K {k} N {n}: offset B");
    // the same rows computed by the tiled kernel (M = 8, rows m.. are extra data)
    if m <= 4 {
        let mut x8 = x.to_vec();
        x8.extend(data(&mut Rng::new(9), (8 - m) * k, dt));
        let tiled = on_both(|d| make(&x8, &[8, k], dt, d).matmul(&make(w, &[n, k], dt, d).t()));
        assert_eq!(&tiled[..m * n], &got[..], "{what} {dt:?} M {m} K {k} N {n}: matvec != tiled rows");
    }
}

#[test]
fn matvec_shapes_layouts_and_rows_all_dtypes() {
    let mut r = Rng::new(61);
    // (K, N): one off the 128/64-k tile and the 32-column group, K = 1, K < V, long K
    let shapes = [(1, 1), (3, 5), (8, 32), (63, 31), (64, 33), (65, 64), (127, 7), (128, 32), (129, 97), (300, 70), (1000, 40), (4100, 33)];
    for dt in FLOATS {
        for &(k, n) in &shapes {
            for m in 1..=5 {
                let x = data(&mut r, m * k, dt);
                let w = data(&mut r, n * k, dt);
                check_layouts(&x, &w, m, k, n, dt, "cancellation");
            }
        }
    }
}

#[test]
fn matvec_adversarial_values() {
    let mut r = Rng::new(62);
    for dt in FLOATS {
        for &(m, k, n) in &[(1, 257, 45), (3, 130, 64), (4, 600, 9), (1, 1000, 40), (2, 4096, 3)] {
            let x = adversarial(&mut r, m * k, dt);
            let w = adversarial(&mut r, n * k, dt);
            check_layouts(&x, &w, m, k, n, dt, "adversarial");
        }
    }
}

/// The chain starts at +0: rows whose products are all -0 (x = +0 against negative weights,
/// or -0 against positive) give +0, and K = 0 gives +0. A chain started at -0 gives -0 here.
#[test]
fn matvec_chain_starts_at_plus_zero() {
    for dt in FLOATS {
        for &(m, k, n) in &[(1, 200, 35), (2, 7, 3), (4, 129, 64)] {
            let x: Vec<u32> = (0..m * k).map(|i| dt.store(if i % 2 == 0 { 0.0 } else { -0.0 })).collect();
            let w: Vec<u32> = (0..n * k).map(|i| dt.store(if (i / k + i % k) % 2 == 0 { -1.5 } else { 2.0 })).collect();
            let got = on_both(|d| make(&x, &[m, k], dt, d).matmul(&make(&w, &[n, k], dt, d).t()));
            assert!(got.iter().all(|&b| b == 0), "{dt:?} M {m}: an all -0 chain must give +0");
            assert_eq!(got, oracle(&x, &w, m, k, n, dt));
        }
        for m in 1..=4 {
            let z = on_both(|d| make(&[], &[m, 0], dt, d).matmul(&make(&[], &[0, 3], dt, d)));
            assert_eq!(z, vec![0; m * 3], "{dt:?} K = 0");
        }
    }
}

/// Batches: x [B, M, K] against one shared weight (batch stride 0), per-batch weights, and a
/// weight whose k and column strides are both non-unit (`[N, K, 2]` stored, read as
/// `[2, K, N]`).
#[test]
fn matvec_batched_and_strided() {
    let mut r = Rng::new(63);
    for dt in FLOATS {
        let (bsz, k, n) = (3, 140, 37);
        for m in 1..=4 {
            let x = data(&mut r, bsz * m * k, dt);
            let w = data(&mut r, n * k, dt);
            let got = on_both(|d| make(&x, &[bsz, m, k], dt, d).matmul(&make(&w, &[n, k], dt, d).t()));
            let want: Vec<u32> = (0..bsz).flat_map(|b| oracle(&x[b * m * k..(b + 1) * m * k], &w, m, k, n, dt)).collect();
            assert_eq!(got, want, "{dt:?} M {m}: shared weight");
            let ws = data(&mut r, bsz * n * k, dt);
            let got = on_both(|d| make(&x, &[bsz, m, k], dt, d).matmul(&make(&ws, &[bsz, n, k], dt, d).transpose(&[0, 2, 1])));
            let want: Vec<u32> = (0..bsz).flat_map(|b| oracle(&x[b * m * k..(b + 1) * m * k], &ws[b * n * k..(b + 1) * n * k], m, k, n, dt)).collect();
            assert_eq!(got, want, "{dt:?} M {m}: per-batch weights");
            // S [N, K, 2] viewed as [2, K, N]: strides (1, 2, 2K), no unit stride along k or n
            let s = data(&mut r, n * k * 2, dt);
            let x2 = data(&mut r, 2 * m * k, dt);
            let got = on_both(|d| make(&x2, &[2, m, k], dt, d).matmul(&make(&s, &[n, k, 2], dt, d).transpose(&[2, 1, 0])));
            let want: Vec<u32> = (0..2)
                .flat_map(|b| {
                    let wb: Vec<u32> = (0..n * k).map(|i| s[i * 2 + b]).collect(); // [N, K]
                    oracle(&x2[b * m * k..(b + 1) * m * k], &wb, m, k, n, dt)
                })
                .collect();
            assert_eq!(got, want, "{dt:?} M {m}: no unit stride");
        }
    }
}

/// A fused region headed by the matvec (a scale and a residual add) equals the CPU stream and
/// the unfused graph.
#[test]
fn matvec_fused_epilogue() {
    let mut r = Rng::new(64);
    for dt in FLOATS {
        for m in 1..=4 {
            let (k, n) = (300, 70);
            let x = data(&mut r, m * k, dt);
            let w = data(&mut r, n * k, dt);
            let res = data(&mut r, m * n, dt);
            let scale = data(&mut r, m * n, dt);
            let build = |d| {
                let y = make(&x, &[m, k], dt, d).matmul(&make(&w, &[n, k], dt, d).t());
                &(&y * &make(&scale, &[m, n], dt, d)) + &make(&res, &[m, n], dt, d)
            };
            let fused = on_both(build);
            let y = build(Device::Gpu);
            rustmlx::eval_with(&[&y], rustmlx::EvalOptions { fuse: false }).unwrap();
            assert_eq!(fused, y.to_bits().unwrap(), "{dt:?} M {m}: fused != unfused");
        }
    }
}
