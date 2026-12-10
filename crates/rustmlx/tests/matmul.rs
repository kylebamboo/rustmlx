#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Phase 2.3: tiled matmul, one FMA chain per output in k order (T2).
//! GPU == CPU == oracle (`reference::linalg::matmul` on row-major data).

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

/// Stored bits with heavy cancellation, so the accumulation order changes the result.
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

fn make(bits: &[u32], shape: &[usize], dt: Dtype, d: Device) -> Array {
    match dt {
        Dtype::F32 => Array::from_slice(&bits.iter().map(|&b| f32::from_bits(b)).collect::<Vec<_>>(), shape, d).unwrap(),
        _ => Array::from_bits16(&bits.iter().map(|&b| b as u16).collect::<Vec<_>>(), shape, dt, d).unwrap(),
    }
}

fn load(bits: &[u32], dt: Dtype) -> Vec<f32> {
    bits.iter().map(|&b| dt.load(b)).collect()
}

#[test]
fn shapes_across_tile_edges_all_dtypes() {
    let mut r = Rng::new(41);
    let shapes = [(1, 1, 1), (5, 7, 3), (31, 33, 32), (32, 32, 32), (33, 65, 31), (64, 1, 100), (100, 300, 257)];
    for dt in FLOATS {
        for &(m, k, n) in &shapes {
            let a = data(&mut r, m * k, dt);
            let b = data(&mut r, k * n, dt);
            let got = on_both(|d| make(&a, &[m, k], dt, d).matmul(&make(&b, &[k, n], dt, d)));
            let want: Vec<u32> = linalg::matmul(&load(&a, dt), &load(&b, dt), m, k, n).into_iter().map(|v| dt.store(v)).collect();
            assert_eq!(got, want, "{dt:?} {m}x{k}x{n}");
        }
    }
}

#[test]
fn transposed_weight_is_used_in_place() {
    // x [M, K] @ w.t() where w is stored [N, K] (the Linear-layer layout)
    let mut r = Rng::new(42);
    let (m, k, n) = (37, 129, 70);
    let dt = Dtype::BF16;
    let x = data(&mut r, m * k, dt);
    let w = data(&mut r, n * k, dt);
    let got = on_both(|d| make(&x, &[m, k], dt, d).matmul(&make(&w, &[n, k], dt, d).t()));
    let (xf, wf) = (load(&x, dt), load(&w, dt));
    let wt: Vec<f32> = (0..k * n).map(|i| wf[(i % n) * k + i / n]).collect(); // [K, N]
    let want: Vec<u32> = linalg::matmul(&xf, &wt, m, k, n).into_iter().map(|v| dt.store(v)).collect();
    assert_eq!(got, want);
}

#[test]
fn batched_and_broadcast() {
    let mut r = Rng::new(43);
    let dt = Dtype::F32;
    let (m, k, n) = (9, 40, 11);
    // [2, 1, M, K] @ [1, 3, K, N] -> [2, 3, M, N]
    let a = data(&mut r, 2 * m * k, dt);
    let b = data(&mut r, 3 * k * n, dt);
    let got = on_both(|d| make(&a, &[2, 1, m, k], dt, d).matmul(&make(&b, &[1, 3, k, n], dt, d)));
    let (af, bf) = (load(&a, dt), load(&b, dt));
    let mut want = vec![];
    for i in 0..2 {
        for j in 0..3 {
            let c = linalg::matmul(&af[i * m * k..(i + 1) * m * k], &bf[j * k * n..(j + 1) * k * n], m, k, n);
            want.extend(c.into_iter().map(|v| dt.store(v)));
        }
    }
    assert_eq!(got, want, "broadcast batch");

    // batch dims that cannot collapse to one stride (forces the copy path):
    // stored [M, 2, 3, K], viewed as [3, 2, M, K]
    let s = data(&mut r, m * 2 * 3 * k, dt);
    let w = data(&mut r, k * n, dt);
    let got = on_both(|d| make(&s, &[m, 2, 3, k], dt, d).transpose(&[2, 1, 0, 3]).matmul(&make(&w, &[k, n], dt, d)));
    let sf = load(&s, dt);
    let wf = load(&w, dt);
    let mut want = vec![];
    for i3 in 0..3 {
        for i2 in 0..2 {
            let a: Vec<f32> = (0..m * k).map(|e| sf[(((e / k) * 2 + i2) * 3 + i3) * k + e % k]).collect();
            want.extend(linalg::matmul(&a, &wf, m, k, n).into_iter().map(|v| dt.store(v)));
        }
    }
    assert_eq!(got, want, "non-collapsible batch");
}

#[test]
fn degenerate_shapes_and_errors() {
    let g = Device::Gpu;
    // K = 0: every output is the empty chain, +0
    let z = on_both(|d| Array::from_slice(&[], &[3, 0], d).unwrap().matmul(&Array::from_slice(&[], &[0, 2], d).unwrap()));
    assert_eq!(z, vec![0; 6]);
    let e = on_both(|d| Array::from_slice(&[], &[0, 4], d).unwrap().matmul(&Array::from_slice(&[1.0; 8], &[4, 2], d).unwrap()));
    assert!(e.is_empty());
    let a = Array::from_slice(&[1.0; 6], &[2, 3], g).unwrap();
    assert!(a.try_matmul(&Array::from_slice(&[1.0; 6], &[2, 3], g).unwrap()).is_err(), "inner dims");
    assert!(a.try_matmul(&Array::from_slice(&[1.0; 3], &[3], g).unwrap()).is_err(), "rank 1");
    assert!(a.try_matmul(&a.t().astype(Dtype::F16)).is_err(), "dtype");
    assert!(a.try_matmul(&a.t().on(Device::Cpu)).is_err(), "device");
    assert_eq!(a.matmul(&a.t()).to_vec().unwrap(), vec![3.0; 4]);
}

/// The tiled kernel's edges (64x64 output tiles, 16-wide k tiles): M, N, K one off a tile
/// multiple either way, K = 1, very long K, and operands read through transposed or offset
/// views (both loader layouts: k unit-stride and row/column unit-stride).
#[test]
fn tile_edges_long_k_and_strided_operands() {
    let mut r = Rng::new(44);
    let shapes = [(65, 17, 129), (64, 16, 64), (63, 15, 65), (130, 1, 70), (3, 5000, 7), (1, 20000, 2), (129, 48, 33)];
    for dt in FLOATS {
        for &(m, k, n) in &shapes {
            let a = data(&mut r, m * k, dt);
            let b = data(&mut r, k * n, dt);
            let want: Vec<u32> = linalg::matmul(&load(&a, dt), &load(&b, dt), m, k, n).into_iter().map(|v| dt.store(v)).collect();
            let got = on_both(|d| make(&a, &[m, k], dt, d).matmul(&make(&b, &[k, n], dt, d)));
            assert_eq!(got, want, "{dt:?} {m}x{k}x{n}");
            // A stored [K, M] and B stored [N, K], both read transposed in place
            let at: Vec<u32> = (0..k * m).map(|i| a[(i % m) * k + i / m]).collect();
            let bt: Vec<u32> = (0..n * k).map(|i| b[(i % k) * n + i / k]).collect();
            let got = on_both(|d| make(&at, &[k, m], dt, d).t().matmul(&make(&bt, &[n, k], dt, d).t()));
            assert_eq!(got, want, "{dt:?} {m}x{k}x{n} transposed operands");
        }
    }
    // operands at element offsets inside larger buffers (row slices of a bigger matrix)
    let (m, k, n) = (70, 33, 66);
    let big = data(&mut r, (m + 3) * k, Dtype::BF16);
    let b = data(&mut r, k * n, Dtype::BF16);
    let want: Vec<u32> =
        linalg::matmul(&load(&big[3 * k..], Dtype::BF16), &load(&b, Dtype::BF16), m, k, n).into_iter().map(|v| Dtype::BF16.store(v)).collect();
    let got = on_both(|d| make(&big, &[m + 3, k], Dtype::BF16, d).slice(0, 3, m + 3).matmul(&make(&b, &[k, n], Dtype::BF16, d)));
    assert_eq!(got, want, "offset view");
}
