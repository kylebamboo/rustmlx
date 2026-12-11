#![allow(clippy::unwrap_used, clippy::expect_used)] // example
//! Dense decode-shaped matmul GPU time: `x [M, K] @ W.T` with W [N, K] bf16 (row-major, as a
//! checkpoint stores it; the transposed view is read in place), at Qwen3.5-9B's projection
//! shapes (or `NxK,NxK,...`). M <= 4 runs the matrix-vector schedule (`matvec1`/`matvec4`),
//! larger M the tiled kernel. Reports a hash of the outputs (must not move when work is only
//! rescheduled) and two timings per shape, fastest of `REPS` (the GPU may be shared):
//! - `single`: one eval (one dispatch, one command buffer): includes the command buffer's fixed
//!   cost (about 9 us on M3 Ultra), as the original measurement did;
//! - `chained`: per dispatch, inside one eval of a chain of dependent matmuls as decode runs
//!   them (each reads the previous output, distinct weights of about 1 GB in all, so they
//!   stream from DRAM). The next input is a view of the first K outputs; when N < K it is the
//!   outputs repeated (one small copy per step, included in the time).
//!
//! cargo run --release -p rustmlx --example bench_matvec -- [M] [NxK,...]
use reference::rng::Rng;
use rustmlx::{Array, Device, Dtype, alloc::gpu_seconds};

const REPS: usize = 20;
/// Weight bytes per chain (well above the system-level cache).
const CHAIN_BYTES: usize = 1 << 30;

fn weight(r: &mut Rng, n: usize, k: usize) -> Array {
    // model-like magnitudes: weights ~0.02, activations ~1
    let w: Vec<u16> = (0..n * k).map(|_| (r.uniform(-0.04, 0.04).to_bits() >> 16) as u16).collect();
    let w = Array::from_bits16(&w, &[n, k], Dtype::BF16, Device::Gpu).unwrap();
    w.eval().unwrap();
    w
}

fn input(r: &mut Rng, m: usize, k: usize) -> Array {
    let x: Vec<u16> = (0..m * k).map(|_| (r.uniform(-2.0, 2.0).to_bits() >> 16) as u16).collect();
    let x = Array::from_bits16(&x, &[m, k], Dtype::BF16, Device::Gpu).unwrap();
    x.eval().unwrap();
    x
}

/// Fastest GPU seconds of one eval of `x @ ws[0].T @ ...` (each step reads the first K
/// outputs of the previous one, repeated when there are fewer).
fn chain_secs(x: &Array, ws: &[Array]) -> f64 {
    let mut best = f64::INFINITY;
    for _ in 0..REPS {
        let mut y = x.clone();
        for w in ws {
            let k = w.shape()[1];
            let (m, width) = (y.shape()[0], y.shape()[1]);
            if width < k {
                y = y.reshape(&[m, 1, width]).broadcast_to(&[m, k.div_ceil(width), width]).reshape(&[m, k.div_ceil(width) * width]);
            }
            if y.shape()[1] != k {
                y = y.slice(1, 0, k);
            }
            y = y.matmul(&w.t());
        }
        let g0 = gpu_seconds();
        y.eval().unwrap();
        best = best.min(gpu_seconds() - g0);
    }
    best
}

fn main() {
    let m: usize = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(1);
    // fused in_proj (qkv, z, a, b), gate+up, down, out_proj, k/v, lm_head
    let mut shapes = vec![(12352usize, 4096usize), (24576, 4096), (4096, 12288), (4096, 4096), (1024, 4096), (248_320, 4096)];
    if let Some(list) = std::env::args().nth(2) {
        shapes = list
            .split(',')
            .map(|s| {
                let (n, k) = s.split_once('x').expect("NxK");
                (n.parse().expect("N"), k.parse().expect("K"))
            })
            .collect();
    }
    let mut r = Rng::new(7);
    let cases: Vec<(usize, usize, Array, Array)> = shapes.iter().map(|&(n, k)| (n, k, weight(&mut r, n, k), input(&mut r, m, k))).collect();
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for (_, _, w, x) in &cases {
        for b in x.matmul(&w.t()).to_bits().unwrap() {
            hash = (hash ^ u64::from(b)).wrapping_mul(0x100_0000_01b3);
        }
    }
    let mut t = vec![vec![]; cases.len()];
    for _ in 0..REPS {
        for (i, (_, _, w, x)) in cases.iter().enumerate() {
            let y = x.matmul(&w.t());
            let g0 = gpu_seconds();
            y.eval().unwrap();
            t[i].push((gpu_seconds() - g0) * 1e6);
        }
    }
    for ((n, k, w, x), mut v) in cases.iter().zip(t) {
        let (n, k) = (*n, *k);
        v.sort_by(f64::total_cmp);
        let gb = (n * k * 2) as f64 / 1e9;
        let len = (CHAIN_BYTES / (n * k * 2)).clamp(2, 16);
        let ws: Vec<Array> = std::iter::once(w.clone()).chain((1..len).map(|_| weight(&mut r, n, k))).collect();
        let chained = chain_secs(x, &ws) / len as f64 * 1e6;
        println!(
            "M {m} N {n:>6} K {k:>5}: single min {:>8.1} us, median {:>8.1} us; chained {:>8.1} us ({:>4.0} GB/s)",
            v[0],
            v[REPS / 2],
            chained,
            gb / (chained * 1e-6)
        );
    }
    println!("outputs hash {hash:016x}");
}
