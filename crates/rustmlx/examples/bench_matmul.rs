#![allow(clippy::unwrap_used, clippy::expect_used)] // example
//! Rough matmul throughput of the T2 tiled kernel (baseline for Phase 6 tuning).
use rustmlx::{Array, Device, Dtype};
use std::time::Instant;

fn main() {
    for &(n, dt) in &[(1024usize, Dtype::F32), (2048, Dtype::F32), (2048, Dtype::BF16), (4096, Dtype::BF16)] {
        let x: Vec<f32> = (0..n * n).map(|i| ((i * 7919) % 2001) as f32 * 1e-3 - 1.0).collect();
        let a = Array::from_slice(&x, &[n, n], Device::Gpu).unwrap().astype(dt);
        let b = Array::from_slice(&x, &[n, n], Device::Gpu).unwrap().astype(dt);
        a.eval().unwrap();
        b.eval().unwrap();
        a.matmul(&b).eval().unwrap(); // warm-up (pipeline compile)
        let reps = 5;
        let t = Instant::now();
        for _ in 0..reps {
            a.matmul(&b).eval().unwrap();
        }
        let s = t.elapsed().as_secs_f64() / reps as f64;
        println!("{n}x{n}x{n} {dt:?}: {:.2} ms, {:.0} GFLOP/s", s * 1e3, 2.0 * (n as f64).powi(3) / s / 1e9);
    }
}
