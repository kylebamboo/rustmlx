#![allow(clippy::unwrap_used, clippy::expect_used)] // example
//! Bulk gated-delta-rule scan (`gdr_f32`, the Gated DeltaNet prefill recurrence) GPU time per call at the
//! Qwen4 / Qwen3.5-35B-A3B shape (16 key heads, 32 value heads, 128 x 128 state).
//! `cargo run --release -p rustmlx --example bench_gdr -- [tokens=512] [reps=30]`
use reference::rng::Rng;
use rustmlx::{Array, Device, alloc::gpu_seconds};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let t: usize = args.first().and_then(|s| s.parse().ok()).unwrap_or(512);
    let reps: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(30);
    let (hk, hv, dk, dv) = (16usize, 32usize, 128usize, 128usize);
    let mut r = Rng::new(3);
    let mk = |r: &mut Rng, shape: &[usize], lo: f32, hi: f32| {
        let v: Vec<f32> = (0..shape.iter().product::<usize>()).map(|_| r.uniform(lo, hi)).collect();
        Array::from_slice(&v, shape, Device::Gpu).unwrap()
    };
    let q = mk(&mut r, &[1, t, hk, dk], -0.1, 0.1);
    let k = mk(&mut r, &[1, t, hk, dk], -0.1, 0.1);
    let v = mk(&mut r, &[1, t, hv, dv], -1.0, 1.0);
    let alpha = mk(&mut r, &[1, t, hv], 0.9, 1.0);
    let beta = mk(&mut r, &[1, t, hv], 0.1, 0.9);
    let state = mk(&mut r, &[1, hv, dv, dk], -0.1, 0.1);
    for a in [&q, &k, &v, &alpha, &beta, &state] {
        a.eval().unwrap();
    }
    let run = || Array::try_gated_delta_rule(&q, &k, &v, &alpha, &beta, &state).unwrap().1;
    run().eval().unwrap();
    let mut ts: Vec<f64> = (0..reps)
        .map(|_| {
            let y = run();
            let g0 = gpu_seconds();
            y.eval().unwrap();
            (gpu_seconds() - g0) * 1e6
        })
        .collect();
    ts.sort_by(f64::total_cmp);
    println!("gdr t={t} hk={hk} hv={hv} dk={dk} dv={dv}: min {:7.1} us  median {:7.1} us ({:.2} us per token)", ts[0], ts[reps / 2], ts[0] / t as f64);
}
