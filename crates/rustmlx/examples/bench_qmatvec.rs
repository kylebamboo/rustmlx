#![allow(clippy::unwrap_used, clippy::expect_used)] // example
//! Decode-shaped quantised matrix-vector GPU time (MLX affine 4-bit, group 64, bf16), at the
//! projection shapes of a Qwen3-4B layer. `CHAIN` INDEPENDENT dispatches per eval (all on the
//! same input), so the GPU may overlap them: the time per dispatch is a throughput figure and
//! optimistic compared with a real decode step's dependent launches (use `bench_decode` for
//! that). Reports min / median microseconds per dispatch over
//! interleaved repetitions, plus a hash of the outputs (must not move under rescheduling).
//!
//! cargo run --release -p rustmlx --example bench_qmatvec
use reference::rng::Rng;
use rustmlx::{Array, Device, Dtype, alloc::gpu_seconds};

const CHAIN: usize = 16;
const REPS: usize = 40;

struct Case {
    n: usize,
    k: usize,
    wq: Array,
    s: Array,
    b: Array,
    x: Array,
}

fn bf16(v: f32) -> u16 {
    (v.to_bits() >> 16) as u16
}

fn case(n: usize, k: usize, r: &mut Rng) -> Case {
    let wq: Vec<u32> = (0..n * k / 8).map(|_| r.next_u32()).collect();
    let s: Vec<u16> = (0..n * k / 64).map(|i| bf16(0.01 + (i % 7) as f32 * 1e-3)).collect();
    let b: Vec<u16> = (0..n * k / 64).map(|i| bf16(-0.08 + (i % 5) as f32 * 1e-3)).collect();
    let x: Vec<u16> = (0..k).map(|i| bf16(((i * 7919) % 2001) as f32 * 1e-3 - 1.0)).collect();
    let wq = Array::from_indices(&wq, &[n, k / 8], Device::Gpu).unwrap();
    let s = Array::from_bits16(&s, &[n, k / 64], Dtype::BF16, Device::Gpu).unwrap();
    let b = Array::from_bits16(&b, &[n, k / 64], Dtype::BF16, Device::Gpu).unwrap();
    let x = Array::from_bits16(&x, &[1, k], Dtype::BF16, Device::Gpu).unwrap();
    Case { n, k, wq, s, b, x }
}

fn run(c: &Case) -> Vec<Array> {
    (0..CHAIN).map(|_| c.x.quantized_matmul(&c.wq, &c.s, &c.b, 64, 4)).collect()
}

fn main() {
    let mut r = Rng::new(7);
    // qkv, o_proj, gate+up, down_proj, lm_head
    let shapes = [(6144usize, 2560usize), (2560, 4096), (19456, 2560), (2560, 9728), (151936, 2560)];
    let cases: Vec<Case> = shapes.iter().map(|&(n, k)| case(n, k, &mut r)).collect();
    let mut t = vec![vec![]; cases.len()];
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for c in &cases {
        let ys = run(c);
        rustmlx::eval(&ys.iter().collect::<Vec<_>>()).unwrap(); // warm-up
        for b in ys[0].to_bits().unwrap() {
            hash = (hash ^ u64::from(b)).wrapping_mul(0x100_0000_01b3);
        }
    }
    for _ in 0..REPS {
        for (i, c) in cases.iter().enumerate() {
            let ys = run(c);
            let g0 = gpu_seconds();
            rustmlx::eval(&ys.iter().collect::<Vec<_>>()).unwrap();
            t[i].push((gpu_seconds() - g0) * 1e6 / CHAIN as f64);
        }
    }
    let mut total = 0.0;
    for (c, mut v) in cases.iter().zip(t) {
        v.sort_by(f64::total_cmp);
        let gb = (c.n * c.k / 2 + c.n * c.k / 64 * 4) as f64 / 1e9;
        println!(
            "N {:>6} K {:>5}: min {:>7.1} us, median {:>7.1} us ({:.0} GB/s at the median)",
            c.n,
            c.k,
            v[0],
            v[REPS / 2],
            gb / (v[REPS / 2] * 1e-6)
        );
        if c.n != 151936 {
            total += v[REPS / 2];
        }
    }
    println!("per-layer sum of medians {total:.1} us; outputs hash {hash:016x}");
}
