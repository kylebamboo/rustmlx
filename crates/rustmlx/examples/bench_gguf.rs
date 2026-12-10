#![allow(clippy::unwrap_used, clippy::expect_used)] // example
//! Decode matvec (1 x 4096 @ 4096 x 4096) GPU time: GGUF Q8_0, Q4_K and Q6_K vs MLX affine
//! 4/8-bit.
//! `rustmlx::alloc::gpu_seconds()` deltas, one dispatch per eval, variants interleaved in
//! every repetition. The GPU may be shared, so expect noise: compare min and p25.
//! `cargo run --release -p rustmlx --example bench_gguf`
use reference::rng::Rng;
use rustmlx::{Array, Device, Dtype, GgufFormat, GgufWeight, alloc::gpu_seconds};

const N: usize = 4096;
const K: usize = 4096;
const REPS: usize = 300;

/// (min, p25, median) GPU microseconds per variant.
fn time_us(runs: &[&dyn Fn() -> Array]) -> Vec<(f64, f64, f64)> {
    for run in runs {
        run().eval().unwrap(); // warm-up (pipeline compile)
    }
    let mut t = vec![vec![]; runs.len()];
    for _ in 0..REPS {
        for (i, run) in runs.iter().enumerate() {
            let y = run();
            let g0 = gpu_seconds();
            y.eval().unwrap();
            t[i].push((gpu_seconds() - g0) * 1e6);
        }
    }
    t.into_iter()
        .map(|mut v| {
            v.sort_by(f64::total_cmp);
            (v[0], v[REPS / 4], v[REPS / 2])
        })
        .collect()
}

fn raw_blocks(fmt: GgufFormat, r: &mut Rng) -> Vec<u8> {
    let nb = N * K / fmt.block_elems();
    let mut raw = Vec::with_capacity(nb * fmt.block_bytes());
    for _ in 0..nb {
        let d: u16 = 0x2000 | (r.next_u32() & 0x3ff) as u16; // ~2^-7, finite
        if fmt == GgufFormat::Q6K {
            // ql, qh, int8 scales, then d last
            raw.extend((0..208).map(|_| r.next_u32() as u8));
            raw.extend(d.to_le_bytes());
            continue;
        }
        raw.extend(d.to_le_bytes());
        if fmt == GgufFormat::Q4K {
            raw.extend([0x00, 0x20]); // dmin
        }
        let rest = fmt.block_bytes() - raw.len() % fmt.block_bytes();
        raw.extend((0..rest).map(|_| r.next_u32() as u8));
    }
    raw
}

fn main() {
    let mut r = Rng::new(1);
    let xv: Vec<f32> = (0..K).map(|_| r.uniform(-1.0, 1.0)).collect();
    let wv: Vec<f32> = (0..N * K).map(|_| r.uniform(-0.05, 0.05)).collect();
    let q8 = GgufWeight::from_blocks(&raw_blocks(GgufFormat::Q8_0, &mut r), GgufFormat::Q8_0, &[N, K], Device::Gpu).unwrap();
    let q4k = GgufWeight::from_blocks(&raw_blocks(GgufFormat::Q4K, &mut r), GgufFormat::Q4K, &[N, K], Device::Gpu).unwrap();
    let q6k = GgufWeight::from_blocks(&raw_blocks(GgufFormat::Q6K, &mut r), GgufFormat::Q6K, &[N, K], Device::Gpu).unwrap();
    println!("decode matvec 1x{K} @ {K}x{N}, GPU time over {REPS} interleaved reps (shared GPU: noisy)");
    for dt in [Dtype::BF16, Dtype::F32] {
        let x = Array::from_slice(&xv, &[1, K], Device::Gpu).unwrap().astype(dt);
        x.eval().unwrap();
        let w = Array::from_slice(&wv, &[N, K], Device::Gpu).unwrap().astype(dt);
        let (q4, s4, b4) = rustmlx::quantize(&w, 64, 4).unwrap();
        let (q8m, s8, b8) = rustmlx::quantize(&w, 64, 8).unwrap();
        rustmlx::eval(&[&x, &q4, &s4, &b4, &q8m, &s8, &b8]).unwrap();
        // bits per weight incl. scales (16-bit scale + bias per 64 for MLX)
        let names = [("MLX affine 4-bit g64", 4.5), ("MLX affine 8-bit g64", 8.5), ("GGUF Q8_0", 8.5), ("GGUF Q4_K", 4.5), ("GGUF Q6_K", 6.625)];
        let t = time_us(&[
            &|| x.quantized_matmul(&q4, &s4, &b4, 64, 4),
            &|| x.quantized_matmul(&q8m, &s8, &b8, 64, 8),
            &|| x.gguf_matmul(&q8),
            &|| x.gguf_matmul(&q4k),
            &|| x.gguf_matmul(&q6k),
        ]);
        for ((name, bpw), (min, p25, med)) in names.into_iter().zip(t) {
            let gbs = (N * K) as f64 * bpw / 8.0 / (min * 1e-6) / 1e9;
            println!("  {dt:?} {name:22} {bpw:4.1} bpw  min {min:6.1} us ({gbs:4.0} GB/s)  p25 {p25:6.1}  median {med:6.1}");
        }
    }
}
