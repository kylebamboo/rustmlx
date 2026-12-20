#![allow(clippy::unwrap_used, clippy::expect_used)] // example
//! Prefill GEMM (`ExecMode::Fast` fused GGUF `simdgroup_matrix` kernel) GPU time per call and
//! TFLOP/s for the weight shapes of a model. One eval per timed call, min and median over reps.
//! `cargo run --release -p rustmlx --example bench_gguf_mm -- [M=512] [reps=50] [shape filter] [f32|f16|bf16]`
//! Shapes are `format N K`, listed in `SHAPES` (Qwen4 35B-A3B dense weights).
use reference::rng::Rng;
use rustmlx::{Array, Device, Dtype, GgufFormat, GgufWeight, alloc::gpu_seconds};

/// (label, format, N, K): the Qwen4 UD-Q6_K_XL prefill GEMMs.
const SHAPES: &[(&str, GgufFormat, usize, usize)] = &[
    ("gdn qkv+gate", GgufFormat::Q8_0, 12288, 2048),
    ("gdn out / attn o", GgufFormat::Q8_0, 2048, 4096),
    ("attn q", GgufFormat::Q8_0, 8192, 2048),
    ("shexp gate/up", GgufFormat::Q8_0, 512, 2048),
    ("shexp down", GgufFormat::Q8_0, 2048, 512),
    ("hc inject", GgufFormat::Q8_0, 260, 8192),
    ("hc up", GgufFormat::Q8_0, 8192, 256),
    ("moe-sized Q6_K", GgufFormat::Q6K, 512, 2048),
    ("mid N512 K4096", GgufFormat::Q8_0, 512, 4096),
    ("mid N1024 K4096", GgufFormat::Q8_0, 1024, 4096),
    ("mid N1920 K4096", GgufFormat::Q8_0, 1920, 4096),
    ("mid N1920 K8192", GgufFormat::Q8_0, 1920, 8192),
    ("qwen3-8b gate+up Q4_K", GgufFormat::Q4K, 24576, 4096),
    ("qwen3-8b down Q4_K", GgufFormat::Q4K, 4096, 12288),
    ("qwen3-8b o Q4_K", GgufFormat::Q4K, 4096, 4096),
    ("qwen3-8b gate+up Q8_0", GgufFormat::Q8_0, 24576, 4096),
    ("qwen3-8b gate+up Q5_0", GgufFormat::Q5_0, 24576, 4096),
];

/// (label, N, K): dense F32 weights of the same model (`x @ w`, `w [K, N]`).
const DENSE: &[(&str, usize, usize)] = &[("dense shexp gate", 1, 2048), ("dense router", 256, 2048), ("dense small", 128, 2048), ("dense mid N448 K2048", 448, 2048), ("dense mid N1024 K2048", 1024, 2048), ("dense big", 4096, 4096)];

fn raw_blocks(fmt: GgufFormat, n: usize, k: usize, r: &mut Rng) -> Vec<u8> {
    let fields: &[usize] = match fmt {
        GgufFormat::Q6K => &[208],
        GgufFormat::Q4K | GgufFormat::Q5K => &[0, 2],
        _ => &[0],
    };
    let nb = n * k / fmt.block_elems();
    let mut raw = Vec::with_capacity(nb * fmt.block_bytes());
    for _ in 0..nb {
        let mut b: Vec<u8> = (0..fmt.block_bytes()).map(|_| r.next_u32() as u8).collect();
        for &o in fields {
            let d: u16 = 0x2000 | (r.next_u32() & 0x3ff) as u16;
            b[o..o + 2].copy_from_slice(&d.to_le_bytes());
        }
        raw.extend(b);
    }
    raw
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let m: usize = args.first().and_then(|s| s.parse().ok()).unwrap_or(512);
    let reps: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(50);
    let filter = args.get(2).cloned().unwrap_or_default();
    let dt = match args.get(3).map(String::as_str) {
        Some("f16") => Dtype::F16,
        Some("bf16") => Dtype::BF16,
        _ => Dtype::F32,
    };
    let mut r = Rng::new(1);
    let xv: Vec<f32> = (0..m * 8192).map(|_| r.uniform(-1.0, 1.0)).collect();
    // warm the GPU clock
    let warm = Array::from_slice(&xv[..m * 2048], &[m, 2048], Device::Gpu).unwrap();
    let ww = GgufWeight::from_blocks(&raw_blocks(GgufFormat::Q8_0, 4096, 2048, &mut r), GgufFormat::Q8_0, &[4096, 2048], Device::Gpu).unwrap();
    let t0 = std::time::Instant::now();
    while t0.elapsed().as_secs_f64() < 1.0 {
        warm.try_fast_gguf_matmul(&ww).unwrap().eval().unwrap();
    }
    for &(label, fmt, n, k) in SHAPES.iter().filter(|s| s.0.contains(&filter)) {
        let w = GgufWeight::from_blocks(&raw_blocks(fmt, n, k, &mut r), fmt, &[n, k], Device::Gpu).unwrap();
        let x = Array::from_slice(&xv[..m * k], &[1, m, k], Device::Gpu).unwrap().astype(dt);
        x.eval().unwrap();
        let run = || x.try_fast_gguf_matmul(&w).unwrap();
        run().eval().unwrap();
        let mut t: Vec<f64> = (0..reps)
            .map(|_| {
                let y = run();
                let g0 = gpu_seconds();
                y.eval().unwrap();
                (gpu_seconds() - g0) * 1e6
            })
            .collect();
        t.sort_by(f64::total_cmp);
        let flop = 2.0 * (m * n * k) as f64;
        println!("{label:18} {} {dt:?} M={m} N={n:>5} K={k:>5}: min {:7.1} us ({:5.2} TFLOP/s)  median {:7.1} us", fmt.name(), t[0], flop / t[0] / 1e6, t[reps / 2]);
    }
    for &(label, n, k) in DENSE.iter().filter(|s| s.0.contains(&filter)) {
        let wv: Vec<f32> = (0..k * n).map(|_| r.uniform(-0.05, 0.05)).collect();
        let w = Array::from_slice(&wv, &[k, n], Device::Gpu).unwrap();
        let x = Array::from_slice(&xv[..m * k], &[m, k], Device::Gpu).unwrap().astype(dt);
        let run = || x.try_fast_matmul(&w.astype(dt)).unwrap();
        w.eval().unwrap();
        run().eval().unwrap();
        let mut t: Vec<f64> = (0..reps)
            .map(|_| {
                let y = run();
                let g0 = gpu_seconds();
                y.eval().unwrap();
                (gpu_seconds() - g0) * 1e6
            })
            .collect();
        t.sort_by(f64::total_cmp);
        let flop = 2.0 * (m * n * k) as f64;
        println!("{label:18} dense {dt:?} M={m} N={n:>5} K={k:>5}: min {:7.1} us ({:5.2} TFLOP/s)  median {:7.1} us", t[0], flop / t[0] / 1e6, t[reps / 2]);
    }
}
