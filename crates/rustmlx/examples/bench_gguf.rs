#![allow(clippy::unwrap_used, clippy::expect_used)] // example
//! Decode matvec (1 x 4096 @ 4096 x 4096) GPU time: every GGUF format vs MLX affine 4/8-bit.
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

/// Random blocks with every f16 field (d, dmin, m) set to ~2^-7 (finite).
fn raw_blocks(fmt: GgufFormat, r: &mut Rng) -> Vec<u8> {
    let fields: &[usize] = match fmt {
        GgufFormat::Q6K => &[208],
        GgufFormat::Q3K => &[108],
        GgufFormat::Q2K => &[80, 82],
        GgufFormat::Q4K | GgufFormat::Q5K | GgufFormat::Q4_1 | GgufFormat::Q5_1 => &[0, 2],
        _ => &[0],
    };
    let nb = N * K / fmt.block_elems();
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

/// Bits per weight of the repacked planes (`qs` words + meta).
fn bpw(fmt: GgufFormat) -> f64 {
    let bytes = 4 * fmt.block_elems() / fmt.per_word() + fmt.meta_dtype().size() * fmt.meta_per_block();
    (8 * bytes) as f64 / fmt.block_elems() as f64
}

fn main() {
    let mut r = Rng::new(1);
    let xv: Vec<f32> = (0..K).map(|_| r.uniform(-1.0, 1.0)).collect();
    let wv: Vec<f32> = (0..N * K).map(|_| r.uniform(-0.05, 0.05)).collect();
    let gg: Vec<GgufWeight> = GgufFormat::ALL.iter().map(|&f| GgufWeight::from_blocks(&raw_blocks(f, &mut r), f, &[N, K], Device::Gpu).unwrap()).collect();
    println!("decode matvec 1x{K} @ {K}x{N}, GPU time over {REPS} interleaved reps (shared GPU: noisy)");
    for dt in [Dtype::BF16, Dtype::F32] {
        let x = Array::from_slice(&xv, &[1, K], Device::Gpu).unwrap().astype(dt);
        x.eval().unwrap();
        let w = Array::from_slice(&wv, &[N, K], Device::Gpu).unwrap().astype(dt);
        let (q4, s4, b4) = rustmlx::quantize(&w, 64, 4).unwrap();
        let (q8m, s8, b8) = rustmlx::quantize(&w, 64, 8).unwrap();
        rustmlx::eval(&[&x, &q4, &s4, &b4, &q8m, &s8, &b8]).unwrap();
        // bits per weight incl. scales (16-bit scale + bias per 64 for MLX)
        let mut names = vec![("MLX affine 4-bit g64".to_string(), 4.5), ("MLX affine 8-bit g64".to_string(), 8.5)];
        names.extend(GgufFormat::ALL.iter().map(|&f| (format!("GGUF {}", f.name()), bpw(f))));
        let mut runs: Vec<Box<dyn Fn() -> Array + '_>> = vec![Box::new(|| x.quantized_matmul(&q4, &s4, &b4, 64, 4)), Box::new(|| x.quantized_matmul(&q8m, &s8, &b8, 64, 8))];
        for g in &gg {
            runs.push(Box::new(|| x.gguf_matmul(g)));
        }
        let refs: Vec<&dyn Fn() -> Array> = runs.iter().map(|b| b.as_ref()).collect();
        for ((name, bpw), (min, p25, med)) in names.into_iter().zip(time_us(&refs)) {
            let gbs = (N * K) as f64 * bpw / 8.0 / (min * 1e-6) / 1e9;
            println!("  {dt:?} {name:22} {bpw:5.3} bpw  min {min:6.1} us ({gbs:4.0} GB/s)  p25 {p25:6.1}  median {med:6.1}");
        }
    }
}
