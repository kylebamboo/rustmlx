#![allow(clippy::unwrap_used, clippy::expect_used)] // example
//! Bucketed MoE prefill GEMM (`ExecMode::Fast` `t1_moe_gguf_mm*`): GPU time per call for Qwen4-shaped
//! expert stacks (256 experts, top-8 routing, 512 tokens). Random routing, optionally skewed.
//! `cargo run --release -p rustmlx --example bench_moe_mm -- [tokens=512] [reps=30] [q6k|q8_0|q4k] [skew=1.0]`
//! Four weight stacks are rotated per call so the experts come from DRAM, not the cache (as in a real
//! forward, where every layer has its own). `skew` 1 is uniform routing; larger values concentrate tokens on low expert ids (`u^skew`).
use reference::rng::Rng;
use rustmlx::{Array, Device, GgufFormat, GgufWeight, alloc::gpu_seconds};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let t: usize = args.first().and_then(|s| s.parse().ok()).unwrap_or(512);
    let reps: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(30);
    let fmt = match args.get(2).map(String::as_str) {
        Some("q8_0") => GgufFormat::Q8_0,
        Some("q4k") => GgufFormat::Q4K,
        _ => GgufFormat::Q6K,
    };
    let skew: f32 = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(1.0);
    let (e, kk) = (256usize, 8usize);
    let mut r = Rng::new(7);
    for (label, n, k) in [("gate/up", 512usize, 2048usize), ("down", 2048, 512), ("tiny (bucket only)", 64, 256)] {
        let nb = e * n * k / fmt.block_elems();
        let mut raw = Vec::with_capacity(nb * fmt.block_bytes());
        for _ in 0..nb {
            let mut b: Vec<u8> = (0..fmt.block_bytes()).map(|_| r.next_u32() as u8).collect();
            let off: &[usize] = match fmt {
                GgufFormat::Q6K => &[208],
                GgufFormat::Q4K => &[0, 2],
                _ => &[0],
            };
            for &o in off {
                b[o..o + 2].copy_from_slice(&(0x2000u16 | (r.next_u32() & 0x3ff) as u16).to_le_bytes());
            }
            raw.extend(b);
        }
        let ws: Vec<GgufWeight> = (0..4)
            .map(|c| {
                let mut r2 = raw.clone();
                r2.rotate_left(c * 4096);
                GgufWeight::from_blocks(&r2, fmt, &[e, n, k], Device::Gpu).unwrap()
            })
            .collect();
        // 8 distinct experts per token, popularity skewed by `u^skew`
        let mut idx = Vec::with_capacity(t * kk);
        for _ in 0..t {
            let mut row: Vec<u32> = Vec::new();
            while row.len() < kk {
                let u = r.uniform(0.0, 1.0);
                let ex = (u.powf(skew) * e as f32) as u32 % e as u32;
                if !row.contains(&ex) {
                    row.push(ex);
                }
            }
            row.sort_unstable();
            idx.extend(row);
        }
        let idx = Array::from_indices(&idx, &[t, kk], Device::Gpu).unwrap();
        let xv: Vec<f32> = (0..t * kk * k).map(|_| r.uniform(-1.0, 1.0)).collect();
        let x = Array::from_slice(&xv, &[t, kk, k], Device::Gpu).unwrap();
        x.eval().unwrap();
        let run = |c: usize| x.try_fast_gather_gguf_matmul(&idx, &ws[c % 4]).unwrap();
        run(0).eval().unwrap();
        let mut ts: Vec<f64> = (0..reps)
            .map(|c| {
                let y = run(c);
                let g0 = gpu_seconds();
                y.eval().unwrap();
                (gpu_seconds() - g0) * 1e6
            })
            .collect();
        ts.sort_by(f64::total_cmp);
        let flop = 2.0 * (t * kk * n * k) as f64;
        println!("{label:8} {} t={t} E={e} N={n} K={k}: min {:7.1} us ({:5.2} TFLOP/s useful)  median {:7.1} us", fmt.name(), ts[0], flop / ts[0] / 1e6, ts[reps / 2]);
    }
}
