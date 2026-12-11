#![allow(clippy::unwrap_used, clippy::expect_used)] // example
//! GPU time of one attention call, default (exact) vs opt-in flash, at decode and prefill
//! shapes. Variants interleaved in every repetition (the GPU may be shared): min / median.
//! `cargo run --release -p rustmlx --example bench_flash -- [heads] [kv-heads] [reps]`
use reference::rng::Rng;
use rustmlx::{Array, AttnMask, Device, Dtype, alloc::gpu_seconds};

fn main() {
    let args: Vec<usize> = std::env::args().skip(1).filter_map(|a| a.parse().ok()).collect();
    let (h, hkv, reps) = (args.first().copied().unwrap_or(32), args.get(1).copied().unwrap_or(8), args.get(2).copied().unwrap_or(50));
    let d = 128;
    let mut r = Rng::new(1);
    println!("H {h}, Hkv {hkv}, D {d}, bf16; GPU microseconds (min / median over {reps})");
    for (tq, tk) in [(1usize, 64usize), (1, 512), (1, 2048), (1, 8192), (512, 512), (2048, 2048)] {
        let mut mk = |s: &[usize]| {
            let n: usize = s.iter().product();
            let v: Vec<f32> = (0..n).map(|_| r.uniform(-2.0, 2.0)).collect();
            Array::from_slice(&v, s, Device::Gpu).unwrap().astype(Dtype::BF16).contiguous()
        };
        let (q, k, v) = (mk(&[1, h, tq, d]), mk(&[1, hkv, tk, d]), mk(&[1, hkv, tk, d]));
        rustmlx::eval(&[&q, &k, &v]).unwrap();
        let mask = AttnMask::Causal { offset: (tk - tq) as u32, window: 0 };
        let scale = 1.0 / (d as f32).sqrt();
        let runs: [&dyn Fn() -> Array; 2] = [&|| Array::attention(&q, &k, &v, scale, mask), &|| Array::flash_attention(&q, &k, &v, scale, mask)];
        let mut t = [vec![], vec![]];
        for rep in 0..reps + 2 {
            for (i, run) in runs.iter().enumerate() {
                let y = run();
                let g0 = gpu_seconds();
                y.eval().unwrap();
                if rep >= 2 {
                    t[i].push((gpu_seconds() - g0) * 1e6);
                }
            }
        }
        let s = |v: &mut Vec<f64>| {
            v.sort_by(f64::total_cmp);
            format!("{:8.1} / {:8.1}", v[0], v[v.len() / 2])
        };
        println!("Tq {tq:5} Tk {tk:5}: exact {}   flash {}", s(&mut t[0]), s(&mut t[1]));
    }
}
