//! One MLA decode attention call (T_q = 1) on synthetic data, Exact (T2) against Fast (T1 split-K),
//! at several key counts: GPU time per call (`alloc::gpu_seconds`) and the latent bytes read per
//! second, taking the latent once (`tk * dk` f16 elements; the Exact kernels read it twice). Each call reads a
//! different latent out of a rotating set (>= 256 MB), so it streams from DRAM like a decode step.
//!
//! cargo run --release -p rustmlx --example bench_mla -- [heads dk dv] [keys,comma,separated] [reps]
//!   GLM-4.7-Flash: 20 576 512     Mistral Small 4: 32 320 256     (defaults: GLM, 64,2048,8192,32768)
//! BENCH_MLA_FAST_ONLY=1 skips the (slow) Exact kernel. Each call prints the median and the minimum GPU time.

use rustmlx::{Device, Dtype, Result, alloc};

#[allow(dead_code)]
fn main() -> Result<()> {
    run_cli(std::env::args().skip(1).collect())
}

pub fn run_cli(args: Vec<String>) -> Result<()> {
    let num = |i: usize, d: usize| args.get(i).and_then(|s| s.parse().ok()).unwrap_or(d);
    let (h, dk, dv) = (num(0, 20), num(1, 576), num(2, 512));
    let keys: Vec<usize> = args.get(3).map_or(vec![64, 2048, 8192, 32768], |s| s.split(',').filter_map(|p| p.parse().ok()).collect());
    let reps = num(4, 30);
    if keys.is_empty() || keys.contains(&0) || reps == 0 || h == 0 || dk == 0 || dv == 0 || dv > dk {
        eprintln!("usage: bench_mla [heads dk dv] [keys,comma,separated] [reps]: all counts must be >= 1 and dv <= dk");
        std::process::exit(2);
    }
    let rng = |n: usize, seed: u32| -> Vec<f32> { (0..n as u32).map(|i| (i.wrapping_mul(2654435761).wrapping_add(seed) >> 9) as f32 / (1u32 << 23) as f32 - 0.5).collect() };
    let q = Array32::q(&rng(h * dk, 1), h, dk)?;
    // warm the GPU clock for about a second
    let kv0 = Array32::kv(&rng(2048 * dk, 2), 2048, dk)?;
    let t = std::time::Instant::now();
    while t.elapsed().as_secs_f64() < 1.0 {
        q.try_fast_mla_attention(&kv0, dv, 0.07, 2047, true)?.eval()?;
    }
    println!("heads {h} dk {dk} dv {dv}, f32 q, f16 latent, {reps} calls each (median GPU us, latent GB/s)");
    for &tk in &keys {
        // enough distinct latents (>= 256 MB) that every call streams from DRAM, as a decode step does
        // (it reads one layer's cache out of 47, never the one it just read)
        let copies = (256usize << 20).div_ceil(tk * dk * 2).clamp(1, 4096);
        let kvs = (0..copies).map(|c| Array32::kv(&rng(tk * dk, 3 + c as u32), tk, dk)).collect::<Result<Vec<_>>>()?;
        let mut row = format!("tk {tk:>6}:");
        for fast in [false, true] {
            if !fast && std::env::var_os("BENCH_MLA_FAST_ONLY").is_some() {
                continue;
            }
            let mut us = vec![];
            for rep in 0..reps {
                let kv = &kvs[rep % copies];
                let g0 = alloc::gpu_seconds();
                if fast { q.try_fast_mla_attention(kv, dv, 0.07, tk - 1, true)? } else { q.try_mla_attention(kv, dv, 0.07, tk - 1, true)? }.eval()?;
                us.push((alloc::gpu_seconds() - g0) * 1e6);
            }
            us.sort_by(f64::total_cmp);
            let m = us[us.len() / 2];
            row += &format!("  {} {m:8.1} us (min {:7.1}) {:6.1} GB/s", if fast { "fast" } else { "exact" }, us[0], (tk * dk * 2) as f64 / (m * 1e-6) / 1e9);
        }
        println!("{row}");
    }
    Ok(())
}

struct Array32;
impl Array32 {
    fn q(d: &[f32], h: usize, dk: usize) -> Result<rustmlx::Array> {
        rustmlx::Array::from_slice(d, &[1, h, 1, dk], Device::Gpu)
    }
    fn kv(d: &[f32], tk: usize, dk: usize) -> Result<rustmlx::Array> {
        rustmlx::Array::from_slice(d, &[1, 1, tk, dk], Device::Gpu)?.try_astype(Dtype::F16)?.try_contiguous()
    }
}
