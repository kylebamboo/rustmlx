//! GPU time of one decode-attention call (Qwen3-VL-4B shapes: 32 query heads, 8 KV heads,
//! head_dim 128, bf16) over a cache of N keys: the full cache's `attention`, the KV-cache kernels
//! over the same dense rows, over 8-bit rows, and a window of N keys inside a ring.
//!
//! cargo run --release -p rustmlx --example bench_kv_attention -- [N,N,...] [reps]

use rustmlx::kvcache::{KvLayout, KvQuant};
use rustmlx::{Array, AttnMask, Device, Dtype, Result, alloc};

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let ns: Vec<usize> = args.first().map_or_else(|| vec![8192, 32768], |s| s.split(',').filter_map(|x| x.parse().ok()).collect());
    let reps: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(30);
    let (h, hkv, d) = (32, 8, 128);
    let scale = 1.0 / (d as f32).sqrt();
    for n in ns {
        let mk = |len: usize, seed: u32| -> Result<Array> {
            let v: Vec<f32> = (0..len).map(|i| ((i as u32).wrapping_mul(2654435761).wrapping_add(seed) >> 8) as f32 / 16777216.0 - 0.5).collect();
            Array::from_slice(&v, &[len], Device::Gpu)?.try_astype(Dtype::BF16)
        };
        let k = mk(hkv * n * d, 1)?.try_reshape(&[1, hkv, n, d])?;
        let v = mk(hkv * n * d, 2)?.try_reshape(&[1, hkv, n, d])?;
        let q = mk(h * d, 3)?.try_reshape(&[1, h, 1, d])?;
        let (kq, vq) = (k.try_kv_quantize(KvQuant::Q8)?, v.try_kv_quantize(KvQuant::Q8)?);
        rustmlx::eval(&[&k, &v, &q, &kq, &vq])?;
        let p = (n - 1) as u32;
        let ring = KvLayout { sinks: 4, window: (n - 4 - 512) as u32, ring: (n - 4) as u32 };
        let time = |f: &dyn Fn() -> Result<Array>| -> Result<f64> {
            f()?.eval()?;
            let mut best = f64::MAX;
            for _ in 0..reps {
                let g0 = alloc::gpu_seconds();
                f()?.eval()?;
                best = best.min(alloc::gpu_seconds() - g0);
            }
            Ok(best * 1e3)
        };
        let full = time(&|| Array::try_attention(&q, &k, &v, scale, AttnMask::Causal { offset: p, window: 0 }))?;
        let kvd = time(&|| Array::try_kv_attention(&q, &k, &v, scale, p, KvLayout::FULL, None))?;
        let kv8 = time(&|| Array::try_kv_attention(&q, &kq, &vq, scale, p, KvLayout::FULL, Some(KvQuant::Q8)))?;
        let win = time(&|| Array::try_kv_attention(&q, &k, &v, scale, p + 1000, ring, None))?;
        let win8 = time(&|| Array::try_kv_attention(&q, &kq, &vq, scale, p + 1000, ring, Some(KvQuant::Q8)))?;
        println!(
            "N {n}: attention {full:.3} ms | kv dense {kvd:.3} ms | kv q8 {kv8:.3} ms | window ring dense {win:.3} ms | window ring q8 {win8:.3} ms (best of {reps}, GPU time, one layer)"
        );
    }
    Ok(())
}
