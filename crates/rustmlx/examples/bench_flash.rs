#![allow(clippy::unwrap_used, clippy::expect_used)] // example
//! GPU time of one attention call, default (exact) vs opt-in flash, at decode and prefill
//! shapes. Variants interleaved in every repetition (the GPU may be shared): min / median.
//! `cargo run --release -p rustmlx --example bench_flash -- [heads] [kv-heads] [reps] [--depth=8192,32768] [--d=128] [--flash-only] [--fast] [--f32]`
//! `--depth`: instead of the default shapes, a 2048-token prefill chunk (Tq 2048) at each cache
//! depth (Tk = depth + 2048, causal offset = depth), as a chunked long-context prefill runs it.
//! `BENCH_HASH=1`: also print a hash of each shape's flash output bits (a reschedule must keep it).
use reference::rng::Rng;
use rustmlx::{Array, AttnMask, Device, Dtype, alloc::gpu_seconds};

fn main() {
    let all: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<usize> = all.iter().filter_map(|a| a.parse().ok()).collect();
    let (h, hkv, reps) = (args.first().copied().unwrap_or(32), args.get(1).copied().unwrap_or(8), args.get(2).copied().unwrap_or(50));
    let fast = all.iter().any(|a| a == "--fast"); // the Fast-tier T1 kernels (Prim::FastFlashAttention)
    let flash_only = all.iter().any(|a| a == "--flash-only");
    let dt = match all.iter().find_map(|a| a.strip_prefix("--dtype=")) {
        Some("f32") => Dtype::F32,
        Some("f16") => Dtype::F16,
        Some("bf16") => Dtype::BF16,
        Some(x) => panic!("--dtype=f32|bf16|f16, got {x:?}"),
        None if all.iter().any(|a| a == "--f32") => Dtype::F32,
        None => Dtype::BF16,
    };
    let kv_dtypes: Vec<Dtype> = match all.iter().find_map(|a| a.strip_prefix("--kv-dtype=")) {
        Some("all") => vec![Dtype::F32, Dtype::BF16, Dtype::F16],
        Some("f32") => vec![Dtype::F32],
        Some("bf16") => vec![Dtype::BF16],
        Some("f16") => vec![Dtype::F16],
        Some(x) => panic!("--kv-dtype=f32|bf16|f16|all, got {x:?}"),
        None => vec![dt],
    };
    let shapes: Vec<(usize, usize)> = match all.iter().find_map(|a| a.strip_prefix("--depth=")) {
        Some(ds) => {
            let depths: Vec<usize> = ds.split(',').map(|x| x.parse().unwrap_or_else(|_| panic!("--depth= takes comma-separated integers, got {x:?}"))).collect();
            depths.into_iter().map(|d| (2048, d + 2048)).collect()
        }
        None => vec![(1, 64), (1, 512), (1, 2048), (1, 8192), (1, 32768), (512, 512), (2048, 2048)],
    };
    let d: usize = all.iter().find_map(|a| a.strip_prefix("--d=")).map_or(128, |x| x.parse().unwrap_or_else(|_| panic!("--d= takes the head dim, got {x:?}")));
    for kv_dt in kv_dtypes {
        let mut r = Rng::new(1);
        println!("H {h}, Hkv {hkv}, D {d}, Q {dt:?}, KV {kv_dt:?}; GPU microseconds (min / median over {reps})");
        for &(tq, tk) in &shapes {
            let mut mk = |s: &[usize], target_dt: Dtype| {
                let n: usize = s.iter().product();
                let v: Vec<f32> = (0..n).map(|_| r.uniform(-2.0, 2.0)).collect();
                Array::from_slice(&v, s, Device::Gpu).unwrap().astype(target_dt).contiguous()
            };
            let (q, k, v) = (mk(&[1, h, tq, d], dt), mk(&[1, hkv, tk, d], kv_dt), mk(&[1, hkv, tk, d], kv_dt));
            rustmlx::eval(&[&q, &k, &v]).unwrap();
            let mask = AttnMask::Causal { offset: (tk - tq) as u32, window: 0 };
            let scale = 1.0 / (d as f32).sqrt();
            let runs: [&dyn Fn() -> Array; 2] = [&|| Array::attention(&q, &k, &v, scale, mask), &|| if fast { Array::try_fast_flash_attention(&q, &k, &v, scale, mask).unwrap() } else { Array::flash_attention(&q, &k, &v, scale, mask) }];
            let mut t = [vec![], vec![]];
            for rep in 0..reps + 2 {
                for (i, run) in runs.iter().enumerate() {
                    if flash_only && i == 0 {
                        continue;
                    }
                    let y = run();
                    let g0 = gpu_seconds();
                    y.eval().unwrap();
                    if rep == 0 && i == 1 && std::env::var_os("BENCH_HASH").is_some() {
                        let g1 = gpu_seconds();
                        let h = y.to_bits().unwrap().iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3));
                        println!("  flash bits hash Tq {tq} Tk {tk}: {h:016x} ({:.0} us)", (g1 - g0) * 1e6);
                    }
                    if rep >= 2 {
                        t[i].push((gpu_seconds() - g0) * 1e6);
                    }
                }
            }
            let s = |v: &mut Vec<f64>| {
                if v.is_empty() {
                    return "       -".to_string();
                }
                v.sort_by(f64::total_cmp);
                format!("{:8.1} / {:8.1}", v[0], v[v.len() / 2])
            };
            // causal FLOPs of the chunk: 4 D per visible (row, key) pair
            let pairs = (0..tq).map(|i| (tk - tq + i + 1) as f64).sum::<f64>() * h as f64;
            let tflops = |v: &[f64]| v.first().map_or(0.0, |&us| 4.0 * d as f64 * pairs / (us * 1e-6) / 1e12);
            println!("Tq {tq:5} Tk {tk:6}: exact {}   flash {}   ({:.2} / {:.2} TFLOP/s at min)", s(&mut t[0]), s(&mut t[1]), tflops(&t[0]), tflops(&t[1]));
        }
    }
}
