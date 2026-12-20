#![allow(clippy::unwrap_used, clippy::expect_used)] // example
//! Muse-Glimmer decode shapes on synthetic weights: GGUF (default Q4_K) matvec GPU time and GB/s per projection
//! (Fast tier, f32 activations) and one decode-attention call (2 KV heads, 32 query heads, D = 128).
//! Each matvec cycles through a ring of distinct weights (about 1.5 GB per shape, so the system cache
//! never holds the next one: cold-weight GB/s, comparable to a decode step). Min GPU time of `reps`
//! (default 200) calls, so a shared GPU adds little noise to the minimum.
//! `cargo run --release -p rustmlx --example bench_muse_decode -- [reps] [muse|qwen3] [q4k|q6k|q5k|q8_0|q4_0|q5_0|iq4nl|iq4xs|mxfp4|nvfp4|q1_0|q2_0|ptq1_0] [gptoss]`
//! `[reps] moe <format> [gptoss]` times the gathered expert matvec instead (gptoss: gpt-oss-20b's 32 experts of 2880 x 2880, 4 slots)
use reference::rng::Rng;
use rustmlx::{Array, AttnImpl, AttnMask, Device, Dtype, GgufFormat, GgufWeight, alloc::gpu_seconds};

fn best_us(reps: usize, f: &dyn Fn() -> Array) -> f64 {
    f().eval().unwrap();
    let mut best = f64::MAX;
    for _ in 0..reps {
        let y = f();
        let g0 = gpu_seconds();
        y.eval().unwrap();
        best = best.min(gpu_seconds() - g0);
    }
    best * 1e6
}

/// The format named on the command line (default Q4_K) and the byte offsets of its f16 scale fields.
fn parse_fmt(name: &str) -> (GgufFormat, &'static [usize]) {
    match name.to_ascii_lowercase().as_str() {
        "q6k" | "q6_k" => (GgufFormat::Q6K, &[208]),
        "q5k" | "q5_k" => (GgufFormat::Q5K, &[0, 2]),
        "q8_0" | "q80" => (GgufFormat::Q8_0, &[0]),
        "q4_0" | "q40" => (GgufFormat::Q4_0, &[0]),
        "q5_0" | "q50" => (GgufFormat::Q5_0, &[0]),
        "iq4nl" | "iq4_nl" => (GgufFormat::IQ4NL, &[0]),
        "iq4xs" | "iq4_xs" => (GgufFormat::IQ4XS, &[0]),
        "mxfp4" => (GgufFormat::MXFP4, &[]),
        "nvfp4" => (GgufFormat::NVFP4, &[]),
        "q1_0" => (GgufFormat::Q1_0, &[0]),
        "q2_0" => (GgufFormat::Q2_0, &[0]),
        "ptq1_0" => (GgufFormat::PTQ1_0, &[26]),
        "q2k" | "q2_k" => (GgufFormat::Q2K, &[80, 82]),
        "q3k" | "q3_k" => (GgufFormat::Q3K, &[108]),
        _ => (GgufFormat::Q4K, &[0, 2]),
    }
}

/// Random blocks of `fmt` for `[n, k]` with finite f16 scale fields at `d_offs` (MXFP4: a mid-range exponent byte).
fn quant_raw(fmt: GgufFormat, d_offs: &[usize], n: usize, k: usize, r: &mut Rng) -> Vec<u8> {
    let nb = n * k / fmt.block_elems();
    let mut raw = Vec::with_capacity(nb * fmt.block_bytes());
    for _ in 0..nb {
        let mut b: Vec<u8> = (0..fmt.block_bytes()).map(|_| r.next_u32() as u8).collect();
        for &o in d_offs {
            let d: u16 = 0x2000 | (r.next_u32() & 0x3ff) as u16;
            b[o..o + 2].copy_from_slice(&d.to_le_bytes());
        }
        if fmt == GgufFormat::MXFP4 {
            b[0] = 118 + (r.next_u32() % 8) as u8;
        }
        if fmt == GgufFormat::NVFP4 {
            (0..4).for_each(|i| b[i] = 0x34 + (r.next_u32() % 12) as u8); // UE4M3 scales 2^-3 .. 2^0
        }
        raw.extend(b);
    }
    raw
}

/// Gathered expert matvec at decode (T1 `t1_moe_gguf_qmv`, and the bucketed kernels at 16 rows): E = 64 experts of
/// 1536 x 2048, 8 slots per token, a ring of distinct stacks; min GPU time of `reps`.
fn moe_gather(fmt: GgufFormat, d_offs: &[usize], reps: usize, r: &mut Rng) {
    // default: 64 experts of 1536 x 2048, 8 slots; `gptoss` (4th argument): gpt-oss-20b, 32 experts of 2880 x 2880, 4 slots
    let (e, n, k, slots) = if std::env::args().nth(4).as_deref() == Some("gptoss") { (32usize, 2880usize, 2880usize, 4usize) } else { (64usize, 1536usize, 2048usize, 8usize) };
    let raw = quant_raw(fmt, d_offs, e * n, k, r);
    // a ring whose touched experts (up to 4 tokens x `slots`) total about 500 MB, so the system cache never holds the next call's weights
    let touched = raw.len() as f64 * ((slots * 4) as f64 / e as f64).min(1.0);
    let ring = ((5e8 / touched) as usize).clamp(2, 48);
    let ws: Vec<GgufWeight> = (0..ring).map(|_| GgufWeight::from_blocks(&raw, fmt, &[e, n, k], Device::Gpu).unwrap()).collect();
    drop(raw);
    for t in [1usize, 4] {
        let xv: Vec<f32> = (0..t * slots * k).map(|_| r.uniform(-1.0, 1.0)).collect();
        let x = Array::from_slice(&xv, &[t, slots, k], Device::Gpu).unwrap();
        let iv: Vec<u32> = (0..t * slots).map(|i| ((i * 13 + 5) % e) as u32).collect();
        let idx = Array::from_indices(&iv, &[t, slots], Device::Gpu).unwrap();
        let call = |w: &GgufWeight, w2: &GgufWeight, act: bool| if act { x.try_fast_gather_gguf_swiglu(&idx, w, w2).unwrap() } else { x.try_fast_gather_gguf_matmul(&idx, w).unwrap() };
        for act in [false, true] {
            let t0 = std::time::Instant::now();
            let mut i = 0;
            while t0.elapsed().as_secs_f64() < 1.0 {
                call(&ws[i % ring], &ws[(i + 1) % ring], act).eval().unwrap();
                i += 1;
            }
            let mut best = f64::MAX;
            for i in 0..reps.max(ring) {
                let y = call(&ws[i % ring], &ws[(i + 1) % ring], act);
                let g0 = gpu_seconds();
                y.eval().unwrap();
                best = best.min(gpu_seconds() - g0);
            }
            let bytes = (t * slots * n * k) as f64 * fmt.block_bytes() as f64 / fmt.block_elems() as f64 * if act { 2.0 } else { 1.0 };
            println!("  moe {fmt:?} rows {:2} {}: {:7.1} us {:5.0} GB/s", t * slots, if act { "gate+up+swiglu" } else { "down         " }, best * 1e6, bytes / best / 1e9);
        }
    }
}

fn main() {
    let reps: usize = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(200).max(1);
    let mut r = Rng::new(7);
    let (fmt, d_offs) = parse_fmt(&std::env::args().nth(3).unwrap_or_default());
    if std::env::args().nth(2).as_deref() == Some("moe") {
        return moe_gather(fmt, d_offs, reps, &mut r);
    }
    println!("{fmt:?} decode matvec, Fast tier, f32 x, cold weights (ring of distinct copies), min GPU us over {reps} reps");
    // `qwen3` as the second argument: the Qwen3-8B Q4_K_M decode shapes instead of Muse Glimmer's
    let shapes: &[(&str, usize, usize, bool)] = if std::env::args().nth(2).as_deref() == Some("qwen3") {
        &[("qkv 6144x4096", 6144, 4096, false), ("o 4096x4096", 4096, 4096, false), ("gate/up+act 2x12288x4096", 12288, 4096, true), ("down 4096x12288", 4096, 12288, false), ("lm_head 151936x4096", 151936, 4096, false)]
    } else {
        &[("qkv+gate 8704x6656", 8704, 6656, false), ("o 6656x4096", 6656, 4096, false), ("gate/up+act 2x19968x6656", 19968, 6656, true), ("down 6656x19968", 6656, 19968, false), ("lm_head 202048x6656", 202048, 6656, false)]
    };
    for &(name, n, k, act) in shapes {
        let rows = if act { 2 * n } else { n };
        let raw = quant_raw(fmt, d_offs, rows, k, &mut r);
        let ring = (1_500_000_000 / raw.len()).clamp(2, 40);
        let ws: Vec<GgufWeight> = (0..ring).map(|_| GgufWeight::from_blocks(&raw, fmt, &[rows, k], Device::Gpu).unwrap()).collect();
        drop(raw);
        let xv: Vec<f32> = (0..k).map(|_| r.uniform(-1.0, 1.0)).collect();
        let x = Array::from_slice(&xv, &[1, k], Device::Gpu).unwrap();
        x.eval().unwrap();
        let call = |w: &GgufWeight| if act { x.try_fast_gguf_act(w, false).unwrap() } else { x.try_fast_gguf_matmul(w).unwrap() };
        // keep the GPU busy for a second first: after idle it runs at a low clock that sparse single dispatches never leave
        let t0 = std::time::Instant::now();
        let mut i = 0;
        while t0.elapsed().as_secs_f64() < 1.0 {
            call(&ws[i % ring]).eval().unwrap();
            i += 1;
        }
        let mut best = f64::MAX;
        for i in 0..reps.max(ring) {
            let y = call(&ws[i % ring]);
            let g0 = gpu_seconds();
            y.eval().unwrap();
            best = best.min(gpu_seconds() - g0);
        }
        let us = best * 1e6;
        let gbs = (rows * k) as f64 * fmt.block_bytes() as f64 / fmt.block_elems() as f64 / (us * 1e-6) / 1e9;
        println!("  {name:26} {us:8.1} us  {gbs:5.0} GB/s  (ring of {ring})");
        let y = call(&ws[0]).to_vec().unwrap();
        let chk: f64 = y.iter().map(|v| f64::from(v.abs())).sum();
        println!("    check: y[0..3] {:?} sum|y| {chk:.4}", &y[..3]);
    }
    if fmt != GgufFormat::Q4K {
        return; // attention does not depend on the weight format
    }
    println!("decode attention, q [1,32,1,128] f32, K/V bf16 [1,2,n,128], min GPU us");
    let (h, hkv, d) = (32usize, 2usize, 128usize);
    let mk = |len: usize, dt: Dtype, r: &mut Rng| {
        let v: Vec<f32> = (0..len).map(|_| r.uniform(-1.0, 1.0)).collect();
        Array::from_slice(&v, &[len], Device::Gpu).unwrap().astype(dt)
    };
    for n in [64usize, 128, 255, 256, 1024, 2048, 8192] {
        let q = mk(h * d, Dtype::F32, &mut r).reshape(&[1, h, 1, d]);
        let k = mk(hkv * n * d, Dtype::BF16, &mut r).reshape(&[1, hkv, n, d]);
        let v = mk(hkv * n * d, Dtype::BF16, &mut r).reshape(&[1, hkv, n, d]);
        rustmlx::eval(&[&q, &k, &v]).unwrap();
        let mask = AttnMask::Causal { offset: (n - 1) as u32, window: 0 };
        let generic = best_us(reps, &|| AttnImpl::Flash.attend(&q, &k, &v, 0.088, mask).unwrap());
        let t1 = best_us(reps, &|| Array::try_fast_flash_attention(&q, &k, &v, 0.088, mask).unwrap());
        println!("  n {n:5}: generic flash {generic:7.1} us   t1 split-k {t1:7.1} us");
    }
}
