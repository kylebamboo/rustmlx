//! Decode throughput of a model directory or .gguf file: a prefill of `context` tokens (default
//! 20), then single-token steps (forward + argmax, evaluated), reporting the median step, its
//! split into graph building and evaluation, GPU time (`alloc::gpu_seconds`), dispatches per
//! step, and a hash of one more step's logits bits (must not change when work is only
//! rescheduled). `--profile` adds a per-kernel-class GPU breakdown of one step; `--trace` also
//! lists that step's dispatches in order (node or fused region, GPU time each).
//!
//! `--attn flash` runs the opt-in flash attention (a different numerical definition: its
//! logits hash differs from the default's).
//!
//! cargo run --release -p rustmlx --example bench_decode -- <model-dir|file.gguf> [steps] [context] [--profile] [--attn flash]

use rustmlx::nn::LlamaModel;
use rustmlx::{Device, Result, alloc};
use std::time::{Duration, Instant};

fn fnv(bits: &[u32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in bits {
        for byte in b.to_le_bytes() {
            h = (h ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
        }
    }
    h
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let trace = args.iter().any(|a| a == "--trace");
    let profile = trace || args.iter().any(|a| a == "--profile");
    // --attn VALUE or --attn=VALUE; any other --flag than --profile is an error
    let attn = match args.iter().position(|a| a == "--attn") {
        Some(i) => args.get(i + 1).map_or(Err(rustmlx::Error::InvalidArgument("--attn needs exact or flash".into())), |v| v.parse())?,
        None => match args.iter().find_map(|a| a.strip_prefix("--attn=")) {
            Some(v) => v.parse()?,
            None => rustmlx::AttnImpl::Exact,
        },
    };
    if let Some(bad) = args.iter().find(|a| a.starts_with("--") && *a != "--profile" && *a != "--trace" && *a != "--attn" && !a.starts_with("--attn=")) {
        eprintln!("unknown flag {bad}");
        std::process::exit(2);
    }
    let attn_value = args.iter().position(|a| a == "--attn").map(|i| i + 1);
    let pos: Vec<&String> = args.iter().enumerate().filter(|&(i, a)| !a.starts_with("--") && Some(i) != attn_value).map(|(_, a)| a).collect();
    let Some(dir) = pos.first() else {
        eprintln!("usage: bench_decode <model-dir|file.gguf> [steps] [context] [--profile] [--trace] [--attn exact|flash]");
        std::process::exit(2);
    };
    let steps: usize = pos.get(1).and_then(|s| s.parse().ok()).unwrap_or(50).max(1);
    let context: u32 = pos.get(2).and_then(|s| s.parse().ok()).unwrap_or(20).max(1);
    // a model directory, or a single .gguf file
    let mut m = if std::path::Path::new(dir.as_str()).extension().is_some_and(|e| e == "gguf") {
        rustmlx::gguf::Gguf::open(dir.as_str(), Device::Gpu)?.load_model()?
    } else {
        LlamaModel::load(dir.as_str(), Device::Gpu)?
    };
    m.attn_impl = attn;
    let mut cache = m.new_cache();
    let prompt: Vec<u32> = (0..context).map(|i| 1000 + i % 5000).collect();
    let t = Instant::now();
    m.forward(&prompt, &mut cache, true)?.try_argmax(-1)?.to_bits()?;
    println!("prefill {} tokens: {:.2?}", prompt.len(), t.elapsed());
    let mut ts: Vec<Duration> = vec![];
    let (mut builds, mut gpus, mut disp, mut bars) = (vec![], vec![], vec![], vec![]);
    for _ in 0..steps {
        let (g0, d0, b0) = (alloc::gpu_seconds(), alloc::dispatches(), alloc::barriers());
        let t = Instant::now();
        let y = m.forward(&[1234], &mut cache, true)?.try_argmax(-1)?;
        builds.push(t.elapsed().as_secs_f64());
        y.to_bits()?;
        ts.push(t.elapsed());
        gpus.push(alloc::gpu_seconds() - g0);
        disp.push((alloc::dispatches() - d0) as f64);
        bars.push((alloc::barriers() - b0) as f64);
    }
    ts.sort();
    let med = ts[ts.len() / 2];
    println!("decode: median {med:.2?}/token ({:.1} tok/s), best {:.2?}", 1.0 / med.as_secs_f64(), ts[0]);
    println!(
        "  per step: graph build {:.2} ms, gpu {:.2} ms, {} dispatches, {} barriers (medians)",
        median(&mut builds) * 1e3,
        median(&mut gpus) * 1e3,
        median(&mut disp),
        median(&mut bars)
    );
    let logits = m.forward(&[1234], &mut cache, true)?;
    println!("  logits hash {:016x}", fnv(&logits.to_bits()?));
    if profile {
        alloc::set_kernel_trace(trace);
        alloc::set_kernel_profile(true);
        let _ = alloc::kernel_profile();
        m.forward(&[1234], &mut cache, true)?.try_argmax(-1)?.to_bits()?;
        alloc::set_kernel_profile(false);
        let tab = alloc::kernel_profile();
        if trace {
            for (i, (detail, t)) in alloc::kernel_trace().iter().enumerate() {
                println!("    #{i:<5} {:>8.1} us  {detail}", t * 1e6);
            }
            alloc::set_kernel_trace(false);
        }
        let total: f64 = tab.iter().map(|e| e.2).sum();
        println!("  profile ({:.2} ms GPU in per-node command buffers):", total * 1e3);
        for (label, n, t) in tab {
            println!("    {label:<22} {n:>5} nodes {:>8.3} ms {:>5.1}%", t * 1e3, 100.0 * t / total);
        }
    }
    Ok(())
}
