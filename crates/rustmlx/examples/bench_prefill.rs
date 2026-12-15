//! Prefill throughput of a model directory at several prompt lengths: wall time, GPU time
//! (`alloc::gpu_seconds`), a hash of the last row's logits bits (must not change when a kernel
//! is only rescheduled), and optionally a per-kernel-class GPU profile.
//!
//! cargo run --release -p rustmlx --example bench_prefill -- <model-dir|file.gguf> [lengths,comma,separated] [reps] [--profile]

use rustmlx::nn::LlamaModel;
use rustmlx::{Device, Result, alloc};
use std::time::Instant;

fn fnv(bits: &[u32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in bits {
        for byte in b.to_le_bytes() {
            h = (h ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
        }
    }
    h
}

#[allow(dead_code)]
fn main() -> Result<()> {
    run_cli(std::env::args().skip(1).collect())
}

pub fn run_cli(args: Vec<String>) -> Result<()> {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        println!("usage: rustmlx bench-prefill <model-dir|file.gguf> [lengths=512,2048,8192] [reps=3] [--profile] [--pool-gib=N] [--exact|--t2] [--matmul exact|split-k] [--f32-residual]");
        return Ok(());
    }
    let Some(dir) = args.first() else {
        eprintln!("usage: bench_prefill <model-dir|file.gguf> [lengths] [reps] [--profile]");
        std::process::exit(2);
    };
    let profile = args.iter().any(|a| a == "--profile");
    let f32_residual = args.iter().any(|a| a == "--f32-residual");
    let exact_t2 = args.iter().any(|a| a == "--exact" || a == "--t2");
    let matmul = match args.iter().position(|a| a == "--matmul") {
        Some(i) => args.get(i + 1).map_or(Err(rustmlx::Error::InvalidArgument("--matmul needs exact or split-k".into())), |v| v.parse())?,
        None => match args.iter().find_map(|a| a.strip_prefix("--matmul=")) {
            Some(v) => v.parse()?,
            None => rustmlx::MatmulImpl::Exact,
        },
    };
    // --pool-gib=N: cap on idle pooled buffers (default: rustmlx::alloc::max_cached_bytes(),
    // min(4 GiB, RAM / 16))
    if let Some(g) = args.iter().find_map(|a| a.strip_prefix("--pool-gib=")) {
        let bytes = g.parse::<usize>().ok().and_then(|gib| gib.checked_mul(1 << 30)).unwrap_or_else(|| panic!("--pool-gib takes a GiB count that fits in usize, got {g:?}"));
        rustmlx::alloc::set_max_cached_bytes(bytes);
    }
    let matmul_value = args.iter().position(|a| a == "--matmul").map(|i| i + 1);
    let pos: Vec<&String> = args
        .iter()
        .enumerate()
        .skip(1)
        .filter(|&(i, a)| !a.starts_with("--") && Some(i) != matmul_value)
        .map(|(_, a)| a)
        .collect();
    let lengths: Vec<u32> = pos.first().map_or_else(|| vec![512, 2048, 8192], |s| s.split(',').filter_map(|x| x.parse().ok()).collect());
    let reps: usize = pos.get(1).and_then(|s| s.parse().ok()).unwrap_or(3).max(1);
    // a model directory, or a single .gguf file
    let mut m = if std::path::Path::new(dir).extension().is_some_and(|e| e == "gguf") {
        rustmlx::gguf::Gguf::open(dir, Device::Gpu)?.load_model_with(rustmlx::gguf::GgufLoadOptions { f32_residual })?
    } else {
        if f32_residual {
            return Err(rustmlx::Error::Unsupported("--f32-residual applies to .gguf files only".into()));
        }
        LlamaModel::load(dir, Device::Gpu)?
    };
    m.matmul_impl = matmul;
    m.exec_mode = if exact_t2 { rustmlx::ExecMode::Exact } else { rustmlx::ExecMode::Fast };
    // warm-up: compile pipelines
    let mut cache = m.new_cache();
    m.forward(&[1, 2, 3, 4, 5, 6, 7, 8], &mut cache, true)?.to_bits()?;
    for &len in &lengths {
        let prompt: Vec<u32> = (0..len).map(|i| 1000 + (i * 7919) % 50000).collect();
        let mut walls = vec![];
        let mut gpus = vec![];
        let mut hash = 0;
        for _ in 0..reps {
            let mut cache = m.new_cache();
            let g0 = alloc::gpu_seconds();
            let t = Instant::now();
            let logits = m.forward(&prompt, &mut cache, true)?;
            let built = t.elapsed().as_secs_f64();
            let bits = logits.to_bits()?;
            if std::env::var_os("BENCH_VERBOSE").is_some() {
                eprintln!("  graph build {:.1} ms, eval {:.1} ms, cached {} MiB", built * 1e3, (t.elapsed().as_secs_f64() - built) * 1e3, alloc::cached_bytes() >> 20);
            }
            walls.push(t.elapsed().as_secs_f64());
            gpus.push(alloc::gpu_seconds() - g0);
            hash = fnv(&bits);
        }
        walls.sort_by(f64::total_cmp);
        gpus.sort_by(f64::total_cmp);
        let (w, g) = (walls[walls.len() / 2], gpus[gpus.len() / 2]);
        println!(
            "prefill {len:>5}: wall median {:.3} s ({:.1} tok/s), best {:.3} s; gpu median {:.1} ms, best {:.1} ms; logits hash {hash:016x}",
            w,
            f64::from(len) / w,
            walls[0],
            g * 1e3,
            gpus[0] * 1e3
        );
        if profile {
            alloc::set_kernel_profile(true);
            let _ = alloc::kernel_profile();
            let mut cache = m.new_cache();
            let d0 = alloc::dispatches();
            m.forward(&prompt, &mut cache, true)?.to_bits()?;
            alloc::set_kernel_profile(false);
            let tab = alloc::kernel_profile();
            let total: f64 = tab.iter().map(|e| e.2).sum();
            println!("  profile ({} dispatches, {:.1} ms GPU in per-node command buffers):", alloc::dispatches() - d0, total * 1e3);
            for (label, n, t) in tab {
                println!("    {label:<22} {n:>5} nodes {:>10.2} ms {:>5.1}%", t * 1e3, 100.0 * t / total);
            }
        }
    }
    Ok(())
}
