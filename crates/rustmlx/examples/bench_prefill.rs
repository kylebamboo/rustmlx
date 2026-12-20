//! Prefill throughput of a model directory at several prompt lengths: wall time, GPU time
//! (`alloc::gpu_seconds`), a hash of the last row's logits bits (must not change when a kernel
//! is only rescheduled), and optionally a per-kernel-class GPU profile.
//!
//! cargo run --release -p rustmlx --example bench_prefill -- <model-dir|file.gguf> [lengths,comma,separated] [reps] [--profile] [--trace] [--timeline] [--chunk N] [--kv-dtype f16|bf16|f32]

use rustmlx::kvcache::KvCacheConfig;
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
        println!("usage: rustmlx bench-prefill <model-dir|file.gguf> [lengths=512,2048,8192] [reps=3] [--profile] [--trace] [--timeline] [--chunk N] [--kv-dtype f16|bf16|f32] [--pool-gib=N] [--exact|--t2] [--matmul exact|split-k] [--f32-residual]");
        return Ok(());
    }
    let Some(dir) = args.first() else {
        eprintln!("usage: bench_prefill <model-dir|file.gguf> [lengths] [reps] [--profile]");
        std::process::exit(2);
    };
    let timeline = args.iter().any(|a| a == "--timeline");
    let trace = args.iter().any(|a| a == "--trace");
    let profile = trace || args.iter().any(|a| a == "--profile");
    // --chunk N: feed the prompt through the KV cache N tokens per forward (the serve default is 2048);
    // the timing covers all chunks and the profile covers the whole prompt
    let kv_dtype = args.iter().position(|a| a == "--kv-dtype").and_then(|i| args.get(i + 1)).cloned();
    let chunk: Option<usize> = args.iter().position(|a| a == "--chunk").and_then(|i| args.get(i + 1)).and_then(|v| v.parse().ok());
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
    let chunk_value = args.iter().position(|a| a == "--chunk").map(|i| i + 1);
    let kv_value = args.iter().position(|a| a == "--kv-dtype").map(|i| i + 1);
    let pos: Vec<&String> = args
        .iter()
        .enumerate()
        .skip(1)
        .filter(|&(i, a)| !a.starts_with("--") && Some(i) != matmul_value && Some(i) != chunk_value && Some(i) != kv_value)
        .map(|(_, a)| a)
        .collect();
    let lengths: Vec<u32> = pos.first().map_or_else(|| vec![512, 2048, 8192], |s| s.split(',').filter_map(|x| x.parse().ok()).collect());
    let reps: usize = pos.get(1).and_then(|s| s.parse().ok()).unwrap_or(3).max(1);
    // a model directory, or a single .gguf file
    let mut m = if std::path::Path::new(dir).extension().is_some_and(|e| e == "gguf") {
        rustmlx::gguf::Gguf::open(dir, Device::Gpu)?.load_model_with(rustmlx::gguf::GgufLoadOptions { f32_residual, ..Default::default() })?
    } else {
        if f32_residual {
            return Err(rustmlx::Error::Unsupported("--f32-residual applies to .gguf files only".into()));
        }
        LlamaModel::load(dir, Device::Gpu)?
    };
    let kv = match &kv_dtype {
        Some(d) => KvCacheConfig { prefill_chunk: chunk, store_dtype: rustmlx::kvcache::parse_kv_dtype(d)?, ..Default::default() },
        None => KvCacheConfig { prefill_chunk: chunk, ..Default::default() },
    };
    let new_cache = |m: &LlamaModel| if chunk.is_some() || kv_dtype.is_some() { m.new_cache_with(kv) } else { Ok(m.new_cache()) };
    m.matmul_impl = matmul;
    m.exec_mode = if exact_t2 { rustmlx::ExecMode::Exact } else { rustmlx::ExecMode::Fast };
    // warm-up: compile pipelines
    let mut cache = new_cache(&m)?;
    m.forward(&[1, 2, 3, 4, 5, 6, 7, 8], &mut cache, true)?.to_bits()?;
    for &len in &lengths {
        let prompt: Vec<u32> = (0..len).map(|i| 1000 + (i * 7919) % 50000).collect();
        alloc::reset_peak();
        let mut walls = vec![];
        let mut gpus = vec![];
        let mut hash = 0;
        for _ in 0..reps {
            let mut cache = new_cache(&m)?;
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
            "prefill {len:>5}: wall median {:.3} s ({:.1} tok/s), best {:.3} s; gpu median {:.1} ms, best {:.1} ms; peak {:.2} GB owned (activations, KV); logits hash {hash:016x}",
            w,
            f64::from(len) / w,
            walls[0],
            g * 1e3,
            gpus[0] * 1e3,
            alloc::peak_owned_bytes() as f64 / 1e9
        );
        if timeline {
            // one more forward with the host/GPU timeline on: where the wall time is not GPU time
            let mut cache = new_cache(&m)?;
            alloc::set_timeline(true);
            let _ = alloc::timeline();
            alloc::timeline_mark("start");
            m.forward(&prompt, &mut cache, true)?.to_bits()?;
            alloc::timeline_mark("read");
            alloc::set_timeline(false);
            let (marks, bufs) = alloc::timeline();
            let at = |tag: &str| marks.iter().find(|x| x.0 == tag).map(|x| x.1);
            if let (Some(t0), Some(t1), Some(first), Some(last)) = (at("start"), at("read"), bufs.first(), bufs.last()) {
                let gpu: f64 = bufs.iter().map(|b| b.times.gpu_end - b.times.gpu_start).sum();
                let (mut starved, mut latency) = (0.0, 0.0);
                for w in bufs.windows(2) {
                    let gap = (w[1].times.gpu_start - w[0].times.gpu_end).max(0.0);
                    let late = (w[1].committed - w[0].times.gpu_end).clamp(0.0, gap);
                    starved += late;
                    latency += gap - late;
                }
                let ms = |x: f64| x * 1e3;
                println!("  timeline: wall {:.1} ms = encode until the first commit {:.1} + GPU executing {:.1} + between buffers (host late {:.1}, in time {:.1}) + tail {:.1}; {} command buffers",
                    ms(t1 - t0), ms(first.committed - t0), ms(gpu), ms(starved), ms(latency), ms(t1 - last.times.gpu_end), bufs.len());
                // the idle GPU gaps between consecutive command buffers, largest first
                let mut gaps: Vec<(usize, f64, f64, usize)> = bufs
                    .windows(2)
                    .enumerate()
                    .map(|(i, w)| (i + 1, (w[1].times.gpu_start - w[0].times.gpu_end).max(0.0), w[1].committed - w[0].times.gpu_end, w[1].dispatches))
                    .collect();
                gaps.sort_by(|a, b| b.1.total_cmp(&a.1));
                for (i, gap, late, d) in gaps.iter().take(8) {
                    println!("    gap before cb{i:<3} ({d} dispatches): {:.2} ms idle, committed {:+.2} ms after the previous one ended", ms(*gap), ms(*late));
                }
                {
                    for (i, b) in bufs.iter().enumerate().take(100) {
                        println!(
                            "    cb{i:<3} {:>4} disp  commit {:>8.1}  sched {:>8.1}..{:>8.1}  gpu {:>8.1}..{:>8.1} ({:>7.1})  wait {:>8.1}..{:>8.1} ms",
                            b.dispatches,
                            ms(b.committed - t0),
                            ms(b.times.kernel_start - t0),
                            ms(b.times.kernel_end - t0),
                            ms(b.times.gpu_start - t0),
                            ms(b.times.gpu_end - t0),
                            ms(b.times.gpu_end - b.times.gpu_start),
                            ms(b.wait_start - t0),
                            ms(b.wait_end - t0)
                        );
                    }
                }
                for (tag, t) in &marks {
                    println!("    mark {tag:<12} {:>9.1} ms", ms(*t - t0));
                }
            }
        }
        if profile {
            alloc::set_kernel_profile(true);
            alloc::set_kernel_trace(trace);
            let _ = alloc::kernel_profile();
            let mut cache = new_cache(&m)?;
            let d0 = alloc::dispatches();
            m.forward(&prompt, &mut cache, true)?.to_bits()?;
            alloc::set_kernel_profile(false);
            if trace {
                // aggregate the dispatch trace by detailed label (class, primitive, shape, dtype)
                let mut agg: Vec<(String, usize, f64)> = Vec::new();
                for (detail, t) in alloc::kernel_trace() {
                    match agg.iter_mut().find(|e| e.0 == detail) {
                        Some(e) => {
                            e.1 += 1;
                            e.2 += t;
                        }
                        None => agg.push((detail, 1, t)),
                    }
                }
                agg.sort_by(|a, b| b.2.total_cmp(&a.2));
                alloc::set_kernel_trace(false);
                for (detail, n, t) in agg.iter().take(40) {
                    println!("    trace {n:>4}x {:>9.2} ms  {detail}", t * 1e3);
                }
            }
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
