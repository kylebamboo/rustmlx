//! One model, many measurements in one process (the rustmlx side of `scripts/bench_matrix.py`, which
//! starts it, parses the `RESULT` lines and writes the JSON; see docs/PERFORMANCE_MATRIX.md):
//! load time, a GPU clock warm-up, prefill tok/s at several prompt lengths and decode tok/s at
//! several context depths, each repeated, one `RESULT` line per repetition.
//!
//! cargo run --release -p rustmlx --example bench_matrix -- <file.gguf> [--prefill 512,4096]
//!     [--decode 64,8192,32768] [--steps 256] [--reps 3] [--attn exact|flash] [--kv-dtype f16|bf16|f32]
//!     [--chunk 2048] [--reserve] [--profile]
//!
//! `--reserve` reserves each decode repetition's final length (prompt + first step + `--steps`) on its cache before the
//! prompt, as `generate` and `serve` do: the first step then never grows the cache.
//!
//! `--profile` adds, after each prefill length and after the last repetition of each decode depth, one
//! profiled pass (per-kernel-class GPU time in per-node command buffers) printed as `PROFILE` lines.
//!
//! Each decode repetition times its first step on its own (`first_step_ms`, with the live-byte peak of that step as
//! `first_step_peak_gb`) and then `--steps` steady steps: a prompt that fills the KV cache makes the first step grow it
//! (reallocate and copy), a one-off stall that is not the steady decode speed. `gpu_ms` / `build_ms` on a `tg` line
//! are the GPU time and the host graph-build time per steady step.
//!
//! The prompts are synthetic token ids (the speed of a step does not depend on their values for
//! a dense model; `scripts/bench_matrix.py` documents the MoE caveat). A decode figure is the
//! total time of `steps` greedy single-token steps (forward plus argmax, evaluated) divided into
//! the step count, the quantity `llama-bench` reports as `tg`. Before the first timed run the
//! GPU is kept busy for about a second: a cold GPU clock reads about half speed on the sparse
//! dispatches of a decode step. Each prefill length runs once untimed first (`kind=ppwarm`, ignored
//! by the script): its shader pipelines compile on first use.

use rustmlx::kvcache::{KvCacheConfig, KvUse};
use rustmlx::{Device, Result, alloc};
use std::time::{Duration, Instant};

const USAGE: &str = "usage: bench_matrix <file.gguf> [--prefill 512,4096] [--decode 64,8192,32768] [--steps 256] [--reps 3] [--attn exact|flash] [--kv-dtype f16|bf16|f32] [--chunk 2048] [--reserve] [--profile]";

#[allow(dead_code)]
fn main() -> Result<()> {
    run_cli(std::env::args().skip(1).collect())
}

fn list(s: &str) -> Vec<usize> {
    s.split(',').filter(|p| !p.is_empty()).map(|p| p.parse().unwrap_or_else(|_| usage())).collect()
}

fn usage() -> ! {
    eprintln!("{USAGE}");
    std::process::exit(2)
}

fn prompt(n: usize, vocab: u32) -> Vec<u32> {
    (0..n as u32).map(|i| (1000 + i.wrapping_mul(7919) % 50000) % vocab).collect()
}

pub fn run_cli(args: Vec<String>) -> Result<()> {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        println!("{USAGE}");
        return Ok(());
    }
    let (mut prefill, mut decode, mut steps, mut reps) = (vec![512, 4096], vec![64, 8192, 32768], 256usize, 3usize);
    let (mut attn, mut chunk) = (rustmlx::AttnImpl::Exact, 2048usize);
    let mut kv = KvCacheConfig::default();
    let mut path = None;
    let mut reserve = false;
    let profile = args.iter().any(|a| a == "--profile");
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut val = || it.next().unwrap_or_else(|| usage()).clone();
        match a.as_str() {
            "--prefill" => prefill = list(&val()),
            "--decode" => decode = list(&val()),
            "--steps" => steps = val().parse().unwrap_or_else(|_| usage()),
            "--reps" => reps = val().parse().unwrap_or_else(|_| usage()),
            "--chunk" => chunk = val().parse().unwrap_or_else(|_| usage()),
            "--profile" => {}
            "--reserve" => reserve = true,
            "--attn" => attn = val().parse().unwrap_or_else(|_| usage()),
            "--kv-dtype" => kv.store_dtype = rustmlx::kvcache::parse_kv_dtype(&val()).unwrap_or_else(|_| usage()),
            _ if a.starts_with("--") => usage(),
            _ => path = Some(a.clone()),
        }
    }
    let Some(path) = path else { usage() };
    kv.prefill_chunk = Some(chunk);
    let t = Instant::now();
    let g = rustmlx::gguf::Gguf::open(&path, Device::Gpu)?;
    g.check_arch()?;
    let mut m = g.load_model_with(rustmlx::gguf::GgufLoadOptions { f32_residual: false, skip_mtp: true })?;
    m.attn_impl = attn;
    m.exec_mode = rustmlx::ExecMode::Fast;
    println!("RESULT kind=load secs={:.2}", t.elapsed().as_secs_f64());
    let weights = m.weight_bytes();
    let vocab = m.config.vocab_size.max(1) as u32;
    let longest = prefill.iter().chain(&decode).copied().max().unwrap_or(0);
    let est = m.kv_estimate(longest, longest + steps, &kv, KvUse::PromptThenDecode);
    rustmlx::kvcache::check_memory(weights, &est)?;

    // warm-up: about a second of decode dispatches on a short context
    let mut cache = m.new_cache_with(kv)?;
    let mut tok = m.forward(&prompt(64, vocab), &mut cache, true)?.try_argmax(-1)?.to_bits()?[0];
    let t = Instant::now();
    while t.elapsed() < Duration::from_secs(1) {
        tok = m.forward(&[tok], &mut cache, true)?.try_argmax(-1)?.to_bits()?[0];
    }
    drop(cache);
    alloc::reset_peak();

    for &n in &prefill {
        // an untimed prefill of this length first: its shader pipelines compile on first use (the
        // first 512-token run of a 35B MoE took 129 tok/s against 1150 for the others), and a
        // reported repetition must not pay for that
        let mut cache = m.new_cache_with(kv)?;
        let t = Instant::now();
        m.forward(&prompt(n, vocab), &mut cache, true)?.try_argmax(-1)?.to_bits()?;
        println!("RESULT kind=ppwarm ctx={n} rep=0 tps={:.2}", n as f64 / t.elapsed().as_secs_f64());
        drop(cache);
        for rep in 0..reps {
            let mut cache = m.new_cache_with(kv)?;
            let t = Instant::now();
            m.forward(&prompt(n, vocab), &mut cache, true)?.try_argmax(-1)?.to_bits()?;
            println!("RESULT kind=pp ctx={n} rep={rep} tps={:.2}", n as f64 / t.elapsed().as_secs_f64());
        }
        if profile {
            let mut cache = m.new_cache_with(kv)?;
            profiled(&format!("pp ctx={n}"), || Ok(m.forward(&prompt(n, vocab), &mut cache, true)?.try_argmax(-1)?.to_bits()?[0]))?;
        }
    }
    for &n in &decode {
        for rep in 0..reps {
            let mut cache = m.new_cache_with(kv)?;
            if reserve {
                m.reserve_kv(&mut cache, n + 1 + steps);
            }
            let t = Instant::now();
            let mut tok = m.forward(&prompt(n, vocab), &mut cache, true)?.try_argmax(-1)?.to_bits()?[0];
            let pp = t.elapsed().as_secs_f64();
            // the first decode step is timed on its own: a prompt that fills the KV cache makes it grow, and the
            // growth (allocate, copy) is a one-off stall that is not the steady decode speed; the steady figure
            // below excludes it, `first_step_ms` and `peak_gb` (live bytes at the end of that step) report it
            alloc::reset_peak();
            let t1 = Instant::now();
            tok = m.forward(&[tok], &mut cache, true)?.try_argmax(-1)?.to_bits()?[0];
            let first_ms = t1.elapsed().as_secs_f64() * 1e3;
            let first_peak_gb = alloc::peak_bytes() as f64 / 1e9;
            let g0 = alloc::gpu_seconds();
            let t = Instant::now();
            let mut build = 0.0f64;
            for _ in 0..steps {
                let tb = Instant::now();
                let next = m.forward(&[tok], &mut cache, true)?.try_argmax(-1)?;
                build += tb.elapsed().as_secs_f64();
                tok = next.to_bits()?[0];
            }
            let tg = steps as f64 / t.elapsed().as_secs_f64();
            let gpu_ms = (alloc::gpu_seconds() - g0) * 1e3 / steps as f64;
            println!("RESULT kind=tg ctx={n} rep={rep} tps={tg:.2} pp_tps={:.2} gpu_ms={gpu_ms:.2} build_ms={:.2} first_step_ms={first_ms:.1} first_step_peak_gb={first_peak_gb:.2}", n as f64 / pp, build * 1e3 / steps as f64);
            if profile && rep + 1 == reps {
                profiled(&format!("tg ctx={n}"), || Ok(m.forward(&[tok], &mut cache, true)?.try_argmax(-1)?.to_bits()?[0]))?;
            }
        }
    }
    println!("RESULT kind=peak live_gb={:.2} weights_gb={:.2}", alloc::peak_bytes() as f64 / 1e9, weights as f64 / 1e9);
    Ok(())
}

/// Run `f` once with kernel profiling on and print the class table as `PROFILE` lines.
fn profiled(label: &str, f: impl FnOnce() -> Result<u32>) -> Result<()> {
    alloc::set_kernel_profile(true);
    let _ = alloc::kernel_profile();
    let r = f();
    alloc::set_kernel_profile(false);
    let tab = alloc::kernel_profile();
    r?;
    let total: f64 = tab.iter().map(|e| e.2).sum();
    println!("PROFILE {label} total_ms={:.2}", total * 1e3);
    for (name, n, t) in tab.iter().take(14) {
        println!("PROFILE {label} {name:<24} {n:>5} nodes {:>8.3} ms {:>5.1}%", t * 1e3, 100.0 * t / total);
    }
    Ok(())
}
