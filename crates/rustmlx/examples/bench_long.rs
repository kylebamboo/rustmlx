//! Long-context benchmark of one KV cache mode: prefill a synthetic prompt of `context` tokens
//! in chunks, then decode `steps` tokens; reports prefill time, the median decode step, the GPU
//! time per token in attention (a profiled step), KV bytes and peak live bytes.
//!
//! cargo run --release -p rustmlx --example bench_long -- <model-dir|file.gguf> <context> [steps]
//!     [--window N] [--sinks S] [--quant q8|q4] [--kv-dtype f32|bf16|f16] [--chunk N]
//!     [--attn exact|flash] [--yarn F]
//!
//! `--yarn F`: YaRN RoPE scaling by F over 32768 native positions (Qwen3's documented long-context
//! setting; a GGUF carries none), applied after loading.
//!
//! The prompt is synthetic token ids: the speed of a step does not depend on the token values.

use rustmlx::kvcache::{KvCacheConfig, KvQuant};
use rustmlx::nn::LlamaModel;
use rustmlx::{Device, Result, alloc};
use std::time::Instant;

#[allow(dead_code)]
fn main() -> Result<()> {
    run_cli(std::env::args().skip(1).collect())
}

pub fn run_cli(args: Vec<String>) -> Result<()> {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        println!(
            "usage: rustmlx bench-long <model-dir|file.gguf> <context> [steps=32] [--exact|--t2] [--window N] [--sinks S] [--quant q8|q4] [--kv-dtype f32|bf16|f16] [--chunk N=2048] [--attn exact|flash] [--matmul exact|split-k] [--yarn F] [--f32-residual]"
        );
        return Ok(());
    }
    let usage = || -> ! {
        eprintln!("usage: bench_long <model-dir|file.gguf> <context> [steps] [--window N] [--sinks S] [--quant q8|q4] [--kv-dtype f32|bf16|f16] [--chunk N] [--attn exact|flash] [--matmul exact|split-k] [--yarn F]");
        std::process::exit(2)
    };
    let mut kv = KvCacheConfig::default();
    let mut pos = vec![];
    let mut attn_impl = rustmlx::AttnImpl::Exact;
    let mut matmul_impl = rustmlx::MatmulImpl::Exact;
    let mut yarn: Option<f64> = None;
    let mut f32_residual = false;
    let mut exact_t2 = false;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut val = || it.next().unwrap_or_else(|| usage()).clone();
        match a.as_str() {
            "--window" => kv.window = Some(val().parse().unwrap_or_else(|_| usage())),
            "--sinks" => kv.sinks = val().parse().unwrap_or_else(|_| usage()),
            "--chunk" => kv.prefill_chunk = Some(val().parse().unwrap_or_else(|_| usage())),
            "--attn" => attn_impl = val().parse().unwrap_or_else(|_| usage()),
            "--matmul" => matmul_impl = val().parse().unwrap_or_else(|_| usage()),
            "--yarn" => yarn = Some(val().parse().unwrap_or_else(|_| usage())),
            "--quant" => kv.quant = Some(if val() == "q4" { KvQuant::Q4 } else { KvQuant::Q8 }),
            "--kv-dtype" => kv.store_dtype = rustmlx::kvcache::parse_kv_dtype(&val()).unwrap_or_else(|_| usage()),
            "--f32-residual" => f32_residual = true,
            "--exact" | "--t2" => exact_t2 = true,
            _ => pos.push(a.clone()),
        }
    }
    let (Some(dir), Some(ctx)) = (pos.first(), pos.get(1).and_then(|s| s.parse::<usize>().ok())) else { usage() };
    let steps: usize = pos.get(2).and_then(|s| s.parse().ok()).unwrap_or(32).max(3);
    if kv.prefill_chunk.is_none() {
        kv.prefill_chunk = Some(2048);
    }
    // a model directory, or a single .gguf file
    let mut m = if std::path::Path::new(dir).extension().is_some_and(|e| e == "gguf") {
        rustmlx::gguf::Gguf::open(dir, Device::Gpu)?.load_model_with(rustmlx::gguf::GgufLoadOptions { f32_residual, ..Default::default() })?
    } else {
        if f32_residual {
            return Err(rustmlx::Error::Unsupported("--f32-residual applies to .gguf files only".into()));
        }
        LlamaModel::load(dir, Device::Gpu)?
    };
    m.attn_impl = attn_impl;
    m.matmul_impl = matmul_impl;
    m.exec_mode = if exact_t2 { rustmlx::ExecMode::Exact } else { rustmlx::ExecMode::Fast };
    if let Some(f) = yarn {
        let cfg = format!(r#"{{"rope_scaling": {{"rope_type": "yarn", "factor": {f}, "original_max_position_embeddings": 32768}}}}"#);
        let json = rustmlx::json::parse(&cfg).map_err(|e| rustmlx::Error::InvalidArgument(format!("--yarn: {e:?}")))?;
        m.config.rope_scaling = rustmlx::rope::scaling_from_config(&json)?;
    }
    let weights = m.weight_bytes();
    let est = m.kv_estimate(ctx, ctx + steps, &kv, rustmlx::kvcache::KvUse::PromptThenDecode);
    rustmlx::kvcache::check_memory(weights, &est)?;
    let mut cache = m.new_cache_with(kv)?;
    let vocab = m.config.vocab_size.max(1) as u32;
    let prompt: Vec<u32> = (0..ctx as u32).map(|i| (1000 + (i.wrapping_mul(7919)) % 50000) % vocab).collect();
    alloc::reset_peak();
    // BENCH_PROFILE=1: GPU time per kernel class during the prefill (slower, same bits)
    let profile_prefill = std::env::var_os("BENCH_PROFILE").is_some();
    alloc::set_kernel_profile(profile_prefill);
    let t = Instant::now();
    // BENCH_PER_CHUNK=1: one forward call per chunk (the same rows as the chunked call), each
    // chunk's wall time and (with BENCH_PROFILE) its GPU time in attention and in the rest
    let mut tok = if std::env::var_os("BENCH_PER_CHUNK").is_some() {
        let c = kv.prefill_chunk.unwrap_or(ctx).max(1);
        let mut last = 0;
        let mut total: Vec<(String, usize, f64)> = vec![];
        for (i, chunk) in prompt.chunks(c).enumerate() {
            let t0 = Instant::now();
            last = m.forward(chunk, &mut cache, true)?.try_argmax(-1)?.to_bits()?[0];
            let wall = t0.elapsed().as_secs_f64();
            let tab = if profile_prefill { alloc::kernel_profile() } else { vec![] };
            for (k, n, secs) in &tab {
                match total.iter_mut().find(|e| &e.0 == k) {
                    Some(e) => {
                        e.1 += n;
                        e.2 += secs;
                    }
                    None => total.push((k.clone(), *n, *secs)),
                }
            }
            let attn: f64 = tab.iter().filter(|(k, _, _)| k.contains("ttention") || k.starts_with("Kv")).map(|e| e.2).sum();
            let all: f64 = tab.iter().map(|e| e.2).sum();
            let top: Vec<String> = tab.iter().take(4).map(|(k, _, s)| format!("{k} {s:.2}")).collect();
            println!("  chunk {i:>3} (keys {:>6}): wall {wall:.2} s; gpu attention {attn:.2} s, other {:.2} s [{}]", i * c + chunk.len(), all - attn, top.join(", "));
        }
        total.sort_by(|a, b| b.2.total_cmp(&a.2));
        for (k, n, secs) in total.iter().take(8) {
            println!("  prefill {k}: {n} nodes, {secs:.2} s");
        }
        last
    } else {
        m.forward(&prompt, &mut cache, true)?.try_argmax(-1)?.to_bits()?[0]
    };
    let prefill = t.elapsed().as_secs_f64();
    let prefill_peak = (alloc::peak_bytes().max(0) as usize).saturating_sub(weights);
    if profile_prefill {
        alloc::set_kernel_profile(false);
        for (k, n, secs) in alloc::kernel_profile().iter().take(8) {
            println!("  prefill {k}: {n} nodes, {secs:.2} s");
        }
    }
    let mut ts = vec![];
    for s in 0..steps {
        let profile = s == steps - 1;
        alloc::set_kernel_profile(profile);
        let t = Instant::now();
        tok = m.forward(&[tok], &mut cache, true)?.try_argmax(-1)?.to_bits()?[0];
        if !profile {
            ts.push(t.elapsed().as_secs_f64());
        }
    }
    alloc::set_kernel_profile(false);
    let dec_prof = alloc::kernel_profile();
    if profile_prefill {
        for (k, n, secs) in dec_prof.iter().take(12) {
            println!("  decode {k}: {n} nodes, {:.2} ms", secs * 1e3);
        }
    }
    let attn: f64 = dec_prof.iter().filter(|(k, _, _)| k.contains("ttention")).map(|(_, _, s)| s).sum();
    ts.sort_by(f64::total_cmp);
    let med = ts[ts.len() / 2];
    let gb = |b: f64| b / 1e9;
    println!(
        "ctx {ctx} {} {attn_impl:?}: prefill {:.1} s ({:.0} tok/s, peak +{:.2} GB) | decode {:.1} tok/s ({:.2} ms) | attention {:.2} ms/token | KV {:.2} GB ({} rows/layer, {} B/token; estimate {:.2} GB stored, {:.2} GB peak) | peak live {:.2} GB",
        mode(&kv),
        prefill,
        ctx as f64 / prefill,
        gb(prefill_peak as f64),
        1.0 / med,
        med * 1e3,
        attn * 1e3,
        gb(cache.bytes() as f64),
        cache.capacity(),
        est.bytes_per_token,
        gb(est.bytes as f64),
        gb(est.peak_bytes as f64),
        gb(alloc::peak_bytes() as f64)
    );
    Ok(())
}

fn mode(kv: &KvCacheConfig) -> String {
    let mut s = match kv.window {
        Some(w) => format!("window {w} + {} sinks", kv.sinks),
        None => "full".into(),
    };
    if let Some(q) = kv.quant {
        s += &format!(" q{}", q.bits);
    }
    if let Some(dt) = kv.store_dtype {
        s += &format!(" kv {}", dt.name());
    }
    s + &format!(" chunk {}", kv.prefill_chunk.unwrap_or(0))
}
