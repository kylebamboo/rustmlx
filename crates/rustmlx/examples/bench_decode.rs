//! Decode throughput of a model directory or .gguf file: a prefill of `context` tokens (default
//! 20), then single-token steps (forward + argmax, evaluated), reporting the median step, its
//! split into graph building and evaluation, GPU time (`alloc::gpu_seconds`), dispatches per
//! step, and a hash of one more step's logits bits (must not change when work is only
//! rescheduled). `--profile` adds a per-kernel-class GPU breakdown of one step; `--trace` also
//! lists that step's dispatches in order (node or fused region, GPU time each). `--timeline`
//! records the host/GPU timeline of 20 more steps (`alloc::set_timeline`) and splits the
//! median step's wall time into host phases, GPU execution and the idle gaps between them.
//!
//! `BD_CHUNK=2048` prefills in chunks of that many tokens (a 32k context takes about 35 s instead of 2 min).
//! The step token is fixed, so an MoE model keeps hitting the same experts: use `bench_matrix` for tok/s.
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

#[allow(dead_code)]
fn main() -> Result<()> {
    run_cli(std::env::args().skip(1).collect())
}

pub fn run_cli(args: Vec<String>) -> Result<()> {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        println!(
            "usage: rustmlx bench-decode <model-dir|file.gguf> [steps=50] [context=20] [--tq=N] [--profile] [--trace] [--timeline] [--exact|--t2] [--attn exact|flash] [--matmul exact|split-k] [--kv-dtype=bf16|f16|f32|default] [--kv-quant=q8|q4] [--f32-residual]"
        );
        return Ok(());
    }
    let trace = args.iter().any(|a| a == "--trace");
    let timeline = args.iter().any(|a| a == "--timeline");
    let profile = trace || args.iter().any(|a| a == "--profile");
    let f32_residual = args.iter().any(|a| a == "--f32-residual");
    let exact_t2 = args.iter().any(|a| a == "--exact" || a == "--t2");
    // --attn VALUE or --attn=VALUE; --matmul VALUE or --matmul=VALUE
    let attn = match args.iter().position(|a| a == "--attn") {
        Some(i) => args.get(i + 1).map_or(Err(rustmlx::Error::InvalidArgument("--attn needs exact or flash".into())), |v| v.parse())?,
        None => match args.iter().find_map(|a| a.strip_prefix("--attn=")) {
            Some(v) => v.parse()?,
            None => rustmlx::AttnImpl::Exact,
        },
    };
    let matmul = match args.iter().position(|a| a == "--matmul") {
        Some(i) => args.get(i + 1).map_or(Err(rustmlx::Error::InvalidArgument("--matmul needs exact or split-k".into())), |v| v.parse())?,
        None => match args.iter().find_map(|a| a.strip_prefix("--matmul=")) {
            Some(v) => v.parse()?,
            None => rustmlx::MatmulImpl::Exact,
        },
    };
    // --kv-dtype=f32|bf16|f16|default (FP_CONTRACT_KV_DTYPE.md; default: bf16 under f32 activations)
    let kv_dtype = match args.iter().find_map(|a| a.strip_prefix("--kv-dtype=")) {
        Some(v) => rustmlx::kvcache::parse_kv_dtype(v)?,
        None => None,
    };
    let kv_quant = match args.iter().find_map(|a| a.strip_prefix("--kv-quant=")) {
        Some(v) => rustmlx::kvcache::parse_kv_quant(v)?,
        None => None,
    };
    let tq: usize = match args.iter().find_map(|a| a.strip_prefix("--tq=")) {
        Some(v) => v.parse::<usize>().map_err(|_| rustmlx::Error::InvalidArgument(format!("invalid --tq={v}")))?.max(1),
        None => 1,
    };
    if let Some(bad) = args.iter().find(|a| {
        a.starts_with("--")
            && *a != "--profile"
            && *a != "--trace"
            && *a != "--timeline"
            && *a != "--f32-residual"
            && *a != "--exact"
            && *a != "--t2"
            && *a != "--attn"
            && !a.starts_with("--attn=")
            && *a != "--matmul"
            && !a.starts_with("--matmul=")
            && !a.starts_with("--kv-dtype=")
            && !a.starts_with("--kv-quant=")
            && !a.starts_with("--tq=")
    }) {
        eprintln!("unknown flag {bad}");
        std::process::exit(2);
    }
    let attn_value = args.iter().position(|a| a == "--attn").map(|i| i + 1);
    let matmul_value = args.iter().position(|a| a == "--matmul").map(|i| i + 1);
    let pos: Vec<&String> = args
        .iter()
        .enumerate()
        .filter(|&(i, a)| !a.starts_with("--") && Some(i) != attn_value && Some(i) != matmul_value)
        .map(|(_, a)| a)
        .collect();
    let Some(dir) = pos.first() else {
        eprintln!("usage: bench_decode <model-dir|file.gguf> [steps] [context] [--profile] [--trace] [--timeline] [--attn exact|flash] [--kv-dtype=f32|bf16|f16]");
        std::process::exit(2);
    };
    let steps: usize = pos.get(1).and_then(|s| s.parse().ok()).unwrap_or(50).max(1);
    let context: u32 = pos.get(2).and_then(|s| s.parse().ok()).unwrap_or(20).max(1);
    // a model directory, or a single .gguf file
    let mut m = if std::path::Path::new(dir.as_str()).extension().is_some_and(|e| e == "gguf") {
        rustmlx::gguf::Gguf::open(dir.as_str(), Device::Gpu)?.load_model_with(rustmlx::gguf::GgufLoadOptions { f32_residual, ..Default::default() })?
    } else {
        if f32_residual {
            return Err(rustmlx::Error::Unsupported("--f32-residual applies to .gguf files only".into()));
        }
        LlamaModel::load(dir.as_str(), Device::Gpu)?
    };
    m.attn_impl = attn;
    m.matmul_impl = matmul;
    m.exec_mode = if exact_t2 { rustmlx::ExecMode::Exact } else { rustmlx::ExecMode::Fast };
    let mut cache = m.new_cache_with(rustmlx::kvcache::KvCacheConfig { store_dtype: kv_dtype, quant: kv_quant, prefill_chunk: std::env::var("BD_CHUNK").ok().map(|v| v.parse().unwrap_or_else(|_| panic!("BD_CHUNK must be a token count, got {v:?}"))), ..Default::default() })?;
    let prompt: Vec<u32> = (0..context).map(|i| 1000 + i % 5000).collect();
    let t = Instant::now();
    m.forward(&prompt, &mut cache, true)?.try_argmax(-1)?.to_bits()?;
    println!("prefill {} tokens: {:.2?}", prompt.len(), t.elapsed());
    let mut ts: Vec<Duration> = vec![];
    let (mut builds, mut gpus, mut disp, mut bars) = (vec![], vec![], vec![], vec![]);
    let step_toks: Vec<u32> = (0..tq).map(|i| 1234 + i as u32).collect();
    for _ in 0..steps {
        let (g0, d0, b0) = (alloc::gpu_seconds(), alloc::dispatches(), alloc::barriers());
        let t = Instant::now();
        let y = m.forward(&step_toks, &mut cache, true)?.try_argmax(-1)?;
        builds.push(t.elapsed().as_secs_f64());
        y.to_bits()?;
        ts.push(t.elapsed());
        gpus.push(alloc::gpu_seconds() - g0);
        disp.push((alloc::dispatches() - d0) as f64);
        bars.push((alloc::barriers() - b0) as f64);
    }
    ts.sort();
    let med = ts[ts.len() / 2];
    if tq == 1 {
        println!("decode: median {med:.2?}/token ({:.1} tok/s), best {:.2?}", 1.0 / med.as_secs_f64(), ts[0]);
    } else {
        println!(
            "decode (tq={tq}): median {med:.2?}/step ({:.1} steps/s, {:.1} tok/s), best {:.2?}",
            1.0 / med.as_secs_f64(),
            tq as f64 / med.as_secs_f64(),
            ts[0]
        );
    }
    println!(
        "  per step: graph build {:.2} ms, gpu {:.2} ms, {} dispatches, {} barriers (medians)",
        median(&mut builds) * 1e3,
        median(&mut gpus) * 1e3,
        median(&mut disp),
        median(&mut bars)
    );
    let logits = m.forward(&[1234], &mut cache, true)?;
    println!("  logits hash {:016x}", fnv(&logits.to_bits()?));
    if timeline {
        print_timeline(&m, &mut cache, &step_toks)?;
    }
    if profile {
        alloc::set_kernel_trace(trace);
        alloc::set_kernel_profile(true);
        let _ = alloc::kernel_profile();
        m.forward(&step_toks, &mut cache, true)?.try_argmax(-1)?.to_bits()?;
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

/// Host phases before the first commit: (mark ending the phase, label). Eval's marks
/// (`eval::timeline`); `fuse_plan` and `codegen` appear only on a plan-cache miss.
const HOST_PHASES: [(&str, &str); 8] = [
    ("eval", "graph build (forward + argmax, host)"),
    ("ordered", "eval: topological + level order"),
    ("liveness", "eval: liveness + structural key"),
    ("plan_lookup", "eval: plan cache lookup"),
    ("fuse_plan", "eval: miss: fuse::plan"),
    ("codegen", "eval: miss: codegen + layouts"),
    ("plan_ready", "eval: miss: pipelines"),
    ("planned", "eval: instantiate regions"),
];

/// One step's wall time split by the timeline: (label, ms), summing to the wall time.
fn step_split(marks: &[(&str, f64)], bufs: &[alloc::CbRecord]) -> Option<Vec<(&'static str, f64)>> {
    let at = |tag: &str| marks.iter().find(|m| m.0 == tag).map(|m| m.1);
    let (first, last) = (bufs.first()?, bufs.last()?);
    let ms = |x: f64| x * 1e3;
    let mut split = vec![];
    let mut prev = at("step")?;
    for (tag, label) in HOST_PHASES {
        let t = at(tag).unwrap_or(prev); // an absent mark: an empty phase
        split.push((label, ms(t - prev)));
        prev = t;
    }
    let gpu: f64 = bufs.iter().map(|b| b.times.gpu_end - b.times.gpu_start).sum();
    // idle GPU between consecutive command buffers: starved by the host (the next one was
    // committed after the previous one ended) or submission latency (committed in time)
    let (mut starved, mut latency) = (0.0, 0.0);
    for w in bufs.windows(2) {
        let gap = (w[1].times.gpu_start - w[0].times.gpu_end).max(0.0);
        let late = (w[1].committed - w[0].times.gpu_end).clamp(0.0, gap);
        starved += late;
        latency += gap - late;
    }
    let (flushed, read) = (at("flushed")?, at("read")?);
    split.extend([
        ("eval: encode until the first commit", ms(first.committed - prev)),
        ("first commit -> GPU start", ms(first.times.gpu_start - first.committed)),
        ("GPU executing (sum of GPUStart..GPUEnd)", ms(gpu)),
        ("between buffers: host late (GPU starved)", ms(starved)),
        ("between buffers: committed in time (latency)", ms(latency)),
        ("last GPU end -> host wait returns", ms(last.wait_end - last.times.gpu_end)),
        ("wait return -> eval done (Ready, pool)", ms(flushed - last.wait_end)),
        ("eval done -> to_bits returns (readback)", ms(read - flushed)),
    ]);
    Some(split)
}

/// The floor of one command buffer on this device: an empty one committed and waited for,
/// back to back and after the GPU idled 4 ms (medians of 100).
fn print_empty_floor() -> Result<()> {
    let q = &rustmlx::context()?.queue;
    for idle in [0u64, 4] {
        let (mut wall, mut start, mut wake) = (vec![], vec![], vec![]);
        for _ in 0..100 {
            std::thread::sleep(Duration::from_millis(idle));
            let cb = q.command_buffer()?;
            cb.compute_encoder()?.end_encoding();
            let t0 = alloc::host_time();
            cb.commit();
            cb.wait_until_completed();
            let (t1, ts) = (alloc::host_time(), cb.timestamps());
            wall.push(t1 - t0);
            start.push(ts.gpu_start - t0);
            wake.push(t1 - ts.gpu_end);
        }
        println!(
            "  empty command buffer after {idle} ms idle: commit + wait {:.1} us (commit -> GPU start {:.1}, GPU end -> wake {:.1})",
            median(&mut wall) * 1e6,
            median(&mut start) * 1e6,
            median(&mut wake) * 1e6
        );
    }
    Ok(())
}

/// Record 20 steps' timelines and print the median step's split (`--timeline`).
fn print_timeline(m: &LlamaModel, cache: &mut rustmlx::nn::KvCache, step_toks: &[u32]) -> Result<()> {
    print_empty_floor()?;
    let mut steps = vec![];
    let (h0, m0, _) = rustmlx::plan_cache_stats();
    for _ in 0..21 {
        alloc::set_timeline(true);
        let _ = alloc::timeline();
        alloc::timeline_mark("step");
        let y = m.forward(step_toks, cache, true)?.try_argmax(-1)?;
        y.to_bits()?;
        alloc::timeline_mark("read");
        alloc::set_timeline(false);
        let (marks, bufs) = alloc::timeline();
        let wall = marks.last().map_or(0.0, |l| l.1) - marks.first().map_or(0.0, |f| f.1);
        steps.push((wall, marks, bufs));
    }
    let (h1, m1, entries) = rustmlx::plan_cache_stats();
    println!("  plan cache over 21 steps: {} hits, {} misses, {entries} entries", h1 - h0, m1 - m0);
    if let Some(e) = rustmlx::fusion_last_error()? {
        println!("  last fused-kernel build error: {e}");
    }
    steps.remove(0); // warm-up
    steps.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (wall, marks, bufs) = &steps[steps.len() / 2];
    println!("  timeline of the median of {} steps: wall {:.3} ms, {} command buffers", steps.len(), wall * 1e3, bufs.len());
    if let Some(split) = step_split(marks, bufs) {
        let total: f64 = split.iter().map(|s| s.1).sum();
        // each phase's median and range over all the steps, beside the median step's value
        let all: Vec<Vec<(&str, f64)>> = steps.iter().filter_map(|(_, m, b)| step_split(m, b)).collect();
        println!("    {:<48} {:>8} {:>8} {:>8} {:>8}", "phase (ms)", "this", "median", "min", "max");
        for (k, (label, t)) in split.iter().enumerate() {
            let mut v: Vec<f64> = all.iter().map(|s| s[k].1).collect();
            v.sort_by(f64::total_cmp);
            println!("    {label:<48} {t:>8.3} {:>8.3} {:>8.3} {:>8.3}", v[v.len() / 2], v[0], v[v.len() - 1]);
        }
        println!("    {:<48} {:>8.3} (wall {:.3})", "sum", total, wall * 1e3);
    }
    let t0 = marks.first().map_or(0.0, |f| f.1);
    let us = |x: f64| (x - t0) * 1e6;
    for (tag, t) in marks {
        println!("    mark {tag:<10} {:>9.1} us", us(*t));
    }
    for (i, b) in bufs.iter().enumerate() {
        println!(
            "    cb{i:<3} {:>4} disp  commit {:>8.1}  sched {:>8.1}..{:>8.1}  gpu {:>8.1}..{:>8.1} ({:>7.1})  wait {:>8.1}..{:>8.1} us",
            b.dispatches,
            us(b.committed),
            us(b.times.kernel_start),
            us(b.times.kernel_end),
            us(b.times.gpu_start),
            us(b.times.gpu_end),
            (b.times.gpu_end - b.times.gpu_start) * 1e6,
            us(b.wait_start),
            us(b.wait_end)
        );
    }
    Ok(())
}
