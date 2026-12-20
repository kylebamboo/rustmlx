//! Long-context measurements on one model (a `.gguf` file or a model directory), as used for
//! docs/LONG_CONTEXT_BENCH.md. Three subcommands:
//!
//! cargo run --release -p rustmlx --example long_context -- bench  <model> <context> [steps] [mode flags]
//! cargo run --release -p rustmlx --example long_context -- needle <model> <haystack.txt> <tokens> [--depth F] [--save-prompt FILE [--prompt-only]] [mode flags]
//! cargo run --release -p rustmlx --example long_context -- exact  <model> <text.txt> <tokens> [steps] [--no-cpu] [mode flags]
//! cargo run --release -p rustmlx --example long_context -- profile <model> <context> <chunk> [samples] [mode flags]
//!
//! Mode flags: `--window N`, `--sinks S`, `--quant q8|q4`, `--chunk N` (prefill chunk; default: the
//! library's, i.e. unchunked in full mode, 512 in window mode), `--attn exact|flash`, `--yarn F`
//! (YaRN RoPE scaling, factor F over an original context of `--yarn-orig N`, default 32768:
//! the `rope_scaling` a Qwen3 `config.json` would carry, resolved by `rope::scaling_from_config`).
//!
//! - `bench`: prefill a synthetic prompt of `context` tokens (one call; the cache mode chunks
//!   it), then decode `steps` tokens; prints prefill and median decode speed, the KV bytes, the
//!   `kv_estimate` prediction and the measured peak of live buffers. Run it under
//!   `/usr/bin/time -l` for the process's peak memory footprint.
//! - `needle`: take about `tokens` tokens of the haystack text, insert a passphrase sentence at
//!   fraction `--depth` (default 0.1), ask for it at the end in a Qwen chat turn with thinking
//!   off, and decode greedily. `--save-prompt` writes the prompt for `llama-completion -f`, plus
//!   one trailing newline, which that loader drops. With `--prompt-only` it only writes the file,
//!   using the .gguf's tokenizer, without loading or running the model.
//! - `exact`: the first `tokens` tokens of a text, then `steps` greedy decode steps, on the GPU
//!   and on the CPU stream: every step's logits must be identical bit for bit; and each decode
//!   step's logits must equal the last row of a fresh prefill of the same tokens (GPU).
//! - `profile`: prefill a synthetic prompt of `context` tokens as calls of `chunk` tokens (the
//!   schedule chunked prefill uses), printing each call's wall and GPU time; `samples` evenly
//!   spaced calls (default 8) run with the per-kernel profile, which splits their GPU time into
//!   attention and the rest (profiled calls run slower: one command buffer per dispatch).

use rustmlx::kvcache::{KvCacheConfig, KvQuant, KvUse};
use rustmlx::nn::LlamaModel;
use rustmlx::tokenizer::Tokenizer;
use rustmlx::{AttnImpl, Device, Error, Result, alloc};
use std::time::Instant;

struct Mode {
    kv: KvCacheConfig,
    attn: AttnImpl,
    matmul: rustmlx::MatmulImpl,
    exec_mode: rustmlx::ExecMode,
    yarn: Option<(f64, u64)>,
    f32_residual: bool,
}

fn usage() -> ! {
    eprintln!("usage: long_context (bench <model> <context> [steps] | needle <model> <haystack> <tokens> | exact <model> <text> <tokens> [steps] | profile <model> <context> <chunk> [samples]) [flags]");
    std::process::exit(2)
}

#[allow(dead_code)]
fn main() -> Result<()> {
    run_cli(std::env::args().skip(1).collect())
}

const HELP: &str = "\
rustmlx long-context — 32k-128k+ benchmark, needle-in-a-haystack, bit-exactness & profiler harness

usage:
  rustmlx long-context bench   <model> <context> [steps=32] [FLAGS]
  rustmlx long-context needle  <model> <haystack.txt> <tokens> [--depth F=0.1] [--save-prompt FILE [--prompt-only]] [FLAGS]
  rustmlx long-context exact   <model> <text.txt> <tokens> [steps=3] [--no-cpu] [FLAGS]
  rustmlx long-context profile <model> <context> <chunk> [samples=8] [FLAGS]

flags:
  --attn exact|flash      Attention kernel (default: exact)
  --matmul exact|split-k  Dense matmul kernel (default: exact)
  --quant q8|q4           Group-64 affine KV quantisation (default: none)
  --window N              Sliding-window ring KV capacity >= 1
  --sinks S               Pinned attention sink tokens >= 0 (requires --window)
  --chunk N               Prefill chunk size >= 1 (default: unchunked; 512 if windowed)
  --yarn F                Apply YaRN RoPE scaling factor F > 0
  --yarn-orig N           Original context length for --yarn (default: 32768)
  --f32-residual          F32 residual stream on F16/BF16 GGUF files
  --exact, --t2           Tier T2 pure-FMA bit-exact mode (0-ULP GPU == CPU; typically 2-3x slower on GEMMs)
  -h, --help              Print this help and exit";

pub fn run_cli(args: Vec<String>) -> Result<()> {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        println!("{HELP}");
        return Ok(());
    }
    let mut mode = Mode { kv: KvCacheConfig::default(), attn: AttnImpl::Exact, matmul: rustmlx::MatmulImpl::Exact, exec_mode: rustmlx::ExecMode::Fast, yarn: None, f32_residual: false };
    let (mut depth, mut save, mut no_cpu, mut yarn_orig, mut prompt_only) = (0.1f64, None::<String>, false, 32768u64, false);
    let mut pos = vec![];
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut val = || it.next().unwrap_or_else(|| usage()).clone();
        let num = |s: String| s.parse::<usize>().unwrap_or_else(|_| usage());
        match a.as_str() {
            "--window" => mode.kv.window = Some(num(val())),
            "--sinks" => mode.kv.sinks = num(val()),
            "--chunk" => mode.kv.prefill_chunk = Some(num(val())),
            "--quant" => {
                mode.kv.quant = match val().as_str() {
                    "q8" => Some(KvQuant::Q8),
                    "q4" => Some(KvQuant::Q4),
                    _ => usage(),
                }
            }
            "--attn" => mode.attn = val().parse()?,
            "--matmul" => mode.matmul = val().parse()?,
            "--yarn" => mode.yarn = Some((val().parse().unwrap_or_else(|_| usage()), 0)),
            "--yarn-orig" => yarn_orig = num(val()) as u64,
            "--depth" => depth = val().parse::<f64>().unwrap_or_else(|_| usage()).clamp(0.0, 1.0),
            "--save-prompt" => save = Some(val()),
            "--no-cpu" => no_cpu = true,
            "--prompt-only" => prompt_only = true,
            "--f32-residual" => mode.f32_residual = true,
            "--exact" | "--t2" => mode.exec_mode = rustmlx::ExecMode::Exact,
            _ if a.starts_with("--") => usage(),
            _ => pos.push(a.clone()),
        }
    }
    if let Some(y) = &mut mode.yarn {
        y.1 = yarn_orig;
    }
    let p = |i: usize| pos.get(i).cloned().unwrap_or_else(|| usage());
    let n = |i: usize| p(i).parse::<usize>().unwrap_or_else(|_| usage());
    match p(0).as_str() {
        "bench" => bench(&p(1), n(2), pos.get(3).map_or(32, |_| n(3)), &mode),
        "needle" => needle(&p(1), &p(2), n(3), depth, save.as_deref(), prompt_only, &mode),
        "profile" => profile(&p(1), n(2), n(3), pos.get(4).map_or(8, |_| n(4)), &mode),
        "exact" => {
            mode.exec_mode = rustmlx::ExecMode::Exact;
            exact(&p(1), &p(2), n(3), pos.get(4).map_or(3, |_| n(4)), !no_cpu, &mode)
        }
        _ => usage(),
    }
}

/// The model (and its tokenizer) on `device`, with the mode's attention and RoPE scaling.
fn load(path: &str, device: Device, mode: &Mode) -> Result<(Tokenizer, LlamaModel)> {
    let path = std::path::Path::new(path);
    let (tok, mut m) = if path.extension().is_some_and(|e| e == "gguf") {
        let g = rustmlx::gguf::Gguf::open(path, device)?;
        g.check_arch()?;
        (Tokenizer::from_gguf(&g)?, g.load_model_with(rustmlx::gguf::GgufLoadOptions { f32_residual: mode.f32_residual, ..Default::default() })?)
    } else {
        if mode.f32_residual {
            return Err(Error::Unsupported("--f32-residual applies to .gguf files only".into()));
        }
        (Tokenizer::from_file(path.join("tokenizer.json"))?, LlamaModel::load(path, device)?)
    };
    m.attn_impl = mode.attn;
    m.matmul_impl = mode.matmul;
    m.exec_mode = if device == Device::Cpu { rustmlx::ExecMode::Exact } else { mode.exec_mode };
    if let Some((f, orig)) = mode.yarn {
        let cfg = format!(r#"{{"rope_scaling": {{"rope_type": "yarn", "factor": {f:?}, "original_max_position_embeddings": {orig}}}}}"#);
        let j = rustmlx::json::parse(&cfg).map_err(|e| Error::InvalidArgument(format!("{e:?}")))?;
        m.config.rope_scaling = rustmlx::rope::scaling_from_config(&j)?;
    }
    Ok((tok, m))
}

fn describe(mode: &Mode) -> String {
    let kv = &mode.kv;
    let mut s = match kv.window {
        Some(w) => format!("window {w} + {} sinks", kv.sinks),
        None => "full".into(),
    };
    if let Some(q) = kv.quant {
        s += &format!(" q{}", q.bits);
    }
    s += &format!(", chunk {}", kv.prefill_chunk.map_or("default".into(), |c| c.to_string()));
    if mode.attn == AttnImpl::Flash {
        s += ", flash";
    }
    if let Some((f, o)) = mode.yarn {
        s += &format!(", yarn {f} x {o}");
    }
    s
}

/// Warm up the kernels and plans a measurement will use (a short prompt and two decode steps on
/// a throwaway cache in the same mode), so that the timed calls do not pay pipeline compilation.
fn warm_up(m: &LlamaModel, mode: &Mode) -> Result<()> {
    let mut cache = m.new_cache_with(mode.kv)?;
    let mut tok = m.forward(&(1000..1256).collect::<Vec<u32>>(), &mut cache, true)?.try_argmax(-1)?.to_bits()?[0];
    for _ in 0..2 {
        tok = m.forward(&[tok], &mut cache, true)?.try_argmax(-1)?.to_bits()?[0];
    }
    Ok(())
}

/// Refuse a run whose KV estimate does not fit ([`rustmlx::kvcache::check_memory`]); returns the
/// weight bytes (live after load), the estimate and the limit.
fn check(m: &LlamaModel, prompt: usize, steps: usize, mode: &Mode) -> Result<(usize, rustmlx::kvcache::KvEstimate, u64)> {
    let weights = m.weight_bytes();
    let est = m.kv_estimate(prompt, prompt + steps, &mode.kv, KvUse::PromptThenDecode);
    let limit = rustmlx::kvcache::check_memory(weights, &est)?;
    Ok((weights, est, limit))
}

/// Prefill `prompt` in one call (the cache mode chunks it), then up to `steps` greedy decode
/// steps (until a `stop` token), after a warm-up: prints speed, KV bytes, the `kv_estimate`
/// prediction and the peak of live buffers above the weights (KV plus the calls' activations);
/// returns the generated tokens (the prompt's next token, then one per step).
fn measure(m: &LlamaModel, prompt: &[u32], steps: usize, stop: &[u32], mode: &Mode) -> Result<Vec<u32>> {
    let (weights, est, limit) = check(m, prompt.len(), steps + 1, mode)?;
    warm_up(m, mode)?;
    let mut cache = m.new_cache_with(mode.kv)?;
    alloc::reset_peak();
    let t = Instant::now();
    let mut tok = m.forward(prompt, &mut cache, true)?.try_argmax(-1)?.to_bits()?[0];
    let prefill = t.elapsed().as_secs_f64();
    let prefill_peak = alloc::peak_bytes().max(0) as usize;
    let (mut out, mut ts) = (vec![tok], vec![]);
    while ts.len() < steps && !stop.contains(&tok) {
        let t = Instant::now();
        tok = m.forward(&[tok], &mut cache, true)?.try_argmax(-1)?.to_bits()?[0];
        ts.push(t.elapsed().as_secs_f64());
        out.push(tok);
    }
    ts.sort_by(f64::total_cmp);
    let med = ts.get(ts.len() / 2).copied().unwrap_or(f64::NAN);
    let gb = |b: usize| b as f64 / 1e9;
    let peak = alloc::peak_bytes().max(0) as usize;
    println!(
        "ctx {} [{}]: prefill {prefill:.1} s ({:.0} tok/s) | decode {:.2} tok/s (median of {}) | KV {:.3} GB ({} rows/layer, {} B/token) | \
         estimate: stored {:.3} GB, peak {:.3} GB (growth {:.3}, transient {:.3}) | weights {:.3} GB | live peak {:.3} GB \
         (prefill {:.3}) | peak above weights {:.3} GB | limit {:.1} GB",
        prompt.len(),
        describe(mode),
        prompt.len() as f64 / prefill,
        1.0 / med,
        ts.len(),
        gb(cache.bytes()),
        cache.capacity(),
        est.bytes_per_token,
        gb(est.bytes),
        gb(est.peak_bytes),
        gb(est.growth_bytes),
        gb(est.transient_bytes),
        gb(weights),
        gb(peak),
        gb(prefill_peak),
        gb(peak.saturating_sub(weights)),
        limit as f64 / 1e9
    );
    Ok(out)
}

fn bench(path: &str, ctx: usize, steps: usize, mode: &Mode) -> Result<()> {
    let (_, m) = load(path, Device::Gpu, mode)?;
    let prompt: Vec<u32> = (0..ctx as u32).map(|i| 1000 + (i.wrapping_mul(7919)) % 50000).collect();
    measure(&m, &prompt, steps.max(3), &[], mode)?;
    Ok(())
}

fn profile(path: &str, ctx: usize, chunk: usize, samples: usize, mode: &Mode) -> Result<()> {
    let (_, m) = load(path, Device::Gpu, mode)?;
    // the calls are `chunk` tokens each: estimate the cache as a chunked prefill
    let chunked = Mode { kv: KvCacheConfig { prefill_chunk: Some(chunk.max(1)), ..mode.kv }, attn: mode.attn, matmul: mode.matmul, exec_mode: mode.exec_mode, yarn: mode.yarn, f32_residual: mode.f32_residual };
    check(&m, ctx, 0, &chunked)?;
    warm_up(&m, mode)?;
    let mut cache = m.new_cache_with(mode.kv)?;
    let prompt: Vec<u32> = (0..ctx as u32).map(|i| 1000 + (i.wrapping_mul(7919)) % 50000).collect();
    let chunk = chunk.max(1);
    let calls = ctx.div_ceil(chunk);
    // `samples` evenly spaced calls, the last one included
    let picked: Vec<usize> = (0..samples.min(calls)).map(|k| (k + 1) * calls / samples.min(calls) - 1).collect();
    let t0 = Instant::now();
    for (i, c) in prompt.chunks(chunk).enumerate() {
        let sample = picked.contains(&i);
        if sample {
            alloc::kernel_profile();
            alloc::set_kernel_profile(true);
        }
        let (g0, t) = (alloc::gpu_seconds(), Instant::now());
        m.forward(c, &mut cache, true)?.try_argmax(-1)?.to_bits()?;
        let (wall, gpu) = (t.elapsed().as_secs_f64(), alloc::gpu_seconds() - g0);
        let (a, b) = (i * chunk, i * chunk + c.len());
        let mut line = format!("call {i} (positions {a}..{b}): {wall:.2} s wall, {gpu:.2} s GPU, {:.0} s total", t0.elapsed().as_secs_f64());
        if sample {
            alloc::set_kernel_profile(false);
            let prof = alloc::kernel_profile();
            let total: f64 = prof.iter().map(|p| p.2).sum();
            let attn: f64 = prof.iter().filter(|p| p.0.contains("ttention")).map(|p| p.2).sum();
            let top: Vec<String> = prof.iter().take(4).map(|(k, _, s)| format!("{k} {s:.2}")).collect();
            line += &format!(" | profiled: attention {attn:.2} s of {total:.2} s ({:.0}%); top {top:?}", 100.0 * attn / total.max(1e-12));
        }
        println!("{line}");
    }
    let secs = t0.elapsed().as_secs_f64();
    println!("prefill {ctx} tokens in calls of {chunk} [{}]: {secs:.0} s ({:.0} tok/s, profiled calls included)", describe(mode), ctx as f64 / secs);
    Ok(())
}

const NEEDLE: &str = "\nThe secret passphrase for the archive is \"amber-falcon-7319\". Remember it.\n";
const QUESTION: &str = "What is the secret passphrase for the archive mentioned in the text above? Reply with the passphrase only.";

/// The Qwen chat prompt with about `tokens` tokens: haystack text with the needle at `depth`.
fn needle_prompt(tok: &Tokenizer, hay: &str, tokens: usize, depth: f64) -> Result<String> {
    let wrap = |body: &str| format!("<|im_start|>user\n{body}\n\n{QUESTION}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
    let overhead = tok.encode(&wrap(NEEDLE), false)?.len();
    let ids = tok.encode_with(hay, false, false)?;
    let take = tokens.saturating_sub(overhead + 8).min(ids.len());
    let text = tok.decode(&ids[..take], false)?;
    // cut at line boundaries: the text's end, and the needle's insertion point
    let text = &text[..text.rfind('\n').unwrap_or(text.len())];
    let mut cut = ((text.len() as f64 * depth.clamp(0.0, 1.0)) as usize).min(text.len());
    while !text.is_char_boundary(cut) {
        cut -= 1;
    }
    let at = text[..cut].rfind('\n').unwrap_or(0);
    Ok(wrap(&format!("{}{NEEDLE}{}", &text[..at], &text[at..])))
}

/// The prompt as a file for `llama-completion -f`, which drops one trailing newline of the file:
/// one more `\n`, so that the GGUF reference reads exactly `prompt` (ending `</think>\n\n`, token 271).
fn for_llama_file(prompt: &str) -> String {
    format!("{prompt}\n")
}

fn needle(path: &str, hay: &str, tokens: usize, depth: f64, save: Option<&str>, prompt_only: bool, mode: &Mode) -> Result<()> {
    if prompt_only {
        // the tokenizer only (a .gguf file): write the prompt for another engine
        let g = rustmlx::gguf::Gguf::open(path, Device::Gpu)?;
        g.check_arch()?;
        let tok = Tokenizer::from_gguf(&g)?;
        let hay = std::fs::read_to_string(hay).map_err(|e| Error::Io(format!("{hay}: {e}")))?;
        let prompt = needle_prompt(&tok, &hay, tokens, depth)?;
        let f = save.ok_or_else(|| Error::InvalidArgument("--prompt-only needs --save-prompt FILE".into()))?;
        std::fs::write(f, for_llama_file(&prompt)).map_err(|e| Error::Io(format!("{f}: {e}")))?;
        println!("needle prompt: {} tokens -> {f}", tok.encode(&prompt, false)?.len());
        return Ok(());
    }
    let (tok, m) = load(path, Device::Gpu, mode)?;
    let hay = std::fs::read_to_string(hay).map_err(|e| Error::Io(format!("{hay}: {e}")))?;
    let prompt = needle_prompt(&tok, &hay, tokens, depth)?;
    if let Some(f) = save {
        std::fs::write(f, for_llama_file(&prompt)).map_err(|e| Error::Io(format!("{f}: {e}")))?;
    }
    let ids = tok.encode(&prompt, false)?;
    let stop: Vec<u32> = ["<|im_end|>", "<|endoftext|>"].iter().filter_map(|s| tok.token_to_id(s)).collect();
    let t = Instant::now();
    // 24 tokens at most: the prompt's next token and 23 decode steps
    let out = measure(&m, &ids, 23, &stop, mode)?;
    let answer = tok.decode(&out, true)?;
    let found = answer.contains("amber-falcon-7319");
    println!(
        "needle {} tokens (depth {depth}) [{}]: {:?} -> {} ({:.1} s)",
        ids.len(),
        describe(mode),
        answer.trim(),
        if found { "FOUND" } else { "MISSED" },
        t.elapsed().as_secs_f64()
    );
    Ok(())
}

fn fnv(bits: &[u32]) -> u64 {
    bits.iter().flat_map(|b| b.to_le_bytes()).fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3))
}

/// Logits bits of the prompt's last position and of `steps` greedy decode steps, and the tokens.
fn run(m: &LlamaModel, kv: KvCacheConfig, prompt: &[u32], steps: usize) -> Result<(Vec<Vec<u32>>, Vec<u32>)> {
    let mut cache = m.new_cache_with(kv)?;
    let (mut rows, mut toks) = (vec![], vec![]);
    let mut input = prompt.to_vec();
    for _ in 0..=steps {
        let bits = m.forward(&input, &mut cache, true)?.to_bits()?;
        let next = argmax(&bits);
        rows.push(bits);
        toks.push(next);
        input = vec![next];
    }
    Ok((rows, toks))
}

fn argmax(bits: &[u32]) -> u32 {
    let v = bits.iter().map(|&b| f32::from_bits(b));
    v.enumerate().fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, x)| if x > bv { (i, x) } else { (bi, bv) }).0 as u32
}

fn exact(path: &str, text: &str, tokens: usize, steps: usize, cpu: bool, mode: &Mode) -> Result<()> {
    let (tok, gpu) = load(path, Device::Gpu, mode)?;
    let text = std::fs::read_to_string(text).map_err(|e| Error::Io(format!("{text}: {e}")))?;
    let ids = tok.encode_with(&text, false, false)?;
    let prompt = &ids[..tokens.min(ids.len())];
    check(&gpu, prompt.len(), steps + 1, mode)?;
    let t = Instant::now();
    let (g_rows, g_toks) = run(&gpu, mode.kv, prompt, steps)?;
    let gpu_s = t.elapsed().as_secs_f64();
    let hashes: Vec<String> = g_rows.iter().map(|r| format!("{:016x}", fnv(r))).collect();
    println!("exact {} tokens + {steps} steps [{}]: GPU {gpu_s:.1} s, tokens {g_toks:?}, logits fnv {hashes:?}", prompt.len(), describe(mode));
    // cached decode == fresh prefill (a new cache, the prompt plus the generated tokens at once)
    let mut fresh_ok = true;
    for k in 1..=steps {
        let mut seq = prompt.to_vec();
        seq.extend_from_slice(&g_toks[..k]);
        let mut cache = gpu.new_cache_with(mode.kv)?;
        let bits = gpu.forward(&seq, &mut cache, true)?.to_bits()?;
        let same = bits == g_rows[k];
        fresh_ok &= same;
        println!("  decode step {k} == fresh prefill of {} tokens: {same}", seq.len());
    }
    drop(gpu);
    if cpu {
        let (_, cpu_m) = load(path, Device::Cpu, mode)?;
        let t = Instant::now();
        let (c_rows, c_toks) = run(&cpu_m, mode.kv, prompt, steps)?;
        let same = c_rows == g_rows && c_toks == g_toks;
        let diff = c_rows.iter().zip(&g_rows).map(|(a, b)| a.iter().zip(b).filter(|(x, y)| x != y).count()).collect::<Vec<_>>();
        println!("  GPU == CPU: {same} (differing logits per step {diff:?}; CPU {:.1} s)", t.elapsed().as_secs_f64());
        if !same {
            return Err(Error::InvalidArgument("GPU and CPU logits differ".into()));
        }
    }
    if !fresh_ok {
        return Err(Error::InvalidArgument("a cached decode step differs from the fresh prefill".into()));
    }
    Ok(())
}
