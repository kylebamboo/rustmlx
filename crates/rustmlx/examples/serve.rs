//! Multi-slot OpenAI- and `llama-server`-compatible HTTP server (`rustmlx serve`).
//!
//! Loads a safetensors directory or `.gguf` (including multi-shard `*-00001-of-0000N.gguf`) once
//! into unified memory and shares it across `--slots N` (`-np N`, default `2`) cooperative KV
//! cache slots on `http://<host>:<port>`.

use rustmlx::nn::LlamaModel;
use rustmlx::serve::{ServeConfig, serve_blocking};
use rustmlx::tokenizer::Tokenizer;
use rustmlx::{AttnImpl, Device, Error, MatmulImpl, Result};
use std::net::TcpListener;
use std::path::Path;
use std::time::Instant;

const HELP: &str = "\
rustmlx serve — zero-crate OpenAI-compatible multi-slot HTTP server (safetensors dir or .gguf)

usage:
  rustmlx serve [OPTIONS] [--] <model-dir-or.gguf>
  rustmlx serve -m <model-dir-or.gguf> [OPTIONS]

server & slot options:
  -m, --model PATH                 Model safetensors directory or .gguf file
  --host ADDR                      Bind address (default: 127.0.0.1)
  -p, --port PORT                  Bind TCP port (default: 8080; 0 = ephemeral)
  -np, --slots N                   Concurrent KV cache slots sharing the loaded model (default: 2)
  -c, --ctx-size N                 Max context tokens (prompt + completion) per slot (default: 32768)
  --prefill-chunk N                Prompt tokens processed per cooperative slot tick (default: 2048)
  --max-tokens N                   Default max_tokens when omitted in request JSON (default: 512)
  --alias NAME                     Model ID served in /v1/models and responses (default: file stem)
  --api-key KEY                    Optional Bearer API key required on HTTP requests
  --reasoning-format deepseek|none Split <think>...</think> into reasoning_content (default: deepseek)

adapter, attention & KV cache options:
  --adapter DIR                    Attach a PEFT / Unsloth / rustmlx LoRA, DoRA, or IA3 adapter
  --attn exact|flash               Attention kernel (default: exact; use flash for long context)
  --matmul exact|split-k           Dense matmul schedule (default: exact)
  --kv-dtype default|bf16|f16|f32  KV cache store dtype (default: bf16 on f32/GGUF models)
  --kv-quant none|q8|q4            Group-64 affine KV quantisation (default: none)
  --kv-window N                    Sliding-window ring KV capacity >= 1 (default: full history)
  --kv-sinks S                     Pinned initial sink tokens >= 0 (requires --kv-window)
  --f32-residual                   F32 residual stream on F16/BF16 GGUF files
  --cpu                            Run on pure-Rust CPU reference stream (GPU == CPU bit-exact)
  -h, --help                       Print this help and exit

endpoints:
  GET  /health, /v1/models, /props, /slots
  POST /v1/chat/completions        OpenAI chat completions (stream: true SSE & stream: false JSON)
  POST /v1/completions, /completion Raw text completions (stream: true SSE & stream: false JSON)

example:
  rustmlx serve --port 8090 --slots 2 --ctx-size 32768 --alias qwen4-35b model.gguf";

#[allow(dead_code)]
fn main() -> Result<()> {
    run_cli(std::env::args().skip(1).collect())
}

fn default_alias(path: &Path) -> String {
    let raw = path
        .file_stem()
        .or_else(|| path.file_name())
        .and_then(|s| s.to_str())
        .unwrap_or("rustmlx");
    // Strip trailing `-00001-of-00002` multi-shard suffix when present.
    if let Some(pos) = raw.find("-00001-of-") {
        raw[..pos].to_string()
    } else {
        raw.to_string()
    }
}

pub fn run_cli(raw_args: Vec<String>) -> Result<()> {
    let usage = || -> ! {
        eprintln!(
            "usage: rustmlx serve [--host ADDR] [--port PORT] [--slots N] [--ctx-size N] [--alias NAME] [OPTIONS] <model-dir-or.gguf>\nRun `rustmlx serve --help` for full option details."
        );
        std::process::exit(2)
    };

    let mut cfg = ServeConfig::default();
    let mut alias_opt: Option<String> = None;
    let mut model_opt: Option<String> = None;
    let mut adapter: Option<String> = None;
    let mut attn = AttnImpl::Exact;
    let mut matmul = MatmulImpl::Exact;
    let mut f32_residual = false;
    let mut cpu = false;
    let mut only_pos = false;

    let mut args = raw_args.into_iter();
    while let Some(a) = args.next() {
        if !only_pos && (a == "-h" || a == "--help") {
            println!("{HELP}");
            return Ok(());
        } else if !only_pos && a == "--" {
            only_pos = true;
        } else if only_pos || !a.starts_with('-') {
            if model_opt.is_some() {
                eprintln!("unexpected extra positional argument {a:?}");
                usage();
            }
            model_opt = Some(a);
        } else if a == "--cpu" {
            cpu = true;
        } else if a == "--f32-residual" {
            f32_residual = true;
        } else {
            let (name, inline) = match a.split_once('=') {
                Some((n, v)) => (n.to_string(), Some(v.to_string())),
                None => (a.clone(), None),
            };
            let Some(val) = inline.or_else(|| args.next()) else {
                eprintln!("{name} needs a value");
                usage()
            };
            let bad = |what: &str| -> ! {
                eprintln!("{name}: expected {what}, got {val:?}");
                usage()
            };
            match name.as_str() {
                "-m" | "--model" => model_opt = Some(val),
                "--host" => cfg.host = val,
                "-p" | "--port" => cfg.port = val.parse().unwrap_or_else(|_| bad("a TCP port 0..=65535")),
                "-np" | "--slots" | "--parallel" => cfg.slots = val.parse().unwrap_or_else(|_| bad("a positive integer")),
                "-c" | "--ctx-size" => cfg.ctx_size = val.parse().unwrap_or_else(|_| bad("an integer >= 2")),
                "--prefill-chunk" => cfg.prefill_chunk = val.parse().unwrap_or_else(|_| bad("a positive integer")),
                "--max-tokens" | "-n" => cfg.default_max_tokens = val.parse().unwrap_or_else(|_| bad("a non-negative integer")),
                "--alias" => alias_opt = Some(val),
                "--api-key" => cfg.api_key = Some(val),
                "--reasoning-format" => match val.as_str() {
                    "deepseek" | "auto" => cfg.reasoning_split = true,
                    "none" => cfg.reasoning_split = false,
                    _ => bad("deepseek or none"),
                },
                "--adapter" => adapter = Some(val),
                "--attn" => attn = val.parse().unwrap_or_else(|_| bad("exact or flash")),
                "--matmul" => matmul = val.parse().unwrap_or_else(|_| bad("exact or split-k")),
                "--kv-window" => cfg.kv_config.window = Some(val.parse().unwrap_or_else(|_| bad("a positive integer"))),
                "--kv-sinks" => cfg.kv_config.sinks = val.parse().unwrap_or_else(|_| bad("a non-negative integer")),
                "--kv-quant" => {
                    cfg.kv_config.quant = rustmlx::kvcache::parse_kv_quant(&val).unwrap_or_else(|e| {
                        eprintln!("{name}: {e}");
                        usage()
                    })
                }
                "--kv-dtype" => {
                    cfg.kv_config.store_dtype = rustmlx::kvcache::parse_kv_dtype(&val).unwrap_or_else(|e| {
                        eprintln!("{name}: {e}");
                        usage()
                    })
                }
                _ => {
                    eprintln!("unknown flag {name}");
                    usage()
                }
            }
        }
    }

    let Some(model_str) = model_opt else { usage() };
    cfg.validate()?;
    cfg.kv_config.prefill_chunk = Some(cfg.prefill_chunk);

    // Pre-flight TCP port availability check before loading multi-GB weights.
    if cfg.port != 0 {
        let probe_addr = format!("{}:{}", cfg.host, cfg.port);
        let probe = TcpListener::bind(&probe_addr)
            .map_err(|e| Error::Io(format!("cannot bind {probe_addr}: {e}")))?;
        drop(probe);
    }

    let path = Path::new(&model_str);
    cfg.alias = alias_opt.unwrap_or_else(|| default_alias(path));
    let device = if cpu { Device::Cpu } else { Device::Gpu };

    let t0 = Instant::now();
    let (tok, mut model) = if path.extension().is_some_and(|e| e == "gguf") {
        let g = rustmlx::gguf::Gguf::open(path, device)?;
        g.check_arch()?;
        (Tokenizer::from_gguf(&g)?, g.load_model_with(rustmlx::gguf::GgufLoadOptions { f32_residual })?)
    } else {
        if f32_residual {
            return Err(Error::Unsupported("--f32-residual applies to .gguf files only".into()));
        }
        (Tokenizer::from_file(path.join("tokenizer.json"))?, LlamaModel::load(path, device)?)
    };
    if let Some(ad) = &adapter {
        rustmlx::lora::LoraAdapter::load_into(ad, &mut model)?;
    }
    model.attn_impl = attn;
    model.matmul_impl = matmul;

    // Validate KV cache configuration and multi-slot working-set memory upfront.
    let _ = model.new_cache_with(cfg.kv_config)?;
    let weight_bytes = rustmlx::alloc::live_bytes().max(0) as usize;
    let weight_gib = weight_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
    let est = model.kv_estimate(
        cfg.prefill_chunk.min(cfg.ctx_size),
        cfg.ctx_size,
        &cfg.kv_config,
        rustmlx::kvcache::KvUse::MultiTurn,
    );
    let other_slots_kv = est.bytes.saturating_mul(cfg.slots.saturating_sub(1));
    rustmlx::kvcache::check_memory(weight_bytes.saturating_add(other_slots_kv), &est)?;
    eprintln!(
        "loaded {} in {:.2?} ({} layers, {:?}, weights {:.2} GiB, per-slot KV @ {} ctx = {:.2} GiB x {} slots)",
        path.display(),
        t0.elapsed(),
        model.config.num_layers,
        device,
        weight_gib,
        cfg.ctx_size,
        est.bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        cfg.slots
    );

    serve_blocking(&model, &tok, cfg)
}
