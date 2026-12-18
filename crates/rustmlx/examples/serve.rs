//! Multi-slot OpenAI- and `llama-server`-compatible HTTP server (`rustmlx serve`).
//!
//! Loads a safetensors directory or `.gguf` (including multi-shard `*-00001-of-0000N.gguf`) once
//! into unified memory and shares it across `--slots N` (`-np N`, default `2`) cooperative KV
//! cache slots on `http://<host>:<port>`.

use rustmlx::nn::LlamaModel;
use rustmlx::serve::http::{read_request, write_error};
use rustmlx::serve::{ServeConfig, ServeProfile, serve_with_listener};
use rustmlx::tokenizer::Tokenizer;
use rustmlx::{AttnImpl, Device, Error, MatmulImpl, Result};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, TcpListener, TcpStream};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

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
  --profile auto|interactive|batch Cooperative prefill sizing profile (default: auto)
  --coop-prefill-chunk N           Pin cooperative prefill chunk cap while sibling slots decode (overrides --profile)
  --max-tokens N                   Default max_tokens when omitted in request JSON (default: 512)
  --alias NAME                     Model ID served in /v1/models and responses (default: file stem)
  --api-key KEY                    Optional Bearer API key required on HTTP requests
  --reasoning-format deepseek|none Split <think>...</think> into reasoning_content (default: deepseek)
  --jinja / --no-jinja             Render GGUF/HF Jinja chat_template (default: --jinja on)
  --chat-template NAME_OR_JINJA    Override chat template (preset name or inline Jinja2 string)
  --chat-template-file PATH        Load override Jinja2 chat template from file
  --chat-template-kwargs JSON      Default JSON object kwargs passed to Jinja2 chat template

adapter, attention & KV cache options:
  --adapter DIR                    Attach a PEFT / Unsloth / rustmlx LoRA, DoRA, or IA3 adapter
  --attn exact|flash               Attention kernel (default: exact; use flash for long context)
  --matmul exact|split-k           Dense matmul schedule (default: exact)
  --kv-dtype default|bf16|f16|f32  KV cache store dtype (default: bf16 on f32/GGUF models)
  --kv-quant none|q8|q4            Group-64 affine KV quantisation (default: none)
  --kv-window N                    Sliding-window ring KV capacity >= 1 (default: full history)
  --kv-sinks S                     Pinned initial sink tokens >= 0 (requires --kv-window)
  --mtp[=K]                        Qwen4 NextN/MTP speculative draft depth (default: 3; --no-mtp disables)
  --low-mem                        Low-memory preset (256 MiB pool cap, 512 prefill chunk, flash + q8 KV where supported)
  --f32-residual                   F32 residual stream on F16/BF16 GGUF files
  --exact, --t2                    Tier T2 pure-FMA bit-exact mode (0-ULP GPU == CPU; typically 2-3x slower on GEMMs)
  --cpu                            Run on pure-Rust CPU reference stream (implies --exact)
  -h, --help                       Print this help and exit

endpoints:
  GET  /health, /v1/models, /props, /slots
  POST /v1/chat/completions        OpenAI chat (SSE/JSON, response_format, grammar, 3-family tools)
  POST /v1/completions, /completion Raw text completions (SSE/JSON, grammar, extended samplers)
  POST /v1/embeddings, /v1/rerank  Causal embeddings (Last/Mean, Matryoshka, base64) & reranking
  POST /v1/messages                Anthropic Messages API (+ /v1/messages/count_tokens)
  GET  /api/version, /api/tags, /api/ps  Ollama discovery shim
  POST /api/chat, /api/generate, /api/embed  Ollama NDJSON/JSON chat, generate, and embeddings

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
    let mut attn: Option<AttnImpl> = None;
    let mut prefill_set = false;
    let mut matmul = MatmulImpl::Exact;
    let mut low_mem = false;
    let mut f32_residual = false;
    let mut exact_t2 = false;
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
        } else if a == "--exact" || a == "--t2" {
            exact_t2 = true;
        } else if a == "--f32-residual" {
            f32_residual = true;
        } else if a == "--low-mem" {
            low_mem = true;
        } else if a == "--mtp" {
            cfg.mtp_draft_k = Some(rustmlx::qwen4::QWEN4_MTP_DEFAULT_K);
        } else if a == "--no-mtp" {
            cfg.mtp_draft_k = Some(0);
        } else if a == "--jinja" {
            cfg.jinja = true;
        } else if a == "--no-jinja" {
            cfg.jinja = false;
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
                "--prefill-chunk" => {
                    cfg.prefill_chunk = val.parse().unwrap_or_else(|_| bad("a positive integer"));
                    prefill_set = true;
                }
                "--profile" => {
                    cfg.profile = ServeProfile::parse(&val).unwrap_or_else(|_| bad("auto, interactive, or batch"));
                }
                "--coop-prefill-chunk" => {
                    cfg.coop_prefill_chunk = Some(val.parse().unwrap_or_else(|_| bad("a positive integer")));
                }
                "--max-tokens" | "-n" => cfg.default_max_tokens = val.parse().unwrap_or_else(|_| bad("a non-negative integer")),
                "--alias" => alias_opt = Some(val),
                "--api-key" => cfg.api_key = Some(val),
                "--chat-template" => cfg.chat_template = Some(val),
                "--chat-template-file" => {
                    let tmpl_str = std::fs::read_to_string(&val)
                        .map_err(|e| Error::Io(format!("read --chat-template-file {val}: {e}")))?;
                    cfg.chat_template = Some(tmpl_str);
                }
                "--chat-template-kwargs" => cfg.chat_template_kwargs = Some(val),
                "--reasoning-format" => match val.as_str() {
                    "deepseek" | "auto" => cfg.reasoning_split = true,
                    "none" => cfg.reasoning_split = false,
                    _ => bad("deepseek or none"),
                },
                "--adapter" => adapter = Some(val),
                "--attn" => attn = Some(val.parse().unwrap_or_else(|_| bad("exact or flash"))),
                "--matmul" => matmul = val.parse().unwrap_or_else(|_| bad("exact or split-k")),
                "--mtp" => cfg.mtp_draft_k = Some(val.parse().unwrap_or_else(|_| bad("0, 1, 2, or 3"))),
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

    // Bind the live TCP listener at t = 0 ms and serve `503 Loading model` until weights and
    // warmup complete (matches `llama-server` readiness probing, avoiding ECONNREFUSED windows).
    let bind_addr = format!("{}:{}", cfg.host, cfg.port);
    let listener = TcpListener::bind(&bind_addr)
        .map_err(|e| Error::Io(format!("cannot bind {bind_addr}: {e}")))?;
    let local_addr = listener.local_addr().map_err(|e| Error::Io(format!("local_addr: {e}")))?;
    let loading_done = Arc::new(AtomicBool::new(false));
    let loading_handle = listener.try_clone().ok().map(|clone_listener| {
        let done = Arc::clone(&loading_done);
        std::thread::spawn(move || {
            for incoming in clone_listener.incoming() {
                if done.load(Ordering::Acquire) {
                    break;
                }
                if let Ok(mut stream) = incoming {
                    let _ = stream.set_read_timeout(Some(Duration::from_millis(200)));
                    let _ = stream.set_write_timeout(Some(Duration::from_millis(200)));
                    let _ = read_request(&stream);
                    let _ = write_error(&mut stream, 503, "unavailable_error", "Loading model");
                }
            }
        })
    });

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
    if low_mem {
        rustmlx::alloc::set_max_cached_bytes(256 << 20);
        if !prefill_set {
            cfg.prefill_chunk = 512;
        }
        if attn.is_none()
            && model.qwen4.is_none()
            && model.inkling2.is_none()
            && model.llama4.is_none()
            && model.gemma4.is_none()
            && model.config.head_dim <= 256
        {
            attn = Some(AttnImpl::Flash);
        }
        cfg.kv_config.prefill_chunk = Some(cfg.prefill_chunk);
        let prelim_attn = attn.unwrap_or(AttnImpl::Exact);
        if cfg.kv_config.quant.is_none()
            && cfg.kv_config.store_dtype.is_none()
            && !(prelim_attn == AttnImpl::Flash && cfg.kv_config.window.is_some())
        {
            let probe = rustmlx::kvcache::KvCacheConfig {
                quant: Some(rustmlx::kvcache::KvQuant::Q8),
                ..cfg.kv_config
            };
            if model.new_cache_with(probe).is_ok() {
                cfg.kv_config.quant = Some(rustmlx::kvcache::KvQuant::Q8);
            }
        }
    }
    cfg.kv_config.prefill_chunk = Some(cfg.prefill_chunk);
    model.attn_impl = attn.unwrap_or(AttnImpl::Exact);
    model.matmul_impl = matmul;
    model.exec_mode = if cpu || exact_t2 {
        rustmlx::ExecMode::Exact
    } else {
        rustmlx::ExecMode::Fast
    };

    // Validate KV cache configuration and multi-slot working-set memory upfront.
    let _ = model.new_cache_with(cfg.kv_config)?;
    let weight_bytes = model.weight_bytes();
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

    // Startup PSO & fusion warmup (`T = 16` prefill + `T = 1` decode on a throwaway cache)
    // so the first client request avoids Metal pipeline JIT compilation stalls.
    if device == Device::Gpu
        && let Ok(mut warm_cache) = model.new_cache_with(cfg.kv_config)
    {
        let warm_tok = 0u32;
        let warm_prompt = vec![warm_tok; 16.min(cfg.ctx_size.saturating_sub(1)).max(1)];
        let tw = Instant::now();
        if let Ok(logits) = model.forward(&warm_prompt, &mut warm_cache, false) {
            let _ = logits.eval();
            if let Ok(dec) = model.forward(&[warm_tok], &mut warm_cache, false) {
                let _ = dec.eval();
            }
        }
        eprintln!("warmed up GPU pipelines in {:.2?}", tw.elapsed());
    }

    loading_done.store(true, Ordering::Release);
    let wake_addr = if local_addr.ip().is_unspecified() {
        let lo = match local_addr.ip() {
            IpAddr::V4(_) => IpAddr::V4(Ipv4Addr::LOCALHOST),
            IpAddr::V6(_) => IpAddr::V6(Ipv6Addr::LOCALHOST),
        };
        SocketAddr::new(lo, local_addr.port())
    } else {
        local_addr
    };
    let _ = TcpStream::connect(wake_addr);
    if let Some(h) = loading_handle {
        let _ = h.join();
    }
    eprintln!(
        "rustmlx serve listening on http://{local_addr} (alias={:?}, slots={}, ctx_size={}, prefill_chunk={})",
        cfg.alias, cfg.slots, cfg.ctx_size, cfg.prefill_chunk
    );
    let (_handle, res) = serve_with_listener(listener, &model, &tok, cfg, None)?;
    res
}
