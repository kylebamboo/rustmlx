//! Multi-slot OpenAI- and reference-server-compatible HTTP server (`rustmlx serve`).
//!
//! Loads a safetensors directory or `.gguf` (including multi-shard `*-00001-of-0000N.gguf`) once
//! into unified memory and shares it across `--slots N` (`-np N`, default `2`) cooperative KV
//! cache slots on `http://<host>:<port>`.

mod cli;

use cli::{HELP, default_alias, has_modules_to_save, parse_bytes};
use rustmlx::nn::LlamaModel;
use rustmlx::serve::http::{read_request, write_error};
use rustmlx::serve::{
    LoraSpec, ModelEntryConfig, RouterConfig, ServeConfig, ServeProfile, load_router_config_file,
    serve_router_blocking, serve_with_listener_spec,
};
use rustmlx::tokenizer::Tokenizer;
use rustmlx::{AttnImpl, Device, Error, MatmulImpl, Result};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, TcpListener, TcpStream};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

#[allow(dead_code)]
fn main() -> Result<()> {
    run_cli(std::env::args().skip(1).collect())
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
    let mut multi_models: Vec<String> = Vec::new();
    let mut models_config_path: Option<String> = None;
    let mut memory_budget: Option<u64> = None;
    let mut host_set = false;
    let mut port_set = false;
    let mut metrics_set = false;
    let mut cvecs: Vec<(String, f32)> = Vec::new();
    let mut cvec_range: Option<(usize, usize)> = None;
    let mut attn: Option<AttnImpl> = None;
    let mut prefill_set = false;
    let mut slots_auto = false;
    let mut matmul = MatmulImpl::Exact;
    let mut low_mem = false;
    let mut f32_residual = false;
    let mut exact_t2 = false;
    let mut cpu = false;
    let mut only_pos = false;
    let mut draft_path: Option<String> = None;
    let mut mmproj: Option<String> = None;
    let (mut img_min, mut img_max): (Option<usize>, Option<usize>) = (None, None);
    // Flag names as given (without `=value`), so router modes can refuse what they do not apply.
    let mut seen_flags: Vec<String> = Vec::new();

    let mut args = raw_args.into_iter();
    while let Some(a) = args.next() {
        if !only_pos && a.starts_with('-') && a != "--" {
            seen_flags.push(a.split_once('=').map_or(a.as_str(), |(n, _)| n).to_string());
        }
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
        } else if a == "--prefetch" {
            rustmlx::set_prefetch_weight_files(true);
        } else if a == "--no-mmap" {
            rustmlx::set_map_weight_files(false);
        } else if a == "--low-mem" {
            low_mem = true;
        } else if a == "--mtp" {
            cfg.mtp_draft_k = Some(rustmlx::qwen4::QWEN4_MTP_DEFAULT_K);
        } else if a == "--no-mtp" {
            cfg.mtp_draft_k = Some(0);
        } else if a == "--metrics" {
            cfg.metrics = true;
            metrics_set = true;
        } else if a == "--spec-ngram" {
            cfg.spec.ngram = Some(true);
        } else if a == "--no-spec-ngram" {
            cfg.spec.ngram = Some(false);
        } else if a == "--context-shift" {
            cfg.persist.context_shift = true;
        } else if a == "--no-context-shift" {
            cfg.persist.context_shift = false;
        } else if a == "--lora-init-without-apply" {
            cfg.lora_init_without_apply = true;
        } else if a == "--control-vector-layer-range" {
            let mut num = || args.next().and_then(|v| v.parse::<usize>().ok()).unwrap_or_else(|| {
                eprintln!("--control-vector-layer-range needs two layer indices A B");
                usage()
            });
            cvec_range = Some((num(), num()));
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
                "-m" | "--model" => {
                    if let Some(prev) = model_opt.take() {
                        multi_models.push(prev);
                    }
                    if !multi_models.is_empty() || val.contains('=') {
                        multi_models.push(val);
                    } else {
                        model_opt = Some(val);
                    }
                }
                "--models-config" => models_config_path = Some(val),
                "--memory-budget" => {
                    memory_budget = Some(parse_bytes(&val).unwrap_or_else(|| bad("a byte count (K/M/G suffix allowed)")));
                }
                "--host" => {
                    cfg.host = val;
                    host_set = true;
                }
                "-p" | "--port" => {
                    cfg.port = val.parse().unwrap_or_else(|_| bad("a TCP port 0..=65535"));
                    port_set = true;
                }
                "-np" | "--slots" | "--parallel" => {
                    slots_auto = val == "auto";
                    if !slots_auto {
                        cfg.slots = val.parse().unwrap_or_else(|_| bad("a positive integer or auto"));
                    }
                }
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
                "-md" | "--model-draft" | "--draft-model" => draft_path = Some(val),
                "-mm" | "--mmproj" => mmproj = Some(val),
                "--image-min-tokens" => img_min = Some(val.parse().unwrap_or_else(|_| bad("a positive integer"))),
                "--image-max-tokens" => img_max = Some(val.parse().unwrap_or_else(|_| bad("a positive integer"))),
                "--draft-max" | "--draft" | "--draft-n" | "--spec-draft-n-max" => {
                    cfg.spec.draft_max = val.parse().unwrap_or_else(|_| bad("an integer in 1..=16"))
                }
                "--draft-min" | "--draft-n-min" | "--spec-draft-n-min" => {
                    cfg.spec.draft_min = val.parse().unwrap_or_else(|_| bad("a non-negative integer"))
                }
                "--draft-p-min" | "--spec-draft-p-min" => {
                    cfg.spec.draft_p_min = val.parse().unwrap_or_else(|_| bad("a probability in [0, 1]"))
                }
                "--spec-ngram-n-min" => cfg.spec.ngram_n_min = val.parse().unwrap_or_else(|_| bad("a positive integer")),
                "--spec-ngram-n-max" => cfg.spec.ngram_n_max = val.parse().unwrap_or_else(|_| bad("a positive integer")),
                "--spec-ngram-draft-max" => {
                    cfg.spec.ngram_draft_max = val.parse().unwrap_or_else(|_| bad("an integer in 1..=16"))
                }
                "--adapter" | "--lora" => {
                    cfg.lora.extend(val.split(',').filter(|p| !p.is_empty()).map(|p| LoraSpec { path: p.into(), scale: 1.0 }));
                }
                "--lora-scaled" => {
                    for item in val.split(',').filter(|p| !p.is_empty()) {
                        let (p, sc) = item.rsplit_once(':').unwrap_or_else(|| bad("PATH:SCALE"));
                        let scale = sc.parse().unwrap_or_else(|_| bad("PATH:SCALE with a numeric scale"));
                        cfg.lora.push(LoraSpec { path: p.into(), scale });
                    }
                }
                "--control-vector" => cvecs.push((val, 1.0)),
                "--control-vector-scaled" => {
                    let (p, sc) = val.rsplit_once(':').unwrap_or_else(|| bad("FILE:SCALE"));
                    cvecs.push((p.into(), sc.parse().unwrap_or_else(|_| bad("FILE:SCALE with a numeric scale"))));
                }
                "--attn" => attn = Some(val.parse().unwrap_or_else(|_| bad("exact or flash"))),
                "--matmul" => matmul = val.parse().unwrap_or_else(|_| bad("exact or split-k")),
                "--mtp" => cfg.mtp_draft_k = Some(val.parse().unwrap_or_else(|_| bad("0, 1, 2, or 3"))),
                "--slot-save-path" => cfg.persist.slot_save_path = Some(val.into()),
                "--cache-disk" => cfg.persist.cache_disk = Some(val.into()),
                "--cache-disk-max-size" => cfg.persist.cache_disk_max_size = parse_bytes(&val).unwrap_or_else(|| bad("a byte count (K/M/G suffix allowed)")),
                "--cache-disk-min-tokens" => cfg.persist.cache_disk_min_tokens = val.parse().unwrap_or_else(|_| bad("a positive integer")),
                "--keep" => cfg.persist.n_keep = val.parse().unwrap_or_else(|_| bad("an integer >= -1")),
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

    if let Some(cfg_path) = models_config_path {
        if model_opt.is_some() {
            return Err(Error::InvalidArgument("with --models-config, list the models in the file's \"models\" array".into()));
        }
        rustmlx::serve::check_models_config_cli_flags(seen_flags.iter().map(String::as_str))?;
        let mut loaded = load_router_config_file(Path::new(&cfg_path))?;
        if host_set {
            loaded.router.host = cfg.host;
        }
        if port_set {
            loaded.router.port = cfg.port;
        }
        if cfg.api_key.is_some() {
            loaded.router.api_key = cfg.api_key;
        }
        if metrics_set {
            loaded.router.metrics = cfg.metrics;
        }
        if let Some(mb) = memory_budget {
            loaded.router.memory_budget_bytes = Some(mb);
        }
        return serve_router_blocking(loaded.router, loaded.models);
    }

    if !multi_models.is_empty() {
        if let Some(m) = model_opt.take() {
            multi_models.push(m);
        }
        // Single-model flags have no per-model form here: refuse them rather than ignore them.
        for (set, flag, hint) in [
            (draft_path.is_some(), "--draft-model", "set \"draft_model\" per model in a --models-config file"),
            (mmproj.is_some(), "--mmproj", "name a projector per model: -m ALIAS=PATH,mmproj=PATH"),
            (img_min.is_some() || img_max.is_some(), "--image-min-tokens / --image-max-tokens", "set them per model in a --models-config file"),
            (alias_opt.is_some(), "--alias", "name each model with -m ALIAS=PATH"),
            (!cvecs.is_empty() || cvec_range.is_some(), "--control-vector*", "control vectors need a single model"),
            (low_mem, "--low-mem", "set prefill_chunk / attn / kv_quant per model in a --models-config file"),
            (slots_auto, "--slots auto", "give --slots N, or per-model \"slots\" in a --models-config file"),
        ] {
            if set {
                return Err(Error::InvalidArgument(format!(
                    "{flag} is not supported with -m ALIAS=PATH or several -m models ({hint})"
                )));
            }
        }
        let mut router_cfg = RouterConfig {
            host: cfg.host.clone(),
            port: cfg.port,
            api_key: cfg.api_key.clone(),
            metrics: cfg.metrics,
            memory_budget_bytes: memory_budget,
            default_model: None,
            auto_load: false,
            single_model_compat: false,
        };
        let device = if cpu { Device::Cpu } else { Device::Gpu };
        let exec_mode = if cpu || exact_t2 { rustmlx::ExecMode::Exact } else { rustmlx::ExecMode::Fast };
        let attn_impl = attn.unwrap_or(AttnImpl::Exact);
        let mut entries = Vec::with_capacity(multi_models.len());
        for spec in multi_models {
            let (alias, path_str, model_mmproj) = rustmlx::serve::parse_model_spec(&spec);
            let alias = alias.unwrap_or_else(|| default_alias(Path::new(&path_str)));
            let mut model_cfg = cfg.clone();
            // Each model keeps its persisted KV in its own subdirectory.
            for dir in [&mut model_cfg.persist.slot_save_path, &mut model_cfg.persist.cache_disk].into_iter().flatten() {
                *dir = dir.join(&alias);
            }
            let mut e = ModelEntryConfig::from_serve(alias, Some(path_str.into()), model_cfg);
            e.device = device;
            e.exec_mode = exec_mode;
            e.attn_impl = attn_impl;
            e.matmul_impl = matmul;
            e.f32_residual = f32_residual;
            e.mmproj = model_mmproj.map(Into::into);
            entries.push(e);
        }
        if entries.len() == 1 {
            router_cfg.single_model_compat = true;
            router_cfg.default_model = Some(entries[0].alias.clone());
        }
        return serve_router_blocking(router_cfg, entries);
    }

    let Some(model_str) = model_opt else { usage() };
    if cvec_range.is_some() && cvecs.is_empty() {
        return Err(Error::InvalidArgument(
            "--control-vector-layer-range needs --control-vector or --control-vector-scaled".into(),
        ));
    }
    cfg.validate()?;
    cfg.kv_config.prefill_chunk = Some(cfg.prefill_chunk);

    // Bind the live TCP listener at t = 0 ms and serve `503 Loading model` until weights and
    // warmup complete (matches the reference server's readiness probing, avoiding ECONNREFUSED windows).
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
    if rustmlx::encoder::is_encoder_path(path) {
        // decoder-only flags: refuse rather than ignore them
        for (set, flag) in [
            (draft_path.is_some(), "--draft-model"),
            (mmproj.is_some(), "--mmproj"),
            (!cvecs.is_empty(), "--control-vector"),
            (f32_residual, "--f32-residual"),
            (attn == Some(AttnImpl::Flash), "--attn flash"),
        ] {
            if set {
                return Err(Error::InvalidArgument(format!("{flag} does not apply to a bidirectional encoder model")));
            }
        }
        rustmlx::serve::refuse_decoder_options(&cfg)?;
        let (mut enc_model, tok) = rustmlx::encoder::EncoderModel::load_with_tokenizer(path, device)?;
        enc_model.set_exec_mode(if cpu || exact_t2 {
            rustmlx::ExecMode::Exact
        } else {
            rustmlx::ExecMode::Fast
        });
        eprintln!(
            "loaded encoder {} in {:.2?} (arch={}, {:?}, dim={}, max_seq={})",
            path.display(),
            t0.elapsed(),
            enc_model.arch_name(),
            device,
            enc_model.embedding_dim(),
            enc_model.max_seq_len(),
        );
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
            "rustmlx serve (encoder) listening on http://{local_addr} (alias={:?}, dim={}, max_seq={})",
            cfg.alias,
            enc_model.embedding_dim(),
            enc_model.max_seq_len(),
        );
        let shutdown = Arc::new(AtomicBool::new(false));
        return rustmlx::serve::serve_encoder_with_listener(enc_model, tok, cfg, listener, shutdown);
    }
    // MTP blocks are only loaded when MTP can run (`--mtp 0` / `--no-mtp` and `--draft-model` disable it).
    let skip_mtp = cfg.mtp_draft_k == Some(0) || draft_path.is_some();
    let (tok, mut model) = if path.extension().is_some_and(|e| e == "gguf") {
        let g = rustmlx::gguf::Gguf::open(path, device)?;
        g.check_arch()?;
        (Tokenizer::from_gguf(&g)?, g.load_model_with(rustmlx::gguf::GgufLoadOptions { f32_residual, skip_mtp })?)
    } else {
        if f32_residual {
            return Err(Error::Unsupported("--f32-residual applies to .gguf files only".into()));
        }
        (Tokenizer::from_file(path.join("tokenizer.json"))?, LlamaModel::load(path, device)?)
    };
    // Persisted KV (slot files, disk prompt cache) is only valid for the same weights: fold every
    // loaded adapter (and its startup scale) into the model identity. The per-request adapter set
    // is handled by the server (only base-set KV is persisted).
    let mut model_id = rustmlx::serve::slot_store::file_identity(path);
    for l in &cfg.lora {
        model_id.push_str(&format!("+lora:{}@{}", rustmlx::serve::slot_store::file_identity(Path::new(&l.path)), l.scale));
    }
    if cfg.lora.len() == 1 && !cfg.lora_init_without_apply && cfg.lora[0].scale == 1.0 && has_modules_to_save(&cfg.lora[0].path) {
        // modules_to_save replaces base weights: only attachable globally (no per-request selection).
        eprintln!("{}: adapter has modules_to_save: attached globally (per-request \"lora\" unavailable)", cfg.lora[0].path);
        rustmlx::lora::LoraAdapter::load_into(&cfg.lora[0].path, &mut model)?;
        cfg.lora.clear();
    }
    if !cvecs.is_empty() {
        model.steer = rustmlx::steer::load_control_vectors(&cvecs, cvec_range, &model)?;
    }
    cfg.persist.model_id = model_id;
    if low_mem {
        rustmlx::alloc::set_max_cached_bytes(256 << 20);
        if !prefill_set {
            cfg.prefill_chunk = 512;
        }
        if attn.is_none() && model.low_mem_flash() {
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

    if let Some(mm) = &mmproj {
        let tm = Instant::now();
        let exec = model.exec_mode;
        let store = rustmlx::vision::attach(&mut model, &tok, Path::new(mm), exec, (img_min, img_max))?;
        if let Some(vc) = store.config() {
            eprintln!("loaded vision projector {mm} ({:?}, {} layers) in {:.2?}", vc.kind, vc.n_layer, tm.elapsed());
        }
    } else if img_min.is_some() || img_max.is_some() {
        return Err(Error::InvalidArgument("--image-min-tokens / --image-max-tokens need --mmproj".into()));
    }

    // Validate KV cache configuration and multi-slot working-set memory upfront.
    let _ = model.new_cache_with(cfg.kv_config)?;
    let draft = match &draft_path {
        Some(dp) => Some(load_draft(Path::new(dp), &model, &tok, device, f32_residual, &cfg)?),
        None => None,
    };
    let weight_bytes = model.weight_bytes() + draft.as_ref().map_or(0, LlamaModel::weight_bytes);
    let weight_gib = weight_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
    let est = model.kv_estimate(
        cfg.prefill_chunk.min(cfg.ctx_size),
        cfg.ctx_size,
        &cfg.kv_config,
        rustmlx::kvcache::KvUse::MultiTurn,
    );
    if slots_auto {
        let auto = rustmlx::serve::auto_slots(&model, weight_bytes as u64, est.bytes as u64, cfg.mtp_draft_k);
        eprintln!("--slots auto -> {auto}");
        cfg.slots = auto.slots;
    }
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
    let (_handle, res) = serve_with_listener_spec(listener, &model, draft.as_ref(), &tok, cfg, None)?;
    res
}

/// Load `--draft-model`, check it against the target (vocab, tokenizer, architecture) and warm it up.
fn load_draft(
    path: &Path, target: &LlamaModel, tok: &Tokenizer, device: Device, f32_residual: bool, cfg: &ServeConfig,
) -> Result<LlamaModel> {
    let t0 = Instant::now();
    let (dtok, mut dm) = if path.extension().is_some_and(|e| e == "gguf") {
        let g = rustmlx::gguf::Gguf::open(path, device)?;
        g.check_arch()?;
        (Tokenizer::from_gguf(&g)?, g.load_model_with(rustmlx::gguf::GgufLoadOptions { f32_residual, skip_mtp: true })?)
    } else {
        (Tokenizer::from_file(path.join("tokenizer.json"))?, LlamaModel::load(path, device)?)
    };
    dm.attn_impl = target.attn_impl;
    dm.matmul_impl = target.matmul_impl;
    dm.exec_mode = target.exec_mode;
    rustmlx::serve::check_draft_model(target, tok, &dm, Some(&dtok), cfg.kv_config)?;
    if device == Device::Gpu
        && let Ok(mut c) = dm.new_cache_with(cfg.kv_config)
        && let Ok(l) = dm.forward(&[0u32; 8], &mut c, true)
    {
        let _ = l.eval();
    }
    eprintln!(
        "loaded draft model {} in {:.2?} ({} layers, weights {:.2} GiB)",
        path.display(),
        t0.elapsed(),
        dm.config.num_layers,
        dm.weight_bytes() as f64 / (1024.0 * 1024.0 * 1024.0)
    );
    Ok(dm)
}
