//! Zero-dependency OpenAI- and reference-server-compatible multi-slot HTTP inference server.
//!
//! Shares a single [`LlamaModel`] in unified memory across `--slots N` concurrent [`KvCache`]
//! slots via [`engine::run_engine_loop`], exposing:
//! - `GET /health`, `GET /v1/models`, `GET /props`, `GET /slots`
//! - `POST /v1/chat/completions` (`stream: false` JSON and `stream: true` SSE, with `<think>`
//!   `reasoning_content` splitting and multi-turn KV prefix reuse)
//! - `POST /v1/completions` / `POST /completion` (`stream: false` and `stream: true`)
//! - `POST /tokenize`, `POST /detokenize`, `POST /apply-template`, `GET /metrics` (`--metrics`)

pub mod anthropic;
mod batch_prefill;
pub use batch_prefill::ServeProfile;
mod batch_profile;
mod batch_sample;
mod batch_step;
pub mod chat;
pub mod config;
pub use config::{
    LoadedRouterFile, check_models_config_cli_flags, load_router_config_file, parse_byte_size, parse_model_spec, parse_router_config_json,
};
mod coordinator;
mod ctx_shift;
mod disk_cache;
pub mod embed;
pub mod encoder;
pub use encoder::{EncoderLimits, refuse_decoder_options, serve_encoder_with_limits, serve_encoder_with_listener};
pub mod engine;
pub mod http;
mod loader;
pub mod media;
pub mod logprobs;
mod metrics;
mod lora_set;
pub use lora_set::{AdapterSetKey, LoraSpec};
use lora_set::load_bank_entries;
pub mod ollama;
mod openai;
pub mod params;
mod radix;
mod responses;
pub mod router;
pub use router::{DrainReason, ModelEntryConfig, ModelHandle, ModelState, PreloadedModel, Router, RouterConfig, StepHook};
mod router_serve;
pub use router_serve::{RouterShutdownHandle, serve_router_blocking, serve_router_preloaded, serve_router_with_listener};
pub mod slot_store;
pub use slot_store::PersistConfig;
mod slots;
mod spec;
pub use spec::{
    MAX_DRAFT_VOCAB_DIFF, MAX_SERVE_DRAFT, SpecConfig, SpecCounters, SpecCountersSnapshot, SpecSourceStats,
    check_draft_arch, check_draft_model, fail_batched_draft_steps_for_tests, fail_draft_picks_after_token_for_tests,
    fail_next_draft_cache_resets_for_tests, fail_next_lone_draft_steps_for_tests,
};
pub use slots::{AutoSlots, auto_slots, auto_slots_from, usable_memory};
pub mod stream;
pub mod tokenize;
pub mod tools;
mod watcher;

use crate::json::{self, Json};
use crate::kvcache::KvCacheConfig;
use crate::nn::LlamaModel;
use crate::tokenizer::Tokenizer;
use crate::{Error, Result};
use chat::{ChatRenderConfig, json_quote};
use engine::{SharedScheduler, run_engine_loop};
use watcher::ConnQueue;
use http::{HttpRequest, read_request, write_cors_preflight, write_error, write_json};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::{Arc, mpsc};

/// Configuration for [`serve_with_listener`] / [`serve_blocking`].
#[derive(Clone, Debug)]
pub struct ServeConfig {
    pub host: String,
    pub port: u16,
    pub slots: usize,
    pub ctx_size: usize,
    pub prefill_chunk: usize,
    pub profile: ServeProfile,
    pub coop_prefill_chunk: Option<usize>,
    pub default_max_tokens: usize,
    pub alias: String,
    pub api_key: Option<String>,
    pub reasoning_split: bool,
    pub kv_config: KvCacheConfig,
    /// Optional NextN/MTP speculative draft depth override for models with an MTP head (Qwen4,
    /// DeepSeek2 / GLM, GLM-5; `None` = the head's default, `3`; `Some(0)` disables MTP speculation).
    pub mtp_draft_k: Option<usize>,
    /// Enable pure-Rust Jinja2 rendering of `tokenizer.chat_template` (default `true`, matching the reference server).
    pub jinja: bool,
    /// Optional Jinja2 template source or preset name override (`--chat-template` / `--chat-template-file`).
    pub chat_template: Option<String>,
    /// Optional JSON object of default Jinja2 context kwargs (`--chat-template-kwargs`).
    pub chat_template_kwargs: Option<String>,
    /// Expose Prometheus `GET /metrics` (`--metrics`, default off like the reference server).
    pub metrics: bool,
    /// Speculative decoding knobs (`--draft-*`, `--spec-ngram*`); the draft model itself is passed
    /// to [`serve_with_listener_spec`].
    pub spec: SpecConfig,
    /// Slot save/restore, disk prompt cache and context shift (`slot_store::PersistConfig`).
    pub persist: PersistConfig,
    /// Runtime LoRA adapters (`--lora`, `--lora-scaled`), selectable per request by index.
    pub lora: Vec<LoraSpec>,
    /// Load every `lora` adapter with global scale 0 (`--lora-init-without-apply`).
    pub lora_init_without_apply: bool,
}

impl Default for ServeConfig {
    fn default() -> Self {
        ServeConfig {
            host: "127.0.0.1".into(),
            port: 8080,
            slots: 2,
            ctx_size: 32768,
            prefill_chunk: 2048,
            profile: ServeProfile::Auto,
            coop_prefill_chunk: None,
            default_max_tokens: 512,
            alias: "rustmlx".into(),
            api_key: None,
            reasoning_split: true,
            kv_config: KvCacheConfig::default(),
            mtp_draft_k: None,
            jinja: true,
            chat_template: None,
            chat_template_kwargs: None,
            metrics: false,
            spec: SpecConfig::default(),
            persist: PersistConfig::default(),
            lora: Vec::new(),
            lora_init_without_apply: false,
        }
    }
}

impl ServeConfig {
    pub fn validate(&self) -> Result<()> {
        if self.slots == 0 {
            return Err(Error::InvalidArgument("--slots must be >= 1".into()));
        }
        if self.ctx_size < 2 {
            return Err(Error::InvalidArgument("--ctx-size must be >= 2".into()));
        }
        if self.prefill_chunk == 0 {
            return Err(Error::InvalidArgument("--prefill-chunk must be >= 1".into()));
        }
        if self.coop_prefill_chunk == Some(0) {
            return Err(Error::InvalidArgument("--coop-prefill-chunk must be >= 1".into()));
        }
        self.spec.validate()
    }
}

/// Handle capable of cleanly stopping a running [`serve_with_listener`] instance.
#[derive(Clone)]
pub struct ShutdownHandle {
    addr: SocketAddr,
    sched: Arc<SharedScheduler>,
}

impl ShutdownHandle {
    pub fn local_addr(&self) -> SocketAddr {
        self.addr
    }

    /// Server-wide speculative decoding counters (draft model / n-gram).
    pub fn spec_counters(&self) -> SpecCountersSnapshot {
        self.sched.spec_counters()
    }

    pub fn shutdown(&self) {
        self.sched.signal_shutdown();
        let _ = TcpStream::connect(self.addr);
    }
}

/// Bind `cfg.host:cfg.port` and run the multi-slot server on the calling thread until shutdown.
pub fn serve_blocking(model: &LlamaModel, tok: &Tokenizer, cfg: ServeConfig) -> Result<()> {
    cfg.validate()?;
    let bind_addr = format!("{}:{}", cfg.host, cfg.port);
    let listener = TcpListener::bind(&bind_addr)
        .map_err(|e| Error::Io(format!("bind {bind_addr}: {e}")))?;
    let local = listener.local_addr().map_err(|e| Error::Io(format!("local_addr: {e}")))?;
    eprintln!(
        "rustmlx serve listening on http://{local} (alias={:?}, slots={}, ctx_size={}, prefill_chunk={})",
        cfg.alias, cfg.slots, cfg.ctx_size, cfg.prefill_chunk
    );
    let (_handle, res) = serve_with_listener(listener, model, tok, cfg, None)?;
    res
}

/// Run the multi-slot HTTP server on an already-bound [`TcpListener`].
/// If `on_ready` is provided, sends the [`ShutdownHandle`] immediately once the acceptor starts.
pub fn serve_with_listener(
    listener: TcpListener,
    model: &LlamaModel,
    tok: &Tokenizer,
    cfg: ServeConfig,
    on_ready: Option<mpsc::Sender<ShutdownHandle>>,
) -> Result<(ShutdownHandle, Result<()>)> {
    serve_with_listener_spec(listener, model, None, tok, cfg, on_ready)
}

/// [`serve_with_listener`] with an optional `--draft-model` for speculative decoding (checked with
/// [`check_draft_arch`]; vocab checks are the caller's ([`check_draft_model`]); disables Qwen4 MTP, which is mutually exclusive with a draft model).
pub fn serve_with_listener_spec(
    listener: TcpListener,
    model: &LlamaModel,
    draft: Option<&LlamaModel>,
    tok: &Tokenizer,
    cfg: ServeConfig,
    on_ready: Option<mpsc::Sender<ShutdownHandle>>,
) -> Result<(ShutdownHandle, Result<()>)> {
    cfg.validate()?;
    if let Some(dm) = draft {
        check_draft_arch(model, dm, cfg.kv_config)?;
    }
    let addr = listener.local_addr().map_err(|e| Error::Io(format!("local_addr: {e}")))?;
    let is_qwen4 = model.qwen4.is_some();
    let chat_render = Arc::new(ChatRenderConfig::build(
        tok,
        is_qwen4,
        cfg.jinja,
        cfg.chat_template.as_deref(),
        cfg.chat_template_kwargs.as_deref(),
    )?);
    let sched = SharedScheduler::new(
        cfg.alias.clone(),
        cfg.ctx_size,
        cfg.slots,
        cfg.default_max_tokens,
        cfg.reasoning_split,
        cfg.api_key.clone(),
        is_qwen4,
        model.exec_mode,
        chat_render,
    );
    sched.metrics.set_enabled(cfg.metrics);
    media::attach_front(&sched, model, tok)?;
    if !cfg.lora.is_empty() {
        if let Some(arch) = model.adapter_unsupported_arch() {
            return Err(Error::Unsupported(format!("--lora: LoRA adapters are not yet supported on {arch} models")));
        }
        if model.adapter.is_some() {
            return Err(Error::InvalidArgument("serve: use either model.adapter or ServeConfig::lora (--lora), not both".into()));
        }
        let (entries, scales) = load_bank_entries(model, &cfg.lora, cfg.lora_init_without_apply)?;
        sched.lora.install(entries, scales)?;
    }
    let handle = ShutdownHandle { addr, sched: Arc::clone(&sched) };
    if cfg.persist.context_shift
        && let Some(why) = crate::kvcache::context_shift_unsupported(model, &cfg.kv_config)
    {
        return Err(Error::Unsupported(format!("--context-shift: {why}")));
    }
    if let Some(dir) = &cfg.persist.slot_save_path {
        std::fs::create_dir_all(dir).map_err(|e| Error::Io(format!("--slot-save-path {}: {e}", dir.display())))?;
    }
    sched.set_persist(cfg.persist.clone());

    let max_conns = (cfg.slots.saturating_mul(64)).max(1024);
    let http_workers = cfg.slots.saturating_mul(4).clamp(8, 32);
    let conn_q = ConnQueue::new(max_conns);
    let prefill_chunk = cfg.prefill_chunk;
    let mut kv_cfg = cfg.kv_config;
    kv_cfg.prefill_chunk = kv_cfg.prefill_chunk.or(Some(prefill_chunk));

    let engine_res = std::thread::scope(|scope| {
        if let Some(watcher) = sched.watcher() {
            let sched_watch = Arc::clone(&sched);
            scope.spawn(move || watcher.run_loop(|| sched_watch.is_shutdown()));
        }
        for _ in 0..http_workers {
            let q = Arc::clone(&conn_q);
            let st_sched = Arc::clone(&sched);
            scope.spawn(move || {
                while let Some(mut stream) = q.pop() {
                    handle_connection(&mut stream, &st_sched, tok);
                }
            });
        }
        let sched_accept = Arc::clone(&sched);
        let q_accept = Arc::clone(&conn_q);
        let _ = listener.set_nonblocking(true);
        scope.spawn(move || {
            while !sched_accept.is_shutdown() {
                match listener.accept() {
                    Ok((stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let _ = stream.set_nodelay(true);
                        let _ = stream.set_write_timeout(Some(std::time::Duration::from_secs(30)));
                        if let Err(mut full_stream) = q_accept.try_push(stream)
                            && !sched_accept.is_shutdown()
                        {
                            let _ = full_stream.set_write_timeout(Some(std::time::Duration::from_millis(250)));
                            let _ = write_error(&mut full_stream, 503, "server_busy", "too many concurrent HTTP connections");
                        }
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(std::time::Duration::from_millis(5));
                    }
                    Err(_) => {
                        std::thread::sleep(std::time::Duration::from_millis(25));
                    }
                }
            }
            q_accept.close();
        });

        if let Some(tx) = on_ready {
            let _ = tx.send(handle.clone());
        }

        let mtp_k = if draft.is_some() { 0 } else { model.mtp_head().map_or(0, |h| cfg.mtp_draft_k.unwrap_or(h.default_k())) };
        let res = run_engine_loop(
            model, tok, &sched, kv_cfg, prefill_chunk, cfg.profile, cfg.coop_prefill_chunk, mtp_k, draft, cfg.spec,
        );
        sched.signal_shutdown();
        conn_q.close();
        let _ = TcpStream::connect(addr);
        res
    });
    Ok((handle, engine_res))
}

fn check_auth(req: &HttpRequest, expected: Option<&str>) -> bool {
    let Some(key) = expected.filter(|k| !k.is_empty()) else {
        return true;
    };
    if let Some(h) = req.headers.get("authorization")
        && let Some(tok) = h.strip_prefix("Bearer ").or_else(|| h.strip_prefix("bearer "))
    {
        return tok.trim() == key;
    }
    if let Some(h) = req.headers.get("x-api-key") {
        return h.trim() == key;
    }
    false
}

fn handle_connection(stream: &mut TcpStream, sched: &Arc<SharedScheduler>, tok: &Tokenizer) {
    let req = match read_request(stream) {
        Ok(Some(r)) => r,
        Ok(None) => return,
        Err(Error::InvalidArgument(msg)) if msg.contains("32 MiB") => {
            let _ = write_error(stream, 413, "invalid_request_error", &msg);
            return;
        }
        Err(e) => {
            let _ = write_error(stream, 400, "invalid_request_error", &e.to_string());
            return;
        }
    };

    if req.method == "OPTIONS" {
        let _ = write_cors_preflight(stream);
        return;
    }
    if !check_auth(&req, sched.api_key.as_deref()) {
        let _ = write_error(stream, 401, "authentication_error", "invalid or missing Bearer API key");
        return;
    }

    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/health" | "/v1/health") => {
            let _ = write_json(stream, 200, "{\"status\":\"ok\"}");
        }
        ("GET", "/v1/models" | "/models") => {
            let body = format!(
                "{{\"object\":\"list\",\"data\":[{{\"id\":{},\"object\":\"model\",\"created\":0,\"owned_by\":\"rustmlx\"}}]}}",
                json_quote(&sched.alias)
            );
            let _ = write_json(stream, 200, &body);
        }
        ("GET", "/props") => {
            let mode = match sched.exec_mode {
                crate::ExecMode::Fast => "fast",
                crate::ExecMode::Exact => "exact",
            };
            let body = format!(
                "{{\"default_generation_settings\":{{\"n_ctx\":{}}},\"total_slots\":{},\"model_alias\":{},\"exec_mode\":{}}}",
                sched.ctx_size,
                sched.num_slots,
                json_quote(&sched.alias),
                json_quote(mode)
            );
            let _ = write_json(stream, 200, &body);
        }
        ("GET", "/slots") => {
            let snaps = sched.slot_snapshots();
            let mut items = Vec::with_capacity(snaps.len());
            for s in snaps {
                let task = s.req_id.map_or_else(|| "null".into(), |id| id.to_string());
                items.push(format!(
                    "{{\"id\":{},\"is_processing\":{},\"id_task\":{task},\"n_ctx\":{},\"n_past\":{},\"n_decoded\":{}}}",
                    s.id, s.is_processing, s.n_ctx, s.n_past, s.n_decoded
                ));
            }
            let body = format!("[{}]", items.join(","));
            let _ = write_json(stream, 200, &body);
        }
        ("GET" | "POST", "/lora-adapters" | "/v1/lora-adapters") => lora_set::handle_lora_adapters(stream, &req, sched),
        ("POST", "/v1/embeddings" | "/embeddings") => {
            if let Err((code, kind, msg)) = embed::handle_embeddings(stream, &req, sched, tok) {
                let _ = write_error(stream, code, kind, &msg);
            }
        }
        ("POST", "/v1/rerank" | "/rerank") => {
            if let Err((code, kind, msg)) = embed::handle_rerank(stream, &req, sched, tok) {
                let _ = write_error(stream, code, kind, &msg);
            }
        }
        ("POST", "/v1/messages" | "/messages") => {
            if let Err((code, kind, msg)) = anthropic::handle_messages(stream, &req, sched, tok) {
                anthropic::write_anthropic_error(stream, code, kind, &msg);
            }
        }
        ("POST", "/v1/messages/count_tokens" | "/messages/count_tokens") => {
            if let Err((code, kind, msg)) = anthropic::handle_count_tokens(stream, &req, sched, tok) {
                anthropic::write_anthropic_error(stream, code, kind, &msg);
            }
        }
        ("POST", "/v1/chat/completions" | "/chat/completions") => {
            if let Err((code, kind, msg)) = openai::handle_chat_completions(stream, &req, sched, tok) {
                let _ = write_error(stream, code, kind, &msg);
            }
        }
        ("POST", "/v1/responses" | "/responses") => {
            if let Err((code, kind, msg)) = responses::handle_responses(stream, &req, sched, tok) {
                let _ = write_error(stream, code, kind, &msg);
            }
        }
        ("POST", "/v1/responses/input_tokens" | "/responses/input_tokens") => {
            if let Err((code, kind, msg)) = responses::handle_input_tokens(stream, &req, sched, tok) {
                let _ = write_error(stream, code, kind, &msg);
            }
        }
        ("POST", "/v1/completions" | "/completions" | "/completion") => {
            if let Err((code, kind, msg)) = openai::handle_raw_completions(stream, &req, sched, tok) {
                let _ = write_error(stream, code, kind, &msg);
            }
        }
        ("POST", "/tokenize") => {
            if let Err((code, kind, msg)) = tokenize::handle_tokenize(stream, &req, tok) {
                let _ = write_error(stream, code, kind, &msg);
            }
        }
        ("POST", "/detokenize") => {
            if let Err((code, kind, msg)) = tokenize::handle_detokenize(stream, &req, tok) {
                let _ = write_error(stream, code, kind, &msg);
            }
        }
        ("POST", "/apply-template") => {
            if let Err((code, kind, msg)) = tokenize::handle_apply_template(stream, &req, sched, tok) {
                let _ = write_error(stream, code, kind, &msg);
            }
        }
        ("GET", "/metrics") => metrics::handle_metrics(stream, sched),
        ("GET", "/api/version") => ollama::handle_version(stream),
        ("GET", "/api/tags") => ollama::handle_tags(stream, sched),
        ("GET", "/api/ps") => ollama::handle_ps(stream, sched),
        ("POST", "/api/chat") => {
            if let Err((code, msg)) = ollama::handle_chat(stream, &req, sched, tok) {
                ollama::write_ollama_error(stream, code, &msg);
            }
        }
        ("POST", "/api/generate") => {
            if let Err((code, msg)) = ollama::handle_generate(stream, &req, sched, tok) {
                ollama::write_ollama_error(stream, code, &msg);
            }
        }
        ("POST", "/api/embed") => {
            if let Err((code, msg)) = ollama::handle_embed(stream, &req, sched, tok, false) {
                ollama::write_ollama_error(stream, code, &msg);
            }
        }
        ("POST", "/api/embeddings") => {
            if let Err((code, msg)) = ollama::handle_embed(stream, &req, sched, tok, true) {
                ollama::write_ollama_error(stream, code, &msg);
            }
        }
        ("POST", p) if p.starts_with("/slots/") => {
            if let Err((code, kind, msg)) = slot_store::handle_slot_action(stream, &req, sched, &p["/slots/".len()..]) {
                let _ = write_error(stream, code, kind, &msg);
            }
        }
        ("GET" | "POST", _) => {
            let _ = write_error(stream, 404, "not_found_error", &format!("unknown endpoint {}", req.path));
        }
        _ => {
            let _ = write_error(stream, 405, "invalid_request_error", &format!("unsupported method {}", req.method));
        }
    }
}

fn parse_json_body(req: &HttpRequest) -> std::result::Result<Json, (u16, &'static str, String)> {
    let text = std::str::from_utf8(&req.body)
        .map_err(|_| (400, "invalid_request_error", "request body is not valid UTF-8".into()))?;
    json::parse(text).map_err(|e| (400, "invalid_request_error", format!("invalid JSON: {e:?}")))
}
