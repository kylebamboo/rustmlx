//! Zero-dependency OpenAI- and `llama-server`-compatible multi-slot HTTP inference server.
//!
//! Shares a single [`LlamaModel`] in unified memory across `--slots N` concurrent [`KvCache`]
//! slots via [`engine::run_engine_loop`], exposing:
//! - `GET /health`, `GET /v1/models`, `GET /props`, `GET /slots`
//! - `POST /v1/chat/completions` (`stream: false` JSON and `stream: true` SSE, with `<think>`
//!   `reasoning_content` splitting and multi-turn KV prefix reuse)
//! - `POST /v1/completions` / `POST /completion` (`stream: false` and `stream: true`)

pub mod anthropic;
mod batch_prefill;
pub use batch_prefill::ServeProfile;
mod batch_profile;
mod batch_sample;
mod batch_step;
pub mod chat;
pub mod embed;
pub mod engine;
pub mod http;
pub mod ollama;
pub mod params;
mod radix;
pub mod stream;
pub mod tools;
mod watcher;

use crate::json::{self, Json};
use crate::kvcache::KvCacheConfig;
use crate::nn::LlamaModel;
use crate::tokenizer::Tokenizer;
use crate::{Error, Result};
use chat::{
    ChatMessage, ChatRenderConfig, ThoughtProtocol, json_quote, parse_messages, thinking_disabled,
};
use engine::{GenerationJob, JobEvent, SharedScheduler, run_engine_loop};
use watcher::ConnQueue;
use http::{
    HttpRequest, begin_sse, read_request, write_cors_preflight, write_error, write_json,
    write_sse_data,
};
use params::parse_gen_opts;
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::time::{SystemTime, UNIX_EPOCH};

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
    /// Optional Qwen4 NextN/MTP speculative draft depth override (`None` = `QWEN4_MTP_DEFAULT_K` (`3`);
    /// `Some(0)` disables MTP speculation).
    pub mtp_draft_k: Option<usize>,
    /// Enable pure-Rust Jinja2 rendering of `tokenizer.chat_template` (default `true`, matching `llama-server`).
    pub jinja: bool,
    /// Optional Jinja2 template source or preset name override (`--chat-template` / `--chat-template-file`).
    pub chat_template: Option<String>,
    /// Optional JSON object of default Jinja2 context kwargs (`--chat-template-kwargs`).
    pub chat_template_kwargs: Option<String>,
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
        Ok(())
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
    cfg.validate()?;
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
    let handle = ShutdownHandle { addr, sched: Arc::clone(&sched) };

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

        let mtp_k = cfg
            .mtp_draft_k
            .unwrap_or(crate::qwen4::QWEN4_MTP_DEFAULT_K);
        let res = run_engine_loop(model, tok, &sched, kv_cfg, prefill_chunk, cfg.profile, cfg.coop_prefill_chunk, mtp_k);
        sched.signal_shutdown();
        conn_q.close();
        let _ = TcpStream::connect(addr);
        res
    });
    Ok((handle, engine_res))
}

fn unix_secs() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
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
            if let Err((code, kind, msg)) = handle_chat_completions(stream, &req, sched, tok) {
                let _ = write_error(stream, code, kind, &msg);
            }
        }
        ("POST", "/v1/completions" | "/completions" | "/completion") => {
            if let Err((code, kind, msg)) = handle_raw_completions(stream, &req, sched, tok) {
                let _ = write_error(stream, code, kind, &msg);
            }
        }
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

fn handle_chat_completions(
    stream: &mut TcpStream,
    req: &HttpRequest,
    sched: &Arc<SharedScheduler>,
    tok: &Tokenizer,
) -> std::result::Result<(), (u16, &'static str, String)> {
    let root = parse_json_body(req)?;
    let opts = parse_gen_opts(&root, sched)?;
    let raw_messages: Vec<ChatMessage> = parse_messages(&root)
        .map_err(|e| (400, "invalid_request_error", e.to_string()))?;
    let family = tools::ToolFamily::detect(tok, sched.is_qwen4);
    let (tool_defs, tool_choice) = tools::parse_tools_and_choice(&root)
        .map_err(|e| (400, "invalid_request_error", e.to_string()))?;
    let disable_think = thinking_disabled(&root);
    let enc = sched
        .chat_render
        .encode_openai_request(
            tok,
            &root,
            &raw_messages,
            &tool_defs,
            &tool_choice,
            family,
            disable_think,
        )
        .map_err(|e| (400, "invalid_request_error", e.to_string()))?;
    let grammar_pair = match opts.grammar {
        Some(g) => Some((g, crate::grammar::GrammarActivation::OnAnswerStart)),
        None => tools::compile_tool_grammar(&tool_defs, &tool_choice, family)
            .map_err(|e| (400, "invalid_request_error", e.to_string()))?,
    };
    let active_tools = if tool_choice == tools::ToolChoice::None || tool_defs.is_empty() {
        None
    } else {
        Some((family, tool_defs))
    };

    if enc.tokens.len() >= sched.ctx_size {
        return Err((
            400,
            "context_length_exceeded",
            format!("prompt length ({} tokens) exceeds server ctx_size ({})", enc.tokens.len(), sched.ctx_size),
        ));
    }
    if let Some(cp) = opts.cache_prefix_tokens
        && cp >= enc.tokens.len()
    {
        return Err((
            400,
            "invalid_request_error",
            format!("\"cache_prefix_tokens\" ({cp}) must be strictly less than encoded prompt length ({})", enc.tokens.len()),
        ));
    }
    let budget = sched.ctx_size - enc.tokens.len();
    let max_new = opts.max_tokens.min(budget);
    let explicit_prefix_len = opts.cache_prefix_tokens.or(enc.cache_control_prefix_len);

    let req_id = sched.alloc_req_id();
    let chat_id = format!("chatcmpl-rx-{req_id}");
    let created = unix_secs();
    let cancelled = Arc::new(AtomicBool::new(false));
    let _disconnect_watch = sched.watch_disconnect(stream, &cancelled);
    let (tx, rx) = mpsc::channel();

    sched
        .enqueue(GenerationJob {
            req_id,
            prompt_tokens: enc.tokens,
            system_prefix_len: enc.system_prefix_len,
            explicit_prefix_len,
            cache_prompt: opts.cache_prompt,
            stream: opts.stream,
            protocol: enc.protocol,
            split_reasoning: opts.split_reasoning,
            max_new,
            params: opts.params,
            custom_dry_breakers: opts.custom_dry_breakers,
            seed: opts.seed,
            stop_strings: opts.stop_strings,
            grammar: grammar_pair,
            tools: active_tools,
            cancelled: Arc::clone(&cancelled),
            tx,
        })
        .map_err(|e| (503, "server_error", e.to_string()))?;

    let model_q = json_quote(&sched.alias);
    let id_q = json_quote(&chat_id);

    if opts.stream {
        if begin_sse(stream).is_err() {
            cancelled.store(true, Ordering::Relaxed);
            return Ok(());
        }
        let init_chunk = format!(
            "{{\"id\":{id_q},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{model_q},\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\",\"content\":\"\"}},\"finish_reason\":null}}]}}"
        );
        if write_sse_data(stream, &init_chunk).is_err() {
            cancelled.store(true, Ordering::Relaxed);
            return Ok(());
        }
        while let Ok(ev) = rx.recv() {
            match ev {
                JobEvent::Delta { reasoning, content, tool_calls } => {
                    let mut fields = Vec::new();
                    if !reasoning.is_empty() {
                        fields.push(format!("\"reasoning_content\":{}", json_quote(&reasoning)));
                    }
                    if !content.is_empty() {
                        fields.push(format!("\"content\":{}", json_quote(&content)));
                    }
                    if !tool_calls.is_empty() {
                        let mut tc_items = Vec::with_capacity(tool_calls.len());
                        for tc in tool_calls {
                            let mut fn_fields = Vec::new();
                            if let Some(name) = tc.name {
                                fn_fields.push(format!("\"name\":{}", json_quote(&name)));
                            }
                            fn_fields.push(format!("\"arguments\":{}", json_quote(&tc.arguments_delta)));
                            let id_part = match tc.id {
                                Some(id) => format!("\"id\":{},\"type\":\"function\",", json_quote(&id)),
                                None => String::new(),
                            };
                            tc_items.push(format!(
                                "{{\"index\":{},{id_part}\"function\":{{{}}}}}",
                                tc.index,
                                fn_fields.join(",")
                            ));
                        }
                        fields.push(format!("\"tool_calls\":[{}]", tc_items.join(",")));
                    }
                    if fields.is_empty() {
                        continue;
                    }
                    let chunk = format!(
                        "{{\"id\":{id_q},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{model_q},\"choices\":[{{\"index\":0,\"delta\":{{{}}},\"finish_reason\":null}}]}}",
                        fields.join(",")
                    );
                    if write_sse_data(stream, &chunk).is_err() {
                        cancelled.store(true, Ordering::Relaxed);
                        return Ok(());
                    }
                }
                JobEvent::Done { finish_reason, prompt_tokens, reused_tokens, completion_tokens, .. } => {
                    let usage_field = if opts.include_usage {
                        format!(
                            ",\"usage\":{{\"prompt_tokens\":{prompt_tokens},\"completion_tokens\":{completion_tokens},\"total_tokens\":{},\"prompt_tokens_details\":{{\"cached_tokens\":{reused_tokens}}}}}",
                            prompt_tokens + completion_tokens
                        )
                    } else {
                        String::new()
                    };
                    let end_chunk = format!(
                        "{{\"id\":{id_q},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{model_q},\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":{}}}]{usage_field}}}",
                        json_quote(finish_reason)
                    );
                    let _ = write_sse_data(stream, &end_chunk);
                    let _ = write_sse_data(stream, "[DONE]");
                    return Ok(());
                }
                JobEvent::Error { message, .. } => {
                    let err_chunk = format!("{{\"error\":{{\"message\":{}}}}}", json_quote(&message));
                    let _ = write_sse_data(stream, &err_chunk);
                    let _ = write_sse_data(stream, "[DONE]");
                    return Ok(());
                }
            }
        }
        Ok(())
    } else {
        let mut full_reasoning = String::new();
        let mut full_content = String::new();
        while let Ok(ev) = rx.recv() {
            match ev {
                JobEvent::Delta { reasoning, content, .. } => {
                    full_reasoning.push_str(&reasoning);
                    full_content.push_str(&content);
                }
                JobEvent::Done { finish_reason, prompt_tokens, reused_tokens, completion_tokens, tool_calls } => {
                    let reasoning_field = if !full_reasoning.is_empty() {
                        format!(",\"reasoning_content\":{}", json_quote(&full_reasoning))
                    } else {
                        String::new()
                    };
                    let (content_repr, tc_field) = if tool_calls.is_empty() {
                        (json_quote(&full_content), String::new())
                    } else {
                        let crepr = if full_content.is_empty() {
                            "null".to_string()
                        } else {
                            json_quote(&full_content)
                        };
                        let items: Vec<String> = tool_calls
                            .iter()
                            .map(|tc| {
                                format!(
                                    "{{\"id\":{},\"type\":\"function\",\"function\":{{\"name\":{},\"arguments\":{}}}}}",
                                    json_quote(&tc.id),
                                    json_quote(&tc.name),
                                    json_quote(&tc.arguments_json)
                                )
                            })
                            .collect();
                        (crepr, format!(",\"tool_calls\":[{}]", items.join(",")))
                    };
                    let body = format!(
                        "{{\"id\":{id_q},\"object\":\"chat.completion\",\"created\":{created},\"model\":{model_q},\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":{content_repr}{reasoning_field}{tc_field}}},\"finish_reason\":{}}}],\"usage\":{{\"prompt_tokens\":{prompt_tokens},\"completion_tokens\":{completion_tokens},\"total_tokens\":{},\"prompt_tokens_details\":{{\"cached_tokens\":{reused_tokens}}}}}}}",
                        json_quote(finish_reason),
                        prompt_tokens + completion_tokens
                    );
                    let _ = write_json(stream, 200, &body);
                    return Ok(());
                }
                JobEvent::Error { code, message } => {
                    return Err((code, "server_error", message));
                }
            }
        }
        Err((500, "server_error", "scheduler channel closed unexpectedly".into()))
    }
}

fn handle_raw_completions(
    stream: &mut TcpStream,
    req: &HttpRequest,
    sched: &Arc<SharedScheduler>,
    tok: &Tokenizer,
) -> std::result::Result<(), (u16, &'static str, String)> {
    let root = parse_json_body(req)?;
    let opts = parse_gen_opts(&root, sched)?;
    let Some(prompt_str) = root.get("prompt").and_then(Json::as_str) else {
        return Err((400, "invalid_request_error", "missing string \"prompt\" field".into()));
    };
    let add_special = root.get("add_bos").and_then(Json::as_bool).unwrap_or(false);
    let tokens = tok
        .encode(prompt_str, add_special)
        .map_err(|e| (400, "invalid_request_error", e.to_string()))?;
    if tokens.is_empty() {
        return Err((400, "invalid_request_error", "\"prompt\" encoded to 0 tokens".into()));
    }
    if tokens.len() >= sched.ctx_size {
        return Err((
            400,
            "context_length_exceeded",
            format!("prompt length ({} tokens) exceeds server ctx_size ({})", tokens.len(), sched.ctx_size),
        ));
    }
    if let Some(cp) = opts.cache_prefix_tokens
        && cp >= tokens.len()
    {
        return Err((
            400,
            "invalid_request_error",
            format!("\"cache_prefix_tokens\" ({cp}) must be strictly less than encoded prompt length ({})", tokens.len()),
        ));
    }
    let max_new = opts.max_tokens.min(sched.ctx_size - tokens.len());
    let req_id = sched.alloc_req_id();
    let cmpl_id = format!("cmpl-rx-{req_id}");
    let created = unix_secs();
    let cancelled = Arc::new(AtomicBool::new(false));
    let _disconnect_watch = sched.watch_disconnect(stream, &cancelled);
    let (tx, rx) = mpsc::channel();

    sched
        .enqueue(GenerationJob {
            req_id,
            prompt_tokens: tokens,
            system_prefix_len: 0,
            explicit_prefix_len: opts.cache_prefix_tokens,
            cache_prompt: opts.cache_prompt,
            stream: opts.stream,
            protocol: ThoughtProtocol::XmlThink { prefilled_open: false },
            split_reasoning: false,
            max_new,
            params: opts.params,
            custom_dry_breakers: opts.custom_dry_breakers,
            seed: opts.seed,
            stop_strings: opts.stop_strings,
            grammar: opts.grammar.map(|g| (g, crate::grammar::GrammarActivation::OnAnswerStart)),
            tools: None,
            cancelled: Arc::clone(&cancelled),
            tx,
        })
        .map_err(|e| (503, "server_error", e.to_string()))?;

    let model_q = json_quote(&sched.alias);
    let id_q = json_quote(&cmpl_id);

    if opts.stream {
        if begin_sse(stream).is_err() {
            cancelled.store(true, Ordering::Relaxed);
            return Ok(());
        }
        while let Ok(ev) = rx.recv() {
            match ev {
                JobEvent::Delta { content, .. } if !content.is_empty() => {
                    let cq = json_quote(&content);
                    let chunk = format!(
                        "{{\"id\":{id_q},\"object\":\"text_completion\",\"created\":{created},\"model\":{model_q},\"content\":{cq},\"choices\":[{{\"index\":0,\"text\":{cq},\"finish_reason\":null}}]}}"
                    );
                    if write_sse_data(stream, &chunk).is_err() {
                        cancelled.store(true, Ordering::Relaxed);
                        return Ok(());
                    }
                }
                JobEvent::Delta { .. } => {}
                JobEvent::Done { finish_reason, prompt_tokens, reused_tokens, completion_tokens, .. } => {
                    let usage_field = if opts.include_usage {
                        format!(
                            ",\"usage\":{{\"prompt_tokens\":{prompt_tokens},\"completion_tokens\":{completion_tokens},\"total_tokens\":{},\"prompt_tokens_details\":{{\"cached_tokens\":{reused_tokens}}}}}",
                            prompt_tokens + completion_tokens
                        )
                    } else {
                        String::new()
                    };
                    let end = format!(
                        "{{\"id\":{id_q},\"object\":\"text_completion\",\"created\":{created},\"model\":{model_q},\"content\":\"\",\"stop\":true,\"choices\":[{{\"index\":0,\"text\":\"\",\"finish_reason\":{}}}]{usage_field}}}",
                        json_quote(finish_reason)
                    );
                    let _ = write_sse_data(stream, &end);
                    let _ = write_sse_data(stream, "[DONE]");
                    return Ok(());
                }
                JobEvent::Error { message, .. } => {
                    let err_chunk = format!("{{\"error\":{{\"message\":{}}}}}", json_quote(&message));
                    let _ = write_sse_data(stream, &err_chunk);
                    let _ = write_sse_data(stream, "[DONE]");
                    return Ok(());
                }
            }
        }
        Ok(())
    } else {
        let mut text_out = String::new();
        while let Ok(ev) = rx.recv() {
            match ev {
                JobEvent::Delta { content, .. } => text_out.push_str(&content),
                JobEvent::Done { finish_reason, prompt_tokens, reused_tokens, completion_tokens, .. } => {
                    let tq = json_quote(&text_out);
                    let body = format!(
                        "{{\"id\":{id_q},\"object\":\"text_completion\",\"created\":{created},\"model\":{model_q},\"content\":{tq},\"choices\":[{{\"index\":0,\"text\":{tq},\"finish_reason\":{}}}],\"usage\":{{\"prompt_tokens\":{prompt_tokens},\"completion_tokens\":{completion_tokens},\"total_tokens\":{},\"prompt_tokens_details\":{{\"cached_tokens\":{reused_tokens}}}}}}}",
                        json_quote(finish_reason),
                        prompt_tokens + completion_tokens
                    );
                    let _ = write_json(stream, 200, &body);
                    return Ok(());
                }
                JobEvent::Error { code, message } => {
                    return Err((code, "server_error", message));
                }
            }
        }
        Err((500, "server_error", "scheduler channel closed unexpectedly".into()))
    }
}
