//! Zero-dependency OpenAI- and `llama-server`-compatible multi-slot HTTP inference server.
//!
//! Shares a single [`LlamaModel`] in unified memory across `--slots N` concurrent [`KvCache`]
//! slots via [`engine::run_engine_loop`], exposing:
//! - `GET /health`, `GET /v1/models`, `GET /props`, `GET /slots`
//! - `POST /v1/chat/completions` (`stream: false` JSON and `stream: true` SSE, with `<think>`
//!   `reasoning_content` splitting and multi-turn KV prefix reuse)
//! - `POST /v1/completions` / `POST /completion` (`stream: false` and `stream: true`)

pub mod chat;
pub mod engine;
pub mod http;
pub mod stream;

use crate::json::{self, Json};
use crate::kvcache::KvCacheConfig;
use crate::nn::LlamaModel;
use crate::random::SamplingParams;
use crate::tokenizer::Tokenizer;
use crate::{Error, Result};
use chat::{
    ChatMessage, ThoughtProtocol, encode_chat_messages, json_quote, parse_messages,
    thinking_disabled,
};
use engine::{GenerationJob, JobEvent, SharedScheduler, run_engine_loop};
use http::{
    HttpRequest, begin_sse, read_request, write_cors_preflight, write_error, write_json,
    write_sse_data,
};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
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
    pub default_max_tokens: usize,
    pub alias: String,
    pub api_key: Option<String>,
    pub reasoning_split: bool,
    pub kv_config: KvCacheConfig,
}

impl Default for ServeConfig {
    fn default() -> Self {
        ServeConfig {
            host: "127.0.0.1".into(),
            port: 8080,
            slots: 2,
            ctx_size: 32768,
            prefill_chunk: 512,
            default_max_tokens: 512,
            alias: "rustmlx".into(),
            api_key: None,
            reasoning_split: true,
            kv_config: KvCacheConfig::default(),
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
    let sched = SharedScheduler::new(
        cfg.alias.clone(),
        cfg.ctx_size,
        cfg.slots,
        cfg.default_max_tokens,
        cfg.reasoning_split,
        cfg.api_key.clone(),
        model.qwen4.is_some(),
    );
    let handle = ShutdownHandle { addr, sched: Arc::clone(&sched) };

    let max_conns = (cfg.slots.saturating_mul(16)).max(64);
    let active_conns = Arc::new(AtomicUsize::new(0));
    let prefill_chunk = cfg.prefill_chunk;
    let mut kv_cfg = cfg.kv_config;
    kv_cfg.prefill_chunk = kv_cfg.prefill_chunk.or(Some(prefill_chunk));

    let engine_res = std::thread::scope(|scope| {
        let sched_accept = Arc::clone(&sched);
        let active_accept = Arc::clone(&active_conns);
        scope.spawn(move || {
            for incoming in listener.incoming() {
                if sched_accept.is_shutdown() {
                    break;
                }
                let Ok(mut stream) = incoming else {
                    continue;
                };
                let _ = stream.set_nodelay(true);
                let cur = active_accept.fetch_add(1, Ordering::AcqRel);
                if cur >= max_conns {
                    active_accept.fetch_sub(1, Ordering::AcqRel);
                    let _ = write_error(&mut stream, 503, "server_busy", "too many concurrent HTTP connections");
                    continue;
                }
                let st_sched = Arc::clone(&sched_accept);
                let st_conns = Arc::clone(&active_accept);
                scope.spawn(move || {
                    handle_connection(&mut stream, &st_sched, tok);
                    st_conns.fetch_sub(1, Ordering::AcqRel);
                });
            }
        });

        if let Some(tx) = on_ready {
            let _ = tx.send(handle.clone());
        }

        let res = run_engine_loop(model, tok, &sched, kv_cfg, prefill_chunk);
        sched.signal_shutdown();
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
            let body = format!(
                "{{\"default_generation_settings\":{{\"n_ctx\":{}}},\"total_slots\":{},\"model_alias\":{}}}",
                sched.ctx_size,
                sched.num_slots,
                json_quote(&sched.alias)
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
        ("GET" | "POST", _) => {
            let _ = write_error(stream, 404, "not_found_error", &format!("unknown endpoint {}", req.path));
        }
        _ => {
            let _ = write_error(stream, 405, "invalid_request_error", &format!("unsupported method {}", req.method));
        }
    }
}

struct ParsedGenOpts {
    params: SamplingParams,
    seed: u64,
    max_tokens: usize,
    stream: bool,
    include_usage: bool,
    stop_strings: Vec<String>,
    split_reasoning: bool,
    cache_prompt: bool,
    cache_prefix_tokens: Option<usize>,
}

fn parse_gen_opts(root: &Json, sched: &SharedScheduler) -> std::result::Result<ParsedGenOpts, (u16, &'static str, String)> {
    let bad = |m: String| (400u16, "invalid_request_error", m);
    let mut params = SamplingParams::default();
    if let Some(v) = root.get("temperature").filter(|v| !v.is_null()) {
        params.temperature = v.as_f64().ok_or_else(|| bad("\"temperature\" must be a number".into()))? as f32;
    }
    if let Some(v) = root.get("top_p").filter(|v| !v.is_null()) {
        params.top_p = v.as_f64().ok_or_else(|| bad("\"top_p\" must be a number".into()))? as f32;
    }
    if let Some(v) = root.get("top_k").filter(|v| !v.is_null()) {
        let k = v.as_u64().ok_or_else(|| bad("\"top_k\" must be a non-negative integer".into()))?;
        params.top_k = usize::try_from(k).map_err(|_| bad("\"top_k\" overflow".into()))?;
    }
    params.validate().map_err(|e| bad(e.to_string()))?;

    let seed = match root.get("seed").filter(|v| !v.is_null()) {
        None => 0,
        Some(v) => v
            .as_u64()
            .or_else(|| {
                v.as_f64()
                    .filter(|&f| {
                        f.is_finite()
                            && f.fract() == 0.0
                            && f >= (i64::MIN as f64)
                            && f < 9_223_372_036_854_775_808.0
                    })
                    .map(|f| (f as i64) as u64)
            })
            .ok_or_else(|| bad("\"seed\" must be a 64-bit integer".into()))?,
    };
    let (max_key, max_val) = if let Some(v) = root.get("max_tokens").filter(|v| !v.is_null()) {
        ("max_tokens", Some(v))
    } else if let Some(v) = root.get("max_completion_tokens").filter(|v| !v.is_null()) {
        ("max_completion_tokens", Some(v))
    } else if let Some(v) = root.get("n_predict").filter(|v| !v.is_null()) {
        ("n_predict", Some(v))
    } else {
        ("max_tokens", None)
    };
    let max_tokens = match max_val {
        None => sched.default_max_tokens,
        Some(v) => {
            if let Some(u) = v.as_u64() {
                usize::try_from(u).unwrap_or(sched.ctx_size)
            } else if max_key == "n_predict" && v.as_f64() == Some(-1.0) {
                sched.ctx_size
            } else {
                return Err(bad(format!("\"{max_key}\" must be a non-negative integer")));
            }
        }
    };
    let stream = match root.get("stream").filter(|v| !v.is_null()) {
        None => false,
        Some(v) => v.as_bool().ok_or_else(|| bad("\"stream\" must be a boolean".into()))?,
    };
    let include_usage = match root.get("stream_options").and_then(|o| o.get("include_usage")).filter(|v| !v.is_null()) {
        None => false,
        Some(v) => v.as_bool().ok_or_else(|| bad("\"stream_options.include_usage\" must be a boolean".into()))?,
    };

    let mut stop_strings = Vec::new();
    if let Some(st) = root.get("stop").filter(|v| !v.is_null()) {
        match st {
            Json::String(s) => stop_strings.push(s.clone()),
            Json::Array(arr) => {
                for item in arr {
                    let s = item.as_str().ok_or_else(|| bad("\"stop\" array entries must be strings".into()))?;
                    stop_strings.push(s.to_string());
                }
            }
            _ => return Err(bad("\"stop\" must be a string or array of strings".into())),
        }
    }

    let split_reasoning = match root.get("reasoning_format").and_then(Json::as_str) {
        Some("none") => false,
        Some("deepseek" | "auto") => true,
        Some(other) => return Err(bad(format!("unsupported reasoning_format {other:?} (expected \"deepseek\" or \"none\")"))),
        None => sched.reasoning_split,
    };

    let cache_prompt = match root.get("cache_prompt").filter(|v| !v.is_null()) {
        None => true,
        Some(v) => v.as_bool().ok_or_else(|| bad("\"cache_prompt\" must be a boolean".into()))?,
    };
    let cache_prefix_tokens = match root.get("cache_prefix_tokens").filter(|v| !v.is_null()) {
        None => None,
        Some(v) => {
            let n = v.as_u64().ok_or_else(|| bad("\"cache_prefix_tokens\" must be a non-negative integer".into()))?;
            let n = usize::try_from(n).map_err(|_| bad("\"cache_prefix_tokens\" overflow".into()))?;
            (n > 0).then_some(n)
        }
    };

    Ok(ParsedGenOpts {
        params,
        seed,
        max_tokens,
        stream,
        include_usage,
        stop_strings,
        split_reasoning,
        cache_prompt,
        cache_prefix_tokens,
    })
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
    let messages: Vec<ChatMessage> = parse_messages(&root)
        .map_err(|e| (400, "invalid_request_error", e.to_string()))?;
    let disable_think = thinking_disabled(&root);
    let enc = encode_chat_messages(tok, &messages, sched.is_qwen4, disable_think)
        .map_err(|e| (400, "invalid_request_error", e.to_string()))?;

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
    let (tx, rx) = mpsc::channel();

    sched
        .enqueue(GenerationJob {
            req_id,
            prompt_tokens: enc.tokens,
            system_prefix_len: enc.system_prefix_len,
            explicit_prefix_len,
            cache_prompt: opts.cache_prompt,
            protocol: enc.protocol,
            split_reasoning: opts.split_reasoning,
            max_new,
            params: opts.params,
            seed: opts.seed,
            stop_strings: opts.stop_strings,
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
                JobEvent::Delta { reasoning, content } => {
                    let mut fields = Vec::new();
                    if !reasoning.is_empty() {
                        fields.push(format!("\"reasoning_content\":{}", json_quote(&reasoning)));
                    }
                    if !content.is_empty() {
                        fields.push(format!("\"content\":{}", json_quote(&content)));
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
                JobEvent::Done { finish_reason, prompt_tokens, reused_tokens, completion_tokens } => {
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
                JobEvent::Delta { reasoning, content } => {
                    full_reasoning.push_str(&reasoning);
                    full_content.push_str(&content);
                }
                JobEvent::Done { finish_reason, prompt_tokens, reused_tokens, completion_tokens } => {
                    let reasoning_field = if !full_reasoning.is_empty() {
                        format!(",\"reasoning_content\":{}", json_quote(&full_reasoning))
                    } else {
                        String::new()
                    };
                    let body = format!(
                        "{{\"id\":{id_q},\"object\":\"chat.completion\",\"created\":{created},\"model\":{model_q},\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":{}{reasoning_field}}},\"finish_reason\":{}}}],\"usage\":{{\"prompt_tokens\":{prompt_tokens},\"completion_tokens\":{completion_tokens},\"total_tokens\":{},\"prompt_tokens_details\":{{\"cached_tokens\":{reused_tokens}}}}}}}",
                        json_quote(&full_content),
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
    let (tx, rx) = mpsc::channel();

    sched
        .enqueue(GenerationJob {
            req_id,
            prompt_tokens: tokens,
            system_prefix_len: 0,
            explicit_prefix_len: opts.cache_prefix_tokens,
            cache_prompt: opts.cache_prompt,
            protocol: ThoughtProtocol::XmlThink { prefilled_open: false },
            split_reasoning: false,
            max_new,
            params: opts.params,
            seed: opts.seed,
            stop_strings: opts.stop_strings,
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
                JobEvent::Done { finish_reason, prompt_tokens, reused_tokens, completion_tokens } => {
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
                JobEvent::Done { finish_reason, prompt_tokens, reused_tokens, completion_tokens } => {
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
