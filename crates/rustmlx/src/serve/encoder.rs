//! Dedicated OpenAI- & Ollama-compatible HTTP server for bidirectional [`EncoderModel`]
//! checkpoints (`POST /v1/embeddings`, `POST /embeddings`, `POST /api/embed`, `GET /health`,
//! `GET /v1/models`).
//!
//! Connections go through a bounded queue to a fixed pool of HTTP workers (as the decoder
//! server); one model thread runs the forwards. Every request is bounded ([`EncoderLimits`]):
//! input count, total tokens, and the attention score memory of each forward (requests are
//! split into micro-batches that fit; a single input that cannot fit is refused with `413`).

use super::chat::json_quote;
use super::embed::EmbedEncodingFormat;
use super::http::{DEFAULT_REQUEST_READ_TIMEOUT, HttpRequest, write_error, write_json};
use super::ingress::{self, IngressHandler, IngressSizing, IngressSpec, Lane};
use super::{ServeConfig, check_auth, parse_json_body};
use crate::bert::Pooling;
use crate::embed::encode_f32_le_base64;
use crate::encoder::EncoderModel;
use crate::json::Json;
use crate::tokenizer::Tokenizer;
use crate::{Error, Result};
use std::fmt::Write as _;
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::Duration;

type EncoderReply = std::result::Result<Vec<Vec<f32>>, (u16, String)>;

struct EncoderJob {
    inputs: Vec<Vec<u32>>,
    pooling: Option<Pooling>,
    dimensions: Option<usize>,
    normalize: Option<bool>,
    tx: mpsc::Sender<EncoderReply>,
}

/// Per-server bounds of the encoder HTTP server.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EncoderLimits {
    /// HTTP worker threads (each serves one connection at a time).
    pub http_workers: usize,
    /// Accepted connections waiting for a worker; beyond it new connections get `503`.
    pub max_queued_conns: usize,
    /// Inputs per request (`413` above).
    pub max_inputs: usize,
    /// Tokens per request, summed over its inputs (`413` above).
    pub max_total_tokens: usize,
    /// Bytes of attention scores one forward may materialise
    /// (see `attention_scratch_bytes`); larger requests run in micro-batches,
    /// a single input over it is refused (`413`).
    pub attn_bytes_budget: usize,
}

impl EncoderLimits {
    /// The defaults for `cfg`: `max(4 * slots, 8)` work workers (no 32-worker cap), 4 queued
    /// connections per worker, 2048 inputs / 300k tokens per request (the OpenAI limits), and
    /// 8 GiB of attention scores per forward.
    pub fn for_config(cfg: &ServeConfig) -> EncoderLimits {
        let http_workers = cfg.slots.saturating_mul(4).clamp(8, ingress::MAX_GENERATION_WORKERS);
        EncoderLimits {
            http_workers,
            max_queued_conns: http_workers.saturating_mul(4),
            max_inputs: 2048,
            max_total_tokens: 300_000,
            attn_bytes_budget: 8 << 30,
        }
    }
}

/// Decoder-only options an encoder server cannot honour: refused instead of ignored.
pub fn refuse_decoder_options(cfg: &ServeConfig) -> Result<()> {
    let kv = &cfg.kv_config;
    for (set, what) in [
        (!cfg.lora.is_empty() || cfg.lora_init_without_apply, "--lora (LoRA adapters)"),
        (cfg.mtp_draft_k.is_some(), "--mtp (MTP drafting)"),
        (cfg.persist.slot_save_path.is_some(), "--slot-save-path"),
        (cfg.persist.cache_disk.is_some(), "--cache-disk"),
        (cfg.persist.context_shift, "--context-shift"),
        (kv.window.is_some() || kv.sinks != 0 || kv.quant.is_some() || kv.store_dtype.is_some(), "KV cache options (--kv-*)"),
    ] {
        if set {
            return Err(Error::InvalidArgument(format!("{what} does not apply to a bidirectional encoder model")));
        }
    }
    Ok(())
}

/// Serve a bidirectional [`EncoderModel`] on `listener` until `shutdown` is signalled, with
/// [`EncoderLimits::for_config`].
pub fn serve_encoder_with_listener(
    model: EncoderModel,
    tok: Tokenizer,
    cfg: ServeConfig,
    listener: TcpListener,
    shutdown: Arc<AtomicBool>,
) -> Result<()> {
    let limits = EncoderLimits::for_config(&cfg);
    serve_encoder_with_limits(model, tok, cfg, listener, shutdown, limits)
}

/// [`serve_encoder_with_listener`] with explicit [`EncoderLimits`].
pub fn serve_encoder_with_limits(
    model: EncoderModel,
    tok: Tokenizer,
    cfg: ServeConfig,
    listener: TcpListener,
    shutdown: Arc<AtomicBool>,
    limits: EncoderLimits,
) -> Result<()> {
    refuse_decoder_options(&cfg)?;
    if limits.http_workers == 0 || limits.max_inputs == 0 || limits.max_total_tokens == 0 {
        return Err(Error::InvalidArgument("encoder server limits must be >= 1".into()));
    }
    let addr = listener.local_addr().map_err(|e| Error::Io(format!("local_addr: {e}")))?;
    let ctx = ConnCtx {
        tok,
        alias: cfg.alias.clone(),
        api_key: cfg.api_key.clone(),
        max_seq: model.max_seq_len().min(cfg.ctx_size).max(1),
        limits,
        heads: model.num_heads(),
        always_unfused: model.attention_always_unfused(),
    };
    let read_timeout = cfg.request_read_timeout.unwrap_or(DEFAULT_REQUEST_READ_TIMEOUT);
    let spec = IngressSpec {
        sizing: IngressSizing::for_encoder(limits.http_workers, limits.max_queued_conns),
        write_timeout: Duration::from_secs(60),
        ingress_full_error: (503, "server_busy", "too many concurrent HTTP connections"),
    };
    let (job_tx, job_rx) = mpsc::channel::<EncoderJob>();
    std::thread::scope(|outer| {
        outer.spawn(move || {
            while let Ok(job) = job_rx.recv() {
                let res = run_encoder_job(&model, &job, limits.attn_bytes_budget);
                let _ = job.tx.send(res);
            }
        });
        {
            let handler = EncoderIngress {
                job_tx: Mutex::new(job_tx),
                ctx: &ctx,
                shutdown: &shutdown,
                read_timeout,
            };
            std::thread::scope(|inner| {
                let queues = ingress::spawn_dual_lane(inner, listener, spec, &handler);
                while !shutdown.load(Ordering::Acquire) {
                    std::thread::sleep(Duration::from_millis(10));
                }
                queues.close();
                ingress::wake_listener(addr);
            });
        }
    });
    Ok(())
}

struct EncoderIngress<'a> {
    job_tx: Mutex<mpsc::Sender<EncoderJob>>,
    ctx: &'a ConnCtx,
    shutdown: &'a AtomicBool,
    read_timeout: Duration,
}

impl IngressHandler for EncoderIngress<'_> {
    fn is_shutdown(&self) -> bool {
        self.shutdown.load(Ordering::Acquire)
    }

    fn read_timeout(&self) -> Duration {
        self.read_timeout
    }

    fn check_auth(&self, req: &HttpRequest) -> bool {
        check_auth(req, self.ctx.api_key.as_deref())
    }

    fn unauth_message(&self) -> &'static str {
        "invalid or missing API key"
    }

    fn classify(&self, method: &str, path: &str) -> Lane {
        ingress::classify_encoder_lane(method, path)
    }

    fn handle_control(&self, stream: &mut TcpStream, req: HttpRequest) {
        handle_encoder_control(stream, &req, self.ctx);
    }

    fn handle_generation(&self, stream: &mut TcpStream, req: HttpRequest) {
        let Ok(tx) = self.job_tx.lock().map(|g| g.clone()) else {
            let _ = write_error(stream, 500, "server_error", "encoder queue lock poisoned");
            return;
        };
        handle_encoder_work(stream, &req, &tx, self.ctx);
    }

    fn on_generation_full(&self, stream: &mut TcpStream, req: &HttpRequest) {
        ingress::write_lane_full_429(stream, &req.path, "encoder request queue is full");
    }
}

/// What every HTTP worker shares.
struct ConnCtx {
    tok: Tokenizer,
    alias: String,
    api_key: Option<String>,
    max_seq: usize,
    limits: EncoderLimits,
    heads: usize,
    always_unfused: bool,
}

/// `F32` attention-score bytes one forward over `b` sequences padded to `t` materialises
/// (scores + probabilities, plus the shared bias), when it takes the unfused path: always for
/// biased models (ALiBi, T5), else only for a ragged batch. `0` for the fused attention.
pub(crate) fn attention_scratch_bytes(heads: usize, always_unfused: bool, b: usize, t: usize, ragged: bool) -> usize {
    if !always_unfused && !ragged {
        return 0;
    }
    let per = heads.saturating_mul(t).saturating_mul(t).saturating_mul(4);
    per.saturating_mul(2 * b + usize::from(always_unfused))
}

/// Contiguous micro-batches of `inputs` whose forwards fit `budget` (a lone input always
/// forms its own batch; the caller has refused inputs that cannot fit alone).
fn micro_batches(lens: &[usize], heads: usize, always_unfused: bool, budget: usize) -> Vec<std::ops::Range<usize>> {
    let mut out = vec![];
    let mut start = 0;
    while start < lens.len() {
        let mut end = start + 1;
        while end < lens.len() {
            let window = &lens[start..=end];
            let t = window.iter().copied().max().unwrap_or(0);
            let ragged = window.iter().any(|&l| l != t);
            if attention_scratch_bytes(heads, always_unfused, window.len(), t, ragged) > budget {
                break;
            }
            end += 1;
        }
        out.push(start..end);
        start = end;
    }
    out
}

fn run_encoder_job(model: &EncoderModel, job: &EncoderJob, budget: usize) -> EncoderReply {
    let lens: Vec<usize> = job.inputs.iter().map(Vec::len).collect();
    let mut rows = Vec::with_capacity(job.inputs.len());
    for r in micro_batches(&lens, model.num_heads(), model.attention_always_unfused(), budget) {
        rows.extend(run_encoder_batch(model, &job.inputs[r], job)?);
    }
    Ok(rows)
}

fn run_encoder_batch(model: &EncoderModel, inputs: &[Vec<u32>], job: &EncoderJob) -> EncoderReply {
    let arr = if inputs.len() == 1 {
        model
            .embed(&inputs[0], job.pooling, job.dimensions, job.normalize)
            .map_err(|e| (400, e.to_string()))?
    } else {
        let refs: Vec<&[u32]> = inputs.iter().map(Vec::as_slice).collect();
        model
            .embed_batch(&refs, job.pooling, job.dimensions, job.normalize)
            .map_err(|e| (400, e.to_string()))?
    };
    let vals = arr.to_vec().map_err(|e| (500, e.to_string()))?;
    if vals.iter().any(|x| !x.is_finite()) {
        return Err((500, "encoder readout produced non-finite values".into()));
    }
    if inputs.len() == 1 {
        Ok(vec![vals])
    } else {
        let d = arr.shape()[1];
        Ok(vals.chunks_exact(d).map(|c| c.to_vec()).collect())
    }
}

/// `413` for a request over the per-request bounds (input count, total tokens, or an input
/// whose own forward exceeds the attention budget).
fn check_request_size(inputs: &[Vec<u32>], ctx: &ConnCtx) -> std::result::Result<(), (u16, &'static str, String)> {
    let too_large = |m: String| (413u16, "request_too_large", m);
    let l = &ctx.limits;
    if inputs.len() > l.max_inputs {
        return Err(too_large(format!("{} inputs exceed the limit of {} per request", inputs.len(), l.max_inputs)));
    }
    let total: usize = inputs.iter().map(Vec::len).sum();
    if total > l.max_total_tokens {
        return Err(too_large(format!("{total} tokens exceed the limit of {} per request", l.max_total_tokens)));
    }
    if let Some(longest) = inputs.iter().map(Vec::len).max() {
        let need = attention_scratch_bytes(ctx.heads, ctx.always_unfused, 1, longest, false);
        if need > l.attn_bytes_budget {
            return Err(too_large(format!(
                "an input of {longest} tokens needs {need} bytes of attention scores, over the budget of {}",
                l.attn_bytes_budget
            )));
        }
    }
    Ok(())
}

fn handle_encoder_control(stream: &mut TcpStream, req: &HttpRequest, ctx: &ConnCtx) {
    let path = req.path.split('?').next().unwrap_or(&req.path);
    match (req.method.as_str(), path) {
        ("GET", "/health" | "/v1/health") => {
            let _ = write_json(stream, 200, "{\"status\":\"ok\"}");
        }
        ("GET", "/v1/models" | "/models") => {
            let m = json_quote(&ctx.alias);
            let body = format!(
                "{{\"object\":\"list\",\"data\":[{{\"id\":{m},\"object\":\"model\",\"owned_by\":\"rustmlx\"}}]}}"
            );
            let _ = write_json(stream, 200, &body);
        }
        ("POST", "/v1/chat/completions" | "/v1/completions" | "/completion" | "/v1/messages") => {
            let _ = write_error(
                stream,
                400,
                "invalid_request_error",
                "loaded model is a bidirectional encoder (use POST /v1/embeddings)",
            );
        }
        _ => {
            let _ = write_error(stream, 404, "not_found", &format!("unknown endpoint {} {path}", req.method));
        }
    }
}

fn handle_encoder_work(stream: &mut TcpStream, req: &HttpRequest, job_tx: &mpsc::Sender<EncoderJob>, ctx: &ConnCtx) {
    let path = req.path.split('?').next().unwrap_or(&req.path);
    match (req.method.as_str(), path) {
        ("POST", "/v1/embeddings" | "/embeddings") => {
            if let Err((code, kind, msg)) = handle_openai_embeddings(stream, req, job_tx, ctx) {
                let _ = write_error(stream, code, kind, &msg);
            }
        }
        ("POST", "/api/embed") => {
            if let Err((code, kind, msg)) = handle_ollama_embed(stream, req, job_tx, ctx) {
                let _ = write_error(stream, code, kind, &msg);
            }
        }
        _ => {
            let _ = write_error(stream, 404, "not_found", &format!("unknown endpoint {} {path}", req.method));
        }
    }
}

fn parse_inputs(
    val: Option<&Json>,
    tok: &Tokenizer,
    max_seq: usize,
    add_special: bool,
) -> std::result::Result<Vec<Vec<u32>>, (u16, &'static str, String)> {
    let bad = |m: String| (400u16, "invalid_request_error", m);
    let Some(v) = val.filter(|x| !x.is_null()) else {
        return Err(bad("missing \"input\" field".into()));
    };
    let vocab = tok.vocab_size().max(1);
    let parse_ids = |arr: &[Json]| -> std::result::Result<Vec<u32>, (u16, &'static str, String)> {
        if arr.is_empty() {
            return Err(bad("token array must not be empty".into()));
        }
        let mut ids = Vec::with_capacity(arr.len());
        for (i, item) in arr.iter().enumerate() {
            let u = item
                .as_u64()
                .ok_or_else(|| bad(format!("token[{i}] must be a non-negative integer")))?;
            let id = u32::try_from(u).map_err(|_| bad(format!("token ID {u} overflows u32")))?;
            if (id as usize) >= vocab {
                return Err(bad(format!("token ID {id} >= vocab_size {vocab}")));
            }
            ids.push(id);
        }
        if ids.len() > max_seq {
            return Err((400, "context_length_exceeded", format!("input ({} tokens) exceeds max_seq ({max_seq})", ids.len())));
        }
        Ok(ids)
    };
    let encode_str = |s: &str| -> std::result::Result<Vec<u32>, (u16, &'static str, String)> {
        let ids = tok.encode(s, add_special).map_err(|e| bad(e.to_string()))?;
        if ids.is_empty() {
            return Err(bad("embedding \"input\" encoded to 0 tokens".into()));
        }
        if ids.len() > max_seq {
            return Err((400, "context_length_exceeded", format!("input ({} tokens) exceeds max_seq ({max_seq})", ids.len())));
        }
        Ok(ids)
    };
    match v {
        Json::String(s) => Ok(vec![encode_str(s)?]),
        Json::Array(items) => {
            if items.is_empty() {
                return Err(bad("\"input\" array must not be empty".into()));
            }
            if items.first().is_some_and(|x| x.as_u64().is_some()) {
                return Ok(vec![parse_ids(items)?]);
            }
            let mut batch = Vec::with_capacity(items.len());
            for (idx, item) in items.iter().enumerate() {
                match item {
                    Json::String(s) => batch.push(encode_str(s)?),
                    Json::Array(sub) => batch.push(parse_ids(sub)?),
                    _ => return Err(bad(format!("input[{idx}] must be string or token ID array"))),
                }
            }
            Ok(batch)
        }
        _ => Err(bad("\"input\" must be a string, array of strings, or array of token IDs".into())),
    }
}

fn handle_openai_embeddings(
    stream: &mut TcpStream,
    req: &HttpRequest,
    job_tx: &mpsc::Sender<EncoderJob>,
    ctx: &ConnCtx,
) -> std::result::Result<(), (u16, &'static str, String)> {
    let bad = |m: String| (400u16, "invalid_request_error", m);
    let root = parse_json_body(req)?;
    let add_special = root.get("add_special").and_then(Json::as_bool).unwrap_or(true);
    let inputs = parse_inputs(root.get("input").or_else(|| root.get("content")), &ctx.tok, ctx.max_seq, add_special)?;
    check_request_size(&inputs, ctx)?;

    let encoding_format = match root.get("encoding_format").filter(|v| !v.is_null()) {
        None => EmbedEncodingFormat::Float,
        Some(v) => match v.as_str() {
            Some("float") => EmbedEncodingFormat::Float,
            Some("base64") => EmbedEncodingFormat::Base64,
            Some(other) => return Err(bad(format!("unsupported encoding_format {other:?}"))),
            None => return Err(bad("\"encoding_format\" must be a string".into())),
        },
    };
    let pooling = match root.get("pooling_type").or_else(|| root.get("pooling")).filter(|v| !v.is_null()) {
        None => None,
        Some(v) => {
            let s = v.as_str().ok_or_else(|| bad("\"pooling_type\" must be a string".into()))?;
            let p = Pooling::parse(s).map_err(|e| bad(e.to_string()))?;
            if p == Pooling::None {
                return Err(bad("pooling_type \"none\" is not supported on /v1/embeddings".into()));
            }
            Some(p)
        }
    };
    let dimensions = match root.get("dimensions").filter(|v| !v.is_null()) {
        None => None,
        Some(v) => {
            let u = v.as_u64().ok_or_else(|| bad("\"dimensions\" must be a positive integer".into()))?;
            let d = usize::try_from(u).map_err(|_| bad("\"dimensions\" overflow".into()))?;
            if d == 0 {
                return Err(bad("\"dimensions\" must be >= 1".into()));
            }
            Some(d)
        }
    };
    let normalize = match root.get("normalize").filter(|v| !v.is_null()) {
        None => None,
        Some(v) => Some(v.as_bool().ok_or_else(|| bad("\"normalize\" must be a boolean".into()))?),
    };

    let prompt_tokens: usize = inputs.iter().map(Vec::len).sum();
    let (tx, rx) = mpsc::channel();
    job_tx
        .send(EncoderJob { inputs, pooling, dimensions, normalize, tx })
        .map_err(|_| (503, "server_error", "encoder worker unavailable".into()))?;
    let vectors = match rx.recv() {
        Ok(Ok(v)) => v,
        Ok(Err((code, msg))) => return Err((code, if code == 400 { "invalid_request_error" } else { "server_error" }, msg)),
        Err(_) => return Err((500, "server_error", "encoder worker channel closed".into())),
    };

    let mut data_items = Vec::with_capacity(vectors.len());
    for (idx, vec) in vectors.iter().enumerate() {
        let emb_repr = match encoding_format {
            EmbedEncodingFormat::Float => format_f32_array(vec),
            EmbedEncodingFormat::Base64 => json_quote(&encode_f32_le_base64(vec)),
        };
        data_items.push(format!("{{\"object\":\"embedding\",\"index\":{idx},\"embedding\":{emb_repr}}}"));
    }
    let model_q = json_quote(&ctx.alias);
    let body = format!(
        "{{\"object\":\"list\",\"data\":[{}],\"model\":{model_q},\"usage\":{{\"prompt_tokens\":{prompt_tokens},\"total_tokens\":{prompt_tokens}}}}}",
        data_items.join(",")
    );
    let _ = write_json(stream, 200, &body);
    Ok(())
}

fn handle_ollama_embed(
    stream: &mut TcpStream,
    req: &HttpRequest,
    job_tx: &mpsc::Sender<EncoderJob>,
    ctx: &ConnCtx,
) -> std::result::Result<(), (u16, &'static str, String)> {
    let root = parse_json_body(req)?;
    let inputs = parse_inputs(root.get("input"), &ctx.tok, ctx.max_seq, true)?;
    check_request_size(&inputs, ctx)?;
    let (tx, rx) = mpsc::channel();
    job_tx
        .send(EncoderJob { inputs, pooling: None, dimensions: None, normalize: None, tx })
        .map_err(|_| (503, "server_error", "encoder worker unavailable".into()))?;
    let vectors = match rx.recv() {
        Ok(Ok(v)) => v,
        Ok(Err((code, msg))) => return Err((code, if code == 400 { "invalid_request_error" } else { "server_error" }, msg)),
        Err(_) => return Err((500, "server_error", "encoder worker channel closed".into())),
    };
    let rows: Vec<String> = vectors.iter().map(|v| format_f32_array(v)).collect();
    let body = format!("{{\"model\":{},\"embeddings\":[{}]}}", json_quote(&ctx.alias), rows.join(","));
    let _ = write_json(stream, 200, &body);
    Ok(())
}

fn format_f32_array(vec: &[f32]) -> String {
    let mut buf = String::with_capacity(vec.len() * 12 + 2);
    buf.push('[');
    for (j, &val) in vec.iter().enumerate() {
        if j > 0 {
            buf.push(',');
        }
        let _ = write!(buf, "{val}");
    }
    buf.push(']');
    buf
}
