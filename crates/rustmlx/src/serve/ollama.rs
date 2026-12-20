//! Zero-dependency Ollama-compatible HTTP API shim (`/api/version`, `/api/tags`, `/api/ps`,
//! `/api/chat`, `/api/generate`, `/api/embed`, `/api/embeddings`) for `rustmlx serve`.

use super::chat::{
    ChatMessage, ThoughtProtocol, json_quote, thinking_disabled,
};
use super::embed::EmbedJob;
use super::engine::{GenerationJob, JobEvent, SharedScheduler};
use super::http::{HttpRequest, begin_ndjson, write_json, write_ndjson_line};
use super::params::{ParsedGenOpts, parse_gen_opts};
use super::tools::{
    ParsedToolCall, ToolChoice, ToolFamily, compile_tool_grammar_with, parse_parallel_tool_calls,
    parse_tools_and_choice,
};
use crate::embed::{EmbedOptions, EmbedPooling};
use crate::grammar::{
    GrammarActivation, cached_compile_json_object_grammar, cached_compile_json_schema,
};
use crate::json::{self, Json};
use crate::tokenizer::Tokenizer;
use std::fmt::Write as _;
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};

const CREATED_AT: &str = "2026-01-01T00:00:00Z";

pub fn write_ollama_error(stream: &mut TcpStream, code: u16, msg: &str) {
    let body = format!("{{\"error\":{}}}", json_quote(msg));
    let _ = write_json(stream, code, &body);
}

fn parse_body(req: &HttpRequest) -> std::result::Result<Json, (u16, String)> {
    let text = std::str::from_utf8(&req.body)
        .map_err(|_| (400u16, "request body is not valid UTF-8".to_string()))?;
    let mut root = json::parse(text).map_err(|e| (400u16, format!("invalid JSON: {e:?}")))?;
    // `think` is a boolean or an effort level (`"low"` / `"medium"` / `"high"`): a level is the request's `reasoning_effort`.
    let level = root.get("think").and_then(Json::as_str).map(str::to_ascii_lowercase).filter(|l| THINK_LEVELS.contains(&l.as_str()));
    if let (Some(level), Json::Object(entries)) = (level, &mut root)
        && !entries.iter().any(|(k, _)| k == "reasoning_effort")
    {
        entries.push(("reasoning_effort".into(), Json::String(level)));
    }
    Ok(root)
}

const THINK_LEVELS: [&str; 3] = ["low", "medium", "high"];

/// The Ollama server version reported as `version` (what Ollama clients compare against); fixed, not the crate version.
/// It was `0.3.1` when this shim shipped and is deliberately not bumped with releases (`docs/RELEASING.md`); the shim
/// also takes `think` and tools, which are newer Ollama features, so raise it only after checking a client needs that.
pub const OLLAMA_COMPAT_VERSION: &str = "0.3.1";

/// `GET /api/version`: Ollama's `{"version": ...}` plus `rustmlx_version`, the crate version (extra fields are ignored by clients).
pub fn handle_version(stream: &mut TcpStream) {
    let body = format!("{{\"version\":\"{OLLAMA_COMPAT_VERSION}\",\"rustmlx_version\":\"{}\"}}", env!("CARGO_PKG_VERSION"));
    let _ = write_json(stream, 200, &body);
}

pub fn handle_tags(stream: &mut TcpStream, sched: &SharedScheduler) {
    let q = json_quote(&sched.alias);
    let body = format!(
        "{{\"models\":[{{\"name\":{q},\"model\":{q},\"modified_at\":\"{CREATED_AT}\",\"size\":0,\"digest\":\"rustmlx\",\"details\":{{\"format\":\"gguf\",\"family\":\"rustmlx\"}}}}]}}"
    );
    let _ = write_json(stream, 200, &body);
}

pub fn handle_ps(stream: &mut TcpStream, sched: &SharedScheduler) {
    let q = json_quote(&sched.alias);
    let body = format!(
        "{{\"models\":[{{\"name\":{q},\"model\":{q},\"size\":0,\"digest\":\"rustmlx\",\"expires_at\":\"2099-01-01T00:00:00Z\",\"size_vram\":0,\"context_length\":{}}}]}}",
        sched.ctx_size
    );
    let _ = write_json(stream, 200, &body);
}

pub(super) fn handle_router_tags(stream: &mut TcpStream, router: &super::router::Router) {
    let mut items = Vec::new();
    for h in router.handles() {
        let q = json_quote(h.alias());
        let sz = h.memory_bytes();
        items.push(format!(
            "{{\"name\":{q},\"model\":{q},\"modified_at\":\"{CREATED_AT}\",\"size\":{sz},\"digest\":\"rustmlx\",\"details\":{{\"format\":\"gguf\",\"family\":\"rustmlx\"}}}}"
        ));
    }
    let _ = write_json(stream, 200, &format!("{{\"models\":[{}]}}", items.join(",")));
}

pub(super) fn handle_router_ps(stream: &mut TcpStream, router: &super::router::Router) {
    let mut items = Vec::new();
    for h in router.handles() {
        if !matches!(h.state(), super::router::ModelState::Ready | super::router::ModelState::Draining { .. }) {
            continue;
        }
        let q = json_quote(h.alias());
        let sz = h.memory_bytes();
        items.push(format!(
            "{{\"name\":{q},\"model\":{q},\"size\":{sz},\"digest\":\"rustmlx\",\"expires_at\":\"2099-01-01T00:00:00Z\",\"size_vram\":{sz},\"context_length\":{}}}",
            h.cfg.serve.ctx_size
        ));
    }
    let _ = write_json(stream, 200, &format!("{{\"models\":[{}]}}", items.join(",")));
}

fn parse_ollama_opts(
    root: &Json,
    sched: &SharedScheduler,
) -> std::result::Result<(ParsedGenOpts, bool), (u16, String)> {
    // Ollama defaults `stream` to `true` when omitted!
    let stream_default_true = match root.get("stream").filter(|v| !v.is_null()) {
        None => true,
        Some(v) => v
            .as_bool()
            .ok_or_else(|| (400u16, "\"stream\" must be a boolean".to_string()))?,
    };

    // Merge Ollama `"options"` object (if present) into a flat JSON object for `parse_gen_opts`,
    // placing `"stream"` first so stray `"options.stream"` keys cannot shadow top-level `"stream"`.
    let mut merged: Vec<(String, Json)> = vec![("stream".into(), Json::Bool(stream_default_true))];
    let mut unlimited_predict = false;
    if let Some(opts_val) = root.get("options").filter(|v| !v.is_null()) {
        let obj = match opts_val {
            Json::Object(entries) => entries,
            _ => return Err((400u16, "\"options\" must be a JSON object".into())),
        };
        let has_num_predict = obj
            .iter()
            .any(|(k, v)| k == "num_predict" && !v.is_null());
        for (k, v) in obj {
            match k.as_str() {
                "stream" => {}
                "max_tokens" | "n_predict" if has_num_predict => {}
                "num_predict" if v.is_null() => {}
                "num_predict" => {
                    if let Some(f) = v.as_f64()
                        && f.is_finite()
                        && f.fract() == 0.0
                    {
                        if f == -1.0 || f == -2.0 {
                            unlimited_predict = true;
                        } else if f >= 0.0 {
                            merged.push(("max_tokens".into(), v.clone()));
                        } else {
                            return Err((
                                400u16,
                                "options.num_predict must be >= 0, -1, or -2".into(),
                            ));
                        }
                    } else {
                        return Err((400u16, "options.num_predict must be an integer".into()));
                    }
                }
                _ => merged.push((k.clone(), v.clone())),
            }
        }
    }
    let synth = Json::Object(merged);
    let mut opts = parse_gen_opts(&synth, sched).map_err(|(c, _, m)| (c, m))?;
    if unlimited_predict {
        opts.max_tokens = sched.ctx_size;
    }

    // Ollama `"format"`: `"json"` or inline JSON Schema object!
    if let Some(fmt) = root.get("format").filter(|v| !v.is_null()) {
        match fmt {
            Json::String(s) if s == "json" => {
                let g =
                    cached_compile_json_object_grammar().map_err(|e| (400u16, e.to_string()))?;
                opts.grammar = Some(g);
            }
            Json::String(s) if s.is_empty() => {}
            obj @ Json::Object(_) => {
                let g = cached_compile_json_schema(obj).map_err(|e| (400u16, e.to_string()))?;
                opts.grammar = Some(g);
            }
            _ => {
                return Err((
                    400u16,
                    "\"format\" must be \"json\" or a JSON Schema object".into(),
                ));
            }
        }
    }

    let disable_think = match root.get("think").filter(|v| !v.is_null()) {
        Some(Json::Bool(b)) => !b,
        Some(Json::String(l)) if THINK_LEVELS.contains(&l.to_ascii_lowercase().as_str()) => false,
        Some(_) => return Err((400u16, "\"think\" must be a boolean or \"low\" / \"medium\" / \"high\"".into())),
        None => thinking_disabled(root),
    };
    Ok((opts, disable_think))
}

fn format_ollama_tool_calls(calls: &[ParsedToolCall]) -> String {
    let mut items = Vec::with_capacity(calls.len());
    for tc in calls {
        let args = if crate::json::parse(&tc.arguments_json).is_ok_and(|j| j.as_object().is_some())
        {
            tc.arguments_json.as_str()
        } else {
            "{}"
        };
        items.push(format!(
            "{{\"function\":{{\"name\":{},\"arguments\":{args}}}}}",
            json_quote(&tc.name),
        ));
    }
    format!("[{}]", items.join(","))
}

fn map_done_reason(finish_reason: &str) -> &'static str {
    if finish_reason == "length" {
        "length"
    } else {
        "stop"
    }
}

pub fn handle_chat(
    stream: &mut TcpStream,
    req: &HttpRequest,
    sched: &Arc<SharedScheduler>,
    tok: &Tokenizer,
) -> std::result::Result<(), (u16, String)> {
    let root = parse_body(req)?;
    let (opts, disable_think) = parse_ollama_opts(&root, sched)?;
    let mut media = sched.vision().map(|v| super::chat::MediaParts { marker: v.marker.clone(), files: Vec::new() });
    let raw_messages: Vec<ChatMessage> =
        super::chat::parse_messages_media(&root, media.as_mut()).map_err(|e| (400u16, e.to_string()))?;

    let family = ToolFamily::detect(tok, sched.is_qwen4);
    let (tool_defs, tool_choice) =
        parse_tools_and_choice(&root).map_err(|e| (400u16, e.to_string()))?;
    let active_tools = !tool_defs.is_empty() && tool_choice != ToolChoice::None;
    let grammar_pair = match opts.grammar {
        Some(g) => Some((g, GrammarActivation::OnAnswerStart)),
        None if active_tools => {
            let parallel = parse_parallel_tool_calls(&root).unwrap_or(family.default_parallel());
            compile_tool_grammar_with(&tool_defs, &tool_choice, family, parallel)
                .map_err(|e| (400u16, e.to_string()))?
        }
        None => None,
    };

    let root = match sched.vision() {
        Some(v) if media.as_ref().is_some_and(|m| !m.files.is_empty()) => super::media::flatten_media(&root, &v.marker),
        _ => root,
    };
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
        .map_err(|e| (400u16, e.to_string()))?;
    if enc.tokens.is_empty() {
        return Err((400u16, "encoded prompt is empty".into()));
    }
    let mut enc = enc;
    let files = media.map(|m| m.files).unwrap_or_default();
    let images = super::media::apply_images(sched, &files, &mut enc).map_err(|e| (400u16, e.to_string()))?;
    let n_prompt = enc.tokens.len();
    enc.tokens = super::ctx_shift::fit_prompt(std::mem::take(&mut enc.tokens), sched.ctx_size, sched.persist())
        .map_err(|t| (400u16, format!("prompt ({} tokens) exceeds context length ({})", t.len(), sched.ctx_size)))?;
    if !images.is_empty() && enc.tokens.len() != n_prompt {
        return Err((400u16, format!("prompt with images ({n_prompt} tokens) exceeds context length ({})", sched.ctx_size)));
    }
    let max_new = super::ctx_shift::max_new_budget(opts.max_tokens, enc.tokens.len(), sched.ctx_size, sched.persist());
    let model_name = root
        .get("model")
        .and_then(Json::as_str)
        .unwrap_or(&sched.alias)
        .to_string();

    let req_id = sched.alloc_req_id();
    let cancelled = Arc::new(AtomicBool::new(false));
    let _disconnect_watch = sched.watch_disconnect(stream, &cancelled);
    let (tx, rx) = mpsc::channel();
    sched
        .try_enqueue(GenerationJob {
            req_id,
            prompt_tokens: enc.tokens,
            system_prefix_len: enc.system_prefix_len,
            history_calls: enc.history_calls,
            explicit_prefix_len: opts.cache_prefix_tokens.or(enc.cache_control_prefix_len),
            cache_prompt: opts.cache_prompt,
            stream: opts.stream,
            protocol: enc.protocol,
            split_reasoning: sched.reasoning_split && !disable_think,
            max_new,
            params: opts.params,
            custom_dry_breakers: opts.custom_dry_breakers,
            seed: opts.seed,
            stop_strings: opts.stop_strings,
            grammar: grammar_pair,
            tools: active_tools.then_some((family, tool_defs)),
            ext: Default::default(),
            lora: opts.lora,
            media: images,
            cancelled: Arc::clone(&cancelled),
            tx,
        })
        .map_err(|e| {
            let (code, _, msg) = e.to_http();
            (code, msg)
        })?;

    stream_or_collect_ollama(stream, rx, cancelled, &model_name, opts.stream, true)
}

pub fn handle_generate(
    stream: &mut TcpStream,
    req: &HttpRequest,
    sched: &Arc<SharedScheduler>,
    tok: &Tokenizer,
) -> std::result::Result<(), (u16, String)> {
    let root = parse_body(req)?;
    let (opts, disable_think) = parse_ollama_opts(&root, sched)?;
    let prompt_str = root
        .get("prompt")
        .and_then(Json::as_str)
        .ok_or_else(|| (400u16, "missing string \"prompt\" field".to_string()))?;
    let is_raw = root.get("raw").and_then(Json::as_bool).unwrap_or(false);
    // top-level `"images"`: each goes before the prompt text (as on /api/chat)
    let image_srcs: Vec<&str> = root.get("images").and_then(Json::as_array).map(|a| a.iter().map(|v| v.as_str().unwrap_or("")).collect()).unwrap_or_default();
    let mut media = match (image_srcs.is_empty(), sched.vision()) {
        (true, _) => None,
        (false, None) => return Err((400u16, crate::vision::media::NO_PROJECTOR.into())),
        (false, Some(_)) if is_raw => return Err((400u16, "\"images\" need a templated prompt (\"raw\": false)".into())),
        (false, Some(v)) => {
            let mut m = super::chat::MediaParts { marker: v.marker.clone(), files: Vec::new() };
            for src in &image_srcs {
                m.push_url(src).map_err(|e| (400u16, e.to_string()))?;
            }
            Some(m)
        }
    };
    let mut images = Vec::new();

    let (prompt_tokens, sys_len, protocol, history_calls) = if is_raw {
        let mut ids = tok
            .encode(prompt_str, false)
            .map_err(|e| (400u16, e.to_string()))?;
        if ids.is_empty() {
            ids = tok
                .encode(prompt_str, true)
                .map_err(|e| (400u16, e.to_string()))?;
            if ids.is_empty() {
                return Err((400u16, "raw prompt encoded to 0 tokens".into()));
            }
        }
        (
            ids,
            0,
            ThoughtProtocol::XmlThink {
                prefilled_open: false,
            },
            0,
        )
    } else {
        let mut msgs = Vec::new();
        if let Some(sys) = root.get("system").and_then(Json::as_str)
            && !sys.is_empty()
        {
            msgs.push(ChatMessage {
                role: "system".into(),
                content: sys.to_string(),
                reasoning: String::new(),
                cache_prefix_bytes: None,
            });
        }
        let prefix = media.as_ref().map(|m| m.marker.repeat(m.files.len())).unwrap_or_default();
        msgs.push(ChatMessage {
            role: "user".into(),
            content: prefix + prompt_str,
            reasoning: String::new(),
            cache_prefix_bytes: None,
        });
        let family = ToolFamily::detect(tok, sched.is_qwen4);
        let enc = sched
            .chat_render
            .encode_openai_request(
                tok,
                &root,
                &msgs,
                &[],
                &ToolChoice::None,
                family,
                disable_think,
            )
            .map_err(|e| (400u16, e.to_string()))?;
        let mut enc = enc;
        let files = media.take().map(|m| m.files).unwrap_or_default();
        images = super::media::apply_images(sched, &files, &mut enc).map_err(|e| (400u16, e.to_string()))?;
        (enc.tokens, enc.system_prefix_len, enc.protocol, enc.history_calls)
    };

    let n_prompt = prompt_tokens.len();
    let prompt_tokens = super::ctx_shift::fit_prompt(prompt_tokens, sched.ctx_size, sched.persist())
        .map_err(|t| (400u16, format!("prompt ({} tokens) exceeds context length ({})", t.len(), sched.ctx_size)))?;
    if !images.is_empty() && prompt_tokens.len() != n_prompt {
        return Err((400u16, format!("prompt with images ({n_prompt} tokens) exceeds context length ({})", sched.ctx_size)));
    }
    let max_new = super::ctx_shift::max_new_budget(opts.max_tokens, prompt_tokens.len(), sched.ctx_size, sched.persist());
    let model_name = root
        .get("model")
        .and_then(Json::as_str)
        .unwrap_or(&sched.alias)
        .to_string();

    let req_id = sched.alloc_req_id();
    let cancelled = Arc::new(AtomicBool::new(false));
    let _disconnect_watch = sched.watch_disconnect(stream, &cancelled);
    let (tx, rx) = mpsc::channel();
    sched
        .try_enqueue(GenerationJob {
            req_id,
            prompt_tokens,
            system_prefix_len: sys_len,
            history_calls,
            explicit_prefix_len: opts.cache_prefix_tokens,
            cache_prompt: opts.cache_prompt,
            stream: opts.stream,
            protocol,
            split_reasoning: !is_raw && sched.reasoning_split && !disable_think,
            max_new,
            params: opts.params,
            custom_dry_breakers: opts.custom_dry_breakers,
            seed: opts.seed,
            stop_strings: opts.stop_strings,
            grammar: opts.grammar.map(|g| (g, GrammarActivation::OnAnswerStart)),
            tools: None,
            ext: Default::default(),
            lora: opts.lora,
            media: images,
            cancelled: Arc::clone(&cancelled),
            tx,
        })
        .map_err(|e| {
            let (code, _, msg) = e.to_http();
            (code, msg)
        })?;

    stream_or_collect_ollama(stream, rx, cancelled, &model_name, opts.stream, false)
}

fn stream_or_collect_ollama(
    stream: &mut TcpStream,
    rx: mpsc::Receiver<JobEvent>,
    cancelled: Arc<AtomicBool>,
    model_name: &str,
    is_stream: bool,
    is_chat: bool,
) -> std::result::Result<(), (u16, String)> {
    let q_model = json_quote(model_name);
    if is_stream {
        let mut started = false;
        while let Ok(ev) = rx.recv() {
            match ev {
                JobEvent::Delta {
                    reasoning,
                    content,
                    ..
                } => {
                    if reasoning.is_empty() && content.is_empty() {
                        continue;
                    }
                    if !started {
                        if begin_ndjson(stream).is_err() {
                            cancelled.store(true, Ordering::Relaxed);
                            return Ok(());
                        }
                        started = true;
                    }
                    let line = if is_chat {
                        if !reasoning.is_empty() {
                            format!(
                                "{{\"model\":{q_model},\"created_at\":\"{CREATED_AT}\",\"message\":{{\"role\":\"assistant\",\"content\":{},\"thinking\":{}}},\"done\":false}}",
                                json_quote(&content),
                                json_quote(&reasoning)
                            )
                        } else {
                            format!(
                                "{{\"model\":{q_model},\"created_at\":\"{CREATED_AT}\",\"message\":{{\"role\":\"assistant\",\"content\":{}}},\"done\":false}}",
                                json_quote(&content)
                            )
                        }
                    } else if !reasoning.is_empty() {
                        format!(
                            "{{\"model\":{q_model},\"created_at\":\"{CREATED_AT}\",\"response\":{},\"thinking\":{},\"done\":false}}",
                            json_quote(&content),
                            json_quote(&reasoning)
                        )
                    } else {
                        format!(
                            "{{\"model\":{q_model},\"created_at\":\"{CREATED_AT}\",\"response\":{},\"done\":false}}",
                            json_quote(&content)
                        )
                    };
                    if write_ndjson_line(stream, &line).is_err() {
                        cancelled.store(true, Ordering::Relaxed);
                        return Ok(());
                    }
                }
                JobEvent::Done {
                    finish_reason,
                    prompt_tokens,
                    completion_tokens,
                    tool_calls,
                    ..
                } => {
                    if !started && begin_ndjson(stream).is_err() {
                        return Ok(());
                    }
                    let dr = json_quote(map_done_reason(finish_reason));
                    let line = if is_chat {
                        let tc_field = if tool_calls.is_empty() {
                            String::new()
                        } else {
                            format!(",\"tool_calls\":{}", format_ollama_tool_calls(&tool_calls))
                        };
                        format!(
                            "{{\"model\":{q_model},\"created_at\":\"{CREATED_AT}\",\"message\":{{\"role\":\"assistant\",\"content\":\"\"{tc_field}}},\"done\":true,\"done_reason\":{dr},\"prompt_eval_count\":{prompt_tokens},\"eval_count\":{completion_tokens}}}"
                        )
                    } else {
                        format!(
                            "{{\"model\":{q_model},\"created_at\":\"{CREATED_AT}\",\"response\":\"\",\"done\":true,\"done_reason\":{dr},\"prompt_eval_count\":{prompt_tokens},\"eval_count\":{completion_tokens}}}"
                        )
                    };
                    let _ = write_ndjson_line(stream, &line);
                    return Ok(());
                }
                JobEvent::Error { code, message } => {
                    if !started {
                        return Err((code, message));
                    }
                    let line = format!("{{\"error\":{},\"done\":true}}", json_quote(&message));
                    let _ = write_ndjson_line(stream, &line);
                    return Ok(());
                }
            }
        }
        return Ok(());
    }

    let mut reasoning_acc = String::new();
    let mut content_acc = String::new();
    while let Ok(ev) = rx.recv() {
        match ev {
            JobEvent::Delta {
                reasoning, content, ..
            } => {
                reasoning_acc.push_str(&reasoning);
                content_acc.push_str(&content);
            }
            JobEvent::Done {
                finish_reason,
                prompt_tokens,
                completion_tokens,
                tool_calls,
                ..
            } => {
                let dr = json_quote(map_done_reason(finish_reason));
                let body = if is_chat {
                    let think_f = if reasoning_acc.is_empty() {
                        String::new()
                    } else {
                        format!(",\"thinking\":{}", json_quote(&reasoning_acc))
                    };
                    let tc_f = if tool_calls.is_empty() {
                        String::new()
                    } else {
                        format!(",\"tool_calls\":{}", format_ollama_tool_calls(&tool_calls))
                    };
                    format!(
                        "{{\"model\":{q_model},\"created_at\":\"{CREATED_AT}\",\"message\":{{\"role\":\"assistant\",\"content\":{}{think_f}{tc_f}}},\"done\":true,\"done_reason\":{dr},\"prompt_eval_count\":{prompt_tokens},\"eval_count\":{completion_tokens}}}",
                        json_quote(&content_acc)
                    )
                } else {
                    let think_f = if reasoning_acc.is_empty() {
                        String::new()
                    } else {
                        format!(",\"thinking\":{}", json_quote(&reasoning_acc))
                    };
                    format!(
                        "{{\"model\":{q_model},\"created_at\":\"{CREATED_AT}\",\"response\":{}{think_f},\"done\":true,\"done_reason\":{dr},\"prompt_eval_count\":{prompt_tokens},\"eval_count\":{completion_tokens}}}",
                        json_quote(&content_acc)
                    )
                };
                let _ = write_json(stream, 200, &body);
                return Ok(());
            }
            JobEvent::Error { code, message } => return Err((code, message)),
        }
    }
    Err((500u16, "scheduler closed job channel unexpectedly".into()))
}

fn format_f32_vec(vec: &[f32]) -> String {
    let mut s = String::with_capacity(vec.len() * 11 + 2);
    s.push('[');
    for (i, &v) in vec.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        if v.is_finite() {
            let _ = write!(s, "{v}");
        } else {
            s.push_str("0.0");
        }
    }
    s.push(']');
    s
}

/// Handle Ollama `POST /api/embed` (`{"input": "..." | ["..."], "dimensions": N}`) and legacy
/// `POST /api/embeddings` (`{"prompt": "..."}`).
pub fn handle_embed(
    stream: &mut TcpStream,
    req: &HttpRequest,
    sched: &Arc<SharedScheduler>,
    tok: &Tokenizer,
    legacy_single: bool,
) -> std::result::Result<(), (u16, String)> {
    let root = parse_body(req)?;
    let input_val = root
        .get("input")
        .or_else(|| root.get("prompt"))
        .ok_or_else(|| (400u16, "missing \"input\" or \"prompt\" field".to_string()))?;

    let mut texts = Vec::new();
    match input_val {
        Json::String(s) => texts.push(s.as_str()),
        Json::Array(arr) if !legacy_single => {
            if arr.is_empty() {
                return Err((400u16, "\"input\" array must not be empty".into()));
            }
            for item in arr {
                let s = item
                    .as_str()
                    .ok_or_else(|| (400u16, "\"input\" array items must be strings".to_string()))?;
                texts.push(s);
            }
        }
        _ => {
            return Err((
                400u16,
                "\"input\" must be a string or array of strings".into(),
            ));
        }
    }

    let dimensions = match root.get("dimensions").filter(|v| !v.is_null()) {
        None => None,
        Some(v) => {
            let u = v
                .as_u64()
                .ok_or_else(|| (400u16, "\"dimensions\" must be a positive integer".to_string()))?;
            let d = usize::try_from(u).map_err(|_| (400u16, "dimensions overflow".to_string()))?;
            if d == 0 {
                return Err((400u16, "\"dimensions\" must be >= 1".into()));
            }
            Some(d)
        }
    };

    let mut encoded = Vec::with_capacity(texts.len());
    let mut total_toks = 0usize;
    for s in texts {
        let ids = tok.encode(s, true).map_err(|e| (400u16, e.to_string()))?;
        if ids.is_empty() {
            return Err((400u16, "embedding input encoded to 0 tokens".into()));
        }
        if ids.len() > sched.ctx_size {
            return Err((
                400u16,
                format!(
                    "embedding input ({} tokens) exceeds context length ({})",
                    ids.len(),
                    sched.ctx_size
                ),
            ));
        }
        total_toks = total_toks.saturating_add(ids.len());
        encoded.push(ids);
    }

    let req_id = sched.alloc_req_id();
    let (tx, rx) = mpsc::channel();
    sched
        .try_enqueue_embed(EmbedJob {
            req_id,
            inputs: encoded,
            opts: EmbedOptions {
                pooling: EmbedPooling::Last,
                dimensions,
                normalize: true,
            },
            tx,
        })
        .map_err(|e| {
            let (code, _, msg) = e.to_http();
            (code, msg)
        })?;

    let vecs = match rx.recv() {
        Ok(Ok(v)) => v,
        Ok(Err((code, msg))) => return Err((code, msg)),
        Err(_) => return Err((500u16, "scheduler closed embed channel".into())),
    };

    if legacy_single {
        let body = format!("{{\"embedding\":{}}}", format_f32_vec(&vecs[0]));
        let _ = write_json(stream, 200, &body);
    } else {
        let arr: Vec<String> = vecs.iter().map(|v| format_f32_vec(v)).collect();
        let model_name = root
            .get("model")
            .and_then(Json::as_str)
            .unwrap_or(&sched.alias);
        let body = format!(
            "{{\"model\":{},\"embeddings\":[{}],\"prompt_eval_count\":{total_toks}}}",
            json_quote(model_name),
            arr.join(",")
        );
        let _ = write_json(stream, 200, &body);
    }
    Ok(())
}
