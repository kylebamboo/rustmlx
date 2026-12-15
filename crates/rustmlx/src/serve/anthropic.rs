//! Anthropic Messages API (`POST /v1/messages` and `POST /v1/messages/count_tokens`) for
//! drop-in compatibility with Anthropic SDKs, Claude Code, and IDE agents.

use super::chat::{ChatMessage, encode_chat_messages, json_quote};
use super::engine::{GenerationJob, JobEvent, SharedScheduler};
use super::http::{HttpRequest, begin_sse, write_json};
use super::params::parse_gen_opts;
use super::parse_json_body;
use super::tools::{
    ToolChoice, ToolDef, ToolFamily, apply_tools_to_messages, compile_tool_grammar,
    serialize_json,
};
use crate::grammar::cached_compile_json_schema;
use crate::json::Json;
use crate::tokenizer::Tokenizer;
use std::io::Write as _;
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};

fn write_anthropic_sse(stream: &mut TcpStream, event: &str, data: &str) -> std::io::Result<()> {
    let payload = format!("event: {event}\ndata: {data}\n\n");
    stream.write_all(payload.as_bytes())?;
    stream.flush()
}

pub fn write_anthropic_error(stream: &mut TcpStream, code: u16, err_type: &str, msg: &str) {
    let body = format!(
        "{{\"type\":\"error\",\"error\":{{\"type\":{},\"message\":{}}}}}",
        json_quote(err_type),
        json_quote(msg)
    );
    let _ = write_json(stream, code, &body);
}

fn parse_anthropic_tools(
    root: &Json,
) -> std::result::Result<(Vec<ToolDef>, ToolChoice), (u16, &'static str, String)> {
    let bad = |m: String| (400u16, "invalid_request_error", m);
    let mut tools = Vec::new();
    if let Some(t_val) = root.get("tools").filter(|v| !v.is_null()) {
        let arr = t_val
            .as_array()
            .ok_or_else(|| bad("\"tools\" must be an array".into()))?;
        for (i, item) in arr.iter().enumerate() {
            let Some(name) = item.get("name").and_then(Json::as_str) else {
                return Err(bad(format!("tools[{i}] missing string \"name\"")));
            };
            if name.is_empty()
                || !name
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
            {
                return Err(bad(format!(
                    "tools[{i}] invalid tool name {name:?} (must match [A-Za-z0-9_-]+)"
                )));
            }
            let description = item
                .get("description")
                .and_then(Json::as_str)
                .unwrap_or("")
                .to_string();
            let parameters = item
                .get("input_schema")
                .or_else(|| item.get("parameters"))
                .cloned()
                .unwrap_or_else(|| Json::Object(vec![("type".into(), Json::String("object".into()))]));
            let strict = item.get("strict").and_then(Json::as_bool).unwrap_or(false);
            if strict {
                cached_compile_json_schema(&parameters).map_err(|e| bad(e.to_string()))?;
            }
            tools.push(ToolDef {
                name: name.to_string(),
                description,
                parameters,
                strict,
            });
        }
    }

    let choice = match root.get("tool_choice").filter(|v| !v.is_null()) {
        None => ToolChoice::Auto,
        Some(Json::String(s)) => match s.as_str() {
            "auto" => ToolChoice::Auto,
            "none" => ToolChoice::None,
            "any" | "required" => ToolChoice::Required,
            other => return Err(bad(format!("unsupported tool_choice {other:?}"))),
        },
        Some(obj @ Json::Object(_)) => {
            let Some(ty) = obj.get("type").and_then(Json::as_str) else {
                return Err(bad("tool_choice object missing string \"type\"".into()));
            };
            match ty {
                "auto" => ToolChoice::Auto,
                "none" => ToolChoice::None,
                "any" | "required" => ToolChoice::Required,
                "tool" | "function" => {
                    let name = obj
                        .get("name")
                        .and_then(Json::as_str)
                        .ok_or_else(|| bad("tool_choice.type=\"tool\" missing \"name\"".into()))?;
                    ToolChoice::Named(name.to_string())
                }
                other => return Err(bad(format!("unsupported tool_choice.type {other:?}"))),
            }
        }
        Some(_) => return Err(bad("\"tool_choice\" must be an object or string".into())),
    };
    if matches!(choice, ToolChoice::Required | ToolChoice::Named(_)) && tools.is_empty() {
        return Err(bad(
            "\"tool_choice\" requires at least one entry in \"tools\"".into(),
        ));
    }
    if let ToolChoice::Named(ref want) = choice
        && !tools.iter().any(|t| &t.name == want)
    {
        return Err(bad(format!(
            "tool_choice tool {want:?} is not declared in \"tools\""
        )));
    }
    Ok((tools, choice))
}

fn parse_anthropic_messages(
    root: &Json,
    family: ToolFamily,
) -> std::result::Result<(Vec<ChatMessage>, bool), (u16, &'static str, String)> {
    let bad = |m: String| (400u16, "invalid_request_error", m);
    let mut out = Vec::new();

    // Top-level `"system"` (string or array of `{type:"text", text, cache_control}`)
    if let Some(sys) = root.get("system").filter(|v| !v.is_null()) {
        match sys {
            Json::String(s) if !s.is_empty() => out.push(ChatMessage {
                role: "system".into(),
                content: s.clone(),
                reasoning: String::new(),
                cache_prefix_bytes: None,
            }),
            Json::Array(parts) => {
                let mut text = String::new();
                let mut cache_at = None;
                for p in parts {
                    let ty = p.get("type").and_then(Json::as_str).unwrap_or("text");
                    if ty != "text" {
                        return Err(bad(format!("unsupported system block type {ty:?}")));
                    }
                    if let Some(t) = p.get("text").and_then(Json::as_str) {
                        text.push_str(t);
                    }
                    if p.get("cache_control").is_some_and(|v| !v.is_null()) {
                        cache_at = Some(text.len());
                    }
                }
                if !text.is_empty() {
                    out.push(ChatMessage {
                        role: "system".into(),
                        content: text,
                        reasoning: String::new(),
                        cache_prefix_bytes: cache_at,
                    });
                }
            }
            Json::String(_) => {}
            _ => return Err(bad("\"system\" must be a string or array of text blocks".into())),
        }
    }

    let Some(msgs) = root.get("messages").and_then(Json::as_array) else {
        return Err(bad("missing array \"messages\" field".into()));
    };
    if msgs.is_empty() {
        return Err(bad("\"messages\" array must not be empty".into()));
    }

    for (idx, item) in msgs.iter().enumerate() {
        let Some(role) = item.get("role").and_then(Json::as_str) else {
            return Err(bad(format!("messages[{idx}] missing string \"role\"")));
        };
        if role != "user" && role != "assistant" {
            return Err(bad(format!(
                "messages[{idx}] unsupported Anthropic role {role:?} (expected \"user\" or \"assistant\")"
            )));
        }
        match item.get("content") {
            Some(Json::String(s)) => {
                let cache_at = item
                    .get("cache_control")
                    .is_some_and(|v| !v.is_null())
                    .then_some(s.len());
                out.push(ChatMessage {
                    role: role.to_string(),
                    content: s.clone(),
                    reasoning: String::new(),
                    cache_prefix_bytes: cache_at,
                });
            }
            Some(Json::Array(blocks)) => {
                if blocks.is_empty() {
                    return Err(bad(format!("messages[{idx}].content array must not be empty")));
                }
                let mut text = String::new();
                let mut reasoning = String::new();
                let mut cache_at = None;
                let mut tool_results: Vec<String> = Vec::new();

                for b in blocks {
                    let bty = b.get("type").and_then(Json::as_str).unwrap_or("text");
                    match bty {
                        "text" => {
                            if let Some(t) = b.get("text").and_then(Json::as_str) {
                                text.push_str(t);
                            }
                            if b.get("cache_control").is_some_and(|v| !v.is_null()) {
                                cache_at = Some(text.len());
                            }
                        }
                        "thinking" => {
                            if let Some(th) = b.get("thinking").and_then(Json::as_str) {
                                reasoning.push_str(th);
                            }
                        }
                        "redacted_thinking" => {}
                        "tool_use" => {
                            let name = b.get("name").and_then(Json::as_str).unwrap_or("tool");
                            let input_json = b
                                .get("input")
                                .map(serialize_json)
                                .unwrap_or_else(|| "{}".into());
                            if !text.is_empty() && !text.ends_with('\n') {
                                text.push('\n');
                            }
                            match family {
                                ToolFamily::QwenJson => {
                                    text.push_str(&format!(
                                        "<tool_call>\n{{\"name\": {}, \"arguments\": {}}}\n</tool_call>",
                                        json_quote(name),
                                        input_json
                                    ));
                                }
                                ToolFamily::Qwen4Xml => {
                                    text.push_str(&format!("<tool_call>\n<function={name}>\n"));
                                    if let Some(Json::Object(kvs)) = b.get("input") {
                                        for (k, v) in kvs {
                                            let vt = match v {
                                                Json::String(s) => s.clone(),
                                                other => serialize_json(other),
                                            };
                                            text.push_str(&format!(
                                                "<parameter={k}>\n{vt}\n</parameter>\n"
                                            ));
                                        }
                                    }
                                    text.push_str("</function>\n</tool_call>");
                                }
                                ToolFamily::LlamaPythonTag => {
                                    text.push_str(&format!(
                                        "<|python_tag|>{{\"name\": {}, \"parameters\": {}}}",
                                        json_quote(name),
                                        input_json
                                    ));
                                }
                            }
                        }
                        "tool_result" => {
                            let res_txt = match b.get("content") {
                                Some(Json::String(s)) => s.clone(),
                                Some(Json::Array(sub)) => {
                                    let mut acc = String::new();
                                    for sp in sub {
                                        if let Some(t) = sp.get("text").and_then(Json::as_str) {
                                            acc.push_str(t);
                                        }
                                    }
                                    acc
                                }
                                Some(other) => serialize_json(other),
                                None => String::new(),
                            };
                            tool_results.push(res_txt);
                        }
                        other => {
                            return Err(bad(format!(
                                "unsupported Anthropic content block type {other:?}"
                            )));
                        }
                    }
                }

                for tr in tool_results {
                    out.push(ChatMessage {
                        role: "tool".into(),
                        content: tr,
                        reasoning: String::new(),
                        cache_prefix_bytes: None,
                    });
                }
                if !text.is_empty() || !reasoning.is_empty() || out.is_empty() {
                    out.push(ChatMessage {
                        role: role.to_string(),
                        content: text,
                        reasoning,
                        cache_prefix_bytes: cache_at,
                    });
                }
            }
            _ => {
                return Err(bad(format!(
                    "messages[{idx}].content must be a string or array of content blocks"
                )));
            }
        }
    }

    // Anthropic `thinking: {"type": "disabled"}` vs `"enabled"`
    let disable_thinking = match root.get("thinking").and_then(|t| t.get("type")).and_then(Json::as_str) {
        Some("disabled") => true,
        Some("enabled") => false,
        _ => super::chat::thinking_disabled(root),
    };
    Ok((out, disable_thinking))
}

fn map_stop_reason(finish_reason: &str) -> &'static str {
    match finish_reason {
        "tool_calls" => "tool_use",
        "length" => "max_tokens",
        "stop_sequence" => "stop_sequence",
        _ => "end_turn",
    }
}

/// Handle `POST /v1/messages/count_tokens`.
pub fn handle_count_tokens(
    stream: &mut TcpStream,
    req: &HttpRequest,
    sched: &Arc<SharedScheduler>,
    tok: &Tokenizer,
) -> std::result::Result<(), (u16, &'static str, String)> {
    let root = parse_json_body(req)?;
    let family = ToolFamily::detect(tok, sched.is_qwen4);
    let (tools, choice) = parse_anthropic_tools(&root)?;
    let (msgs, disable_think) = parse_anthropic_messages(&root, family)?;
    let with_tools = apply_tools_to_messages(&msgs, None, &tools, &choice, family);
    let enc = encode_chat_messages(tok, &with_tools, sched.is_qwen4, disable_think)
        .map_err(|e| (400, "invalid_request_error", e.to_string()))?;
    let body = format!("{{\"input_tokens\":{}}}", enc.tokens.len());
    let _ = write_json(stream, 200, &body);
    Ok(())
}

/// Handle `POST /v1/messages` (`stream: false` JSON and `stream: true` Anthropic multi-event SSE).
pub fn handle_messages(
    stream: &mut TcpStream,
    req: &HttpRequest,
    sched: &Arc<SharedScheduler>,
    tok: &Tokenizer,
) -> std::result::Result<(), (u16, &'static str, String)> {
    let root = parse_json_body(req)?;
    let mut opts = parse_gen_opts(&root, sched)?;
    // Anthropic `stop_sequences` alias
    if let Some(ss_val) = root.get("stop_sequences").filter(|v| !v.is_null()) {
        let ss = ss_val.as_array().ok_or_else(|| {
            (
                400u16,
                "invalid_request_error",
                "\"stop_sequences\" must be an array of strings".into(),
            )
        })?;
        for item in ss {
            let s = item.as_str().ok_or_else(|| {
                (
                    400u16,
                    "invalid_request_error",
                    "\"stop_sequences\" items must be strings".into(),
                )
            })?;
            opts.stop_strings.push(s.to_string());
        }
    }

    let family = ToolFamily::detect(tok, sched.is_qwen4);
    let (tools, choice) = parse_anthropic_tools(&root)?;
    let (msgs, disable_think) = parse_anthropic_messages(&root, family)?;
    let with_tools = apply_tools_to_messages(&msgs, None, &tools, &choice, family);
    let enc = encode_chat_messages(tok, &with_tools, sched.is_qwen4, disable_think)
        .map_err(|e| (400, "invalid_request_error", e.to_string()))?;

    if enc.tokens.len() >= sched.ctx_size {
        return Err((
            400,
            "invalid_request_error",
            format!(
                "prompt length ({} tokens) exceeds server ctx_size ({})",
                enc.tokens.len(),
                sched.ctx_size
            ),
        ));
    }
    let grammar_pair = match opts.grammar {
        Some(g) => Some((g, crate::grammar::GrammarActivation::OnAnswerStart)),
        None => compile_tool_grammar(&tools, &choice, family)
            .map_err(|e| (400, "invalid_request_error", e.to_string()))?,
    };

    let max_new = opts.max_tokens.min(sched.ctx_size - enc.tokens.len());
    let explicit_prefix_len = opts.cache_prefix_tokens.or(enc.cache_control_prefix_len);
    let req_id = sched.alloc_req_id();
    let msg_id = format!("msg_rx_{req_id}");
    let model_name = root
        .get("model")
        .and_then(Json::as_str)
        .unwrap_or(&sched.alias)
        .to_string();
    let cancelled = Arc::new(AtomicBool::new(false));
    let (tx, rx) = mpsc::channel();
    let prompt_len = enc.tokens.len();

    sched
        .enqueue(GenerationJob {
            req_id,
            prompt_tokens: enc.tokens,
            system_prefix_len: enc.system_prefix_len,
            explicit_prefix_len,
            cache_prompt: opts.cache_prompt,
            protocol: enc.protocol,
            split_reasoning: true,
            max_new,
            params: opts.params,
            custom_dry_breakers: opts.custom_dry_breakers,
            seed: opts.seed,
            stop_strings: opts.stop_strings,
            grammar: grammar_pair,
            tools: if choice == ToolChoice::None {
                None
            } else if !tools.is_empty() {
                Some((family, tools))
            } else {
                None
            },
            cancelled: Arc::clone(&cancelled),
            tx,
        })
        .map_err(|e| (529, "overloaded_error", e.to_string()))?;

    let id_q = json_quote(&msg_id);
    let model_q = json_quote(&model_name);

    if opts.stream {
        if begin_sse(stream).is_err() {
            cancelled.store(true, Ordering::Relaxed);
            return Ok(());
        }
        let msg_start = format!(
            "{{\"type\":\"message_start\",\"message\":{{\"id\":{id_q},\"type\":\"message\",\"role\":\"assistant\",\"model\":{model_q},\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{{\"input_tokens\":{prompt_len},\"output_tokens\":0}}}}}}"
        );
        if write_anthropic_sse(stream, "message_start", &msg_start).is_err() {
            cancelled.store(true, Ordering::Relaxed);
            return Ok(());
        }

        // Track open Anthropic content block: None | Some((index, "thinking"|"text"|"tool_use"))
        let mut cur_block: Option<(usize, &'static str)> = None;
        let mut next_block_idx = 0usize;
        let mut tool_block_indices: Vec<usize> = Vec::new();

        let close_cur = |s: &mut TcpStream, cur: &mut Option<(usize, &'static str)>| -> bool {
            if let Some((bi, kind)) = cur.take() {
                if kind == "thinking" {
                    let sig = format!(
                        "{{\"type\":\"content_block_delta\",\"index\":{bi},\"delta\":{{\"type\":\"signature_delta\",\"signature\":\"rustmlx-t2\"}}}}"
                    );
                    if write_anthropic_sse(s, "content_block_delta", &sig).is_err() {
                        return false;
                    }
                }
                let stop = format!("{{\"type\":\"content_block_stop\",\"index\":{bi}}}");
                if write_anthropic_sse(s, "content_block_stop", &stop).is_err() {
                    return false;
                }
            }
            true
        };

        while let Ok(ev) = rx.recv() {
            match ev {
                JobEvent::Delta {
                    reasoning,
                    content,
                    tool_calls,
                } => {
                    if !reasoning.is_empty() {
                        if cur_block.map(|(_, k)| k) != Some("thinking") {
                            if !close_cur(stream, &mut cur_block) {
                                cancelled.store(true, Ordering::Relaxed);
                                return Ok(());
                            }
                            let bi = next_block_idx;
                            next_block_idx += 1;
                            let st = format!(
                                "{{\"type\":\"content_block_start\",\"index\":{bi},\"content_block\":{{\"type\":\"thinking\",\"thinking\":\"\"}}}}"
                            );
                            if write_anthropic_sse(stream, "content_block_start", &st).is_err() {
                                cancelled.store(true, Ordering::Relaxed);
                                return Ok(());
                            }
                            cur_block = Some((bi, "thinking"));
                        }
                        let bi = cur_block.map(|(i, _)| i).unwrap_or(0);
                        let dl = format!(
                            "{{\"type\":\"content_block_delta\",\"index\":{bi},\"delta\":{{\"type\":\"thinking_delta\",\"thinking\":{}}}}}",
                            json_quote(&reasoning)
                        );
                        if write_anthropic_sse(stream, "content_block_delta", &dl).is_err() {
                            cancelled.store(true, Ordering::Relaxed);
                            return Ok(());
                        }
                    }
                    if !content.is_empty() {
                        if cur_block.map(|(_, k)| k) != Some("text") {
                            if !close_cur(stream, &mut cur_block) {
                                cancelled.store(true, Ordering::Relaxed);
                                return Ok(());
                            }
                            let bi = next_block_idx;
                            next_block_idx += 1;
                            let st = format!(
                                "{{\"type\":\"content_block_start\",\"index\":{bi},\"content_block\":{{\"type\":\"text\",\"text\":\"\"}}}}"
                            );
                            if write_anthropic_sse(stream, "content_block_start", &st).is_err() {
                                cancelled.store(true, Ordering::Relaxed);
                                return Ok(());
                            }
                            cur_block = Some((bi, "text"));
                        }
                        let bi = cur_block.map(|(i, _)| i).unwrap_or(0);
                        let dl = format!(
                            "{{\"type\":\"content_block_delta\",\"index\":{bi},\"delta\":{{\"type\":\"text_delta\",\"text\":{}}}}}",
                            json_quote(&content)
                        );
                        if write_anthropic_sse(stream, "content_block_delta", &dl).is_err() {
                            cancelled.store(true, Ordering::Relaxed);
                            return Ok(());
                        }
                    }
                    for tc in tool_calls {
                        if let (Some(id), Some(name)) = (tc.id, tc.name) {
                            if !close_cur(stream, &mut cur_block) {
                                cancelled.store(true, Ordering::Relaxed);
                                return Ok(());
                            }
                            let bi = next_block_idx;
                            next_block_idx += 1;
                            if tool_block_indices.len() <= tc.index {
                                tool_block_indices.resize(tc.index + 1, bi);
                            }
                            tool_block_indices[tc.index] = bi;
                            let st = format!(
                                "{{\"type\":\"content_block_start\",\"index\":{bi},\"content_block\":{{\"type\":\"tool_use\",\"id\":{},\"name\":{},\"input\":{{}}}}}}",
                                json_quote(&id),
                                json_quote(&name)
                            );
                            if write_anthropic_sse(stream, "content_block_start", &st).is_err() {
                                cancelled.store(true, Ordering::Relaxed);
                                return Ok(());
                            }
                            cur_block = Some((bi, "tool_use"));
                        }
                        if !tc.arguments_delta.is_empty() {
                            let bi = tool_block_indices
                                .get(tc.index)
                                .copied()
                                .or_else(|| cur_block.map(|(i, _)| i))
                                .unwrap_or(0);
                            let dl = format!(
                                "{{\"type\":\"content_block_delta\",\"index\":{bi},\"delta\":{{\"type\":\"input_json_delta\",\"partial_json\":{}}}}}",
                                json_quote(&tc.arguments_delta)
                            );
                            if write_anthropic_sse(stream, "content_block_delta", &dl).is_err() {
                                cancelled.store(true, Ordering::Relaxed);
                                return Ok(());
                            }
                        }
                    }
                }
                JobEvent::Done {
                    finish_reason,
                    prompt_tokens,
                    reused_tokens,
                    completion_tokens,
                    ..
                } => {
                    let _ = close_cur(stream, &mut cur_block);
                    let sr = map_stop_reason(finish_reason);
                    let md = format!(
                        "{{\"type\":\"message_delta\",\"delta\":{{\"stop_reason\":{},\"stop_sequence\":null}},\"usage\":{{\"input_tokens\":{prompt_tokens},\"cache_read_input_tokens\":{reused_tokens},\"output_tokens\":{completion_tokens}}}}}",
                        json_quote(sr)
                    );
                    let _ = write_anthropic_sse(stream, "message_delta", &md);
                    let _ = write_anthropic_sse(
                        stream,
                        "message_stop",
                        "{\"type\":\"message_stop\"}",
                    );
                    return Ok(());
                }
                JobEvent::Error { message, .. } => {
                    let err_ev = format!(
                        "{{\"type\":\"error\",\"error\":{{\"type\":\"api_error\",\"message\":{}}}}}",
                        json_quote(&message)
                    );
                    let _ = write_anthropic_sse(stream, "error", &err_ev);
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
                JobEvent::Delta {
                    reasoning, content, ..
                } => {
                    full_reasoning.push_str(&reasoning);
                    full_content.push_str(&content);
                }
                JobEvent::Done {
                    finish_reason,
                    prompt_tokens,
                    reused_tokens,
                    completion_tokens,
                    tool_calls,
                } => {
                    let mut blocks = Vec::new();
                    if !full_reasoning.is_empty() {
                        blocks.push(format!(
                            "{{\"type\":\"thinking\",\"thinking\":{},\"signature\":\"rustmlx-t2\"}}",
                            json_quote(&full_reasoning)
                        ));
                    }
                    if !full_content.is_empty() || (blocks.is_empty() && tool_calls.is_empty()) {
                        blocks.push(format!(
                            "{{\"type\":\"text\",\"text\":{}}}",
                            json_quote(&full_content)
                        ));
                    }
                    for tc in &tool_calls {
                        let input_raw = if crate::json::parse(&tc.arguments_json).is_ok() {
                            tc.arguments_json.clone()
                        } else {
                            "{}".into()
                        };
                        blocks.push(format!(
                            "{{\"type\":\"tool_use\",\"id\":{},\"name\":{},\"input\":{input_raw}}}",
                            json_quote(&tc.id),
                            json_quote(&tc.name)
                        ));
                    }
                    let sr = if !tool_calls.is_empty() {
                        "tool_use"
                    } else {
                        map_stop_reason(finish_reason)
                    };
                    let body = format!(
                        "{{\"id\":{id_q},\"type\":\"message\",\"role\":\"assistant\",\"model\":{model_q},\"content\":[{}],\"stop_reason\":{},\"stop_sequence\":null,\"usage\":{{\"input_tokens\":{prompt_tokens},\"cache_read_input_tokens\":{reused_tokens},\"output_tokens\":{completion_tokens}}}}}",
                        blocks.join(","),
                        json_quote(sr)
                    );
                    let _ = write_json(stream, 200, &body);
                    return Ok(());
                }
                JobEvent::Error { code, message } => {
                    return Err((code, "api_error", message));
                }
            }
        }
        Err((500, "api_error", "scheduler channel closed unexpectedly".into()))
    }
}
