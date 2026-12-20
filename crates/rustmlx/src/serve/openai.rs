//! OpenAI-compatible endpoints: `POST /v1/chat/completions` and `POST /v1/completions`,
//! streaming (SSE) or not, submitted to the shared scheduler.

use crate::json::Json;
use crate::tokenizer::Tokenizer;
use super::chat::{ChatMessage, ThoughtProtocol, json_quote, thinking_disabled};
use super::engine::{GenerationJob, JobEvent, SharedScheduler};
use super::http::{HttpRequest, begin_sse, write_json, write_sse_data};
use super::params::parse_gen_opts;
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::time::{SystemTime, UNIX_EPOCH};
use super::{logprobs, parse_json_body, tools};

fn unix_secs() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

pub(super) fn handle_chat_completions(
    stream: &mut TcpStream,
    req: &HttpRequest,
    sched: &Arc<SharedScheduler>,
    tok: &Tokenizer,
) -> std::result::Result<(), (u16, &'static str, String)> {
    let root = parse_json_body(req)?;
    let opts = parse_gen_opts(&root, sched)?;
    let (ext, lp_out) = logprobs::parse_sample_ext(&root, true, tok.vocab_size())?;
    let mut media = sched.vision().map(|v| super::chat::MediaParts { marker: v.marker.clone(), files: Vec::new() });
    let raw_messages: Vec<ChatMessage> = super::chat::parse_messages_media(&root, media.as_mut())
        .map_err(|e| (400, "invalid_request_error", e.to_string()))?;
    let family = tools::ToolFamily::detect(tok, sched.is_qwen4);
    let (tool_defs, tool_choice) = tools::parse_tools_and_choice(&root)
        .map_err(|e| (400, "invalid_request_error", e.to_string()))?;
    let disable_think = thinking_disabled(&root);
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
        .map_err(|e| (400, "invalid_request_error", e.to_string()))?;
    let grammar_pair = match opts.grammar {
        Some(g) => Some((g, crate::grammar::GrammarActivation::OnAnswerStart)),
        None => tools::compile_tool_grammar_with(
            &tool_defs,
            &tool_choice,
            family,
            tools::parse_parallel_tool_calls(&root).unwrap_or(family.default_parallel()),
        )
            .map_err(|e| (400, "invalid_request_error", e.to_string()))?,
    };
    let active_tools = if tool_choice == tools::ToolChoice::None || tool_defs.is_empty() {
        None
    } else {
        Some((family, tool_defs))
    };

    let mut enc = enc;
    let files = media.map(|m| m.files).unwrap_or_default();
    let images = super::media::apply_images(sched, &files, &mut enc).map_err(|e| (400, "invalid_request_error", e.to_string()))?;
    let n_prompt = enc.tokens.len();
    enc.tokens = super::ctx_shift::fit_prompt(std::mem::take(&mut enc.tokens), sched.ctx_size, sched.persist()).map_err(|t| {
        (400, "context_length_exceeded", format!("prompt length ({} tokens) exceeds server ctx_size ({})", t.len(), sched.ctx_size))
    })?;
    if !images.is_empty() && enc.tokens.len() != n_prompt {
        return Err((400, "context_length_exceeded", format!("prompt with images ({n_prompt} tokens) exceeds server ctx_size ({})", sched.ctx_size)));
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
    let max_new = super::ctx_shift::max_new_budget(opts.max_tokens, enc.tokens.len(), sched.ctx_size, sched.persist());
    let explicit_prefix_len = opts.cache_prefix_tokens.or(enc.cache_control_prefix_len);

    let req_id = sched.alloc_req_id();
    let chat_id = format!("chatcmpl-rx-{req_id}");
    let created = unix_secs();
    let cancelled = Arc::new(AtomicBool::new(false));
    let _disconnect_watch = sched.watch_disconnect(stream, &cancelled);
    let (tx, rx) = mpsc::channel();

    sched
        .try_enqueue(GenerationJob {
            req_id,
            prompt_tokens: enc.tokens,
            system_prefix_len: enc.system_prefix_len,
            history_calls: enc.history_calls,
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
            ext,
            lora: opts.lora,
            media: images,
            cancelled: Arc::clone(&cancelled),
            tx,
        })
        .map_err(|e| e.to_http())?;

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
                JobEvent::Delta { reasoning, content, tool_calls, logprobs: lps } => {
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
                    if fields.is_empty() && lps.is_empty() {
                        continue;
                    }
                    let lp_field = if lp_out.chat && !lps.is_empty() {
                        format!(",\"logprobs\":{}", logprobs::chat_logprobs_json(tok, &lps))
                    } else {
                        String::new()
                    };
                    let chunk = format!(
                        "{{\"id\":{id_q},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{model_q},\"choices\":[{{\"index\":0,\"delta\":{{{}}}{lp_field},\"finish_reason\":null}}]}}",
                        fields.join(",")
                    );
                    if write_sse_data(stream, &chunk).is_err() {
                        cancelled.store(true, Ordering::Relaxed);
                        return Ok(());
                    }
                }
                JobEvent::Done { finish_reason, prompt_tokens, reused_tokens, completion_tokens, .. } => {
                    let end_chunk = format!(
                        "{{\"id\":{id_q},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{model_q},\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":{}}}]}}",
                        json_quote(finish_reason)
                    );
                    let _ = write_sse_data(stream, &end_chunk);
                    // `stream_options.include_usage`: one more chunk with empty `choices`.
                    if opts.include_usage {
                        let usage_chunk = format!(
                            "{{\"id\":{id_q},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{model_q},\"choices\":[],\"usage\":{{\"prompt_tokens\":{prompt_tokens},\"completion_tokens\":{completion_tokens},\"total_tokens\":{},\"prompt_tokens_details\":{{\"cached_tokens\":{reused_tokens}}}}}}}",
                            prompt_tokens + completion_tokens
                        );
                        let _ = write_sse_data(stream, &usage_chunk);
                    }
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
        let mut all_lps = Vec::new();
        while let Ok(ev) = rx.recv() {
            match ev {
                JobEvent::Delta { reasoning, content, logprobs: lps, .. } => {
                    full_reasoning.push_str(&reasoning);
                    full_content.push_str(&content);
                    all_lps.extend(lps);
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
                    let lp_field = if lp_out.chat {
                        format!(",\"logprobs\":{}", logprobs::chat_logprobs_json(tok, &all_lps))
                    } else {
                        String::new()
                    };
                    let body = format!(
                        "{{\"id\":{id_q},\"object\":\"chat.completion\",\"created\":{created},\"model\":{model_q},\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":{content_repr}{reasoning_field}{tc_field}}}{lp_field},\"finish_reason\":{}}}],\"usage\":{{\"prompt_tokens\":{prompt_tokens},\"completion_tokens\":{completion_tokens},\"total_tokens\":{},\"prompt_tokens_details\":{{\"cached_tokens\":{reused_tokens}}}}}}}",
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

pub(super) fn handle_raw_completions(
    stream: &mut TcpStream,
    req: &HttpRequest,
    sched: &Arc<SharedScheduler>,
    tok: &Tokenizer,
) -> std::result::Result<(), (u16, &'static str, String)> {
    let root = parse_json_body(req)?;
    let opts = parse_gen_opts(&root, sched)?;
    let (ext, lp_out) = logprobs::parse_sample_ext(&root, false, tok.vocab_size())?;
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
    let tokens = super::ctx_shift::fit_prompt(tokens, sched.ctx_size, sched.persist()).map_err(|t| {
        (400, "context_length_exceeded", format!("prompt length ({} tokens) exceeds server ctx_size ({})", t.len(), sched.ctx_size))
    })?;
    if let Some(cp) = opts.cache_prefix_tokens
        && cp >= tokens.len()
    {
        return Err((
            400,
            "invalid_request_error",
            format!("\"cache_prefix_tokens\" ({cp}) must be strictly less than encoded prompt length ({})", tokens.len()),
        ));
    }
    let max_new = super::ctx_shift::max_new_budget(opts.max_tokens, tokens.len(), sched.ctx_size, sched.persist());
    let req_id = sched.alloc_req_id();
    let cmpl_id = format!("cmpl-rx-{req_id}");
    let created = unix_secs();
    let cancelled = Arc::new(AtomicBool::new(false));
    let _disconnect_watch = sched.watch_disconnect(stream, &cancelled);
    let (tx, rx) = mpsc::channel();

    sched
        .try_enqueue(GenerationJob {
            req_id,
            prompt_tokens: tokens,
            system_prefix_len: 0,
            history_calls: 0,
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
            ext,
            lora: opts.lora,
            media: Vec::new(),
            cancelled: Arc::clone(&cancelled),
            tx,
        })
        .map_err(|e| e.to_http())?;

    let model_q = json_quote(&sched.alias);
    let id_q = json_quote(&cmpl_id);

    if opts.stream {
        if begin_sse(stream).is_err() {
            cancelled.store(true, Ordering::Relaxed);
            return Ok(());
        }
        let mut text_offset = 0usize;
        while let Ok(ev) = rx.recv() {
            match ev {
                JobEvent::Delta { content, logprobs: lps, .. } if !content.is_empty() || !lps.is_empty() => {
                    let cq = json_quote(&content);
                    let (lp_field, probs_field) = raw_logprob_fields(tok, lp_out, &lps, &mut text_offset);
                    let chunk = format!(
                        "{{\"id\":{id_q},\"object\":\"text_completion\",\"created\":{created},\"model\":{model_q},\"content\":{cq}{probs_field},\"choices\":[{{\"index\":0,\"text\":{cq}{lp_field},\"finish_reason\":null}}]}}"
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
        let mut all_lps = Vec::new();
        while let Ok(ev) = rx.recv() {
            match ev {
                JobEvent::Delta { content, logprobs: lps, .. } => {
                    text_out.push_str(&content);
                    all_lps.extend(lps);
                }
                JobEvent::Done { finish_reason, prompt_tokens, reused_tokens, completion_tokens, .. } => {
                    let tq = json_quote(&text_out);
                    let (lp_field, probs_field) = raw_logprob_fields(tok, lp_out, &all_lps, &mut 0);
                    let body = format!(
                        "{{\"id\":{id_q},\"object\":\"text_completion\",\"created\":{created},\"model\":{model_q},\"content\":{tq}{probs_field},\"choices\":[{{\"index\":0,\"text\":{tq}{lp_field},\"finish_reason\":{}}}],\"usage\":{{\"prompt_tokens\":{prompt_tokens},\"completion_tokens\":{completion_tokens},\"total_tokens\":{},\"prompt_tokens_details\":{{\"cached_tokens\":{reused_tokens}}}}}}}",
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

/// `(choices[].logprobs, completion_probabilities)` JSON field suffixes for a completions response.
fn raw_logprob_fields(
    tok: &Tokenizer,
    out: logprobs::LogprobOutput,
    lps: &[logprobs::TokenLogprob],
    text_offset: &mut usize,
) -> (String, String) {
    let lp = if out.legacy {
        format!(",\"logprobs\":{}", logprobs::legacy_logprobs_json(tok, lps, text_offset))
    } else {
        String::new()
    };
    let probs = if out.llama {
        format!(",\"completion_probabilities\":{}", logprobs::llama_probs_json(tok, lps))
    } else {
        String::new()
    };
    (lp, probs)
}
