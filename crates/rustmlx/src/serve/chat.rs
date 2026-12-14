//! Multi-turn OpenAI chat template encoding, token-level & `<think>...</think>` thought-channel
//! decoding, stop-string holdback, and RFC 8259 JSON formatting for `rustmlx serve`.

use crate::json::Json;
use crate::tokenizer::Tokenizer;
use crate::{Error, Result};
use std::fmt::Write as _;

pub use super::stream::{
    StopMatcher, ThinkSplitter, TokenStepOut, TokenStreamDecoder, default_stop_token_ids,
};

/// RFC 8259 quoted JSON string literal.
pub fn json_quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// One normalized OpenAI chat message.
#[derive(Clone, Debug)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
    pub reasoning: String,
    /// Optional prefix of `content` marked with `"cache_control"` (for multi-part content arrays
    /// where early text blocks carry `cache_control` and trailing blocks do not), or `Some(content.len())`
    /// when the message object itself carries `"cache_control"`.
    pub cache_prefix_bytes: Option<usize>,
}

fn has_cache_control(obj: &Json) -> bool {
    matches!(obj.get("cache_control"), Some(v) if !v.is_null() && v.as_bool() != Some(false))
}

fn extract_content_val(v: Option<&Json>) -> Result<(String, Option<usize>)> {
    match v {
        None | Some(Json::Null) => Ok((String::new(), None)),
        Some(Json::String(s)) => Ok((s.clone(), None)),
        Some(Json::Array(parts)) => {
            let mut out = String::new();
            let mut cache_at = None;
            for p in parts {
                match p {
                    Json::String(s) => out.push_str(s),
                    Json::Object(_) => {
                        let ty = p.get("type").and_then(Json::as_str).unwrap_or("text");
                        if ty == "text" || ty == "input_text" || ty == "output_text" {
                            if let Some(t) = p.get("text").and_then(Json::as_str) {
                                out.push_str(t);
                            }
                            if has_cache_control(p) {
                                cache_at = Some(out.len());
                            }
                        } else {
                            return Err(Error::Unsupported(format!(
                                "multimodal content part type {ty:?} is not supported on text-only endpoint"
                            )));
                        }
                    }
                    _ => return Err(Error::Format("message content array entry must be an object or string".into())),
                }
            }
            Ok((out, cache_at))
        }
        _ => Err(Error::Format("message content must be a string, array of text parts, or null".into())),
    }
}

/// Parse OpenAI `messages` array from a `/v1/chat/completions` JSON body.
pub fn parse_messages(root: &Json) -> Result<Vec<ChatMessage>> {
    let Some(arr) = root.get("messages").and_then(Json::as_array) else {
        return Err(Error::InvalidArgument("missing or non-array \"messages\" field".into()));
    };
    if arr.is_empty() {
        return Err(Error::InvalidArgument("\"messages\" array must not be empty".into()));
    }
    let mut out = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let Some(raw_role) = item.get("role").and_then(Json::as_str) else {
            return Err(Error::InvalidArgument(format!("messages[{idx}] missing string \"role\"")));
        };
        let role = match raw_role {
            "developer" => "system".to_string(),
            "system" | "user" | "assistant" | "tool" => raw_role.to_string(),
            other => return Err(Error::InvalidArgument(format!("messages[{idx}] unsupported role {other:?}"))),
        };
        let (content, part_cache) = extract_content_val(item.get("content"))?;
        let (reasoning, _) = extract_content_val(item.get("reasoning_content").or_else(|| item.get("reasoning")))?;
        let cache_prefix_bytes = if has_cache_control(item) {
            Some(content.len())
        } else {
            part_cache
        };
        out.push(ChatMessage { role, content, reasoning, cache_prefix_bytes });
    }
    Ok(out)
}

/// Extract optional `"thinking_off"` intent from request body (`enable_thinking: false`,
/// `chat_template_kwargs.enable_thinking: false`, or `reasoning_effort: "off" | "none"`).
pub fn thinking_disabled(root: &Json) -> bool {
    if root.get("enable_thinking").and_then(Json::as_bool) == Some(false) {
        return true;
    }
    if root
        .get("chat_template_kwargs")
        .and_then(|k| k.get("enable_thinking"))
        .and_then(Json::as_bool)
        == Some(false)
    {
        return true;
    }
    matches!(
        root.get("reasoning_effort").and_then(Json::as_str),
        Some(s) if s.eq_ignore_ascii_case("off") || s.eq_ignore_ascii_case("none")
    )
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum TemplateKind {
    ChatMl,
    DeepSeekR1,
    Llama4,
    Llama3,
    MuseAtem,
    Gemma4,
    Inkling2,
    RawFallback,
}

fn detect_template(tok: &Tokenizer) -> TemplateKind {
    if tok.token_to_id("<|im_start|>").is_some() {
        TemplateKind::ChatMl
    } else if tok.token_to_id("<｜User｜>").is_some() && tok.token_to_id("<｜Assistant｜>").is_some() {
        TemplateKind::DeepSeekR1
    } else if tok.token_to_id("<|header_start|>").is_some() && tok.token_to_id("<|eot|>").is_some() {
        TemplateKind::Llama4
    } else if tok.token_to_id("<|start_header_id|>").is_some() {
        TemplateKind::Llama3
    } else if tok.token_to_id("<|start|>").is_some()
        && tok.token_to_id("<|message|>").is_some()
        && tok.token_to_id("<|eot|>").is_some()
    {
        TemplateKind::MuseAtem
    } else if tok.token_to_id("<|turn>").is_some() && tok.token_to_id("<turn|>").is_some() {
        TemplateKind::Gemma4
    } else if tok.token_to_id("<|message_user|>").is_some() && tok.token_to_id("<|message_model|>").is_some() {
        TemplateKind::Inkling2
    } else {
        TemplateKind::RawFallback
    }
}

/// Model-family thought-channel framing active on a generation job.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ThoughtProtocol {
    /// Standard text or `<think>...</think>` XML tags (Qwen3/3.5/4, DeepSeek-R1, Llama, etc.).
    XmlThink { prefilled_open: bool },
    /// Muse-Glimmer ATEM: ` to=self<|message|>{thought}<|eot|><|start|>assistant to=user<|message|>{answer}<|eot|>`.
    MuseAtem { msg_id: u32, eot_id: u32 },
    /// Gemma 4 channel tags: `<|channel>thought\n{thought}<channel|>{answer}`.
    GemmaChannel { open_id: u32, close_id: u32 },
    /// Inkling 2 control-message blocks: `<|message_thought|><|content_text|>{thought}<|end_message|><|message_model|><|content_text|>{answer}`.
    Inkling2 {
        thought_id: u32,
        model_id: u32,
        content_id: Option<u32>,
        end_msg_id: u32,
        end_sample_id: Option<u32>,
    },
}

/// Encoded chat prompt + active [`ThoughtProtocol`] + reusable prefix boundaries.
pub struct EncodedChat {
    pub tokens: Vec<u32>,
    pub protocol: ThoughtProtocol,
    /// Token count after encoding all contiguous leading `system`/`developer` message(s) (0 if none).
    pub system_prefix_len: usize,
    /// Token count at the latest `"cache_control"` breakpoint inside `messages`, if any.
    pub cache_control_prefix_len: Option<usize>,
}

fn push_tag(tok: &Tokenizer, ids: &mut Vec<u32>, tag: &str) -> Result<()> {
    if !tag.is_empty() {
        ids.extend(tok.encode_with(tag, false, true)?);
    }
    Ok(())
}

fn encode_body(tok: &Tokenizer, body: &str) -> Result<Vec<u32>> {
    if body.is_empty() {
        return Ok(Vec::new());
    }
    match tok.encode_with(body, false, false) {
        Ok(b) => Ok(b),
        Err(Error::Unsupported(_)) => tok.encode(body, false),
        Err(e) => Err(e),
    }
}

fn push_body(tok: &Tokenizer, ids: &mut Vec<u32>, body: &str) -> Result<()> {
    ids.extend(encode_body(tok, body)?);
    Ok(())
}

fn push_msg_content(
    tok: &Tokenizer,
    ids: &mut Vec<u32>,
    m: &ChatMessage,
    cache_tok_len: &mut Option<usize>,
) -> Result<bool> {
    let base = ids.len();
    let full = encode_body(tok, &m.content)?;
    match m.cache_prefix_bytes {
        Some(bp) if bp > 0 && bp < m.content.len() && m.content.is_char_boundary(bp) => {
            let pref = encode_body(tok, &m.content[..bp])?;
            let lcp = full.iter().zip(&pref).take_while(|(a, b)| a == b).count();
            ids.extend(full);
            if lcp > 0 {
                *cache_tok_len = Some(base + lcp);
            }
            Ok(false)
        }
        Some(bp) if bp > 0 => {
            ids.extend(full);
            Ok(true)
        }
        _ => {
            ids.extend(full);
            Ok(false)
        }
    }
}

/// Encode multi-turn `messages` using `tok`'s chat template. Structural tags are encoded with
/// `parse_special = true`; on GGUF tokenizers, message bodies use `parse_special = false` to
/// prevent control-token injection (`tokenizer.json` checkpoints fall back to `encode(body, false)`).
pub fn encode_chat_messages(
    tok: &Tokenizer,
    messages: &[ChatMessage],
    is_qwen4: bool,
    disable_thinking: bool,
) -> Result<EncodedChat> {
    let mut ids = Vec::new();
    let kind = detect_template(tok);
    let mut protocol = ThoughtProtocol::XmlThink { prefilled_open: false };
    let has_think_tok = tok.token_to_id("<think>").is_some() && tok.token_to_id("</think>").is_some();
    let mut system_prefix_len = 0usize;
    let mut still_leading_sys = true;
    let mut cache_tok_len: Option<usize> = None;

    match kind {
        TemplateKind::ChatMl => {
            if is_qwen4 && !messages.iter().any(|m| m.role == "system") {
                let eff = if disable_thinking { "off" } else { "medium" };
                push_tag(tok, &mut ids, "<|im_start|>system\n")?;
                push_body(tok, &mut ids, &format!("Reasoning effort is set to {eff}."))?;
                push_tag(tok, &mut ids, "<|im_end|>\n")?;
                system_prefix_len = ids.len();
            }
            for m in messages {
                if m.role != "system" {
                    still_leading_sys = false;
                }
                push_tag(tok, &mut ids, &format!("<|im_start|>{}\n", m.role))?;
                let mark_after = if m.role == "assistant" && (is_qwen4 || !m.reasoning.is_empty()) && has_think_tok {
                    push_tag(tok, &mut ids, "<think>")?;
                    push_body(tok, &mut ids, m.reasoning.trim())?;
                    push_tag(tok, &mut ids, "</think>")?;
                    push_body(tok, &mut ids, m.content.trim())?;
                    m.cache_prefix_bytes.is_some()
                } else {
                    push_msg_content(tok, &mut ids, m, &mut cache_tok_len)?
                };
                push_tag(tok, &mut ids, "<|im_end|>\n")?;
                if mark_after {
                    cache_tok_len = Some(ids.len());
                }
                if still_leading_sys {
                    system_prefix_len = ids.len();
                }
            }
            push_tag(tok, &mut ids, "<|im_start|>assistant\n")?;
            if is_qwen4 && has_think_tok {
                if disable_thinking {
                    push_tag(tok, &mut ids, "<think></think>")?;
                } else {
                    push_tag(tok, &mut ids, "<think>")?;
                    protocol = ThoughtProtocol::XmlThink { prefilled_open: true };
                }
            } else if disable_thinking && has_think_tok {
                push_tag(tok, &mut ids, "<think>\n\n</think>\n\n")?;
            }
        }
        TemplateKind::DeepSeekR1 => {
            if tok.token_to_id("<｜begin▁of▁sentence｜>").is_some() {
                push_tag(tok, &mut ids, "<｜begin▁of▁sentence｜>")?;
            }
            for m in messages {
                if m.role != "system" && m.role != "developer" {
                    still_leading_sys = false;
                }
                match m.role.as_str() {
                    "system" | "developer" => {
                        let mark = push_msg_content(tok, &mut ids, m, &mut cache_tok_len)?;
                        push_body(tok, &mut ids, "\n")?;
                        if mark {
                            cache_tok_len = Some(ids.len());
                        }
                        if still_leading_sys {
                            system_prefix_len = ids.len();
                        }
                    }
                    "user" | "tool" => {
                        push_tag(tok, &mut ids, "<｜User｜>")?;
                        if push_msg_content(tok, &mut ids, m, &mut cache_tok_len)? {
                            cache_tok_len = Some(ids.len());
                        }
                    }
                    "assistant" => {
                        push_tag(tok, &mut ids, "<｜Assistant｜>")?;
                        let mark = push_msg_content(tok, &mut ids, m, &mut cache_tok_len)?;
                        push_tag(tok, &mut ids, "<｜end▁of▁sentence｜>")?;
                        if mark {
                            cache_tok_len = Some(ids.len());
                        }
                    }
                    _ => {}
                }
            }
            push_tag(tok, &mut ids, "<｜Assistant｜>")?;
            if has_think_tok {
                if disable_thinking {
                    push_tag(tok, &mut ids, "<think>\n</think>\n")?;
                } else {
                    push_tag(tok, &mut ids, "<think>\n")?;
                    protocol = ThoughtProtocol::XmlThink { prefilled_open: true };
                }
            }
        }
        TemplateKind::Llama4 => {
            if tok.token_to_id("<|begin_of_text|>").is_some() {
                push_tag(tok, &mut ids, "<|begin_of_text|>")?;
            }
            for m in messages {
                if m.role != "system" {
                    still_leading_sys = false;
                }
                push_tag(tok, &mut ids, &format!("<|header_start|>{}<|header_end|>\n\n", m.role))?;
                let mark = push_msg_content(tok, &mut ids, m, &mut cache_tok_len)?;
                push_tag(tok, &mut ids, "<|eot|>")?;
                if mark {
                    cache_tok_len = Some(ids.len());
                }
                if still_leading_sys {
                    system_prefix_len = ids.len();
                }
            }
            push_tag(tok, &mut ids, "<|header_start|>assistant<|header_end|>\n\n")?;
        }
        TemplateKind::Llama3 => {
            push_tag(tok, &mut ids, "<|begin_of_text|>")?;
            for m in messages {
                if m.role != "system" {
                    still_leading_sys = false;
                }
                push_tag(tok, &mut ids, &format!("<|start_header_id|>{}<|end_header_id|>\n\n", m.role))?;
                let mark = push_msg_content(tok, &mut ids, m, &mut cache_tok_len)?;
                push_tag(tok, &mut ids, "<|eot_id|>")?;
                if mark {
                    cache_tok_len = Some(ids.len());
                }
                if still_leading_sys {
                    system_prefix_len = ids.len();
                }
            }
            push_tag(tok, &mut ids, "<|start_header_id|>assistant<|end_header_id|>\n\n")?;
        }
        TemplateKind::MuseAtem => {
            if tok.token_to_id("<|begin_of_text|>").is_some() {
                push_tag(tok, &mut ids, "<|begin_of_text|>")?;
            }
            if !messages.iter().any(|m| m.role == "system") {
                push_tag(tok, &mut ids, "<|start|>system<|message|>")?;
                let sys = if disable_thinking {
                    "You are a helpful AI assistant.\nKnowledge cutoff: 2026-01-04.\n\nReasoning strength: low.\n\n# Valid recipients: \"user\"."
                } else {
                    "You are a helpful AI assistant.\nKnowledge cutoff: 2026-01-04.\n\nReasoning strength: high.\n\n# Valid recipients: \"self\", \"user\"."
                };
                push_body(tok, &mut ids, sys)?;
                push_tag(tok, &mut ids, "<|eot|>")?;
                system_prefix_len = ids.len();
            }
            for m in messages {
                if m.role != "system" {
                    still_leading_sys = false;
                }
                if m.role == "assistant" {
                    if !m.reasoning.is_empty() {
                        push_tag(tok, &mut ids, "<|start|>assistant to=self<|message|>")?;
                        push_body(tok, &mut ids, &m.reasoning)?;
                        push_tag(tok, &mut ids, "<|eot|>")?;
                    }
                    push_tag(tok, &mut ids, "<|start|>assistant to=user<|message|>")?;
                    let mark = push_msg_content(tok, &mut ids, m, &mut cache_tok_len)?;
                    push_tag(tok, &mut ids, "<|eot|>")?;
                    if mark {
                        cache_tok_len = Some(ids.len());
                    }
                } else {
                    push_tag(tok, &mut ids, &format!("<|start|>{}<|message|>", m.role))?;
                    let mark = push_msg_content(tok, &mut ids, m, &mut cache_tok_len)?;
                    push_tag(tok, &mut ids, "<|eot|>")?;
                    if mark {
                        cache_tok_len = Some(ids.len());
                    }
                    if still_leading_sys {
                        system_prefix_len = ids.len();
                    }
                }
            }
            if disable_thinking {
                push_tag(tok, &mut ids, "<|start|>assistant to=user<|message|>")?;
            } else {
                push_tag(tok, &mut ids, "<|start|>assistant")?;
                if let (Some(msg_id), Some(eot_id)) = (tok.token_to_id("<|message|>"), tok.token_to_id("<|eot|>")) {
                    protocol = ThoughtProtocol::MuseAtem { msg_id, eot_id };
                }
            }
        }
        TemplateKind::Gemma4 => {
            if tok.token_to_id("<bos>").is_some() {
                push_tag(tok, &mut ids, "<bos>")?;
            }
            let has_gemma_think = !disable_thinking && tok.token_to_id("<|think|>").is_some();
            if has_gemma_think && !messages.iter().any(|m| m.role == "system") {
                push_tag(tok, &mut ids, "<|turn>system\n<|think|><turn|>\n")?;
                system_prefix_len = ids.len();
            }
            for (idx, m) in messages.iter().enumerate() {
                if m.role != "system" {
                    still_leading_sys = false;
                }
                let r = if m.role == "assistant" { "model" } else { m.role.as_str() };
                if r == "system" && idx == 0 && has_gemma_think {
                    push_tag(tok, &mut ids, "<|turn>system\n<|think|>\n")?;
                } else {
                    push_tag(tok, &mut ids, &format!("<|turn>{r}\n"))?;
                }
                if m.role == "assistant"
                    && !m.reasoning.is_empty()
                    && tok.token_to_id("<|channel>").is_some()
                    && tok.token_to_id("<channel|>").is_some()
                {
                    push_tag(tok, &mut ids, "<|channel>thought\n")?;
                    push_body(tok, &mut ids, &m.reasoning)?;
                    push_tag(tok, &mut ids, "<channel|>")?;
                }
                let mark = push_msg_content(tok, &mut ids, m, &mut cache_tok_len)?;
                push_tag(tok, &mut ids, "<turn|>\n")?;
                if mark {
                    cache_tok_len = Some(ids.len());
                }
                if still_leading_sys {
                    system_prefix_len = ids.len();
                }
            }
            push_tag(tok, &mut ids, "<|turn>model\n")?;
            let ch_pair = tok.token_to_id("<|channel>").zip(tok.token_to_id("<channel|>"));
            if (disable_thinking || !has_gemma_think)
                && let Some((_, _)) = ch_pair
            {
                push_tag(tok, &mut ids, "<|channel>thought\n<channel|>")?;
            }
            if let Some((open_id, close_id)) = ch_pair {
                protocol = ThoughtProtocol::GemmaChannel { open_id, close_id };
            }
        }
        TemplateKind::Inkling2 => {
            let eff_line = if disable_thinking {
                "Thinking effort level: 0.0"
            } else {
                "Thinking effort level: 0.9"
            };
            let assistant_close = if tok.token_to_id("<|content_model_end_sampling|>").is_some() {
                "<|content_model_end_sampling|>"
            } else {
                "<|end_message|>"
            };
            if !messages.iter().any(|m| m.role == "system") {
                push_tag(tok, &mut ids, "<|message_system|><|content_text|>")?;
                push_body(tok, &mut ids, eff_line)?;
                push_tag(tok, &mut ids, "<|end_message|>")?;
                system_prefix_len = ids.len();
            }
            for (idx, m) in messages.iter().enumerate() {
                if m.role != "system" {
                    still_leading_sys = false;
                }
                match m.role.as_str() {
                    "system" => {
                        push_tag(tok, &mut ids, "<|message_system|><|content_text|>")?;
                        let mark = if idx == 0 && !m.content.contains("Thinking effort level:") {
                            let mut patched = m.clone();
                            let pfx = format!("{eff_line}\n");
                            patched.content = format!("{pfx}{}", m.content);
                            patched.cache_prefix_bytes = m.cache_prefix_bytes.map(|b| pfx.len() + b);
                            push_msg_content(tok, &mut ids, &patched, &mut cache_tok_len)?
                        } else {
                            push_msg_content(tok, &mut ids, m, &mut cache_tok_len)?
                        };
                        push_tag(tok, &mut ids, "<|end_message|>")?;
                        if mark {
                            cache_tok_len = Some(ids.len());
                        }
                        if still_leading_sys {
                            system_prefix_len = ids.len();
                        }
                    }
                    "assistant" => {
                        if !m.reasoning.is_empty() && tok.token_to_id("<|message_thought|>").is_some() {
                            push_tag(tok, &mut ids, "<|message_thought|><|content_text|>")?;
                            push_body(tok, &mut ids, &m.reasoning)?;
                            push_tag(tok, &mut ids, "<|end_message|>")?;
                        }
                        push_tag(tok, &mut ids, "<|message_model|><|content_text|>")?;
                        let mark = push_msg_content(tok, &mut ids, m, &mut cache_tok_len)?;
                        push_tag(tok, &mut ids, assistant_close)?;
                        if mark {
                            cache_tok_len = Some(ids.len());
                        }
                    }
                    _ => {
                        push_tag(tok, &mut ids, "<|message_user|><|content_text|>")?;
                        let mark = push_msg_content(tok, &mut ids, m, &mut cache_tok_len)?;
                        push_tag(tok, &mut ids, "<|end_message|>")?;
                        if mark {
                            cache_tok_len = Some(ids.len());
                        }
                    }
                }
            }
            if disable_thinking {
                push_tag(tok, &mut ids, "<|message_model|><|content_text|>")?;
            } else if let (Some(thought_id), Some(model_id), Some(end_msg_id)) = (
                tok.token_to_id("<|message_thought|>"),
                tok.token_to_id("<|message_model|>"),
                tok.token_to_id("<|end_message|>"),
            ) {
                protocol = ThoughtProtocol::Inkling2 {
                    thought_id,
                    model_id,
                    content_id: tok.token_to_id("<|content_text|>"),
                    end_msg_id,
                    end_sample_id: tok.token_to_id("<|content_model_end_sampling|>"),
                };
            } else {
                push_tag(tok, &mut ids, "<|message_model|><|content_text|>")?;
            }
        }
        TemplateKind::RawFallback => {
            for m in messages {
                if m.role != "system" {
                    still_leading_sys = false;
                }
                let pfx = format!("{}: ", m.role);
                let mut patched = m.clone();
                patched.content = format!("{pfx}{}\n", m.content);
                patched.cache_prefix_bytes = m.cache_prefix_bytes.map(|b| {
                    if b >= m.content.len() {
                        patched.content.len()
                    } else {
                        pfx.len() + b
                    }
                });
                if push_msg_content(tok, &mut ids, &patched, &mut cache_tok_len)? {
                    cache_tok_len = Some(ids.len());
                }
                if still_leading_sys {
                    system_prefix_len = ids.len();
                }
            }
            push_body(tok, &mut ids, "assistant: ")?;
        }
    }
    if ids.is_empty() {
        return Err(Error::InvalidArgument("encoded chat prompt has 0 tokens".into()));
    }
    if system_prefix_len >= ids.len() {
        system_prefix_len = 0;
    }
    let cache_control_prefix_len = cache_tok_len.filter(|&n| n > 0 && n < ids.len());
    Ok(EncodedChat {
        tokens: ids,
        protocol,
        system_prefix_len,
        cache_control_prefix_len,
    })
}
