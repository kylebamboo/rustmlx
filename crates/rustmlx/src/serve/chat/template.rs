//! Multi-family chat prompt template encoding (`ChatML`, `DeepSeek-R1`, `Llama 3/4`,
//! `Muse-Glimmer`, `Gemma 4`, `Inkling 2`, and raw fallback) with prefix-cache boundary tracking.

use super::harmony_effort;
use super::{ChatMessage, EncodedChat, ThoughtProtocol};
use crate::serve::tools::format::{HARMONY_CALL_MARK, HARMONY_FIELD_MARK};
use crate::tokenizer::jinja::Value;
use crate::tokenizer::Tokenizer;
use crate::{Error, Result};

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum TemplateKind {
    ChatMl,
    DeepSeekR1,
    Llama4,
    Llama3,
    MuseAtem,
    Gemma4,
    Inkling2,
    Harmony,
    RawFallback,
}

fn detect_template(tok: &Tokenizer) -> TemplateKind {
    if super::harmony_protocol(tok).is_some() {
        TemplateKind::Harmony
    } else if tok.token_to_id("<|im_start|>").is_some() {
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


fn push_tag(tok: &Tokenizer, ids: &mut Vec<u32>, tag: &str) -> Result<()> {
    if !tag.is_empty() {
        ids.extend(tok.encode_with(tag, false, true)?);
    }
    Ok(())
}

const IN_BODY_TOOL_TAGS: &[&str] = &[
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
    "<|python_tag|>",
];

fn encode_plain_segment(tok: &Tokenizer, seg: &str) -> Result<Vec<u32>> {
    if seg.is_empty() {
        return Ok(Vec::new());
    }
    match tok.encode_with(seg, false, false) {
        Ok(b) => Ok(b),
        Err(Error::Unsupported(_)) => tok.encode(seg, false),
        Err(e) => Err(e),
    }
}

fn encode_body(tok: &Tokenizer, body: &str) -> Result<Vec<u32>> {
    if body.is_empty() {
        return Ok(Vec::new());
    }
    let active_tags: Vec<(&str, u32)> = IN_BODY_TOOL_TAGS
        .iter()
        .filter_map(|&t| tok.token_to_id(t).map(|id| (t, id)))
        .collect();
    if active_tags.is_empty() || !active_tags.iter().any(|&(t, _)| body.contains(t)) {
        return encode_plain_segment(tok, body);
    }
    let mut out = Vec::new();
    let mut rem = body;
    while !rem.is_empty() {
        let earliest = active_tags
            .iter()
            .filter_map(|&(t, id)| rem.find(t).map(|pos| (pos, t, id)))
            .min_by_key(|&(pos, _, _)| pos);
        match earliest {
            Some((pos, tag, id)) => {
                if pos > 0 {
                    out.extend(encode_plain_segment(tok, &rem[..pos])?);
                }
                out.push(id);
                rem = &rem[pos + tag.len()..];
            }
            None => {
                out.extend(encode_plain_segment(tok, rem)?);
                break;
            }
        }
    }
    Ok(out)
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
pub fn encode_chat_messages(tok: &Tokenizer, messages: &[ChatMessage], is_qwen4: bool, disable_thinking: bool) -> Result<EncodedChat> {
    encode_chat_messages_with(tok, messages, is_qwen4, disable_thinking, None)
}

/// [`encode_chat_messages`] with the request's `reasoning_effort` word (read by the Harmony layout).
pub fn encode_chat_messages_with(
    tok: &Tokenizer,
    messages: &[ChatMessage],
    is_qwen4: bool,
    disable_thinking: bool,
    effort: Option<&str>,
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
                    protocol = ThoughtProtocol::MuseAtem { msg_id, eot_id, eom_id: tok.token_to_id("<|eom|>") };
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
        TemplateKind::Harmony => {
            // The built-in layout (`--no-jinja`) of the Harmony template, tool namespace aside: a system
            // message, the first system / developer message as instructions, final-channel answers, and
            // calls and results the way the template writes them for history.
            let word = effort.map(|w| harmony_effort::level(w).unwrap_or(w));
            let effort = word.unwrap_or(if disable_thinking { "low" } else { "medium" });
            push_tag(tok, &mut ids, "<|start|>system<|message|>")?;
            push_body(tok, &mut ids, &format!("You are ChatGPT, a large language model trained by OpenAI.\nKnowledge cutoff: 2024-06\n\nReasoning: {effort}\n\n# Valid channels: analysis, commentary, final. Channel must be included for every message."))?;
            push_tag(tok, &mut ids, "<|end|>")?;
            let mut rest = messages;
            if let Some((first, tail)) = messages.split_first().filter(|(m, _)| m.role == "system" || m.role == "developer") {
                push_tag(tok, &mut ids, "<|start|>developer<|message|>")?;
                push_body(tok, &mut ids, &format!("# Instructions\n\n{}\n\n", first.content))?;
                push_tag(tok, &mut ids, "<|end|>")?;
                rest = tail;
            }
            system_prefix_len = ids.len();
            for (i, m) in rest.iter().enumerate() {
                if m.role == "functions" {
                    let (name, body) = m.content.split_once(HARMONY_FIELD_MARK).unwrap_or(("tool", &m.content));
                    push_tag(tok, &mut ids, &format!("<|start|>functions.{name} to=assistant<|channel|>commentary<|message|>"))?;
                    push_body(tok, &mut ids, &Value::Str(body.to_string()).to_json_with(None, None, false)?)?;
                    push_tag(tok, &mut ids, "<|end|>")?;
                } else if m.role == "assistant" && m.content.contains(HARMONY_CALL_MARK) {
                    let (text, calls) = m.content.split_once(HARMONY_CALL_MARK).unwrap_or((&m.content, ""));
                    // its analysis message (reasoning, then the text before the call) is dropped once an answer follows
                    let analysis = [m.reasoning.as_str(), text.trim_end_matches('\n')].iter().filter(|t| !t.is_empty()).copied().collect::<Vec<_>>().join("\n");
                    let answered = rest[i + 1..].iter().any(|n| n.role == "assistant" && !n.content.contains(HARMONY_CALL_MARK));
                    if !analysis.is_empty() && !answered {
                        push_tag(tok, &mut ids, "<|start|>assistant<|channel|>analysis<|message|>")?;
                        push_body(tok, &mut ids, &analysis)?;
                        push_tag(tok, &mut ids, "<|end|>")?;
                    }
                    for call in calls.split(HARMONY_CALL_MARK).filter(|c| !c.is_empty()) {
                        let (name, args) = call.split_once(HARMONY_FIELD_MARK).unwrap_or((call, "{}"));
                        let args = crate::json::parse(args).map_or_else(|_| args.to_string(), |j| Value::from_json(&j).to_json_with(None, None, false).unwrap_or_else(|_| args.to_string()));
                        push_tag(tok, &mut ids, &format!("<|start|>assistant to=functions.{name}<|channel|>commentary json<|message|>"))?;
                        push_body(tok, &mut ids, &args)?;
                        push_tag(tok, &mut ids, "<|call|>")?;
                    }
                } else {
                    let head = if m.role == "assistant" { "<|start|>assistant<|channel|>final<|message|>".to_string() } else { format!("<|start|>{}<|message|>", m.role) };
                    push_tag(tok, &mut ids, &head)?;
                    if push_msg_content(tok, &mut ids, m, &mut cache_tok_len)? {
                        cache_tok_len = Some(ids.len());
                    }
                    push_tag(tok, &mut ids, "<|end|>")?;
                }
            }
            push_tag(tok, &mut ids, "<|start|>assistant")?;
            if let Some(p) = super::harmony_protocol(tok) {
                protocol = match p {
                    ThoughtProtocol::Harmony { start_id, channel_id, message_id, end_id, constrain_id, .. } => {
                        ThoughtProtocol::Harmony { start_id, channel_id, message_id, end_id, constrain_id, drop_reasoning: disable_thinking }
                    }
                    other => other,
                };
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
        history_calls: 0,
    })
}
