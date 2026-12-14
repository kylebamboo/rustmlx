//! Multi-turn OpenAI chat template encoding, token-level & `<think>...</think>` thought-channel
//! decoding, stop-string holdback, and RFC 8259 JSON formatting for `rustmlx serve`.

use crate::json::Json;
use crate::tokenizer::Tokenizer;
use crate::{Error, Result};
use std::fmt::Write as _;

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
}

fn extract_content_val(v: Option<&Json>) -> Result<String> {
    match v {
        None | Some(Json::Null) => Ok(String::new()),
        Some(Json::String(s)) => Ok(s.clone()),
        Some(Json::Array(parts)) => {
            let mut out = String::new();
            for p in parts {
                match p {
                    Json::String(s) => out.push_str(s),
                    Json::Object(_) => {
                        let ty = p.get("type").and_then(Json::as_str).unwrap_or("text");
                        if ty == "text" || ty == "input_text" || ty == "output_text" {
                            if let Some(t) = p.get("text").and_then(Json::as_str) {
                                out.push_str(t);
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
            Ok(out)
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
        let content = extract_content_val(item.get("content"))?;
        let reasoning = extract_content_val(item.get("reasoning_content").or_else(|| item.get("reasoning")))?;
        out.push(ChatMessage { role, content, reasoning });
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

/// Encoded chat prompt + active [`ThoughtProtocol`].
pub struct EncodedChat {
    pub tokens: Vec<u32>,
    pub protocol: ThoughtProtocol,
}

fn push_tag(tok: &Tokenizer, ids: &mut Vec<u32>, tag: &str) -> Result<()> {
    if !tag.is_empty() {
        ids.extend(tok.encode_with(tag, false, true)?);
    }
    Ok(())
}

fn push_body(tok: &Tokenizer, ids: &mut Vec<u32>, body: &str) -> Result<()> {
    if !body.is_empty() {
        match tok.encode_with(body, false, false) {
            Ok(b) => ids.extend(b),
            Err(Error::Unsupported(_)) => ids.extend(tok.encode(body, false)?),
            Err(e) => return Err(e),
        }
    }
    Ok(())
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

    match kind {
        TemplateKind::ChatMl => {
            if is_qwen4 && !messages.iter().any(|m| m.role == "system") {
                let eff = if disable_thinking { "off" } else { "medium" };
                push_tag(tok, &mut ids, "<|im_start|>system\n")?;
                push_body(tok, &mut ids, &format!("Reasoning effort is set to {eff}."))?;
                push_tag(tok, &mut ids, "<|im_end|>\n")?;
            }
            for m in messages {
                push_tag(tok, &mut ids, &format!("<|im_start|>{}\n", m.role))?;
                if m.role == "assistant" && (is_qwen4 || !m.reasoning.is_empty()) && has_think_tok {
                    push_tag(tok, &mut ids, "<think>")?;
                    push_body(tok, &mut ids, m.reasoning.trim())?;
                    push_tag(tok, &mut ids, "</think>")?;
                    push_body(tok, &mut ids, m.content.trim())?;
                } else {
                    push_body(tok, &mut ids, &m.content)?;
                }
                push_tag(tok, &mut ids, "<|im_end|>\n")?;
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
                match m.role.as_str() {
                    "system" | "developer" => {
                        push_body(tok, &mut ids, &m.content)?;
                        push_body(tok, &mut ids, "\n")?;
                    }
                    "user" | "tool" => {
                        push_tag(tok, &mut ids, "<｜User｜>")?;
                        push_body(tok, &mut ids, &m.content)?;
                    }
                    "assistant" => {
                        push_tag(tok, &mut ids, "<｜Assistant｜>")?;
                        push_body(tok, &mut ids, &m.content)?;
                        push_tag(tok, &mut ids, "<｜end▁of▁sentence｜>")?;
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
                push_tag(tok, &mut ids, &format!("<|header_start|>{}<|header_end|>\n\n", m.role))?;
                push_body(tok, &mut ids, &m.content)?;
                push_tag(tok, &mut ids, "<|eot|>")?;
            }
            push_tag(tok, &mut ids, "<|header_start|>assistant<|header_end|>\n\n")?;
        }
        TemplateKind::Llama3 => {
            push_tag(tok, &mut ids, "<|begin_of_text|>")?;
            for m in messages {
                push_tag(tok, &mut ids, &format!("<|start_header_id|>{}<|end_header_id|>\n\n", m.role))?;
                push_body(tok, &mut ids, &m.content)?;
                push_tag(tok, &mut ids, "<|eot_id|>")?;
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
            }
            for m in messages {
                if m.role == "assistant" {
                    if !m.reasoning.is_empty() {
                        push_tag(tok, &mut ids, "<|start|>assistant to=self<|message|>")?;
                        push_body(tok, &mut ids, &m.reasoning)?;
                        push_tag(tok, &mut ids, "<|eot|>")?;
                    }
                    push_tag(tok, &mut ids, "<|start|>assistant to=user<|message|>")?;
                    push_body(tok, &mut ids, &m.content)?;
                    push_tag(tok, &mut ids, "<|eot|>")?;
                } else {
                    push_tag(tok, &mut ids, &format!("<|start|>{}<|message|>", m.role))?;
                    push_body(tok, &mut ids, &m.content)?;
                    push_tag(tok, &mut ids, "<|eot|>")?;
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
            }
            for (idx, m) in messages.iter().enumerate() {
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
                push_body(tok, &mut ids, &m.content)?;
                push_tag(tok, &mut ids, "<turn|>\n")?;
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
            }
            for (idx, m) in messages.iter().enumerate() {
                match m.role.as_str() {
                    "system" => {
                        push_tag(tok, &mut ids, "<|message_system|><|content_text|>")?;
                        if idx == 0 && !m.content.contains("Thinking effort level:") {
                            push_body(tok, &mut ids, &format!("{eff_line}\n{}", m.content))?;
                        } else {
                            push_body(tok, &mut ids, &m.content)?;
                        }
                        push_tag(tok, &mut ids, "<|end_message|>")?;
                    }
                    "assistant" => {
                        if !m.reasoning.is_empty() && tok.token_to_id("<|message_thought|>").is_some() {
                            push_tag(tok, &mut ids, "<|message_thought|><|content_text|>")?;
                            push_body(tok, &mut ids, &m.reasoning)?;
                            push_tag(tok, &mut ids, "<|end_message|>")?;
                        }
                        push_tag(tok, &mut ids, "<|message_model|><|content_text|>")?;
                        push_body(tok, &mut ids, &m.content)?;
                        push_tag(tok, &mut ids, assistant_close)?;
                    }
                    _ => {
                        push_tag(tok, &mut ids, "<|message_user|><|content_text|>")?;
                        push_body(tok, &mut ids, &m.content)?;
                        push_tag(tok, &mut ids, "<|end_message|>")?;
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
                push_body(tok, &mut ids, &format!("{}: {}\n", m.role, m.content))?;
            }
            push_body(tok, &mut ids, "assistant: ")?;
        }
    }
    if ids.is_empty() {
        return Err(Error::InvalidArgument("encoded chat prompt has 0 tokens".into()));
    }
    Ok(EncodedChat { tokens: ids, protocol })
}

/// All standard end-of-turn / EOS stop token IDs present in `tok`.
pub fn default_stop_token_ids(tok: &Tokenizer) -> Vec<u32> {
    [
        "<|im_end|>",
        "<|endoftext|>",
        "<|eot_id|>",
        "<|eot|>",
        "<|end_of_text|>",
        "<｜end▁of▁sentence｜>",
        "<|content_model_end_sampling|>",
        "<|end_message|>",
        "<turn|>",
        "<eos>",
        "<|tool_response>",
    ]
    .iter()
    .filter_map(|s| tok.token_to_id(s))
    .collect()
}

fn longest_suffix_prefix(haystack: &str, needle: &str) -> usize {
    let max_k = haystack.len().min(needle.len().saturating_sub(1));
    for k in (1..=max_k).rev() {
        if haystack.is_char_boundary(haystack.len() - k)
            && needle.is_char_boundary(k)
            && haystack[haystack.len() - k..] == needle[..k]
        {
            return k;
        }
    }
    0
}

/// Holds back partial user stop-string suffixes and triggers exact stop truncation when matched.
pub struct StopMatcher {
    stops: Vec<String>,
    emitted: usize,
}

impl StopMatcher {
    pub fn new(stops: Vec<String>) -> Self {
        let stops: Vec<String> = stops.into_iter().filter(|s| !s.is_empty()).collect();
        StopMatcher { stops, emitted: 0 }
    }

    /// Inspect monotonically growing `decoded` UTF-8 text and return `(safe_delta, hit_stop)`.
    pub fn step(&mut self, decoded: &str) -> (String, bool) {
        if decoded.len() <= self.emitted {
            return (String::new(), false);
        }
        let Some(unemitted) = decoded.get(self.emitted..) else {
            self.emitted = decoded.len();
            return (String::new(), false);
        };
        if self.stops.is_empty() {
            self.emitted = decoded.len();
            return (unemitted.to_string(), false);
        }
        let mut earliest: Option<usize> = None;
        for st in &self.stops {
            if let Some(pos) = unemitted.find(st.as_str()) {
                earliest = Some(earliest.map_or(pos, |cur| cur.min(pos)));
            }
        }
        if let Some(pos) = earliest {
            let delta = unemitted.get(..pos).unwrap_or("").to_string();
            self.emitted = decoded.len();
            return (delta, true);
        }
        let hold = self
            .stops
            .iter()
            .map(|st| longest_suffix_prefix(unemitted, st))
            .max()
            .unwrap_or(0);
        let safe_end = unemitted.len() - hold;
        let delta = unemitted.get(..safe_end).unwrap_or("").to_string();
        self.emitted += safe_end;
        (delta, false)
    }

    /// Flush any held-back partial suffix at natural EOS / length termination.
    pub fn finish(&mut self, decoded: &str) -> String {
        if decoded.len() <= self.emitted {
            return String::new();
        }
        let rest = decoded.get(self.emitted..).unwrap_or("").to_string();
        self.emitted = decoded.len();
        rest
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum ThinkPhase {
    DetectOpen,
    StripPostOpenNewline,
    InThink,
    StripPostCloseNewline,
    InContent,
}

/// Incremental `<think>...</think>` splitter emitting `(reasoning_delta, content_delta)`.
pub struct ThinkSplitter {
    enabled: bool,
    phase: ThinkPhase,
    buf: String,
}

impl ThinkSplitter {
    pub fn new(enabled: bool, prefilled_think_open: bool) -> Self {
        let phase = if !enabled {
            ThinkPhase::InContent
        } else if prefilled_think_open {
            ThinkPhase::InThink
        } else {
            ThinkPhase::DetectOpen
        };
        ThinkSplitter { enabled, phase, buf: String::new() }
    }

    pub fn push(&mut self, text: &str) -> (String, String) {
        if !self.enabled || text.is_empty() {
            return (String::new(), text.to_string());
        }
        self.buf.push_str(text);
        let mut reasoning = String::new();
        let mut content = String::new();
        loop {
            match self.phase {
                ThinkPhase::DetectOpen => {
                    let trimmed = self.buf.trim_start_matches([' ', '\n', '\r', '\t']);
                    if trimmed.is_empty() {
                        break;
                    }
                    const OPEN: &str = "<think>";
                    if let Some(after) = trimmed.strip_prefix(OPEN) {
                        self.buf = after.to_string();
                        self.phase = ThinkPhase::StripPostOpenNewline;
                    } else if OPEN.starts_with(trimmed) {
                        break;
                    } else {
                        content.push_str(&self.buf);
                        self.buf.clear();
                        self.phase = ThinkPhase::InContent;
                        break;
                    }
                }
                ThinkPhase::StripPostOpenNewline => {
                    if self.buf.is_empty() {
                        break;
                    }
                    if let Some(rest) = self.buf.strip_prefix('\n') {
                        self.buf = rest.to_string();
                    }
                    self.phase = ThinkPhase::InThink;
                }
                ThinkPhase::InThink => {
                    const CLOSE: &str = "</think>";
                    if let Some(pos) = self.buf.find(CLOSE) {
                        reasoning.push_str(self.buf.get(..pos).unwrap_or(""));
                        self.buf = self.buf.get(pos + CLOSE.len()..).unwrap_or("").to_string();
                        self.phase = ThinkPhase::StripPostCloseNewline;
                    } else {
                        let hold = longest_suffix_prefix(&self.buf, CLOSE);
                        let safe = self.buf.len() - hold;
                        if safe > 0 {
                            reasoning.push_str(self.buf.get(..safe).unwrap_or(""));
                            self.buf.drain(..safe);
                        }
                        break;
                    }
                }
                ThinkPhase::StripPostCloseNewline => {
                    if self.buf.is_empty() {
                        break;
                    }
                    let rest = self.buf.trim_start_matches('\n');
                    if rest.is_empty() && self.buf.len() <= 2 {
                        break;
                    }
                    self.buf = rest.to_string();
                    self.phase = ThinkPhase::InContent;
                }
                ThinkPhase::InContent => {
                    content.push_str(&self.buf);
                    self.buf.clear();
                    break;
                }
            }
        }
        (reasoning, content)
    }

    pub fn finish(&mut self) -> (String, String) {
        if self.buf.is_empty() {
            return (String::new(), String::new());
        }
        let rest = std::mem::take(&mut self.buf);
        match self.phase {
            ThinkPhase::InThink => (rest, String::new()),
            ThinkPhase::StripPostOpenNewline | ThinkPhase::StripPostCloseNewline => (String::new(), String::new()),
            ThinkPhase::DetectOpen | ThinkPhase::InContent => (String::new(), rest),
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum ChannelState {
    XmlOnly,
    MuseHeader,
    MuseSelf,
    MuseAwaitUserMsg,
    MuseUser,
    GemmaStart,
    GemmaThought,
    GemmaAnswer,
    InklingAwaitBlock,
    InklingThought,
    InklingAnswer,
}

/// Outcome of feeding one sampled token into [`TokenStreamDecoder`].
pub struct TokenStepOut {
    pub reasoning_delta: String,
    pub content_delta: String,
    /// `true` when an end-of-turn stop token or user stop string terminated generation.
    pub stopped: bool,
    /// `true` when `stopped` came from an EOS/turn token (so `sampled` should NOT be counted in
    /// completion tokens or fed back into `model.forward`).
    pub stopped_by_token: bool,
}

/// Token-by-token incremental stream decoder handling all 4 [`ThoughtProtocol`]s, UTF-8 boundary
/// buffering, [`ThinkSplitter`], and [`StopMatcher`].
pub struct TokenStreamDecoder {
    protocol: ThoughtProtocol,
    state: ChannelState,
    split_reasoning: bool,
    header_toks: Vec<u32>,
    reason_toks: Vec<u32>,
    reason_emitted: usize,
    gemma_stripped_header: bool,
    answer_toks: Vec<u32>,
    stop_matcher: StopMatcher,
    xml_splitter: ThinkSplitter,
}

impl TokenStreamDecoder {
    pub fn new(protocol: ThoughtProtocol, split_reasoning: bool, stop_strings: Vec<String>) -> Self {
        let (state, prefilled_open) = match protocol {
            ThoughtProtocol::XmlThink { prefilled_open } => (ChannelState::XmlOnly, prefilled_open),
            ThoughtProtocol::MuseAtem { .. } => (ChannelState::MuseHeader, false),
            ThoughtProtocol::GemmaChannel { .. } => (ChannelState::GemmaStart, false),
            ThoughtProtocol::Inkling2 { .. } => (ChannelState::InklingAwaitBlock, false),
        };
        TokenStreamDecoder {
            protocol,
            state,
            split_reasoning,
            header_toks: Vec::new(),
            reason_toks: Vec::new(),
            reason_emitted: 0,
            gemma_stripped_header: false,
            answer_toks: Vec::new(),
            stop_matcher: StopMatcher::new(stop_strings),
            xml_splitter: ThinkSplitter::new(split_reasoning && matches!(protocol, ThoughtProtocol::XmlThink { .. }), prefilled_open),
        }
    }

    fn route(&self, r: String, c: String) -> (String, String) {
        if self.split_reasoning {
            (r, c)
        } else if !r.is_empty() && !c.is_empty() {
            (String::new(), format!("{r}{c}"))
        } else if !r.is_empty() {
            (String::new(), r)
        } else {
            (String::new(), c)
        }
    }

    fn decode_new_reason(&mut self, tok: &Tokenizer, strip_gemma_prefix: bool) -> Result<String> {
        let full = tok.decode(&self.reason_toks, true)?;
        let clean = full.trim_end_matches('\u{fffd}');
        let body = if strip_gemma_prefix {
            if !self.gemma_stripped_header {
                if let Some(after) = clean.strip_prefix("thought\n").or_else(|| clean.strip_prefix("thought")) {
                    if clean.starts_with("thought\n") || !after.is_empty() {
                        self.gemma_stripped_header = true;
                        self.reason_emitted = clean.len() - after.len();
                    } else {
                        return Ok(String::new());
                    }
                } else if "thought\n".starts_with(clean) {
                    return Ok(String::new());
                } else {
                    self.gemma_stripped_header = true;
                }
            }
            clean
        } else {
            clean
        };
        if body.len() <= self.reason_emitted {
            return Ok(String::new());
        }
        let delta = body.get(self.reason_emitted..).unwrap_or("").to_string();
        self.reason_emitted = body.len();
        Ok(delta)
    }

    /// Process one newly sampled token ID.
    pub fn push_token(&mut self, tok: &Tokenizer, stop_ids: &[u32], sampled: u32) -> Result<TokenStepOut> {
        match (self.protocol, self.state) {
            (ThoughtProtocol::MuseAtem { msg_id, .. }, ChannelState::MuseHeader) => {
                if sampled == msg_id {
                    let hdr = tok.decode(&self.header_toks, true).unwrap_or_default();
                    self.header_toks.clear();
                    self.state = if hdr.contains("self") { ChannelState::MuseSelf } else { ChannelState::MuseUser };
                    return Ok(TokenStepOut { reasoning_delta: String::new(), content_delta: String::new(), stopped: false, stopped_by_token: false });
                }
                if stop_ids.contains(&sampled) {
                    return self.finish_on_eos(tok);
                }
                self.header_toks.push(sampled);
                return Ok(TokenStepOut { reasoning_delta: String::new(), content_delta: String::new(), stopped: false, stopped_by_token: false });
            }
            (ThoughtProtocol::MuseAtem { eot_id, .. }, ChannelState::MuseSelf) => {
                if sampled == eot_id {
                    // End of private `to=self` scratchpad; continue to `<|start|>assistant to=user<|message|>`.
                    self.state = ChannelState::MuseAwaitUserMsg;
                    return Ok(TokenStepOut { reasoning_delta: String::new(), content_delta: String::new(), stopped: false, stopped_by_token: false });
                }
                if stop_ids.contains(&sampled) {
                    return self.finish_on_eos(tok);
                }
                self.reason_toks.push(sampled);
                let r = self.decode_new_reason(tok, false)?;
                let (rd, cd) = self.route(r, String::new());
                return Ok(TokenStepOut { reasoning_delta: rd, content_delta: cd, stopped: false, stopped_by_token: false });
            }
            (ThoughtProtocol::MuseAtem { msg_id, eot_id }, ChannelState::MuseAwaitUserMsg) => {
                if sampled == msg_id {
                    self.state = ChannelState::MuseUser;
                } else if sampled != eot_id && stop_ids.contains(&sampled) {
                    return self.finish_on_eos(tok);
                }
                return Ok(TokenStepOut { reasoning_delta: String::new(), content_delta: String::new(), stopped: false, stopped_by_token: false });
            }
            (ThoughtProtocol::GemmaChannel { open_id, .. }, ChannelState::GemmaStart) => {
                if sampled == open_id {
                    self.state = ChannelState::GemmaThought;
                    return Ok(TokenStepOut { reasoning_delta: String::new(), content_delta: String::new(), stopped: false, stopped_by_token: false });
                }
                self.state = ChannelState::GemmaAnswer;
            }
            (ThoughtProtocol::GemmaChannel { close_id, .. }, ChannelState::GemmaThought) => {
                if sampled == close_id {
                    self.state = ChannelState::GemmaAnswer;
                    return Ok(TokenStepOut { reasoning_delta: String::new(), content_delta: String::new(), stopped: false, stopped_by_token: false });
                }
                if stop_ids.contains(&sampled) {
                    return self.finish_on_eos(tok);
                }
                self.reason_toks.push(sampled);
                let r = self.decode_new_reason(tok, true)?;
                let (rd, cd) = self.route(r, String::new());
                return Ok(TokenStepOut { reasoning_delta: rd, content_delta: cd, stopped: false, stopped_by_token: false });
            }
            (
                ThoughtProtocol::Inkling2 { thought_id, model_id, content_id, end_msg_id, end_sample_id },
                ChannelState::InklingAwaitBlock,
            ) => {
                if sampled == thought_id {
                    self.state = ChannelState::InklingThought;
                    return Ok(TokenStepOut { reasoning_delta: String::new(), content_delta: String::new(), stopped: false, stopped_by_token: false });
                }
                if sampled == model_id || content_id == Some(sampled) {
                    self.state = ChannelState::InklingAnswer;
                    return Ok(TokenStepOut { reasoning_delta: String::new(), content_delta: String::new(), stopped: false, stopped_by_token: false });
                }
                if end_sample_id == Some(sampled) || sampled == end_msg_id || stop_ids.contains(&sampled) {
                    return self.finish_on_eos(tok);
                }
                self.state = ChannelState::InklingAnswer;
            }
            (
                ThoughtProtocol::Inkling2 { content_id, end_msg_id, end_sample_id, .. },
                ChannelState::InklingThought,
            ) => {
                if content_id == Some(sampled) && self.reason_toks.is_empty() {
                    return Ok(TokenStepOut { reasoning_delta: String::new(), content_delta: String::new(), stopped: false, stopped_by_token: false });
                }
                if sampled == end_msg_id {
                    // Thought block ended; wait for `<|message_model|><|content_text|>`.
                    self.state = ChannelState::InklingAwaitBlock;
                    return Ok(TokenStepOut { reasoning_delta: String::new(), content_delta: String::new(), stopped: false, stopped_by_token: false });
                }
                if end_sample_id == Some(sampled) || stop_ids.contains(&sampled) {
                    return self.finish_on_eos(tok);
                }
                self.reason_toks.push(sampled);
                let r = self.decode_new_reason(tok, false)?;
                let (rd, cd) = self.route(r, String::new());
                return Ok(TokenStepOut { reasoning_delta: rd, content_delta: cd, stopped: false, stopped_by_token: false });
            }
            (
                ThoughtProtocol::Inkling2 { content_id, .. },
                ChannelState::InklingAnswer,
            ) if content_id == Some(sampled) && self.answer_toks.is_empty() => {
                return Ok(TokenStepOut { reasoning_delta: String::new(), content_delta: String::new(), stopped: false, stopped_by_token: false });
            }
            _ => {}
        }

        // Answer / XML stream path.
        if stop_ids.contains(&sampled) {
            return self.finish_on_eos(tok);
        }
        self.answer_toks.push(sampled);
        let decoded = tok.decode(&self.answer_toks, true)?;
        let clean = decoded.trim_end_matches('\u{fffd}');
        let (delta, hit_stop_str) = self.stop_matcher.step(clean);
        let (mut r, mut c) = self.xml_splitter.push(&delta);
        if hit_stop_str {
            let (rf, cf) = self.xml_splitter.finish();
            r.push_str(&rf);
            c.push_str(&cf);
        }
        let (rd, cd) = self.route(r, c);
        Ok(TokenStepOut {
            reasoning_delta: rd,
            content_delta: cd,
            stopped: hit_stop_str,
            stopped_by_token: false,
        })
    }

    fn finish_on_eos(&mut self, tok: &Tokenizer) -> Result<TokenStepOut> {
        let (rd, cd) = self.flush_remaining(tok, true)?;
        Ok(TokenStepOut {
            reasoning_delta: rd,
            content_delta: cd,
            stopped: true,
            stopped_by_token: true,
        })
    }

    /// Flush any buffered stop-string holdback and `<think>` tail when `max_new` is reached.
    pub fn finish_on_length(&mut self, tok: &Tokenizer) -> Result<(String, String)> {
        self.flush_remaining(tok, true)
    }

    fn flush_remaining(&mut self, tok: &Tokenizer, flush_held_stop: bool) -> Result<(String, String)> {
        let mut r = String::new();
        let mut c = String::new();
        if flush_held_stop && !self.answer_toks.is_empty() {
            let decoded = tok.decode(&self.answer_toks, true).unwrap_or_default();
            let clean = decoded.trim_end_matches('\u{fffd}');
            let tail = self.stop_matcher.finish(clean);
            if !tail.is_empty() {
                let (rt, ct) = self.xml_splitter.push(&tail);
                r.push_str(&rt);
                c.push_str(&ct);
            }
        }
        let (rf, cf) = self.xml_splitter.finish();
        r.push_str(&rf);
        c.push_str(&cf);
        Ok(self.route(r, c))
    }
}
