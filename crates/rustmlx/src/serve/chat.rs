//! Multi-turn OpenAI chat template encoding, token-level & `<think>...</think>` thought-channel
//! decoding, stop-string holdback, and RFC 8259 JSON formatting for `rustmlx serve`.

use crate::json::Json;
use crate::{Error, Result};
use std::fmt::Write as _;

pub use super::stream::{
    BRACKET_CLOSE, BRACKET_OPEN, StopMatcher, ThinkSplitter, TokenStepOut, TokenStreamDecoder, default_stop_token_ids,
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

/// Images found in a request's content parts: each image part is replaced in the message text by
/// `marker` (the projector's image placeholder text) and its file bytes are collected in order.
pub struct MediaParts {
    pub marker: String,
    pub files: Vec<Vec<u8>>,
}

impl MediaParts {
    /// Decode an image reference and keep its bytes (at most `MAX_IMAGES_PER_REQUEST` per request).
    pub fn push_url(&mut self, url: &str) -> Result<()> {
        if self.files.len() >= super::media::MAX_IMAGES_PER_REQUEST {
            return Err(Error::InvalidArgument(format!("more than {} images in one request", super::media::MAX_IMAGES_PER_REQUEST)));
        }
        self.files.push(super::media::image_bytes_from_url(url)?);
        Ok(())
    }
}

fn extract_content_val(v: Option<&Json>, media: Option<&mut MediaParts>) -> Result<(String, Option<usize>)> {
    match v {
        None | Some(Json::Null) => Ok((String::new(), None)),
        Some(Json::String(s)) => Ok((s.clone(), None)),
        Some(Json::Array(parts)) => {
            let is_image = |p: &Json| matches!(p.get("type").and_then(Json::as_str), Some("image_url" | "input_image"));
            if parts.iter().any(is_image) {
                return media_content(parts, media);
            }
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

/// A content array with images, flattened as the reference server does: text parts joined by
/// `\n` except next to an image, each image part replaced by the marker.
fn media_content(parts: &[Json], media: Option<&mut MediaParts>) -> Result<(String, Option<usize>)> {
    let media = media.ok_or_else(|| Error::Unsupported(crate::vision::media::NO_PROJECTOR.into()))?;
    let mut out = String::new();
    let mut cache_at = None;
    let mut last_was_media = false;
    for p in parts {
        let ty = p.get("type").and_then(Json::as_str).unwrap_or("text");
        match ty {
            "text" | "input_text" | "output_text" => {
                if !last_was_media && !out.is_empty() {
                    out.push('\n');
                }
                out.push_str(p.get("text").and_then(Json::as_str).unwrap_or(""));
                last_was_media = false;
            }
            "image_url" | "input_image" => {
                let url = match p.get("image_url") {
                    Some(Json::String(u)) => u.as_str(),
                    Some(o) => o.get("url").and_then(Json::as_str).unwrap_or(""),
                    None => "",
                };
                media.push_url(url)?;
                out.push_str(&media.marker);
                last_was_media = true;
            }
            other => return Err(Error::Unsupported(format!("unsupported content part type {other:?}"))),
        }
        if has_cache_control(p) {
            cache_at = Some(out.len());
        }
    }
    Ok((out, cache_at))
}

/// Parse OpenAI `messages` array from a `/v1/chat/completions` JSON body (image parts are refused).
pub fn parse_messages(root: &Json) -> Result<Vec<ChatMessage>> {
    parse_messages_media(root, None)
}

/// [`parse_messages`], collecting image parts into `media` (when a vision projector is loaded).
pub fn parse_messages_media(root: &Json, mut media: Option<&mut MediaParts>) -> Result<Vec<ChatMessage>> {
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
        let (mut content, part_cache) = extract_content_val(item.get("content"), media.as_deref_mut())?;
        // Ollama `"images": [base64, ...]`: each image goes before the message text
        if let Some(imgs) = item.get("images").and_then(Json::as_array).filter(|a| !a.is_empty()) {
            let m = media.as_deref_mut().ok_or_else(|| Error::Unsupported(crate::vision::media::NO_PROJECTOR.into()))?;
            let mut prefix = String::new();
            for im in imgs {
                m.push_url(im.as_str().unwrap_or(""))?;
                prefix.push_str(&m.marker);
            }
            content = prefix + &content;
        }
        let (reasoning, _) = extract_content_val(item.get("reasoning_content").or_else(|| item.get("reasoning")), None)?;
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
    if root
        .get("chat_template_kwargs")
        .and_then(|k| k.get("reasoning_strength"))
        .and_then(Json::as_str)
        .is_some_and(|s| s.eq_ignore_ascii_case("off") || s.eq_ignore_ascii_case("none"))
    {
        return true;
    }
    matches!(
        root.get("reasoning_effort").and_then(Json::as_str),
        Some(s) if s.eq_ignore_ascii_case("off") || s.eq_ignore_ascii_case("none")
    )
}


/// Model-family thought-channel framing active on a generation job.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ThoughtProtocol {
    /// Standard text or `<think>...</think>` XML tags (Qwen3/3.5/4, DeepSeek-R1, Llama, etc.).
    XmlThink { prefilled_open: bool },
    /// Mistral `[THINK]...[/THINK]` special-token tags (Ministral 3 Reasoning, Magistral, Small 4),
    /// chosen only when the chat template uses them: the same flow as `XmlThink` with other tags.
    BracketThink { prefilled_open: bool },
    /// Muse-Glimmer ATEM: ` to=self<|message|>{thought}<|eom|><|start|>assistant to=user<|message|>{answer}<|eot|>`
    /// (also accepts `<|eot|>` closing `to=self` for older checkpoints).
    MuseAtem { msg_id: u32, eot_id: u32, eom_id: Option<u32> },
    /// gpt-oss Harmony messages: `<|channel|>analysis<|message|>{thought}<|end|><|start|>assistant<|channel|>final<|message|>{answer}`
    /// (`<|return|>` ends the answer, `<|call|>` a tool call: `<|channel|>commentary to=functions.f <|constrain|>json<|message|>{args}`).
    ///
    /// `drop_reasoning`: the request switched thinking off; gpt-oss still writes an `analysis` message, which is not shown.
    Harmony { start_id: u32, channel_id: u32, message_id: u32, end_id: u32, constrain_id: u32, drop_reasoning: bool },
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
    /// Tool calls of earlier assistant turns in the request (Kimi numbers its call ids over them).
    pub history_calls: usize,
}

/// Tool calls the request's history already holds: the OpenAI / Ollama `tool_calls` arrays of assistant messages
/// and the Anthropic `tool_use` blocks of the `messages` array, in any message's role (as
/// `parse_anthropic_messages` numbers them: the two counts agree, `history_calls_are_the_calls_the_prompt_numbers`).
pub fn history_call_count(root: &Json) -> usize {
    let Some(msgs) = root.get("messages").and_then(Json::as_array) else { return 0 };
    let calls = |m: &Json| {
        if m.get("role").and_then(Json::as_str) != Some("assistant") {
            return 0;
        }
        m.get("tool_calls").and_then(Json::as_array).map_or(0, <[Json]>::len)
    };
    let uses = |m: &Json| {
        let blocks = m.get("content").and_then(Json::as_array).unwrap_or(&[]);
        blocks.iter().filter(|b| b.get("type").and_then(Json::as_str) == Some("tool_use")).count()
    };
    msgs.iter().map(|m| calls(m) + uses(m)).sum()
}

mod canonicalize;
mod harmony_effort;
mod mistral_effort;
mod muse_effort;
mod nemotron_effort;
pub mod render;
pub mod template;
pub use render::{ChatRenderConfig, bracket_think_protocol, encode_cli_chat_prompt, harmony_protocol};
pub use template::{encode_chat_messages, encode_chat_messages_with};
