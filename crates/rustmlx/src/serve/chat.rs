//! Multi-turn OpenAI chat template encoding, token-level & `<think>...</think>` thought-channel
//! decoding, stop-string holdback, and RFC 8259 JSON formatting for `rustmlx serve`.

use crate::json::Json;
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
    /// Muse-Glimmer ATEM: ` to=self<|message|>{thought}<|eom|><|start|>assistant to=user<|message|>{answer}<|eot|>`
    /// (also accepts `<|eot|>` closing `to=self` for older checkpoints).
    MuseAtem { msg_id: u32, eot_id: u32, eom_id: Option<u32> },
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


mod canonicalize;
pub mod render;
pub mod template;
pub use render::{ChatRenderConfig, encode_cli_chat_prompt};
pub use template::encode_chat_messages;
