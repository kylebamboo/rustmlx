//! Anthropic `messages` history into the chat messages the prompt renderers take: text, thinking, images, `tool_use`
//! blocks (rendered in the tool family's syntax, one section per message) and `tool_result` blocks.

use crate::serve::chat::ChatMessage;
use crate::serve::tools::{ToolFamily, serialize_json};
use crate::json::Json;

/// Parsed history: the messages, their per-message extras for `apply_tools_to_messages`, whether thinking is off,
/// and the tool calls the history holds (every `tool_use` block, numbered as the prompt renders them: the base of
/// Kimi's ids for the calls of the new turn).
pub(super) type ParsedMessages = (Vec<ChatMessage>, Vec<Json>, bool, usize);

pub(super) fn parse_anthropic_messages(
    root: &Json,
    family: ToolFamily,
    mut media: Option<&mut crate::serve::chat::MediaParts>,
) -> std::result::Result<ParsedMessages, (u16, &'static str, String)> {
    let bad = |m: String| (400u16, "invalid_request_error", m);
    let mut out = Vec::new();
    // per-message extras for `apply_tools_to_messages`: a tool result's function name and (Kimi) the id its
    // call got in the prompt; Kimi numbers its call ids over the whole conversation
    let mut extras: Vec<(usize, Json)> = Vec::new();
    let mut calls_so_far = 0usize;
    let mut use_ids: Vec<(String, String, String)> = Vec::new();
    // calls without an `id` (name, Kimi id), answered by the next results that name no known call
    let mut anon_uses: std::collections::VecDeque<(String, String)> = std::collections::VecDeque::new();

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
                let mut tool_results: Vec<(String, Json)> = Vec::new();
                // the message's `tool_use` blocks, rendered together as one section at the first one's position (as the
                // OpenAI path renders a message's `tool_calls`); text after the first block follows the section
                let mut msg_calls: Vec<(String, String)> = Vec::new();
                let mut call_at: Option<usize> = None;
                // with images, blocks are joined as the reference flattens OpenAI parts
                let has_image = blocks.iter().any(|b| b.get("type").and_then(Json::as_str) == Some("image"));
                let mut last_was_media = false;
                // image sources in rendering order: tool results come out before the message text
                let (mut tool_srcs, mut msg_srcs): (Vec<String>, Vec<String>) = (Vec::new(), Vec::new());
                let marker = media.as_deref().map(|m| m.marker.clone());
                let image_src = |b: &Json| -> std::result::Result<String, (u16, &'static str, String)> {
                    marker.as_ref().ok_or_else(|| bad(crate::vision::media::NO_PROJECTOR.into()))?;
                    let src = b.get("source");
                    match src.and_then(|s| s.get("type")).and_then(Json::as_str) {
                        Some("base64") => Ok(src.and_then(|s| s.get("data")).and_then(Json::as_str).unwrap_or("").to_string()),
                        Some("url") => Ok(src.and_then(|s| s.get("url")).and_then(Json::as_str).unwrap_or("").to_string()),
                        _ => Err(bad("image block needs a \"source\" of type \"base64\"".into())),
                    }
                };

                for b in blocks {
                    let bty = b.get("type").and_then(Json::as_str).unwrap_or("text");
                    match bty {
                        "image" => {
                            msg_srcs.push(image_src(b)?);
                            text.push_str(marker.as_deref().unwrap_or(""));
                            last_was_media = true;
                        }
                        "text" => {
                            if has_image && !last_was_media && !text.is_empty() {
                                text.push('\n');
                            }
                            last_was_media = false;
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
                            let kimi_id = format!("functions.{name}:{}", calls_so_far + msg_calls.len());
                            match b.get("id").and_then(Json::as_str) {
                                Some(id) => use_ids.push((id.to_string(), name.to_string(), kimi_id)),
                                // no id: its result pairs with it by position
                                None => anon_uses.push_back((name.to_string(), kimi_id)),
                            }
                            call_at.get_or_insert(text.len());
                            msg_calls.push((name.to_string(), input_json));
                        }
                        "tool_result" => {
                            let res_txt = match b.get("content") {
                                Some(Json::String(s)) => s.clone(),
                                Some(Json::Array(sub)) => {
                                    let mut acc = String::new();
                                    for sp in sub {
                                        if sp.get("type").and_then(Json::as_str) == Some("image") {
                                            tool_srcs.push(image_src(sp)?);
                                            acc.push_str(marker.as_deref().unwrap_or(""));
                                        } else if let Some(t) = sp.get("text").and_then(Json::as_str) {
                                            acc.push_str(t);
                                        }
                                    }
                                    acc
                                }
                                Some(other) => serialize_json(other),
                                None => String::new(),
                            };
                            let by_id = b.get("tool_use_id").and_then(Json::as_str).and_then(|id| use_ids.iter().find(|u| u.0 == id)).map(|u| (u.1.clone(), u.2.clone()));
                            let used = by_id.or_else(|| anon_uses.pop_front());
                            let mut extra = Vec::new();
                            if let Some((name, kimi_id)) = used {
                                extra.push(("name".to_string(), Json::String(name)));
                                if family == ToolFamily::Kimi {
                                    extra.push(("tool_call_id".to_string(), Json::String(kimi_id)));
                                }
                            }
                            tool_results.push((res_txt, Json::Object(extra)));
                        }
                        other => {
                            return Err(bad(format!(
                                "unsupported Anthropic content block type {other:?}"
                            )));
                        }
                    }
                }

                if let Some(at) = call_at {
                    let section = crate::serve::tools::format::render_calls_from(family, &msg_calls, calls_so_far);
                    calls_so_far += msg_calls.len();
                    let post = text.split_off(at);
                    let lead = if text.is_empty() || text.ends_with('\n') { "" } else { "\n" };
                    let tail = if post.is_empty() || post.starts_with('\n') { "" } else { "\n" };
                    let inserted = lead.len() + section.len() + tail.len();
                    text.push_str(lead);
                    text.push_str(&section);
                    text.push_str(tail);
                    text.push_str(&post);
                    // a cache breakpoint after the first call stays after the text it followed
                    cache_at = cache_at.map(|c| if c > at { c + inserted } else { c });
                }
                if let Some(m) = media.as_deref_mut() {
                    for src in tool_srcs.iter().chain(&msg_srcs) {
                        m.push_url(src).map_err(|e| bad(e.to_string()))?;
                    }
                }
                for (tr, extra) in tool_results {
                    extras.push((out.len(), extra));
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
        _ => crate::serve::chat::thinking_disabled(root),
    };
    let mut raw = vec![Json::Null; out.len()];
    for (i, extra) in extras {
        raw[i] = extra;
    }
    Ok((out, raw, disable_thinking, calls_so_far))
}

