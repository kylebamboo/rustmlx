//! llama.cpp-compatible tokenizer utility endpoints: `POST /tokenize`, `POST /detokenize` and
//! `POST /apply-template`.

use super::chat::{ChatMessage, json_quote, parse_messages, thinking_disabled};
use super::engine::SharedScheduler;
use super::http::{HttpRequest, write_json};
use super::{parse_json_body, tools};
use crate::json::Json;
use crate::tokenizer::Tokenizer;
use std::net::TcpStream;

type ApiErr = (u16, &'static str, String);

fn bad(m: impl Into<String>) -> ApiErr {
    (400, "invalid_request_error", m.into())
}

fn opt_bool(root: &Json, key: &str, default: bool) -> Result<bool, ApiErr> {
    match root.get(key).filter(|v| !v.is_null()) {
        None => Ok(default),
        Some(v) => v.as_bool().ok_or_else(|| bad(format!("\"{key}\" must be a boolean"))),
    }
}

/// `{content, add_special = false, parse_special = true, with_pieces = false}` ->
/// `{"tokens":[ids]}` or, with pieces, `{"tokens":[{"id":..,"piece":..}]}` where `piece` is a
/// string for valid UTF-8 pieces and a byte array otherwise (llama.cpp shape).
pub(super) fn handle_tokenize(stream: &mut TcpStream, req: &HttpRequest, tok: &Tokenizer) -> Result<(), ApiErr> {
    let root = parse_json_body(req)?;
    let content = root.get("content").and_then(Json::as_str).ok_or_else(|| bad("missing string \"content\" field"))?;
    let add_special = opt_bool(&root, "add_special", false)?;
    let parse_special = opt_bool(&root, "parse_special", true)?;
    let with_pieces = opt_bool(&root, "with_pieces", false)?;
    let ids = tok.encode_with(content, add_special, parse_special).map_err(|e| bad(e.to_string()))?;
    let items: Vec<String> = ids
        .iter()
        .map(|&id| {
            if !with_pieces {
                return id.to_string();
            }
            let bytes = tok.token_piece_bytes(id, false).unwrap_or_default();
            let piece = match std::str::from_utf8(&bytes) {
                Ok(s) => json_quote(s),
                Err(_) => format!("[{}]", bytes.iter().map(u8::to_string).collect::<Vec<_>>().join(",")),
            };
            format!("{{\"id\":{id},\"piece\":{piece}}}")
        })
        .collect();
    let _ = write_json(stream, 200, &format!("{{\"tokens\":[{}]}}", items.join(",")));
    Ok(())
}

/// `{tokens:[ids]}` -> `{"content": text}` (special tokens are rendered verbatim).
pub(super) fn handle_detokenize(stream: &mut TcpStream, req: &HttpRequest, tok: &Tokenizer) -> Result<(), ApiErr> {
    let root = parse_json_body(req)?;
    let arr = root.get("tokens").and_then(Json::as_array).ok_or_else(|| bad("missing array \"tokens\" field"))?;
    let mut ids = Vec::with_capacity(arr.len());
    for v in arr {
        let id = v
            .as_u64()
            .and_then(|i| u32::try_from(i).ok())
            .filter(|&i| (i as usize) < tok.vocab_size())
            .ok_or_else(|| bad(format!("\"tokens\" entries must be token ids in 0..{}", tok.vocab_size())))?;
        ids.push(id);
    }
    let text = tok.decode(&ids, false).map_err(|e| bad(e.to_string()))?;
    let _ = write_json(stream, 200, &format!("{{\"content\":{}}}", json_quote(&text)));
    Ok(())
}

/// `{messages, tools?, chat_template_kwargs?}` -> `{"prompt": rendered}` using the same chat
/// template path as `/v1/chat/completions` (the text of the exact prompt tokens it would submit).
pub(super) fn handle_apply_template(
    stream: &mut TcpStream,
    req: &HttpRequest,
    sched: &SharedScheduler,
    tok: &Tokenizer,
) -> Result<(), ApiErr> {
    let root = parse_json_body(req)?;
    let raw_messages: Vec<ChatMessage> = parse_messages(&root).map_err(|e| bad(e.to_string()))?;
    let family = tools::ToolFamily::detect(tok, sched.is_qwen4);
    let (tool_defs, tool_choice) = tools::parse_tools_and_choice(&root).map_err(|e| bad(e.to_string()))?;
    let enc = sched
        .chat_render
        .encode_openai_request(tok, &root, &raw_messages, &tool_defs, &tool_choice, family, thinking_disabled(&root))
        .map_err(|e| bad(e.to_string()))?;
    let prompt = tok.decode(&enc.tokens, false).map_err(|e| bad(e.to_string()))?;
    let _ = write_json(stream, 200, &format!("{{\"prompt\":{}}}", json_quote(&prompt)));
    Ok(())
}
