//! OpenAI-compatible `POST /v1/embeddings` (`/embeddings`) and Cohere/Jina/llama-server-compatible
//! `POST /v1/rerank` (`/rerank`) HTTP handlers and GPU scheduler jobs.
//!
//! Specification: `docs/FP_CONTRACT_EMBED_RERANK.md`.

use super::chat::json_quote;
use super::engine::SharedScheduler;
use super::http::{HttpRequest, write_json};
use super::parse_json_body;
use crate::embed::{EmbedOptions, EmbedPooling, encode_f32_le_base64};
use crate::json::Json;
use crate::tokenizer::Tokenizer;
use std::fmt::Write as _;
use std::net::TcpStream;
use std::sync::{Arc, mpsc};

/// Wire format for OpenAI `/v1/embeddings`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum EmbedEncodingFormat {
    #[default]
    Float,
    Base64,
}

pub type EmbedReply = std::result::Result<Vec<Vec<f32>>, (u16, String)>;
pub type RerankReply = std::result::Result<(Vec<(usize, f32)>, usize), (u16, String)>;

/// Embedding batch job queued onto the GPU owner thread.
pub struct EmbedJob {
    pub req_id: u64,
    pub inputs: Vec<Vec<u32>>,
    pub opts: EmbedOptions,
    pub tx: mpsc::Sender<EmbedReply>,
}

/// Rerank batch job queued onto the GPU owner thread.
pub struct RerankJob {
    pub req_id: u64,
    pub query: String,
    pub documents: Vec<String>,
    pub instruction: Option<String>,
    pub top_n: Option<usize>,
    pub tx: mpsc::Sender<RerankReply>,
}

fn parse_token_array(arr: &[Json], vocab_limit: usize) -> std::result::Result<Vec<u32>, String> {
    if arr.is_empty() {
        return Err("token array input must not be empty".into());
    }
    let mut ids = Vec::with_capacity(arr.len());
    for (i, item) in arr.iter().enumerate() {
        let Some(u) = item.as_u64() else {
            return Err(format!("token array element [{i}] must be a non-negative integer"));
        };
        let id = u32::try_from(u).map_err(|_| format!("token ID {u} overflows u32"))?;
        if (id as usize) >= vocab_limit {
            return Err(format!("token ID {id} out of vocabulary range 0..{vocab_limit}"));
        }
        ids.push(id);
    }
    Ok(ids)
}

fn parse_embed_inputs(
    val: Option<&Json>,
    tok: &Tokenizer,
    ctx_size: usize,
    add_special: bool,
) -> std::result::Result<Vec<Vec<u32>>, (u16, &'static str, String)> {
    let bad = |m: String| (400u16, "invalid_request_error", m);
    let Some(v) = val.filter(|x| !x.is_null()) else {
        return Err(bad("missing \"input\" field".into()));
    };
    let vocab = tok.vocab_size().max(1);
    let encode_str = |s: &str| -> std::result::Result<Vec<u32>, (u16, &'static str, String)> {
        let ids = tok.encode(s, add_special).map_err(|e| bad(e.to_string()))?;
        if ids.is_empty() {
            return Err(bad("embedding \"input\" string encoded to 0 tokens".into()));
        }
        if ids.len() > ctx_size {
            return Err((
                400,
                "context_length_exceeded",
                format!("embedding input ({} tokens) exceeds server ctx_size ({ctx_size})", ids.len()),
            ));
        }
        Ok(ids)
    };
    match v {
        Json::String(s) => Ok(vec![encode_str(s)?]),
        Json::Array(items) => {
            if items.is_empty() {
                return Err(bad("\"input\" array must not be empty".into()));
            }
            if items.first().is_some_and(|x| x.as_u64().is_some()) {
                let ids = parse_token_array(items, vocab).map_err(bad)?;
                if ids.len() > ctx_size {
                    return Err((
                        400,
                        "context_length_exceeded",
                        format!("embedding input ({} tokens) exceeds server ctx_size ({ctx_size})", ids.len()),
                    ));
                }
                return Ok(vec![ids]);
            }
            let mut batch = Vec::with_capacity(items.len());
            for (idx, item) in items.iter().enumerate() {
                match item {
                    Json::String(s) => batch.push(encode_str(s)?),
                    Json::Array(sub) => {
                        let ids = parse_token_array(sub, vocab)
                            .map_err(|e| bad(format!("input[{idx}]: {e}")))?;
                        if ids.len() > ctx_size {
                            return Err((
                                400,
                                "context_length_exceeded",
                                format!("input[{idx}] ({} tokens) exceeds server ctx_size ({ctx_size})", ids.len()),
                            ));
                        }
                        batch.push(ids);
                    }
                    _ => {
                        return Err(bad(format!(
                            "input[{idx}] must be a string or array of token IDs"
                        )));
                    }
                }
            }
            Ok(batch)
        }
        _ => Err(bad(
            "\"input\" must be a string, array of strings, or array of token IDs".into(),
        )),
    }
}

/// Handle `POST /v1/embeddings` and `POST /embeddings`.
pub fn handle_embeddings(
    stream: &mut TcpStream,
    req: &HttpRequest,
    sched: &Arc<SharedScheduler>,
    tok: &Tokenizer,
) -> std::result::Result<(), (u16, &'static str, String)> {
    let bad = |m: String| (400u16, "invalid_request_error", m);
    let root = parse_json_body(req)?;
    let add_special = root.get("add_special").and_then(Json::as_bool).unwrap_or(true);
    let input_val = root.get("input").or_else(|| root.get("content"));
    let inputs = parse_embed_inputs(input_val, tok, sched.ctx_size, add_special)?;

    let encoding_format = match root.get("encoding_format").filter(|v| !v.is_null()) {
        None => EmbedEncodingFormat::Float,
        Some(v) => match v.as_str() {
            Some("float") => EmbedEncodingFormat::Float,
            Some("base64") => EmbedEncodingFormat::Base64,
            Some(other) => {
                return Err(bad(format!(
                    "unsupported \"encoding_format\" {other:?} (expected \"float\" or \"base64\")"
                )));
            }
            None => return Err(bad("\"encoding_format\" must be a string".into())),
        },
    };

    let pooling = match root.get("pooling_type").or_else(|| root.get("pooling")).filter(|v| !v.is_null()) {
        None => EmbedPooling::Last,
        Some(v) => {
            let s = v.as_str().ok_or_else(|| bad("\"pooling_type\" must be a string".into()))?;
            EmbedPooling::parse(s).map_err(|e| bad(e.to_string()))?
        }
    };

    let dimensions = match root.get("dimensions").filter(|v| !v.is_null()) {
        None => None,
        Some(v) => {
            let u = v.as_u64().ok_or_else(|| bad("\"dimensions\" must be a positive integer".into()))?;
            let d = usize::try_from(u).map_err(|_| bad("\"dimensions\" integer overflow".into()))?;
            if d == 0 {
                return Err(bad("\"dimensions\" must be >= 1".into()));
            }
            Some(d)
        }
    };

    let normalize = match root.get("normalize").filter(|v| !v.is_null()) {
        None => true,
        Some(v) => v.as_bool().ok_or_else(|| bad("\"normalize\" must be a boolean".into()))?,
    };

    let prompt_tokens: usize = inputs.iter().map(Vec::len).sum();
    let req_id = sched.alloc_req_id();
    let (tx, rx) = mpsc::channel();
    sched
        .enqueue_embed(EmbedJob {
            req_id,
            inputs,
            opts: EmbedOptions { pooling, dimensions, normalize },
            tx,
        })
        .map_err(|e| (503, "server_error", e.to_string()))?;

    let vectors = match rx.recv() {
        Ok(Ok(v)) => v,
        Ok(Err((code, msg))) => {
            let kind = if code == 400 { "invalid_request_error" } else { "server_error" };
            return Err((code, kind, msg));
        }
        Err(_) => return Err((500, "server_error", "scheduler channel closed unexpectedly".into())),
    };

    let mut data_items = Vec::with_capacity(vectors.len());
    for (idx, vec) in vectors.iter().enumerate() {
        let emb_repr = match encoding_format {
            EmbedEncodingFormat::Float => {
                let mut buf = String::with_capacity(vec.len() * 12 + 2);
                buf.push('[');
                for (j, &val) in vec.iter().enumerate() {
                    if j > 0 {
                        buf.push(',');
                    }
                    let _ = write!(buf, "{val}");
                }
                buf.push(']');
                buf
            }
            EmbedEncodingFormat::Base64 => json_quote(&encode_f32_le_base64(vec)),
        };
        data_items.push(format!(
            "{{\"object\":\"embedding\",\"index\":{idx},\"embedding\":{emb_repr}}}"
        ));
    }
    let model_q = json_quote(&sched.alias);
    let body = format!(
        "{{\"object\":\"list\",\"data\":[{}],\"model\":{model_q},\"usage\":{{\"prompt_tokens\":{prompt_tokens},\"total_tokens\":{prompt_tokens}}}}}",
        data_items.join(",")
    );
    let _ = write_json(stream, 200, &body);
    Ok(())
}

/// Handle `POST /v1/rerank` and `POST /rerank` (Cohere / Jina / `llama-server` schema).
pub fn handle_rerank(
    stream: &mut TcpStream,
    req: &HttpRequest,
    sched: &Arc<SharedScheduler>,
    tok: &Tokenizer,
) -> std::result::Result<(), (u16, &'static str, String)> {
    let bad = |m: String| (400u16, "invalid_request_error", m);
    let root = parse_json_body(req)?;
    let Some(query) = root.get("query").and_then(Json::as_str) else {
        return Err(bad("missing string \"query\" field".into()));
    };
    let Some(doc_arr) = root.get("documents").and_then(Json::as_array) else {
        return Err(bad("missing array \"documents\" field".into()));
    };
    if doc_arr.is_empty() {
        return Err(bad("\"documents\" array must not be empty".into()));
    }
    let mut documents = Vec::with_capacity(doc_arr.len());
    for (i, item) in doc_arr.iter().enumerate() {
        match item {
            Json::String(s) => documents.push(s.clone()),
            Json::Object(_) => {
                let Some(t) = item.get("text").and_then(Json::as_str) else {
                    return Err(bad(format!("documents[{i}] object missing string \"text\" field")));
                };
                documents.push(t.to_string());
            }
            _ => return Err(bad(format!("documents[{i}] must be a string or {{\"text\": ...}} object"))),
        }
    }

    let top_n = match root.get("top_n").or_else(|| root.get("top_k")).filter(|v| !v.is_null()) {
        None => None,
        Some(v) => {
            let u = v.as_u64().ok_or_else(|| bad("\"top_n\" must be a positive integer".into()))?;
            let n = usize::try_from(u).map_err(|_| bad("\"top_n\" integer overflow".into()))?;
            if n == 0 {
                return Err(bad("\"top_n\" must be >= 1".into()));
            }
            Some(n)
        }
    };
    let return_documents = root
        .get("return_documents")
        .and_then(Json::as_bool)
        .unwrap_or(false);
    let instruction = match root.get("instruction").filter(|v| !v.is_null()) {
        None => None,
        Some(v) => Some(
            v.as_str()
                .ok_or_else(|| bad("\"instruction\" must be a string".into()))?
                .to_string(),
        ),
    };

    let (pfx, sufs) = crate::embed::encode_rerank_prompts(
        tok,
        query,
        &documents,
        instruction.as_deref(),
    )
    .map_err(|e| bad(e.to_string()))?;
    for (di, suf) in sufs.iter().enumerate() {
        let need = pfx.len().saturating_add(suf.len());
        if need > sched.ctx_size {
            return Err(bad(format!(
                "context_length_exceeded: rerank document[{di}] requires {need} tokens, exceeding server --ctx-size ({})",
                sched.ctx_size
            )));
        }
    }

    let docs_copy = if return_documents {
        Some(documents.clone())
    } else {
        None
    };

    let req_id = sched.alloc_req_id();
    let (tx, rx) = mpsc::channel();
    sched
        .enqueue_rerank(RerankJob {
            req_id,
            query: query.to_string(),
            documents,
            instruction,
            top_n,
            tx,
        })
        .map_err(|e| (503, "server_error", e.to_string()))?;

    let (ranked, total_tokens) = match rx.recv() {
        Ok(Ok(res)) => res,
        Ok(Err((code, msg))) => {
            let kind = if code == 400 { "invalid_request_error" } else { "server_error" };
            return Err((code, kind, msg));
        }
        Err(_) => return Err((500, "server_error", "scheduler channel closed unexpectedly".into())),
    };

    let mut results_json = Vec::with_capacity(ranked.len());
    for (idx, score) in ranked {
        let doc_field = match &docs_copy {
            Some(ds) => format!(",\"document\":{{\"text\":{}}}", json_quote(&ds[idx])),
            None => String::new(),
        };
        results_json.push(format!(
            "{{\"index\":{idx},\"relevance_score\":{score}{doc_field}}}"
        ));
    }
    let model_q = json_quote(&sched.alias);
    let id_q = json_quote(&format!("rerank-rx-{req_id}"));
    let body = format!(
        "{{\"id\":{id_q},\"model\":{model_q},\"results\":[{}],\"usage\":{{\"prompt_tokens\":{total_tokens},\"total_tokens\":{total_tokens}}}}}",
        results_json.join(",")
    );
    let _ = write_json(stream, 200, &body);
    Ok(())
}
