//! C ABI entry points for `Tokenizer`, `LlamaModel` (+ `KvCache`), and `BertModel`.

use super::{
    FfiError, arrays, bert_models, ffi_guard, kv_caches, llama_models, parse_device, read_cstr,
    read_slice, tokenizers, write_out,
};
use rustmlx::bert::{BertModel, Pooling};
use rustmlx::gguf::Gguf;
use rustmlx::json;
use rustmlx::nn::LlamaModel;
use rustmlx::tokenizer::Tokenizer;
use rustmlx::Device;
use std::ffi::c_char;
use std::sync::{Arc, Mutex};

fn parse_pooling(code: i32) -> std::result::Result<Option<Pooling>, FfiError> {
    match code {
        -1 => Ok(None),
        0 => Ok(Some(Pooling::None)),
        1 => Ok(Some(Pooling::Mean)),
        2 => Ok(Some(Pooling::Cls)),
        3 => Ok(Some(Pooling::Last)),
        other => Err(FfiError::InvalidArg(format!(
            "invalid rx_pooling_t {other} (expected -1=default, 0=none, 1=mean, 2=cls, 3=last)"
        ))),
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rx_tokenizer_from_file(path: *const c_char, out_handle: *mut u64) -> i32 {
    ffi_guard(|| {
        if out_handle.is_null() {
            return Err(FfiError::InvalidArg("out_handle is null".into()));
        }
        // SAFETY: `read_cstr` validates `path` for non-null and UTF-8.
        let p = unsafe { read_cstr(path, "path")? };
        let tok = Tokenizer::from_file(p)?;
        // SAFETY: `out_handle` verified non-null above.
        unsafe { write_out(out_handle, tokenizers().insert(Arc::new(tok)), "out_handle") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rx_tokenizer_from_json(
    json_utf8: *const c_char,
    json_len: usize,
    out_handle: *mut u64,
) -> i32 {
    ffi_guard(|| {
        if out_handle.is_null() {
            return Err(FfiError::InvalidArg("out_handle is null".into()));
        }
        // SAFETY: `read_slice` validates `json_utf8` for non-null when `json_len > 0`.
        let bytes = unsafe { read_slice(json_utf8.cast::<u8>(), json_len, "json_utf8")? };
        let j = json::parse_bytes(bytes).map_err(rustmlx::Error::from)?;
        let tok = Tokenizer::from_json(&j)?;
        // SAFETY: `out_handle` verified non-null above.
        unsafe { write_out(out_handle, tokenizers().insert(Arc::new(tok)), "out_handle") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rx_tokenizer_from_gguf(path: *const c_char, out_handle: *mut u64) -> i32 {
    ffi_guard(|| {
        if out_handle.is_null() {
            return Err(FfiError::InvalidArg("out_handle is null".into()));
        }
        // SAFETY: `read_cstr` validates `path` for non-null and UTF-8.
        let p = unsafe { read_cstr(path, "path")? };
        let g = Gguf::open(p, Device::Cpu)?;
        let tok = Tokenizer::from_gguf(&g)?;
        // SAFETY: `out_handle` verified non-null above.
        unsafe { write_out(out_handle, tokenizers().insert(Arc::new(tok)), "out_handle") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rx_tokenizer_vocab_size(handle: u64, out_vocab_size: *mut usize) -> i32 {
    ffi_guard(|| {
        let tok = tokenizers().get_cloned(handle)?;
        // SAFETY: `write_out` checks `out_vocab_size` for null.
        unsafe { write_out(out_vocab_size, tok.vocab_size(), "out_vocab_size") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rx_tokenizer_encode(
    handle: u64,
    text_utf8: *const c_char,
    text_len: usize,
    add_special_tokens: bool,
    out_ids: *mut u32,
    capacity: usize,
    out_len: *mut usize,
) -> i32 {
    ffi_guard(|| {
        if out_len.is_null() {
            return Err(FfiError::InvalidArg("out_len is null".into()));
        }
        let tok = tokenizers().get_cloned(handle)?;
        // SAFETY: `read_slice` validates `text_utf8` for non-null when `text_len > 0`.
        let bytes = unsafe { read_slice(text_utf8.cast::<u8>(), text_len, "text_utf8")? };
        let text = std::str::from_utf8(bytes)
            .map_err(|e| FfiError::InvalidArg(format!("text_utf8 is not valid UTF-8: {e}")))?;
        let ids = tok.encode(text, add_special_tokens)?;
        // SAFETY: `out_len` verified non-null above; written even on size-probe (`out_ids == null`).
        unsafe { write_out(out_len, ids.len(), "out_len")? };
        if out_ids.is_null() && capacity == 0 {
            return Ok(()); // size-query call
        }
        if capacity < ids.len() {
            return Err(FfiError::InvalidArg(format!(
                "out_ids capacity {capacity} < encoded token count {}",
                ids.len()
            )));
        }
        if !ids.is_empty() {
            if out_ids.is_null() {
                return Err(FfiError::InvalidArg("out_ids is null with non-zero capacity".into()));
            }
            // SAFETY: `out_ids` is non-null and `capacity >= ids.len()`.
            let dst = unsafe { std::slice::from_raw_parts_mut(out_ids, ids.len()) };
            dst.copy_from_slice(&ids);
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rx_tokenizer_decode(
    handle: u64,
    ids: *const u32,
    ids_len: usize,
    skip_special_tokens: bool,
    out_utf8: *mut c_char,
    capacity: usize,
    out_len: *mut usize,
) -> i32 {
    ffi_guard(|| {
        if out_len.is_null() {
            return Err(FfiError::InvalidArg("out_len is null".into()));
        }
        let tok = tokenizers().get_cloned(handle)?;
        // SAFETY: `read_slice` validates `ids` for non-null when `ids_len > 0`.
        let id_slice = unsafe { read_slice(ids, ids_len, "ids")? };
        let decoded = tok.decode(id_slice, skip_special_tokens)?;
        let bytes = decoded.as_bytes();
        // SAFETY: `out_len` verified non-null above.
        unsafe { write_out(out_len, bytes.len(), "out_len")? };
        if out_utf8.is_null() && capacity == 0 {
            return Ok(()); // size-query call
        }
        if capacity < bytes.len() {
            return Err(FfiError::InvalidArg(format!(
                "out_utf8 capacity {capacity} < decoded byte length {}",
                bytes.len()
            )));
        }
        if !bytes.is_empty() {
            if out_utf8.is_null() {
                return Err(FfiError::InvalidArg("out_utf8 is null with non-zero capacity".into()));
            }
            // SAFETY: `out_utf8` is non-null and `capacity >= bytes.len()`.
            let dst = unsafe { std::slice::from_raw_parts_mut(out_utf8.cast::<u8>(), bytes.len()) };
            dst.copy_from_slice(bytes);
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn rx_tokenizer_free(handle: u64) -> i32 {
    ffi_guard(|| {
        let _ = tokenizers().remove(handle)?;
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rx_model_load_safetensors(
    dir_path: *const c_char,
    device: i32,
    out_handle: *mut u64,
) -> i32 {
    ffi_guard(|| {
        if out_handle.is_null() {
            return Err(FfiError::InvalidArg("out_handle is null".into()));
        }
        let dev = parse_device(device)?;
        // SAFETY: `read_cstr` validates `dir_path` for non-null and UTF-8.
        let dir = unsafe { read_cstr(dir_path, "dir_path")? };
        let m = LlamaModel::load(dir, dev)?;
        // SAFETY: `out_handle` verified non-null above.
        unsafe { write_out(out_handle, llama_models().insert(Arc::new(m)), "out_handle") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rx_model_load_gguf(
    gguf_path: *const c_char,
    device: i32,
    out_handle: *mut u64,
) -> i32 {
    ffi_guard(|| {
        if out_handle.is_null() {
            return Err(FfiError::InvalidArg("out_handle is null".into()));
        }
        let dev = parse_device(device)?;
        // SAFETY: `read_cstr` validates `gguf_path` for non-null and UTF-8.
        let path = unsafe { read_cstr(gguf_path, "gguf_path")? };
        let g = Gguf::open(path, dev)?;
        let m = g.load_model()?;
        // SAFETY: `out_handle` verified non-null above.
        unsafe { write_out(out_handle, llama_models().insert(Arc::new(m)), "out_handle") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rx_model_vocab_size(handle: u64, out_vocab_size: *mut usize) -> i32 {
    ffi_guard(|| {
        let m = llama_models().get_cloned(handle)?;
        // SAFETY: `write_out` checks `out_vocab_size` for null.
        unsafe { write_out(out_vocab_size, m.config.vocab_size, "out_vocab_size") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rx_model_hidden_size(handle: u64, out_hidden_size: *mut usize) -> i32 {
    ffi_guard(|| {
        let m = llama_models().get_cloned(handle)?;
        // SAFETY: `write_out` checks `out_hidden_size` for null.
        unsafe { write_out(out_hidden_size, m.config.hidden_size, "out_hidden_size") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rx_cache_new(model: u64, out_handle: *mut u64) -> i32 {
    ffi_guard(|| {
        if out_handle.is_null() {
            return Err(FfiError::InvalidArg("out_handle is null".into()));
        }
        let m = llama_models().get_cloned(model)?;
        let cache = m.new_cache();
        // SAFETY: `out_handle` verified non-null above.
        unsafe { write_out(out_handle, kv_caches().insert(Arc::new(Mutex::new(cache))), "out_handle") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rx_cache_len(cache: u64, out_len: *mut usize) -> i32 {
    ffi_guard(|| {
        let c = kv_caches().get_cloned(cache)?;
        let guard = c.lock().map_err(|_| FfiError::Internal("KvCache mutex poisoned".into()))?;
        // SAFETY: `write_out` checks `out_len` for null.
        unsafe { write_out(out_len, guard.len(), "out_len") }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn rx_cache_free(cache: u64) -> i32 {
    ffi_guard(|| {
        let _ = kv_caches().remove(cache)?;
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rx_model_forward(
    model: u64,
    cache: u64,
    tokens: *const u32,
    tokens_len: usize,
    last_only: bool,
    out_logits: *mut u64,
) -> i32 {
    ffi_guard(|| {
        if out_logits.is_null() {
            return Err(FfiError::InvalidArg("out_logits is null".into()));
        }
        let m = llama_models().get_cloned(model)?;
        let c = kv_caches().get_cloned(cache)?;
        // SAFETY: `read_slice` validates `tokens` for non-null when `tokens_len > 0`.
        let toks = unsafe { read_slice(tokens, tokens_len, "tokens")? };
        let mut guard = c.lock().map_err(|_| FfiError::Internal("KvCache mutex poisoned".into()))?;
        let logits = m.forward(toks, &mut guard, last_only)?;
        // SAFETY: `out_logits` verified non-null above.
        unsafe { write_out(out_logits, arrays().insert(logits), "out_logits") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rx_model_generate_greedy(
    model: u64,
    prompt: *const u32,
    prompt_len: usize,
    max_new_tokens: usize,
    stop_tokens: *const u32,
    stop_len: usize,
    out_tokens: *mut u32,
    capacity: usize,
    out_len: *mut usize,
) -> i32 {
    ffi_guard(|| {
        if out_len.is_null() {
            return Err(FfiError::InvalidArg("out_len is null".into()));
        }
        if capacity < max_new_tokens {
            return Err(FfiError::InvalidArg(format!(
                "out_tokens capacity {capacity} < max_new_tokens {max_new_tokens}"
            )));
        }
        let m = llama_models().get_cloned(model)?;
        // SAFETY: `read_slice` checks `prompt` and `stop_tokens` for null when lengths > 0.
        let pr = unsafe { read_slice(prompt, prompt_len, "prompt")? };
        // SAFETY: `read_slice` checks `stop_tokens` for null when `stop_len > 0`.
        let st = unsafe { read_slice(stop_tokens, stop_len, "stop_tokens")? };
        let out = m.generate_greedy(pr, max_new_tokens, st, |_| {})?;
        // SAFETY: `out_len` verified non-null above.
        unsafe { write_out(out_len, out.len(), "out_len")? };
        if !out.is_empty() {
            if out_tokens.is_null() {
                return Err(FfiError::InvalidArg("out_tokens is null".into()));
            }
            // SAFETY: `out_tokens` is non-null and `capacity >= max_new_tokens >= out.len()`.
            let dst = unsafe { std::slice::from_raw_parts_mut(out_tokens, out.len()) };
            dst.copy_from_slice(&out);
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn rx_model_free(handle: u64) -> i32 {
    ffi_guard(|| {
        let _ = llama_models().remove(handle)?;
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rx_bert_load_safetensors(
    dir_path: *const c_char,
    device: i32,
    out_handle: *mut u64,
) -> i32 {
    ffi_guard(|| {
        if out_handle.is_null() {
            return Err(FfiError::InvalidArg("out_handle is null".into()));
        }
        let dev = parse_device(device)?;
        // SAFETY: `read_cstr` validates `dir_path` for non-null and UTF-8.
        let dir = unsafe { read_cstr(dir_path, "dir_path")? };
        let m = BertModel::load(dir, dev)?;
        // SAFETY: `out_handle` verified non-null above.
        unsafe { write_out(out_handle, bert_models().insert(Arc::new(m)), "out_handle") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rx_bert_load_gguf(
    gguf_path: *const c_char,
    device: i32,
    out_handle: *mut u64,
) -> i32 {
    ffi_guard(|| {
        if out_handle.is_null() {
            return Err(FfiError::InvalidArg("out_handle is null".into()));
        }
        let dev: Device = parse_device(device)?;
        // SAFETY: `read_cstr` validates `gguf_path` for non-null and UTF-8.
        let path = unsafe { read_cstr(gguf_path, "gguf_path")? };
        let g = Gguf::open(path, dev)?;
        let m = BertModel::from_gguf(&g)?;
        // SAFETY: `out_handle` verified non-null above.
        unsafe { write_out(out_handle, bert_models().insert(Arc::new(m)), "out_handle") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rx_bert_embedding_dim(handle: u64, out_dim: *mut usize) -> i32 {
    ffi_guard(|| {
        let m = bert_models().get_cloned(handle)?;
        // SAFETY: `write_out` checks `out_dim` for null.
        unsafe { write_out(out_dim, m.embedding_dim(), "out_dim") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rx_bert_forward(
    handle: u64,
    tokens: *const u32,
    tokens_len: usize,
    out_hidden: *mut u64,
) -> i32 {
    ffi_guard(|| {
        if out_hidden.is_null() {
            return Err(FfiError::InvalidArg("out_hidden is null".into()));
        }
        let m = bert_models().get_cloned(handle)?;
        // SAFETY: `read_slice` validates `tokens` for non-null when `tokens_len > 0`.
        let toks = unsafe { read_slice(tokens, tokens_len, "tokens")? };
        let h = m.forward(toks)?;
        // SAFETY: `out_hidden` verified non-null above.
        unsafe { write_out(out_hidden, arrays().insert(h), "out_hidden") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rx_bert_embed(
    handle: u64,
    tokens: *const u32,
    tokens_len: usize,
    pooling: i32,
    truncate_dim: usize,
    normalize: bool,
    out_embedding: *mut u64,
) -> i32 {
    ffi_guard(|| {
        if out_embedding.is_null() {
            return Err(FfiError::InvalidArg("out_embedding is null".into()));
        }
        let m = bert_models().get_cloned(handle)?;
        let pool = parse_pooling(pooling)?;
        // SAFETY: `read_slice` validates `tokens` for non-null when `tokens_len > 0`.
        let toks = unsafe { read_slice(tokens, tokens_len, "tokens")? };
        let dim = (truncate_dim > 0).then_some(truncate_dim);
        let emb = m.embed_truncated(toks, pool, dim, normalize)?;
        // SAFETY: `out_embedding` verified non-null above.
        unsafe { write_out(out_embedding, arrays().insert(emb), "out_embedding") }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn rx_bert_free(handle: u64) -> i32 {
    ffi_guard(|| {
        let _ = bert_models().remove(handle)?;
        Ok(())
    })
}
