//! C ABI entry points for `Tokenizer`, `LlamaModel` (+ `KvCache`), and `BertModel`.

use super::{
    CacheSlot, FfiError, ModelSlot, arrays, bert_models, ffi_guard, kv_caches, llama_models, parse_device, read_cstr,
    read_slice, tokenizers, write_out, write_slice,
};
use rustmlx::bert::{BertModel, Pooling};
use rustmlx::gguf::Gguf;
use rustmlx::json;
use rustmlx::nn::LlamaModel;
use rustmlx::tokenizer::Tokenizer;
use rustmlx::Device;
use std::ffi::c_char;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

const POISONED: &str = "model unusable: an earlier LoRA / exec-mode update panicked and may have left it half-modified; \
rx_model_lora_detach recovers it when recovery is possible (an install that had not yet swapped weights, or an attached adapter to undo); \
if that reports the model unrecoverable, rx_model_free is the only way out";

pub(crate) fn new_model_slot(m: LlamaModel) -> Arc<ModelSlot> {
    Arc::new(ModelSlot { lock: RwLock::new(m), epoch: AtomicU64::new(0) })
}

/// Run `f` on the model behind `handle` under its shared read lock.
pub(crate) fn with_model<R>(
    handle: u64,
    f: impl FnOnce(&LlamaModel) -> std::result::Result<R, FfiError>,
) -> std::result::Result<R, FfiError> {
    let m = llama_models().get_cloned(handle)?;
    let guard = m.lock.read().map_err(|_| FfiError::Internal(POISONED.into()))?;
    f(&guard)
}

/// Run `f` on the model behind `handle` under its exclusive write lock. `f` returns its result and
/// whether it changed the weights or the execution mode; if so the epoch advances, which makes every
/// KV cache created before refuse `rx_model_forward`.
pub(crate) fn with_model_mut<R>(
    handle: u64,
    f: impl FnOnce(&mut LlamaModel) -> std::result::Result<(R, bool), FfiError>,
) -> std::result::Result<R, FfiError> {
    let m = llama_models().get_cloned(handle)?;
    let mut guard = m.lock.write().map_err(|_| FfiError::Internal(POISONED.into()))?;
    let (r, changed) = f(&mut guard)?;
    if changed {
        m.epoch.fetch_add(1, Ordering::SeqCst);
    }
    Ok(r)
}

/// Like [`with_model_mut`] but usable on a poisoned lock (a panic inside an earlier update): the
/// closure runs on the possibly half-modified model and, if it succeeds, the poison is cleared.
/// Used by `rx_model_lora_detach`: with an adapter still attached, detaching restores every weight
/// it installed (slots are checked individually), so the model is consistent again. A poisoned
/// model whose adapter install panicked after swapping weights (`install_in_progress`) is refused
/// and stays poisoned.
pub(crate) fn with_model_mut_recover<R>(
    handle: u64,
    f: impl FnOnce(&mut LlamaModel) -> std::result::Result<(R, bool), FfiError>,
) -> std::result::Result<R, FfiError> {
    let m = llama_models().get_cloned(handle)?;
    let mut guard = m.lock.write().unwrap_or_else(|e| e.into_inner());
    let was_poisoned = m.lock.is_poisoned();
    if was_poisoned && guard.install_in_progress {
        // A panic inside `install_into` between the first weight swap and recording the adapter
        // leaves modules_to_save weights half swapped, and nothing records which: only freeing is
        // safe. A panic before any weight changed (validation, an exec-mode update) is recoverable.
        return Err(FfiError::Internal(
            "model unrecoverable: an adapter install panicked after swapping some weights, so they may be half-installed; \
             free the model with rx_model_free"
                .into(),
        ));
    }
    let (r, changed) = f(&mut guard)?;
    if changed || was_poisoned {
        m.epoch.fetch_add(1, Ordering::SeqCst);
    }
    drop(guard);
    m.lock.clear_poison();
    Ok(r)
}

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
        // SAFETY: `write_slice` checks `out_ids` for non-null, alignment, and byte bounds (`capacity >= ids.len()`).
        unsafe { write_slice(out_ids, &ids, "out_ids") }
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
        // NUL-terminate when there is room, so a C caller may print the buffer with `%s`.
        let mut out = Vec::with_capacity(bytes.len() + 1);
        out.extend_from_slice(bytes);
        if capacity > bytes.len() {
            out.push(0);
        }
        // SAFETY: `write_slice` checks `out_utf8` for non-null and byte bounds (`capacity >= out.len()`).
        unsafe { write_slice(out_utf8.cast::<u8>(), &out, "out_utf8") }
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
        unsafe {
            write_out(
                out_handle,
                llama_models().insert(new_model_slot(m)),
                "out_handle",
            )
        }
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
        unsafe {
            write_out(
                out_handle,
                llama_models().insert(new_model_slot(m)),
                "out_handle",
            )
        }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rx_model_vocab_size(handle: u64, out_vocab_size: *mut usize) -> i32 {
    ffi_guard(|| {
        let v = with_model(handle, |m| Ok(m.config.vocab_size))?;
        // SAFETY: `write_out` checks `out_vocab_size` for null.
        unsafe { write_out(out_vocab_size, v, "out_vocab_size") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rx_model_hidden_size(handle: u64, out_hidden_size: *mut usize) -> i32 {
    ffi_guard(|| {
        let d = with_model(handle, |m| Ok(m.config.hidden_size))?;
        // SAFETY: `write_out` checks `out_hidden_size` for null.
        unsafe { write_out(out_hidden_size, d, "out_hidden_size") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rx_cache_new(model: u64, out_handle: *mut u64) -> i32 {
    ffi_guard(|| {
        if out_handle.is_null() {
            return Err(FfiError::InvalidArg("out_handle is null".into()));
        }
        let slot = llama_models().get_cloned(model)?;
        let guard = slot.lock.read().map_err(|_| FfiError::Internal(POISONED.into()))?;
        // The epoch is read under the read lock, so no update can interleave with the new cache.
        let epoch = slot.epoch.load(Ordering::SeqCst);
        let cache = Mutex::new(guard.new_cache());
        drop(guard);
        let entry = Arc::new(CacheSlot { cache, model, epoch });
        // SAFETY: `out_handle` verified non-null above.
        unsafe { write_out(out_handle, kv_caches().insert(entry), "out_handle") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rx_cache_len(cache: u64, out_len: *mut usize) -> i32 {
    ffi_guard(|| {
        let c = kv_caches().get_cloned(cache)?;
        let guard = c.cache.lock().map_err(|_| FfiError::Internal("KvCache mutex poisoned".into()))?;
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
        let c = kv_caches().get_cloned(cache)?;
        // SAFETY: `read_slice` validates `tokens` for non-null when `tokens_len > 0`.
        let toks = unsafe { read_slice(tokens, tokens_len, "tokens")? };
        if c.model != model {
            return Err(FfiError::InvalidArg(format!("cache was created for model handle {}, not {model}", c.model)));
        }
        let slot = llama_models().get_cloned(model)?;
        let logits = with_model(model, |m| {
            if slot.epoch.load(Ordering::SeqCst) != c.epoch {
                return Err(FfiError::InvalidArg(
                    "stale KV cache: the model's LoRA adapter or execution mode changed after this cache was created; \
                     free it and create a new one with rx_cache_new"
                        .into(),
                ));
            }
            let mut guard = c.cache.lock().map_err(|_| FfiError::Internal("KvCache mutex poisoned".into()))?;
            Ok(m.forward(toks, &mut guard, last_only)?)
        })?;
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
        // SAFETY: `read_slice` checks `prompt` and `stop_tokens` for null when lengths > 0.
        let pr = unsafe { read_slice(prompt, prompt_len, "prompt")? };
        // SAFETY: `read_slice` checks `stop_tokens` for null when `stop_len > 0`.
        let st = unsafe { read_slice(stop_tokens, stop_len, "stop_tokens")? };
        let out = with_model(model, |m| {
            Ok(m.generate_greedy(pr, max_new_tokens, st, |_| {})?)
        })?;
        // SAFETY: `out_len` verified non-null above.
        unsafe { write_out(out_len, out.len(), "out_len")? };
        // SAFETY: `write_slice` checks `out_tokens` for non-null, alignment, and byte bounds (`capacity >= out.len()`).
        unsafe { write_slice(out_tokens, &out, "out_tokens") }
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
