//! KV persistence for `rustmlx serve`: the llama.cpp-compatible slot save / restore / erase
//! endpoint (`POST /slots/{id}?action=...`, `--slot-save-path`), the versioned state file shared
//! with the `--cache-disk` prompt cache, and the model fingerprint that refuses state written by
//! another model or KV configuration.
//!
//! State file (little-endian, every field covered by the trailing checksum of
//! [`crate::kvcache::persist::StateWriter`]):
//!
//! ```text
//! magic "RMXKVST\0" | u32 version | str kind ("slot" | "prompt") | str fingerprint
//! | u32[] tokens | u64 sections | { str tag, payload }* | u64 checksum
//! ```
//!
//! Sections: `kv` (the [`KvCache`] state: K/V trimmed to the cached rows, recurrent / conv /
//! indexer / MLA states whole) and `mtp` (Qwen4 NextN state + last hidden). New per-slot state
//! (e.g. a draft model's KV) is added as a new tag; a reader refuses tags it does not know.

use super::chat::json_quote;
use super::engine::SharedScheduler;
use super::http::{HttpRequest, write_json};
use crate::array::Array;
use crate::kvcache::persist::{StateReader, StateWriter};
use crate::kvcache::{KvCache, KvCacheConfig};
use crate::nn::LlamaModel;
use crate::mtp::MtpState;
use crate::{Error, Result};
use std::io::{BufReader, BufWriter, Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::sync::{Arc, mpsc};

const MAGIC: &[u8; 8] = b"RMXKVST\0";
/// Bump on any incompatible layout change.
pub(crate) const FORMAT_VERSION: u32 = 1;

/// Persistence and context-management options of [`super::ServeConfig`].
#[derive(Clone, Debug)]
pub struct PersistConfig {
    /// `--slot-save-path DIR`: enables `POST /slots/{id}?action=save|restore|erase`.
    pub slot_save_path: Option<PathBuf>,
    /// `--cache-disk DIR`: persistent prompt (prefix) cache across restarts.
    pub cache_disk: Option<PathBuf>,
    /// `--cache-disk-max-size BYTES`: LRU bound of the disk cache (0 = unbounded).
    pub cache_disk_max_size: u64,
    /// `--cache-disk-min-tokens N`: smallest prefix (and coverage gain) written to disk.
    pub cache_disk_min_tokens: usize,
    /// `--context-shift`: on reaching ctx_size, discard half of the non-kept tokens and go on.
    pub context_shift: bool,
    /// `--keep N`: tokens of the prompt kept on a context shift (-1 = the whole prompt).
    pub n_keep: i64,
    /// Identity of the weights (path + size + mtime, adapter path) folded into the fingerprint.
    pub model_id: String,
}

impl Default for PersistConfig {
    fn default() -> Self {
        PersistConfig {
            slot_save_path: None,
            cache_disk: None,
            cache_disk_max_size: 0,
            cache_disk_min_tokens: 1024,
            context_shift: false,
            n_keep: 0,
            model_id: String::new(),
        }
    }
}

/// `path`'s identity for the fingerprint: canonical path, byte size and modification time of
/// the file (or of every regular file directly inside a directory).
pub fn file_identity(path: &Path) -> String {
    let one = |p: &Path| -> String {
        let md = std::fs::metadata(p);
        let size = md.as_ref().map_or(0, std::fs::Metadata::len);
        let mtime = md
            .ok()
            .and_then(|m| m.modified().ok())
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map_or(0, |d| d.as_secs());
        format!("{}:{size}:{mtime}", p.file_name().and_then(|n| n.to_str()).unwrap_or(""))
    };
    let canon = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    if canon.is_dir() {
        let mut parts: Vec<String> = std::fs::read_dir(&canon)
            .map(|rd| rd.flatten().map(|e| e.path()).filter(|p| p.is_file()).map(|p| one(&p)).collect())
            .unwrap_or_default();
        parts.sort();
        format!("{}[{}]", canon.display(), parts.join(","))
    } else {
        format!("{}[{}]", canon.display(), one(&canon))
    }
}

/// The fingerprint a state file must carry to be loaded into `model` with cache mode `kv`:
/// architecture, dimensions, the model's sliding window, activation and KV store dtype /
/// quantisation, adapter config and the residual steering (control vectors) and the weights'
/// identity (`model_id`).
pub(crate) fn model_fingerprint(model: &LlamaModel, kv: &KvCacheConfig, model_id: &str) -> Result<String> {
    let c = &model.config;
    let mut arch = Vec::new();
    for (on, name) in [
        (model.qwen4.is_some(), "qwen4"),
        (model.llama4.is_some(), "llama4"),
        (model.inkling2.is_some(), "inkling2"),
        (model.muse.is_some(), "muse-glimmer"),
        (model.gemma4.is_some(), "gemma4"),
        (model.deepseek2.is_some(), "deepseek2"),
        (model.glm5.is_some(), "glm5"),
        (model.gpt_oss.is_some(), "gpt-oss"),
        (model.nemotron_h.as_ref().is_some_and(|nh| nh.config.lfm2.is_none()), "nemotron-h"),
        (model.nemotron_h.as_ref().is_some_and(|nh| nh.config.lfm2.is_some()), "lfm2"),
        (model.nanbeige.is_some(), "nanbeige"),
        (c.hybrid.is_some(), "hybrid"),
        (c.moe.is_some(), "moe"),
    ] {
        if on {
            arch.push(name);
        }
    }
    if arch.is_empty() {
        arch.push("dense");
    }
    let act = model.activation_dtype();
    let adapter = model.adapter.as_ref().map_or_else(|| "none".to_string(), |a| format!("{:?}", a.config));
    let steer = match &model.steer {
        Some(s) => format!("{:016x}", s.content_digest()?),
        None => "none".to_string(),
    };
    Ok(format!(
        "v{FORMAT_VERSION};arch={};layers={};cache_layers={};hidden={};heads={};kv_heads={};head_dim={};inter={};vocab={};rope_theta={};act={};kv_quant={};kv_store={};kv_window={:?}{};adapter={};steer={};id={}",
        arch.join("+"),
        c.num_layers,
        model.cache_layers(),
        c.hidden_size,
        c.num_heads,
        c.num_kv_heads,
        c.head_dim,
        c.intermediate_size,
        c.vocab_size,
        c.rope_theta,
        act.name(),
        kv.quant.map_or_else(|| "none".to_string(), |q| format!("q{}g{}", q.bits, q.group)),
        kv.store_dt(act).name(),
        kv.window,
        // only when set, so the fingerprints of every other model are unchanged
        c.sliding_window.map_or_else(String::new, |w| format!(";swa={w}")),
        adapter,
        steer,
        model_id
    ))
}

/// The `key=value` fields that differ between two fingerprints (for the refusal message).
fn fingerprint_diff(want: &str, got: &str) -> String {
    let split = |s: &str| -> Vec<(String, String)> {
        s.split(';').map(|kv| kv.split_once('=').map_or((kv.to_string(), String::new()), |(k, v)| (k.to_string(), v.to_string()))).collect()
    };
    let (w, g) = (split(want), split(got));
    let mut diffs = Vec::new();
    for (k, v) in &g {
        let mine = w.iter().find(|(k2, _)| k2 == k).map_or("<absent>", |(_, v2)| v2.as_str());
        if mine != v {
            diffs.push(format!("{k}: file {v:?} vs server {mine:?}"));
        }
    }
    if diffs.is_empty() { "format differs".into() } else { diffs.join("; ") }
}

/// A slot's persisted state.
pub(crate) struct SavedState {
    pub(crate) tokens: Vec<u32>,
    pub(crate) cache: KvCache,
    /// MTP state and the last hidden residual it drafts from.
    pub(crate) mtp: Option<(MtpState, Option<Array>)>,
}

/// Header of a state file (enough to index the disk cache without reading the payload).
pub(crate) struct StateHeader {
    pub(crate) kind: String,
    pub(crate) fingerprint: String,
    pub(crate) tokens: Vec<u32>,
}

fn read_header<R: Read>(r: &mut StateReader<R>) -> Result<StateHeader> {
    let mut magic = [0u8; 8];
    r.fill(&mut magic)?;
    if &magic != MAGIC {
        return Err(Error::Format("not a rustmlx KV state file (bad magic)".into()));
    }
    let v = r.u32()?;
    if v != FORMAT_VERSION {
        return Err(Error::Format(format!("KV state file version {v}, this build reads version {FORMAT_VERSION}")));
    }
    Ok(StateHeader { kind: r.str()?, fingerprint: r.str()?, tokens: r.u32s()? })
}

/// The header of the state file at `path`.
pub(crate) fn peek_header(path: &Path) -> Result<StateHeader> {
    let f = std::fs::File::open(path).map_err(|e| Error::Io(format!("open {}: {e}", path.display())))?;
    read_header(&mut StateReader::new(BufReader::new(f)))
}

/// Serialise a state into `w`; returns `w` and the bytes written.
pub(crate) fn encode_state<W: Write>(
    w: W, kind: &str, fingerprint: &str, tokens: &[u32], cache: &KvCache,
    mtp: Option<(&MtpState, Option<&Array>)>,
) -> Result<(W, u64)> {
    // media token ids name images by per-run handles: a saved state could match a different
    // image after a restart (docs/VISION.md §5.4)
    if tokens.iter().any(|&t| crate::vision::media::is_media(t)) {
        return Err(Error::Unsupported("KV state holding image tokens is not saved (image ids are valid for one server run)".into()));
    }
    if cache.len() != tokens.len() {
        return Err(Error::Internal(format!("slot holds {} tokens but {} KV rows", tokens.len(), cache.len())));
    }
    let mut sw = StateWriter::new(w);
    sw.bytes(MAGIC)?;
    sw.u32(FORMAT_VERSION)?;
    sw.str(kind)?;
    sw.str(fingerprint)?;
    sw.u32s(tokens)?;
    sw.u64(1 + u64::from(mtp.is_some()))?;
    sw.str("kv")?;
    cache.write_state(&mut sw)?;
    if let Some((ms, hc)) = mtp {
        sw.str(ms.section_name())?;
        sw.array(hc, None)?;
        ms.write_state(&mut sw)?;
    }
    sw.finish()
}

/// Read a state written by [`encode_state`] into a fresh cache of `model` (mode `kv_cfg`),
/// refusing a different fingerprint. `mtp_cfg`: the slot's MTP cache mode (`None`: no MTP, an
/// `mtp` section is read and dropped). Returns the state and the bytes read.
pub(crate) fn decode_state<R: Read>(
    r: R, fingerprint: &str, model: &LlamaModel, kv_cfg: KvCacheConfig, mtp_cfg: Option<KvCacheConfig>,
) -> Result<(SavedState, u64)> {
    let mut sr = StateReader::new(r);
    let h = read_header(&mut sr)?;
    if h.tokens.iter().any(|&t| crate::vision::media::is_media(t)) {
        return Err(Error::Format("KV state holds image tokens (written by an older build): not loaded".into()));
    }
    if h.fingerprint != fingerprint {
        return Err(Error::InvalidArgument(format!(
            "KV state was saved by a different model or cache configuration ({})",
            fingerprint_diff(fingerprint, &h.fingerprint)
        )));
    }
    let mut cache = model.new_cache_with(kv_cfg)?;
    let mut mtp = None;
    let mut saw_kv = false;
    for _ in 0..sr.u64()? {
        match sr.str()?.as_str() {
            "kv" => {
                cache.read_state(&mut sr, model.device)?;
                saw_kv = true;
            }
            sec @ ("mtp" | "mtp_ds2" | "mtp_glm5") => {
                let hc = sr.array(model.device)?;
                let ms = MtpState::read_state(sec, mtp_cfg.unwrap_or(kv_cfg), &mut sr, model.device)?;
                if mtp_cfg.is_some() {
                    mtp = Some((ms, hc));
                }
            }
            other => return Err(Error::Format(format!("KV state section {other:?} is not supported by this build"))),
        }
    }
    let bytes = sr.finish()?;
    if !saw_kv || cache.len() != h.tokens.len() {
        return Err(Error::Format("KV state file has no KV section matching its tokens".into()));
    }
    Ok((SavedState { tokens: h.tokens, cache, mtp }, bytes))
}

/// Write `bytes`-producing `f` to `path` atomically (a hidden temporary file, then rename).
pub(crate) fn write_atomic(path: &Path, f: impl FnOnce(BufWriter<std::fs::File>) -> Result<u64>) -> Result<u64> {
    let dir = path.parent().unwrap_or_else(|| Path::new("."));
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("state");
    let tmp = dir.join(format!(".{name}.{}.tmp", std::process::id()));
    let file = std::fs::File::create(&tmp).map_err(|e| Error::Io(format!("create {}: {e}", tmp.display())))?;
    match f(BufWriter::with_capacity(1 << 20, file)) {
        Ok(n) => {
            std::fs::rename(&tmp, path).map_err(|e| Error::Io(format!("rename {}: {e}", path.display())))?;
            Ok(n)
        }
        Err(e) => {
            let _ = std::fs::remove_file(&tmp);
            Err(e)
        }
    }
}

/// llama.cpp-style filename validation: a single plain path component (no separators, no
/// `..`, not hidden, no control characters, at most 255 bytes).
pub fn validate_filename(name: &str) -> std::result::Result<(), String> {
    if name.is_empty() || name.len() > 255 {
        return Err("filename must be 1..=255 bytes".into());
    }
    if name.contains('/') || name.contains('\\') || name.contains("..") {
        return Err("filename must not contain '/', '\\' or '..'".into());
    }
    if name.starts_with('.') || name.chars().any(|c| c.is_control() || c == ':') {
        return Err("filename must not start with '.' or contain control characters or ':'".into());
    }
    Ok(())
}

/// A slot action, executed on the engine thread at a tick boundary.
pub enum SlotOpKind {
    Save { path: PathBuf, filename: String },
    Restore { path: PathBuf, filename: String },
    Erase,
}

/// Reply: the JSON body on success, else (HTTP status, message).
pub type SlotOpReply = std::result::Result<String, (u16, String)>;

pub struct SlotOp {
    pub id: usize,
    pub kind: SlotOpKind,
    pub tx: mpsc::Sender<SlotOpReply>,
}

fn query_param<'a>(query: &'a str, key: &str) -> Option<&'a str> {
    query.split('&').filter_map(|kv| kv.split_once('=')).find(|(k, _)| *k == key).map(|(_, v)| v)
}

/// `POST /slots/{id}?action=save|restore|erase` (llama.cpp's slot persistence API).
pub(crate) fn handle_slot_action(
    stream: &mut TcpStream, req: &HttpRequest, sched: &Arc<SharedScheduler>, id_str: &str,
) -> std::result::Result<(), (u16, &'static str, String)> {
    let Some(dir) = sched.persist().slot_save_path.clone() else {
        return Err((501, "not_supported_error", "slot save/restore is disabled: start the server with --slot-save-path DIR".into()));
    };
    let id: usize = id_str.parse().map_err(|_| (400, "invalid_request_error", format!("invalid slot id {id_str:?}")))?;
    if id >= sched.num_slots {
        return Err((400, "invalid_request_error", format!("slot id {id} out of range (0..{})", sched.num_slots)));
    }
    let action = query_param(&req.query, "action").unwrap_or("");
    let filename = || -> std::result::Result<String, (u16, &'static str, String)> {
        let root = super::parse_json_body(req)?;
        let name = root
            .get("filename")
            .and_then(crate::json::Json::as_str)
            .ok_or_else(|| (400, "invalid_request_error", "missing string \"filename\" field".to_string()))?
            .to_string();
        validate_filename(&name).map_err(|m| (400, "invalid_request_error", format!("invalid filename {name:?}: {m}")))?;
        Ok(name)
    };
    let kind = match action {
        "save" => {
            let f = filename()?;
            SlotOpKind::Save { path: dir.join(&f), filename: f }
        }
        "restore" => {
            let f = filename()?;
            let path = dir.join(&f);
            if !path.is_file() {
                return Err((404, "not_found_error", format!("no saved slot file {f:?}")));
            }
            SlotOpKind::Restore { path, filename: f }
        }
        "erase" => SlotOpKind::Erase,
        other => return Err((400, "invalid_request_error", format!("invalid action {other:?}: expected save, restore or erase"))),
    };
    let (tx, rx) = mpsc::channel();
    sched.enqueue_slot_op(SlotOp { id, kind, tx }).map_err(|e| (503, "server_error", e.to_string()))?;
    match rx.recv() {
        Ok(Ok(body)) => {
            let _ = write_json(stream, 200, &body);
            Ok(())
        }
        Ok(Err((code, msg))) => Err((code, if code == 409 { "conflict_error" } else { "server_error" }, msg)),
        Err(_) => Err((503, "server_error", "server is shutting down".into())),
    }
}

/// JSON body of a save reply (llama.cpp field names).
pub(crate) fn save_reply(id: usize, filename: &str, n_saved: usize, n_written: u64, ms: f64) -> String {
    format!(
        "{{\"id_slot\":{id},\"filename\":{},\"n_saved\":{n_saved},\"n_written\":{n_written},\"timings\":{{\"save_ms\":{ms:.3}}}}}",
        json_quote(filename)
    )
}

/// JSON body of a restore reply (llama.cpp field names).
pub(crate) fn restore_reply(id: usize, filename: &str, n_restored: usize, n_read: u64, ms: f64) -> String {
    format!(
        "{{\"id_slot\":{id},\"filename\":{},\"n_restored\":{n_restored},\"n_read\":{n_read},\"timings\":{{\"restore_ms\":{ms:.3}}}}}",
        json_quote(filename)
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filenames_are_single_plain_components() {
        for ok in ["slot.bin", "a-b_c.0", "x"] {
            assert!(validate_filename(ok).is_ok(), "{ok}");
        }
        for bad in ["", "../x", "a/b", "a\\b", "..", ".hidden", "a\nb", "c:d", &"x".repeat(256)] {
            assert!(validate_filename(bad).is_err(), "{bad:?}");
        }
    }

    /// Image ids are per-run handles: a state holding them must never reach disk (after a restart
    /// another image would get the same ids and match the saved prefix).
    #[test]
    fn states_with_image_tokens_are_not_encoded() {
        let mut cache = crate::nn::KvCache::new(1, crate::kvcache::KvCacheConfig::default());
        cache.len = 2;
        let text = encode_state(Vec::new(), "slot", "fp", &[5, 6], &cache, None);
        assert!(text.is_ok(), "{:?}", text.err());
        let img = crate::vision::media::token_ids(0, 2);
        let e = encode_state(Vec::new(), "slot", "fp", &img, &cache, None).err().map(|e| e.to_string()).unwrap_or_default();
        assert!(e.contains("image tokens"), "{e}");
    }

    #[test]
    fn fingerprint_diff_names_the_changed_field() {
        let d = fingerprint_diff("v1;layers=2;kv_quant=none", "v1;layers=3;kv_quant=none");
        assert!(d.contains("layers") && !d.contains("kv_quant"), "{d}");
        assert_eq!(query_param("a=1&action=save", "action"), Some("save"));
    }
}
