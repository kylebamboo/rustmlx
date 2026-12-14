//! Streaming safetensors shard writer, directory state classification, and stale-shard cleanup.

use super::collect::ExportTensor;
use crate::json;
use crate::{Error, Result};
use std::collections::HashSet;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

pub(super) const INDEX_FILE: &str = "model.safetensors.index.json";

/// The `out_dir` states a save supports, each with a crash-safe transition to the new checkpoint
/// (docs/FP_CONTRACT_FULL_FINETUNE.md, "Crash safety").
#[derive(Debug, PartialEq, Eq)]
pub(super) enum DirState {
    /// Absent, or no `model*.safetensors` and no index.
    Empty,
    /// One `model.safetensors` and no index.
    Single,
    /// A complete `model.safetensors.index.json` and exactly the shards it names.
    Indexed,
}

/// Stream `tensors` into `tmp_path` one tensor at a time (header first from metadata, then each
/// tensor evaluated or copied directly to `BufWriter<File>` so peak RAM is ~1 tensor rather than
/// 4x the shard size).
pub(super) fn write_safetensors_stream(tmp_path: &Path, tensors: &[&ExportTensor], metadata: &[(&str, &str)]) -> Result<()> {
    let mut header = String::from("{");
    let mut first = true;
    if !metadata.is_empty() {
        first = false;
        header.push_str("\"__metadata__\":{");
        for (i, (k, v)) in metadata.iter().enumerate() {
            if i > 0 {
                header.push(',');
            }
            json::write_string(k, &mut header);
            header.push(':');
            json::write_string(v, &mut header);
        }
        header.push('}');
    }
    let mut offset = 0u64;
    for t in tensors {
        let name = t.name();
        if name == "__metadata__" {
            return Err(Error::InvalidArgument("tensor name __metadata__ is reserved".into()));
        }
        if !first {
            header.push(',');
        }
        first = false;
        let nbytes = t.byte_len().ok_or_else(|| Error::InvalidArgument(format!("tensor {name:?} byte length overflow")))?;
        let end = offset.checked_add(nbytes).ok_or_else(|| Error::InvalidArgument(format!("shard byte offset overflow at {name:?}")))?;
        json::write_string(name, &mut header);
        header.push_str(":{\"dtype\":\"");
        header.push_str(t.dtype_name());
        header.push_str("\",\"shape\":[");
        for (si, d) in t.shape().iter().enumerate() {
            if si > 0 {
                header.push(',');
            }
            header.push_str(&d.to_string());
        }
        header.push_str("],\"data_offsets\":[");
        header.push_str(&offset.to_string());
        header.push(',');
        header.push_str(&end.to_string());
        header.push_str("]}");
        offset = end;
    }
    header.push('}');
    let mut hbytes = header.into_bytes();
    // Reject duplicate tensor names before writing any bytes
    json::parse_bytes(&hbytes).map_err(|e| Error::InvalidArgument(format!("tensor names: {e}")))?;
    hbytes.resize(hbytes.len().div_ceil(8) * 8, b' ');
    let io = |e: std::io::Error| Error::Io(format!("{}: {e}", tmp_path.display()));
    let file = std::fs::File::create(tmp_path).map_err(io)?;
    let mut w = BufWriter::with_capacity(1 << 20, file);
    w.write_all(&(hbytes.len() as u64).to_le_bytes()).map_err(io)?;
    w.write_all(&hbytes).map_err(io)?;
    for t in tensors {
        match t {
            ExportTensor::Computed { array: a, .. } => {
                crate::eval(&[a])?;
                let bits = a.to_bits()?;
                match a.dtype().size() {
                    4 => {
                        for b in bits {
                            w.write_all(&b.to_le_bytes()).map_err(io)?;
                        }
                    }
                    _ => {
                        for b in bits {
                            w.write_all(&(b as u16).to_le_bytes()).map_err(io)?;
                        }
                    }
                }
            }
            ExportTensor::Passthrough { name, weights, .. } => {
                let raw = weights.raw_file_bytes(name)?;
                w.write_all(&raw).map_err(io)?;
            }
        }
    }
    w.flush().map_err(io)?;
    Ok(())
}

/// Verify no existing `model*.safetensors` file in `out_dir` contains tensors outside `exported`
/// (e.g., vision or MTP weights), so stale-shard cleanup can never drop un-rewritten tensors.
pub(super) fn ensure_no_unwritten_tensors(out_dir: &Path, exported: &[ExportTensor], device: crate::Device) -> Result<()> {
    if !out_dir.exists() {
        return Ok(());
    }
    let keep_names: HashSet<&str> = exported.iter().map(ExportTensor::name).collect();
    for entry in std::fs::read_dir(out_dir).map_err(|e| Error::Io(format!("{}: {e}", out_dir.display())))? {
        let entry = entry.map_err(|e| Error::Io(format!("{}: {e}", out_dir.display())))?;
        let name = entry.file_name();
        let Some(s) = name.to_str() else { continue };
        let p = entry.path();
        if s.starts_with("model") && s.ends_with(".safetensors") && p.is_file() {
            let st = crate::safetensors::SafeTensors::open(&p, device)?;
            if let Some(extra) = st.names().find(|n| !keep_names.contains(*n)) {
                return Err(Error::Unsupported(format!(
                    "{}: existing shard contains un-exported tensor {extra:?}; refusing to overwrite directory (save to a new directory instead)",
                    p.display()
                )));
            }
        }
    }
    Ok(())
}

/// Best-effort removal of stale `model*.safetensors` shards (not in `written`) after the new
/// checkpoint is committed: the loader no longer reads them, so a failure here leaves only
/// unused files and is not an error.
pub(super) fn cleanup_stale_shards(out_dir: &Path, written: &[PathBuf]) {
    let keep: HashSet<&std::ffi::OsStr> = written.iter().filter_map(|p| p.file_name()).collect();
    let Ok(entries) = std::fs::read_dir(out_dir) else { return };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(s) = name.to_str() else { continue };
        let p = entry.path();
        if is_weight_file(s) && !keep.contains(name.as_os_str()) && p.is_file() {
            let _ = std::fs::remove_file(&p);
        }
    }
}

/// Whether `name` is a weight file the loader's fallback glob reads (`model*.safetensors`).
fn is_weight_file(name: &str) -> bool {
    name.starts_with("model") && name.ends_with(".safetensors")
}

/// Classify `out_dir`, refusing every state outside the crash-safety guarantee: weight files
/// without an index (other than a lone `model.safetensors`), an unreadable or stale index, an
/// index naming `model.safetensors` or an invalid file name, or weight files the index does not
/// name.
pub(super) fn dir_state(out_dir: &Path) -> Result<DirState> {
    if !out_dir.exists() {
        return Ok(DirState::Empty);
    }
    let refuse = |why: String| {
        Err(Error::Unsupported(format!(
            "{}: {why}; save into a new directory, an empty one, one holding a single model.safetensors, or one holding a complete index and exactly its shards",
            out_dir.display()
        )))
    };
    let io = |e: std::io::Error| Error::Io(format!("{}: {e}", out_dir.display()));
    let mut weights: Vec<String> = vec![];
    for entry in std::fs::read_dir(out_dir).map_err(io)? {
        let name = entry.map_err(io)?.file_name();
        match name.to_str() {
            Some(s) if is_weight_file(s) => weights.push(s.to_string()),
            Some(_) => {}
            None => return refuse(format!("non-UTF-8 file name {name:?}")),
        }
    }
    weights.sort();
    let index = out_dir.join(INDEX_FILE);
    if !index.exists() {
        return match weights.as_slice() {
            [] => Ok(DirState::Empty),
            [one] if one == "model.safetensors" => Ok(DirState::Single),
            _ => refuse(format!("weight files {weights:?} without {INDEX_FILE}")),
        };
    }
    let text = std::fs::read(&index).map_err(|e| Error::Io(format!("{}: {e}", index.display())))?;
    let Some(map) = json::parse_bytes(&text).ok().and_then(|j| j.get("weight_map").and_then(json::Json::as_object).map(|m| m.iter().map(|(_, f)| f.as_str().map(str::to_string)).collect::<Option<Vec<String>>>())).flatten() else {
        return refuse(format!("unreadable {INDEX_FILE}"));
    };
    let mut named = map;
    named.sort();
    named.dedup();
    if let Some(bad) = named.iter().find(|n| !is_weight_file(n) || n.contains('/') || n.contains('\\') || n.as_str() == "model.safetensors") {
        return refuse(format!("{INDEX_FILE} names {bad:?} (expected model-*.safetensors shards)"));
    }
    if let Some(missing) = named.iter().find(|n| !out_dir.join(n).is_file()) {
        return refuse(format!("stale {INDEX_FILE}: {missing:?} is missing"));
    }
    if weights != named {
        let extra: Vec<&String> = weights.iter().filter(|w| !named.contains(w)).collect();
        return refuse(format!("weight files {extra:?} are not in {INDEX_FILE}"));
    }
    Ok(DirState::Indexed)
}

/// The text of a `model.safetensors.index.json` for `weight_map` (sorted by tensor name).
pub(super) fn index_text(weight_map: &[(String, String)], total_size: u64) -> String {
    let mut t = String::from("{\n  \"metadata\": {\n    \"total_size\": ");
    t.push_str(&total_size.to_string());
    t.push_str("\n  },\n  \"weight_map\": {\n");
    for (i, (k, v)) in weight_map.iter().enumerate() {
        t.push_str("    ");
        json::write_string(k, &mut t);
        t.push_str(": ");
        json::write_string(v, &mut t);
        t.push_str(if i + 1 < weight_map.len() { ",\n" } else { "\n" });
    }
    t.push_str("  }\n}\n");
    t
}

/// Shard file names for an `n`-shard save: the standard `model-0000i-of-0000n.safetensors` when
/// none of them exists in `out_dir`, else the same names with a fresh generation suffix
/// (`model-0000i-of-0000n-g<id>.safetensors`) so no existing file is ever overwritten.
pub(super) fn shard_file_names(out_dir: &Path, n: usize) -> Result<Vec<String>> {
    let names = |suffix: &str| -> Vec<String> { (1..=n).map(|i| format!("model-{i:05}-of-{n:05}{suffix}.safetensors")).collect() };
    let free = |v: &[String]| v.iter().all(|f| !out_dir.join(f).exists());
    let plain = names("");
    if free(&plain) {
        return Ok(plain);
    }
    let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
    for attempt in 0u32..1000 {
        let v = names(&format!("-g{:x}{nanos:x}{attempt:x}", std::process::id()));
        if free(&v) {
            return Ok(v);
        }
    }
    Err(Error::Io(format!("{}: no free shard file names", out_dir.display())))
}
