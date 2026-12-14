//! Streaming, atomic Hugging Face safetensors checkpoint export for dense `LlamaModel`
//! checkpoints (docs/FP_CONTRACT_FULL_FINETUNE.md).

mod collect;
mod writer;
#[cfg(test)]
mod tests;

use crate::nn::{LlamaModel, Weights};
use crate::{Error, Result};
use collect::{ExportTensor, append_src_passthrough, export_decoder_tensors};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use writer::{
    DirState, INDEX_FILE, cleanup_stale_shards, dir_state, ensure_no_unwritten_tensors, index_text,
    shard_file_names, write_safetensors_stream,
};

/// Default maximum shard size for [`save_safetensors`] (4 GiB, under Hugging Face's 5 GB default).
pub const DEFAULT_SHARD_BYTES: usize = 4 * 1024 * 1024 * 1024;

const METADATA_FILES: [&str; 13] = [
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "generation_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "tokenizer.model",
    "vocab.json",
    "merges.txt",
    "chat_template.jinja",
    "chat_template.json",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
];

/// Write every dense weight of `model` to `out_dir` in Hugging Face safetensors layout (splitting
/// fused projections back into separate tensors), sharding at [`DEFAULT_SHARD_BYTES`] (4 GiB) if
/// needed. Writes all files to temporary names first and commits only after every file succeeds.
/// `out_dir` must be absent, empty of weights, hold a single `model.safetensors`, or hold a
/// complete index and exactly its shards; other states are refused before anything is written
/// (docs/FP_CONTRACT_FULL_FINETUNE.md, "Crash safety"). An `Err` means the previous checkpoint is
/// still the one that loads. Returns the written `.safetensors` file paths.
pub fn save_safetensors(model: &LlamaModel, out_dir: impl AsRef<Path>) -> Result<Vec<PathBuf>> {
    save_safetensors_sharded(model, out_dir, DEFAULT_SHARD_BYTES)
}

/// Like [`save_safetensors`], with an explicit shard size cap in bytes.
pub fn save_safetensors_sharded(model: &LlamaModel, out_dir: impl AsRef<Path>, max_shard_bytes: usize) -> Result<Vec<PathBuf>> {
    save_safetensors_inner(model, out_dir.as_ref(), max_shard_bytes, false)
}

pub(crate) fn save_safetensors_merged(model: &LlamaModel, out_dir: &Path) -> Result<Vec<PathBuf>> {
    save_safetensors_inner(model, out_dir, DEFAULT_SHARD_BYTES, true)
}

pub(crate) fn precheck_merged_export(model: &LlamaModel, src_dir: Option<&Path>, out_dir: &Path) -> Result<()> {
    if let Some(src) = src_dir {
        if !src.is_dir() {
            return Err(Error::InvalidArgument(format!("{} is not a model directory", src.display())));
        }
        let src_cfg = src.join("config.json");
        if !src_cfg.is_file() {
            return Err(Error::Io(format!("{}: missing config.json", src_cfg.display())));
        }
        let same_dir = std::fs::canonicalize(src).ok().zip(std::fs::canonicalize(out_dir).ok()).is_some_and(|(a, b)| a == b);
        if !same_dir {
            for name in METADATA_FILES {
                let f = src.join(name);
                if f.is_file() {
                    std::fs::File::open(&f).map_err(|e| Error::Io(format!("{}: {e}", f.display())))?;
                }
            }
        }
    }
    preflight_inner(model, src_dir, out_dir, true, true).map(|_| ())
}

fn save_safetensors_inner(model: &LlamaModel, out_dir: &Path, max_shard_bytes: usize, allow_moe: bool) -> Result<Vec<PathBuf>> {
    if max_shard_bytes == 0 {
        return Err(Error::InvalidArgument("max_shard_bytes must be > 0".into()));
    }
    let (tensors, state) = preflight(model, None, out_dir, allow_moe)?;
    save_prepared(out_dir, max_shard_bytes, &tensors, &state)
}

/// [`save_safetensors_sharded`] after [`preflight`] has validated the model and `out_dir`.
fn save_prepared(out_dir: &Path, max_shard_bytes: usize, tensors: &[ExportTensor], state: &DirState) -> Result<Vec<PathBuf>> {
    std::fs::create_dir_all(out_dir).map_err(|e| Error::Io(format!("{}: {e}", out_dir.display())))?;
    let mut shards: Vec<Vec<usize>> = vec![];
    let mut cur: Vec<usize> = vec![];
    let mut cur_bytes = 0usize;
    let mut total_size = 0u64;
    for (idx, t) in tensors.iter().enumerate() {
        let nb64 = t.byte_len().ok_or_else(|| Error::InvalidArgument(format!("tensor {:?} byte length overflow", t.name())))?;
        let nb = usize::try_from(nb64).map_err(|_| Error::InvalidArgument(format!("tensor {:?} byte length overflow", t.name())))?;
        total_size = total_size.saturating_add(nb64);
        if !cur.is_empty() && cur_bytes.saturating_add(nb) > max_shard_bytes {
            shards.push(std::mem::take(&mut cur));
            cur_bytes = 0;
        }
        cur.push(idx);
        cur_bytes = cur_bytes.saturating_add(nb);
    }
    if !cur.is_empty() {
        shards.push(cur);
    }
    let pid = std::process::id();
    let mut staged: Vec<(PathBuf, PathBuf)> = vec![];
    let cleanup_staged = |staged: &[(PathBuf, PathBuf)]| {
        for (tmp, _) in staged {
            let _ = std::fs::remove_file(tmp);
        }
    };
    let mut written = Vec::with_capacity(shards.len());
    if shards.len() == 1 {
        let final_path = out_dir.join("model.safetensors");
        let tmp_path = out_dir.join(format!(".model.safetensors.tmp-{pid}"));
        let refs: Vec<&ExportTensor> = tensors.iter().collect();
        if let Err(e) = write_safetensors_stream(&tmp_path, &refs, &[("format", "pt")]) {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(e);
        }
        std::fs::rename(&tmp_path, &final_path).map_err(|e| {
            let _ = std::fs::remove_file(&tmp_path);
            Error::Io(format!("{}: {e}", final_path.display()))
        })?;
        // From an indexed directory the index still wins over model.safetensors: removing it is
        // the commit; if that fails, drop the new file so the directory is back as it was
        if *state == DirState::Indexed {
            let idx = out_dir.join(INDEX_FILE);
            if let Err(e) = std::fs::remove_file(&idx) {
                let _ = std::fs::remove_file(&final_path);
                return Err(Error::Io(format!("{}: {e}", idx.display())));
            }
        }
        written.push(final_path);
        cleanup_stale_shards(out_dir, &written);
        return Ok(written);
    }
    let n_shards = shards.len();
    let fnames = shard_file_names(out_dir, n_shards)?;
    let mut weight_map: Vec<(String, String)> = Vec::with_capacity(tensors.len());
    for (si, idxs) in shards.iter().enumerate() {
        let fname = fnames[si].clone();
        let final_path = out_dir.join(&fname);
        let tmp_path = out_dir.join(format!(".{fname}.tmp-{pid}"));
        let refs: Vec<&ExportTensor> = idxs.iter().map(|&i| &tensors[i]).collect();
        if let Err(e) = write_safetensors_stream(&tmp_path, &refs, &[("format", "pt")]) {
            let _ = std::fs::remove_file(&tmp_path);
            cleanup_staged(&staged);
            return Err(e);
        }
        staged.push((tmp_path, final_path.clone()));
        for &i in idxs {
            weight_map.push((tensors[i].name().to_string(), fname.clone()));
        }
        written.push(final_path);
    }
    weight_map.sort_by(|a, b| a.0.cmp(&b.0));
    let idx_text = index_text(&weight_map, total_size);
    let idx_path = out_dir.join("model.safetensors.index.json");
    let idx_tmp = out_dir.join(format!(".model.safetensors.index.json.tmp-{pid}"));
    if let Err(e) = std::fs::write(&idx_tmp, idx_text) {
        let _ = std::fs::remove_file(&idx_tmp);
        cleanup_staged(&staged);
        return Err(Error::Io(format!("{}: {e}", idx_path.display())));
    }
    // Shards land under names no existing file uses, so renaming them never touches the old
    // checkpoint (a lone model.safetensors or an index win over them); the single index rename is
    // the commit point, and old shards are deleted only after the new index is in place.
    // Renamed last to first: shard 1 holds embed_tokens (exported first), so if a crash from an
    // Empty directory leaves a partial set that the loader's glob reads, it lacks the embedding
    // and fails to load instead of silently tying a missing lm_head to it
    for (k, (tmp, dst)) in staged.iter().enumerate().rev() {
        if let Err(e) = std::fs::rename(tmp, dst) {
            for (_, done) in &staged[k + 1..] {
                let _ = std::fs::remove_file(done);
            }
            cleanup_staged(&staged);
            let _ = std::fs::remove_file(&idx_tmp);
            return Err(Error::Io(format!("{}: {e}", dst.display())));
        }
    }
    if let Err(e) = std::fs::rename(&idx_tmp, &idx_path) {
        for (_, done) in &staged {
            let _ = std::fs::remove_file(done);
        }
        let _ = std::fs::remove_file(&idx_tmp);
        return Err(Error::Io(format!("{}: {e}", idx_path.display())));
    }
    cleanup_stale_shards(out_dir, &written);
    Ok(written)
}

/// Validate `model` (plus optional `src_dir` passthrough weights) and `out_dir` without writing
/// anything: the tensors to export and the directory's (supported) state.
fn preflight(model: &LlamaModel, src_dir: Option<&Path>, out_dir: &Path, allow_moe: bool) -> Result<(Vec<ExportTensor>, DirState)> {
    preflight_inner(model, src_dir, out_dir, allow_moe, false)
}

fn preflight_inner(
    model: &LlamaModel,
    src_dir: Option<&Path>,
    out_dir: &Path,
    allow_moe: bool,
    allow_attached_adapter: bool,
) -> Result<(Vec<ExportTensor>, DirState)> {
    let src_w = match src_dir {
        Some(d) => match Weights::open_dir(d, model.device) {
            Ok(w) => Some(Rc::new(w)),
            Err(Error::InvalidArgument(_)) => None,
            Err(e) => return Err(e),
        },
        None => None,
    };
    let packed_moe = src_w.as_ref().is_some_and(|w| w.names().any(|n| n.contains(".mlp.switch_mlp.")));
    let mut tensors = export_decoder_tensors(model, src_dir.is_some(), allow_moe, packed_moe, allow_attached_adapter)?;
    if let Some(src) = src_dir {
        append_src_passthrough(model, src, src_w, &mut tensors)?;
    }
    let state = dir_state(out_dir)?;
    ensure_no_unwritten_tensors(out_dir, &tensors, model.device)?;
    Ok((tensors, state))
}

/// Write `model`'s weights (plus any non-decoder tensors present in `src_dir`, such as
/// `model.visual.*` or `mtp.*`) to `out_dir` and copy `config.json` plus any tokenizer, processor,
/// or generation metadata files from `src_dir` so `out_dir` loads directly with `LlamaModel::load`
/// and `examples/generate`. The model, `out_dir`, and the readability of `src_dir` are validated
/// before `out_dir` is created or written. Metadata is staged under temporary names and renamed
/// after the weights commit: an `Error::Io` whose message starts with "weights committed" (or a
/// crash between the weight commit and those renames) leaves the new weights beside some previous
/// metadata files; any other `Err` means the previous checkpoint is unchanged.
pub fn save_checkpoint(model: &LlamaModel, src_dir: impl AsRef<Path>, out_dir: impl AsRef<Path>) -> Result<Vec<PathBuf>> {
    save_checkpoint_inner(model, src_dir.as_ref(), out_dir.as_ref(), false)
}

pub(crate) fn save_checkpoint_merged(model: &LlamaModel, src_dir: &Path, out_dir: &Path) -> Result<Vec<PathBuf>> {
    save_checkpoint_inner(model, src_dir, out_dir, true)
}

fn save_checkpoint_inner(model: &LlamaModel, src_dir: &Path, out_dir: &Path, allow_moe: bool) -> Result<Vec<PathBuf>> {
    if !src_dir.is_dir() {
        return Err(Error::InvalidArgument(format!("{} is not a model directory", src_dir.display())));
    }
    let src_cfg = src_dir.join("config.json");
    if !src_cfg.is_file() {
        return Err(Error::Io(format!("{}: missing config.json", src_cfg.display())));
    }
    let (tensors, state) = preflight(model, Some(src_dir), out_dir, allow_moe)?;
    let same_dir = std::fs::canonicalize(src_dir).ok().zip(std::fs::canonicalize(out_dir).ok()).is_some_and(|(a, b)| a == b);
    // Metadata is copied to temporary names first and renamed (each file atomically) only after
    // the weights commit, so a failure never leaves new metadata beside old weights or a torn file.
    let mut staged: Vec<(PathBuf, PathBuf)> = vec![];
    let drop_staged = |staged: &[(PathBuf, PathBuf)]| {
        for (tmp, _) in staged {
            let _ = std::fs::remove_file(tmp);
        }
    };
    let mut sources: Vec<&str> = vec![];
    if !same_dir {
        // every metadata source must be readable before out_dir is created
        for name in METADATA_FILES {
            let src = src_dir.join(name);
            if src.is_file() {
                std::fs::File::open(&src).map_err(|e| Error::Io(format!("{}: {e}", src.display())))?;
                sources.push(name);
            }
        }
        std::fs::create_dir_all(out_dir).map_err(|e| Error::Io(format!("{}: {e}", out_dir.display())))?;
        let pid = std::process::id();
        for name in sources {
            let src = src_dir.join(name);
            let tmp = out_dir.join(format!(".{name}.tmp-{pid}"));
            if let Err(e) = std::fs::copy(&src, &tmp) {
                let _ = std::fs::remove_file(&tmp);
                drop_staged(&staged);
                return Err(Error::Io(format!("{} -> {}: {e}", src.display(), tmp.display())));
            }
            staged.push((tmp, out_dir.join(name)));
        }
    }
    let written = match save_prepared(out_dir, DEFAULT_SHARD_BYTES, &tensors, &state) {
        Ok(w) => w,
        Err(e) => {
            drop_staged(&staged);
            return Err(e);
        }
    };
    for (k, (tmp, dst)) in staged.iter().enumerate() {
        if let Err(e) = std::fs::rename(tmp, dst) {
            drop_staged(&staged[k..]);
            return Err(Error::Io(format!("weights committed to {}, but installing {} failed: {e}", out_dir.display(), dst.display())));
        }
    }
    Ok(written)
}
