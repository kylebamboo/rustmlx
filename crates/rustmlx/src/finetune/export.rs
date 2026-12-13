//! Streaming, atomic Hugging Face safetensors checkpoint export for dense `LlamaModel`
//! checkpoints (docs/FP_CONTRACT_FULL_FINETUNE.md).

use super::slots::{check_dense_model, check_exportable_dense_model};
use crate::json;
use crate::nn::{FeedForward, Linear, LlamaModel, Mixer, Projections, RmsNorm, Weights};
use crate::{Array, Dtype, Error, Result};
use std::collections::HashSet;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::rc::Rc;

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

enum ExportTensor {
    Computed {
        name: String,
        array: Array,
    },
    Passthrough {
        name: String,
        dtype: String,
        shape: Vec<usize>,
        nbytes: usize,
        weights: Rc<Weights>,
    },
}

impl ExportTensor {
    fn name(&self) -> &str {
        match self {
            ExportTensor::Computed { name, .. } | ExportTensor::Passthrough { name, .. } => name,
        }
    }

    fn dtype_name(&self) -> &str {
        match self {
            ExportTensor::Computed { array, .. } => dtype_st_name(array.dtype()),
            ExportTensor::Passthrough { dtype, .. } => dtype,
        }
    }

    fn shape(&self) -> &[usize] {
        match self {
            ExportTensor::Computed { array, .. } => array.shape(),
            ExportTensor::Passthrough { shape, .. } => shape,
        }
    }

    fn byte_len(&self) -> Option<u64> {
        match self {
            ExportTensor::Computed { array, .. } => (array.size() as u64).checked_mul(array.dtype().size() as u64),
            ExportTensor::Passthrough { nbytes, .. } => Some(*nbytes as u64),
        }
    }
}

fn push_computed(out: &mut Vec<ExportTensor>, name: String, array: Array) {
    out.push(ExportTensor::Computed { name, array });
}

fn push_norm_export(out: &mut Vec<ExportTensor>, name: String, norm: &RmsNorm) -> Result<()> {
    let w = norm.zc_raw.as_ref().unwrap_or(&norm.weight).try_contiguous()?;
    push_computed(out, name, w);
    Ok(())
}

fn push_linear_export(out: &mut Vec<ExportTensor>, name: &str, l: &Linear) -> Result<()> {
    let Linear::Dense { w, bias } = l else {
        return Err(Error::Unsupported(format!("checkpoint export requires dense weights ({name} is quantised or GGUF)")));
    };
    push_computed(out, format!("{name}.weight"), w.try_contiguous()?);
    if let Some(b) = bias {
        push_computed(out, format!("{name}.bias"), b.try_contiguous()?);
    }
    Ok(())
}

fn push_proj_export(out: &mut Vec<ExportTensor>, names: &[String], p: &Projections) -> Result<()> {
    match p {
        Projections::Separate(ps) => {
            if ps.len() != names.len() {
                return Err(Error::Internal(format!("projection count {} != names {}", ps.len(), names.len())));
            }
            for (name, l) in names.iter().zip(ps) {
                push_linear_export(out, name, l)?;
            }
        }
        Projections::Fused { layer, sizes } => {
            if sizes.len() != names.len() {
                return Err(Error::Internal(format!("fused sizes {} != names {}", sizes.len(), names.len())));
            }
            let Linear::Dense { w, bias } = layer else {
                return Err(Error::Unsupported("checkpoint export requires dense fused weights".into()));
            };
            let total: usize = sizes.iter().sum();
            if w.shape().first().copied() != Some(total) {
                return Err(Error::Internal(format!("fused weight rows {:?} != sum {total}", w.shape())));
            }
            if let Some(b) = bias
                && b.shape() != [total]
            {
                return Err(Error::Internal(format!("fused bias shape {:?} != [{total}]", b.shape())));
            }
            let mut start = 0usize;
            for (name, &n) in names.iter().zip(sizes) {
                push_computed(out, format!("{name}.weight"), w.try_slice(0, start, start + n)?.try_contiguous()?);
                if let Some(b) = bias {
                    push_computed(out, format!("{name}.bias"), b.try_slice(0, start, start + n)?.try_contiguous()?);
                }
                start += n;
            }
        }
    }
    Ok(())
}

fn export_decoder_tensors(
    model: &LlamaModel,
    allow_vl_prefix: bool,
    allow_moe: bool,
    packed_moe: bool,
    allow_attached_adapter: bool,
) -> Result<Vec<ExportTensor>> {
    if allow_moe {
        check_exportable_dense_model(model, allow_vl_prefix, allow_attached_adapter)?;
    } else {
        check_dense_model(model, allow_vl_prefix)?;
    }
    let prefix = &model.decoder_prefix;
    let mut out = vec![];
    push_linear_export(&mut out, &format!("{prefix}embed_tokens"), &model.embed.0)?;
    for (i, b) in model.layers.iter().enumerate() {
        let lp = format!("{prefix}layers.{i}");
        push_norm_export(&mut out, format!("{lp}.input_layernorm.weight"), &b.input_norm)?;
        match &b.mixer {
            Mixer::Attention(a) => {
                let qkv_names = [format!("{lp}.self_attn.q_proj"), format!("{lp}.self_attn.k_proj"), format!("{lp}.self_attn.v_proj")];
                push_proj_export(&mut out, &qkv_names, &a.qkv)?;
                if let Some(n) = &a.q_norm {
                    push_norm_export(&mut out, format!("{lp}.self_attn.q_norm.weight"), n)?;
                }
                if let Some(n) = &a.k_norm {
                    push_norm_export(&mut out, format!("{lp}.self_attn.k_norm.weight"), n)?;
                }
                push_linear_export(&mut out, &format!("{lp}.self_attn.o_proj"), &a.o)?;
            }
            Mixer::Linear(la) => {
                let proj_names = [
                    format!("{lp}.linear_attn.in_proj_qkv"),
                    format!("{lp}.linear_attn.in_proj_z"),
                    format!("{lp}.linear_attn.in_proj_b"),
                    format!("{lp}.linear_attn.in_proj_a"),
                ];
                push_proj_export(&mut out, &proj_names, &la.proj)?;
                push_computed(&mut out, format!("{lp}.linear_attn.conv1d.weight"), la.conv_w.try_reshape(&la.conv_file_shape)?.try_contiguous()?);
                push_computed(&mut out, format!("{lp}.linear_attn.dt_bias"), la.dt_bias_raw.try_contiguous()?);
                let a_log = la.a_log.as_ref().ok_or_else(|| Error::Unsupported(format!("layer {i} linear_attn has no A_log")))?;
                push_computed(&mut out, format!("{lp}.linear_attn.A_log"), a_log.try_contiguous()?);
                push_computed(&mut out, format!("{lp}.linear_attn.norm.weight"), la.norm_w.try_contiguous()?);
                push_linear_export(&mut out, &format!("{lp}.linear_attn.out_proj"), &la.out)?;
            }
        }
        push_norm_export(&mut out, format!("{lp}.post_attention_layernorm.weight"), &b.post_attn_norm)?;
        match &b.mlp {
            FeedForward::Dense(mlp) => {
                let gu_names = [format!("{lp}.mlp.gate_proj"), format!("{lp}.mlp.up_proj")];
                push_proj_export(&mut out, &gu_names, &mlp.gate_up)?;
                push_linear_export(&mut out, &format!("{lp}.mlp.down_proj"), &mlp.down)?;
            }
            FeedForward::Moe(moe) => {
                push_linear_export(&mut out, &format!("{lp}.mlp.gate"), &moe.router)?;
                let exs = [("gate_proj", &moe.gate), ("up_proj", &moe.up), ("down_proj", &moe.down)];
                if packed_moe {
                    for (en, ex) in exs {
                        let crate::moe::Experts::Dense { w } = ex else {
                            return Err(Error::Unsupported(format!("checkpoint export requires dense experts ({lp}.mlp.switch_mlp.{en})")));
                        };
                        push_computed(&mut out, format!("{lp}.mlp.switch_mlp.{en}.weight"), w.try_contiguous()?);
                    }
                } else {
                    let num_e = moe.gate.num_experts();
                    for e in 0..num_e {
                        for (en, ex) in exs {
                            let crate::moe::Experts::Dense { w } = ex else {
                                return Err(Error::Unsupported(format!("checkpoint export requires dense experts ({lp}.mlp.experts.{e}.{en})")));
                            };
                            let (rows, cols) = (w.shape()[1], w.shape()[2]);
                            let sl = w.try_slice(0, e, e + 1)?.try_reshape(&[rows, cols])?.try_contiguous()?;
                            push_computed(&mut out, format!("{lp}.mlp.experts.{e}.{en}.weight"), sl);
                        }
                    }
                }
                if let Some(sh) = &moe.shared {
                    let sgu = [format!("{lp}.mlp.shared_expert.gate_proj"), format!("{lp}.mlp.shared_expert.up_proj")];
                    push_proj_export(&mut out, &sgu, &sh.mlp.gate_up)?;
                    push_linear_export(&mut out, &format!("{lp}.mlp.shared_expert.down_proj"), &sh.mlp.down)?;
                    if let Some(g) = &sh.gate {
                        push_linear_export(&mut out, &format!("{lp}.mlp.shared_expert_gate"), g)?;
                    }
                }
            }
        }
    }
    push_norm_export(&mut out, format!("{prefix}norm.weight"), &model.norm)?;
    if let Some(h) = &model.lm_head {
        push_linear_export(&mut out, &model.lm_head_prefix, h)?;
    }
    Ok(out)
}

/// Append any non-decoder tensors present in `src_dir` (e.g. `model.visual.*`, `mtp.*`) after
/// `tensors` in sorted name order. Required when `model.config.language_model_prefix` is `true`.
/// Note: when an `mlx-lm` `switch_mlp` source directory is exported to standard HF `experts.{e}.*`
/// (or vice versa), any superseded MoE expert keys from `src_dir` are excluded automatically.
fn append_src_passthrough(
    model: &LlamaModel,
    src_dir: &Path,
    src_w: Option<Rc<Weights>>,
    tensors: &mut Vec<ExportTensor>,
) -> Result<()> {
    if let Ok(cfg_bytes) = std::fs::read(src_dir.join("config.json"))
        && let Ok(j) = json::parse_bytes(&cfg_bytes)
        && (j.get("quantization").is_some()
            || j.get("quantization_config").is_some()
            || j.get("text_config").is_some_and(|t| t.get("quantization").is_some() || t.get("quantization_config").is_some()))
    {
        return Err(Error::Unsupported(format!(
            "{}: source directory config.json declares quantised weights; pass the dense safetensors source directory",
            src_dir.display()
        )));
    }
    let Some(src_w) = src_w else {
        if model.config.language_model_prefix {
            return Err(Error::Unsupported(format!(
                "{}: multimodal language_model_prefix checkpoint export requires source .safetensors weights in src_dir so non-decoder weights are preserved",
                src_dir.display()
            )));
        }
        return Ok(());
    };
    let want_embed = format!("{}embed_tokens.weight", model.decoder_prefix);
    if !src_w.contains(&want_embed) {
        return Err(Error::InvalidArgument(format!("{}: source weights do not contain {want_embed:?}", src_dir.display())));
    }
    for qp in [
        format!("{}embed_tokens.scales", model.decoder_prefix),
        format!("{}embed_tokens.biases", model.decoder_prefix),
        format!("{}.scales", model.lm_head_prefix),
        format!("{}.biases", model.lm_head_prefix),
    ] {
        if src_w.contains(&qp) {
            return Err(Error::Unsupported(format!(
                "{}: source directory contains quantisation plane {qp:?}; pass the dense safetensors source directory",
                src_dir.display()
            )));
        }
    }
    let exported: HashSet<String> = tensors.iter().map(|t| t.name().to_string()).collect();
    let dec_layers = format!("{}layers.", model.decoder_prefix);
    let mut extra_names: Vec<String> = src_w
        .names()
        .filter(|n| !exported.contains(*n) && !n.starts_with(&dec_layers) && *n != format!("{}norm.weight", model.decoder_prefix) && *n != format!("{}.weight", model.lm_head_prefix))
        .map(str::to_string)
        .collect();
    extra_names.sort();
    for name in extra_names {
        let info = src_w.file_entry(&name).ok_or_else(|| Error::Format(format!("{}: missing header entry for {name:?}", src_dir.display())))?;
        tensors.push(ExportTensor::Passthrough {
            name,
            dtype: info.dtype.clone(),
            shape: info.shape.clone(),
            nbytes: info.end - info.begin,
            weights: Rc::clone(&src_w),
        });
    }
    Ok(())
}

fn dtype_st_name(dt: Dtype) -> &'static str {
    match dt {
        Dtype::F32 => "F32",
        Dtype::F16 => "F16",
        Dtype::BF16 => "BF16",
        Dtype::U32 => "U32",
    }
}

/// Stream `tensors` into `tmp_path` one tensor at a time (header first from metadata, then each
/// tensor evaluated or copied directly to `BufWriter<File>` so peak RAM is ~1 tensor rather than
/// 4x the shard size).
fn write_safetensors_stream(tmp_path: &Path, tensors: &[&ExportTensor], metadata: &[(&str, &str)]) -> Result<()> {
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
fn ensure_no_unwritten_tensors(out_dir: &Path, exported: &[ExportTensor], device: crate::Device) -> Result<()> {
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
fn cleanup_stale_shards(out_dir: &Path, written: &[PathBuf]) {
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

/// The `out_dir` states a save supports, each with a crash-safe transition to the new checkpoint
/// (docs/FP_CONTRACT_FULL_FINETUNE.md, "Crash safety").
#[derive(Debug, PartialEq, Eq)]
enum DirState {
    /// Absent, or no `model*.safetensors` and no index.
    Empty,
    /// One `model.safetensors` and no index.
    Single,
    /// A complete `model.safetensors.index.json` and exactly the shards it names.
    Indexed,
}

const INDEX_FILE: &str = "model.safetensors.index.json";

/// Classify `out_dir`, refusing every state outside the crash-safety guarantee: weight files
/// without an index (other than a lone `model.safetensors`), an unreadable or stale index, an
/// index naming `model.safetensors` or an invalid file name, or weight files the index does not
/// name.
fn dir_state(out_dir: &Path) -> Result<DirState> {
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
fn index_text(weight_map: &[(String, String)], total_size: u64) -> String {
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

/// Shard file names for an `n`-shard save: the standard `model-0000i-of-0000n.safetensors` when
/// none of them exists in `out_dir`, else the same names with a fresh generation suffix
/// (`model-0000i-of-0000n-g<id>.safetensors`) so no existing file is ever overwritten.
fn shard_file_names(out_dir: &Path, n: usize) -> Result<Vec<String>> {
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

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;
    use crate::Device;

    fn tmp(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("rustmlx-export-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn arr(v: f32) -> Array {
        Array::from_slice(&[v, v], &[2], Device::Cpu).unwrap()
    }

    fn index(d: &Path, files: &[&str]) {
        let map: Vec<(String, String)> = files.iter().enumerate().map(|(i, f)| (format!("t{i}"), f.to_string())).collect();
        std::fs::write(d.join(INDEX_FILE), index_text(&map, 0)).unwrap();
    }

    fn touch(d: &Path, f: &str) {
        crate::safetensors::save(d.join(f), &[("a", &arr(1.0))], &[]).unwrap();
    }

    fn refused(d: &Path) -> bool {
        matches!(dir_state(d), Err(Error::Unsupported(_)))
    }

    /// The supported states (docs/FP_CONTRACT_FULL_FINETUNE.md, "Crash safety")
    #[test]
    fn supported_dir_states() {
        let d = tmp("state-ok");
        assert_eq!(dir_state(&d.join("absent")).unwrap(), DirState::Empty);
        std::fs::write(d.join("config.json"), b"{}").unwrap();
        assert_eq!(dir_state(&d).unwrap(), DirState::Empty);
        touch(&d, "model.safetensors");
        assert_eq!(dir_state(&d).unwrap(), DirState::Single);
        std::fs::remove_file(d.join("model.safetensors")).unwrap();
        touch(&d, "model-00001-of-00002.safetensors");
        touch(&d, "model-00002-of-00002.safetensors");
        index(&d, &["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]);
        assert_eq!(dir_state(&d).unwrap(), DirState::Indexed);
        // hidden temporaries are not weight files
        std::fs::write(d.join(".model-00001-of-00002.safetensors.tmp-1"), b"").unwrap();
        assert_eq!(dir_state(&d).unwrap(), DirState::Indexed);
        let _ = std::fs::remove_dir_all(&d);
    }

    /// Every other state is refused before anything is written
    #[test]
    fn unsupported_dir_states_are_refused() {
        // mlx-lm style shards without an index (the loader globs them)
        let d = tmp("state-glob");
        touch(&d, "model-00001-of-00002.safetensors");
        touch(&d, "model-00002-of-00002.safetensors");
        assert!(refused(&d));
        // a stale index next to model.safetensors: the new standard shard names could complete it
        let d2 = tmp("state-stale");
        touch(&d2, "model.safetensors");
        index(&d2, &["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]);
        assert!(refused(&d2));
        // a complete index plus a model.safetensors or a shard it does not name
        let d3 = tmp("state-extra");
        touch(&d3, "model-00001-of-00001.safetensors");
        index(&d3, &["model-00001-of-00001.safetensors"]);
        touch(&d3, "model.safetensors");
        assert!(refused(&d3));
        std::fs::remove_file(d3.join("model.safetensors")).unwrap();
        touch(&d3, "model-old.safetensors");
        assert!(refused(&d3));
        // an index naming model.safetensors, a path, a hidden or a non-model file
        for bad in ["model.safetensors", "sub/model-1.safetensors", ".model-1.safetensors", "weights.safetensors", "model/../model-1.safetensors", "model\\..\\model-1.safetensors"] {
            let d4 = tmp("state-names");
            touch(&d4, "model.safetensors");
            index(&d4, &[bad]);
            assert!(refused(&d4), "{bad}");
            let _ = std::fs::remove_dir_all(&d4);
        }
        // an unreadable index
        let d5 = tmp("state-bad-index");
        std::fs::write(d5.join(INDEX_FILE), b"{not json").unwrap();
        assert!(refused(&d5));
        std::fs::write(d5.join(INDEX_FILE), br#"{"weight_map":{"a":1}}"#).unwrap();
        assert!(refused(&d5));
        for x in [d, d2, d3, d5] {
            let _ = std::fs::remove_dir_all(&x);
        }
    }

    #[test]
    fn stale_shard_cleanup_is_best_effort() {
        let d = tmp("cleanup");
        let keep = d.join("model-00001-of-00001.safetensors");
        std::fs::write(&keep, b"").unwrap();
        std::fs::write(d.join("model-old.safetensors"), b"").unwrap();
        // a stale "shard" that cannot be removed as a file (a directory) is skipped, not an error
        std::fs::create_dir_all(d.join("model-dir.safetensors")).unwrap();
        cleanup_stale_shards(&d, std::slice::from_ref(&keep));
        assert!(keep.exists() && !d.join("model-old.safetensors").exists() && d.join("model-dir.safetensors").exists());
        cleanup_stale_shards(&d.join("missing"), &[]);
        let _ = std::fs::remove_dir_all(&d);
    }
}
