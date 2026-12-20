//! Hugging Face safetensors model directory -> GGUF (F32, F16 or BF16), the way the reference
//! converter writes it, for `LlamaForCausalLM`, `Qwen2ForCausalLM`, `Qwen3ForCausalLM`, the
//! Qwen2/Qwen3 MoE (`Qwen2MoeForCausalLM`, `Qwen3MoeForCausalLM`) and Qwen3.5 hybrid / hybrid-MoE
//! (`Qwen3_5[Moe]ForCausalLM` / `...ForConditionalGeneration`, see `hybrid_moe`) and Mistral Small 4
//! (`Mistral4ForCausalLM`, `Mistral3ForConditionalGeneration` with a `mistral4` text config, see
//! `mistral4`) checkpoints with a byte-level BPE `tokenizer.json`.
//!
//! What is reproduced (docs/QUANTIZE_SAFETENSORS.md, "Safetensors input", has the derivation with
//! the reference converter / `conversion/*.py` / `gguf-py` line references at the GGUF reference
//! 1579b02):
//! - **Tensors**: shards in sorted file-name order (the index's file set, else
//!   `model*.safetensors`), each shard's tensors sorted by name; Hugging Face names mapped to
//!   the GGUF reference's (`model.embed_tokens` -> `token_embd`, `model.layers.N.self_attn.q_proj` ->
//!   `blk.N.attn_q`, ...); `lm_head.weight` becomes `output.weight` when present (a tied
//!   checkpoint has none); `llama` Q/K weights and biases permuted for the GGUF reference's interleaved
//!   RoPE (`LlamaModel.permute`). 1-D tensors, `*_norm.weight` and non-`.weight` tensors
//!   (biases) are F32; the other matrices take the output type: F16 by round to nearest even
//!   (numpy `astype(float16)`), BF16 by round to nearest even, F32 exactly.
//! - **Metadata**, in the converter's order: `general.architecture`, `general.type`,
//!   `general.sampling.*` (from `generation_config.json`), the name keys (`general.name`,
//!   `.basename`, `.finetune`, `.version`, `.size_label`, ..., and the model card's license,
//!   tags, languages, base models and datasets; see [`metadata`]), the `{arch}.*`
//!   hyper-parameters (with transformers' config defaults where the converter relies on them),
//!   `general.file_type`, (llama) `vocab_size` and `rope.dimension_count`,
//!   `general.quantization_version`, then the tokenizer: model `gpt2`,
//!   `tokenizer.ggml.pre` from the converter's fingerprint (SHA-256 of the token ids of its
//!   check text, encoded with this crate's tokenizer.json implementation), tokens, token types,
//!   merges, special token ids, `add_*_token`, chat template, normalizer and clean-spaces flags.
//!
//! Anything outside the supported subset is refused with an error: other architectures, MoE
//! fields on a dense architecture, RoPE scaling, sentencepiece tokenizers, unknown tensors,
//! non-finite weights, and pre-tokenizers whose fingerprint is not llama-bpe, qwen2, qwen35 or pixtral
//! (unless [`ConvertOptions::pre_tokenizer`] names llama-bpe, qwen2, qwen35, deepseek-r1-qwen or pixtral).

use crate::gguf::{GgmlType, Value};
use crate::gguf_write::{GgufWriter, TensorSpec};
use crate::json::{self, Json};
use crate::safetensors::SafeTensors;
use crate::{Device, Error, Result};
use std::path::{Path, PathBuf};

mod hybrid_moe;
mod metadata;
mod mistral4;
mod rope_freqs;
mod tensors;
mod tokenizer;

pub use tensors::Conversion;
pub use tokenizer::{dir_pre_tokenizer_hash, pre_tokenizer_hash};

/// The architectures converted.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum HfArch {
    Llama,
    Qwen2,
    Qwen3,
    Qwen2Moe,
    Qwen3Moe,
    Qwen35,
    Qwen35Moe,
    /// Mistral Small 4 (DeepSeek MLA + fused experts), converted by `mistral4`.
    Mistral4,
}

impl HfArch {
    /// The GGUF `general.architecture`.
    pub fn gguf_name(self) -> &'static str {
        match self {
            HfArch::Llama => "llama",
            HfArch::Qwen2 => "qwen2",
            HfArch::Qwen3 => "qwen3",
            HfArch::Qwen2Moe => "qwen2moe",
            HfArch::Qwen3Moe => "qwen3moe",
            HfArch::Qwen35 => "qwen35",
            HfArch::Qwen35Moe => "qwen35moe",
            HfArch::Mistral4 => "mistral4",
        }
    }

    /// Whether the architecture uses sparse MoE feed-forward layers.
    pub fn is_moe(self) -> bool {
        matches!(self, HfArch::Qwen2Moe | HfArch::Qwen3Moe | HfArch::Qwen35Moe)
    }

    /// Whether the architecture is a Qwen3.5 Gated DeltaNet + gated-attention hybrid.
    pub fn is_hybrid(self) -> bool {
        matches!(self, HfArch::Qwen35 | HfArch::Qwen35Moe)
    }

    /// Whether full-attention layers carry per-head `q_norm` / `k_norm`.
    pub fn has_qk_norm(self) -> bool {
        matches!(self, HfArch::Qwen3 | HfArch::Qwen3Moe | HfArch::Qwen35 | HfArch::Qwen35Moe)
    }
}

/// Options of [`convert_hf_dir`].
#[derive(Clone, Debug)]
pub struct ConvertOptions {
    /// F32, F16 or BF16 for the matrices (`--outtype`).
    pub outtype: GgmlType,
    /// `general.name` (`--model-name`; default: from the model card, `_name_or_path` or the
    /// directory name, as the converter derives it).
    pub name: Option<String>,
    /// `tokenizer.ggml.pre` for a tokenizer whose fingerprint is not one of the GGUF reference's
    /// (`llama-bpe`, `qwen2`, `qwen35`, `deepseek-r1-qwen` or `pixtral`; the converter itself has no such
    /// option and refuses). Ignored
    /// when the fingerprint is known.
    pub pre_tokenizer: Option<String>,
    /// Called with the plan index of each tensor just before [`convert_hf_dir`] reads it (after
    /// the stop check of the previous one): progress reporting, or a deterministic place for a
    /// test to call [`crate::gguf_write::request_interrupt`].
    pub on_tensor: Option<TensorHook>,
}

/// A callback taking a tensor's plan index ([`ConvertOptions::on_tensor`]).
#[derive(Clone)]
pub struct TensorHook(pub std::sync::Arc<dyn Fn(usize) + Send + Sync>);

impl std::fmt::Debug for TensorHook {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("TensorHook")
    }
}

impl ConvertOptions {
    /// Convert to `outtype` with the converter's defaults.
    pub fn new(outtype: GgmlType) -> ConvertOptions {
        ConvertOptions { outtype, name: None, pre_tokenizer: None, on_tensor: None }
    }
}

/// One tensor of the conversion plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlannedTensor {
    pub hf_name: String,
    pub name: String,
    /// GGUF dims (innermost first).
    pub dims: Vec<usize>,
    /// safetensors dtype of the source (`F16`, `BF16`, `F32`).
    pub src_dtype: String,
    pub ty: GgmlType,
}

fn ferr(m: impl std::fmt::Display) -> Error {
    Error::Format(format!("HF conversion: {m}"))
}

fn unsup(m: impl std::fmt::Display) -> Error {
    Error::Unsupported(format!("HF conversion: {m}"))
}

fn read_json(path: &Path) -> Result<Json> {
    let b = std::fs::read(path).map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
    Ok(json::parse_bytes(&b)?)
}

fn read_json_opt(path: &Path) -> Result<Option<Json>> {
    if path.is_file() { read_json(path).map(Some) } else { Ok(None) }
}

/// The architecture of `config.json` (`architectures[0]`).
pub fn hf_arch(cfg: &Json) -> Result<HfArch> {
    let a = cfg.get("architectures").and_then(Json::as_array).and_then(|a| a.first()).and_then(Json::as_str).ok_or_else(|| ferr("config.json has no architectures[0]"))?;
    match a {
        "LlamaForCausalLM" => Ok(HfArch::Llama),
        "Qwen2ForCausalLM" => Ok(HfArch::Qwen2),
        "Qwen3ForCausalLM" => Ok(HfArch::Qwen3),
        "Qwen2MoeForCausalLM" => Ok(HfArch::Qwen2Moe),
        "Qwen3MoeForCausalLM" => Ok(HfArch::Qwen3Moe),
        "Qwen3_5ForCausalLM" | "Qwen3_5ForConditionalGeneration" => Ok(HfArch::Qwen35),
        "Qwen3_5MoeForCausalLM" | "Qwen3_5MoeForConditionalGeneration" => Ok(HfArch::Qwen35Moe),
        _ => Err(unsup(format!(
            "architecture {a:?} (supported: LlamaForCausalLM, Qwen2ForCausalLM, Qwen3ForCausalLM, Qwen2MoeForCausalLM, Qwen3MoeForCausalLM, Qwen3_5[Moe]ForCausalLM/ForConditionalGeneration)"
        ))),
    }
}

/// The safetensors shards in the converter's order, chosen as `Weights::open_dir` does: the files
/// named by `model.safetensors.index.json`'s `weight_map` (sorted, deduplicated) when they all
/// exist, else `model.safetensors`, else every `model*.safetensors`, sorted.
fn shard_paths(dir: &Path) -> Result<Vec<PathBuf>> {
    let index = dir.join("model.safetensors.index.json");
    let from_index: Option<Vec<String>> = if index.is_file() {
        let j = read_json(&index)?;
        let map = j.get("weight_map").and_then(Json::as_object).ok_or_else(|| ferr("index without weight_map"))?;
        let v: Vec<String> = map.iter().map(|(_, f)| f.as_str().map(str::to_string).ok_or_else(|| ferr("weight_map value is not a string"))).collect::<Result<_>>()?;
        // names are validated before any existence check, as the loader does
        if let Some(bad) = v.iter().find(|n| n.contains('/') || n.contains('\\') || n.starts_with('.')) {
            return Err(ferr(format!("weight_map file name {bad:?}")));
        }
        v.iter().all(|n| dir.join(n).exists()).then_some(v)
    } else {
        None
    };
    let mut names: Vec<String> = if let Some(v) = from_index {
        v
    } else if dir.join("model.safetensors").exists() {
        vec!["model.safetensors".to_string()]
    } else {
        std::fs::read_dir(dir)
            .map_err(|e| Error::Io(format!("{}: {e}", dir.display())))?
            .filter_map(|e| e.ok().and_then(|e| e.file_name().to_str().map(str::to_string)))
            .filter(|n| n.starts_with("model") && n.ends_with(".safetensors"))
            .collect()
    };
    names.sort();
    names.dedup();
    if names.is_empty() {
        return Err(Error::InvalidArgument(format!("no model*.safetensors in {}", dir.display())));
    }
    Ok(names.into_iter().map(|n| dir.join(n)).collect())
}

/// The GGUF reference's name of a Hugging Face tensor (`None`: dropped, as the converter drops
/// rotary inverse frequencies).
fn gguf_tensor_name(hf: &str, arch: HfArch, layers: usize) -> Result<Option<String>> {
    if hf.ends_with(".rotary_emb.inv_freq") || hf.ends_with(".attention.masked_bias") || hf.ends_with(".attention.bias") {
        return Ok(None);
    }
    let bad = || unsup(format!("tensor {hf:?} has no GGUF counterpart for {}", arch.gguf_name()));
    let (base, suffix) = hf.rsplit_once('.').ok_or_else(bad)?;
    if suffix != "weight" && suffix != "bias" {
        return Err(bad());
    }
    let top = match base {
        "model.embed_tokens" => Some("token_embd"),
        "model.norm" => Some("output_norm"),
        "lm_head" => Some("output"),
        _ => None,
    };
    if let Some(t) = top {
        return Ok(Some(format!("{t}.{suffix}")));
    }
    let rest = base.strip_prefix("model.layers.").ok_or_else(bad)?;
    let (layer, part) = rest.split_once('.').ok_or_else(bad)?;
    let i = layer.parse::<usize>().ok().filter(|&i| i < layers && layer == i.to_string()).ok_or_else(bad)?;
    let p = match part {
        "input_layernorm" => "attn_norm",
        "self_attn.q_proj" => "attn_q",
        "self_attn.k_proj" => "attn_k",
        "self_attn.v_proj" => "attn_v",
        "self_attn.o_proj" => "attn_output",
        "self_attn.q_norm" if arch.has_qk_norm() => "attn_q_norm",
        "self_attn.k_norm" if arch.has_qk_norm() => "attn_k_norm",
        "post_attention_layernorm" => "ffn_norm",
        "mlp.gate_proj" => "ffn_gate",
        "mlp.up_proj" => "ffn_up",
        "mlp.down_proj" => "ffn_down",
        _ => return Err(bad()),
    };
    Ok(Some(format!("blk.{i}.{p}.{suffix}")))
}

/// The converter's output type for a tensor (`base.py` 1660-1701): F32 for 1-D tensors,
/// `*_norm.weight` and names not ending in `.weight`; else `outtype`.
fn tensor_type(name: &str, n_dims: usize, outtype: GgmlType) -> GgmlType {
    if n_dims <= 1
        || name.ends_with("_norm.weight")
        || !name.ends_with(".weight")
        || name.contains("ffn_gate_inp")
        || name.contains("ssm_conv1d.weight")
    {
        GgmlType::F32
    } else {
        outtype
    }
}

/// Hyper-parameters as the converter reads them (`AutoConfig.from_pretrained(dir).to_dict()`),
/// with transformers 4.57's defaults for the keys it relies on.
struct Hparams {
    layers: usize,
    ctx: u64,
    hidden: usize,
    ff: u64,
    heads: usize,
    kv_heads: usize,
    rope_theta: f64,
    eps: f64,
    /// `{arch}.attention.key_length` / `value_length`, if written.
    head_dim: Option<usize>,
    vocab_size: usize,
    /// Llama `rope_type: "llama3"` parameters (the converter generates `rope_freqs.weight`).
    llama3: Option<rope_freqs::Llama3Rope>,
}

fn hparams(cfg: &Json, arch: HfArch, moe: Option<&crate::moe::MoeConfig>) -> Result<Hparams> {
    let int = |k: &str| cfg.get(k).filter(|v| !v.is_null()).map(|v| v.as_u64().ok_or_else(|| ferr(format!("config.json {k} is not a non-negative integer"))));
    let need = |k: &str| int(k).unwrap_or_else(|| Err(ferr(format!("config.json lacks {k}")))).map(|v| v as usize);
    let float = |k: &str, d: f64| cfg.get(k).filter(|v| !v.is_null()).map_or(Ok(d), |v| v.as_f64().ok_or_else(|| ferr(format!("config.json {k} is not a number"))));
    let rope_theta = float("rope_theta", cfg.get("rope_parameters").and_then(|r| r.get("rope_theta")).and_then(Json::as_f64).unwrap_or(10000.0))?;
    let llama3 = if arch == HfArch::Llama { rope_freqs::llama3_rope(cfg, rope_theta)? } else { None };
    if llama3.is_none() {
        hybrid_moe::check_rope_config(cfg, arch)?;
    }
    if !arch.is_moe() && cfg.get("num_experts").is_some_and(|v| !v.is_null()) {
        return Err(unsup("config.json key \"num_experts\""));
    }
    for k in ["num_local_experts", "n_routed_experts", "layer_norm_eps", "layer_norm_epsilon", "no_rope_layers", "n_layers", "n_layer", "num_layers"] {
        if cfg.get(k).is_some_and(|v| !v.is_null()) {
            return Err(unsup(format!("config.json key {k:?}")));
        }
    }
    if cfg.get("is_causal").and_then(Json::as_bool) == Some(false) || cfg.get("use_bidirectional_attention").and_then(Json::as_bool) == Some(true) {
        return Err(unsup("non-causal attention"));
    }
    let heads = need("num_attention_heads")?;
    let hidden = need("hidden_size")?;
    if heads == 0 || hidden == 0 {
        return Err(ferr("hidden_size and num_attention_heads must be positive"));
    }
    let kv_heads = match (int("num_key_value_heads"), arch) {
        (Some(v), _) => v? as usize,
        (None, HfArch::Llama) => heads,
        // Qwen2Config / Qwen3Config default to 32, not to the head count
        (None, _) => return Err(ferr("config.json lacks num_key_value_heads")),
    };
    let raw_head_dim = int("head_dim").transpose()?.map(|v| v as usize);
    let head_dim = match arch {
        // LlamaConfig always fills head_dim (hidden / heads)
        HfArch::Llama => Some(raw_head_dim.unwrap_or(hidden / heads)),
        HfArch::Qwen2 | HfArch::Qwen2Moe => raw_head_dim,
        // Qwen3 / Qwen3-MoE / Qwen3.5 require head_dim
        HfArch::Qwen3 | HfArch::Qwen3Moe | HfArch::Qwen35 | HfArch::Qwen35Moe => {
            Some(raw_head_dim.ok_or_else(|| ferr("config.json lacks head_dim"))?)
        }
        HfArch::Mistral4 => return Err(unsup("Mistral Small 4 has its own planner")),
    };
    let ctx = match int("max_position_embeddings") {
        Some(v) => v?,
        None => match arch {
            HfArch::Llama => 2048,
            _ => 32768,
        },
    };
    let layers = need("num_hidden_layers")?;
    let ff = match (int("intermediate_size"), moe) {
        (Some(v), _) => v?,
        (None, Some(mc)) if (0..layers).all(|i| mc.is_sparse(i)) => mc.moe_intermediate_size as u64,
        _ => need("intermediate_size")? as u64,
    };
    Ok(Hparams {
        layers,
        ctx,
        hidden,
        ff,
        heads,
        kv_heads,
        rope_theta,
        eps: float("rms_norm_eps", 1e-6)?,
        head_dim,
        vocab_size: need("vocab_size")?,
        llama3,
    })
}

/// `general.sampling.*` from `generation_config.json`, in the converter's order and types.
fn sampling_metadata(dir: &Path) -> Result<Vec<(String, Value)>> {
    let Some(g) = read_json_opt(&dir.join("generation_config.json")).ok().flatten() else { return Ok(vec![]) };
    let mut md = vec![];
    let key = |k: &str| format!("general.sampling.{k}");
    if let Some(s) = g.get("sequence").and_then(Json::as_str) {
        md.push((key("sequence"), Value::String(s.into())));
    }
    let int = |k: &str| g.get(k).and_then(|v| v.as_number()).and_then(|n| n.as_i64()).map(|v| Value::I32(v as i32));
    let flt = |k: &str| g.get(k).and_then(Json::as_f64).map(|v| Value::F32(v as f32));
    let fields: [(&str, Option<Value>); 11] = [
        ("top_k", int("top_k")),
        ("top_p", flt("top_p")),
        ("min_p", flt("min_p")),
        ("xtc_probability", flt("xtc_probability")),
        ("xtc_threshold", flt("xtc_threshold")),
        ("temp", flt("temperature")),
        ("penalty_last_n", int("penalty_last_n")),
        ("penalty_repeat", flt("penalty_repeat").or_else(|| flt("repetition_penalty"))),
        ("mirostat", int("mirostat")),
        ("mirostat_tau", flt("mirostat_tau")),
        ("mirostat_eta", flt("mirostat_eta")),
    ];
    for (k, v) in fields {
        if let Some(v) = v {
            md.push((key(k), v));
        }
    }
    Ok(md)
}
/// Convert the Hugging Face model directory `dir` to a GGUF file at `output`. Returns the
/// plan (tensor names and types). `output` (symlinks resolved) is checked first, and replaced
/// only when the new file is complete (`gguf_write::check_output`): on error an existing
/// `output` is kept.
pub fn convert_hf_dir(dir: &Path, output: &Path, opts: &ConvertOptions) -> Result<Vec<PlannedTensor>> {
    // a stop requested before the call is honoured; whatever the outcome, none outlives the run
    let _end = crate::gguf_write::InterruptScope::enter();
    let out = crate::gguf_write::ReplacingFile::create(output)?;
    // never truncate an input (the shards are memory-mapped: a truncated mapping faults on read)
    if input_files(dir)?.iter().any(|p| std::fs::canonicalize(p).is_ok_and(|p| p == out.target())) {
        return Err(Error::InvalidArgument(format!("output {} is one of the input files", output.display())));
    }
    let c = Conversion::plan(dir, opts)?;
    let specs: Vec<TensorSpec> = c.tensors.iter().map(|t| TensorSpec { name: t.name.clone(), ty: t.ty, dims: t.dims.clone() }).collect();
    // an error midway (a non-finite weight, a full disk) leaves an existing `output` as it was
    out.finish(|file| {
        let mut w = GgufWriter::new(std::io::BufWriter::new(file), &c.metadata, specs)?;
        for i in 0..c.tensors.len() {
            crate::gguf_write::check_interrupt()?;
            if let Some(h) = &opts.on_tensor {
                (h.0)(i);
                crate::gguf_write::check_interrupt()?;
            }
            w.write_tensor(&c.tensor_bytes(i)?)?;
        }
        w.finish()?;
        Ok(())
    })?;
    Ok(c.tensors)
}

/// The files a conversion of `dir` reads: the safetensors shards, then the JSON / model-card
/// files (whether or not they exist).
pub(crate) fn input_files(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut inputs = shard_paths(dir)?;
    inputs.extend(["config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json", "README.md"].iter().map(|n| dir.join(n)));
    Ok(inputs)
}

/// The output type that keeps every source value exactly: F16 if every matrix is F16, BF16 if
/// every one is BF16, else F32.
pub fn lossless_outtype(dir: &Path) -> Result<GgmlType> {
    let mut dts = std::collections::BTreeSet::new();
    for p in shard_paths(dir)? {
        let st = SafeTensors::open(&p, Device::Cpu)?;
        for t in st.tensors().iter().filter(|t| {
            !t.name.starts_with("model.visual.")
                && !t.name.starts_with("visual.")
                && !t.name.starts_with("mtp.")
                && !t.name.starts_with("model.mtp.")
                && !t.name.starts_with("model.language_model.mtp.")
                && (t.shape.len() == 2 || (t.shape.len() == 3 && !t.name.ends_with(".conv1d.weight")))
        }) {
            dts.insert(t.dtype.clone());
        }
    }
    Ok(match dts.iter().map(String::as_str).collect::<Vec<_>>().as_slice() {
        ["F16"] => GgmlType::F16,
        ["BF16"] => GgmlType::BF16,
        _ => GgmlType::F32,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensors::permute_rows;

    #[test]
    fn permute_inverts_unpermute() {
        // 2 heads of 4 rows of 1 byte: rows 0..8
        let raw: Vec<u8> = (0..8).collect();
        let p = permute_rows(&raw, 8, 2).unwrap();
        assert_eq!(p, [0, 2, 1, 3, 4, 6, 5, 7]);
    }

    #[test]
    fn shard_paths_follow_the_loader() {
        let d = crate::tmp_path::TmpPath::dir("rustmlx-shard-paths", "loader");
        let touch = |n: &str| std::fs::write(d.join(n), b"").unwrap();
        let names = || shard_paths(&d).unwrap().iter().map(|p| p.file_name().unwrap().to_str().unwrap().to_string()).collect::<Vec<_>>();
        touch("model-00001-of-00002.safetensors");
        touch("model-00002-of-00002.safetensors");
        assert_eq!(names(), ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]);
        // model.safetensors wins over the glob
        touch("model.safetensors");
        assert_eq!(names(), ["model.safetensors"]);
        // a complete index wins over model.safetensors; an index naming a missing file is ignored
        let idx = |f: &str| std::fs::write(d.join("model.safetensors.index.json"), format!(r#"{{"weight_map":{{"a":"{f}"}}}}"#)).unwrap();
        idx("model-00002-of-00002.safetensors");
        assert_eq!(names(), ["model-00002-of-00002.safetensors"]);
        idx("model-00009-of-00009.safetensors");
        assert_eq!(names(), ["model.safetensors"]);
        // invalid names are refused even when the file they name is missing
        for bad in ["../model.safetensors", "sub\\\\model.safetensors", ".model-1.safetensors", "model/../model-1.safetensors", "model\\\\..\\\\model-1.safetensors"] {
            idx(bad);
            assert!(shard_paths(&d).is_err(), "{bad}");
        }
    }

    #[test]
    fn names() {
        let n = |s: &str, a| gguf_tensor_name(s, a, 2).unwrap();
        assert_eq!(n("model.layers.1.self_attn.q_proj.bias", HfArch::Qwen2).as_deref(), Some("blk.1.attn_q.bias"));
        assert_eq!(n("model.layers.0.self_attn.k_norm.weight", HfArch::Qwen3).as_deref(), Some("blk.0.attn_k_norm.weight"));
        assert_eq!(n("lm_head.weight", HfArch::Llama).as_deref(), Some("output.weight"));
        assert_eq!(n("model.layers.0.self_attn.rotary_emb.inv_freq", HfArch::Llama), None);
        assert!(gguf_tensor_name("model.layers.2.mlp.up_proj.weight", HfArch::Llama, 2).is_err());
        assert!(gguf_tensor_name("model.layers.0.self_attn.q_norm.weight", HfArch::Llama, 2).is_err());
        assert!(gguf_tensor_name("vision.patch_embed.weight", HfArch::Qwen3, 2).is_err());
    }
}
