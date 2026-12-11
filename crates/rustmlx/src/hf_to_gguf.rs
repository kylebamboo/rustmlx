//! Hugging Face safetensors model directory -> GGUF (F32, F16 or BF16), the way llama.cpp's
//! `convert_hf_to_gguf.py` writes it, for dense `LlamaForCausalLM`, `Qwen2ForCausalLM` and
//! `Qwen3ForCausalLM` checkpoints with a byte-level BPE `tokenizer.json`.
//!
//! What is reproduced (docs/QUANTIZE.md, "Safetensors input", has the derivation with
//! `convert_hf_to_gguf.py` / `conversion/*.py` / `gguf-py` line references at llama.cpp
//! 1579b02):
//! - **Tensors**: shards in sorted file-name order (the index's file set, else
//!   `model*.safetensors`), each shard's tensors sorted by name; Hugging Face names mapped to
//!   llama.cpp's (`model.embed_tokens` -> `token_embd`, `model.layers.N.self_attn.q_proj` ->
//!   `blk.N.attn_q`, ...); `lm_head.weight` becomes `output.weight` when present (a tied
//!   checkpoint has none); `llama` Q/K weights and biases permuted for llama.cpp's interleaved
//!   RoPE (`LlamaModel.permute`). 1-D tensors, `*_norm.weight` and non-`.weight` tensors
//!   (biases) are F32; the other matrices take the output type: F16 by round to nearest even
//!   (numpy `astype(float16)`), BF16 by round to nearest even, F32 exactly.
//! - **Metadata**, in the converter's order: `general.architecture`, `general.type`,
//!   `general.sampling.*` (from `generation_config.json`), `general.name`,
//!   `general.size_label`, the `{arch}.*` hyper-parameters (with transformers' config defaults
//!   where the converter relies on them), `general.file_type`, (llama) `vocab_size` and
//!   `rope.dimension_count`, `general.quantization_version`, then the tokenizer: model `gpt2`,
//!   `tokenizer.ggml.pre` from the converter's fingerprint (SHA-256 of the token ids of its
//!   check text, encoded with this crate's tokenizer.json implementation), tokens, token types,
//!   merges, special token ids, `add_*_token`, chat template, normalizer and clean-spaces flags.
//!
//! What is not: the model-card (`README.md`) and `_name_or_path` metadata heuristics, and the
//! directory-name heuristics beyond `general.name` (a directory name with size/version/finetune
//! parts makes the converter write `general.basename`, `general.size_label`, ... from it; we
//! write the name and the size label from the parameter count). Anything outside the supported
//! subset is refused with an error: other architectures, MoE, RoPE scaling, sentencepiece
//! tokenizers, unknown tensors, non-finite weights, pre-tokenizers other than llama-bpe/qwen2.

use crate::gguf::{ArrayValue, GgmlType, Value};
use crate::gguf_write::{GgufWriter, TensorSpec};
use crate::json::{self, Json};
use crate::safetensors::SafeTensors;
use crate::tokenizer::Tokenizer;
use crate::{Device, Error, Result};
use std::path::{Path, PathBuf};

/// The architectures converted.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum HfArch {
    Llama,
    Qwen2,
    Qwen3,
}

impl HfArch {
    /// The GGUF `general.architecture`.
    pub fn gguf_name(self) -> &'static str {
        match self {
            HfArch::Llama => "llama",
            HfArch::Qwen2 => "qwen2",
            HfArch::Qwen3 => "qwen3",
        }
    }
}

/// Options of [`convert_hf_dir`].
#[derive(Clone, Debug)]
pub struct ConvertOptions {
    /// F32, F16 or BF16 for the matrices (`--outtype`).
    pub outtype: GgmlType,
    /// `general.name` (default: the directory name, title-cased as the converter does).
    pub name: Option<String>,
    /// `tokenizer.ggml.pre` for a tokenizer whose fingerprint is not one of llama.cpp's
    /// (`llama-bpe` or `qwen2`; the converter itself has no such option and refuses). Ignored
    /// when the fingerprint is known.
    pub pre_tokenizer: Option<String>,
}

impl ConvertOptions {
    /// Convert to `outtype` with the converter's defaults.
    pub fn new(outtype: GgmlType) -> ConvertOptions {
        ConvertOptions { outtype, name: None, pre_tokenizer: None }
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
        _ => Err(unsup(format!("architecture {a:?} (supported: LlamaForCausalLM, Qwen2ForCausalLM, Qwen3ForCausalLM)"))),
    }
}

/// The safetensors shards in the converter's order: the files named by
/// `model.safetensors.index.json`'s `weight_map` (sorted, deduplicated), else every
/// `model*.safetensors`, sorted.
fn shard_paths(dir: &Path) -> Result<Vec<PathBuf>> {
    let index = dir.join("model.safetensors.index.json");
    let mut names: Vec<String> = if index.is_file() {
        let j = read_json(&index)?;
        let map = j.get("weight_map").and_then(Json::as_object).ok_or_else(|| ferr("index without weight_map"))?;
        map.iter().map(|(_, f)| f.as_str().map(str::to_string).ok_or_else(|| ferr("weight_map value is not a string"))).collect::<Result<_>>()?
    } else {
        std::fs::read_dir(dir)
            .map_err(|e| Error::Io(format!("{}: {e}", dir.display())))?
            .filter_map(|e| e.ok().and_then(|e| e.file_name().to_str().map(str::to_string)))
            .filter(|n| n.starts_with("model") && n.ends_with(".safetensors"))
            .collect()
    };
    names.sort();
    names.dedup();
    if let Some(bad) = names.iter().find(|n| n.contains('/') || n.contains('\\') || n.starts_with('.')) {
        return Err(ferr(format!("weight_map file name {bad:?}")));
    }
    if names.is_empty() {
        return Err(Error::InvalidArgument(format!("no model*.safetensors in {}", dir.display())));
    }
    Ok(names.into_iter().map(|n| dir.join(n)).collect())
}

/// llama.cpp's name of a Hugging Face tensor (`None`: dropped, as the converter drops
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
        "self_attn.q_norm" if arch == HfArch::Qwen3 => "attn_q_norm",
        "self_attn.k_norm" if arch == HfArch::Qwen3 => "attn_k_norm",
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
    if n_dims <= 1 || name.ends_with("_norm.weight") || !name.ends_with(".weight") { GgmlType::F32 } else { outtype }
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
}

fn hparams(cfg: &Json, arch: HfArch) -> Result<Hparams> {
    let int = |k: &str| cfg.get(k).filter(|v| !v.is_null()).map(|v| v.as_u64().ok_or_else(|| ferr(format!("config.json {k} is not a non-negative integer"))));
    let need = |k: &str| int(k).unwrap_or_else(|| Err(ferr(format!("config.json lacks {k}")))).map(|v| v as usize);
    let float = |k: &str, d: f64| cfg.get(k).filter(|v| !v.is_null()).map_or(Ok(d), |v| v.as_f64().ok_or_else(|| ferr(format!("config.json {k} is not a number"))));
    for k in ["rope_scaling", "rope_parameters"] {
        if let Some(r) = cfg.get(k).filter(|v| !v.is_null()) {
            let only_theta = r.as_object().is_some_and(|o| o.iter().all(|(k, v)| k == "rope_theta" || (k == "rope_type" && v.as_str() == Some("default"))));
            if !only_theta {
                return Err(unsup(format!("{k} {} (RoPE scaling is not converted)", r.to_json())));
            }
        }
    }
    for k in ["num_local_experts", "num_experts", "n_routed_experts", "layer_norm_eps", "layer_norm_epsilon", "no_rope_layers", "n_layers", "n_layer", "num_layers"] {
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
        HfArch::Qwen2 => raw_head_dim,
        // Qwen3Config defaults head_dim to 128
        HfArch::Qwen3 => Some(raw_head_dim.ok_or_else(|| ferr("config.json lacks head_dim"))?),
    };
    let ctx = match int("max_position_embeddings") {
        Some(v) => v?,
        None => match arch {
            HfArch::Llama => 2048,
            _ => 32768,
        },
    };
    Ok(Hparams {
        layers: need("num_hidden_layers")?,
        ctx,
        hidden,
        ff: need("intermediate_size")? as u64,
        heads,
        kv_heads,
        rope_theta: float("rope_theta", cfg.get("rope_parameters").and_then(|r| r.get("rope_theta")).and_then(Json::as_f64).unwrap_or(10000.0))?,
        eps: float("rms_norm_eps", 1e-6)?,
        head_dim,
        vocab_size: need("vocab_size")?,
    })
}

/// `Metadata.id_to_title`: `-` becomes a space; all-lower-case words are title-cased unless
/// they look like a version (`v1.2`) or start with a digit.
fn id_to_title(s: &str) -> String {
    let is_version = |w: &str| {
        let v = w.strip_prefix('v').filter(|r| !r.is_empty() && r.split('.').all(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit())));
        v.is_some() || w.chars().next().is_some_and(|c| c.is_ascii_digit())
    };
    let title = |w: &str| {
        // str.title(): upper-case the first letter of each run of letters
        let mut out = String::new();
        let mut prev_alpha = false;
        for c in w.chars() {
            if c.is_alphabetic() {
                if prev_alpha { out.extend(c.to_lowercase()) } else { out.extend(c.to_uppercase()) }
                prev_alpha = true;
            } else {
                out.push(c);
                prev_alpha = false;
            }
        }
        out
    };
    let is_lower = |w: &str| w.chars().any(char::is_alphabetic) && !w.chars().any(char::is_uppercase);
    s.trim().replace('-', " ").split_whitespace().map(|w| if is_lower(w) && !is_version(w) { title(w) } else { w.to_string() }).collect::<Vec<_>>().join(" ")
}

/// `gguf.utility.model_weight_count_rounded_notation(n, min_digits=2)`.
fn size_label(n: u64) -> String {
    let nf = n as f64;
    let (x, suffix) = if nf > 1e12 {
        (nf * 1e-12, "T")
    } else if nf > 1e9 {
        (nf * 1e-9, "B")
    } else if nf > 1e6 {
        (nf * 1e-6, "M")
    } else {
        (nf * 1e-3, "K")
    };
    // Python round() is round-half-even; str(int).lstrip('0')
    let r = x.round_ties_even() as u64;
    let digits = if r == 0 { 0 } else { r.to_string().len() };
    let fix = 2usize.saturating_sub(digits);
    format!("{x:.fix$}{suffix}")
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

// ---- tokenizer ---------------------------------------------------------------------------

/// The converter's pre-tokenizer check text (`get_vocab_base_pre`).
const CHKTXT: &str = "\n \n\n \n\n\n \t \t\t \t\n  \n   \n    \n     \n🚀 (normal) 😶\u{200d}🌫️ (multiple emojis concatenated) ✅ 🦙🦙 3 33 333 3333 33333 333333 3333333 33333333 3.3 3..3 3...3 កាន់តែពិសេសអាច😁 ?我想在apple工作1314151天～ ------======= нещо на Български ''''''```````\"\"\"\"......!!!!!!?????? I've been 'told he's there, 'RE you sure? 'M not sure I'll make it, 'D you like some tea? We'Ve a'lL";

/// Fingerprints of the supported families (`conversion/base.py` `get_vocab_base_pre`).
const PRE_HASHES: [(&str, &str); 4] = [
    ("0ef9807a4087ebef797fc749390439009c3b9eda9ad1a097abbe738f486c01e5", "llama-bpe"),
    ("e636dc30a262dcc0d8c323492e32ae2b70728f4df7dfe9737d9f920a282b8aea", "qwen2"),
    ("d4540891389ea895b53b399da6ac824becc30f2fba0e9ddbb98f92e55ca0e97c", "qwen2"),
    ("6e040dfe72e4b85855588c53acf4909ac4e98e55bc3a33cd7db499180dc42a78", "qwen2"),
];

/// The converter's fingerprint of a tokenizer: SHA-256 of Python's `str()` of the token ids
/// of [`CHKTXT`] (encoded with special tokens, as `tokenizer.encode` does by default).
pub fn pre_tokenizer_hash(tok: &Tokenizer) -> Result<String> {
    let ids = tok.encode(CHKTXT, true)?;
    let repr = format!("[{}]", ids.iter().map(u32::to_string).collect::<Vec<_>>().join(", "));
    Ok(crate::sha256::sha256_hex(repr.as_bytes()))
}

/// `does_token_look_special`.
fn looks_special(t: &str) -> bool {
    matches!(t, "<pad>" | "<mask>" | "<2mass>" | "[@BOS@]")
        || (t.starts_with("<|") && t.ends_with("|>"))
        || (t.starts_with("<｜") && t.ends_with("｜>"))
        || (t.starts_with("<unused") && t.ends_with('>'))
}

struct AddedTok {
    id: u32,
    content: String,
    special: bool,
    normalized: bool,
}

/// The tokenizer metadata, in the converter's order (`_set_vocab_gpt2` + `SpecialVocab`).
fn tokenizer_metadata(dir: &Path, arch: HfArch, vocab_size: usize, cfg: &Json, pre_override: Option<&str>) -> Result<Vec<(String, Value)>> {
    if dir.join("tokenizer.model").exists() {
        return Err(unsup("a sentencepiece tokenizer.model (only tokenizer.json byte-level BPE is converted)"));
    }
    let tj_path = dir.join("tokenizer.json");
    let tj = read_json(&tj_path)?;
    let model = tj.get("model").ok_or_else(|| ferr("tokenizer.json has no model"))?;
    if model.get("type").and_then(Json::as_str) != Some("BPE") {
        return Err(unsup("tokenizer.json model is not BPE"));
    }
    if arch == HfArch::Llama {
        // LlamaHfVocab takes byte-fallback BPE with a Sequence decoder (Llama 2 style)
        let is_llama3 = model.get("ignore_merges").and_then(Json::as_bool) == Some(true) && model.get("byte_fallback").and_then(Json::as_bool) == Some(false);
        let hf = model.get("byte_fallback").and_then(Json::as_bool) == Some(true) && tj.get("decoder").and_then(|d| d.get("type")).and_then(Json::as_str) == Some("Sequence");
        if !is_llama3 && hf {
            return Err(unsup("a byte-fallback (sentencepiece-style) llama tokenizer"));
        }
        // without it, AutoTokenizer picks LlamaTokenizerFast, which adds a default "<unk>"
        let class = read_json_opt(&dir.join("tokenizer_config.json"))?.and_then(|t| t.get("tokenizer_class").and_then(Json::as_str).map(str::to_string));
        if class.as_deref() != Some("PreTrainedTokenizerFast") {
            return Err(unsup(format!("llama tokenizer_class {class:?} (Llama 3 checkpoints declare PreTrainedTokenizerFast)")));
        }
    }
    let tok = Tokenizer::from_file(&tj_path)?;
    let mut added = vec![];
    for a in tj.get("added_tokens").and_then(Json::as_array).unwrap_or(&[]) {
        let id = a.get("id").and_then(Json::as_u64).and_then(|v| u32::try_from(v).ok()).ok_or_else(|| ferr("added token without an id"))?;
        let content = a.get("content").and_then(Json::as_str).ok_or_else(|| ferr("added token without content"))?.to_string();
        added.push(AddedTok { id, content, special: a.get("special").and_then(Json::as_bool).unwrap_or(false), normalized: a.get("normalized").and_then(Json::as_bool).unwrap_or(true) });
    }
    // id -> token text (the vocabulary with added tokens)
    let vocab = model.get("vocab").and_then(Json::as_object).ok_or_else(|| ferr("tokenizer.json model has no vocab"))?;
    let mut by_id: std::collections::BTreeMap<u32, &str> = std::collections::BTreeMap::new();
    for (t, id) in vocab {
        let id = id.as_u64().and_then(|v| u32::try_from(v).ok()).ok_or_else(|| ferr(format!("vocab id of {t:?}")))?;
        if by_id.insert(id, t).is_some_and(|o| o != t) {
            return Err(unsup(format!("vocabulary id {id} has two tokens")));
        }
    }
    for a in &added {
        if by_id.insert(a.id, &a.content).is_some_and(|o| o != a.content) {
            return Err(unsup(format!("added token {:?} reuses id {}", a.content, a.id)));
        }
    }
    if by_id.keys().next_back().is_some_and(|&m| m as usize >= vocab_size) {
        return Err(ferr(format!("tokenizer ids reach past vocab_size {vocab_size}")));
    }
    let hash = pre_tokenizer_hash(&tok)?;
    let pre = match (PRE_HASHES.iter().find(|(h, _)| *h == hash), pre_override) {
        (Some((_, p)), _) => *p,
        (None, Some(p @ ("llama-bpe" | "qwen2"))) => p,
        (None, Some(p)) => return Err(Error::InvalidArgument(format!("pre-tokenizer {p:?} (llama-bpe or qwen2)"))),
        (None, None) => return Err(unsup(format!("pre-tokenizer fingerprint {hash} is not llama.cpp's llama-bpe or qwen2"))),
    };
    let mut tokens = Vec::with_capacity(vocab_size);
    let mut types = Vec::with_capacity(vocab_size);
    for i in 0..vocab_size as u32 {
        let Some(&t) = by_id.get(&i) else {
            tokens.push(format!("[PAD{i}]"));
            types.push(5);
            continue;
        };
        let mut t = t.to_string();
        if added.iter().any(|a| a.content == t) {
            let a = added.iter().find(|a| a.id == i).ok_or_else(|| unsup(format!("token {t:?} is an added token's text under another id")))?;
            if !a.normalized {
                t = tok.decode(&tok.encode(&t, false)?, false)?;
            }
            if a.special || looks_special(&t) {
                types.push(3);
            } else {
                t = t.replace('▁', " ");
                types.push(4);
            }
        } else {
            types.push(1);
        }
        tokens.push(t);
    }
    let mut md: Vec<(String, Value)> = vec![
        ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
        ("tokenizer.ggml.pre".into(), Value::String(pre.into())),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(tokens))),
        ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(types))),
    ];
    md.extend(special_vocab(dir, &tj, &added, cfg)?);
    Ok(md)
}

/// `gguf.SpecialVocab(dir, load_merges=True).add_to_gguf()` for byte-level BPE tokenizers.
fn special_vocab(dir: &Path, tj: &Json, added: &[AddedTok], cfg: &Json) -> Result<Vec<(String, Value)>> {
    const TYPES: [&str; 7] = ["bos", "eos", "unk", "sep", "pad", "cls", "mask"];
    let mut md = vec![];
    // merges: strings as-is; pairs joined by a space, spaces inside a part as U+0120
    let merges: Vec<String> = match tj.get("model").and_then(|m| m.get("merges")).and_then(Json::as_array) {
        Some(m) if !m.is_empty() => m
            .iter()
            .map(|e| match (e.as_str(), e.as_array()) {
                (Some(s), _) => Ok(s.to_string()),
                (None, Some([a, b])) => {
                    let part = |p: &Json| p.as_str().map(|s| s.replace(' ', "\u{120}")).ok_or_else(|| ferr("merge part is not a string"));
                    Ok(format!("{} {}", part(a)?, part(b)?))
                }
                _ => Err(ferr("unknown tokenizer merges format")),
            })
            .collect::<Result<_>>()?,
        _ => vec![],
    };
    if !merges.is_empty() {
        md.push(("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(merges))));
    }
    let mut tc = read_json_opt(&dir.join("tokenizer_config.json"))?;
    let tc_str = |tc: &Option<Json>, k: &str| -> Option<String> {
        let e = tc.as_ref()?.get(k)?;
        e.as_str().map(str::to_string).or_else(|| e.get("content").and_then(Json::as_str).map(str::to_string))
    };
    // ordered maps (insertion order matters)
    let mut add_special: Vec<(String, bool)> = vec![];
    let set_add = |v: &mut Vec<(String, bool)>, k: &str, b: bool, overwrite: bool| match v.iter_mut().find(|(t, _)| t == k) {
        Some(e) if overwrite => e.1 = b,
        Some(_) => {}
        None => v.push((k.to_string(), b)),
    };
    let special_bos = tc_str(&tc, "bos_token");
    let special_eos = tc_str(&tc, "eos_token");
    if tc_str(&tc, "cls_token").is_some() || tc_str(&tc, "sep_token").is_some() {
        return Err(unsup("cls_token / sep_token in tokenizer_config.json"));
    }
    if let Some(pp) = tj.get("post_processor").filter(|p| !p.is_null()) {
        let procs: Vec<&Json> = match pp.get("processors").and_then(Json::as_array) {
            Some(a) => a.iter().collect(),
            None => vec![pp],
        };
        for p in procs {
            match p.get("type").and_then(Json::as_str) {
                Some("ByteLevel") => {
                    set_add(&mut add_special, "bos", false, false);
                    set_add(&mut add_special, "eos", false, false);
                }
                Some("TemplateProcessing") => {
                    let single = p.get("single").and_then(Json::as_array).unwrap_or(&[]);
                    let pair = p.get("pair").and_then(Json::as_array).unwrap_or(&[]);
                    let sid = |e: &Json| e.get("SpecialToken").and_then(|s| s.get("id")).and_then(Json::as_str).map(str::to_string);
                    let seqid = |e: &Json| e.get("Sequence").and_then(|s| s.get("id")).and_then(Json::as_str).map(str::to_string);
                    let (mut first, mut last) = (None, None);
                    if single.len() > 1 {
                        first = sid(&single[0]);
                        if let Some(f) = &first {
                            if tc.is_none() || Some(f) != special_bos.as_ref() {
                                return Err(unsup(format!("TemplateProcessing leading token {f:?} is not the tokenizer_config bos_token")));
                            }
                            set_add(&mut add_special, "bos", true, true);
                        }
                        last = sid(&single[single.len() - 1]);
                        if let Some(l) = &last {
                            if tc.is_none() || Some(l) != special_eos.as_ref() {
                                return Err(unsup(format!("TemplateProcessing trailing token {l:?} is not the tokenizer_config eos_token")));
                            }
                            set_add(&mut add_special, "eos", true, true);
                        }
                    }
                    if !pair.is_empty() {
                        let start = usize::from(first.is_some() && sid(&pair[0]) == first);
                        let stop = if last.is_some() && sid(&pair[pair.len() - 1]) == last { pair.len() - 1 } else { pair.len() };
                        let inner = pair.get(start..stop).unwrap_or(&[]);
                        if !inner.is_empty() {
                            let (a, b) = (seqid(&inner[0]), seqid(&inner[inner.len() - 1]));
                            let mid = if inner.len() >= 2 { &inner[1..inner.len() - 1] } else { &[][..] };
                            if a.as_deref() == Some("A") && b.as_deref() == Some("B") && !mid.is_empty() {
                                // A [sep] [eos] B: a separator only if it is the eos (no sep token here)
                                let mut add_sep = false;
                                if sid(&mid[0]).is_some_and(|e| Some(&e) == special_eos.as_ref()) && last.is_none() {
                                    add_sep = true;
                                }
                                if mid.len() == 2 && sid(&mid[1]).is_some_and(|e| Some(&e) == special_eos.as_ref()) {
                                    add_sep = true;
                                }
                                if add_sep {
                                    return Err(unsup("a TemplateProcessing pair separator"));
                                }
                                set_add(&mut add_special, "sep", false, true);
                            }
                        }
                    }
                }
                other => return Err(unsup(format!("tokenizer.json post_processor {other:?}"))),
            }
        }
    }
    let mut ids: Vec<(String, u32)> = vec![];
    let mut set_id = |typ: &str, id: Option<u64>| {
        if let Some(id) = id.and_then(|v| u32::try_from(v).ok())
            && !ids.iter().any(|(t, _)| t == typ)
        {
            ids.push((typ.to_string(), id));
        }
    };
    let (mut chat_template, mut clean_spaces) = (None, None);
    if let Some(tcj) = tc.take() {
        let jinja = dir.join("chat_template.jinja");
        let ct_json = dir.join("chat_template.json");
        chat_template = tcj.get("chat_template").cloned();
        if jinja.is_file() {
            if dir.join("additional_chat_templates").is_dir() {
                return Err(unsup("additional_chat_templates"));
            }
            chat_template = Some(Json::String(std::fs::read_to_string(&jinja).map_err(|e| Error::Io(format!("{}: {e}", jinja.display())))?));
        } else if ct_json.is_file() {
            chat_template = read_json(&ct_json)?.get("chat_template").cloned();
        }
        if let Some(ct) = &chat_template
            && !ct.is_null()
            && ct.as_str().is_none()
        {
            return Err(unsup("a chat_template that is not a string"));
        }
        clean_spaces = tcj.get("clean_up_tokenization_spaces").and_then(Json::as_bool);
        for typ in TYPES {
            if let Some(b) = tcj.get(&format!("add_{typ}_token")).and_then(Json::as_bool) {
                set_add(&mut add_special, typ, b, false);
            }
            let entry = tcj.get(&format!("{typ}_token"));
            let content = entry.and_then(|e| e.as_str().map(str::to_string).or_else(|| e.get("content").and_then(Json::as_str).map(str::to_string)));
            if let Some(c) = content {
                set_id(typ, added.iter().find(|a| a.content == c).map(|a| a.id as u64));
            }
        }
    }
    for typ in TYPES {
        let v = cfg.get(&format!("{typ}_token_id")).filter(|v| !v.is_null());
        // a list (e.g. several eos ids) is ignored, as the converter ignores non-ints
        set_id(typ, v.and_then(Json::as_u64));
    }
    for (typ, id) in ids {
        let key = match typ.as_str() {
            "bos" => "bos_token_id",
            "eos" => "eos_token_id",
            "unk" => "unknown_token_id",
            "sep" => "seperator_token_id",
            "pad" => "padding_token_id",
            "mask" => "mask_token_id",
            _ => continue, // cls: the writer has no handler
        };
        md.push((format!("tokenizer.ggml.{key}"), Value::U32(id)));
    }
    for (typ, b) in add_special {
        if matches!(typ.as_str(), "bos" | "eos" | "sep") {
            md.push((format!("tokenizer.ggml.add_{typ}_token"), Value::Bool(b)));
        }
    }
    if let Some(ct) = chat_template.as_ref().and_then(Json::as_str).filter(|s| !s.is_empty()) {
        md.push(("tokenizer.chat_template".into(), Value::String(ct.into())));
    }
    // normalizer flags
    let (mut nfc, mut other_norm) = (None, false);
    fn walk(n: &Json, nfc: &mut Option<bool>, other: &mut bool) {
        match n.get("type").and_then(Json::as_str) {
            Some("NFC") => *nfc = Some(true),
            Some("Sequence") => {
                for x in n.get("normalizers").and_then(Json::as_array).unwrap_or(&[]) {
                    walk(x, nfc, other);
                }
            }
            Some("Lowercase" | "StripAccents" | "BertNormalizer") => *other = true,
            _ => {}
        }
    }
    if let Some(n) = tj.get("normalizer").filter(|n| !n.is_null()) {
        walk(n, &mut nfc, &mut other_norm);
    }
    if other_norm {
        return Err(unsup("a lower-casing or accent-stripping normalizer"));
    }
    if let Some(b) = nfc {
        md.push(("tokenizer.ggml.normalizer.nfc".into(), Value::Bool(b)));
    }
    if let Some(b) = clean_spaces {
        md.push(("tokenizer.ggml.clean_spaces".into(), Value::Bool(b)));
    }
    Ok(md)
}

// ---- tensors -----------------------------------------------------------------------------

/// The conversion: metadata, and the tensors (with their source files) in file order.
pub struct Conversion {
    pub arch: HfArch,
    pub metadata: Vec<(String, Value)>,
    pub tensors: Vec<PlannedTensor>,
    shards: Vec<SafeTensors>,
    which: Vec<usize>,
    heads: usize,
    kv_heads: usize,
}

impl Conversion {
    /// Read `dir` and plan the conversion (no tensor data is read yet).
    pub fn plan(dir: &Path, opts: &ConvertOptions) -> Result<Conversion> {
        if !matches!(opts.outtype, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16) {
            return Err(Error::InvalidArgument(format!("outtype {} (F32, F16 or BF16)", opts.outtype.name())));
        }
        let cfg = read_json(&dir.join("config.json"))?;
        if cfg.get("text_config").is_some() || cfg.get("quantization_config").is_some() || cfg.get("quantization").is_some() {
            return Err(unsup("multimodal or quantised checkpoints"));
        }
        let arch = hf_arch(&cfg)?;
        if arch == HfArch::Qwen3 {
            let readme = std::fs::read_to_string(dir.join("README.md")).unwrap_or_default().to_lowercase();
            let dname = dir.file_name().and_then(|n| n.to_str()).unwrap_or("").to_lowercase();
            if readme.contains("# qwen3-reranker") || readme.contains("# qwen3-vl-reranker") || dname.contains("qwen3-reranker") || dname.contains("qwen3-vl-reranker") {
                return Err(unsup("Qwen3 reranker checkpoints"));
            }
        }
        if dir.join("modules.json").exists() || dir.join("embedding_config.json").exists() {
            return Err(unsup("sentence-transformers pooling (modules.json / embedding_config.json)"));
        }
        let hp = hparams(&cfg, arch)?;
        let mut shards = vec![];
        let mut tensors = vec![];
        let mut which = vec![];
        for p in shard_paths(dir)? {
            let st = SafeTensors::open(&p, Device::Cpu)?;
            let mut infos: Vec<_> = st.tensors().to_vec();
            infos.sort_by(|a, b| a.name.cmp(&b.name));
            for t in infos {
                let Some(name) = gguf_tensor_name(&t.name, arch, hp.layers)? else { continue };
                if !matches!(t.dtype.as_str(), "F16" | "BF16" | "F32") {
                    return Err(unsup(format!("tensor {:?} has dtype {}", t.name, t.dtype)));
                }
                if t.shape.is_empty() || t.shape.len() > 2 {
                    return Err(unsup(format!("tensor {:?} of shape {:?}", t.name, t.shape)));
                }
                let dims: Vec<usize> = t.shape.iter().rev().copied().collect();
                let ty = tensor_type(&name, dims.len(), opts.outtype);
                tensors.push(PlannedTensor { hf_name: t.name.clone(), name, dims, src_dtype: t.dtype.clone(), ty });
                which.push(shards.len());
            }
            shards.push(st);
        }
        if let Some(dup) = tensors.iter().enumerate().find(|(i, t)| tensors[..*i].iter().any(|u| u.name == t.name)) {
            return Err(ferr(format!("tensor {:?} appears twice", dup.1.hf_name)));
        }
        for req in ["token_embd.weight", "output_norm.weight"] {
            if !tensors.iter().any(|t| t.name == req) {
                return Err(ferr(format!("no tensor maps to {req}")));
            }
        }
        // metadata, in the converter's order
        let a = arch.gguf_name();
        let k = |s: &str| format!("{a}.{s}");
        let total: u64 = tensors.iter().map(|t| t.dims.iter().product::<usize>() as u64).sum();
        let dir_name = std::fs::canonicalize(dir).ok().and_then(|p| p.file_name().and_then(|n| n.to_str()).map(str::to_string)).unwrap_or_default();
        let mut md: Vec<(String, Value)> = vec![("general.architecture".into(), Value::String(a.into())), ("general.type".into(), Value::String("model".into()))];
        md.extend(sampling_metadata(dir)?);
        let name = opts.name.clone().unwrap_or_else(|| id_to_title(&dir_name));
        if !name.is_empty() {
            md.push(("general.name".into(), Value::String(name)));
        }
        if total > 0 {
            md.push(("general.size_label".into(), Value::String(size_label(total))));
        }
        md.push((k("block_count"), Value::U32(hp.layers as u32)));
        md.push((k("context_length"), Value::U32(hp.ctx as u32)));
        md.push((k("embedding_length"), Value::U32(hp.hidden as u32)));
        md.push((k("feed_forward_length"), Value::U32(hp.ff as u32)));
        md.push((k("attention.head_count"), Value::U32(hp.heads as u32)));
        md.push((k("attention.head_count_kv"), Value::U32(hp.kv_heads as u32)));
        md.push((k("rope.freq_base"), Value::F32(hp.rope_theta as f32)));
        md.push((k("attention.layer_norm_rms_epsilon"), Value::F32(hp.eps as f32)));
        if let Some(hd) = hp.head_dim {
            md.push((k("attention.key_length"), Value::U32(hd as u32)));
            md.push((k("attention.value_length"), Value::U32(hd as u32)));
        }
        let ftype = match opts.outtype {
            GgmlType::F32 => 0,
            GgmlType::F16 => 1,
            _ => 32,
        };
        md.push(("general.file_type".into(), Value::U32(ftype)));
        if arch == HfArch::Llama {
            md.push((k("vocab_size"), Value::U32(hp.vocab_size as u32)));
            md.push((k("rope.dimension_count"), Value::U32(hp.head_dim.unwrap_or(hp.hidden / hp.heads) as u32)));
        }
        md.push(("general.quantization_version".into(), Value::U32(2)));
        if arch == HfArch::Llama
            && let Some(b) = read_json_opt(&dir.join("tokenizer_config.json"))?.and_then(|t| t.get("add_prefix_space").and_then(Json::as_bool))
        {
            md.push(("tokenizer.ggml.add_space_prefix".into(), Value::Bool(b)));
        }
        md.extend(tokenizer_metadata(dir, arch, hp.vocab_size, &cfg, opts.pre_tokenizer.as_deref())?);
        let head_dim = hp.head_dim.unwrap_or(hp.hidden / hp.heads);
        if arch == HfArch::Llama && !head_dim.is_multiple_of(2) {
            return Err(ferr("odd head_dim"));
        }
        Ok(Conversion { arch, metadata: md, tensors, shards, which, heads: hp.heads, kv_heads: hp.kv_heads })
    }

    /// The GGUF bytes of tensor `i`: converted to its type, `llama` Q/K rows permuted.
    pub fn tensor_bytes(&self, i: usize) -> Result<Vec<u8>> {
        let t = &self.tensors[i];
        let raw = self.shards[self.which[i]].raw_bytes(&t.hf_name)?;
        let src_f32 = |raw: &[u8]| -> Vec<f32> {
            match t.src_dtype.as_str() {
                "F32" => raw.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect(),
                "F16" => raw.as_chunks::<2>().0.iter().map(|b| reference::fp::f16_to_f32(u16::from_le_bytes(*b))).collect(),
                _ => raw.as_chunks::<2>().0.iter().map(|b| reference::fp::bf16_to_f32(u16::from_le_bytes(*b))).collect(),
            }
        };
        let same = (t.src_dtype == "F16" && t.ty == GgmlType::F16) || (t.src_dtype == "BF16" && t.ty == GgmlType::BF16) || (t.src_dtype == "F32" && t.ty == GgmlType::F32);
        let x = src_f32(&raw);
        if let Some(j) = x.iter().position(|v| !v.is_finite()) {
            return Err(Error::Unsupported(format!("HF conversion: tensor {:?} has a non-finite value at {j}", t.hf_name)));
        }
        let mut out = if same {
            raw
        } else {
            match t.ty {
                GgmlType::F32 => x.iter().flat_map(|v| v.to_le_bytes()).collect(),
                // numpy astype(float16): round to nearest even, overflow to inf
                GgmlType::F16 => x.iter().flat_map(|&v| reference::fp::f32_to_f16(v).to_le_bytes()).collect(),
                // gguf-py quants: (n + 0x7fff + ((n >> 16) & 1)) >> 16 for non-NaN
                _ => x.iter().flat_map(|&v| reference::fp::f32_to_bf16(v).to_le_bytes()).collect(),
            }
        };
        if self.arch == HfArch::Llama {
            let heads = if t.name.ends_with("attn_q.weight") || t.name.ends_with("attn_q.bias") {
                Some(self.heads)
            } else if t.name.ends_with("attn_k.weight") || t.name.ends_with("attn_k.bias") {
                Some(self.kv_heads)
            } else {
                None
            };
            if let Some(h) = heads {
                out = permute_rows(&out, t.dims.get(1).copied().unwrap_or(t.dims[0]), h)?;
            }
        }
        Ok(out)
    }
}

/// `LlamaModel.permute`: `w.reshape(heads, 2, rows/heads/2, ...).swapaxes(1, 2)` on whole rows:
/// output row `h*hd + 2i + j` is input row `h*hd + j*hd/2 + i` (the inverse of
/// [`crate::gguf::unpermute_rows`]).
fn permute_rows(raw: &[u8], rows: usize, heads: usize) -> Result<Vec<u8>> {
    if heads == 0 || !rows.is_multiple_of(2 * heads) || raw.is_empty() || !raw.len().is_multiple_of(rows) {
        return Err(ferr(format!("cannot permute {rows} rows as {heads} heads")));
    }
    let (hd, rb) = (rows / heads, raw.len() / rows);
    let half = hd / 2;
    let mut out = vec![0u8; raw.len()];
    for h in 0..heads {
        for i in 0..half {
            for j in 0..2 {
                let (dst, src) = (h * hd + 2 * i + j, h * hd + j * half + i);
                out[dst * rb..(dst + 1) * rb].copy_from_slice(&raw[src * rb..(src + 1) * rb]);
            }
        }
    }
    Ok(out)
}

/// Convert the Hugging Face model directory `dir` to a GGUF file at `output`. Returns the
/// plan (tensor names and types). On error, a partly written `output` is removed.
pub fn convert_hf_dir(dir: &Path, output: &Path, opts: &ConvertOptions) -> Result<Vec<PlannedTensor>> {
    let c = Conversion::plan(dir, opts)?;
    let specs: Vec<TensorSpec> = c.tensors.iter().map(|t| TensorSpec { name: t.name.clone(), ty: t.ty, dims: t.dims.clone() }).collect();
    // never truncate an input (the shards are memory-mapped: a truncated mapping faults on read)
    if let Ok(out) = std::fs::canonicalize(output) {
        let mut inputs = shard_paths(dir)?;
        inputs.extend(["config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json", "README.md"].iter().map(|n| dir.join(n)));
        if inputs.iter().any(|p| std::fs::canonicalize(p).is_ok_and(|p| p == out)) {
            return Err(Error::InvalidArgument(format!("output {} is one of the input files", output.display())));
        }
    }
    let file = std::fs::File::create(output).map_err(|e| Error::Io(format!("{}: {e}", output.display())))?;
    let run = || -> Result<()> {
        let mut w = GgufWriter::new(std::io::BufWriter::new(file), &c.metadata, specs)?;
        for i in 0..c.tensors.len() {
            w.write_tensor(&c.tensor_bytes(i)?)?;
        }
        w.finish()?;
        Ok(())
    };
    run().inspect_err(|_| {
        let _ = std::fs::remove_file(output);
    })?;
    Ok(c.tensors)
}

/// The output type that keeps every source value exactly: F16 if every matrix is F16, BF16 if
/// every one is BF16, else F32.
pub fn lossless_outtype(dir: &Path) -> Result<GgmlType> {
    let mut dts = std::collections::BTreeSet::new();
    for p in shard_paths(dir)? {
        let st = SafeTensors::open(&p, Device::Cpu)?;
        for t in st.tensors().iter().filter(|t| t.shape.len() == 2) {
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

    #[test]
    fn titles_and_size_labels() {
        assert_eq!(id_to_title("tiny-qwen3"), "Tiny Qwen3");
        assert_eq!(id_to_title("Qwen3-0.6B"), "Qwen3 0.6B");
        assert_eq!(id_to_title("my-model-v1.2"), "My Model v1.2");
        assert_eq!(id_to_title("synthetic"), "Synthetic");
        assert_eq!(size_label(596_049_920), "596M");
        assert_eq!(size_label(1_234_000), "1.2M");
        assert_eq!(size_label(8_030_261_248), "8.0B");
        assert_eq!(size_label(70_553_706_496), "71B");
        assert_eq!(size_label(450_000), "450K");
    }

    #[test]
    fn permute_inverts_unpermute() {
        // 2 heads of 4 rows of 1 byte: rows 0..8
        let raw: Vec<u8> = (0..8).collect();
        let p = permute_rows(&raw, 8, 2).unwrap();
        assert_eq!(p, [0, 2, 1, 3, 4, 6, 5, 7]);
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
