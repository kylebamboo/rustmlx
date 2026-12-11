//! Model configuration and loading: `Arch`, `RopeScaling`, `ModelConfig`, `Gguf::model_config`
//! and `Gguf::load_model`, and the Hugging Face names and Q/K row unpermutation.

use super::{Gguf, SUPPORTED_QUANT, Value};
use crate::nn::{Config, LlamaModel, Weights};
use crate::{Array, Dtype, Error, Result};
use std::collections::HashMap;

// ---- model configuration -------------------------------------------------------------

/// Architectures [`Gguf::load_model`] maps onto [`LlamaModel`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Arch {
    /// Q/K rows stored permuted for llama.cpp's interleaved RoPE (undone on load).
    Llama,
    /// q/k/v biases.
    Qwen2,
    /// q/k RMSNorm.
    Qwen3,
}

impl Arch {
    fn from_name(name: &str) -> Option<Arch> {
        match name {
            "llama" => Some(Arch::Llama),
            "qwen2" => Some(Arch::Qwen2),
            "qwen3" => Some(Arch::Qwen3),
            _ => None,
        }
    }
}

/// RoPE scaling metadata, recorded as found (`{arch}.rope.scaling.*`, the older
/// `{arch}.rope.scale_linear`, and a `rope_freqs.weight` tensor, which is how llama.cpp's
/// converter stores Llama-3.1 frequency factors).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RopeScaling {
    pub kind: Option<String>,
    pub factor: Option<f64>,
    pub original_context_length: Option<u64>,
    pub attn_factor: Option<f64>,
    pub finetuned: Option<bool>,
    pub scale_linear: Option<f64>,
    /// A `rope_freqs.weight` tensor exists.
    pub freq_factors: bool,
}

impl RopeScaling {
    /// Whether the scaling leaves plain RoPE unchanged.
    pub fn is_identity(&self) -> bool {
        let kind_ok = match self.kind.as_deref() {
            None | Some("none") => true,
            Some("linear") => self.factor.is_none_or(|f| f == 1.0),
            Some(_) => false,
        };
        kind_ok && self.scale_linear.is_none_or(|s| s == 1.0) && !self.freq_factors
    }
}

/// Hyper-parameters of a GGUF model.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelConfig {
    pub arch: Arch,
    /// The decoder configuration ([`Config::quantization`] is always `None`; tied
    /// embeddings = no `output.weight` tensor).
    pub config: Config,
    /// `{arch}.context_length` (training context), if present.
    pub context_length: Option<u64>,
    pub rope_scaling: RopeScaling,
}

fn md_err(m: impl std::fmt::Display) -> Error {
    Error::Format(format!("GGUF metadata: {m}"))
}

impl Gguf {
    fn usize_key(&self, key: &str) -> Result<Option<usize>> {
        match self.get(key) {
            None => Ok(None),
            Some(v) => v.as_u64().and_then(|x| usize::try_from(x).ok()).map(Some).ok_or_else(|| {
                if v.as_array().is_some() {
                    Error::Unsupported(format!("GGUF metadata: {key} is an array (per-layer values are not supported)"))
                } else {
                    md_err(format!("{key} must be a non-negative integer, got {}", v.type_name()))
                }
            }),
        }
    }

    fn f64_key(&self, key: &str) -> Result<Option<f64>> {
        match self.get(key) {
            None => Ok(None),
            Some(v) => v.as_f64().map(Some).ok_or_else(|| md_err(format!("{key} must be a float, got {}", v.type_name()))),
        }
    }

    /// The model hyper-parameters (`general.architecture` must be `llama`, `qwen2` or
    /// `qwen3`). Missing keys follow llama.cpp's defaults where it has one (RoPE base
    /// 10000, KV heads = heads, head dim = hidden / heads); scaling is recorded, not
    /// judged (see [`Gguf::load_model`]).
    pub fn model_config(&self) -> Result<ModelConfig> {
        let name = self.get("general.architecture").and_then(Value::as_str).ok_or_else(|| md_err("missing general.architecture"))?;
        let arch = Arch::from_name(name).ok_or_else(|| Error::Unsupported(format!("GGUF architecture {name:?} (supported: llama, qwen2, qwen3)")))?;
        let k = |s: &str| format!("{name}.{s}");
        let need = |s: &str| self.usize_key(&k(s))?.ok_or_else(|| md_err(format!("missing {}", k(s))));
        let hidden_size = need("embedding_length")?;
        let num_heads = need("attention.head_count")?;
        if num_heads == 0 || hidden_size == 0 {
            return Err(md_err("embedding_length and attention.head_count must be positive"));
        }
        let num_kv_heads = self.usize_key(&k("attention.head_count_kv"))?.unwrap_or(num_heads);
        if num_kv_heads == 0 || !num_heads.is_multiple_of(num_kv_heads) {
            return Err(md_err(format!("attention.head_count_kv {num_kv_heads} must be positive and divide head_count {num_heads}")));
        }
        let head_dim = match self.usize_key(&k("attention.key_length"))? {
            Some(0) => return Err(md_err("attention.key_length must be positive")),
            Some(d) => d,
            None if hidden_size.is_multiple_of(num_heads) => hidden_size / num_heads,
            None => return Err(md_err(format!("no attention.key_length and embedding_length {hidden_size} is not a multiple of head_count {num_heads}"))),
        };
        if let Some(vl) = self.usize_key(&k("attention.value_length"))?
            && vl != head_dim
        {
            return Err(Error::Unsupported(format!("value head size {vl} != key head size {head_dim}")));
        }
        if let Some(rd) = self.usize_key(&k("rope.dimension_count"))?
            && rd != head_dim
        {
            return Err(Error::Unsupported(format!("partial RoPE ({rd} of {head_dim} dimensions)")));
        }
        if self.usize_key(&k("expert_count"))?.is_some_and(|e| e > 0) {
            return Err(Error::Unsupported("mixture-of-experts GGUF models".into()));
        }
        let vocab_size = match self.usize_key(&k("vocab_size"))? {
            Some(v) => v,
            None => match self.get("tokenizer.ggml.tokens").and_then(Value::as_array) {
                Some(t) => t.len(),
                None => self.info("token_embd.weight").and_then(|t| t.dims.get(1).copied()).ok_or_else(|| md_err("cannot tell the vocabulary size"))?,
            },
        };
        let eps = self.f64_key(&k("attention.layer_norm_rms_epsilon"))?.ok_or_else(|| md_err(format!("missing {}", k("attention.layer_norm_rms_epsilon"))))?;
        let rope_theta = self.f64_key(&k("rope.freq_base"))?.unwrap_or(10000.0);
        let rope_scaling = RopeScaling {
            kind: match self.get(&k("rope.scaling.type")) {
                None => None,
                Some(v) => Some(v.as_str().ok_or_else(|| md_err("rope.scaling.type must be a string"))?.to_string()),
            },
            factor: self.f64_key(&k("rope.scaling.factor"))?,
            original_context_length: self.usize_key(&k("rope.scaling.original_context_length"))?.map(|x| x as u64),
            attn_factor: self.f64_key(&k("rope.scaling.attn_factor"))?,
            finetuned: self.get(&k("rope.scaling.finetuned")).and_then(Value::as_bool),
            scale_linear: self.f64_key(&k("rope.scale_linear"))?,
            freq_factors: self.info("rope_freqs.weight").is_some(),
        };
        let config = Config {
            hidden_size,
            num_layers: need("block_count")?,
            num_heads,
            num_kv_heads,
            head_dim,
            intermediate_size: need("feed_forward_length")?,
            vocab_size,
            rms_norm_eps: eps as f32,
            rope_theta,
            rope_scaling: Default::default(),
            tie_word_embeddings: Some(self.info("output.weight").is_none()),
            quantization: None,
            moe: None,
            hybrid: None,
        };
        Ok(ModelConfig { arch, config, context_length: self.usize_key(&k("context_length"))?.map(|x| x as u64), rope_scaling })
    }

    /// Load the decoder as a [`LlamaModel`] on the file's device. Tensors are mapped from
    /// llama.cpp names (`token_embd`, `blk.N.attn_q`, ...) to the Hugging Face names
    /// [`LlamaModel::from_weights`] expects; unknown tensors are refused. Activations take
    /// the embedding's dtype; any F32/F16/BF16 tensor of another dtype (e.g. llama.cpp's
    /// F32 norms in an F16 file) is converted to it (exact when widening, rounded to
    /// nearest even when narrowing). Tensors of the block-quantised types in
    /// [`SUPPORTED_QUANT`] become GGUF block-quantised layers (a quantised embedding makes
    /// activations f32). `llama` Q/K rows are un-permuted (exact, also for quantised rows).
    /// Other quantised types (IQ1-IQ3, TQ1_0/TQ2_0, MXFP4, Q8_1, Q8_K, integer types) and
    /// RoPE scaling other than the identity are `Error::Unsupported`.
    pub fn load_model(&self) -> Result<LlamaModel> {
        let mc = self.model_config()?;
        if !mc.rope_scaling.is_identity() {
            return Err(Error::Unsupported(format!("GGUF RoPE scaling {:?}", mc.rope_scaling)));
        }
        let c = &mc.config;
        let embd = self.need("token_embd.weight")?;
        // activations: the embedding's dtype; f32 if the embedding is quantised (llama.cpp's
        // activation dtype)
        let act = embd.ty.dtype().unwrap_or(Dtype::F32);
        let mut arrays = HashMap::new();
        let mut quantised = HashMap::new();
        for t in self.tensors() {
            let hf = hf_name(&t.name, c.num_layers).ok_or_else(|| Error::Unsupported(format!("GGUF tensor {:?} has no counterpart in LlamaModel", t.name)))?;
            if t.ty.dtype().is_none() {
                let format = crate::GgufFormat::from_ggml_type(t.ty.id()).ok_or_else(|| {
                    Error::Unsupported(format!("GGUF tensor {:?} is {}: supported quantised types are {SUPPORTED_QUANT}", t.name, t.ty.name()))
                })?;
                let shape = t.shape();
                if shape.len() != 2 {
                    return Err(Error::Unsupported(format!("GGUF quantised tensor {:?} of shape {shape:?}", t.name)));
                }
                let mut raw = self.raw_bytes(&t.name)?;
                if mc.arch == Arch::Llama {
                    if t.name.ends_with("attn_q.weight") {
                        raw = unpermute_raw_rows(&raw, t.row_bytes(), c.num_heads, c.head_dim)?;
                    } else if t.name.ends_with("attn_k.weight") {
                        raw = unpermute_raw_rows(&raw, t.row_bytes(), c.num_kv_heads, c.head_dim)?;
                    }
                }
                quantised.insert(hf, crate::GgufWeight::from_blocks(&raw, format, &shape, self.device)?);
                continue;
            }
            let mut a = self.array(&t.name)?.try_astype(act)?;
            if mc.arch == Arch::Llama {
                if t.name.ends_with("attn_q.weight") || t.name.ends_with("attn_q.bias") {
                    a = unpermute_rows(&a, c.num_heads, c.head_dim)?;
                } else if t.name.ends_with("attn_k.weight") || t.name.ends_with("attn_k.bias") {
                    a = unpermute_rows(&a, c.num_kv_heads, c.head_dim)?;
                }
            }
            arrays.insert(hf, a);
        }
        LlamaModel::from_weights(mc.config, &Weights::from_parts(arrays, quantised), self.device)
    }
}

/// [`unpermute_rows`] on raw rows of `row_bytes` bytes each (quantised blocks): whole rows
/// move, so it is exact for any block format.
fn unpermute_raw_rows(raw: &[u8], row_bytes: usize, heads: usize, head_dim: usize) -> Result<Vec<u8>> {
    let rows = heads.checked_mul(head_dim).ok_or_else(|| Error::Format("GGUF Q/K rows overflow".into()))?;
    if !head_dim.is_multiple_of(2) || row_bytes == 0 || rows.checked_mul(row_bytes) != Some(raw.len()) {
        return Err(Error::Format(format!("cannot un-permute {} bytes as {heads} heads of {head_dim} rows of {row_bytes} bytes", raw.len())));
    }
    let half = head_dim / 2;
    let mut out = vec![0u8; raw.len()];
    for h in 0..heads {
        for i in 0..half {
            for j in 0..2 {
                // stored row h*hd + 2i + j is Hugging Face row h*hd + j*hd/2 + i
                let (src, dst) = (h * head_dim + 2 * i + j, h * head_dim + j * half + i);
                out[dst * row_bytes..(dst + 1) * row_bytes].copy_from_slice(&raw[src * row_bytes..(src + 1) * row_bytes]);
            }
        }
    }
    Ok(out)
}

/// The Hugging Face name of a llama.cpp tensor name, for layers `0..layers`.
pub fn hf_name(gguf: &str, layers: usize) -> Option<String> {
    let (base, suffix) = gguf.rsplit_once('.')?;
    if suffix != "weight" && suffix != "bias" {
        return None;
    }
    let top = match base {
        "token_embd" => Some("model.embed_tokens"),
        "output_norm" => Some("model.norm"),
        "output" => Some("lm_head"),
        _ => None,
    };
    if let Some(t) = top {
        return Some(format!("{t}.{suffix}"));
    }
    let rest = base.strip_prefix("blk.")?;
    let (layer, part) = rest.split_once('.')?;
    let i = layer.parse::<usize>().ok().filter(|&i| i < layers && layer == i.to_string())?;
    let module = match part {
        "attn_norm" => "input_layernorm",
        "attn_q" => "self_attn.q_proj",
        "attn_k" => "self_attn.k_proj",
        "attn_v" => "self_attn.v_proj",
        "attn_output" => "self_attn.o_proj",
        "attn_q_norm" => "self_attn.q_norm",
        "attn_k_norm" => "self_attn.k_norm",
        "ffn_norm" => "post_attention_layernorm",
        "ffn_gate" => "mlp.gate_proj",
        "ffn_up" => "mlp.up_proj",
        "ffn_down" => "mlp.down_proj",
        _ => return None,
    };
    Some(format!("model.layers.{i}.{module}.{suffix}"))
}

/// Undo llama.cpp's Q/K permutation for `heads` heads of `head_dim` rows: stored row
/// `h*hd + 2i + j` is Hugging Face row `h*hd + j*hd/2 + i`. `a` is [heads*hd, ...] (a
/// weight) or [heads*hd] (a bias). A pure reordering, so exact.
pub fn unpermute_rows(a: &Array, heads: usize, head_dim: usize) -> Result<Array> {
    let rows = a.shape().first().copied().unwrap_or(0);
    if !head_dim.is_multiple_of(2) || heads.checked_mul(head_dim) != Some(rows) {
        return Err(Error::Format(format!("cannot un-permute {:?} as {heads} heads of {head_dim}", a.shape())));
    }
    let rest = &a.shape()[1..];
    let mut split = vec![heads, head_dim / 2, 2];
    split.extend_from_slice(rest);
    let mut perm = vec![0, 2, 1];
    perm.extend(3..split.len());
    a.try_reshape(&split)?.try_transpose(&perm)?.try_reshape(a.shape())
}
