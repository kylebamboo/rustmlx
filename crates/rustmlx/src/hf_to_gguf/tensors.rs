//! The conversion plan and the tensor data: [`Conversion`] and the llama Q/K row permutation.

use super::tokenizer::tokenizer_metadata;
use super::{ConvertOptions, HfArch, PlannedTensor, ferr, gguf_tensor_name, hf_arch, hparams, metadata, read_json, read_json_opt};
use super::{sampling_metadata, shard_paths, tensor_type, unsup};
use crate::gguf::{GgmlType, Value};
use crate::json::Json;
use crate::safetensors::SafeTensors;
use crate::{Device, Error, Result};
use std::path::Path;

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
        let mut md: Vec<(String, Value)> = vec![("general.architecture".into(), Value::String(a.into())), ("general.type".into(), Value::String("model".into()))];
        md.extend(sampling_metadata(dir)?);
        md.extend(metadata::name_metadata(dir, &cfg, opts.name.as_deref(), total)?);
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
pub(super) fn permute_rows(raw: &[u8], rows: usize, heads: usize) -> Result<Vec<u8>> {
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
