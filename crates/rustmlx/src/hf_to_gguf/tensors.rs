//! The conversion plan and the tensor data: [`Conversion`] and the llama Q/K row permutation.

use super::hybrid_moe::{
    TensorSource, append_arch_metadata, plan_all_tensors, prepare_config,
};
use super::tokenizer::tokenizer_metadata;
use super::{ConvertOptions, HfArch, PlannedTensor, ferr, hparams, metadata, read_json, read_json_opt};
use super::{sampling_metadata, shard_paths, unsup};
use crate::gguf::{GgmlType, Value};
use crate::json::Json;
use crate::linear::LinearAttnConfig;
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
    sources: Vec<TensorSource>,
    heads: usize,
    kv_heads: usize,
    linear: Option<LinearAttnConfig>,
}

impl Conversion {
    /// Read `dir` and plan the conversion (no tensor data is read yet).
    pub fn plan(dir: &Path, opts: &ConvertOptions) -> Result<Conversion> {
        if !matches!(opts.outtype, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16) {
            return Err(Error::InvalidArgument(format!("outtype {} (F32, F16 or BF16)", opts.outtype.name())));
        }
        let raw_cfg = read_json(&dir.join("config.json"))?;
        if super::mistral4::is_mistral4(&raw_cfg) {
            return super::mistral4::plan(dir, opts, &raw_cfg);
        }
        let (arch, extra, cfg) = prepare_config(&raw_cfg)?;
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
        let hp = hparams(&cfg, arch, extra.moe.as_ref())?;
        let mut shards = Vec::new();
        for p in shard_paths(dir)? {
            shards.push(SafeTensors::open(&p, Device::Cpu)?);
        }
        let (mut tensors, mut sources, shared_ff) = plan_all_tensors(&shards, arch, hp.layers, &extra, opts.outtype)?;
        if let Some(p) = &hp.llama3 {
            // `generate_extra_tensors` comes first in the reference's tensor order
            let values = super::rope_freqs::llama3_rope_freqs(p, hp.rope_theta, hp.head_dim.unwrap_or(hp.hidden / hp.heads))?;
            let name = "rope_freqs.weight".to_string();
            tensors.insert(0, PlannedTensor { hf_name: name.clone(), name, dims: vec![values.len()], src_dtype: "F32".into(), ty: GgmlType::F32 });
            sources.insert(0, TensorSource::Generated { values });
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
        let mut md: Vec<(String, Value)> = vec![
            ("general.architecture".into(), Value::String(a.into())),
            ("general.type".into(), Value::String("model".into())),
        ];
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
        append_arch_metadata(&mut md, arch, &extra, shared_ff);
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
        let linear = extra.hybrid.map(|h| h.linear);
        Ok(Conversion { arch, metadata: md, tensors, shards, sources, heads: hp.heads, kv_heads: hp.kv_heads, linear })
    }

    /// A conversion planned by an architecture's own planner.
    pub(super) fn from_parts(
        arch: HfArch,
        metadata: Vec<(String, Value)>,
        tensors: Vec<PlannedTensor>,
        shards: Vec<SafeTensors>,
        sources: Vec<TensorSource>,
    ) -> Conversion {
        Conversion { arch, metadata, tensors, shards, sources, heads: 0, kv_heads: 0, linear: None }
    }

    /// The GGUF bytes of tensor `i`: converted to its type, transformed/permuted per architecture.
    pub fn tensor_bytes(&self, i: usize) -> Result<Vec<u8>> {
        materialize_tensor(
            &self.shards,
            self.arch,
            self.heads,
            self.kv_heads,
            self.linear.as_ref(),
            &self.tensors[i],
            &self.sources[i],
        )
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

fn tiled_of(h: usize, cfg: &LinearAttnConfig) -> usize {
    let r = cfg.num_v_heads / cfg.num_k_heads;
    (h % r) * cfg.num_k_heads + h / r
}

fn tile_rows_f32(x: &[f32], cols: usize, start_row: usize, hd: usize, cfg: &LinearAttnConfig) -> Vec<f32> {
    if cfg.num_k_heads == cfg.num_v_heads {
        return x.to_vec();
    }
    let mut out = x.to_vec();
    for h in 0..cfg.num_v_heads {
        let dst_h = tiled_of(h, cfg);
        for d in 0..hd {
            let src_r = start_row + h * hd + d;
            let dst_r = start_row + dst_h * hd + d;
            out[dst_r * cols..(dst_r + 1) * cols].copy_from_slice(&x[src_r * cols..(src_r + 1) * cols]);
        }
    }
    out
}

fn tile_cols_f32(x: &[f32], rows: usize, cols: usize, hd: usize, cfg: &LinearAttnConfig) -> Vec<f32> {
    if cfg.num_k_heads == cfg.num_v_heads {
        return x.to_vec();
    }
    let mut out = vec![0.0f32; x.len()];
    for r in 0..rows {
        let row_src = &x[r * cols..(r + 1) * cols];
        let row_dst = &mut out[r * cols..(r + 1) * cols];
        for h in 0..cfg.num_v_heads {
            let dst_h = tiled_of(h, cfg);
            row_dst[dst_h * hd..(dst_h + 1) * hd].copy_from_slice(&row_src[h * hd..(h + 1) * hd]);
        }
    }
    out
}

fn decode_checked_f32(shards: &[SafeTensors], shard: usize, hf_name: &str) -> Result<(Vec<f32>, String, Vec<u8>)> {
    let st = &shards[shard];
    let info = st
        .tensors()
        .iter()
        .find(|e| e.name == hf_name)
        .ok_or_else(|| ferr(format!("missing tensor {hf_name:?}")))?;
    let dtype = info.dtype.clone();
    let raw = st.raw_bytes(hf_name)?;
    // one tensor at a time: the copy is all that is needed, so the resident set does not grow
    // with the model
    st.release_tensor_bytes(hf_name);
    let x: Vec<f32> = match dtype.as_str() {
        "F32" => raw.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect(),
        "F16" => raw.as_chunks::<2>().0.iter().map(|b| reference::fp::f16_to_f32(u16::from_le_bytes(*b))).collect(),
        "BF16" => raw.as_chunks::<2>().0.iter().map(|b| reference::fp::bf16_to_f32(u16::from_le_bytes(*b))).collect(),
        other => return Err(unsup(format!("tensor {hf_name:?} has dtype {other}"))),
    };
    if let Some(j) = x.iter().position(|v| !v.is_finite()) {
        return Err(Error::Unsupported(format!(
            "HF conversion: tensor {hf_name:?} has a non-finite value at {j}"
        )));
    }
    Ok((x, dtype, raw))
}

fn encode_dense(x: &[f32], ty: GgmlType, name: &str) -> Result<Vec<u8>> {
    Ok(match ty {
        GgmlType::F32 => x.iter().flat_map(|v| v.to_le_bytes()).collect(),
        GgmlType::F16 => {
            let mut out = Vec::with_capacity(x.len() * 2);
            for (idx, &v) in x.iter().enumerate() {
                let h = reference::fp::f32_to_f16(v);
                if (h & 0x7c00) == 0x7c00 {
                    return Err(unsup(format!("tensor {name:?} element {idx} ({v:e}) overflows F16")));
                }
                out.extend_from_slice(&h.to_le_bytes());
            }
            out
        }
        _ => x.iter().flat_map(|&v| reference::fp::f32_to_bf16(v).to_le_bytes()).collect(),
    })
}

fn same_dtype(src_dtype: &str, ty: GgmlType) -> bool {
    (src_dtype == "F16" && ty == GgmlType::F16)
        || (src_dtype == "BF16" && ty == GgmlType::BF16)
        || (src_dtype == "F32" && ty == GgmlType::F32)
}

#[allow(clippy::too_many_arguments)]
fn materialize_tensor(
    shards: &[SafeTensors],
    arch: HfArch,
    heads: usize,
    kv_heads: usize,
    linear: Option<&LinearAttnConfig>,
    planned: &PlannedTensor,
    source: &TensorSource,
) -> Result<Vec<u8>> {
    match source {
        TensorSource::Generated { values } => encode_dense(values, GgmlType::F32, &planned.name),
        TensorSource::Direct { shard, hf_name } => {
            let (x, dt, raw) = decode_checked_f32(shards, *shard, hf_name)?;
            let mut out = if same_dtype(&dt, planned.ty) { raw } else { encode_dense(&x, planned.ty, hf_name)? };
            if arch == HfArch::Llama {
                let h_opt = if planned.name.ends_with("attn_q.weight") || planned.name.ends_with("attn_q.bias") {
                    Some(heads)
                } else if planned.name.ends_with("attn_k.weight") || planned.name.ends_with("attn_k.bias") {
                    Some(kv_heads)
                } else {
                    None
                };
                if let Some(h) = h_opt {
                    out = permute_rows(&out, planned.dims.get(1).copied().unwrap_or(planned.dims[0]), h)?;
                }
            }
            Ok(out)
        }
        TensorSource::ZeroCentredNorm { shard, hf_name } => {
            let (x, _, _) = decode_checked_f32(shards, *shard, hf_name)?;
            let shifted: Vec<f32> = x.into_iter().map(|v| reference::ops::add(v, 1.0)).collect();
            encode_dense(&shifted, GgmlType::F32, hf_name)
        }
        TensorSource::Squeeze1DF32 { shard, hf_name, len } => {
            let (x, _, _) = decode_checked_f32(shards, *shard, hf_name)?;
            if x.len() != *len {
                return Err(ferr(format!("tensor {hf_name:?}: expected {len} elements, got {}", x.len())));
            }
            encode_dense(&x, GgmlType::F32, hf_name)
        }
        TensorSource::SsmVector { shard, hf_name, exp_neg } => {
            let cfg = linear.ok_or_else(|| ferr("SsmVector without linear config"))?;
            let (mut x, _, _) = decode_checked_f32(shards, *shard, hf_name)?;
            if *exp_neg {
                for v in &mut x {
                    *v = -reference::math::exp_f32(*v);
                    if !v.is_finite() {
                        return Err(unsup(format!("tensor {hf_name:?}: -exp(A_log) overflowed f32")));
                    }
                }
            }
            let tiled = tile_rows_f32(&x, 1, 0, 1, cfg);
            encode_dense(&tiled, GgmlType::F32, hf_name)
        }
        TensorSource::SsmConv1d { shard, hf_name } => {
            let cfg = linear.ok_or_else(|| ferr("SsmConv1d without linear config"))?;
            let (x, _, _) = decode_checked_f32(shards, *shard, hf_name)?;
            let qk = 2 * cfg.num_k_heads * cfg.k_head_dim;
            let tiled = tile_rows_f32(&x, cfg.conv_kernel, qk, cfg.v_head_dim, cfg);
            encode_dense(&tiled, GgmlType::F32, hf_name)
        }
        TensorSource::SsmOut { shard, hf_name } => {
            let cfg = linear.ok_or_else(|| ferr("SsmOut without linear config"))?;
            let (x, _, _) = decode_checked_f32(shards, *shard, hf_name)?;
            let cols = cfg.num_v_heads * cfg.v_head_dim;
            let rows = planned.dims[1];
            let tiled = tile_cols_f32(&x, rows, cols, cfg.v_head_dim, cfg);
            encode_dense(&tiled, planned.ty, hf_name)
        }
        TensorSource::SsmStacked { a, b, qkv_gate } => {
            let cfg = linear.ok_or_else(|| ferr("SsmStacked without linear config"))?;
            let (xa, _, _) = decode_checked_f32(shards, a.0, &a.1)?;
            let (xb, _, _) = decode_checked_f32(shards, b.0, &b.1)?;
            let cols = planned.dims[0];
            let (ta, tb) = if *qkv_gate {
                let qk = 2 * cfg.num_k_heads * cfg.k_head_dim;
                (
                    tile_rows_f32(&xa, cols, qk, cfg.v_head_dim, cfg),
                    tile_rows_f32(&xb, cols, 0, cfg.v_head_dim, cfg),
                )
            } else {
                (tile_rows_f32(&xa, cols, 0, 1, cfg), tile_rows_f32(&xb, cols, 0, 1, cfg))
            };
            let mut stacked = Vec::with_capacity(ta.len() + tb.len());
            stacked.extend_from_slice(&ta);
            stacked.extend_from_slice(&tb);
            encode_dense(&stacked, planned.ty, &planned.name)
        }
        TensorSource::KvB { shard, hf_name, heads, nope, v, c, value } => {
            let (x, _, _) = decode_checked_f32(shards, *shard, hf_name)?;
            let per = nope + v;
            if x.len() != heads * per * c {
                return Err(ferr(format!("tensor {hf_name:?}: unexpected element count {}", x.len())));
            }
            let mut out = Vec::with_capacity(x.len() / per * if *value { *v } else { *nope });
            for h in 0..*heads {
                let base = h * per * c;
                if *value {
                    out.extend_from_slice(&x[base + nope * c..base + per * c]);
                } else {
                    // [nope, c] -> [c, nope]
                    for j in 0..*c {
                        out.extend((0..*nope).map(|r| x[base + r * c + j]));
                    }
                }
            }
            encode_dense(&out, planned.ty, hf_name)
        }
        TensorSource::ExpertStack2D { experts, rows, cols } => {
            let plane_elems = rows * cols;
            let mut out = Vec::new();
            for (shard, hf_name) in experts {
                let (x, dt, raw) = decode_checked_f32(shards, *shard, hf_name)?;
                if x.len() != plane_elems {
                    return Err(ferr(format!("tensor {hf_name:?}: expected {plane_elems} values, got {}", x.len())));
                }
                if same_dtype(&dt, planned.ty) {
                    out.extend_from_slice(&raw);
                } else {
                    out.extend_from_slice(&encode_dense(&x, planned.ty, hf_name)?);
                }
            }
            Ok(out)
        }
        TensorSource::ExpertSlice3D {
            shard,
            hf_name,
            num_experts,
            total_rows,
            row_start,
            row_end,
            cols,
        } => {
            let (x, dt, raw) = decode_checked_f32(shards, *shard, hf_name)?;
            let full_plane = total_rows * cols;
            if x.len() != num_experts * full_plane {
                return Err(ferr(format!("tensor {hf_name:?}: unexpected element count {}", x.len())));
            }
            if *row_start == 0 && *row_end == *total_rows && same_dtype(&dt, planned.ty) {
                return Ok(raw);
            }
            let slice_rows = row_end - row_start;
            let mut sliced = Vec::with_capacity(num_experts * slice_rows * cols);
            for e in 0..*num_experts {
                let base = e * full_plane + row_start * cols;
                sliced.extend_from_slice(&x[base..base + slice_rows * cols]);
            }
            encode_dense(&sliced, planned.ty, hf_name)
        }
    }
}
