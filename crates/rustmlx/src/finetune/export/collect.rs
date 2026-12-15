//! Decoder tensor collection and non-decoder safetensors passthrough for checkpoint export.

use crate::finetune::slots::{check_dense_model, check_exportable_dense_model};
use crate::json;
use crate::nn::{FeedForward, Linear, LlamaModel, Mixer, Projections, RmsNorm, Weights};
use crate::{Array, Dtype, Error, Result};
use std::collections::HashSet;
use std::path::Path;
use std::rc::Rc;

pub(super) enum ExportTensor {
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
    pub(super) fn name(&self) -> &str {
        match self {
            ExportTensor::Computed { name, .. } | ExportTensor::Passthrough { name, .. } => name,
        }
    }

    pub(super) fn dtype_name(&self) -> &str {
        match self {
            ExportTensor::Computed { array, .. } => dtype_st_name(array.dtype()),
            ExportTensor::Passthrough { dtype, .. } => dtype,
        }
    }

    pub(super) fn shape(&self) -> &[usize] {
        match self {
            ExportTensor::Computed { array, .. } => array.shape(),
            ExportTensor::Passthrough { shape, .. } => shape,
        }
    }

    pub(super) fn byte_len(&self) -> Option<u64> {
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
        Projections::Grouped { .. } => {
            return Err(Error::Unsupported("checkpoint export does not support grouped mixed-quant projections".into()));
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

pub(super) fn export_decoder_tensors(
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
pub(super) fn append_src_passthrough(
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
