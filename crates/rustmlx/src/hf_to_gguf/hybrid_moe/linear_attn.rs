//! Qwen3.5 linear-attention (`linear_attn.*`) GGUF tensor planning and stacked projection pairing.

use super::TensorSource;
use crate::gguf::GgmlType;
use crate::hf_to_gguf::{PlannedTensor, ferr, unsup};
use crate::linear::LinearAttnConfig;
use crate::safetensors::TensorInfo;
use crate::Result;
use std::collections::BTreeMap;

type PendingProj = BTreeMap<usize, Option<(usize, String, Vec<usize>, String)>>;

#[allow(clippy::too_many_arguments)]
pub(super) fn plan_linear_attn_tensor(
    si: usize,
    t: TensorInfo,
    layer: usize,
    la: &str,
    cfg: &LinearAttnConfig,
    outtype: GgmlType,
    tensors: &mut Vec<PlannedTensor>,
    sources: &mut Vec<TensorSource>,
    lin_qkv: &mut PendingProj,
    lin_z: &mut PendingProj,
    lin_b: &mut PendingProj,
    lin_a: &mut PendingProj,
) -> Result<()> {
    let hv = cfg.num_v_heads;
    let nv = hv * cfg.v_head_dim;
    let c = cfg.conv_dim();
    match la {
        "A_log" | "dt_bias" => {
            if t.shape.as_slice() != [hv] {
                return Err(ferr(format!("tensor {:?}: expected [{hv}], got {:?}", t.name, t.shape)));
            }
            let (gg, exp_neg) = if la == "A_log" {
                (format!("blk.{layer}.ssm_a"), true)
            } else {
                (format!("blk.{layer}.ssm_dt.bias"), false)
            };
            tensors.push(PlannedTensor { hf_name: t.name.clone(), name: gg, dims: vec![hv], src_dtype: t.dtype, ty: GgmlType::F32 });
            sources.push(TensorSource::SsmVector { shard: si, hf_name: t.name, exp_neg });
        }
        "conv1d.weight" => {
            if t.shape.len() == 3 && t.shape[2] == 1 && cfg.conv_kernel > 1 {
                return Err(unsup(format!("tensor {:?}: mlx-lm sanitized [C, K, 1] layout is not converted (pass Hugging Face [C, 1, K] layout)", t.name)));
            }
            if t.shape.as_slice() != [c, 1, cfg.conv_kernel] {
                return Err(ferr(format!("tensor {:?}: expected [{c}, 1, {}], got {:?}", t.name, cfg.conv_kernel, t.shape)));
            }
            tensors.push(PlannedTensor {
                hf_name: t.name.clone(),
                name: format!("blk.{layer}.ssm_conv1d.weight"),
                dims: vec![cfg.conv_kernel, c],
                src_dtype: t.dtype,
                ty: GgmlType::F32,
            });
            sources.push(TensorSource::SsmConv1d { shard: si, hf_name: t.name });
        }
        "norm.weight" => {
            if t.shape.as_slice() != [cfg.v_head_dim] {
                return Err(ferr(format!("tensor {:?}: expected [{}], got {:?}", t.name, cfg.v_head_dim, t.shape)));
            }
            tensors.push(PlannedTensor {
                hf_name: t.name.clone(),
                name: format!("blk.{layer}.ssm_norm.weight"),
                dims: vec![cfg.v_head_dim],
                src_dtype: t.dtype,
                ty: GgmlType::F32,
            });
            sources.push(TensorSource::Direct { shard: si, hf_name: t.name });
        }
        "out_proj.weight" => {
            let &[d, cols] = t.shape.as_slice() else {
                return Err(ferr(format!("tensor {:?}: expected 2-D, got {:?}", t.name, t.shape)));
            };
            if cols != nv {
                return Err(ferr(format!("tensor {:?}: cols {cols} != Hv * Dv ({nv})", t.name)));
            }
            tensors.push(PlannedTensor {
                hf_name: t.name.clone(),
                name: format!("blk.{layer}.ssm_out.weight"),
                dims: vec![nv, d],
                src_dtype: t.dtype,
                ty: outtype,
            });
            sources.push(TensorSource::SsmOut { shard: si, hf_name: t.name });
        }
        "in_proj_qkv.weight" | "in_proj_z.weight" => {
            let is_qkv = la == "in_proj_qkv.weight";
            let want_rows = if is_qkv { c } else { nv };
            if t.shape.len() != 2 || t.shape[0] != want_rows {
                return Err(ferr(format!("tensor {:?}: expected [{want_rows}, D], got {:?}", t.name, t.shape)));
            }
            let (mine, other) = if is_qkv { (&mut *lin_qkv, &mut *lin_z) } else { (&mut *lin_z, &mut *lin_qkv) };
            if mine.get(&layer).and_then(Option::as_ref).is_some() {
                return Err(ferr(format!("duplicate tensor {:?}", t.name)));
            }
            if let Some(Some(peer)) = other.get_mut(&layer).map(Option::take) {
                let (qkv, z) = if is_qkv { ((si, t.name, t.shape, t.dtype), peer) } else { (peer, (si, t.name, t.shape, t.dtype)) };
                if qkv.2[1] != z.2[1] {
                    return Err(ferr(format!("layer {layer}: in_proj_qkv and in_proj_z width mismatch")));
                }
                tensors.push(PlannedTensor {
                    hf_name: qkv.1.clone(),
                    name: format!("blk.{layer}.attn_qkv_gate.weight"),
                    dims: vec![qkv.2[1], c + nv],
                    src_dtype: qkv.3,
                    ty: outtype,
                });
                sources.push(TensorSource::SsmStacked { a: (qkv.0, qkv.1), b: (z.0, z.1), qkv_gate: true });
                mine.insert(layer, None);
            } else {
                mine.insert(layer, Some((si, t.name, t.shape, t.dtype)));
            }
        }
        "in_proj_b.weight" | "in_proj_a.weight" => {
            let is_b = la == "in_proj_b.weight";
            if t.shape.len() != 2 || t.shape[0] != hv {
                return Err(ferr(format!("tensor {:?}: expected [{hv}, D], got {:?}", t.name, t.shape)));
            }
            let (mine, other) = if is_b { (&mut *lin_b, &mut *lin_a) } else { (&mut *lin_a, &mut *lin_b) };
            if mine.get(&layer).and_then(Option::as_ref).is_some() {
                return Err(ferr(format!("duplicate tensor {:?}", t.name)));
            }
            if let Some(Some(peer)) = other.get_mut(&layer).map(Option::take) {
                let (b, a) = if is_b { ((si, t.name, t.shape, t.dtype), peer) } else { (peer, (si, t.name, t.shape, t.dtype)) };
                if b.2[1] != a.2[1] {
                    return Err(ferr(format!("layer {layer}: in_proj_b and in_proj_a width mismatch")));
                }
                tensors.push(PlannedTensor {
                    hf_name: b.1.clone(),
                    name: format!("blk.{layer}.ssm_beta_alpha.weight"),
                    dims: vec![b.2[1], 2 * hv],
                    src_dtype: b.3,
                    ty: outtype,
                });
                sources.push(TensorSource::SsmStacked { a: (b.0, b.1), b: (a.0, a.1), qkv_gate: false });
                mine.insert(layer, None);
            } else {
                mine.insert(layer, Some((si, t.name, t.shape, t.dtype)));
            }
        }
        _ => return Err(unsup(format!("tensor {:?} has no GGUF counterpart", t.name))),
    }
    Ok(())
}
