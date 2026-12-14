//! Output GGUF tensor planning and completeness checks across dense, hybrid, and MoE checkpoints.

use super::linear_attn::plan_linear_attn_tensor;
use super::{ExtraConfig, TensorSource};
use crate::gguf::GgmlType;
use crate::hf_to_gguf::{HfArch, PlannedTensor, ferr, gguf_tensor_name, tensor_type, unsup};
use crate::linear::LayerKind;
use crate::safetensors::{SafeTensors, TensorInfo};
use crate::Result;
use std::collections::BTreeMap;

/// Plan all output GGUF tensors across `shards` for `arch`.
pub(in crate::hf_to_gguf) fn plan_all_tensors(
    shards: &[SafeTensors],
    arch: HfArch,
    layers: usize,
    extra: &ExtraConfig,
    outtype: GgmlType,
) -> Result<(Vec<PlannedTensor>, Vec<TensorSource>, Option<usize>)> {
    if !arch.is_hybrid() && !arch.is_moe() && !extra.is_cond_gen {
        return plan_dense_tensors(shards, arch, layers, outtype);
    }
    let mut tensors = Vec::new();
    let mut sources = Vec::new();
    let mut shared_ff: Option<usize> = extra.moe.as_ref().and_then(|m| m.shared_intermediate_size);

    // Pending grouped tensors per layer:
    // - linear attention stacked projections: (qkv, z) and (b, a)
    // - MoE per-expert 2-D tensors: (layer, proj) -> BTreeMap<expert_id, (shard, hf_name, [rows, cols], dtype)>
    type ShardTensor = (usize, String, Vec<usize>, String);
    let mut lin_qkv: BTreeMap<usize, Option<ShardTensor>> = BTreeMap::new();
    let mut lin_z: BTreeMap<usize, Option<ShardTensor>> = BTreeMap::new();
    let mut lin_b: BTreeMap<usize, Option<ShardTensor>> = BTreeMap::new();
    let mut lin_a: BTreeMap<usize, Option<ShardTensor>> = BTreeMap::new();
    let mut moe_2d: BTreeMap<(usize, &'static str), BTreeMap<usize, ShardTensor>> = BTreeMap::new();
    // Track per-layer MoE layout kind: 1 = switch_mlp, 2 = per-expert 2D, 3 = v5 fused 3D
    let mut moe_kind: BTreeMap<usize, u8> = BTreeMap::new();
    let mut mark_moe = |layer: usize, kind: u8| -> Result<()> {
        if let Some(&prev) = moe_kind.get(&layer)
            && prev != kind
        {
            return Err(ferr(format!("layer {layer}: ambiguous mixed MoE expert tensor layouts")));
        }
        moe_kind.insert(layer, kind);
        Ok(())
    };

    for (si, st) in shards.iter().enumerate() {
        let mut infos: Vec<TensorInfo> = st.tensors().to_vec();
        infos.sort_by(|a, b| a.name.cmp(&b.name));
        for t in infos {
            let Some(norm_hf) = normalize_hf_name(&t.name, arch, extra.is_cond_gen) else {
                continue;
            };
            if !matches!(t.dtype.as_str(), "F16" | "BF16" | "F32") {
                return Err(unsup(format!("tensor {:?} has dtype {}", t.name, t.dtype)));
            }
            let bad = || unsup(format!("tensor {:?} has no GGUF counterpart for {}", t.name, arch.gguf_name()));

            // Top-level tensors (`model.embed_tokens`, `model.norm`, `lm_head`)
            if matches!(norm_hf.as_str(), "model.embed_tokens.weight" | "model.norm.weight" | "lm_head.weight") {
                if t.shape.is_empty() || t.shape.len() > 2 {
                    return Err(unsup(format!("tensor {:?} of shape {:?}", t.name, t.shape)));
                }
                let gg_name = match norm_hf.as_str() {
                    "model.embed_tokens.weight" => "token_embd.weight",
                    "model.norm.weight" => "output_norm.weight",
                    _ => "output.weight",
                };
                let dims: Vec<usize> = t.shape.iter().rev().copied().collect();
                let (ty, src) = if arch.is_hybrid() && gg_name == "output_norm.weight" {
                    (GgmlType::F32, TensorSource::ZeroCentredNorm { shard: si, hf_name: t.name.clone() })
                } else {
                    (tensor_type(gg_name, dims.len(), outtype), TensorSource::Direct { shard: si, hf_name: t.name.clone() })
                };
                tensors.push(PlannedTensor { hf_name: t.name, name: gg_name.into(), dims, src_dtype: t.dtype, ty });
                sources.push(src);
                continue;
            }

            let rest = norm_hf.strip_prefix("model.layers.").ok_or_else(bad)?;
            let (l_str, part_full) = rest.split_once('.').ok_or_else(bad)?;
            let i = l_str.parse::<usize>().ok().filter(|&i| i < layers && l_str == i.to_string()).ok_or_else(bad)?;
            let is_linear_layer = extra.hybrid.as_ref().is_some_and(|h| h.layer_types[i] == LayerKind::Linear);
            let is_sparse_layer = extra.moe.as_ref().is_some_and(|m| m.is_sparse(i));

            // 1. Qwen3.5 linear-attention tensors (`linear_attn.*`)
            if let Some(la) = part_full.strip_prefix("linear_attn.") {
                if !is_linear_layer {
                    return Err(ferr(format!("tensor {:?} on non-linear layer {i}", t.name)));
                }
                let hy = extra.hybrid.as_ref().ok_or_else(bad)?;
                plan_linear_attn_tensor(
                    si,
                    t,
                    i,
                    la,
                    &hy.linear,
                    outtype,
                    &mut tensors,
                    &mut sources,
                    &mut lin_qkv,
                    &mut lin_z,
                    &mut lin_b,
                    &mut lin_a,
                )?;
                continue;
            }

            // 2. MoE v5 fused 3-D expert tensors (`mlp.experts.gate_up_proj[.weight]`, `mlp.experts.down_proj[.weight]`)
            if is_sparse_layer
                && matches!(
                    part_full,
                    "mlp.experts.gate_up_proj"
                        | "mlp.experts.gate_up_proj.weight"
                        | "mlp.experts.down_proj"
                        | "mlp.experts.down_proj.weight"
                )
            {
                mark_moe(i, 3)?;
                let mc = extra.moe.as_ref().ok_or_else(bad)?;
                let &[e, r, c] = t.shape.as_slice() else {
                    return Err(ferr(format!("tensor {:?}: expected 3-D fused experts, got {:?}", t.name, t.shape)));
                };
                if e != mc.num_experts {
                    return Err(ferr(format!("tensor {:?}: {e} experts != config {}", t.name, mc.num_experts)));
                }
                if part_full.starts_with("mlp.experts.gate_up_proj") {
                    let im = mc.moe_intermediate_size;
                    if r != 2 * im {
                        return Err(ferr(format!("tensor {:?}: rows {r} != 2 * I_moe ({})", t.name, 2 * im)));
                    }
                    for (gg_sub, lo, hi) in [("ffn_gate_exps", 0, im), ("ffn_up_exps", im, 2 * im)] {
                        let name = format!("blk.{i}.{gg_sub}.weight");
                        tensors.push(PlannedTensor {
                            hf_name: t.name.clone(),
                            name,
                            dims: vec![c, im, e],
                            src_dtype: t.dtype.clone(),
                            ty: outtype,
                        });
                        sources.push(TensorSource::ExpertSlice3D {
                            shard: si,
                            hf_name: t.name.clone(),
                            num_experts: e,
                            total_rows: r,
                            row_start: lo,
                            row_end: hi,
                            cols: c,
                        });
                    }
                } else {
                    if c != mc.moe_intermediate_size {
                        return Err(ferr(format!("tensor {:?}: cols {c} != I_moe {}", t.name, mc.moe_intermediate_size)));
                    }
                    tensors.push(PlannedTensor {
                        hf_name: t.name.clone(),
                        name: format!("blk.{i}.ffn_down_exps.weight"),
                        dims: vec![c, r, e],
                        src_dtype: t.dtype.clone(),
                        ty: outtype,
                    });
                    sources.push(TensorSource::ExpertSlice3D {
                        shard: si,
                        hf_name: t.name,
                        num_experts: e,
                        total_rows: r,
                        row_start: 0,
                        row_end: r,
                        cols: c,
                    });
                }
                continue;
            }

            // 3. MoE packed 3-D `mlp.switch_mlp.{gate,up,down}_proj.weight`
            if is_sparse_layer
                && let Some(sw) = part_full.strip_prefix("mlp.switch_mlp.")
            {
                mark_moe(i, 1)?;
                let mc = extra.moe.as_ref().ok_or_else(bad)?;
                let gg_sub = match sw {
                    "gate_proj.weight" => "ffn_gate_exps",
                    "up_proj.weight" => "ffn_up_exps",
                    "down_proj.weight" => "ffn_down_exps",
                    _ => return Err(bad()),
                };
                let &[e, r, c] = t.shape.as_slice() else {
                    return Err(ferr(format!("tensor {:?}: expected 3-D switch_mlp experts, got {:?}", t.name, t.shape)));
                };
                if e != mc.num_experts {
                    return Err(ferr(format!("tensor {:?}: {e} experts != config {}", t.name, mc.num_experts)));
                }
                tensors.push(PlannedTensor {
                    hf_name: t.name.clone(),
                    name: format!("blk.{i}.{gg_sub}.weight"),
                    dims: vec![c, r, e],
                    src_dtype: t.dtype.clone(),
                    ty: outtype,
                });
                sources.push(TensorSource::ExpertSlice3D {
                    shard: si,
                    hf_name: t.name,
                    num_experts: e,
                    total_rows: r,
                    row_start: 0,
                    row_end: r,
                    cols: c,
                });
                continue;
            }

            // 4. MoE per-expert 2-D `mlp.experts.{e}.{gate,up,down}_proj.weight`
            if is_sparse_layer
                && let Some(ex_rest) = part_full.strip_prefix("mlp.experts.")
            {
                mark_moe(i, 2)?;
                let mc = extra.moe.as_ref().ok_or_else(bad)?;
                let (e_str, proj_w) = ex_rest.split_once('.').ok_or_else(bad)?;
                let e_id = e_str
                    .parse::<usize>()
                    .ok()
                    .filter(|&e| e < mc.num_experts && e_str == e.to_string())
                    .ok_or_else(|| ferr(format!("tensor {:?}: invalid expert index {e_str:?} (num_experts = {})", t.name, mc.num_experts)))?;
                let gg_sub = match proj_w {
                    "gate_proj.weight" => "ffn_gate_exps",
                    "up_proj.weight" => "ffn_up_exps",
                    "down_proj.weight" => "ffn_down_exps",
                    _ => return Err(bad()),
                };
                if t.shape.len() != 2 {
                    return Err(ferr(format!("tensor {:?}: expected 2-D expert matrix, got {:?}", t.name, t.shape)));
                }
                let entry = moe_2d.entry((i, gg_sub)).or_default();
                if entry.insert(e_id, (si, t.name.clone(), t.shape.clone(), t.dtype.clone())).is_some() {
                    return Err(ferr(format!("duplicate expert tensor {:?}", t.name)));
                }
                if entry.len() == mc.num_experts {
                    let (rows, cols, dt0) = {
                        let first = entry.get(&0).ok_or_else(|| ferr(format!("layer {i} {gg_sub}: missing expert 0")))?;
                        (first.2[0], first.2[1], first.3.clone())
                    };
                    let mut experts = Vec::with_capacity(mc.num_experts);
                    for e in 0..mc.num_experts {
                        let (es, ename, esh, _) = entry
                            .get(&e)
                            .ok_or_else(|| ferr(format!("layer {i} {gg_sub}: missing expert {e}")))?;
                        if esh.as_slice() != [rows, cols] {
                            return Err(ferr(format!("tensor {ename:?} shape {esh:?} != [{rows}, {cols}]")));
                        }
                        experts.push((*es, ename.clone()));
                    }
                    tensors.push(PlannedTensor {
                        hf_name: experts[0].1.clone(),
                        name: format!("blk.{i}.{gg_sub}.weight"),
                        dims: vec![cols, rows, mc.num_experts],
                        src_dtype: dt0,
                        ty: outtype,
                    });
                    sources.push(TensorSource::ExpertStack2D { experts, rows, cols });
                }
                continue;
            }

            // 5. Standard per-layer 1-D / 2-D tensors (attention, norms, router, shared expert, dense FFN)
            let (base, suffix) = part_full.rsplit_once('.').ok_or_else(bad)?;
            if suffix != "weight" && suffix != "bias" {
                return Err(bad());
            }
            if t.shape.is_empty() || t.shape.len() > 2 {
                return Err(unsup(format!("tensor {:?} of shape {:?}", t.name, t.shape)));
            }
            if base == "mlp.shared_expert_gate" && is_sparse_layer && suffix == "weight" {
                let len = match t.shape.as_slice() {
                    &[1, d] | &[d] => d,
                    _ => return Err(ferr(format!("tensor {:?}: expected [1, D], got {:?}", t.name, t.shape))),
                };
                tensors.push(PlannedTensor {
                    hf_name: t.name.clone(),
                    name: format!("blk.{i}.ffn_gate_inp_shexp.weight"),
                    dims: vec![len],
                    src_dtype: t.dtype,
                    ty: GgmlType::F32,
                });
                sources.push(TensorSource::Squeeze1DF32 { shard: si, hf_name: t.name, len });
                continue;
            }
            let p = match base {
                "input_layernorm" => "attn_norm",
                "self_attn.q_proj" if !is_linear_layer => "attn_q",
                "self_attn.k_proj" if !is_linear_layer => "attn_k",
                "self_attn.v_proj" if !is_linear_layer => "attn_v",
                "self_attn.o_proj" if !is_linear_layer => "attn_output",
                "self_attn.q_norm" if !is_linear_layer && arch.has_qk_norm() => "attn_q_norm",
                "self_attn.k_norm" if !is_linear_layer && arch.has_qk_norm() => "attn_k_norm",
                "post_attention_layernorm" => {
                    if arch.is_hybrid() { "post_attention_norm" } else { "ffn_norm" }
                }
                "mlp.gate_proj" if !is_sparse_layer => "ffn_gate",
                "mlp.up_proj" if !is_sparse_layer => "ffn_up",
                "mlp.down_proj" if !is_sparse_layer => "ffn_down",
                "mlp.gate" if is_sparse_layer && suffix == "weight" => "ffn_gate_inp",
                "mlp.shared_expert.gate_proj" if is_sparse_layer && suffix == "weight" => {
                    if shared_ff.is_none() {
                        shared_ff = t.shape.first().copied();
                    }
                    "ffn_gate_shexp"
                }
                "mlp.shared_expert.up_proj" if is_sparse_layer && suffix == "weight" => "ffn_up_shexp",
                "mlp.shared_expert.down_proj" if is_sparse_layer && suffix == "weight" => "ffn_down_shexp",
                _ => return Err(bad()),
            };
            let gg_name = format!("blk.{i}.{p}.{suffix}");
            let dims: Vec<usize> = t.shape.iter().rev().copied().collect();
            let is_zc_norm = arch.is_hybrid()
                && matches!(p, "attn_norm" | "post_attention_norm" | "attn_q_norm" | "attn_k_norm");
            let (ty, src) = if is_zc_norm {
                (GgmlType::F32, TensorSource::ZeroCentredNorm { shard: si, hf_name: t.name.clone() })
            } else {
                (tensor_type(&gg_name, dims.len(), outtype), TensorSource::Direct { shard: si, hf_name: t.name.clone() })
            };
            tensors.push(PlannedTensor { hf_name: t.name, name: gg_name, dims, src_dtype: t.dtype, ty });
            sources.push(src);
        }
    }

    // Verify no incomplete linear-attention or per-expert MoE groups remain
    for (m, label) in [
        (&lin_qkv, "in_proj_qkv"),
        (&lin_z, "in_proj_z"),
        (&lin_b, "in_proj_b"),
        (&lin_a, "in_proj_a"),
    ] {
        if let Some((&l, _)) = m.iter().find(|(_, v)| v.is_some()) {
            return Err(ferr(format!("layer {l}: unpaired linear_attn.{label}.weight")));
        }
    }
    if let Some(mc) = &extra.moe {
        for ((l, sub), map) in &moe_2d {
            if map.len() != mc.num_experts {
                return Err(ferr(format!(
                    "layer {l} {sub}: found {} of {} per-expert tensors",
                    map.len(),
                    mc.num_experts
                )));
            }
        }
    }
    check_layer_completeness(&tensors, arch, layers, extra)?;
    Ok((tensors, sources, shared_ff))
}

fn check_layer_completeness(
    tensors: &[PlannedTensor],
    arch: HfArch,
    layers: usize,
    extra: &ExtraConfig,
) -> Result<()> {
    let have: std::collections::BTreeSet<&str> = tensors.iter().map(|t| t.name.as_str()).collect();
    let req = |name: String| -> Result<()> {
        if have.contains(name.as_str()) {
            Ok(())
        } else {
            Err(ferr(format!("checkpoint is missing required tensor {name}")))
        }
    };
    let post_norm = if arch.is_hybrid() { "post_attention_norm" } else { "ffn_norm" };
    for i in 0..layers {
        req(format!("blk.{i}.attn_norm.weight"))?;
        req(format!("blk.{i}.{post_norm}.weight"))?;
        let is_lin = extra.hybrid.as_ref().is_some_and(|h| h.layer_types[i] == LayerKind::Linear);
        if is_lin {
            for s in [
                "ssm_a",
                "ssm_dt.bias",
                "ssm_conv1d.weight",
                "ssm_norm.weight",
                "ssm_out.weight",
                "attn_qkv_gate.weight",
                "ssm_beta_alpha.weight",
            ] {
                req(format!("blk.{i}.{s}"))?;
            }
        } else {
            for s in ["attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight"] {
                req(format!("blk.{i}.{s}"))?;
            }
        }
        let is_sparse = extra.moe.as_ref().is_some_and(|m| m.is_sparse(i));
        if is_sparse {
            for s in ["ffn_gate_inp.weight", "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"] {
                req(format!("blk.{i}.{s}"))?;
            }
            let sh = [
                have.contains(format!("blk.{i}.ffn_gate_shexp.weight").as_str()),
                have.contains(format!("blk.{i}.ffn_up_shexp.weight").as_str()),
                have.contains(format!("blk.{i}.ffn_down_shexp.weight").as_str()),
            ];
            if sh != [false, false, false] && sh != [true, true, true] {
                return Err(ferr(format!("layer {i}: incomplete shared_expert projections")));
            }
            if have.contains(format!("blk.{i}.ffn_gate_inp_shexp.weight").as_str()) && !sh[0] {
                return Err(ferr(format!("layer {i}: ffn_gate_inp_shexp.weight without shared_expert projections")));
            }
        } else {
            for s in ["ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"] {
                req(format!("blk.{i}.{s}"))?;
            }
        }
    }
    Ok(())
}

fn plan_dense_tensors(
    shards: &[SafeTensors],
    arch: HfArch,
    layers: usize,
    outtype: GgmlType,
) -> Result<(Vec<PlannedTensor>, Vec<TensorSource>, Option<usize>)> {
    let mut tensors = Vec::new();
    let mut sources = Vec::new();
    for (si, st) in shards.iter().enumerate() {
        let mut infos: Vec<TensorInfo> = st.tensors().to_vec();
        infos.sort_by(|a, b| a.name.cmp(&b.name));
        for t in infos {
            let Some(name) = gguf_tensor_name(&t.name, arch, layers)? else { continue };
            if !matches!(t.dtype.as_str(), "F16" | "BF16" | "F32") {
                return Err(unsup(format!("tensor {:?} has dtype {}", t.name, t.dtype)));
            }
            if t.shape.is_empty() || t.shape.len() > 2 {
                return Err(unsup(format!("tensor {:?} of shape {:?}", t.name, t.shape)));
            }
            let dims: Vec<usize> = t.shape.iter().rev().copied().collect();
            let ty = tensor_type(&name, dims.len(), outtype);
            sources.push(TensorSource::Direct { shard: si, hf_name: t.name.clone() });
            tensors.push(PlannedTensor { hf_name: t.name, name, dims, src_dtype: t.dtype, ty });
        }
    }
    let dummy = ExtraConfig { is_cond_gen: false, hybrid: None, full_attn_interval: 0, mrope_sections: [0; 4], moe: None };
    check_layer_completeness(&tensors, arch, layers, &dummy)?;
    Ok((tensors, sources, None))
}

fn normalize_hf_name(hf: &str, arch: HfArch, is_cond_gen: bool) -> Option<String> {
    if hf.ends_with(".rotary_emb.inv_freq")
        || hf.ends_with(".attention.masked_bias")
        || hf.ends_with(".attention.bias")
    {
        return None;
    }
    let stripped = if is_cond_gen {
        if hf.starts_with("model.visual.") || hf.starts_with("visual.") {
            return None;
        }
        if let Some(r) = hf.strip_prefix("model.language_model.") {
            if r.starts_with("lm_head.") { r.to_string() } else { format!("model.{r}") }
        } else if let Some(r) = hf.strip_prefix("language_model.lm_head.") {
            format!("lm_head.{r}")
        } else {
            hf.to_string()
        }
    } else {
        hf.to_string()
    };
    if arch.is_hybrid() && (stripped.starts_with("mtp.") || stripped.starts_with("model.mtp.")) {
        return None;
    }
    Some(stripped)
}
