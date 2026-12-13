//! Qwen3.5 hybrid (`qwen35`, `qwen35moe`) and Qwen2/3-MoE (`qwen2moe`, `qwen3moe`, `qwen35moe`)
//! extensions for `hf_to_gguf`: `text_config` unwrapping, hybrid/MoE metadata, value-head tiling,
//! zero-centred norm (`1 + w`) & `ssm_a` (`-exp(A_log)`) conversion, stacked linear projections
//! (`attn_qkv_gate`, `ssm_beta_alpha`), and 2-D/v5-3-D/packed-3-D MoE expert packing.

use super::{HfArch, PlannedTensor, ferr, tensor_type, unsup};
use crate::gguf::{ArrayValue, GgmlType, Value};
use crate::json::Json;
use crate::linear::{HybridConfig, LayerKind, LinearAttnConfig};
use crate::moe::MoeConfig;
use crate::safetensors::{SafeTensors, TensorInfo};
use crate::Result;
use std::collections::BTreeMap;

/// Source and transformation of one planned GGUF tensor.
#[derive(Clone, Debug)]
pub(super) enum TensorSource {
    /// 1:1 tensor copy / dtype cast (plus `llama` Q/K RoPE row permutation when `arch == Llama`).
    Direct { shard: usize, hf_name: String },
    /// Qwen3.5 zero-centred RMSNorm weight: `add(f32(w), 1.0)` stored as `F32`.
    ZeroCentredNorm { shard: usize, hf_name: String },
    /// 1-D `[D]` (or squeezed `[1, D]`) stored as `F32` (`ffn_gate_inp_shexp.weight`).
    Squeeze1DF32 { shard: usize, hf_name: String, len: usize },
    /// Qwen3.5 `A_log` (`exp_neg = true`: `-exp(f32(w))`) or `dt_bias` (`exp_neg = false`),
    /// optionally tiled from grouped `[Hk, R]` to `[R, Hk]` value-head order, stored as `F32`.
    SsmVector { shard: usize, hf_name: String, exp_neg: bool },
    /// Qwen3.5 `conv1d.weight` `[C, 1, K]` squeezed to `[C, K]` (`dims = [K, C]`), value-head
    /// rows from `2 * Hk * Dk` tiled when `Hk < Hv`, stored as `F32`.
    SsmConv1d { shard: usize, hf_name: String },
    /// Qwen3.5 `linear_attn.out_proj.weight` `[D, Hv * Dv]` (`dims = [Hv * Dv, D]`), input
    /// columns tiled by `Dv` when `Hk < Hv`, stored as `ty`.
    SsmOut { shard: usize, hf_name: String },
    /// Qwen3.5 stacked linear projections: `[in_proj_qkv | in_proj_z]` (`qkv_gate = true`) or
    /// `[in_proj_b | in_proj_a]` (`qkv_gate = false`), each tiled on rows before concatenation.
    SsmStacked { a: (usize, String), b: (usize, String), qkv_gate: bool },
    /// Per-expert 2-D `mlp.experts.{0..E}.{proj}.weight` (`[out, in]`) stacked in expert order
    /// into 3-D `[E, out, in]` (`dims = [in, out, E]`).
    ExpertStack2D { experts: Vec<(usize, String)>, rows: usize, cols: usize },
    /// 3-D `[E, total_rows, cols]` tensor sliced along axis 1 (`row_start..row_end`) into
    /// `[E, row_end - row_start, cols]` (`dims = [cols, row_end - row_start, E]`).
    ExpertSlice3D {
        shard: usize,
        hf_name: String,
        num_experts: usize,
        total_rows: usize,
        row_start: usize,
        row_end: usize,
        cols: usize,
    },
}

/// Extra parsed configuration for hybrid and/or MoE architectures.
pub(super) struct ExtraConfig {
    pub is_cond_gen: bool,
    pub hybrid: Option<HybridConfig>,
    pub full_attn_interval: usize,
    pub mrope_sections: [i32; 4],
    pub moe: Option<MoeConfig>,
}

/// Unwrap `config.json` (handling `Qwen3_5*ForConditionalGeneration`'s `text_config`), refusing
/// quantised checkpoints and unsupported multimodal wrappers.
pub(super) fn prepare_config(root: &Json) -> Result<(HfArch, ExtraConfig, Json)> {
    if root.get("quantization_config").is_some() || root.get("quantization").is_some() {
        return Err(unsup("multimodal or quantised checkpoints"));
    }
    let arch_str = root
        .get("architectures")
        .and_then(Json::as_array)
        .and_then(|a| a.first())
        .and_then(Json::as_str)
        .ok_or_else(|| ferr("config.json has no architectures[0]"))?;
    let arch = super::hf_arch(root)?;
    let is_cond_gen = matches!(
        arch_str,
        "Qwen3_5ForConditionalGeneration" | "Qwen3_5MoeForConditionalGeneration"
    );
    let mut eff = if let Some(tc) = root.get("text_config").filter(|v| !v.is_null()) {
        if !is_cond_gen {
            return Err(unsup("multimodal or quantised checkpoints"));
        }
        tc.clone()
    } else {
        root.clone()
    };
    if let Json::Object(kv) = &mut eff {
        for inherit in ["architectures", "_name_or_path", "tie_word_embeddings"] {
            if !kv.iter().any(|(k, v)| k == inherit && !v.is_null())
                && let Some(v) = root.get(inherit)
            {
                kv.retain(|(k, _)| k != inherit);
                kv.push((inherit.into(), v.clone()));
            }
        }
        if !kv.iter().any(|(k, v)| k == "model_type" && !v.is_null()) {
            let default_mt = match arch {
                HfArch::Llama => "llama",
                HfArch::Qwen2 => "qwen2",
                HfArch::Qwen3 => "qwen3",
                HfArch::Qwen2Moe => "qwen2_moe",
                HfArch::Qwen3Moe => "qwen3_moe",
                HfArch::Qwen35 => "qwen3_5_text",
                HfArch::Qwen35Moe => "qwen3_5_moe_text",
            };
            kv.retain(|(k, _)| k != "model_type");
            kv.push(("model_type".into(), Json::String(default_mt.into())));
        }
    }
    let moe = if arch.is_moe() {
        Some(
            MoeConfig::from_json(&eff)?
                .ok_or_else(|| ferr("MoE architecture config.json lacks num_experts"))?,
        )
    } else {
        None
    };
    let (hybrid, full_attn_interval, mrope_sections) = if arch.is_hybrid() {
        let layers = eff
            .get("num_hidden_layers")
            .and_then(Json::as_u64)
            .ok_or_else(|| ferr("config.json lacks num_hidden_layers"))? as usize;
        let hd = eff
            .get("head_dim")
            .and_then(Json::as_u64)
            .ok_or_else(|| ferr("config.json lacks head_dim"))? as usize;
        let hy = crate::linear::hybrid_from_json(&eff, hd, layers, arch.is_moe())?
            .ok_or_else(|| ferr("Qwen3.5 config.json lacks layer_types"))?;
        let interval = eff
            .get("full_attention_interval")
            .filter(|v| !v.is_null())
            .map_or(Ok(4usize), |v| {
                v.as_u64()
                    .map(|x| x as usize)
                    .filter(|&x| x > 0)
                    .ok_or_else(|| ferr("full_attention_interval must be a positive integer"))
            })?;
        let secs = parse_mrope_sections(&eff, hy.rotary_dim)?;
        (Some(hy), interval, secs)
    } else {
        (None, 0, [0; 4])
    };
    Ok((
        arch,
        ExtraConfig { is_cond_gen, hybrid, full_attn_interval, mrope_sections, moe },
        eff,
    ))
}

fn parse_mrope_sections(cfg: &Json, rotary_dim: usize) -> Result<[i32; 4]> {
    let pairs = i32::try_from(rotary_dim / 2).map_err(|_| ferr("rotary_dim overflow"))?;
    let Some(ms) = cfg
        .get("rope_parameters")
        .and_then(|r| r.get("mrope_section"))
        .filter(|v| !v.is_null())
    else {
        let q = pairs / 4;
        return Ok([q, q, pairs - 2 * q, 0]);
    };
    let arr = ms.as_array().ok_or_else(|| ferr("rope_parameters.mrope_section is not an array"))?;
    if arr.is_empty() || arr.len() > 4 {
        return Err(ferr("rope_parameters.mrope_section must have 1..=4 integers"));
    }
    let mut out = [0i32; 4];
    let mut sum = 0i32;
    for (idx, v) in arr.iter().enumerate() {
        let s = v
            .as_u64()
            .and_then(|n| i32::try_from(n).ok())
            .ok_or_else(|| ferr("mrope_section element is not a non-negative integer"))?;
        out[idx] = s;
        sum = sum.checked_add(s).ok_or_else(|| ferr("mrope_section sum overflow"))?;
    }
    if sum != pairs {
        return Err(ferr(format!(
            "mrope_section {arr:?} sums to {sum} rotary pairs, expected {pairs} (rotary_dim {rotary_dim} / 2)"
        )));
    }
    Ok(out)
}

/// Validate `rope_scaling` / `rope_parameters` in `cfg`.
pub(super) fn check_rope_config(cfg: &Json, arch: HfArch) -> Result<()> {
    for k in ["rope_scaling", "rope_parameters"] {
        if let Some(r) = cfg.get(k).filter(|v| !v.is_null()) {
            let ok = r.as_object().is_some_and(|o| {
                o.iter().all(|(fk, fv)| match fk.as_str() {
                    "rope_theta" => true,
                    "rope_type" | "type" => fv.as_str() == Some("default"),
                    "partial_rotary_factor" | "mrope_section" | "mrope_interleaved" => arch.is_hybrid(),
                    _ => false,
                })
            });
            if !ok {
                return Err(unsup(format!("{k} {} (RoPE scaling is not converted)", r.to_json())));
            }
        }
    }
    Ok(())
}

/// Plan all output GGUF tensors across `shards` for `arch`.
pub(super) fn plan_all_tensors(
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

type PendingProj = BTreeMap<usize, Option<(usize, String, Vec<usize>, String)>>;

#[allow(clippy::too_many_arguments)]
fn plan_linear_attn_tensor(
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
            let Some(name) = super::gguf_tensor_name(&t.name, arch, layers)? else { continue };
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

/// Append architecture-specific hybrid (`qwen35*`) and MoE (`*moe`) metadata keys before `general.file_type`.
pub(super) fn append_arch_metadata(
    md: &mut Vec<(String, Value)>,
    arch: HfArch,
    extra: &ExtraConfig,
    shared_ff: Option<usize>,
) {
    let a = arch.gguf_name();
    let k = |s: &str| format!("{a}.{s}");
    if let Some(hy) = &extra.hybrid {
        let l = &hy.linear;
        md.push((k("ssm.conv_kernel"), Value::U32(l.conv_kernel as u32)));
        md.push((k("ssm.state_size"), Value::U32(l.k_head_dim as u32)));
        md.push((k("ssm.group_count"), Value::U32(l.num_k_heads as u32)));
        md.push((k("ssm.time_step_rank"), Value::U32(l.num_v_heads as u32)));
        md.push((k("ssm.inner_size"), Value::U32((l.num_v_heads * l.v_head_dim) as u32)));
        md.push((k("full_attention_interval"), Value::U32(extra.full_attn_interval as u32)));
        let periodic = hy
            .layer_types
            .iter()
            .enumerate()
            .all(|(i, &lt)| (lt == LayerKind::Linear) == !(i + 1).is_multiple_of(extra.full_attn_interval));
        if !periodic {
            let flags = hy.layer_types.iter().map(|&lt| lt == LayerKind::Linear).collect();
            md.push((k("attention.recurrent_layers"), Value::Array(ArrayValue::Bool(flags))));
        }
        md.push((k("rope.dimension_count"), Value::U32(hy.rotary_dim as u32)));
        md.push((
            k("rope.dimension_sections"),
            Value::Array(ArrayValue::I32(extra.mrope_sections.to_vec())),
        ));
    }
    if let Some(mc) = &extra.moe {
        md.push((k("expert_count"), Value::U32(mc.num_experts as u32)));
        md.push((k("expert_used_count"), Value::U32(mc.num_experts_per_tok as u32)));
        md.push((k("expert_feed_forward_length"), Value::U32(mc.moe_intermediate_size as u32)));
        if let Some(sff) = shared_ff.filter(|&w| w > 0) {
            md.push((k("expert_shared_feed_forward_length"), Value::U32(sff as u32)));
        }
        md.push((k("expert_weights_norm"), Value::Bool(mc.norm_topk_prob)));
        if mc.decoder_sparse_step > 1 {
            md.push((k("interleave_moe_layer_step"), Value::U32(mc.decoder_sparse_step as u32)));
        }
    }
}
