//! Qwen3.5 hybrid (`qwen35`, `qwen35moe`) and Qwen2/3-MoE (`qwen2moe`, `qwen3moe`, `qwen35moe`)
//! extensions for `hf_to_gguf`: `text_config` unwrapping, hybrid/MoE metadata, value-head tiling,
//! zero-centred norm (`1 + w`) & `ssm_a` (`-exp(A_log)`) conversion, stacked linear projections
//! (`attn_qkv_gate`, `ssm_beta_alpha`), and 2-D/v5-3-D/packed-3-D MoE expert packing.

mod linear_attn;
mod plan;

pub(super) use plan::plan_all_tensors;

use super::{HfArch, ferr, unsup};
use crate::gguf::{ArrayValue, Value};
use crate::json::Json;
use crate::linear::{HybridConfig, LayerKind};
use crate::moe::MoeConfig;
use crate::Result;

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
    /// Mistral Small 4 `self_attn.kv_b_proj.weight` `[H * (nope + v), c]`: the absorbed key part
    /// transposed to `[H, c, nope]` (`value = false`) or the value part `[H, v, c]`.
    KvB { shard: usize, hf_name: String, heads: usize, nope: usize, v: usize, c: usize, value: bool },
    /// A tensor the converter computes rather than reads (`rope_freqs.weight`), stored as `F32`.
    Generated { values: Vec<f32> },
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
                HfArch::Mistral4 => "mistral4",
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
