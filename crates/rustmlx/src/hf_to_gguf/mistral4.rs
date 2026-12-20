//! Mistral Small 4 (`Mistral4ForCausalLM`, or `Mistral3ForConditionalGeneration` with a `mistral4`
//! `text_config`) -> GGUF `mistral4`, as the reference converter writes it: the DeepSeek MLA layout
//! (`kv_b_proj` split into the absorbed `attn_k_b` / `attn_v_b`), the stacked 3-D experts kept
//! fused (`ffn_gate_up_exps`, `ffn_down_exps`), the shared expert, the vision tower dropped, plus
//! the Llama-4 query temperature (`attention.temperature_scale` / `temperature_length`, which the
//! reference omits). FP8 checkpoints (`quantization_config`) are refused.

use super::hybrid_moe::TensorSource;
use super::{ConvertOptions, Conversion, HfArch, PlannedTensor, ferr, metadata, sampling_metadata, shard_paths, tensor_type, unsup};
use crate::gguf::{GgmlType, Value};
use crate::json::Json;
use crate::safetensors::SafeTensors;
use crate::{Device, Result};
use std::path::Path;

/// Whether `root` (a `config.json`) is a Mistral Small 4 checkpoint.
pub(super) fn is_mistral4(root: &Json) -> bool {
    let mt = |j: &Json| j.get("model_type").and_then(Json::as_str) == Some("mistral4");
    mt(root) || root.get("text_config").is_some_and(mt) || root.get("architectures").and_then(Json::as_array).and_then(|a| a.first()).and_then(Json::as_str) == Some("Mistral4ForCausalLM")
}

/// The text-only tensor name (`model.layers.N...`, `model.embed_tokens...`, `lm_head...`) of a
/// checkpoint tensor, `None` for the vision tower, the projector and rotary buffers.
fn normalize(name: &str) -> Option<String> {
    const SKIP: [&str; 4] = ["vision_tower.", "multi_modal_projector.", "model.vision_tower.", "model.multi_modal_projector."];
    if SKIP.iter().any(|p| name.starts_with(p)) || name.ends_with(".rotary_emb.inv_freq") {
        return None;
    }
    Some(if let Some(r) = name.strip_prefix("model.language_model.") {
        format!("model.{r}")
    } else {
        name.strip_prefix("language_model.").unwrap_or(name).to_string()
    })
}

fn gguf_name(hf: &str, layers: usize) -> Result<String> {
    let bad = || unsup(format!("tensor {hf:?} has no GGUF counterpart for mistral4"));
    match hf {
        "model.embed_tokens.weight" => return Ok("token_embd.weight".into()),
        "model.norm.weight" => return Ok("output_norm.weight".into()),
        "lm_head.weight" => return Ok("output.weight".into()),
        _ => {}
    }
    let rest = hf.strip_prefix("model.layers.").ok_or_else(bad)?;
    let (l, part) = rest.split_once('.').ok_or_else(bad)?;
    let i = l.parse::<usize>().ok().filter(|&i| i < layers && l == i.to_string()).ok_or_else(bad)?;
    let p = match part {
        "input_layernorm.weight" => "attn_norm.weight",
        "post_attention_layernorm.weight" => "ffn_norm.weight",
        "self_attn.q_proj.weight" => "attn_q.weight",
        "self_attn.q_a_proj.weight" => "attn_q_a.weight",
        "self_attn.q_a_layernorm.weight" => "attn_q_a_norm.weight",
        "self_attn.q_b_proj.weight" => "attn_q_b.weight",
        "self_attn.kv_a_proj_with_mqa.weight" => "attn_kv_a_mqa.weight",
        "self_attn.kv_a_layernorm.weight" => "attn_kv_a_norm.weight",
        "self_attn.o_proj.weight" => "attn_output.weight",
        "mlp.gate_proj.weight" => "ffn_gate.weight",
        "mlp.up_proj.weight" => "ffn_up.weight",
        "mlp.down_proj.weight" => "ffn_down.weight",
        "mlp.gate.weight" => "ffn_gate_inp.weight",
        "mlp.shared_experts.gate_proj.weight" => "ffn_gate_shexp.weight",
        "mlp.shared_experts.up_proj.weight" => "ffn_up_shexp.weight",
        "mlp.shared_experts.down_proj.weight" => "ffn_down_shexp.weight",
        "mlp.experts.gate_up_proj" | "mlp.experts.gate_up_proj.weight" => "ffn_gate_up_exps.weight",
        "mlp.experts.down_proj" | "mlp.experts.down_proj.weight" => "ffn_down_exps.weight",
        _ => return Err(bad()),
    };
    Ok(format!("blk.{i}.{p}"))
}

struct Dims {
    layers: usize,
    heads: usize,
    nope: usize,
    rope: usize,
    v: usize,
    kv_lora: usize,
    experts: usize,
}

/// Plan the conversion of the Mistral Small 4 directory `dir` (no tensor data is read yet).
pub(super) fn plan(dir: &Path, opts: &ConvertOptions, root: &Json) -> Result<Conversion> {
    let cfg = root.get("text_config").filter(|v| !v.is_null()).unwrap_or(root);
    // the quantisation block sits at the root of the released FP8 checkpoint; a text config may carry one too
    if [root, cfg].iter().any(|c| c.get("quantization_config").is_some_and(|q| !q.is_null()) || c.get("quantization").is_some_and(|q| !q.is_null())) {
        return Err(unsup("Mistral Small 4 FP8 (quantization_config) checkpoints are not converted: convert from a bfloat16 export"));
    }
    let int = |k: &str| -> Result<usize> {
        cfg.get(k).and_then(Json::as_u64).map(|v| v as usize).ok_or_else(|| ferr(format!("config.json lacks {k}")))
    };
    let flt = |k: &str, d: f64| cfg.get(k).filter(|v| !v.is_null()).map_or(Ok(d), |v| v.as_f64().ok_or_else(|| ferr(format!("config.json {k} is not a number"))));
    if cfg.get("rope_interleave").and_then(Json::as_bool) == Some(false) {
        return Err(unsup("rope_interleave false"));
    }
    let dm = Dims {
        layers: int("num_hidden_layers")?,
        heads: int("num_attention_heads")?,
        nope: int("qk_nope_head_dim")?,
        rope: int("qk_rope_head_dim")?,
        v: int("v_head_dim")?,
        kv_lora: int("kv_lora_rank")?,
        experts: int("n_routed_experts")?,
    };
    let rp = cfg.get("rope_parameters").filter(|v| !v.is_null()).ok_or_else(|| unsup("config.json without rope_parameters (YaRN)"))?;
    let rf = |k: &str| rp.get(k).and_then(Json::as_f64);
    if rp.get("rope_type").or_else(|| rp.get("type")).and_then(Json::as_str) != Some("yarn") {
        return Err(unsup("rope_parameters other than yarn"));
    }
    let (factor, orig) = (rf("factor").ok_or_else(|| ferr("rope_parameters lacks factor"))?, rf("original_max_position_embeddings").ok_or_else(|| ferr("rope_parameters lacks original_max_position_embeddings"))?);
    let mscale_all = rf("mscale_all_dim").unwrap_or(0.0);
    let groups = cfg.get("n_group").and_then(Json::as_u64).unwrap_or(1) as u32;
    let q_lora = cfg.get("q_lora_rank").and_then(Json::as_u64).filter(|&r| r > 0);
    let shards: Vec<SafeTensors> = shard_paths(dir)?.iter().map(|p| SafeTensors::open(p, Device::Cpu)).collect::<Result<_>>()?;
    let mut tensors: Vec<PlannedTensor> = Vec::new();
    let mut sources: Vec<TensorSource> = Vec::new();
    let mut push = |hf_name: &str, name: String, dims: Vec<usize>, dtype: &str, src: TensorSource| {
        let ty = tensor_type(&name, dims.len(), opts.outtype);
        tensors.push(PlannedTensor { hf_name: hf_name.to_string(), name, dims, src_dtype: dtype.to_string(), ty });
        sources.push(src);
    };
    for (si, st) in shards.iter().enumerate() {
        let mut infos = st.tensors().to_vec();
        infos.sort_by(|a, b| a.name.cmp(&b.name));
        for t in infos {
            let Some(n) = normalize(&t.name) else { continue };
            if !matches!(t.dtype.as_str(), "F16" | "BF16" | "F32") {
                return Err(unsup(format!("tensor {:?} has dtype {}", t.name, t.dtype)));
            }
            let dims: Vec<usize> = t.shape.iter().rev().copied().collect();
            if let Some(rest) = n.strip_prefix("model.layers.").filter(|r| r.ends_with(".self_attn.kv_b_proj.weight")) {
                let i: usize = rest.split('.').next().and_then(|l| l.parse().ok()).filter(|&i| i < dm.layers).ok_or_else(|| ferr(format!("tensor {:?}", t.name)))?;
                let (h, nope, v, c) = (dm.heads, dm.nope, dm.v, dm.kv_lora);
                if t.shape != [h * (nope + v), c] {
                    return Err(ferr(format!("tensor {:?}: shape {:?}, expected [{}, {c}]", t.name, t.shape, h * (nope + v))));
                }
                let src = |value: bool| TensorSource::KvB { shard: si, hf_name: t.name.clone(), heads: h, nope, v, c, value };
                push(&t.name, format!("blk.{i}.attn_k_b.weight"), vec![nope, c, h], &t.dtype, src(false));
                push(&t.name, format!("blk.{i}.attn_v_b.weight"), vec![c, v, h], &t.dtype, src(true));
                continue;
            }
            let name = gguf_name(&n, dm.layers)?;
            let src = if name.contains("_exps.") {
                if t.shape.len() != 3 || t.shape[0] != dm.experts {
                    return Err(ferr(format!("tensor {:?}: shape {:?} is not [{} experts, rows, cols]", t.name, t.shape, dm.experts)));
                }
                TensorSource::ExpertSlice3D { shard: si, hf_name: t.name.clone(), num_experts: t.shape[0], total_rows: t.shape[1], row_start: 0, row_end: t.shape[1], cols: t.shape[2] }
            } else {
                TensorSource::Direct { shard: si, hf_name: t.name.clone() }
            };
            push(&t.name, name, dims, &t.dtype, src);
        }
    }
    for req in ["token_embd.weight", "output_norm.weight", "blk.0.attn_kv_a_mqa.weight", "blk.0.attn_k_b.weight"] {
        if !tensors.iter().any(|t| t.name == req) {
            return Err(ferr(format!("no tensor maps to {req}")));
        }
    }
    if let Some(dup) = tensors.iter().enumerate().find(|(i, t)| tensors[..*i].iter().any(|u| u.name == t.name)) {
        return Err(ferr(format!("tensor {:?} appears twice", dup.1.hf_name)));
    }
    let a = "mistral4";
    let k = |s: &str| format!("{a}.{s}");
    let u = |x: usize| Value::U32(x as u32);
    let total: u64 = tensors.iter().map(|t| t.dims.iter().product::<usize>() as u64).sum();
    let mut md: Vec<(String, Value)> = vec![("general.architecture".into(), Value::String(a.into())), ("general.type".into(), Value::String("model".into()))];
    md.extend(sampling_metadata(dir)?);
    md.extend(metadata::name_metadata(dir, cfg, opts.name.as_deref(), total)?);
    md.push((k("block_count"), u(dm.layers)));
    md.push((k("context_length"), u(int("max_position_embeddings")?)));
    md.push((k("embedding_length"), u(int("hidden_size")?)));
    md.push((k("feed_forward_length"), u(int("intermediate_size")?)));
    md.push((k("attention.head_count"), u(dm.heads)));
    md.push((k("attention.head_count_kv"), u(1)));
    md.push((k("rope.scaling.type"), Value::String("yarn".into())));
    md.push((k("rope.scaling.factor"), Value::F32(factor as f32)));
    md.push((k("rope.scaling.original_context_length"), u(orig as usize)));
    md.push((k("rope.scaling.yarn_beta_fast"), Value::F32(rf("beta_fast").unwrap_or(32.0) as f32)));
    md.push((k("rope.scaling.yarn_beta_slow"), Value::F32(rf("beta_slow").unwrap_or(1.0) as f32)));
    md.push((k("rope.freq_base"), Value::F32(rf("rope_theta").or(cfg.get("rope_theta").and_then(Json::as_f64)).unwrap_or(10000.0) as f32)));
    md.push((k("attention.layer_norm_rms_epsilon"), Value::F32(flt("rms_norm_eps", 1e-6)? as f32)));
    md.push((k("expert_used_count"), u(int("num_experts_per_tok")?)));
    md.push((k("expert_group_count"), Value::U32(groups)));
    md.push((k("expert_group_used_count"), Value::U32(cfg.get("topk_group").and_then(Json::as_u64).unwrap_or(1) as u32)));
    md.push((k("attention.key_length"), u(dm.kv_lora + dm.rope)));
    md.push((k("attention.value_length"), u(dm.kv_lora)));
    md.push((k("leading_dense_block_count"), u(cfg.get("first_k_dense_replace").and_then(Json::as_u64).unwrap_or(0) as usize)));
    md.push((k("vocab_size"), u(int("vocab_size")?)));
    if let Some(q) = q_lora {
        md.push((k("attention.q_lora_rank"), u(q as usize)));
    }
    md.push((k("attention.kv_lora_rank"), u(dm.kv_lora)));
    md.push((k("attention.key_length_mla"), u(dm.nope + dm.rope)));
    md.push((k("attention.value_length_mla"), u(dm.v)));
    md.push((k("expert_feed_forward_length"), u(int("moe_intermediate_size")?)));
    md.push((k("expert_count"), u(dm.experts)));
    md.push((k("expert_shared_count"), u(cfg.get("n_shared_experts").and_then(Json::as_u64).unwrap_or(0) as usize)));
    md.push((k("expert_weights_scale"), Value::F32(flt("routed_scaling_factor", 1.0)? as f32)));
    if cfg.get("norm_topk_prob").and_then(Json::as_bool) == Some(true) {
        md.push((k("expert_weights_norm"), Value::Bool(true)));
    }
    md.push((k("rope.dimension_count"), u(dm.rope)));
    // the reference reads this key as `0.1 * mscale_all_dim`
    md.push((k("rope.scaling.yarn_log_multiplier"), Value::F32((0.1 * mscale_all) as f32)));
    if let Some(beta) = rf("llama_4_scaling_beta") {
        md.push((k("attention.temperature_scale"), Value::F32(beta as f32)));
        md.push((k("attention.temperature_length"), u(orig as usize)));
    }
    md.push(("general.file_type".into(), Value::U32(match opts.outtype {
        GgmlType::F32 => 0,
        GgmlType::F16 => 1,
        _ => 32,
    })));
    md.push(("general.quantization_version".into(), Value::U32(2)));
    md.extend(super::tokenizer::tokenizer_metadata(dir, HfArch::Mistral4, int("vocab_size")?, cfg, opts.pre_tokenizer.as_deref())?);
    Ok(Conversion::from_parts(HfArch::Mistral4, md, tensors, shards, sources))
}
