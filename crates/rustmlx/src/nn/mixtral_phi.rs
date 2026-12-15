//! Mixtral (`model_type = "mixtral"`, `block_sparse_moe`) and Phi-4 / Phi-3 (`model_type = "phi3"`,
//! fused `self_attn.qkv_proj` and `mlp.gate_up_proj`) SafeTensors & GGUF-mapped weight loaders.

use super::{Config, Linear, Mlp, Projections, Quantization, Weights, cfg_err};
use crate::json::Json;
use crate::moe::{Experts, MAX_EXPERTS, MoeConfig, SparseMoe};
use crate::{Array, Error, Result};

/// Parse a Mixtral-style MoE `config.json` (`num_local_experts`, `num_experts_per_tok`,
/// `intermediate_size`) when `MoeConfig::from_json` (`num_experts`) returned `None`.
pub(super) fn mixtral_moe_from_json(t: &Json) -> Result<Option<MoeConfig>> {
    let int = |k: &str| t.get(k).and_then(Json::as_u64).and_then(|v| usize::try_from(v).ok());
    let mt = t.get("model_type").and_then(Json::as_str);
    let num_experts = match int("num_local_experts") {
        Some(0) | None if mt == Some("mixtral") => {
            return Err(cfg_err("mixtral config needs positive integer num_local_experts"));
        }
        Some(0) | None => return Ok(None),
        Some(n) => n,
    };
    if num_experts > MAX_EXPERTS {
        return Err(Error::Unsupported(format!(
            "config.json: num_local_experts {num_experts} exceeds {MAX_EXPERTS}"
        )));
    }
    let num_experts_per_tok = match int("num_experts_per_tok") {
        Some(k) => k,
        None if mt == Some("mixtral") => 2,
        None => return Err(cfg_err("MoE config needs integer num_experts_per_tok")),
    };
    if num_experts_per_tok == 0 || num_experts_per_tok > num_experts {
        return Err(cfg_err(format!(
            "num_experts_per_tok ({num_experts_per_tok}) must be in 1..={num_experts}"
        )));
    }
    let moe_intermediate_size = int("moe_intermediate_size")
        .or_else(|| int("intermediate_size"))
        .filter(|&w| w > 0)
        .ok_or_else(|| cfg_err("MoE config needs positive integer intermediate_size"))?;
    let norm_topk_prob = match t.get("norm_topk_prob").filter(|v| !v.is_null()) {
        None => true, // HF MixtralSparseMoeBlock renormalises top-k softmax weights by their sum
        Some(v) => v.as_bool().ok_or_else(|| cfg_err("norm_topk_prob must be a bool"))?,
    };
    Ok(Some(MoeConfig {
        num_experts,
        num_experts_per_tok,
        moe_intermediate_size,
        shared_intermediate_size: None,
        norm_topk_prob,
        decoder_sparse_step: 1,
        mlp_only_layers: vec![],
        sigmoid_pre_input: false,
        v3_routing: Default::default(),
    }))
}

/// Load either fused `self_attn.qkv_proj` (Phi-4 / Phi-3) or separate `self_attn.{q,k,v}_proj`.
pub(super) fn load_attention_qkv(
    w: &Weights,
    l: &str,
    config: &Config,
    output_gate: bool,
    g: Option<&Quantization>,
) -> Result<Projections> {
    let qkv_name = format!("{l}.self_attn.qkv_proj");
    let has_fused = w.contains(&format!("{qkv_name}.weight"));
    let has_sep = ["q_proj", "k_proj", "v_proj"]
        .iter()
        .any(|s| w.contains(&format!("{l}.self_attn.{s}.weight")));
    if has_fused && has_sep {
        return Err(Error::Format(format!(
            "{l}.self_attn: cannot mix fused qkv_proj with separate q_proj/k_proj/v_proj"
        )));
    }
    if has_fused {
        if output_gate {
            return Err(Error::Format(format!(
                "{qkv_name}: fused qkv_proj is not supported with gated attention"
            )));
        }
        let q_dim = config.num_heads * config.head_dim;
        let kv_dim = config.num_kv_heads * config.head_dim;
        let want_out = q_dim + 2 * kv_dim;
        let layer = Linear::load(w, &qkv_name, g)?;
        if layer.in_features() != config.hidden_size || layer.out_features() != want_out {
            return Err(Error::Format(format!(
                "{qkv_name} is [{}, {}], expected [{want_out}, {}]",
                layer.out_features(),
                layer.in_features(),
                config.hidden_size
            )));
        }
        return Ok(Projections::Fused { layer, sizes: vec![q_dim, kv_dim, kv_dim] });
    }
    let q = Linear::load(w, &format!("{l}.self_attn.q_proj"), g)?;
    let want = config.num_heads * config.head_dim * if output_gate { 2 } else { 1 };
    if output_gate && q.out_features() != want {
        return Err(Error::Format(format!(
            "{l}.self_attn.q_proj has {} outputs; a gated attention needs {want}",
            q.out_features()
        )));
    }
    let k = Linear::load(w, &format!("{l}.self_attn.k_proj"), g)?;
    let v = Linear::load(w, &format!("{l}.self_attn.v_proj"), g)?;
    Projections::new(vec![q, k, v])
}

/// Load either fused `mlp.gate_up_proj` (Phi-4 / Phi-3) or separate `mlp.{gate,up}_proj`.
pub(super) fn load_dense_mlp(
    w: &Weights,
    l: &str,
    config: &Config,
    g: Option<&Quantization>,
) -> Result<Mlp> {
    let gu_name = format!("{l}.mlp.gate_up_proj");
    let has_fused = w.contains(&format!("{gu_name}.weight"));
    let has_sep = ["gate_proj", "up_proj"]
        .iter()
        .any(|s| w.contains(&format!("{l}.mlp.{s}.weight")));
    if has_fused && has_sep {
        return Err(Error::Format(format!(
            "{l}.mlp: cannot mix fused gate_up_proj with separate gate_proj/up_proj"
        )));
    }
    let gate_up = if has_fused {
        let inter = config.intermediate_size;
        let want_out = 2 * inter;
        let layer = Linear::load(w, &gu_name, g)?;
        if layer.in_features() != config.hidden_size || layer.out_features() != want_out {
            return Err(Error::Format(format!(
                "{gu_name} is [{}, {}], expected [{want_out}, {}]",
                layer.out_features(),
                layer.in_features(),
                config.hidden_size
            )));
        }
        Projections::Fused { layer, sizes: vec![inter, inter] }
    } else {
        Projections::new(vec![
            Linear::load(w, &format!("{l}.mlp.gate_proj"), g)?,
            Linear::load(w, &format!("{l}.mlp.up_proj"), g)?,
        ])?
    };
    Ok(Mlp { gate_up, down: Linear::load(w, &format!("{l}.mlp.down_proj"), g)? })
}

/// Load a sparse MoE block from either `{l}.mlp` (Qwen-MoE, GGUF-mapped Mixtral) or
/// `{l}.block_sparse_moe` (Hugging Face / `mlx-lm` Mixtral).
pub(super) fn load_layer_moe(
    w: &Weights,
    l: &str,
    config: &Config,
    mc: &MoeConfig,
    g: Option<&Quantization>,
) -> Result<SparseMoe> {
    let mlp_prefix = format!("{l}.mlp");
    let bsm_prefix = format!("{l}.block_sparse_moe");
    let has_mlp = w.contains(&format!("{mlp_prefix}.gate.weight"));
    let has_bsm = w.contains(&format!("{bsm_prefix}.gate.weight"));
    if has_mlp && has_bsm {
        return Err(Error::Format(format!(
            "{l}: cannot mix {mlp_prefix}.gate and {bsm_prefix}.gate"
        )));
    }
    if !has_bsm {
        return SparseMoe::load(w, &mlp_prefix, mc, g);
    }
    let router = Linear::load(w, &format!("{bsm_prefix}.gate"), g)?;
    if matches!(&router, Linear::Dense { bias: Some(_), .. } | Linear::Quantized { bias: Some(_), .. } | Linear::Gguf { bias: Some(_), .. }) {
        return Err(Error::Unsupported(format!("{bsm_prefix}.gate has a bias")));
    }
    if router.in_features() != config.hidden_size || router.out_features() != mc.num_experts {
        return Err(Error::Format(format!(
            "{bsm_prefix}.gate is [{}, {}], expected [{}, {}]",
            router.out_features(),
            router.in_features(),
            mc.num_experts,
            config.hidden_size
        )));
    }
    let sw = format!("{bsm_prefix}.switch_mlp");
    let ep = format!("{bsm_prefix}.experts");
    let has_sw = w.contains(&format!("{sw}.gate_proj.weight"));
    let has_v5 = w.contains(&format!("{ep}.gate_up_proj")) || w.contains(&format!("{ep}.gate_up_proj.weight"));
    let has_pe = w.contains(&format!("{ep}.0.w1.weight"));
    if usize::from(has_sw) + usize::from(has_v5) + usize::from(has_pe) > 1 {
        return Err(Error::Format(format!(
            "{bsm_prefix}: ambiguous expert layout (multiple of switch_mlp, fused experts, per-expert w1/w2/w3)"
        )));
    }
    let (gate, up, down) = if has_sw {
        (
            Experts::load(w, &format!("{sw}.gate_proj"), g)?,
            Experts::load(w, &format!("{sw}.up_proj"), g)?,
            Experts::load(w, &format!("{sw}.down_proj"), g)?,
        )
    } else if has_v5 {
        if w.contains(&format!("{ep}.gate_up_proj.scales")) || w.contains(&format!("{ep}.down_proj.scales")) {
            return Err(Error::Unsupported(format!("{ep}: quantised fused gate_up_proj experts")));
        }
        Experts::load_hf_fused_v5(w, &ep, mc)?
    } else {
        if w.contains(&format!("{ep}.{}.w1.weight", mc.num_experts)) {
            return Err(Error::Format(format!(
                "{ep}: found expert {}, config has num_experts = {}",
                mc.num_experts, mc.num_experts
            )));
        }
        (
            load_mixtral_per_expert(w, &ep, "w1", mc.num_experts, g)?,
            load_mixtral_per_expert(w, &ep, "w3", mc.num_experts, g)?,
            load_mixtral_per_expert(w, &ep, "w2", mc.num_experts, g)?,
        )
    };
    let (d, im) = (config.hidden_size, mc.moe_intermediate_size);
    for (label, ex, want) in [("gate/w1", &gate, (im, d)), ("up/w3", &up, (im, d)), ("down/w2", &down, (d, im))] {
        if ex.num_experts() != mc.num_experts || ex.dims() != want {
            return Err(Error::Format(format!(
                "{bsm_prefix} {label}: {} experts of {:?}, expected {} of {want:?}",
                ex.num_experts(),
                ex.dims(),
                mc.num_experts
            )));
        }
    }
    Ok(SparseMoe {
        router,
        gate,
        up,
        down,
        top_k: mc.num_experts_per_tok,
        norm_topk_prob: mc.norm_topk_prob,
        sigmoid_pre_input: mc.sigmoid_pre_input,
        v3_routing: mc.v3_routing.clone(),
        exp_probs_b: None,
        shared: None,
    })
}

/// Load `{ep}.{0..num_experts}.{proj}` as `Experts::Dense` or stacked `Experts::Quantized`.
fn load_mixtral_per_expert(
    w: &Weights,
    ep: &str,
    proj: &str,
    num_experts: usize,
    g: Option<&Quantization>,
) -> Result<Experts> {
    if !w.contains(&format!("{ep}.0.{proj}.scales")) {
        for e in 0..num_experts {
            if w.contains(&format!("{ep}.{e}.{proj}.bias")) {
                return Err(Error::Unsupported(format!("{ep}.{e}.{proj} has a bias")));
            }
            if w.contains(&format!("{ep}.{e}.{proj}.scales")) {
                return Err(Error::Format(format!("{ep}.{e}.{proj}: mixed quantised/dense experts")));
            }
        }
        return Experts::load_hf_per_expert(w, ep, proj, num_experts);
    }
    let (mut wqs, mut scs, mut bis) = (Vec::with_capacity(num_experts), Vec::with_capacity(num_experts), Vec::with_capacity(num_experts));
    let mut cfg_gb: Option<(usize, u32)> = None;
    for e in 0..num_experts {
        let name = format!("{ep}.{e}.{proj}");
        match Linear::load(w, &name, g)? {
            Linear::Quantized { wq, scales, biases, group, bits, bias: None } => {
                if let Some((g0, b0)) = cfg_gb {
                    if (group, bits) != (g0, b0) {
                        return Err(Error::Format(format!("{name}: inconsistent quantisation ({group}, {bits}) vs ({g0}, {b0})")));
                    }
                } else {
                    cfg_gb = Some((group, bits));
                }
                wqs.push(wq.try_reshape(&[1, wq.shape()[0], wq.shape()[1]])?);
                scs.push(scales.try_reshape(&[1, scales.shape()[0], scales.shape()[1]])?);
                bis.push(biases.try_reshape(&[1, biases.shape()[0], biases.shape()[1]])?);
            }
            Linear::Quantized { bias: Some(_), .. } => {
                return Err(Error::Unsupported(format!("{name} has a bias")));
            }
            _ => return Err(Error::Format(format!("{name}: mixed quantised/dense experts"))),
        }
    }
    let (group, bits) = cfg_gb.ok_or_else(|| Error::Format(format!("{ep}: empty experts")))?;
    let cat = |xs: &[Array]| -> Result<Array> {
        let refs: Vec<&Array> = xs.iter().collect();
        Array::try_concatenate(&refs, 0)
    };
    let (wq, scales, biases) = (cat(&wqs)?, cat(&scs)?, cat(&bis)?);
    crate::eval(&[&wq, &scales, &biases])?;
    Ok(Experts::Quantized { wq, scales, biases, group, bits })
}
