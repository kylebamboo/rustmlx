//! LoRA / QLoRA memory estimation and dense-float base model inspection for `merge_into`.

use crate::lora::saved;
use crate::lora::{LoraConfig, Module};
use crate::moe::Experts;
use crate::nn::{FeedForward, Linear, LlamaModel, Mixer, Projections, RmsNorm};
use crate::{Dtype, Error, Result};

/// Upfront parameter and buffer-footprint estimate for [`crate::lora::LoraAdapter`] + [`crate::lora::LoraTrainer`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoraMemoryEstimate {
    /// True when the base model holds any MLX-quantised or GGUF weights (QLoRA); false when every
    /// model weight is dense floating-point (`bf16`/`f16`/`f32` ordinary LoRA).
    pub is_qlora: bool,
    /// Human-readable summary of the base model's weight storage (e.g. `"bf16 dense"`, `"MLX 4-bit"`, `"GGUF"`).
    pub base_summary: String,
    /// Resident base-model weight bytes (excluding any attached adapter).
    pub base_weight_bytes: u64,
    /// Trainable LoRA `A` + `B` parameter elements.
    pub lora_param_elements: usize,
    /// Trainable full-rank `modules_to_save` parameter elements.
    pub saved_param_elements: usize,
    /// Total trainable elements (`lora_param_elements + saved_param_elements`).
    pub total_trainable_elements: usize,
    /// `f32` trainable weights + AdamW `m` and `v` buffers (`12 * total_trainable_elements`).
    pub master_and_optim_bytes: u64,
    /// `f32` gradients + accumulation buffers (`8 * total_trainable_elements`).
    pub grad_and_accum_bytes: u64,
}

/// Estimate trainable parameter counts and persistent optimizer/gradient bytes for `config` on
/// `model`, classifying the run as ordinary dense LoRA vs QLoRA.
pub fn estimate_memory(model: &LlamaModel, config: &LoraConfig) -> Result<LoraMemoryEstimate> {
    let c = &model.config;
    crate::lora::config::refuse_gemma4_expert_targets(model, &config.target_modules)?;
    config.validate(c)?;
    let saved_kinds = saved::resolve(&config.modules_to_save, model)?;
    let mut lora_elems = 0usize;
    for i in 0..c.num_layers {
        for m in Module::ALL {
            if !config.targets_at(c, i, m) || !m.exists(c, i) {
                continue;
            }
            let (r, _) = config.rank_alpha_at(c, i, m);
            let (fin, fout) = m.dims_at(c, i);
            let mult = if m.is_moe_expert(c, i) { c.moe.as_ref().map_or(1, |mc| mc.num_experts) } else { 1 };
            let ab_elems = mult.saturating_mul(r).saturating_mul(fin.saturating_add(fout));
            let dora_elems = if config.use_dora { mult.saturating_mul(fout) } else { 0 };
            lora_elems = lora_elems.saturating_add(ab_elems).saturating_add(dora_elems);
        }
    }
    let mut saved_elems = 0usize;
    for k in &saved_kinds {
        saved_elems = saved_elems.saturating_add(k.model_weight(model)?.size());
    }
    let total = lora_elems.saturating_add(saved_elems);
    let base_weight_bytes = model.base_weight_bytes() as u64;
    let n = total as u64;
    Ok(LoraMemoryEstimate {
        is_qlora: !model.is_dense_float(),
        base_summary: model.weight_kind_summary(),
        base_weight_bytes,
        lora_param_elements: lora_elems,
        saved_param_elements: saved_elems,
        total_trainable_elements: total,
        master_and_optim_bytes: n.saturating_mul(12),
        grad_and_accum_bytes: n.saturating_mul(8),
    })
}

impl LlamaModel {
    /// `true` when every weight in `self` is a dense floating-point tensor (`F32`, `BF16`, or
    /// `F16`: ordinary non-quantised LoRA and [`crate::lora::LoraAdapter::merge_into`] apply). `false` when any
    /// weight is MLX affine-quantised or GGUF block-quantised (QLoRA).
    pub fn is_dense_float(&self) -> bool {
        check_all_dense_for_merge(self).is_ok()
    }

    /// Concise summary of `self`'s weight storage (`"bf16 dense"`, `"f32 dense"`, `"MLX 4-bit"`,
    /// `"GGUF"`, etc.).
    pub fn weight_kind_summary(&self) -> String {
        fn inspect_lin(
            l: &Linear,
            has_gguf: &mut bool,
            mlx_bits: &mut Option<u32>,
            dense_dt: &mut Option<Dtype>,
        ) {
            match l {
                Linear::Dense { w, .. } => {
                    if dense_dt.is_none() {
                        *dense_dt = Some(w.dtype());
                    }
                }
                Linear::Quantized { bits, .. } => *mlx_bits = Some(*bits),
                Linear::Gguf { .. } => *has_gguf = true,
            }
        }
        fn inspect_proj(
            p: &Projections,
            has_gguf: &mut bool,
            mlx_bits: &mut Option<u32>,
            dense_dt: &mut Option<Dtype>,
        ) {
            match p {
                Projections::Fused { layer, .. } => inspect_lin(layer, has_gguf, mlx_bits, dense_dt),
                Projections::Grouped { groups, .. } => {
                    for (l, _) in groups {
                        inspect_lin(l, has_gguf, mlx_bits, dense_dt);
                    }
                }
                Projections::Separate(ls) => {
                    for l in ls {
                        inspect_lin(l, has_gguf, mlx_bits, dense_dt);
                    }
                }
            }
        }
        let mut has_gguf = self.qwen4.is_some()
            || self.llama4.is_some()
            || self.inkling2.is_some()
            || self.muse.is_some()
            || self.gemma4.is_some();
        let mut mlx_bits: Option<u32> = None;
        let mut dense_dt: Option<Dtype> = None;
        inspect_lin(&self.embed.0, &mut has_gguf, &mut mlx_bits, &mut dense_dt);
        for b in &self.layers {
            match &b.mixer {
                Mixer::Attention(a) => {
                    inspect_proj(&a.qkv, &mut has_gguf, &mut mlx_bits, &mut dense_dt);
                    inspect_lin(&a.o, &mut has_gguf, &mut mlx_bits, &mut dense_dt);
                }
                Mixer::Linear(la) => {
                    inspect_proj(&la.proj, &mut has_gguf, &mut mlx_bits, &mut dense_dt);
                    inspect_lin(&la.out, &mut has_gguf, &mut mlx_bits, &mut dense_dt);
                    if la.out_tiled.is_some() || la.a_log.is_none() {
                        has_gguf = true;
                    }
                }
            }
            match &b.mlp {
                FeedForward::Dense(m) => {
                    inspect_proj(&m.gate_up, &mut has_gguf, &mut mlx_bits, &mut dense_dt);
                    inspect_lin(&m.down, &mut has_gguf, &mut mlx_bits, &mut dense_dt);
                }
                FeedForward::Moe(m) => {
                    inspect_lin(&m.router, &mut has_gguf, &mut mlx_bits, &mut dense_dt);
                    for ex in [&m.gate, &m.up, &m.down] {
                        match ex {
                            Experts::Dense { w } => {
                                if dense_dt.is_none() {
                                    dense_dt = Some(w.dtype());
                                }
                            }
                            Experts::Quantized { bits, .. } => mlx_bits = Some(*bits),
                            Experts::Gguf { .. } => has_gguf = true,
                        }
                    }
                    if let Some(sh) = &m.shared {
                        inspect_proj(&sh.mlp.gate_up, &mut has_gguf, &mut mlx_bits, &mut dense_dt);
                        inspect_lin(&sh.mlp.down, &mut has_gguf, &mut mlx_bits, &mut dense_dt);
                        if let Some(g) = &sh.gate {
                            inspect_lin(g, &mut has_gguf, &mut mlx_bits, &mut dense_dt);
                        }
                    }
                }
            }
        }
        if let Some(h) = &self.lm_head {
            inspect_lin(h, &mut has_gguf, &mut mlx_bits, &mut dense_dt);
        }
        if has_gguf {
            "GGUF".into()
        } else if let Some(b) = mlx_bits {
            format!("MLX {b}-bit")
        } else {
            format!("{} dense", dense_dt.unwrap_or(self.activation_dtype()).name())
        }
    }
}

pub(super) fn check_all_dense_for_merge(model: &LlamaModel) -> Result<()> {
    if model.qwen4.is_some() {
        return Err(Error::Unsupported("LoRA merge_into does not support Qwen4 GGUF models".into()));
    }
    if model.llama4.is_some() {
        return Err(Error::Unsupported("LoRA merge_into does not support Llama 4 GGUF models".into()));
    }
    if model.inkling2.is_some() {
        return Err(Error::Unsupported("LoRA merge_into does not support Inkling 2 GGUF models".into()));
    }
    if model.muse.is_some() {
        return Err(Error::Unsupported("LoRA merge_into does not support Muse-Glimmer GGUF models".into()));
    }
    if model.gemma4.is_some() {
        return Err(Error::Unsupported("LoRA merge_into does not support Gemma 4 GGUF models".into()));
    }
    let check_lin = |l: &Linear, what: &str| -> Result<()> {
        match l {
            Linear::Dense { w, bias } if w.dtype().is_float() && bias.as_ref().is_none_or(|b| b.dtype().is_float()) => Ok(()),
            Linear::Dense { .. } => Err(Error::Unsupported(format!("LoRA merge_into requires float weights ({what} is non-float)"))),
            _ => Err(Error::Unsupported(format!(
                "LoRA merge_into requires a non-quantised dense (bf16/f16/f32) base model ({what} is quantised or GGUF)"
            ))),
        }
    };
    let check_proj = |p: &Projections, what: &str| -> Result<()> {
        match p {
            Projections::Fused { layer, .. } => check_lin(layer, what),
            Projections::Grouped { groups, .. } => groups.iter().try_for_each(|(l, _)| check_lin(l, what)),
            Projections::Separate(ls) => ls.iter().try_for_each(|l| check_lin(l, what)),
        }
    };
    let check_norm = |n: &RmsNorm, what: &str| -> Result<()> {
        if !n.weight.dtype().is_float() || n.zc_raw.as_ref().is_some_and(|r| !r.dtype().is_float()) {
            return Err(Error::Unsupported(format!("LoRA merge_into requires float norm weights ({what})")));
        }
        Ok(())
    };
    check_lin(&model.embed.0, "embed_tokens")?;
    if matches!(&model.embed.0, Linear::Dense { bias: Some(_), .. }) {
        return Err(Error::Unsupported("embedding bias is not supported".into()));
    }
    for (i, b) in model.layers.iter().enumerate() {
        check_norm(&b.input_norm, &format!("layer {i} input_layernorm"))?;
        check_norm(&b.post_attn_norm, &format!("layer {i} post_attention_layernorm"))?;
        match &b.mixer {
            Mixer::Attention(a) => {
                check_proj(&a.qkv, &format!("layer {i} self_attn.qkv"))?;
                check_lin(&a.o, &format!("layer {i} self_attn.o_proj"))?;
                if let Some(n) = &a.q_norm {
                    check_norm(n, &format!("layer {i} self_attn.q_norm"))?;
                }
                if let Some(n) = &a.k_norm {
                    check_norm(n, &format!("layer {i} self_attn.k_norm"))?;
                }
            }
            Mixer::Linear(la) => {
                if la.out_tiled.is_some() || la.a_log.is_none() {
                    return Err(Error::Unsupported(format!("LoRA merge_into requires a dense safetensors checkpoint (layer {i} linear_attn came from GGUF)")));
                }
                check_proj(&la.proj, &format!("layer {i} linear_attn.proj"))?;
                check_lin(&la.out, &format!("layer {i} linear_attn.out_proj"))?;
                if !la.conv_w.dtype().is_float()
                    || !la.dt_bias_raw.dtype().is_float()
                    || !la.norm_w.dtype().is_float()
                    || la.a_log.as_ref().is_some_and(|a| !a.dtype().is_float())
                {
                    return Err(Error::Unsupported(format!("layer {i} linear_attn has non-float auxiliary weights")));
                }
            }
        }
        match &b.mlp {
            FeedForward::Dense(m) => {
                check_proj(&m.gate_up, &format!("layer {i} mlp.gate_up"))?;
                check_lin(&m.down, &format!("layer {i} mlp.down_proj"))?;
            }
            FeedForward::Moe(m) => {
                check_lin(&m.router, &format!("layer {i} mlp.gate"))?;
                for (en, ex) in [("gate_proj", &m.gate), ("up_proj", &m.up), ("down_proj", &m.down)] {
                    match ex {
                        Experts::Dense { w } if w.dtype().is_float() => {}
                        Experts::Dense { .. } => return Err(Error::Unsupported(format!("layer {i} experts {en} has non-float weight"))),
                        _ => {
                            return Err(Error::Unsupported(format!(
                                "LoRA merge_into requires dense MoE experts (layer {i} experts {en} is quantised or GGUF)"
                            )));
                        }
                    }
                }
                if let Some(sh) = &m.shared {
                    check_proj(&sh.mlp.gate_up, &format!("layer {i} shared_expert.gate_up"))?;
                    check_lin(&sh.mlp.down, &format!("layer {i} shared_expert.down_proj"))?;
                    if let Some(g) = &sh.gate {
                        check_lin(g, &format!("layer {i} shared_expert_gate"))?;
                    }
                }
            }
        }
    }
    check_norm(&model.norm, "model.norm")?;
    if let Some(h) = &model.lm_head {
        check_lin(h, "lm_head")?;
    }
    Ok(())
}
