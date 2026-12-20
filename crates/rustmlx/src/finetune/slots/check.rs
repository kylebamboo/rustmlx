//! Dense model validation and trainable [`Slot`] collection for full fine-tuning and export.

use super::{PreparedSlot, Slot};
use crate::nn::{FeedForward, Linear, LlamaModel, Mixer, Projections, RmsNorm};
use crate::{Array, AttnImpl, BinaryOp, Dtype, Error, Result};

fn to_master_grad(g: Array, target_dtype: Dtype) -> Result<Array> {
    if g.dtype() == target_dtype {
        if target_dtype == Dtype::F32 { Ok(g) } else { g.try_astype(Dtype::F32) }
    } else {
        g.try_astype(target_dtype)?.try_astype(Dtype::F32)
    }
}

impl Slot {
    /// Forward-graph differentiation leaf tensor(s) read by `LlamaModel::forward`.
    pub(in crate::finetune) fn leaves(self, m: &LlamaModel) -> Result<Vec<Array>> {
        if let Some(n) = self.norm_ref(m)? {
            return Ok(vec![n.weight.clone()]);
        }
        let lin = |i: usize| {
            m.layers
                .get(i)
                .ok_or_else(|| Error::InvalidArgument(format!("layer {i} out of range")))?
                .linear()
                .ok_or_else(|| Error::Unsupported(format!("layer {i} is not linear attention")))
        };
        match self {
            Slot::LinConvW(i) => Ok(lin(i)?.conv_taps.clone()),
            Slot::LinDtBias(i) => Ok(vec![lin(i)?.dt_bias.clone()]),
            Slot::LinALog(i) => Ok(vec![lin(i)?.neg_a.clone()]),
            _ => Ok(vec![self.raw(m)?.clone()]),
        }
    }

    /// Map forward leaf cotangent(s) back to the f32 master gradient `g_master`.
    pub(in crate::finetune) fn master_grad(self, m: &LlamaModel, target_dtype: Dtype, leaf_grads: &[Array]) -> Result<Array> {
        match self {
            Slot::LinConvW(_) => {
                let cols: Vec<Array> = leaf_grads.iter().map(|g| g.try_reshape(&[g.size(), 1])).collect::<Result<_>>()?;
                let refs: Vec<&Array> = cols.iter().collect();
                to_master_grad(Array::try_concatenate(&refs, 1)?, target_dtype)
            }
            Slot::LinALog(_) => {
                let g_neg_a = leaf_grads.first().ok_or_else(|| Error::Internal("missing A_log leaf grad".into()))?;
                let exp_a = self.raw(m)?.try_astype(Dtype::F32)?.try_exp()?;
                let g_f32 = g_neg_a.try_neg()?.try_binary(&exp_a, BinaryOp::Mul)?;
                to_master_grad(g_f32, target_dtype)
            }
            _ => {
                let g = leaf_grads.first().ok_or_else(|| Error::Internal("missing leaf grad".into()))?;
                to_master_grad(g.clone(), target_dtype)
            }
        }
    }

    /// Build lazy storage + derived runtime tensors for `new_master` to evaluate before commit.
    pub(in crate::finetune) fn prepare_install(self, m: &LlamaModel, new_master: &Array, target_dtype: Dtype) -> Result<PreparedSlot> {
        let raw = if target_dtype == Dtype::F32 { new_master.clone() } else { new_master.try_astype(target_dtype)?.try_contiguous()? };
        if let Some(n) = self.norm_ref(m)? {
            let derived = match &n.zc_raw {
                Some(_) => vec![raw.try_astype(Dtype::F32)?.try_binary(&Array::scalar(1.0, raw.device())?, BinaryOp::Add)?],
                None => vec![],
            };
            return Ok(PreparedSlot { raw, derived });
        }
        let derived = match self {
            Slot::LinConvW(_) => crate::linear::conv_taps(&raw)?,
            Slot::LinDtBias(_) => vec![if raw.dtype() == Dtype::F32 { raw.clone() } else { raw.try_astype(Dtype::F32)? }],
            Slot::LinALog(_) => vec![raw.try_astype(Dtype::F32)?.try_exp()?.try_neg()?],
            _ => vec![],
        };
        Ok(PreparedSlot { raw, derived })
    }
}

pub(crate) fn check_dense_model(model: &LlamaModel, allow_vl_prefix: bool) -> Result<()> {
    check_dense_model_inner(model, allow_vl_prefix, false, false)
}

pub(crate) fn check_exportable_dense_model(
    model: &LlamaModel,
    allow_vl_prefix: bool,
    allow_attached_adapter: bool,
) -> Result<()> {
    check_dense_model_inner(model, allow_vl_prefix, true, allow_attached_adapter)
}

fn check_dense_model_inner(
    model: &LlamaModel,
    allow_vl_prefix: bool,
    allow_dense_moe: bool,
    allow_attached_adapter: bool,
) -> Result<()> {
    if !allow_attached_adapter && model.adapter.is_some() {
        return Err(Error::InvalidArgument("model has a LoRA adapter attached: detach it for full fine-tuning or use LoraTrainer".into()));
    }
    if model.nanbeige.is_some() {
        return Err(Error::Unsupported("full fine-tuning does not support looped Nanbeige models (one weight set serves several logical layers)".into()));
    }
    if model.qwen4.is_some() || model.llama4.is_some() || model.inkling2.is_some() || model.muse.is_some() || model.gemma4.is_some() {
        return Err(Error::Unsupported("full fine-tuning does not support Qwen4, Llama 4, Inkling 2, Muse-Glimmer, or Gemma 4 GGUF models".into()));
    }
    if model.steer.is_some() {
        return Err(Error::InvalidArgument("model has residual steering attached: detach it for full fine-tuning or checkpoint export".into()));
    }
    if !allow_vl_prefix && model.config.language_model_prefix {
        return Err(Error::Unsupported(
            "save_safetensors does not support multimodal checkpoints with language_model_prefix (use save_checkpoint with src_dir so non-decoder weights are preserved)".into(),
        ));
    }
    match &model.embed.0 {
        Linear::Dense { w, bias: None } if w.dtype().is_float() => {}
        Linear::Dense { bias: Some(_), .. } => return Err(Error::Unsupported("embedding bias is not supported".into())),
        _ => return Err(Error::Unsupported("full fine-tuning requires a dense float embed_tokens weight".into())),
    }
    let check_norm = |n: &RmsNorm, what: &str| -> Result<()> {
        if !n.weight.dtype().is_float() || n.zc_raw.as_ref().is_some_and(|r| !r.dtype().is_float()) {
            return Err(Error::Unsupported(format!("{what} has non-float weight")));
        }
        Ok(())
    };
    let check_lin = |l: &Linear, what: &str| -> Result<()> {
        match l {
            Linear::Dense { w, bias } if w.dtype().is_float() && bias.as_ref().is_none_or(|b| b.dtype().is_float()) => Ok(()),
            Linear::Dense { .. } => Err(Error::Unsupported(format!("{what} has non-float dense weight"))),
            _ => Err(Error::Unsupported(format!("full fine-tuning requires dense weights ({what} is quantised or GGUF)"))),
        }
    };
    let check_proj = |p: &Projections, what: &str| -> Result<()> {
        match p {
            Projections::Fused { layer, .. } => check_lin(layer, what),
            Projections::Grouped { groups, .. } => groups.iter().try_for_each(|(l, _)| check_lin(l, what)),
            Projections::Separate(ls) => ls.iter().try_for_each(|l| check_lin(l, what)),
        }
    };
    for (i, b) in model.layers.iter().enumerate() {
        check_norm(&b.input_norm, &format!("layer {i} input_layernorm"))?;
        check_norm(&b.post_attn_norm, &format!("layer {i} post_attention_layernorm"))?;
        match &b.mixer {
            Mixer::Attention(a) => {
                check_proj(&a.qkv, &format!("layer {i} qkv"))?;
                check_lin(&a.o, &format!("layer {i} o_proj"))?;
                if let Some(n) = &a.q_norm {
                    check_norm(n, &format!("layer {i} q_norm"))?;
                }
                if let Some(n) = &a.k_norm {
                    check_norm(n, &format!("layer {i} k_norm"))?;
                }
            }
            Mixer::Linear(la) => {
                if la.out_tiled.is_some() {
                    return Err(Error::Unsupported(format!("layer {i} linear_attn has GGUF tiled out_proj")));
                }
                check_proj(&la.proj, &format!("layer {i} linear_attn.proj"))?;
                if !la.conv_w.dtype().is_float() {
                    return Err(Error::Unsupported(format!("layer {i} linear_attn.conv1d has non-float weight")));
                }
                if !la.dt_bias_raw.dtype().is_float() {
                    return Err(Error::Unsupported(format!("layer {i} linear_attn.dt_bias has non-float weight")));
                }
                match &la.a_log {
                    Some(al) if al.dtype().is_float() => {}
                    Some(_) => return Err(Error::Unsupported(format!("layer {i} linear_attn.A_log has non-float weight"))),
                    None => return Err(Error::Unsupported(format!("layer {i} linear_attn has GGUF A without A_log"))),
                }
                if !la.norm_w.dtype().is_float() {
                    return Err(Error::Unsupported(format!("layer {i} linear_attn.norm has non-float weight")));
                }
                check_lin(&la.out, &format!("layer {i} linear_attn.out_proj"))?;
            }
        }
        match &b.mlp {
            FeedForward::Dense(mlp) => {
                check_proj(&mlp.gate_up, &format!("layer {i} gate_up"))?;
                check_lin(&mlp.down, &format!("layer {i} down_proj"))?;
            }
            FeedForward::Moe(moe) if allow_dense_moe => {
                check_lin(&moe.router, &format!("layer {i} mlp.gate"))?;
                for (en, ex) in [("gate_proj", &moe.gate), ("up_proj", &moe.up), ("down_proj", &moe.down)] {
                    match ex {
                        crate::moe::Experts::Dense { w } if w.dtype().is_float() => {}
                        crate::moe::Experts::Dense { .. } => return Err(Error::Unsupported(format!("layer {i} experts {en} has non-float weight"))),
                        _ => return Err(Error::Unsupported(format!("checkpoint export requires dense weights (layer {i} experts {en} is quantised or GGUF)"))),
                    }
                }
                if let Some(sh) = &moe.shared {
                    check_proj(&sh.mlp.gate_up, &format!("layer {i} shared_expert.gate_up"))?;
                    check_lin(&sh.mlp.down, &format!("layer {i} shared_expert.down_proj"))?;
                    if let Some(g) = &sh.gate {
                        check_lin(g, &format!("layer {i} shared_expert_gate"))?;
                    }
                }
            }
            FeedForward::Moe(_) => return Err(Error::Unsupported(format!("full fine-tuning does not support MoE layer {i}"))),
        }
    }
    check_norm(&model.norm, "final norm")?;
    if let Some(h) = &model.lm_head {
        check_lin(h, "lm_head")?;
    }
    Ok(())
}

pub(in crate::finetune) fn collect_slots(model: &LlamaModel, freeze_embed: bool) -> Result<Vec<Slot>> {
    check_dense_model(model, true)?;
    if model.attn_impl != AttnImpl::Exact {
        return Err(Error::Unsupported("full fine-tuning requires AttnImpl::Exact".into()));
    }
    if model.exec_mode != crate::ExecMode::Exact || model.matmul_impl != crate::MatmulImpl::Exact {
        return Err(Error::Unsupported("full fine-tuning requires ExecMode::Exact and MatmulImpl::Exact (T2)".into()));
    }
    let mut slots = vec![];
    if !freeze_embed {
        slots.push(Slot::EmbedW);
    }
    let has_bias = |l: &Linear| matches!(l, Linear::Dense { bias: Some(_), .. });
    for (i, b) in model.layers.iter().enumerate() {
        slots.push(Slot::InputNorm(i));
        match &b.mixer {
            Mixer::Attention(a) => {
                match &a.qkv {
                    Projections::Fused { layer, .. } => {
                        slots.push(Slot::QkvFusedW(i));
                        if has_bias(layer) {
                            slots.push(Slot::QkvFusedB(i));
                        }
                    }
                    Projections::Separate(ps) => {
                        for (j, p) in ps.iter().enumerate() {
                            slots.push(Slot::QkvPartW(i, j));
                            if has_bias(p) {
                                slots.push(Slot::QkvPartB(i, j));
                            }
                        }
                    }
                    Projections::Grouped { .. } => {
                        return Err(Error::Unsupported(format!("full fine-tuning does not support grouped projections (layer {i} qkv)")));
                    }
                }
                if a.q_norm.is_some() {
                    slots.push(Slot::QNorm(i));
                }
                if a.k_norm.is_some() {
                    slots.push(Slot::KNorm(i));
                }
                slots.push(Slot::OW(i));
                if has_bias(&a.o) {
                    slots.push(Slot::OB(i));
                }
            }
            Mixer::Linear(la) => {
                match &la.proj {
                    Projections::Fused { layer, .. } => {
                        slots.push(Slot::LinProjFusedW(i));
                        if has_bias(layer) {
                            slots.push(Slot::LinProjFusedB(i));
                        }
                    }
                    Projections::Separate(ps) => {
                        for (j, p) in ps.iter().enumerate() {
                            slots.push(Slot::LinProjPartW(i, j));
                            if has_bias(p) {
                                slots.push(Slot::LinProjPartB(i, j));
                            }
                        }
                    }
                    Projections::Grouped { .. } => {
                        return Err(Error::Unsupported(format!("full fine-tuning does not support grouped projections (layer {i} linear_attn)")));
                    }
                }
                slots.push(Slot::LinConvW(i));
                slots.push(Slot::LinDtBias(i));
                slots.push(Slot::LinALog(i));
                slots.push(Slot::LinNorm(i));
                slots.push(Slot::LinOutW(i));
                if has_bias(&la.out) {
                    slots.push(Slot::LinOutB(i));
                }
            }
        }
        slots.push(Slot::PostAttnNorm(i));
        let FeedForward::Dense(mlp) = &b.mlp else {
            return Err(Error::Unsupported(format!("layer {i} is MoE")));
        };
        match &mlp.gate_up {
            Projections::Fused { layer, .. } => {
                slots.push(Slot::GateUpFusedW(i));
                if has_bias(layer) {
                    slots.push(Slot::GateUpFusedB(i));
                }
            }
            Projections::Separate(ps) => {
                for (j, p) in ps.iter().enumerate() {
                    slots.push(Slot::GateUpPartW(i, j));
                    if has_bias(p) {
                        slots.push(Slot::GateUpPartB(i, j));
                    }
                }
            }
            Projections::Grouped { .. } => {
                return Err(Error::Unsupported(format!("full fine-tuning does not support grouped projections (layer {i} gate_up)")));
            }
        }
        slots.push(Slot::DownW(i));
        if has_bias(&mlp.down) {
            slots.push(Slot::DownB(i));
        }
    }
    slots.push(Slot::FinalNorm);
    if let Some(h) = &model.lm_head {
        slots.push(Slot::LmHeadW);
        if has_bias(h) {
            slots.push(Slot::LmHeadB);
        }
    }
    Ok(slots)
}
