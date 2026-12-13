//! Full-parameter dense fine-tuning with f32 master weights and Hugging Face safetensors
//! checkpoint export (docs/FP_CONTRACT_FULL_FINETUNE.md).

use crate::grad::value_and_grad;
use crate::lora::{Batch, StepStats, batch_loss, batch_nll_sum, loss};
use crate::nn::{FeedForward, Linear, LlamaModel, Mixer, Projections};
use crate::optim::AdamW;
use crate::{Array, AttnImpl, BinaryOp, Dtype, Error, Result};

mod export;
pub use export::{DEFAULT_SHARD_BYTES, save_checkpoint, save_safetensors, save_safetensors_sharded};

/// Hyper-parameters for [`FullTrainer`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct FullTrainConfig {
    /// AdamW learning rate (default `1e-5`).
    pub lr: f32,
    /// Decoupled AdamW weight decay (default `0.0`).
    pub weight_decay: f32,
    /// Freeze `embed_tokens.weight` (on a tied model this also freezes the output projection).
    pub freeze_embed: bool,
    /// Optional memory cap in bytes (`None`: 90% of `min(recommended_working_set, physical_memory)`).
    pub memory_budget_bytes: Option<u64>,
}

impl Default for FullTrainConfig {
    fn default() -> Self {
        FullTrainConfig { lr: 1e-5, weight_decay: 0.0, freeze_embed: false, memory_budget_bytes: None }
    }
}

/// Upfront peak memory estimate for [`FullTrainer`] (docs/FP_CONTRACT_FULL_FINETUNE.md):
/// `peak_bytes = 32 * N + model_weight_bytes + trainable_weight_bytes` (resident weights + f32
/// masters + AdamW m/v + f32 grads + f32 accumulated grads + update transients). Activations
/// (which grow with sequence length and batch) are not included.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct FullMemoryEstimate {
    /// Trainable parameter elements `N`.
    pub param_elements: usize,
    /// Storage bytes of every resident model weight, frozen ones (e.g. a frozen embedding) included.
    pub model_weight_bytes: u64,
    /// Storage bytes of the trainable weights (recast after each update).
    pub trainable_weight_bytes: u64,
    pub master_and_optim_bytes: u64,
    pub grad_bytes: u64,
    /// f32 gradient accumulator of the accumulate/apply path (`4 * N`).
    pub accum_bytes: u64,
    pub update_transient_bytes: u64,
    pub peak_bytes: u64,
}

/// Estimate peak training memory for `model` before allocating f32 masters or AdamW state
/// (docs/FP_CONTRACT_FULL_FINETUNE.md).
pub fn estimate_memory(model: &LlamaModel, freeze_embed: bool) -> Result<FullMemoryEstimate> {
    let bytes = |w: &Array| (w.size() as u64).saturating_mul(w.dtype().size() as u64);
    let mut model_weight_bytes = 0u64;
    for slot in &collect_slots(model, false)? {
        model_weight_bytes = model_weight_bytes.saturating_add(bytes(slot.get(model)?));
    }
    let mut param_elements = 0usize;
    let mut trainable_weight_bytes = 0u64;
    for slot in &collect_slots(model, freeze_embed)? {
        let w = slot.get(model)?;
        param_elements = param_elements.saturating_add(w.size());
        trainable_weight_bytes = trainable_weight_bytes.saturating_add(bytes(w));
    }
    let n = param_elements as u64;
    let master_and_optim_bytes = n.saturating_mul(12); // f32 master (4) + AdamW m (4) + v (4)
    let grad_bytes = n.saturating_mul(4); // f32 grads
    let accum_bytes = n.saturating_mul(4); // f32 accumulated grads (accumulate/apply)
    let update_transient_bytes = n.saturating_mul(12).saturating_add(trainable_weight_bytes); // new master + new m/v + recast weights
    let peak_bytes = model_weight_bytes
        .saturating_add(master_and_optim_bytes)
        .saturating_add(grad_bytes)
        .saturating_add(accum_bytes)
        .saturating_add(update_transient_bytes);
    Ok(FullMemoryEstimate { param_elements, model_weight_bytes, trainable_weight_bytes, master_and_optim_bytes, grad_bytes, accum_bytes, update_transient_bytes, peak_bytes })
}

fn check_memory_budget(est: &FullMemoryEstimate, budget_override: Option<u64>) -> Result<u64> {
    let limit = match budget_override {
        Some(b) => b,
        None => {
            let info = crate::device_info()?;
            let frac = crate::kvcache::WORKING_SET_FRACTION;
            let mut lim = (info.recommended_working_set as f64 * frac) as u64;
            if let Some(p) = info.physical_memory {
                lim = lim.min((p as f64 * frac) as u64);
            }
            lim
        }
    };
    if est.peak_bytes > limit {
        let gb = |b: u64| b as f64 / 1e9;
        return Err(Error::Unsupported(format!(
            "full fine-tuning needs ~{:.2} GB peak before activations ({} params: weights {:.2} GB + masters/AdamW {:.2} GB + grads {:.2} GB + accumulated grads {:.2} GB + update transients {:.2} GB), exceeding budget {:.2} GB: use LoRA/QLoRA or a smaller model",
            gb(est.peak_bytes),
            est.param_elements,
            gb(est.model_weight_bytes),
            gb(est.master_and_optim_bytes),
            gb(est.grad_bytes),
            gb(est.accum_bytes),
            gb(est.update_transient_bytes),
            gb(limit)
        )));
    }
    Ok(limit)
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Slot {
    EmbedW,
    InputNorm(usize),
    QkvFusedW(usize),
    QkvFusedB(usize),
    QkvPartW(usize, usize),
    QkvPartB(usize, usize),
    QNorm(usize),
    KNorm(usize),
    OW(usize),
    OB(usize),
    PostAttnNorm(usize),
    GateUpFusedW(usize),
    GateUpFusedB(usize),
    GateUpPartW(usize, usize),
    GateUpPartB(usize, usize),
    DownW(usize),
    DownB(usize),
    FinalNorm,
    LmHeadW,
    LmHeadB,
}

impl Slot {
    fn dense_w<'a>(l: &'a Linear, what: &str) -> Result<&'a Array> {
        match l {
            Linear::Dense { w, .. } => Ok(w),
            _ => Err(Error::Unsupported(format!("full fine-tuning requires dense weights ({what} is quantised or GGUF)"))),
        }
    }

    fn dense_w_mut<'a>(l: &'a mut Linear, what: &str) -> Result<&'a mut Array> {
        match l {
            Linear::Dense { w, .. } => Ok(w),
            _ => Err(Error::Unsupported(format!("full fine-tuning requires dense weights ({what} is quantised or GGUF)"))),
        }
    }

    fn dense_b<'a>(l: &'a Linear, what: &str) -> Result<&'a Array> {
        match l {
            Linear::Dense { bias: Some(b), .. } => Ok(b),
            Linear::Dense { bias: None, .. } => Err(Error::InvalidArgument(format!("{what} has no bias"))),
            _ => Err(Error::Unsupported(format!("full fine-tuning requires dense weights ({what} is quantised or GGUF)"))),
        }
    }

    fn dense_b_mut<'a>(l: &'a mut Linear, what: &str) -> Result<&'a mut Array> {
        match l {
            Linear::Dense { bias: Some(b), .. } => Ok(b),
            Linear::Dense { bias: None, .. } => Err(Error::InvalidArgument(format!("{what} has no bias"))),
            _ => Err(Error::Unsupported(format!("full fine-tuning requires dense weights ({what} is quantised or GGUF)"))),
        }
    }

    fn get(self, m: &LlamaModel) -> Result<&Array> {
        let layer = |i: usize| m.layers.get(i).ok_or_else(|| Error::InvalidArgument(format!("layer {i} out of range")));
        let attn = |i: usize| layer(i)?.attn().ok_or_else(|| Error::Unsupported(format!("layer {i} is not softmax attention")));
        let mlp = |i: usize| match &layer(i)?.mlp {
            FeedForward::Dense(d) => Ok(d),
            FeedForward::Moe(_) => Err(Error::Unsupported(format!("layer {i} is MoE"))),
        };
        match self {
            Slot::EmbedW => Self::dense_w(&m.embed.0, "embed_tokens"),
            Slot::InputNorm(i) => Ok(&layer(i)?.input_norm.weight),
            Slot::QkvFusedW(i) => match &attn(i)?.qkv {
                Projections::Fused { layer, .. } => Self::dense_w(layer, "qkv"),
                Projections::Separate(_) => Err(Error::InvalidArgument(format!("layer {i} qkv is not fused"))),
            },
            Slot::QkvFusedB(i) => match &attn(i)?.qkv {
                Projections::Fused { layer, .. } => Self::dense_b(layer, "qkv"),
                Projections::Separate(_) => Err(Error::InvalidArgument(format!("layer {i} qkv is not fused"))),
            },
            Slot::QkvPartW(i, j) => match &attn(i)?.qkv {
                Projections::Separate(ps) => Self::dense_w(ps.get(j).ok_or_else(|| Error::InvalidArgument(format!("layer {i} qkv[{j}] missing")))?, "qkv"),
                Projections::Fused { .. } => Err(Error::InvalidArgument(format!("layer {i} qkv is fused"))),
            },
            Slot::QkvPartB(i, j) => match &attn(i)?.qkv {
                Projections::Separate(ps) => Self::dense_b(ps.get(j).ok_or_else(|| Error::InvalidArgument(format!("layer {i} qkv[{j}] missing")))?, "qkv"),
                Projections::Fused { .. } => Err(Error::InvalidArgument(format!("layer {i} qkv is fused"))),
            },
            Slot::QNorm(i) => attn(i)?.q_norm.as_ref().map(|n| &n.weight).ok_or_else(|| Error::InvalidArgument(format!("layer {i} has no q_norm"))),
            Slot::KNorm(i) => attn(i)?.k_norm.as_ref().map(|n| &n.weight).ok_or_else(|| Error::InvalidArgument(format!("layer {i} has no k_norm"))),
            Slot::OW(i) => Self::dense_w(&attn(i)?.o, "o_proj"),
            Slot::OB(i) => Self::dense_b(&attn(i)?.o, "o_proj"),
            Slot::PostAttnNorm(i) => Ok(&layer(i)?.post_attn_norm.weight),
            Slot::GateUpFusedW(i) => match &mlp(i)?.gate_up {
                Projections::Fused { layer, .. } => Self::dense_w(layer, "gate_up"),
                Projections::Separate(_) => Err(Error::InvalidArgument(format!("layer {i} gate_up is not fused"))),
            },
            Slot::GateUpFusedB(i) => match &mlp(i)?.gate_up {
                Projections::Fused { layer, .. } => Self::dense_b(layer, "gate_up"),
                Projections::Separate(_) => Err(Error::InvalidArgument(format!("layer {i} gate_up is not fused"))),
            },
            Slot::GateUpPartW(i, j) => match &mlp(i)?.gate_up {
                Projections::Separate(ps) => Self::dense_w(ps.get(j).ok_or_else(|| Error::InvalidArgument(format!("layer {i} gate_up[{j}] missing")))?, "gate_up"),
                Projections::Fused { .. } => Err(Error::InvalidArgument(format!("layer {i} gate_up is fused"))),
            },
            Slot::GateUpPartB(i, j) => match &mlp(i)?.gate_up {
                Projections::Separate(ps) => Self::dense_b(ps.get(j).ok_or_else(|| Error::InvalidArgument(format!("layer {i} gate_up[{j}] missing")))?, "gate_up"),
                Projections::Fused { .. } => Err(Error::InvalidArgument(format!("layer {i} gate_up is fused"))),
            },
            Slot::DownW(i) => Self::dense_w(&mlp(i)?.down, "down_proj"),
            Slot::DownB(i) => Self::dense_b(&mlp(i)?.down, "down_proj"),
            Slot::FinalNorm => Ok(&m.norm.weight),
            Slot::LmHeadW => Self::dense_w(m.lm_head.as_ref().ok_or_else(|| Error::InvalidArgument("model has tied lm_head".into()))?, "lm_head"),
            Slot::LmHeadB => Self::dense_b(m.lm_head.as_ref().ok_or_else(|| Error::InvalidArgument("model has tied lm_head".into()))?, "lm_head"),
        }
    }

    fn set(self, m: &mut LlamaModel, w: Array) -> Result<()> {
        let dst = match self {
            Slot::EmbedW => Self::dense_w_mut(&mut m.embed.0, "embed_tokens")?,
            Slot::InputNorm(i) => &mut m.layers.get_mut(i).ok_or_else(|| Error::InvalidArgument(format!("layer {i} out of range")))?.input_norm.weight,
            Slot::QkvFusedW(i) => {
                let a = m.layers.get_mut(i).and_then(|b| b.attn_mut()).ok_or_else(|| Error::InvalidArgument(format!("layer {i} not attention")))?;
                match &mut a.qkv {
                    Projections::Fused { layer, .. } => Self::dense_w_mut(layer, "qkv")?,
                    Projections::Separate(_) => return Err(Error::InvalidArgument(format!("layer {i} qkv is not fused"))),
                }
            }
            Slot::QkvFusedB(i) => {
                let a = m.layers.get_mut(i).and_then(|b| b.attn_mut()).ok_or_else(|| Error::InvalidArgument(format!("layer {i} not attention")))?;
                match &mut a.qkv {
                    Projections::Fused { layer, .. } => Self::dense_b_mut(layer, "qkv")?,
                    Projections::Separate(_) => return Err(Error::InvalidArgument(format!("layer {i} qkv is not fused"))),
                }
            }
            Slot::QkvPartW(i, j) => {
                let a = m.layers.get_mut(i).and_then(|b| b.attn_mut()).ok_or_else(|| Error::InvalidArgument(format!("layer {i} not attention")))?;
                match &mut a.qkv {
                    Projections::Separate(ps) => Self::dense_w_mut(ps.get_mut(j).ok_or_else(|| Error::InvalidArgument(format!("layer {i} qkv[{j}] missing")))?, "qkv")?,
                    Projections::Fused { .. } => return Err(Error::InvalidArgument(format!("layer {i} qkv is fused"))),
                }
            }
            Slot::QkvPartB(i, j) => {
                let a = m.layers.get_mut(i).and_then(|b| b.attn_mut()).ok_or_else(|| Error::InvalidArgument(format!("layer {i} not attention")))?;
                match &mut a.qkv {
                    Projections::Separate(ps) => Self::dense_b_mut(ps.get_mut(j).ok_or_else(|| Error::InvalidArgument(format!("layer {i} qkv[{j}] missing")))?, "qkv")?,
                    Projections::Fused { .. } => return Err(Error::InvalidArgument(format!("layer {i} qkv is fused"))),
                }
            }
            Slot::QNorm(i) => {
                &mut m
                    .layers
                    .get_mut(i)
                    .and_then(|b| b.attn_mut())
                    .and_then(|a| a.q_norm.as_mut())
                    .ok_or_else(|| Error::InvalidArgument(format!("layer {i} has no q_norm")))?
                    .weight
            }
            Slot::KNorm(i) => {
                &mut m
                    .layers
                    .get_mut(i)
                    .and_then(|b| b.attn_mut())
                    .and_then(|a| a.k_norm.as_mut())
                    .ok_or_else(|| Error::InvalidArgument(format!("layer {i} has no k_norm")))?
                    .weight
            }
            Slot::OW(i) => {
                let a = m.layers.get_mut(i).and_then(|b| b.attn_mut()).ok_or_else(|| Error::InvalidArgument(format!("layer {i} not attention")))?;
                Self::dense_w_mut(&mut a.o, "o_proj")?
            }
            Slot::OB(i) => {
                let a = m.layers.get_mut(i).and_then(|b| b.attn_mut()).ok_or_else(|| Error::InvalidArgument(format!("layer {i} not attention")))?;
                Self::dense_b_mut(&mut a.o, "o_proj")?
            }
            Slot::PostAttnNorm(i) => &mut m.layers.get_mut(i).ok_or_else(|| Error::InvalidArgument(format!("layer {i} out of range")))?.post_attn_norm.weight,
            Slot::GateUpFusedW(i) => {
                let b = m.layers.get_mut(i).ok_or_else(|| Error::InvalidArgument(format!("layer {i} out of range")))?;
                let FeedForward::Dense(mlp) = &mut b.mlp else { return Err(Error::Unsupported(format!("layer {i} is MoE"))) };
                match &mut mlp.gate_up {
                    Projections::Fused { layer, .. } => Self::dense_w_mut(layer, "gate_up")?,
                    Projections::Separate(_) => return Err(Error::InvalidArgument(format!("layer {i} gate_up is not fused"))),
                }
            }
            Slot::GateUpFusedB(i) => {
                let b = m.layers.get_mut(i).ok_or_else(|| Error::InvalidArgument(format!("layer {i} out of range")))?;
                let FeedForward::Dense(mlp) = &mut b.mlp else { return Err(Error::Unsupported(format!("layer {i} is MoE"))) };
                match &mut mlp.gate_up {
                    Projections::Fused { layer, .. } => Self::dense_b_mut(layer, "gate_up")?,
                    Projections::Separate(_) => return Err(Error::InvalidArgument(format!("layer {i} gate_up is not fused"))),
                }
            }
            Slot::GateUpPartW(i, j) => {
                let b = m.layers.get_mut(i).ok_or_else(|| Error::InvalidArgument(format!("layer {i} out of range")))?;
                let FeedForward::Dense(mlp) = &mut b.mlp else { return Err(Error::Unsupported(format!("layer {i} is MoE"))) };
                match &mut mlp.gate_up {
                    Projections::Separate(ps) => Self::dense_w_mut(ps.get_mut(j).ok_or_else(|| Error::InvalidArgument(format!("layer {i} gate_up[{j}] missing")))?, "gate_up")?,
                    Projections::Fused { .. } => return Err(Error::InvalidArgument(format!("layer {i} gate_up is fused"))),
                }
            }
            Slot::GateUpPartB(i, j) => {
                let b = m.layers.get_mut(i).ok_or_else(|| Error::InvalidArgument(format!("layer {i} out of range")))?;
                let FeedForward::Dense(mlp) = &mut b.mlp else { return Err(Error::Unsupported(format!("layer {i} is MoE"))) };
                match &mut mlp.gate_up {
                    Projections::Separate(ps) => Self::dense_b_mut(ps.get_mut(j).ok_or_else(|| Error::InvalidArgument(format!("layer {i} gate_up[{j}] missing")))?, "gate_up")?,
                    Projections::Fused { .. } => return Err(Error::InvalidArgument(format!("layer {i} gate_up is fused"))),
                }
            }
            Slot::DownW(i) => {
                let b = m.layers.get_mut(i).ok_or_else(|| Error::InvalidArgument(format!("layer {i} out of range")))?;
                let FeedForward::Dense(mlp) = &mut b.mlp else { return Err(Error::Unsupported(format!("layer {i} is MoE"))) };
                Self::dense_w_mut(&mut mlp.down, "down_proj")?
            }
            Slot::DownB(i) => {
                let b = m.layers.get_mut(i).ok_or_else(|| Error::InvalidArgument(format!("layer {i} out of range")))?;
                let FeedForward::Dense(mlp) = &mut b.mlp else { return Err(Error::Unsupported(format!("layer {i} is MoE"))) };
                Self::dense_b_mut(&mut mlp.down, "down_proj")?
            }
            Slot::FinalNorm => &mut m.norm.weight,
            Slot::LmHeadW => Self::dense_w_mut(m.lm_head.as_mut().ok_or_else(|| Error::InvalidArgument("model has tied lm_head".into()))?, "lm_head")?,
            Slot::LmHeadB => Self::dense_b_mut(m.lm_head.as_mut().ok_or_else(|| Error::InvalidArgument("model has tied lm_head".into()))?, "lm_head")?,
        };
        *dst = w;
        Ok(())
    }
}

pub(crate) fn check_dense_model(model: &LlamaModel) -> Result<()> {
    if model.adapter.is_some() {
        return Err(Error::InvalidArgument("model has a LoRA adapter attached: detach it for full fine-tuning or use LoraTrainer".into()));
    }
    if model.steer.is_some() {
        return Err(Error::InvalidArgument("model has residual steering attached: detach it for full fine-tuning or checkpoint export".into()));
    }
    if model.config.language_model_prefix {
        return Err(Error::Unsupported("full fine-tuning and checkpoint export do not support multimodal checkpoints with language_model_prefix (non-decoder weights would be dropped)".into()));
    }
    if model.config.hybrid.as_ref().is_some_and(|h| h.zero_centred_norms) {
        return Err(Error::Unsupported("full fine-tuning on zero-centred hybrid models is not supported".into()));
    }
    match &model.embed.0 {
        Linear::Dense { w, bias: None } if w.dtype().is_float() => {}
        Linear::Dense { bias: Some(_), .. } => return Err(Error::Unsupported("embedding bias is not supported".into())),
        _ => return Err(Error::Unsupported("full fine-tuning requires a dense float embed_tokens weight".into())),
    }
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
            Projections::Separate(ls) => ls.iter().try_for_each(|l| check_lin(l, what)),
        }
    };
    for (i, b) in model.layers.iter().enumerate() {
        if !b.input_norm.weight.dtype().is_float() || !b.post_attn_norm.weight.dtype().is_float() {
            return Err(Error::Unsupported(format!("layer {i} norm has non-float weight")));
        }
        let Mixer::Attention(a) = &b.mixer else {
            return Err(Error::Unsupported(format!("full fine-tuning does not support linear-attention layer {i}")));
        };
        check_proj(&a.qkv, &format!("layer {i} qkv"))?;
        check_lin(&a.o, &format!("layer {i} o_proj"))?;
        if let Some(n) = &a.q_norm
            && !n.weight.dtype().is_float()
        {
            return Err(Error::Unsupported(format!("layer {i} q_norm has non-float weight")));
        }
        if let Some(n) = &a.k_norm
            && !n.weight.dtype().is_float()
        {
            return Err(Error::Unsupported(format!("layer {i} k_norm has non-float weight")));
        }
        let FeedForward::Dense(mlp) = &b.mlp else {
            return Err(Error::Unsupported(format!("full fine-tuning does not support MoE layer {i}")));
        };
        check_proj(&mlp.gate_up, &format!("layer {i} gate_up"))?;
        check_lin(&mlp.down, &format!("layer {i} down_proj"))?;
    }
    if !model.norm.weight.dtype().is_float() {
        return Err(Error::Unsupported("final norm has non-float weight".into()));
    }
    if let Some(h) = &model.lm_head {
        check_lin(h, "lm_head")?;
    }
    Ok(())
}

fn collect_slots(model: &LlamaModel, freeze_embed: bool) -> Result<Vec<Slot>> {
    check_dense_model(model)?;
    if model.attn_impl != AttnImpl::Exact {
        return Err(Error::Unsupported("full fine-tuning requires AttnImpl::Exact".into()));
    }
    let mut slots = vec![];
    if !freeze_embed {
        slots.push(Slot::EmbedW);
    }
    let has_bias = |l: &Linear| matches!(l, Linear::Dense { bias: Some(_), .. });
    for (i, b) in model.layers.iter().enumerate() {
        slots.push(Slot::InputNorm(i));
        let Mixer::Attention(a) = &b.mixer else {
            return Err(Error::Unsupported(format!("layer {i} is not softmax attention")));
        };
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

#[derive(Clone)]
struct TrainedParam {
    slot: Slot,
    master: Array,
    target_dtype: Dtype,
    installed: Array,
}

#[derive(Clone)]
struct FullAccum {
    grads: Vec<Array>,
    nll_sum: Array,
    targets: usize,
    micro_batches: usize,
    leaf_ids: Vec<usize>,
}

fn scalar_value(a: &Array) -> Result<f32> {
    a.to_vec()?.first().copied().ok_or_else(|| Error::Internal("empty scalar".into()))
}

fn widen_grads(grads: Vec<Array>) -> Result<Vec<Array>> {
    grads.into_iter().map(|g| if g.dtype() == Dtype::F32 { Ok(g) } else { g.try_astype(Dtype::F32) }).collect()
}

/// Full-parameter AdamW trainer for dense `LlamaModel` checkpoints with f32 master weights
/// (docs/FP_CONTRACT_FULL_FINETUNE.md).
pub struct FullTrainer {
    pub opt: AdamW,
    params: Vec<TrainedParam>,
    accum: Option<FullAccum>,
    config: FullTrainConfig,
}

impl FullTrainer {
    /// Initialise f32 master weights and AdamW state for every trainable dense parameter of `model`,
    /// refusing upfront if estimated peak memory exceeds the budget.
    pub fn new(model: &LlamaModel, config: FullTrainConfig) -> Result<FullTrainer> {
        if !config.lr.is_finite() || config.lr < 0.0 {
            return Err(Error::InvalidArgument(format!("lr {} must be finite and >= 0", config.lr)));
        }
        if !config.weight_decay.is_finite() || config.weight_decay < 0.0 {
            return Err(Error::InvalidArgument(format!("weight_decay {} must be finite and >= 0", config.weight_decay)));
        }
        let est = estimate_memory(model, config.freeze_embed)?;
        check_memory_budget(&est, config.memory_budget_bytes)?;
        let slots = collect_slots(model, config.freeze_embed)?;
        let mut params = Vec::with_capacity(slots.len());
        for slot in slots {
            let w = slot.get(model)?;
            let master = w.try_astype(Dtype::F32)?.try_contiguous()?;
            params.push(TrainedParam { slot, master, target_dtype: w.dtype(), installed: w.clone() });
        }
        let masters: Vec<&Array> = params.iter().map(|p| &p.master).collect();
        crate::eval(&masters)?;
        let master_owned: Vec<Array> = params.iter().map(|p| p.master.clone()).collect();
        let opt = AdamW::new(&master_owned, config.lr, config.weight_decay)?;
        Ok(FullTrainer { opt, params, accum: None, config })
    }

    /// The initial training configuration passed to [`FullTrainer::new`] (note that `self.opt.lr`
    /// and `self.opt.weight_decay` may be adjusted directly for schedules).
    pub fn config(&self) -> FullTrainConfig {
        self.config
    }

    /// Number of trainable tensors.
    pub fn param_count(&self) -> usize {
        self.params.len()
    }

    /// Total scalar parameter elements across all trainable tensors.
    pub fn total_elements(&self) -> usize {
        self.params.iter().map(|p| p.master.size()).sum()
    }

    /// All f32 master weights in the contract's fixed parameter order.
    pub fn params(&self) -> Vec<Array> {
        self.params.iter().map(|p| p.master.clone()).collect()
    }

    fn no_pending(&self) -> Result<()> {
        match &self.accum {
            Some(a) => Err(Error::InvalidArgument(format!("{} accumulated micro-batches are pending: apply or discard them first", a.micro_batches))),
            None => Ok(()),
        }
    }

    /// Verify `model` matches the trainer's installed dense weights and return the differentiation
    /// leaves (storage-dtype weights in contract order).
    fn check_and_leaves(&self, model: &LlamaModel) -> Result<Vec<Array>> {
        if model.adapter.is_some() {
            return Err(Error::InvalidArgument("model has a LoRA adapter attached: detach it for full fine-tuning".into()));
        }
        if model.steer.is_some() {
            return Err(Error::InvalidArgument("model has residual steering attached: detach it for full fine-tuning".into()));
        }
        if model.attn_impl != AttnImpl::Exact {
            return Err(Error::Unsupported("full fine-tuning requires AttnImpl::Exact".into()));
        }
        let mut leaves = Vec::with_capacity(self.params.len());
        for p in &self.params {
            let w = p.slot.get(model)?;
            if w.shape() != p.master.shape() || w.dtype() != p.target_dtype || w.device() != p.master.device() {
                return Err(Error::InvalidArgument("model weights do not match FullTrainer".into()));
            }
            if w.ptr_id() != p.installed.ptr_id() {
                return Err(Error::InvalidArgument("model weights changed externally since FullTrainer was created or last stepped".into()));
            }
            leaves.push(w.clone());
        }
        Ok(leaves)
    }

    fn update(&mut self, model: &mut LlamaModel, loss: &Array, grads: &[Array], targets: usize) -> Result<StepStats> {
        let norm = crate::optim::grad_norm(grads)?;
        let masters: Vec<Array> = self.params.iter().map(|p| p.master.clone()).collect();
        let mut opt = self.opt.clone();
        let new_masters = opt.step(&masters, grads)?;
        let new_ws: Vec<Array> = new_masters
            .iter()
            .zip(&self.params)
            .map(|(m, p)| if p.target_dtype == Dtype::F32 { Ok(m.clone()) } else { m.try_astype(p.target_dtype)?.try_contiguous() })
            .collect::<Result<_>>()?;
        let mut all: Vec<&Array> = new_masters.iter().chain(&new_ws).collect();
        all.extend([loss, &norm]);
        all.extend(opt.state());
        crate::eval(&all)?;
        let stats = StepStats { loss: scalar_value(loss)?, grad_norm: scalar_value(&norm)?, targets };
        // Re-verify all slots before mutating model; resolve every slot target up front so the
        // subsequent commit cannot fail mid-loop.
        self.check_and_leaves(model)?;
        for p in &self.params {
            let _ = p.slot.get(model)?;
        }
        let updates: Vec<(Slot, Array, Array)> = self.params.iter().zip(new_masters).zip(new_ws).map(|((p, m), w)| (p.slot, m, w)).collect();
        for (p, (slot, m, w)) in self.params.iter_mut().zip(updates) {
            let handle = w.clone();
            slot.set(model, w)?;
            p.master = m;
            p.installed = handle;
        }
        self.opt = opt;
        Ok(stats)
    }

    /// One full fine-tuning step on `tokens` with target `mask`.
    pub fn step(&mut self, model: &mut LlamaModel, tokens: &[u32], mask: &[bool]) -> Result<StepStats> {
        self.no_pending()?;
        let leaves = self.check_and_leaves(model)?;
        let (l, grads) = value_and_grad(|_| loss(model, tokens, mask), &leaves)?;
        let grads = widen_grads(grads)?;
        let n = mask.iter().skip(1).filter(|&&b| b).count();
        self.update(model, &l, &grads, n)
    }

    /// One full fine-tuning step on a right-padded [`Batch`].
    pub fn step_batch(&mut self, model: &mut LlamaModel, batch: &Batch) -> Result<StepStats> {
        self.no_pending()?;
        let leaves = self.check_and_leaves(model)?;
        let (l, grads) = value_and_grad(|_| batch_loss(model, batch), &leaves)?;
        let grads = widen_grads(grads)?;
        self.update(model, &l, &grads, batch.targets())
    }

    /// Add one micro-batch to the pending accumulation (evaluated immediately in f32).
    pub fn accumulate(&mut self, model: &LlamaModel, batch: &Batch) -> Result<()> {
        let leaves = self.check_and_leaves(model)?;
        let ids: Vec<usize> = leaves.iter().map(|a| a.ptr_id() as usize).collect();
        if let Some(a) = &self.accum {
            if a.leaf_ids != ids {
                return Err(Error::InvalidArgument("model weights changed during accumulation".into()));
            }
            if a.targets + batch.targets() >= 1 << 24 {
                return Err(Error::Unsupported("more than 2^24 accumulated target tokens".into()));
            }
        }
        let (s, g) = value_and_grad(|_| batch_nll_sum(model, batch), &leaves)?;
        let g = widen_grads(g)?;
        let next = match &self.accum {
            None => FullAccum { grads: g, nll_sum: s, targets: batch.targets(), micro_batches: 1, leaf_ids: ids },
            Some(a) => {
                let grads = a.grads.iter().zip(&g).map(|(x, y)| x.try_binary(y, BinaryOp::Add)).collect::<Result<Vec<_>>>()?;
                FullAccum { grads, nll_sum: a.nll_sum.try_binary(&s, BinaryOp::Add)?, targets: a.targets + batch.targets(), micro_batches: a.micro_batches + 1, leaf_ids: a.leaf_ids.clone() }
            }
        };
        let mut all: Vec<&Array> = next.grads.iter().collect();
        all.push(&next.nll_sum);
        crate::eval(&all)?;
        self.accum = Some(next);
        Ok(())
    }

    /// `(micro_batches, targets)` accumulated and not yet applied.
    pub fn pending(&self) -> (usize, usize) {
        self.accum.as_ref().map_or((0, 0), |a| (a.micro_batches, a.targets))
    }

    /// Drop any pending accumulation.
    pub fn discard(&mut self) {
        self.accum = None;
    }

    /// Pending scaled gradients `acc * div(1, f32(n))`, loss `S * c`, and `n`.
    pub fn accumulated(&self) -> Result<(Vec<Array>, Array, usize)> {
        let a = self.accum.as_ref().ok_or_else(|| Error::InvalidArgument("nothing accumulated".into()))?;
        let dev = a.nll_sum.device();
        let c = Array::scalar(1.0, dev)?.try_binary(&Array::scalar(a.targets as f32, dev)?, BinaryOp::Div)?;
        let grads = a.grads.iter().map(|g| g.try_binary(&c, BinaryOp::Mul)).collect::<Result<Vec<_>>>()?;
        Ok((grads, a.nll_sum.try_binary(&c, BinaryOp::Mul)?, a.targets))
    }

    /// Finish a pending accumulation with one AdamW update.
    pub fn apply(&mut self, model: &mut LlamaModel) -> Result<StepStats> {
        let leaves = self.check_and_leaves(model)?;
        let ids: Vec<usize> = leaves.iter().map(|a| a.ptr_id() as usize).collect();
        if self.accum.as_ref().is_some_and(|a| a.leaf_ids != ids) {
            return Err(Error::InvalidArgument("model weights changed during accumulation".into()));
        }
        let (grads, l, targets) = self.accumulated()?;
        let stats = self.update(model, &l, &grads, targets)?;
        self.accum = None;
        Ok(stats)
    }

    /// Accumulate every micro-batch in `batches`, then [`FullTrainer::apply`]; on any error the
    /// accumulation is discarded and `model` and `self` stay unchanged.
    pub fn step_accum(&mut self, model: &mut LlamaModel, batches: &[Batch]) -> Result<StepStats> {
        self.no_pending()?;
        if batches.is_empty() {
            return Err(Error::InvalidArgument("no micro-batches".into()));
        }
        let r = batches.iter().try_for_each(|b| self.accumulate(model, b)).and_then(|()| self.apply(model));
        if r.is_err() {
            self.accum = None;
        }
        r
    }
}
