//! Deterministic dense LoRA `merge_into` / `merge_attached`, standalone Hugging Face safetensors
//! export, and ordinary-LoRA vs QLoRA memory estimation (docs/FP_CONTRACT_LORA_MERGE.md).

use super::adapter::{LoraAdapter, LoraLayer, is_installed};
use super::saved::{self, SavedKind};
use super::{LoraConfig, Module};
use crate::moe::Experts;
use crate::nn::{FeedForward, Linear, LlamaModel, Mixer, Projections, RmsNorm};
use crate::{Array, BinaryOp, Dtype, Error, Result};
use std::path::{Path, PathBuf};

/// Parse a target dense float dtype name (`"bf16"`, `"f16"`, `"f32"`).
pub fn parse_merge_dtype(s: &str) -> Result<Dtype> {
    match s.trim().to_ascii_lowercase().as_str() {
        "bf16" | "bfloat16" => Ok(Dtype::BF16),
        "f16" | "fp16" | "float16" => Ok(Dtype::F16),
        "f32" | "fp32" | "float32" => Ok(Dtype::F32),
        _ => Err(Error::InvalidArgument(format!("invalid merge dtype {s:?} (expected bf16, f16, or f32)"))),
    }
}

/// Upfront parameter and buffer-footprint estimate for [`LoraAdapter`] + [`super::LoraTrainer`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoraMemoryEstimate {
    /// True when the base model holds any MLX-quantised or GGUF weights (QLoRA); false when every
    /// model weight is dense floating-point (`bf16`/`f16`/`f32` ordinary LoRA).
    pub is_qlora: bool,
    /// Human-readable summary of the base model's weight storage (e.g. `"bf16 dense"`, `"MLX 4-bit"`, `"GGUF"`).
    pub base_summary: String,
    /// Total resident base-model weight bytes.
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
    let base_weight_bytes = saved::base_arrays(model)
        .iter()
        .fold(0u64, |acc, a| acc.saturating_add((a.size() as u64).saturating_mul(a.dtype().size() as u64)));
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
    /// `F16`: ordinary non-quantised LoRA and [`LoraAdapter::merge_into`] apply). `false` when any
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

fn check_all_dense_for_merge(model: &LlamaModel) -> Result<()> {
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

fn merge_weight(w: &Array, lora: Option<&LoraLayer>, target_dt: Option<Dtype>) -> Result<Option<Array>> {
    let dt_out = target_dt.unwrap_or(w.dtype());
    if let Some(l) = lora {
        if let Some(ia3_st) = &l.ia3 {
            return Ok(Some(super::ia3::merge_ia3_weight(w, ia3_st, dt_out)?));
        }
        if let Some(dora) = &l.dora {
            return Ok(Some(super::dora::merge_dora_weight(w, &l.a, &l.b, l.scale, &dora.m, dt_out)?));
        }
        let ba = l.b.try_matmul(&l.a)?;
        let delta = ba.try_binary(&Array::scalar(l.scale, w.device())?, BinaryOp::Mul)?;
        let w32 = w.try_astype(Dtype::F32)?.try_binary(&delta, BinaryOp::Add)?;
        Ok(Some(w32.try_astype(dt_out)?.try_contiguous()?))
    } else if w.dtype() != dt_out {
        Ok(Some(w.try_astype(dt_out)?.try_contiguous()?))
    } else {
        Ok(None)
    }
}

struct LinPatch {
    w: Option<Array>,
    bias: Option<Array>,
}

impl LinPatch {
    fn collect<'a>(&'a self, out: &mut Vec<&'a Array>) {
        if let Some(w) = &self.w {
            out.push(w);
        }
        if let Some(b) = &self.bias {
            out.push(b);
        }
    }

    fn apply(self, dst: &mut Linear) -> Result<()> {
        let Linear::Dense { w, bias } = dst else {
            return Err(Error::Internal("LinPatch applied to non-dense Linear".into()));
        };
        if let Some(nw) = self.w {
            *w = nw;
        }
        if let Some(nb) = self.bias
            && let Some(b) = bias
        {
            *b = nb;
        }
        Ok(())
    }
}

fn plan_linear(l: &Linear, lora: Option<&LoraLayer>, target_dt: Option<Dtype>) -> Result<LinPatch> {
    let Linear::Dense { w, bias } = l else {
        return Err(Error::Internal("plan_linear called on non-dense Linear".into()));
    };
    let nw = merge_weight(w, lora, target_dt)?;
    let nb = match (bias, lora.and_then(|lo| lo.ia3.as_ref()), target_dt) {
        (Some(b), Some(ia3_st), _) => super::ia3::merge_ia3_bias(b, ia3_st, target_dt.unwrap_or(b.dtype()))?,
        (Some(b), None, Some(dt)) if b.dtype() != dt => Some(b.try_astype(dt)?.try_contiguous()?),
        _ => None,
    };
    Ok(LinPatch { w: nw, bias: nb })
}

enum ProjPatch {
    Fused(LinPatch),
    Separate(Vec<LinPatch>),
}

impl ProjPatch {
    fn collect<'a>(&'a self, out: &mut Vec<&'a Array>) {
        match self {
            ProjPatch::Fused(p) => p.collect(out),
            ProjPatch::Separate(ps) => ps.iter().for_each(|p| p.collect(out)),
        }
    }

    fn apply(self, dst: &mut Projections) -> Result<()> {
        match (self, dst) {
            (ProjPatch::Fused(p), Projections::Fused { layer, .. }) => p.apply(layer),
            (ProjPatch::Separate(ps), Projections::Separate(ls)) => {
                for (p, l) in ps.into_iter().zip(ls) {
                    p.apply(l)?;
                }
                Ok(())
            }
            _ => Err(Error::Internal("ProjPatch variant mismatch".into())),
        }
    }
}

fn plan_projections(p: &Projections, loras: &[Option<&LoraLayer>], target_dt: Option<Dtype>) -> Result<ProjPatch> {
    match p {
        Projections::Separate(ls) => {
            if ls.len() != loras.len() {
                return Err(Error::Internal("projection count != lora count".into()));
            }
            Ok(ProjPatch::Separate(ls.iter().zip(loras).map(|(l, lo)| plan_linear(l, *lo, target_dt)).collect::<Result<_>>()?))
        }
        Projections::Fused { layer, sizes } => {
            if sizes.len() != loras.len() {
                return Err(Error::Internal("fused sizes count != lora count".into()));
            }
            let Linear::Dense { w, bias } = layer else {
                return Err(Error::Internal("plan_projections fused non-dense".into()));
            };
            let nw = if loras.iter().all(Option::is_none) && target_dt.is_none_or(|dt| w.dtype() == dt) {
                None
            } else {
                let mut parts = Vec::with_capacity(sizes.len());
                let mut start = 0usize;
                for (&sz, lo) in sizes.iter().zip(loras) {
                    let sl = w.try_slice(0, start, start + sz)?;
                    parts.push(merge_weight(&sl, *lo, target_dt)?.unwrap_or(sl));
                    start += sz;
                }
                let refs: Vec<&Array> = parts.iter().collect();
                Some(Array::try_concatenate(&refs, 0)?.try_contiguous()?)
            };
            let nb = match bias {
                None => None,
                Some(b) => {
                    let dt_b = target_dt.unwrap_or(b.dtype());
                    let any_ia3_out = loras.iter().flatten().any(|lo| lo.ia3.as_ref().is_some_and(|s| !s.is_feedforward));
                    if any_ia3_out {
                        let mut b_parts = Vec::with_capacity(sizes.len());
                        let mut b_off = 0usize;
                        for (&sz, lo) in sizes.iter().zip(loras) {
                            let b_sl = b.try_slice(0, b_off, b_off + sz)?;
                            let upd = match lo.and_then(|l| l.ia3.as_ref()) {
                                Some(ia3_st) => super::ia3::merge_ia3_bias(&b_sl, ia3_st, dt_b)?.unwrap_or(b_sl),
                                None if b_sl.dtype() != dt_b => b_sl.try_astype(dt_b)?.try_contiguous()?,
                                None => b_sl,
                            };
                            b_parts.push(upd);
                            b_off += sz;
                        }
                        let refs: Vec<&Array> = b_parts.iter().collect();
                        Some(Array::try_concatenate(&refs, 0)?.try_contiguous()?)
                    } else if b.dtype() != dt_b {
                        Some(b.try_astype(dt_b)?.try_contiguous()?)
                    } else {
                        None
                    }
                }
            };
            Ok(ProjPatch::Fused(LinPatch { w: nw, bias: nb }))
        }
    }
}

struct NormPatch {
    weight: Option<Array>,
    zc_raw: Option<Array>,
}

impl NormPatch {
    fn collect<'a>(&'a self, out: &mut Vec<&'a Array>) {
        if let Some(w) = &self.weight {
            out.push(w);
        }
        if let Some(r) = &self.zc_raw {
            out.push(r);
        }
    }

    fn apply(self, dst: &mut RmsNorm) {
        if let Some(r) = self.zc_raw {
            dst.zc_raw = Some(r);
        }
        if let Some(w) = self.weight {
            dst.weight = w;
        }
    }
}

fn plan_norm(n: &RmsNorm, target_dt: Option<Dtype>) -> Result<NormPatch> {
    let Some(dt) = target_dt else {
        return Ok(NormPatch { weight: None, zc_raw: None });
    };
    match &n.zc_raw {
        Some(raw) if raw.dtype() != dt => {
            let nr = raw.try_astype(dt)?.try_contiguous()?;
            let nw = nr.try_astype(Dtype::F32)?.try_binary(&Array::scalar(1.0, nr.device())?, BinaryOp::Add)?.try_contiguous()?;
            Ok(NormPatch { weight: Some(nw), zc_raw: Some(nr) })
        }
        Some(_) => Ok(NormPatch { weight: None, zc_raw: None }),
        None if n.weight.dtype() != dt => Ok(NormPatch { weight: Some(n.weight.try_astype(dt)?.try_contiguous()?), zc_raw: None }),
        None => Ok(NormPatch { weight: None, zc_raw: None }),
    }
}

enum MixerPatch {
    Attention {
        qkv: ProjPatch,
        o: LinPatch,
        q_norm: Option<NormPatch>,
        k_norm: Option<NormPatch>,
    },
    Linear {
        proj: ProjPatch,
        out: LinPatch,
        conv_w: Option<(Array, Vec<Array>)>,
        dt_bias: Option<(Array, Array)>,
        ones: Option<Array>,
    },
}

enum FfnPatch {
    Dense {
        gate_up: ProjPatch,
        down: LinPatch,
    },
    Moe {
        router: LinPatch,
        gate: Option<Array>,
        up: Option<Array>,
        down: Option<Array>,
        shared_gu: Option<ProjPatch>,
        shared_down: Option<LinPatch>,
        shared_gate: Option<LinPatch>,
    },
}

struct BlockPatch {
    input_norm: NormPatch,
    post_attn_norm: NormPatch,
    mixer: MixerPatch,
    ffn: FfnPatch,
}

impl LoraAdapter {
    /// Merge this adapter's `f32` low-rank updates `W + (B @ A) * scale` (and any `modules_to_save`
    /// `f32` master weights) into a dense float (`bf16`/`f16`/`f32`) `model` and set
    /// `model.adapter = None`, matching Hugging Face PEFT's `PeftModel.merge_and_unload()`
    /// (docs/FP_CONTRACT_LORA_MERGE.md).
    ///
    /// When `target_dtype` is `None`, each weight keeps its existing dense dtype; when
    /// `Some(Dtype::BF16 | Dtype::F16 | Dtype::F32)`, all dense decoder weights are converted to
    /// that dtype atomically. Refuses quantised (MLX affine or GGUF) models fail-closed with
    /// [`Error::Unsupported`] without mutating `model`.
    pub fn merge_into(&self, model: &mut LlamaModel, target_dtype: Option<Dtype>) -> Result<()> {
        if let Some(att) = &model.adapter
            && att.id != self.id
        {
            for s_att in &att.saved {
                if !is_installed(s_att, model) {
                    continue;
                }
                let Some(ins_ptr) = s_att.installed.as_ref().map(Array::ptr_id) else {
                    continue;
                };
                let owned_by_self = self.saved.iter().any(|s| {
                    s.kind == s_att.kind
                        && (s.installed.as_ref().is_some_and(|a| a.ptr_id() == ins_ptr)
                            || s.inherited.as_ref().is_some_and(|a| a.ptr_id() == ins_ptr))
                });
                if !owned_by_self {
                    return Err(Error::InvalidArgument(
                        "model.adapter has installed modules_to_save weights from another adapter: detach it first with LoraAdapter::detach_from or call LoraAdapter::merge_attached".into(),
                    ));
                }
            }
        }
        self.merge_into_checked(model, target_dtype)
    }

    /// Merge the currently attached `model.adapter` into `model` and clear `model.adapter = None`.
    /// On error, `model` and `model.adapter` remain completely unchanged.
    pub fn merge_attached(model: &mut LlamaModel, target_dtype: Option<Dtype>) -> Result<()> {
        let Some(ad) = model.adapter.take() else {
            return Err(Error::InvalidArgument("model has no attached LoRA adapter to merge".into()));
        };
        if let Err(e) = ad.merge_into_checked(model, target_dtype) {
            model.adapter = Some(ad);
            return Err(e);
        }
        Ok(())
    }

    fn merge_into_checked(&self, model: &mut LlamaModel, target_dtype: Option<Dtype>) -> Result<()> {
        if let Some(dt) = target_dtype
            && !dt.is_float()
        {
            return Err(Error::Unsupported(format!("LoRA merge_into target_dtype must be a float dtype (bf16, f16, or f32), got {dt:?}")));
        }
        if model.is_f32_residual() {
            return Err(Error::Unsupported("LoRA merge is not supported on --f32-residual models (inference-only)".into()));
        }
        check_all_dense_for_merge(model)?;
        self.check_lora_layers(model)?;
        for s in &self.saved {
            let cur = s.kind.model_weight(model)?;
            if cur.shape() != s.master.shape() || !cur.dtype().is_float() || cur.device() != model.device || s.master.device() != model.device {
                return Err(Error::InvalidArgument(format!("saved module {} does not fit model", s.kind.path())));
            }
        }

        let embed_patch = plan_linear(&model.embed.0, None, target_dtype)?;
        let mut block_patches = Vec::with_capacity(model.layers.len());
        for (i, b) in model.layers.iter().enumerate() {
            let lo = |m: Module| self.get(i, m);
            let input_norm = plan_norm(&b.input_norm, target_dtype)?;
            let post_attn_norm = plan_norm(&b.post_attn_norm, target_dtype)?;
            let mixer = match &b.mixer {
                Mixer::Attention(a) => MixerPatch::Attention {
                    qkv: plan_projections(&a.qkv, &[lo(Module::Q), lo(Module::K), lo(Module::V)], target_dtype)?,
                    o: plan_linear(&a.o, lo(Module::O), target_dtype)?,
                    q_norm: a.q_norm.as_ref().map(|n| plan_norm(n, target_dtype)).transpose()?,
                    k_norm: a.k_norm.as_ref().map(|n| plan_norm(n, target_dtype)).transpose()?,
                },
                Mixer::Linear(la) => {
                    let proj = plan_projections(
                        &la.proj,
                        &[lo(Module::InProjQkv), lo(Module::InProjZ), lo(Module::InProjB), lo(Module::InProjA)],
                        target_dtype,
                    )?;
                    let out = plan_linear(&la.out, lo(Module::OutProj), target_dtype)?;
                    let conv_w = match target_dtype {
                        Some(dt) if la.conv_w.dtype() != dt => {
                            let cw = la.conv_w.try_astype(dt)?.try_contiguous()?;
                            let taps = crate::linear::conv_taps(&cw)?;
                            Some((cw, taps))
                        }
                        _ => None,
                    };
                    let dt_bias = match target_dtype {
                        Some(dt) if la.dt_bias_raw.dtype() != dt => {
                            let raw = la.dt_bias_raw.try_astype(dt)?.try_contiguous()?;
                            let f32_b = raw.try_astype(Dtype::F32)?.try_contiguous()?;
                            Some((raw, f32_b))
                        }
                        _ => None,
                    };
                    let ones = match target_dtype {
                        Some(dt) if la.ones.dtype() != dt => Some(la.ones.try_astype(dt)?.try_contiguous()?),
                        _ => None,
                    };
                    MixerPatch::Linear { proj, out, conv_w, dt_bias, ones }
                }
            };
            let ffn = match &b.mlp {
                FeedForward::Dense(m) => FfnPatch::Dense {
                    gate_up: plan_projections(&m.gate_up, &[lo(Module::Gate), lo(Module::Up)], target_dtype)?,
                    down: plan_linear(&m.down, lo(Module::Down), target_dtype)?,
                },
                FeedForward::Moe(m) => {
                    let plan_ex = |ex: &Experts, l: Option<&LoraLayer>| -> Result<Option<Array>> {
                        let Experts::Dense { w } = ex else {
                            return Err(Error::Internal("plan_ex on non-dense Experts".into()));
                        };
                        merge_weight(w, l, target_dtype)
                    };
                    let (shared_gu, shared_down, shared_gate) = match &m.shared {
                        Some(sh) => (
                            Some(plan_projections(&sh.mlp.gate_up, &[lo(Module::SharedGate), lo(Module::SharedUp)], target_dtype)?),
                            Some(plan_linear(&sh.mlp.down, lo(Module::SharedDown), target_dtype)?),
                            sh.gate.as_ref().map(|g| plan_linear(g, None, target_dtype)).transpose()?,
                        ),
                        None => (None, None, None),
                    };
                    FfnPatch::Moe {
                        router: plan_linear(&m.router, None, target_dtype)?,
                        gate: plan_ex(&m.gate, lo(Module::Gate))?,
                        up: plan_ex(&m.up, lo(Module::Up))?,
                        down: plan_ex(&m.down, lo(Module::Down))?,
                        shared_gu,
                        shared_down,
                        shared_gate,
                    }
                }
            };
            block_patches.push(BlockPatch { input_norm, post_attn_norm, mixer, ffn });
        }
        let final_norm_patch = plan_norm(&model.norm, target_dtype)?;
        let lm_head_patch = model.lm_head.as_ref().map(|h| plan_linear(h, None, target_dtype)).transpose()?;
        let saved_patches: Vec<(SavedKind, Array)> = self
            .saved
            .iter()
            .map(|s| {
                let dt = target_dtype.unwrap_or(s.target_dtype);
                let w = if dt == Dtype::F32 { s.master.try_contiguous()? } else { s.master.try_astype(dt)?.try_contiguous()? };
                Ok((s.kind, w))
            })
            .collect::<Result<_>>()?;

        let mut to_eval: Vec<&Array> = vec![];
        embed_patch.collect(&mut to_eval);
        for bp in &block_patches {
            bp.input_norm.collect(&mut to_eval);
            bp.post_attn_norm.collect(&mut to_eval);
            match &bp.mixer {
                MixerPatch::Attention { qkv, o, q_norm, k_norm } => {
                    qkv.collect(&mut to_eval);
                    o.collect(&mut to_eval);
                    if let Some(n) = q_norm {
                        n.collect(&mut to_eval);
                    }
                    if let Some(n) = k_norm {
                        n.collect(&mut to_eval);
                    }
                }
                MixerPatch::Linear { proj, out, conv_w, dt_bias, ones } => {
                    proj.collect(&mut to_eval);
                    out.collect(&mut to_eval);
                    if let Some((cw, taps)) = conv_w {
                        to_eval.push(cw);
                        to_eval.extend(taps.iter());
                    }
                    if let Some((r, b)) = dt_bias {
                        to_eval.extend([r, b]);
                    }
                    if let Some(o) = ones {
                        to_eval.push(o);
                    }
                }
            }
            match &bp.ffn {
                FfnPatch::Dense { gate_up, down } => {
                    gate_up.collect(&mut to_eval);
                    down.collect(&mut to_eval);
                }
                FfnPatch::Moe { router, gate, up, down, shared_gu, shared_down, shared_gate } => {
                    router.collect(&mut to_eval);
                    for ex in [gate, up, down].into_iter().flatten() {
                        to_eval.push(ex);
                    }
                    if let Some(p) = shared_gu {
                        p.collect(&mut to_eval);
                    }
                    if let Some(p) = shared_down {
                        p.collect(&mut to_eval);
                    }
                    if let Some(p) = shared_gate {
                        p.collect(&mut to_eval);
                    }
                }
            }
        }
        final_norm_patch.collect(&mut to_eval);
        if let Some(p) = &lm_head_patch {
            p.collect(&mut to_eval);
        }
        for (_, w) in &saved_patches {
            to_eval.push(w);
        }
        if !to_eval.is_empty() {
            crate::eval(&to_eval)?;
        }

        // Commit all evaluated weights atomically.
        embed_patch.apply(&mut model.embed.0)?;
        for (bp, b) in block_patches.into_iter().zip(&mut model.layers) {
            bp.input_norm.apply(&mut b.input_norm);
            bp.post_attn_norm.apply(&mut b.post_attn_norm);
            match (bp.mixer, &mut b.mixer) {
                (MixerPatch::Attention { qkv, o, q_norm, k_norm }, Mixer::Attention(a)) => {
                    qkv.apply(&mut a.qkv)?;
                    o.apply(&mut a.o)?;
                    if let (Some(np), Some(n)) = (q_norm, &mut a.q_norm) {
                        np.apply(n);
                    }
                    if let (Some(np), Some(n)) = (k_norm, &mut a.k_norm) {
                        np.apply(n);
                    }
                }
                (MixerPatch::Linear { proj, out, conv_w, dt_bias, ones }, Mixer::Linear(la)) => {
                    proj.apply(&mut la.proj)?;
                    out.apply(&mut la.out)?;
                    if let Some((cw, taps)) = conv_w {
                        la.conv_w = cw;
                        la.conv_taps = taps;
                    }
                    if let Some((raw, f32_b)) = dt_bias {
                        la.dt_bias_raw = raw;
                        la.dt_bias = f32_b;
                    }
                    if let Some(o) = ones {
                        la.ones = o;
                    }
                }
                _ => return Err(Error::Internal("MixerPatch variant mismatch".into())),
            }
            match (bp.ffn, &mut b.mlp) {
                (FfnPatch::Dense { gate_up, down }, FeedForward::Dense(m)) => {
                    gate_up.apply(&mut m.gate_up)?;
                    down.apply(&mut m.down)?;
                }
                (FfnPatch::Moe { router, gate, up, down, shared_gu, shared_down, shared_gate }, FeedForward::Moe(m)) => {
                    router.apply(&mut m.router)?;
                    if let (Some(nw), Experts::Dense { w }) = (gate, &mut m.gate) {
                        *w = nw;
                    }
                    if let (Some(nw), Experts::Dense { w }) = (up, &mut m.up) {
                        *w = nw;
                    }
                    if let (Some(nw), Experts::Dense { w }) = (down, &mut m.down) {
                        *w = nw;
                    }
                    if let Some(sh) = &mut m.shared {
                        if let Some(p) = shared_gu {
                            p.apply(&mut sh.mlp.gate_up)?;
                        }
                        if let Some(p) = shared_down {
                            p.apply(&mut sh.mlp.down)?;
                        }
                        if let (Some(p), Some(g)) = (shared_gate, &mut sh.gate) {
                            p.apply(g)?;
                        }
                    }
                }
                _ => return Err(Error::Internal("FfnPatch variant mismatch".into())),
            }
        }
        final_norm_patch.apply(&mut model.norm);
        if let (Some(p), Some(h)) = (lm_head_patch, &mut model.lm_head) {
            p.apply(h)?;
        }
        for (kind, w) in saved_patches {
            kind.set_model_weight(model, w)?;
        }
        model.adapter = None;
        Ok(())
    }
}

/// Merge `adapter` into dense `model` (converting to `target_dtype` if given) and write a
/// standalone Hugging Face safetensors directory (`config.json`, tokenizer/processor metadata, and
/// single-file or 4 GiB-sharded `.safetensors` weights) to `out_dir`
/// ([`crate::finetune::save_checkpoint`]; docs/FP_CONTRACT_LORA_MERGE.md).
pub fn save_merged_checkpoint(
    model: &mut LlamaModel,
    adapter: &LoraAdapter,
    src_dir: impl AsRef<Path>,
    out_dir: impl AsRef<Path>,
    target_dtype: Option<Dtype>,
) -> Result<Vec<PathBuf>> {
    let src_dir = src_dir.as_ref();
    let out_dir = out_dir.as_ref();
    crate::finetune::precheck_merged_export(model, Some(src_dir), out_dir)?;
    adapter.merge_into(model, target_dtype)?;
    crate::finetune::save_checkpoint_merged(model, src_dir, out_dir)
}

/// Merge `adapter` into dense `model` and write only `.safetensors` weight file(s) (and
/// `model.safetensors.index.json` when sharded) to `out_dir` ([`crate::finetune::save_safetensors`]).
pub fn save_merged_safetensors(
    model: &mut LlamaModel,
    adapter: &LoraAdapter,
    out_dir: impl AsRef<Path>,
    target_dtype: Option<Dtype>,
) -> Result<Vec<PathBuf>> {
    let out_dir = out_dir.as_ref();
    crate::finetune::precheck_merged_export(model, None, out_dir)?;
    adapter.merge_into(model, target_dtype)?;
    crate::finetune::save_safetensors_merged(model, out_dir)
}
