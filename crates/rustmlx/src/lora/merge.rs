//! Deterministic dense LoRA `merge_into` / `merge_attached`, standalone Hugging Face safetensors
//! export, and ordinary-LoRA vs QLoRA memory estimation (docs/FP_CONTRACT_LORA_MERGE.md).

mod inspect;
mod patch;

pub use inspect::{LoraMemoryEstimate, estimate_memory};

use super::Module;
use super::adapter::{LoraAdapter, LoraLayer, is_installed};
use super::saved::SavedKind;
use crate::moe::Experts;
use crate::nn::{FeedForward, LlamaModel, Mixer};
use crate::{Array, Dtype, Error, Result};
use inspect::check_all_dense_for_merge;
use patch::{BlockPatch, FfnPatch, MixerPatch, merge_weight, plan_linear, plan_norm, plan_projections};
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
        model.check_adapters_supported()?;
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
