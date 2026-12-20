//! Training: the loss over masked next-token targets, padded batches, gradient accumulation and
//! the AdamW trainer over the adapters (docs/FP_CONTRACT.md "LoRA").

use crate::grad::{register_custom_vjp, value_and_grad, vjp};
use crate::nn::{Linear, LlamaModel};
use crate::optim::AdamW;
use crate::array::NodeIds;
use crate::{Array, BinaryOp, Dtype, Error, Result};
use std::sync::atomic::{AtomicUsize, Ordering};

/// Target rows per checkpointed vocabulary cross-entropy chunk (`docs/FP_CONTRACT_CHUNKED_LOSS.md`).
pub const LOSS_CHUNK_ROWS: usize = 128;

/// Test override for [`LOSS_CHUNK_ROWS`] (0 = default 128).
#[doc(hidden)]
pub static LOSS_CHUNK_ROWS_FORCE: AtomicUsize = AtomicUsize::new(0);

fn clone_linear(l: &Linear) -> Linear {
    match l {
        Linear::Dense { w, bias } => Linear::Dense { w: w.clone(), bias: bias.clone() },
        Linear::Quantized { wq, scales, biases, group, bits, bias } => Linear::Quantized {
            wq: wq.clone(),
            scales: scales.clone(),
            biases: biases.clone(),
            group: *group,
            bits: *bits,
            bias: bias.clone(),
        },
        Linear::Gguf { w, bias } => Linear::Gguf { w: w.clone(), bias: bias.clone() },
    }
}

fn head_nll_chunk(head: &Linear, hc: &Array, ids_slice: &[u32], post: crate::muse::HeadPost) -> Result<Array> {
    let idx = Array::from_indices(ids_slice, &[ids_slice.len()], hc.device())?;
    post.apply(&head.forward(hc)?)?.try_astype(Dtype::F32)?.try_log_softmax(-1)?.try_take_along_last(&idx)?.try_neg()
}

/// Per-target negative log-likelihoods `[n]` (`F32`) from gathered hidden rows `x_tgt` (`[n, D]`),
/// evaluated in checkpointed target-row chunks when `n > chunk` (`docs/FP_CONTRACT_CHUNKED_LOSS.md`).
pub(crate) fn target_nlls(model: &LlamaModel, x_tgt: &Array, ids: &[u32]) -> Result<Array> {
    let n = ids.len();
    let h = model.norm_hidden_for_logits(x_tgt)?;
    let head = model.head_linear();
    let post = model.head_post();
    let forced = LOSS_CHUNK_ROWS_FORCE.load(Ordering::Relaxed);
    let chunk = if forced > 0 { forced } else { LOSS_CHUNK_ROWS };
    if n <= chunk {
        return head_nll_chunk(head, &h, ids, post);
    }
    let mut parts = Vec::with_capacity(n.div_ceil(chunk));
    for lo in (0..n).step_by(chunk) {
        let hi = (lo + chunk).min(n);
        parts.push(head_nll_chunk(head, &h.try_slice(0, lo, hi)?, &ids[lo..hi], post)?);
    }
    let refs: Vec<&Array> = parts.iter().collect();
    let out = Array::try_concatenate(&refs, 0)?;
    let ids_owned = ids.to_vec();
    match head {
        Linear::Dense { w, bias } => {
            let mut custom_ins = vec![h.clone(), w.clone()];
            if let Some(b) = bias {
                custom_ins.push(b.clone());
            }
            let (h_cap, w_cap, b_cap) = (h, w.clone(), bias.clone());
            register_custom_vjp(&out, custom_ins, move |g_nll, active| {
                let need_h = active.contains(&h_cap.ptr_id());
                let need_w = active.contains(&w_cap.ptr_id());
                let need_b = b_cap.as_ref().is_some_and(|b| active.contains(&b.ptr_id()));
                let n_ins = 2 + usize::from(b_cap.is_some());
                if !need_h && !need_w && !need_b {
                    return Ok(vec![None; n_ins]);
                }
                let mut gh_parts = Vec::new();
                let mut acc_w: Option<Array> = None;
                let mut acc_b: Option<Array> = None;
                for lo in (0..n).step_by(chunk) {
                    let hi = (lo + chunk).min(n);
                    let hc = h_cap.try_slice(0, lo, hi)?;
                    let gc = g_nll.try_slice(0, lo, hi)?;
                    let idx = Array::from_indices(&ids_owned[lo..hi], &[hi - lo], hc.device())?;
                    let raw_c = hc.try_matmul(&w_cap.try_t()?)?;
                    let b_ref = b_cap.clone();
                    let (_, g_tail) = vjp(
                        move |p| {
                            let y = match &b_ref {
                                Some(b) => p[0].try_binary(b, BinaryOp::Add)?,
                                None => p[0].clone(),
                            };
                            Ok(vec![post.apply(&y)?.try_astype(Dtype::F32)?.try_log_softmax(-1)?.try_take_along_last(&idx)?.try_neg()?])
                        },
                        std::slice::from_ref(&raw_c),
                        std::slice::from_ref(&gc),
                    )?;
                    let g_raw = &g_tail[0];
                    if need_h {
                        gh_parts.push(g_raw.try_matmul(&w_cap)?);
                    }
                    if need_w {
                        let dw_c = g_raw.try_astype(Dtype::F32)?.try_t()?.try_matmul(&hc.try_astype(Dtype::F32)?)?;
                        acc_w = Some(match acc_w {
                            None => dw_c,
                            Some(prev) => prev.try_binary(&dw_c, BinaryOp::Add)?,
                        });
                    }
                    if need_b {
                        let db_c = g_raw.try_astype(Dtype::F32)?.try_sum_axes(&[0], false)?;
                        acc_b = Some(match acc_b {
                            None => db_c,
                            Some(prev) => prev.try_binary(&db_c, BinaryOp::Add)?,
                        });
                    }
                }
                let gh = if need_h {
                    let refs: Vec<&Array> = gh_parts.iter().collect();
                    Some(Array::try_concatenate(&refs, 0)?)
                } else {
                    None
                };
                let gw = match acc_w {
                    Some(a) => Some(a.try_astype(w_cap.dtype())?),
                    None => None,
                };
                let mut res = vec![gh, gw];
                if let Some(b) = &b_cap {
                    res.push(match acc_b {
                        Some(a) => Some(a.try_astype(b.dtype())?),
                        None => None,
                    });
                }
                Ok(res)
            });
        }
        Linear::Quantized { bias, .. } | Linear::Gguf { bias, .. } => {
            let mut custom_ins = vec![h.clone()];
            if let Some(b) = bias {
                custom_ins.push(b.clone());
            }
            let (h_cap, b_cap, head_cap) = (h, bias.clone(), clone_linear(head));
            register_custom_vjp(&out, custom_ins, move |g_nll, active| {
                let need_h = active.contains(&h_cap.ptr_id());
                let need_b = b_cap.as_ref().is_some_and(|b| active.contains(&b.ptr_id()));
                let n_ins = 1 + usize::from(b_cap.is_some());
                if !need_h && !need_b {
                    return Ok(vec![None; n_ins]);
                }
                let mut gh_parts = Vec::new();
                let mut acc_b: Option<Array> = None;
                for lo in (0..n).step_by(chunk) {
                    let hi = (lo + chunk).min(n);
                    let hc = h_cap.try_slice(0, lo, hi)?;
                    let gc = g_nll.try_slice(0, lo, hi)?;
                    let idx = Array::from_indices(&ids_owned[lo..hi], &[hi - lo], hc.device())?;
                    let raw_c = match &head_cap {
                        Linear::Quantized { wq, scales, biases, group, bits, .. } => hc.try_quantized_matmul(wq, scales, biases, *group, *bits)?,
                        Linear::Gguf { w, .. } => hc.try_gguf_matmul(w)?,
                        Linear::Dense { .. } => return Err(Error::Internal("expected quantised head".into())),
                    };
                    let b_ref = b_cap.clone();
                    let (_, g_tail) = vjp(
                        move |p| {
                            let y = match &b_ref {
                                Some(b) => p[0].try_binary(b, BinaryOp::Add)?,
                                None => p[0].clone(),
                            };
                            Ok(vec![post.apply(&y)?.try_astype(Dtype::F32)?.try_log_softmax(-1)?.try_take_along_last(&idx)?.try_neg()?])
                        },
                        std::slice::from_ref(&raw_c),
                        std::slice::from_ref(&gc),
                    )?;
                    let g_raw = &g_tail[0];
                    if need_h {
                        let head_c = clone_linear(&head_cap);
                        let (_, cg) = vjp(
                            move |p| match &head_c {
                                Linear::Quantized { wq, scales, biases, group, bits, .. } => Ok(vec![p[0].try_quantized_matmul(wq, scales, biases, *group, *bits)?]),
                                Linear::Gguf { w, .. } => Ok(vec![p[0].try_gguf_matmul(w)?]),
                                Linear::Dense { .. } => Err(Error::Internal("expected quantised head".into())),
                            },
                            std::slice::from_ref(&hc),
                            std::slice::from_ref(g_raw),
                        )?;
                        gh_parts.push(cg[0].clone());
                    }
                    if need_b {
                        let db_c = g_raw.try_astype(Dtype::F32)?.try_sum_axes(&[0], false)?;
                        acc_b = Some(match acc_b {
                            None => db_c,
                            Some(prev) => prev.try_binary(&db_c, BinaryOp::Add)?,
                        });
                    }
                }
                let gh = if need_h {
                    let refs: Vec<&Array> = gh_parts.iter().collect();
                    Some(Array::try_concatenate(&refs, 0)?)
                } else {
                    None
                };
                let mut res = vec![gh];
                if let Some(b) = &b_cap {
                    res.push(match acc_b {
                        Some(a) => Some(a.try_astype(b.dtype())?),
                        None => None,
                    });
                }
                Ok(res)
            });
        }
    }
    Ok(out)
}

/// Loss mask for a prompt/completion pair: positions `>= prompt_len` (and >= 1) are targets.
pub fn completion_mask(prompt_len: usize, len: usize) -> Vec<bool> {
    (0..len).map(|t| t >= prompt_len.max(1)).collect()
}

/// Next-token cross-entropy of `model` (with its adapter) on `tokens`, averaged over the
/// targets `mask[t]` (docs/FP_CONTRACT.md "LoRA", training loss): a scalar f32 graph.
/// `mask[0]` must be false and at least one position a target.
pub fn loss(model: &LlamaModel, tokens: &[u32], mask: &[bool]) -> Result<Array> {
    let t = tokens.len();
    if mask.len() != t {
        return Err(Error::InvalidArgument(format!("loss mask has {} entries for {t} tokens", mask.len())));
    }
    if mask.first() == Some(&true) {
        return Err(Error::InvalidArgument("token 0 cannot be a target (nothing precedes it)".into()));
    }
    let targets: Vec<usize> = (1..t).filter(|&i| mask[i]).collect();
    let n = targets.len();
    if n == 0 {
        return Err(Error::InvalidArgument("the loss mask selects no target token".into()));
    }
    if n >= 1 << 24 {
        return Err(Error::Unsupported("more than 2^24 target tokens".into()));
    }
    let dev = model.device;
    let to_u32 = |v: usize| u32::try_from(v).map_err(|_| Error::Unsupported("sequence beyond 2^32 tokens".into()));
    let rows: Vec<u32> = targets.iter().map(|&i| to_u32(i - 1)).collect::<Result<_>>()?;
    let ids: Vec<u32> = targets.iter().map(|&i| tokens[i]).collect();
    // every other token is checked by the embedding; targets are only ever gathered
    let v = model.head_post().vocab_slice.unwrap_or(model.config.vocab_size);
    if let Some(&bad) = ids.iter().find(|&&id| id as usize >= v) {
        return Err(Error::InvalidArgument(format!("target token id {bad} >= vocabulary size {v}")));
    }
    let x = model.hidden_states(&tokens[..t - 1])?;
    let x = x.try_take_rows(&Array::from_indices(&rows, &[n], dev)?)?;
    let nll = target_nlls(model, &x, &ids)?;
    nll.try_sum(-1)?.try_binary(&Array::scalar(n as f32, dev)?, BinaryOp::Div)
}

/// [`loss`] with deterministic LoRA dropout active for `(step, micro_batch)`
/// (docs/FP_CONTRACT_LORA_DROPOUT.md). When `config.dropout == 0.0` this is bit-identical to
/// [`loss`].
pub fn loss_with_dropout(model: &LlamaModel, tokens: &[u32], mask: &[bool], step: u32, micro_batch: u32) -> Result<Array> {
    let _guard = model.adapter.as_ref().map(|ad| ad.dropout_guard(step, micro_batch)).transpose()?;
    loss(model, tokens, mask)
}

/// A right-padded micro-batch of training sequences (docs/FP_CONTRACT.md "LoRA", padded
/// batch): each sequence with its target mask, and the pad id filling every row of the
/// forward input up to the longest sequence. Pads are never targets.
#[derive(Clone, Debug, PartialEq)]
pub struct Batch {
    seqs: Vec<(Vec<u32>, Vec<bool>)>,
    pad_id: u32,
    targets: usize,
}

impl Batch {
    /// `seqs`: `(tokens, mask)` pairs, in order (the order of the loss's targets). Each sequence
    /// is non-empty, its mask has one entry per token and `mask[0]` is false; the batch has at
    /// least one target (and fewer than 2^24). `pad_id` must be a valid token id (e.g. 0 or the
    /// tokenizer's pad; checked against the vocabulary by the forward).
    pub fn new(seqs: Vec<(Vec<u32>, Vec<bool>)>, pad_id: u32) -> Result<Batch> {
        if seqs.is_empty() {
            return Err(Error::InvalidArgument("empty batch".into()));
        }
        let mut targets = 0usize;
        for (i, (t, m)) in seqs.iter().enumerate() {
            if t.is_empty() {
                return Err(Error::InvalidArgument(format!("sequence {i} of the batch is empty")));
            }
            if m.len() != t.len() {
                return Err(Error::InvalidArgument(format!("sequence {i}: loss mask has {} entries for {} tokens", m.len(), t.len())));
            }
            if m[0] {
                return Err(Error::InvalidArgument(format!("sequence {i}: token 0 cannot be a target (nothing precedes it)")));
            }
            targets += m.iter().filter(|&&b| b).count();
        }
        if targets == 0 {
            return Err(Error::InvalidArgument("the batch's masks select no target token".into()));
        }
        if targets >= 1 << 24 {
            return Err(Error::Unsupported("more than 2^24 target tokens".into()));
        }
        Ok(Batch { seqs, pad_id, targets })
    }

    /// A batch of one sequence (no padding).
    pub fn single(tokens: &[u32], mask: &[bool]) -> Result<Batch> {
        Batch::new(vec![(tokens.to_vec(), mask.to_vec())], 0)
    }

    /// Sequences.
    pub fn len(&self) -> usize {
        self.seqs.len()
    }

    /// Always false (a batch has at least one sequence).
    pub fn is_empty(&self) -> bool {
        self.seqs.is_empty()
    }

    /// Target tokens (the loss's divisor).
    pub fn targets(&self) -> usize {
        self.targets
    }

    /// Real (non-pad) tokens over all sequences.
    pub fn tokens(&self) -> usize {
        self.seqs.iter().map(|(t, _)| t.len()).sum()
    }

    /// Forward width W = longest sequence − 1 (the forward input is [B, W]).
    pub fn width(&self) -> usize {
        self.seqs.iter().map(|(t, _)| t.len()).max().unwrap_or(1) - 1
    }

    /// The pad id.
    pub fn pad_id(&self) -> u32 {
        self.pad_id
    }

    /// The forward input [B·W], row-major: each row `tokens[..len - 1]`, then pad ids (right
    /// padding).
    pub fn input_ids(&self) -> Vec<u32> {
        let w = self.width();
        let mut out = Vec::with_capacity(self.len() * w);
        for (t, _) in &self.seqs {
            out.extend_from_slice(&t[..t.len() - 1]);
            out.resize(out.len() + w + 1 - t.len(), self.pad_id);
        }
        out
    }

    /// The targets in loss order (sequence, then position): (flattened input row, label).
    pub fn target_rows(&self) -> Vec<(usize, u32)> {
        let w = self.width();
        let mut out = vec![];
        for (b, (t, m)) in self.seqs.iter().enumerate() {
            out.extend((1..t.len()).filter(|&i| m[i]).map(|i| (b * w + i - 1, t[i])));
        }
        out
    }
}

/// Sum of the next-token NLL over every target of `batch` (docs/FP_CONTRACT.md "LoRA",
/// batched loss): one fixed-tree f32 sum over the targets in (sequence, position) order. A
/// scalar f32 graph.
pub fn batch_nll_sum(model: &LlamaModel, batch: &Batch) -> Result<Array> {
    let w = batch.width();
    if w == 0 {
        return Err(Error::InvalidArgument("the batch has no token to predict from".into()));
    }
    let tr = batch.target_rows();
    let n = tr.len();
    let dev = model.device;
    let v = model.head_post().vocab_slice.unwrap_or(model.config.vocab_size);
    if let Some(&(_, bad)) = tr.iter().find(|&&(_, id)| id as usize >= v) {
        return Err(Error::InvalidArgument(format!("target token id {bad} >= vocabulary size {v}")));
    }
    let to_u32 = |v: usize| u32::try_from(v).map_err(|_| Error::Unsupported("batch beyond 2^32 rows".into()));
    let rows: Vec<u32> = tr.iter().map(|&(r, _)| to_u32(r)).collect::<Result<_>>()?;
    let ids: Vec<u32> = tr.iter().map(|&(_, id)| id).collect();
    let b = batch.len();
    let x = model.hidden_states_batch(&batch.input_ids(), b)?.try_reshape(&[b * w, model.config.hidden_size])?;
    let x = x.try_take_rows(&Array::from_indices(&rows, &[n], dev)?)?;
    target_nlls(model, &x, &ids)?.try_sum(-1)
}

/// Mean next-token cross-entropy over every target of `batch`: `div(batch_nll_sum, f32(n))`
/// with n the batch's target count (the token-weighted mean). For a batch of one sequence the
/// graph is [`loss`]'s, bit for bit.
pub fn batch_loss(model: &LlamaModel, batch: &Batch) -> Result<Array> {
    batch_nll_sum(model, batch)?.try_binary(&Array::scalar(batch.targets() as f32, model.device)?, BinaryOp::Div)
}

/// What one training step measured (both evaluated with the update).
#[derive(Copy, Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct StepStats {
    /// The loss before the update (the mean over all targets of the step).
    pub loss: f32,
    /// [`crate::optim::grad_norm`] of the adapter gradients the update used, in parameter order
    /// (with accumulation: of the accumulated, scaled gradient).
    pub grad_norm: f32,
    /// Target tokens of the step (over all micro-batches).
    pub targets: usize,
}

/// Gradient accumulation in progress (docs/FP_CONTRACT.md "LoRA", gradient accumulation).
#[derive(Clone)]
struct Accum {
    /// `acc_k`: the running sum of the micro-batches' NLL-sum gradients, in parameter order.
    grads: Vec<Array>,
    /// `S_1 + ... + S_k`.
    nll_sum: Array,
    targets: usize,
    micro_batches: usize,
    /// Identities of the trainable parameters and installed weights the gradients were taken at:
    /// every micro-batch of one accumulation must use the same weights (checked in `accumulate`
    /// and `apply`).
    params: NodeIds,
}

/// AdamW over the adapter parameters (and any `modules_to_save` f32 masters), with one sequence ([`LoraTrainer::step`]), one
/// padded batch ([`LoraTrainer::step_batch`]) or several accumulated micro-batches
/// ([`LoraTrainer::accumulate`] then [`LoraTrainer::apply`], or [`LoraTrainer::step_accum`])
/// per update. All state lives in the trainer.
pub struct LoraTrainer {
    pub opt: AdamW,
    loraplus_lr_ratio: f32,
    accum: Option<Accum>,
    /// Completed optimizer steps (key component for deterministic LoRA dropout).
    dropout_step: u32,
}

pub(crate) struct Trainable {
    /// f32 master parameters (LoRA A/B[/m] then saved f32 masters) — updated by AdamW.
    pub(crate) masters: Vec<Array>,
    /// Differentiation leaves in `LlamaModel` (LoRA A/B[/m] then saved model weights in their storage dtype).
    pub(crate) leaves: Vec<Array>,
    /// Number of LoRA/DoRA tensors preceding any `modules_to_save` tensors.
    pub(crate) n_lora: usize,
    /// Storage dtypes of the saved modules (`leaves[n_lora..]`).
    pub(crate) saved_dtypes: Vec<Dtype>,
}

pub(crate) fn trainable(model: &LlamaModel) -> Result<Trainable> {
    if let Some(arch) = model.adapter_unsupported_arch() {
        return Err(Error::Unsupported(format!("LoRA / IA3 / DPO training is not supported on {arch} models (their forward does not apply adapters)")));
    }
    if model.is_f32_residual() {
        return Err(Error::Unsupported("LoRA training is not supported on --f32-residual models (inference-only)".into()));
    }
    if model.exec_mode != crate::ExecMode::Exact || model.matmul_impl != crate::MatmulImpl::Exact {
        return Err(Error::Unsupported("LoRA training requires ExecMode::Exact and MatmulImpl::Exact (T2)".into()));
    }
    if model.steer.is_some() {
        return Err(Error::InvalidArgument("model has residual steering attached: detach it for LoRA / DPO training".into()));
    }
    let ad = model.adapter.as_ref().ok_or_else(|| Error::InvalidArgument("the model has no adapter to train".into()))?;
    ad.check_model(model)?;
    let masters = ad.params();
    let n_lora = ad.lora_param_count();
    let mut leaves = masters[..n_lora].to_vec();
    leaves.extend(ad.saved_model_weights(model)?);
    Ok(Trainable { masters, leaves, n_lora, saved_dtypes: ad.saved_dtypes() })
}

pub(crate) fn leaf_ids(t: &Trainable) -> NodeIds {
    NodeIds::of(t.masters.iter().chain(&t.leaves[t.n_lora..]))
}

/// Exact widening of `modules_to_save` gradients from their storage dtype `dt` to f32: bit-identical
/// to the VJP of `Cast(F32 -> dt)` (docs/FP_CONTRACT_MODULES_TO_SAVE.md).
pub(crate) fn widen_saved_grads(mut grads: Vec<Array>, n_lora: usize) -> Result<Vec<Array>> {
    for g in &mut grads[n_lora..] {
        if g.dtype() != Dtype::F32 {
            *g = g.try_astype(Dtype::F32)?;
        }
    }
    Ok(grads)
}

pub(crate) fn scalar_value(a: &Array) -> Result<f32> {
    a.to_vec()?.first().copied().ok_or_else(|| Error::Internal("empty scalar".into()))
}

impl LoraTrainer {
    /// AdamW state for `model`'s adapter (including any `modules_to_save` f32 masters).
    pub fn new(model: &LlamaModel, lr: f32, weight_decay: f32) -> Result<LoraTrainer> {
        let t = trainable(model)?;
        Ok(LoraTrainer {
            opt: AdamW::new(&t.masters, lr, weight_decay)?,
            loraplus_lr_ratio: 1.0,
            accum: None,
            dropout_step: 0,
        })
    }

    /// Current LoRA+ `lora_B / lora_A` learning-rate ratio (`1.0` = standard uniform LR).
    pub fn loraplus_lr_ratio(&self) -> f32 {
        self.loraplus_lr_ratio
    }

    /// Configure LoRA+ (`eta_B = ratio * eta_A`, `1.0` on `lora_A`, DoRA `m`, and `modules_to_save`
    /// masters; `docs/FP_CONTRACT_DORA.md` §1).
    pub fn set_loraplus_lr_ratio(&mut self, model: &LlamaModel, ratio: f32) -> Result<()> {
        let ad = model.adapter.as_ref().ok_or_else(|| Error::InvalidArgument("the model has no adapter to train".into()))?;
        let mults = ad.param_lr_mults(ratio)?;
        if ratio == 1.0 {
            self.opt.clear_lr_mults();
        } else {
            self.opt.set_lr_mults(mults)?;
        }
        self.loraplus_lr_ratio = ratio;
        Ok(())
    }

    /// Builder form of [`LoraTrainer::set_loraplus_lr_ratio`].
    pub fn with_loraplus(mut self, model: &LlamaModel, ratio: f32) -> Result<Self> {
        self.set_loraplus_lr_ratio(model, ratio)?;
        Ok(self)
    }

    /// Current AdamW learning rate.
    pub fn lr(&self) -> f32 {
        self.opt.lr
    }

    /// Set the AdamW learning rate for subsequent optimiser updates (e.g. from [`crate::optim::LrSchedule`]).
    pub fn set_lr(&mut self, lr: f32) {
        self.opt.lr = lr;
    }

    fn no_pending(&self) -> Result<()> {
        match &self.accum {
            Some(a) => Err(Error::InvalidArgument(format!("{} accumulated micro-batches are pending: apply or discard them first", a.micro_batches))),
            None => Ok(()),
        }
    }

    /// The gradient norm and one AdamW update, evaluated together with `loss` (fused,
    /// plan-cached `eval`). The optimizer advances on a copy that replaces the trainer's only
    /// after the evaluation succeeded, so a failed step leaves no trace; then the model's
    /// adapter parameters (and any `modules_to_save` weights) are replaced atomically.
    fn update(&mut self, model: &mut LlamaModel, t: &Trainable, loss: &Array, grads: &[Array], targets: usize) -> Result<StepStats> {
        let next_step = self.dropout_step.checked_add(1).ok_or_else(|| Error::Unsupported("more than 2^32 optimizer steps".into()))?;
        let norm = crate::optim::grad_norm(grads)?;
        let mut opt = self.opt.clone();
        let mut new_masters = opt.step(&t.masters, grads)?;
        let new_saved_masters = new_masters.split_off(t.n_lora);
        let new_lora = new_masters;
        let new_model_ws: Vec<Array> = new_saved_masters
            .iter()
            .zip(&t.saved_dtypes)
            .map(|(m, &dt)| if dt == Dtype::F32 { Ok(m.clone()) } else { m.try_astype(dt)?.try_contiguous() })
            .collect::<Result<_>>()?;
        let mut all: Vec<&Array> = new_lora.iter().chain(&new_saved_masters).chain(&new_model_ws).collect();
        all.extend([loss, &norm]);
        all.extend(opt.state());
        crate::eval(&all)?;
        let stats = StepStats { loss: scalar_value(loss)?, grad_norm: scalar_value(&norm)?, targets };
        let mut ad = model.adapter.take().ok_or_else(|| Error::InvalidArgument("the model has no adapter to train".into()))?;
        let res = ad.apply_updated_params(new_lora, new_saved_masters, new_model_ws, model);
        model.adapter = Some(ad);
        res?;
        self.opt = opt;
        self.dropout_step = next_step;
        Ok(stats)
    }

    /// One step on `tokens` with target `mask`: forward without a KV cache, the loss, the
    /// adapter (and `modules_to_save`) gradients and their norm, an AdamW update; all evaluated
    /// together (fused, plan-cached `eval`). Replaces the model's trainable parameters.
    pub fn step(&mut self, model: &mut LlamaModel, tokens: &[u32], mask: &[bool]) -> Result<StepStats> {
        self.no_pending()?;
        let t = trainable(model)?;
        let (l, grads) = {
            let _guard = model.adapter.as_ref().map(|ad| ad.dropout_guard(self.dropout_step, 0)).transpose()?;
            value_and_grad(|_| loss(model, tokens, mask), &t.leaves)?
        };
        let grads = widen_saved_grads(grads, t.n_lora)?;
        let n = mask.iter().skip(1).filter(|&&b| b).count();
        self.update(model, &t, &l, &grads, n)
    }

    /// One step on a padded batch: the gradient of [`batch_loss`] (the mean over all of the
    /// batch's targets), its norm and one AdamW update, evaluated together. A batch of one
    /// sequence gives exactly [`LoraTrainer::step`]'s losses, norms and parameters.
    pub fn step_batch(&mut self, model: &mut LlamaModel, batch: &Batch) -> Result<StepStats> {
        self.no_pending()?;
        let t = trainable(model)?;
        let (l, grads) = {
            let _guard = model.adapter.as_ref().map(|ad| ad.dropout_guard(self.dropout_step, 0)).transpose()?;
            value_and_grad(|_| batch_loss(model, batch), &t.leaves)?
        };
        let grads = widen_saved_grads(grads, t.n_lora)?;
        self.update(model, &t, &l, &grads, batch.targets())
    }

    /// Add one micro-batch to the pending accumulation: the gradient of its NLL sum (no
    /// division) is added to the running sum, in call order, and evaluated now (only the
    /// running sum stays in memory). The model is not changed. On error nothing is added.
    pub fn accumulate(&mut self, model: &LlamaModel, batch: &Batch) -> Result<()> {
        let t = trainable(model)?;
        let ids = leaf_ids(&t);
        if let Some(a) = &self.accum {
            if a.params != ids {
                return Err(Error::InvalidArgument("the adapter's weights changed during accumulation (accumulate all micro-batches, then apply)".into()));
            }
            if a.targets + batch.targets() >= 1 << 24 {
                return Err(Error::Unsupported("more than 2^24 accumulated target tokens".into()));
            }
        }
        let mb = u32::try_from(self.accum.as_ref().map_or(0, |a| a.micro_batches)).map_err(|_| Error::Unsupported("more than 2^32 accumulated micro-batches".into()))?;
        let (s, g) = {
            let _guard = model.adapter.as_ref().map(|ad| ad.dropout_guard(self.dropout_step, mb)).transpose()?;
            value_and_grad(|_| batch_nll_sum(model, batch), &t.leaves)?
        };
        let g = widen_saved_grads(g, t.n_lora)?;
        let next = match &self.accum {
            None => Accum { grads: g, nll_sum: s, targets: batch.targets(), micro_batches: 1, params: ids },
            Some(a) => {
                if a.grads.len() != g.len() || a.grads.iter().zip(&g).any(|(x, y)| x.shape() != y.shape() || x.device() != y.device()) {
                    return Err(Error::InvalidArgument("the adapter changed during accumulation".into()));
                }
                let grads = a.grads.iter().zip(&g).map(|(x, y)| x.try_binary(y, BinaryOp::Add)).collect::<Result<Vec<_>>>()?;
                Accum { grads, nll_sum: a.nll_sum.try_binary(&s, BinaryOp::Add)?, targets: a.targets + batch.targets(), micro_batches: a.micro_batches + 1, params: a.params.clone() }
            }
        };
        let mut all: Vec<&Array> = next.grads.iter().collect();
        all.push(&next.nll_sum);
        crate::eval(&all)?;
        self.accum = Some(next);
        Ok(())
    }

    /// (micro-batches, targets) accumulated and not yet applied.
    pub fn pending(&self) -> (usize, usize) {
        self.accum.as_ref().map_or((0, 0), |a| (a.micro_batches, a.targets))
    }

    /// Drop the pending accumulation.
    pub fn discard(&mut self) {
        self.accum = None;
    }

    /// Finish an accumulation over n targets: with `c = div(1, f32(n))`, `g = acc * c` and
    /// `loss = S * c` (the scale applied once), the norm of `g`, one AdamW step on `g`. On
    /// success the accumulation is cleared; on error the optimizer and adapter are unchanged
    /// and the accumulation stays pending (retry, or [`LoraTrainer::discard`]).
    pub fn apply(&mut self, model: &mut LlamaModel) -> Result<StepStats> {
        let t = trainable(model)?;
        if self.accum.as_ref().is_some_and(|a| a.params != leaf_ids(&t)) {
            return Err(Error::InvalidArgument("the adapter's weights changed during accumulation (accumulate all micro-batches, then apply)".into()));
        }
        let (grads, l, targets) = self.accumulated()?;
        let stats = self.update(model, &t, &l, &grads, targets)?;
        self.accum = None;
        Ok(stats)
    }

    /// The pending accumulation's final gradients `acc * c` and loss `S * c` (lazy graphs, in
    /// parameter order) with `c = div(1, f32(n))`, and n: exactly what [`LoraTrainer::apply`]
    /// steps with. `Err` if nothing is pending.
    pub fn accumulated(&self) -> Result<(Vec<Array>, Array, usize)> {
        let a = self.accum.as_ref().ok_or_else(|| Error::InvalidArgument("nothing accumulated".into()))?;
        let dev = a.nll_sum.device();
        let c = Array::scalar(1.0, dev)?.try_binary(&Array::scalar(a.targets as f32, dev)?, BinaryOp::Div)?;
        let grads = a.grads.iter().map(|g| g.try_binary(&c, BinaryOp::Mul)).collect::<Result<Vec<_>>>()?;
        Ok((grads, a.nll_sum.try_binary(&c, BinaryOp::Mul)?, a.targets))
    }

    /// One update over several micro-batches: [`LoraTrainer::accumulate`] each in order, then
    /// [`LoraTrainer::apply`]. On any error the accumulation is discarded and the optimizer
    /// and adapter are unchanged.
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
