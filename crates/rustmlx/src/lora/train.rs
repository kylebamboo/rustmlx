//! Training: the loss over masked next-token targets, padded batches, gradient accumulation and
//! the AdamW trainer over the adapters (docs/FP_CONTRACT.md "LoRA").

use crate::grad::value_and_grad;
use crate::nn::LlamaModel;
use crate::optim::AdamW;
use crate::{Array, BinaryOp, Dtype, Error, Result};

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
    let v = model.config.vocab_size;
    if let Some(&bad) = ids.iter().find(|&&id| id as usize >= v) {
        return Err(Error::InvalidArgument(format!("target token id {bad} >= vocabulary size {v}")));
    }
    let x = model.hidden_states(&tokens[..t - 1])?;
    let x = x.try_take_rows(&Array::from_indices(&rows, &[n], dev)?)?;
    let logits = model.logits_from_hidden(&x)?.try_astype(Dtype::F32)?;
    let lp = logits.try_log_softmax(-1)?.try_take_along_last(&Array::from_indices(&ids, &[n], dev)?)?;
    let nll = lp.try_neg()?;
    nll.try_sum(-1)?.try_binary(&Array::scalar(n as f32, dev)?, BinaryOp::Div)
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
    let v = model.config.vocab_size;
    if let Some(&(_, bad)) = tr.iter().find(|&&(_, id)| id as usize >= v) {
        return Err(Error::InvalidArgument(format!("target token id {bad} >= vocabulary size {v}")));
    }
    let to_u32 = |v: usize| u32::try_from(v).map_err(|_| Error::Unsupported("batch beyond 2^32 rows".into()));
    let rows: Vec<u32> = tr.iter().map(|&(r, _)| to_u32(r)).collect::<Result<_>>()?;
    let ids: Vec<u32> = tr.iter().map(|&(_, id)| id).collect();
    let b = batch.len();
    let x = model.hidden_states_batch(&batch.input_ids(), b)?.try_reshape(&[b * w, model.config.hidden_size])?;
    let x = x.try_take_rows(&Array::from_indices(&rows, &[n], dev)?)?;
    let logits = model.logits_from_hidden(&x)?.try_astype(Dtype::F32)?;
    let lp = logits.try_log_softmax(-1)?.try_take_along_last(&Array::from_indices(&ids, &[n], dev)?)?;
    lp.try_neg()?.try_sum(-1)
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
    /// Identities of the adapter parameters the gradients were taken at: every micro-batch
    /// of one accumulation must use the same weights (checked in `accumulate` and `apply`).
    params: Vec<usize>,
}

fn param_ids(params: &[Array]) -> Vec<usize> {
    params.iter().map(|p| p.ptr_id() as usize).collect()
}

/// AdamW over the adapter parameters only, with one sequence ([`LoraTrainer::step`]), one
/// padded batch ([`LoraTrainer::step_batch`]) or several accumulated micro-batches
/// ([`LoraTrainer::accumulate`] then [`LoraTrainer::apply`], or [`LoraTrainer::step_accum`])
/// per update. All state lives in the trainer.
pub struct LoraTrainer {
    pub opt: AdamW,
    accum: Option<Accum>,
}

fn adapter_params(model: &LlamaModel) -> Result<Vec<Array>> {
    Ok(model.adapter.as_ref().ok_or_else(|| Error::InvalidArgument("the model has no adapter to train".into()))?.params())
}

fn scalar_value(a: &Array) -> Result<f32> {
    a.to_vec()?.first().copied().ok_or_else(|| Error::Internal("empty scalar".into()))
}

impl LoraTrainer {
    /// AdamW state for `model`'s adapter (which must be attached).
    pub fn new(model: &LlamaModel, lr: f32, weight_decay: f32) -> Result<LoraTrainer> {
        Ok(LoraTrainer { opt: AdamW::new(&adapter_params(model)?, lr, weight_decay)?, accum: None })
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
    /// adapter parameters are replaced. (A gradient clip would go between the norm and the
    /// AdamW step, on these final gradients.)
    fn update(&mut self, model: &mut LlamaModel, params: &[Array], loss: &Array, grads: &[Array], targets: usize) -> Result<StepStats> {
        let norm = crate::optim::grad_norm(grads)?;
        let mut opt = self.opt.clone();
        let new = opt.step(params, grads)?;
        let mut all: Vec<&Array> = new.iter().collect();
        all.extend([loss, &norm]);
        all.extend(opt.state());
        crate::eval(&all)?;
        let stats = StepStats { loss: scalar_value(loss)?, grad_norm: scalar_value(&norm)?, targets };
        let ad = model.adapter.as_mut().ok_or_else(|| Error::InvalidArgument("the model has no adapter to train".into()))?;
        ad.set_params(new)?;
        self.opt = opt;
        Ok(stats)
    }

    /// One step on `tokens` with target `mask`: forward without a KV cache, the loss, the
    /// adapter gradients and their norm, an AdamW update; all evaluated together (fused,
    /// plan-cached `eval`). Replaces the model's adapter parameters.
    pub fn step(&mut self, model: &mut LlamaModel, tokens: &[u32], mask: &[bool]) -> Result<StepStats> {
        self.no_pending()?;
        let params = adapter_params(model)?;
        let (l, grads) = value_and_grad(|_| loss(model, tokens, mask), &params)?;
        let n = mask.iter().skip(1).filter(|&&b| b).count();
        self.update(model, &params, &l, &grads, n)
    }

    /// One step on a padded batch: the gradient of [`batch_loss`] (the mean over all of the
    /// batch's targets), its norm and one AdamW update, evaluated together. A batch of one
    /// sequence gives exactly [`LoraTrainer::step`]'s losses, norms and parameters.
    pub fn step_batch(&mut self, model: &mut LlamaModel, batch: &Batch) -> Result<StepStats> {
        self.no_pending()?;
        let params = adapter_params(model)?;
        let (l, grads) = value_and_grad(|_| batch_loss(model, batch), &params)?;
        self.update(model, &params, &l, &grads, batch.targets())
    }

    /// Add one micro-batch to the pending accumulation: the gradient of its NLL sum (no
    /// division) is added to the running sum, in call order, and evaluated now (only the
    /// running sum stays in memory). The model is not changed. On error nothing is added.
    pub fn accumulate(&mut self, model: &LlamaModel, batch: &Batch) -> Result<()> {
        let params = adapter_params(model)?;
        let (s, g) = value_and_grad(|_| batch_nll_sum(model, batch), &params)?;
        let next = match &self.accum {
            None => Accum { grads: g, nll_sum: s, targets: batch.targets(), micro_batches: 1, params: param_ids(&params) },
            Some(a) => {
                if a.params != param_ids(&params) {
                    return Err(Error::InvalidArgument("the adapter's weights changed during accumulation (accumulate all micro-batches, then apply)".into()));
                }
                let targets = a.targets + batch.targets();
                if targets >= 1 << 24 {
                    return Err(Error::Unsupported("more than 2^24 accumulated target tokens".into()));
                }
                if a.grads.len() != g.len() || a.grads.iter().zip(&g).any(|(x, y)| x.shape() != y.shape() || x.device() != y.device()) {
                    return Err(Error::InvalidArgument("the adapter changed during accumulation".into()));
                }
                let grads = a.grads.iter().zip(&g).map(|(x, y)| x.try_binary(y, BinaryOp::Add)).collect::<Result<Vec<_>>>()?;
                Accum { grads, nll_sum: a.nll_sum.try_binary(&s, BinaryOp::Add)?, targets, micro_batches: a.micro_batches + 1, params: a.params.clone() }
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
        let params = adapter_params(model)?;
        if self.accum.as_ref().is_some_and(|a| a.params != param_ids(&params)) {
            return Err(Error::InvalidArgument("the adapter's weights changed during accumulation (accumulate all micro-batches, then apply)".into()));
        }
        let (grads, l, targets) = self.accumulated()?;
        let stats = self.update(model, &params, &l, &grads, targets)?;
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
