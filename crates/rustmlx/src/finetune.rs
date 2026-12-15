//! Full-parameter dense fine-tuning with f32 master weights and Hugging Face safetensors
//! checkpoint export (docs/FP_CONTRACT_FULL_FINETUNE.md).

use crate::grad::value_and_grad;
use crate::lora::{Batch, StepStats, batch_loss, batch_nll_sum, loss};
use crate::nn::LlamaModel;
use crate::optim::AdamW;
use crate::{Array, AttnImpl, BinaryOp, Dtype, Error, Result};

mod export;
mod slots;

pub use export::{DEFAULT_SHARD_BYTES, save_checkpoint, save_safetensors, save_safetensors_sharded};
pub(crate) use export::{precheck_merged_export, save_checkpoint_merged, save_safetensors_merged};
use slots::{PreparedSlot, Slot, collect_slots};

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
        model_weight_bytes = model_weight_bytes.saturating_add(bytes(slot.raw(model)?));
    }
    let mut param_elements = 0usize;
    let mut trainable_weight_bytes = 0u64;
    for slot in &collect_slots(model, freeze_embed)? {
        let w = slot.raw(model)?;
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

#[derive(Clone)]
struct TrainedParam {
    slot: Slot,
    master: Array,
    target_dtype: Dtype,
    installed_raw: Array,
    installed_leaves: Vec<Array>,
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
        if model.is_f32_residual() {
            return Err(Error::Unsupported("full fine-tuning is not supported on --f32-residual models (inference-only)".into()));
        }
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
            let raw = slot.raw(model)?;
            let master = raw.try_astype(Dtype::F32)?.try_contiguous()?;
            let installed_leaves = slot.leaves(model)?;
            params.push(TrainedParam { slot, master, target_dtype: raw.dtype(), installed_raw: raw.clone(), installed_leaves });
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

    /// Current AdamW learning rate.
    pub fn lr(&self) -> f32 {
        self.opt.lr
    }

    /// Set the AdamW learning rate for subsequent optimiser updates (e.g. from [`crate::optim::LrSchedule`]).
    pub fn set_lr(&mut self, lr: f32) {
        self.opt.lr = lr;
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

    /// Verify `model` matches the trainer's installed storage and forward weights and return the
    /// flat differentiation leaves passed to [`value_and_grad`].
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
        if model.exec_mode != crate::ExecMode::Exact || model.matmul_impl != crate::MatmulImpl::Exact {
            return Err(Error::Unsupported("full fine-tuning requires ExecMode::Exact and MatmulImpl::Exact (T2)".into()));
        }
        let mut leaves = Vec::with_capacity(self.params.len());
        for p in &self.params {
            let raw = p.slot.raw(model)?;
            if raw.shape() != p.master.shape() || raw.dtype() != p.target_dtype || raw.device() != p.master.device() {
                return Err(Error::InvalidArgument("model weights do not match FullTrainer".into()));
            }
            if raw.ptr_id() != p.installed_raw.ptr_id() {
                return Err(Error::InvalidArgument("model weights changed externally since FullTrainer was created or last stepped".into()));
            }
            let cur_leaves = p.slot.leaves(model)?;
            if cur_leaves.len() != p.installed_leaves.len()
                || cur_leaves.iter().zip(&p.installed_leaves).any(|(a, b)| a.ptr_id() != b.ptr_id())
            {
                return Err(Error::InvalidArgument("model weights changed externally since FullTrainer was created or last stepped".into()));
            }
            leaves.extend(cur_leaves);
        }
        Ok(leaves)
    }

    fn map_master_grads(&self, model: &LlamaModel, raw_grads: &[Array]) -> Result<Vec<Array>> {
        let mut out = Vec::with_capacity(self.params.len());
        let mut off = 0usize;
        for p in &self.params {
            let n = p.installed_leaves.len();
            let slice = raw_grads.get(off..off + n).ok_or_else(|| Error::Internal("leaf grad count mismatch".into()))?;
            out.push(p.slot.master_grad(model, p.target_dtype, slice)?);
            off += n;
        }
        if off != raw_grads.len() {
            return Err(Error::Internal("unconsumed leaf grads".into()));
        }
        Ok(out)
    }

    fn update(&mut self, model: &mut LlamaModel, loss: &Array, grads: &[Array], targets: usize) -> Result<StepStats> {
        let norm = crate::optim::grad_norm(grads)?;
        let masters: Vec<Array> = self.params.iter().map(|p| p.master.clone()).collect();
        let mut opt = self.opt.clone();
        let new_masters = opt.step(&masters, grads)?;
        let prepared: Vec<PreparedSlot> = new_masters
            .iter()
            .zip(&self.params)
            .map(|(m, p)| p.slot.prepare_install(model, m, p.target_dtype))
            .collect::<Result<_>>()?;
        let mut all: Vec<&Array> = new_masters.iter().collect();
        for pr in &prepared {
            all.push(&pr.raw);
            all.extend(&pr.derived);
        }
        all.extend([loss, &norm]);
        all.extend(opt.state());
        crate::eval(&all)?;
        let stats = StepStats { loss: scalar_value(loss)?, grad_norm: scalar_value(&norm)?, targets };
        // Re-verify all slots before mutating model; resolve every slot target up front so the
        // subsequent commit cannot fail mid-loop.
        self.check_and_leaves(model)?;
        for p in &self.params {
            let _ = p.slot.raw(model)?;
        }
        let updates: Vec<(Slot, Array, PreparedSlot)> = self.params.iter().zip(new_masters).zip(prepared).map(|((p, m), pr)| (p.slot, m, pr)).collect();
        for (p, (slot, m, pr)) in self.params.iter_mut().zip(updates) {
            let (raw_handle, leaf_handles) = slot.commit_install(model, pr)?;
            p.master = m;
            p.installed_raw = raw_handle;
            p.installed_leaves = leaf_handles;
        }
        self.opt = opt;
        Ok(stats)
    }

    /// One full fine-tuning step on `tokens` with target `mask`.
    pub fn step(&mut self, model: &mut LlamaModel, tokens: &[u32], mask: &[bool]) -> Result<StepStats> {
        self.no_pending()?;
        let leaves = self.check_and_leaves(model)?;
        let (l, raw_grads) = value_and_grad(|_| loss(model, tokens, mask), &leaves)?;
        let grads = self.map_master_grads(model, &raw_grads)?;
        let n = mask.iter().skip(1).filter(|&&b| b).count();
        self.update(model, &l, &grads, n)
    }

    /// One full fine-tuning step on a right-padded [`Batch`].
    pub fn step_batch(&mut self, model: &mut LlamaModel, batch: &Batch) -> Result<StepStats> {
        self.no_pending()?;
        let leaves = self.check_and_leaves(model)?;
        let (l, raw_grads) = value_and_grad(|_| batch_loss(model, batch), &leaves)?;
        let grads = self.map_master_grads(model, &raw_grads)?;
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
        let (s, raw_g) = value_and_grad(|_| batch_nll_sum(model, batch), &leaves)?;
        let g = self.map_master_grads(model, &raw_g)?;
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
