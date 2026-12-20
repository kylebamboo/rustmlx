//! `DpoTrainer`: deterministic AdamW (with optional LoRA+) over LoRA / QLoRA / DoRA / QDoRA / IA³
//! adapters for DPO, SimPO, and ORPO preference optimization (`docs/FP_CONTRACT_DPO.md`).

use super::loss::{preference_loss_terms, ref_pair_nll_sums};
use super::{DpoConfig, DpoStepStats, PreferenceBatch, PreferenceLossKind, PreferencePair};
use crate::grad::value_and_grad;
use crate::lora::{Trainable, leaf_ids, scalar_value, trainable, widen_saved_grads};
use crate::nn::LlamaModel;
use crate::optim::AdamW;
use crate::{Array, BinaryOp, Dtype, Error, Result};
use std::cell::RefCell;

struct RewardStats {
    rw_mean: f32,
    rl_mean: f32,
    reward_acc: f32,
    pairs: usize,
}

#[derive(Clone)]
struct DpoAccum {
    grads: Vec<Array>,
    loss_sum: Array,
    rw_sum: f64,
    rl_sum: f64,
    wins: usize,
    pairs: usize,
    micro_batches: usize,
    params: crate::array::NodeIds,
}

/// AdamW preference trainer supporting single-pair (`step_pair`), batched (`step_batch`), and
/// gradient-accumulated (`accumulate` + `apply`, or `step_accum`) updates across DPO, SimPO, and ORPO.
pub struct DpoTrainer {
    pub opt: AdamW,
    pub config: DpoConfig,
    loraplus_lr_ratio: f32,
    accum: Option<DpoAccum>,
    dropout_step: u32,
}

impl DpoTrainer {
    /// Create a preference trainer for `model`'s installed adapter (`model.adapter`).
    pub fn new(model: &LlamaModel, config: DpoConfig, lr: f32, weight_decay: f32) -> Result<Self> {
        config.validate()?;
        let t = trainable(model)?;
        Ok(DpoTrainer {
            opt: AdamW::new(&t.masters, lr, weight_decay)?,
            config,
            loraplus_lr_ratio: 1.0,
            accum: None,
            dropout_step: 0,
        })
    }

    pub fn lr(&self) -> f32 {
        self.opt.lr
    }

    pub fn set_lr(&mut self, lr: f32) {
        self.opt.lr = lr;
    }

    pub fn loraplus_lr_ratio(&self) -> f32 {
        self.loraplus_lr_ratio
    }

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

    pub fn with_loraplus(mut self, model: &LlamaModel, ratio: f32) -> Result<Self> {
        self.set_loraplus_lr_ratio(model, ratio)?;
        Ok(self)
    }

    fn no_pending(&self) -> Result<()> {
        match &self.accum {
            Some(a) => Err(Error::InvalidArgument(format!(
                "{} accumulated preference micro-batches are pending: apply or discard them first",
                a.micro_batches
            ))),
            None => Ok(()),
        }
    }

    pub fn discard(&mut self) {
        self.accum = None;
    }

    fn update(
        &mut self,
        model: &mut LlamaModel,
        t: &Trainable,
        loss: &Array,
        grads: &[Array],
        rs: RewardStats,
    ) -> Result<DpoStepStats> {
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
        let stats = DpoStepStats {
            loss: scalar_value(loss)?,
            grad_norm: scalar_value(&norm)?,
            chosen_reward: rs.rw_mean,
            rejected_reward: rs.rl_mean,
            margin: rs.rw_mean - rs.rl_mean,
            reward_acc: rs.reward_acc,
            pairs: rs.pairs,
        };
        let mut ad = model.adapter.take().ok_or_else(|| Error::InvalidArgument("the model has no adapter to train".into()))?;
        let res = ad.apply_updated_params(new_lora, new_saved_masters, new_model_ws, model);
        model.adapter = Some(ad);
        res?;
        self.opt = opt;
        self.dropout_step = next_step;
        Ok(stats)
    }

    fn eval_batch_grad(
        &self,
        model: &mut LlamaModel,
        batch: &PreferenceBatch,
        t: &Trainable,
        mb_idx: u32,
    ) -> Result<(Array, Vec<Array>, Array, Array)> {
        self.config.validate()?;
        let refs = if self.config.kind == PreferenceLossKind::Dpo {
            Some(ref_pair_nll_sums(model, batch)?)
        } else {
            None
        };
        let rewards_slot: RefCell<Option<(Array, Array)>> = RefCell::new(None);
        let cfg = self.config;
        let step = self.dropout_step;
        let (loss_sum, grads) = value_and_grad(
            |_| {
                let ref_pair = refs.as_ref().map(|(w, l)| (w, l));
                let (lsum, rw, rl) = preference_loss_terms(model, batch, &cfg, ref_pair, Some((step, mb_idx)))?;
                *rewards_slot.borrow_mut() = Some((rw, rl));
                Ok(lsum)
            },
            &t.leaves,
        )?;
        let grads = widen_saved_grads(grads, t.n_lora)?;
        let (rw, rl) = rewards_slot
            .into_inner()
            .ok_or_else(|| Error::Internal("preference_loss_terms did not record rewards".into()))?;
        Ok((loss_sum, grads, rw, rl))
    }

    /// One optimizer update on a single [`PreferencePair`].
    pub fn step_pair(&mut self, model: &mut LlamaModel, pair: PreferencePair) -> Result<DpoStepStats> {
        self.step_batch(model, &PreferenceBatch::single(pair)?)
    }

    /// One optimizer update on `batch`.
    pub fn step_batch(&mut self, model: &mut LlamaModel, batch: &PreferenceBatch) -> Result<DpoStepStats> {
        self.no_pending()?;
        let t = trainable(model)?;
        let (loss_sum, grads, rw, rl) = self.eval_batch_grad(model, batch, &t, 0)?;
        crate::eval(&[&rw, &rl])?;
        let (rw_v, rl_v) = (rw.to_vec()?, rl.to_vec()?);
        let b = batch.len();
        let inv = Array::scalar(reference::ops::div(1.0, b as f32), model.device)?;
        let loss = loss_sum.try_binary(&inv, BinaryOp::Mul)?;
        let scaled_grads: Vec<Array> = grads.iter().map(|g| g.try_binary(&inv, BinaryOp::Mul)).collect::<Result<_>>()?;
        let rw_mean = (rw_v.iter().map(|&x| f64::from(x)).sum::<f64>() / b as f64) as f32;
        let rl_mean = (rl_v.iter().map(|&x| f64::from(x)).sum::<f64>() / b as f64) as f32;
        let wins = rw_v.iter().zip(&rl_v).filter(|(w, l)| **w > **l).count();
        let rs = RewardStats { rw_mean, rl_mean, reward_acc: wins as f32 / b as f32, pairs: b };
        self.update(model, &t, &loss, &scaled_grads, rs)
    }

    /// Accumulate one preference micro-batch (`docs/FP_CONTRACT_DPO.md` §3).
    pub fn accumulate(&mut self, model: &mut LlamaModel, batch: &PreferenceBatch) -> Result<()> {
        let t = trainable(model)?;
        let ids = leaf_ids(&t);
        if let Some(a) = &self.accum
            && a.params != ids
        {
            return Err(Error::InvalidArgument(
                "adapter parameters changed during preference gradient accumulation".into(),
            ));
        }
        let new_pairs = self
            .accum
            .as_ref()
            .map_or(Some(batch.len()), |a| a.pairs.checked_add(batch.len()))
            .filter(|&p| p < (1 << 24))
            .ok_or_else(|| Error::Unsupported("more than 2^24 preference pairs".into()))?;
        let mb_idx = self.accum.as_ref().map_or(0, |a| a.micro_batches);
        let mb_u32 = u32::try_from(mb_idx).map_err(|_| Error::Unsupported("more than 2^32 micro-batches".into()))?;
        let (loss_sum, grads, rw, rl) = self.eval_batch_grad(model, batch, &t, mb_u32)?;
        let next = match &self.accum {
            None => DpoAccum {
                grads,
                loss_sum,
                rw_sum: 0.0,
                rl_sum: 0.0,
                wins: 0,
                pairs: new_pairs,
                micro_batches: 1,
                params: ids,
            },
            Some(a) => DpoAccum {
                grads: a.grads.iter().zip(&grads).map(|(x, y)| x.try_binary(y, BinaryOp::Add)).collect::<Result<_>>()?,
                loss_sum: a.loss_sum.try_binary(&loss_sum, BinaryOp::Add)?,
                rw_sum: a.rw_sum,
                rl_sum: a.rl_sum,
                wins: a.wins,
                pairs: new_pairs,
                micro_batches: a.micro_batches + 1,
                params: a.params.clone(),
            },
        };
        let mut to_eval: Vec<&Array> = next.grads.iter().collect();
        to_eval.extend([&next.loss_sum, &rw, &rl]);
        crate::eval(&to_eval)?;
        let (rw_v, rl_v) = (rw.to_vec()?, rl.to_vec()?);
        let mut next = next;
        next.rw_sum += rw_v.iter().map(|&x| f64::from(x)).sum::<f64>();
        next.rl_sum += rl_v.iter().map(|&x| f64::from(x)).sum::<f64>();
        next.wins += rw_v.iter().zip(&rl_v).filter(|(w, l)| **w > **l).count();
        self.accum = Some(next);
        Ok(())
    }

    /// Apply accumulated preference micro-batches as one AdamW update.
    pub fn apply(&mut self, model: &mut LlamaModel) -> Result<DpoStepStats> {
        let Some(a) = self.accum.as_ref() else {
            return Err(Error::InvalidArgument("no accumulated preference micro-batches to apply".into()));
        };
        let t = trainable(model)?;
        if a.params != leaf_ids(&t) {
            return Err(Error::InvalidArgument(
                "adapter parameters changed since preference gradients were accumulated".into(),
            ));
        }
        let pairs = a.pairs;
        let inv = Array::scalar(reference::ops::div(1.0, pairs as f32), model.device)?;
        let loss = a.loss_sum.try_binary(&inv, BinaryOp::Mul)?;
        let grads: Vec<Array> = a.grads.iter().map(|g| g.try_binary(&inv, BinaryOp::Mul)).collect::<Result<_>>()?;
        let rw_mean = (a.rw_sum / pairs as f64) as f32;
        let rl_mean = (a.rl_sum / pairs as f64) as f32;
        let reward_acc = a.wins as f32 / pairs as f32;
        let rs = RewardStats { rw_mean, rl_mean, reward_acc, pairs };
        let stats = self.update(model, &t, &loss, &grads, rs)?;
        self.accum = None;
        Ok(stats)
    }

    /// Accumulate `batches` in order and apply one AdamW update (discarding partial state on error).
    pub fn step_accum(&mut self, model: &mut LlamaModel, batches: &[PreferenceBatch]) -> Result<DpoStepStats> {
        self.no_pending()?;
        if batches.is_empty() {
            return Err(Error::InvalidArgument("step_accum of no preference micro-batches".into()));
        }
        let res = (|| {
            for b in batches {
                self.accumulate(model, b)?;
            }
            self.apply(model)
        })();
        if res.is_err() {
            self.accum = None;
        }
        res
    }
}
