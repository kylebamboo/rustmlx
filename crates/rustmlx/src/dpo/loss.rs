//! Overflow-safe `log_sigmoid_f32`, cancellation-free `log1mexp_neg_f32`, single-model
//! `DetachedRefGuard` reference NLL evaluation, and DPO / SimPO / ORPO batch losses
//! (`docs/FP_CONTRACT_DPO.md` §1–§3).

use super::{DpoConfig, PreferenceBatch, PreferenceLossKind};
use crate::lora::{Batch, LoraAdapter, SuspendedRef, target_nlls};
use crate::nn::LlamaModel;
use crate::{Array, BinaryOp, CompareOp, Dtype, Error, Result};

/// Exact overflow-safe `log(1 / (1 + exp(-z)))` on `F32` arrays (`docs/FP_CONTRACT_DPO.md` §2.1):
/// uses one `CompareOp::Lt(z, 0.0)` mask for both `a = -|z| <= 0` and `m = min(z, 0)`, so `exp`
/// never overflows and the VJP at `z = ±0.0` is `0.5_f32` bit-for-bit.
pub fn log_sigmoid_f32(z: &Array) -> Result<Array> {
    if z.dtype() != Dtype::F32 {
        return Err(Error::InvalidArgument(format!("log_sigmoid_f32 expects F32, got {:?}", z.dtype())));
    }
    let dev = z.device();
    let zero = Array::scalar(0.0, dev)?;
    let one = Array::scalar(1.0, dev)?;
    let neg = z.try_compare(&zero, CompareOp::Lt)?;
    let a = Array::try_where(&neg, z, &z.try_neg()?)?;
    let m = Array::try_where(&neg, z, &zero)?;
    let soft = one.try_binary(&a.try_exp()?, BinaryOp::Add)?.try_log()?;
    m.try_binary(&soft, BinaryOp::Sub)
}

/// Accurate `log(1 - exp(-a))` for `a >= 0` (`F32`, `docs/FP_CONTRACT_DPO.md` §2.2):
/// uses 3-term series `log(a) - a/2 + a^2/24` for `a < 1e-2` (`< 10^-4` ULP truncation error,
/// avoiding `exp(-a) == 1.0 -> log(0) = -inf`) and `log(1 - exp(-a))` for `a >= 1e-2`.
pub fn log1mexp_neg_f32(a: &Array) -> Result<Array> {
    if a.dtype() != Dtype::F32 {
        return Err(Error::InvalidArgument(format!("log1mexp_neg_f32 expects F32, got {:?}", a.dtype())));
    }
    let dev = a.device();
    let s = |v: f32| Array::scalar(v, dev);
    let ac = a.try_maximum(&s(1e-30)?)?;
    let small = ac.try_compare(&s(1e-2)?, CompareOp::Lt)?;
    let a2 = ac.try_binary(&ac, BinaryOp::Mul)?;
    let approx = ac
        .try_log()?
        .try_binary(&ac.try_binary(&s(0.5)?, BinaryOp::Mul)?, BinaryOp::Sub)?
        .try_binary(&a2.try_binary(&s(1.0 / 24.0)?, BinaryOp::Mul)?, BinaryOp::Add)?;
    let a_hi = Array::try_where(&small, &s(1e-2)?, &ac)?;
    let exact = s(1.0)?.try_binary(&a_hi.try_neg()?.try_exp()?, BinaryOp::Sub)?.try_log()?;
    Array::try_where(&small, &approx, &exact)
}

/// RAII guard suspending `model.adapter` and any installed `modules_to_save` weights for a
/// zero-extra-RAM `no_grad` reference forward pass (`docs/FP_CONTRACT_DPO.md` §1).
struct DetachedRefGuard<'a> {
    model: &'a mut LlamaModel,
    state: Option<SuspendedRef>,
}

impl<'a> DetachedRefGuard<'a> {
    fn enter(model: &'a mut LlamaModel) -> Result<Self> {
        let state = LoraAdapter::suspend_for_ref(model)?;
        Ok(DetachedRefGuard { model, state })
    }
}

impl Drop for DetachedRefGuard<'_> {
    fn drop(&mut self) {
        let st = self.state.take();
        LoraAdapter::resume_from_ref(self.model, st);
    }
}

fn gather_batch_hidden(model: &LlamaModel, batch: &Batch) -> Result<(Array, Vec<u32>)> {
    let w = batch.width();
    if w == 0 {
        return Err(Error::InvalidArgument("preference batch has no token to predict from".into()));
    }
    let tr = batch.target_rows();
    let n = tr.len();
    let v = model.head_post().vocab_slice.unwrap_or(model.config.vocab_size);
    if let Some(&(_, bad)) = tr.iter().find(|&&(_, id)| id as usize >= v) {
        return Err(Error::InvalidArgument(format!("target token id {bad} >= vocabulary size {v}")));
    }
    let to_u32 = |val: usize| u32::try_from(val).map_err(|_| Error::Unsupported("batch beyond 2^32 rows".into()));
    let rows: Vec<u32> = tr.iter().map(|&(r, _)| to_u32(r)).collect::<Result<_>>()?;
    let ids: Vec<u32> = tr.iter().map(|&(_, id)| id).collect();
    let b = batch.len();
    let x = model.hidden_states_batch(&batch.input_ids(), b)?.try_reshape(&[b * w, model.config.hidden_size])?;
    let x_tgt = x.try_take_rows(&Array::from_indices(&rows, &[n], model.device)?)?;
    Ok((x_tgt, ids))
}

fn sum_segments(nlls: &Array, start: usize, counts: &[usize]) -> Result<Array> {
    let mut parts = Vec::with_capacity(counts.len());
    let mut off = start;
    for &c in counts {
        parts.push(nlls.try_slice(0, off, off + c)?.try_sum(-1)?.try_reshape(&[1])?);
        off += c;
    }
    if parts.len() == 1 {
        Ok(parts.swap_remove(0))
    } else {
        let refs: Vec<&Array> = parts.iter().collect();
        Array::try_concatenate(&refs, 0)
    }
}

/// Compute per-example completion NLL sums `(nll_w, nll_l)` (`F32 [B]` each) in a single
/// checkpointed vocabulary `target_nlls` pass (`docs/FP_CONTRACT_DPO.md` §3).
pub(crate) fn pair_nll_sums(
    model: &LlamaModel,
    batch: &PreferenceBatch,
    dropout_ctx: Option<(u32, u32)>,
) -> Result<(Array, Array)> {
    let (x_w, mut ids_all) = {
        let _g = match (model.adapter.as_ref(), dropout_ctx) {
            (Some(ad), Some((step, mb))) => Some(ad.dropout_guard(step, mb.saturating_mul(2))?),
            _ => None,
        };
        gather_batch_hidden(model, &batch.chosen)?
    };
    let (x_l, ids_l) = {
        let _g = match (model.adapter.as_ref(), dropout_ctx) {
            (Some(ad), Some((step, mb))) => Some(ad.dropout_guard(step, mb.saturating_mul(2).saturating_add(1))?),
            _ => None,
        };
        gather_batch_hidden(model, &batch.rejected)?
    };
    let mw = ids_all.len();
    ids_all.extend_from_slice(&ids_l);
    let x_all = Array::try_concatenate(&[&x_w, &x_l], 0)?;
    let nlls = target_nlls(model, &x_all, &ids_all)?;
    let nll_w = sum_segments(&nlls, 0, &batch.chosen_counts)?;
    let nll_l = sum_segments(&nlls, mw, &batch.rejected_counts)?;
    Ok((nll_w, nll_l))
}

/// Evaluate frozen reference NLL sums `(ref_nll_w, ref_nll_l)` (`F32 [B]` each) using
/// [`DetachedRefGuard`] (`no_grad`, zero duplicate weights, dropout off).
pub fn ref_pair_nll_sums(model: &mut LlamaModel, batch: &PreferenceBatch) -> Result<(Array, Array)> {
    let guard = DetachedRefGuard::enter(model)?;
    let (rw, rl) = pair_nll_sums(guard.model, batch, None)?;
    crate::eval(&[&rw, &rl])?;
    drop(guard);
    Ok((rw, rl))
}

fn smoothed_bce(u: &Array, eps: f32) -> Result<Array> {
    if eps == 0.0 {
        return log_sigmoid_f32(u)?.try_neg();
    }
    let dev = u.device();
    let pos = log_sigmoid_f32(u)?.try_binary(&Array::scalar(1.0 - eps, dev)?, BinaryOp::Mul)?;
    let neg = log_sigmoid_f32(&u.try_neg()?)?.try_binary(&Array::scalar(eps, dev)?, BinaryOp::Mul)?;
    pos.try_binary(&neg, BinaryOp::Add)?.try_neg()
}

/// Returns `(pair_loss_sum, chosen_rewards, rejected_rewards)` (`F32 []`, `F32 [B]`, `F32 [B]`).
pub(crate) fn preference_loss_terms(
    model: &LlamaModel,
    batch: &PreferenceBatch,
    cfg: &DpoConfig,
    ref_nlls: Option<(&Array, &Array)>,
    dropout_ctx: Option<(u32, u32)>,
) -> Result<(Array, Array, Array)> {
    cfg.validate()?;
    let dev = model.device;
    let b = batch.len();
    let (nll_w, nll_l) = pair_nll_sums(model, batch, dropout_ctx)?;
    let s = |v: f32| Array::scalar(v, dev);

    let (ell, r_w, r_l) = match cfg.kind {
        PreferenceLossKind::Dpo => {
            let (rw_ref, rl_ref) = ref_nlls.ok_or_else(|| Error::InvalidArgument("DPO loss requires reference NLL sums".into()))?;
            let dw = rw_ref.try_binary(&nll_w, BinaryOp::Sub)?;
            let dl = rl_ref.try_binary(&nll_l, BinaryOp::Sub)?;
            let beta = s(cfg.beta)?;
            let rw = dw.try_binary(&beta, BinaryOp::Mul)?;
            let rl = dl.try_binary(&beta, BinaryOp::Mul)?;
            let u = beta.try_binary(&dw.try_binary(&dl, BinaryOp::Sub)?, BinaryOp::Mul)?;
            (smoothed_bce(&u, cfg.label_smoothing)?, rw, rl)
        }
        PreferenceLossKind::Simpo => {
            let cw: Vec<f32> = batch.chosen_counts.iter().map(|&c| c as f32).collect();
            let cl: Vec<f32> = batch.rejected_counts.iter().map(|&c| c as f32).collect();
            let sw = nll_w.try_binary(&Array::from_slice(&cw, &[b], dev)?, BinaryOp::Div)?.try_neg()?;
            let sl = nll_l.try_binary(&Array::from_slice(&cl, &[b], dev)?, BinaryOp::Div)?.try_neg()?;
            let beta = s(cfg.beta)?;
            let rw = sw.try_binary(&beta, BinaryOp::Mul)?;
            let rl = sl.try_binary(&beta, BinaryOp::Mul)?;
            let u = beta.try_binary(&sw.try_binary(&sl, BinaryOp::Sub)?, BinaryOp::Mul)?.try_binary(&s(cfg.gamma)?, BinaryOp::Sub)?;
            (smoothed_bce(&u, cfg.label_smoothing)?, rw, rl)
        }
        PreferenceLossKind::Orpo => {
            let cw: Vec<f32> = batch.chosen_counts.iter().map(|&c| c as f32).collect();
            let cl: Vec<f32> = batch.rejected_counts.iter().map(|&c| c as f32).collect();
            let aw = nll_w.try_binary(&Array::from_slice(&cw, &[b], dev)?, BinaryOp::Div)?;
            let al = nll_l.try_binary(&Array::from_slice(&cl, &[b], dev)?, BinaryOp::Div)?;
            let l1_w = log1mexp_neg_f32(&aw)?;
            let l1_l = log1mexp_neg_f32(&al)?;
            let log_odds = al.try_binary(&aw, BinaryOp::Sub)?.try_binary(&l1_l.try_binary(&l1_w, BinaryOp::Sub)?, BinaryOp::Add)?;
            let pref = log_sigmoid_f32(&log_odds)?.try_binary(&s(cfg.lambda)?, BinaryOp::Mul)?;
            let ell = aw.try_binary(&pref, BinaryOp::Sub)?;
            let rw = aw.try_neg()?.try_binary(&l1_w, BinaryOp::Sub)?;
            let rl = al.try_neg()?.try_binary(&l1_l, BinaryOp::Sub)?;
            (ell, rw, rl)
        }
    };
    Ok((ell.try_sum(-1)?, r_w, r_l))
}

/// Pair-mean preference loss (`F32 []`) over `batch` (`docs/FP_CONTRACT_DPO.md` §3).
/// For `PreferenceLossKind::Dpo`, pass `Some((&ref_nll_w, &ref_nll_l))` from [`ref_pair_nll_sums`];
/// for `Simpo` and `Orpo`, pass `None`.
pub fn preference_batch_loss(
    model: &LlamaModel,
    batch: &PreferenceBatch,
    cfg: &DpoConfig,
    ref_nlls: Option<(&Array, &Array)>,
) -> Result<Array> {
    let (sum, _, _) = preference_loss_terms(model, batch, cfg, ref_nlls, None)?;
    let inv = reference::ops::div(1.0, batch.len() as f32);
    sum.try_binary(&Array::scalar(inv, model.device)?, BinaryOp::Mul)
}
