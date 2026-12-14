//! Optimizers as graphs of contracted ops: every update is bit-identical on both streams
//! and across runs (docs/FP_CONTRACT.md, autodiff). State lives in the optimizer; nothing
//! is global. Updates are computed in f32 and stored back in each parameter's dtype.

use crate::{Array, BinaryOp, Dtype, Error, Result};

fn scalar(v: f32, like: &Array) -> Result<Array> {
    Array::scalar(v, like.device())
}

fn bin(a: &Array, b: &Array, op: BinaryOp) -> Result<Array> {
    a.try_binary(b, op)
}

/// `p - lr * g` for every parameter.
pub fn sgd(params: &[Array], grads: &[Array], lr: f32) -> Result<Vec<Array>> {
    check(params, grads)?;
    params
        .iter()
        .zip(grads)
        .map(|(p, g)| {
            let (p32, g32) = (p.try_astype(Dtype::F32)?, g.try_astype(Dtype::F32)?);
            bin(&p32, &bin(&g32, &scalar(lr, p)?, BinaryOp::Mul)?, BinaryOp::Sub)?.try_astype(p.dtype())
        })
        .collect()
}

fn check(params: &[Array], grads: &[Array]) -> Result<()> {
    if params.len() != grads.len() || params.iter().zip(grads).any(|(p, g)| p.shape() != g.shape()) {
        return Err(Error::InvalidArgument("optimizer: parameters and gradients do not match".into()));
    }
    Ok(())
}

/// AdamW (decoupled weight decay), in f32:
/// m = b1 m + (1 - b1) g;  v = b2 v + (1 - b2) g^2;
/// p = p - lr * ((m / c1) / (sqrt(v / c2) + eps) + wd * p), with c1 = 1 - b1^t, c2 = 1 - b2^t
/// computed on the host by repeated f64 multiplication (no libm) and rounded to f32.
#[derive(Clone)]
pub struct AdamW {
    pub lr: f32,
    pub b1: f32,
    pub b2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    lr_mults: Option<Vec<f32>>,
    t: u32,
    m: Vec<Array>,
    v: Vec<Array>,
}

impl AdamW {
    /// State (zeros, f32) for `params`.
    pub fn new(params: &[Array], lr: f32, weight_decay: f32) -> Result<AdamW> {
        let zeros = |p: &Array| Array::scalar(0.0, p.device())?.try_broadcast_to(p.shape())?.try_contiguous();
        Ok(AdamW {
            lr,
            b1: 0.9,
            b2: 0.999,
            eps: 1e-8,
            weight_decay,
            lr_mults: None,
            t: 0,
            m: params.iter().map(zeros).collect::<Result<_>>()?,
            v: params.iter().map(zeros).collect::<Result<_>>()?,
        })
    }

    /// Optional per-parameter learning-rate multipliers (`docs/FP_CONTRACT_DORA.md` §1).
    pub fn lr_mults(&self) -> Option<&[f32]> {
        self.lr_mults.as_deref()
    }

    /// Install per-parameter learning-rate multipliers (`lr_k = reference::ops::mul(self.lr, mults[k])`
    /// when `mults[k] != 1.0`, `self.lr` when `mults[k] == 1.0`). Fails closed if `mults.len()`
    /// mismatches parameter count or any multiplier is negative or non-finite.
    pub fn set_lr_mults(&mut self, mults: Vec<f32>) -> Result<()> {
        if mults.len() != self.m.len() {
            return Err(Error::InvalidArgument(format!(
                "AdamW: lr_mults length {} does not match parameter count {}",
                mults.len(),
                self.m.len()
            )));
        }
        if let Some((i, &c)) = mults.iter().enumerate().find(|(_, c)| !(c.is_finite() && **c >= 0.0)) {
            return Err(Error::InvalidArgument(format!("AdamW: lr_mults[{i}] = {c} must be finite and >= 0")));
        }
        self.lr_mults = Some(mults);
        Ok(())
    }

    /// Clear per-parameter learning-rate multipliers (restoring uniform `self.lr`).
    pub fn clear_lr_mults(&mut self) {
        self.lr_mults = None;
    }

    /// Builder form of [`AdamW::set_lr_mults`].
    pub fn with_lr_mults(mut self, mults: Vec<f32>) -> Result<Self> {
        self.set_lr_mults(mults)?;
        Ok(self)
    }

    /// Steps taken.
    pub fn steps(&self) -> u32 {
        self.t
    }

    /// One update: returns the new parameters (lazy) and advances the state. Evaluate the
    /// returned parameters each step to keep graphs short (the state is evaluated with them:
    /// arrays held outside the graph are always materialised).
    pub fn step(&mut self, params: &[Array], grads: &[Array]) -> Result<Vec<Array>> {
        check(params, grads)?;
        if params.len() != self.m.len() {
            return Err(Error::InvalidArgument("AdamW: parameter count changed".into()));
        }
        let lr_ks: Vec<f32> = match &self.lr_mults {
            None => vec![self.lr; params.len()],
            Some(ms) => {
                if !self.lr.is_finite() {
                    return Err(Error::InvalidArgument(format!("AdamW: base lr {} is not finite", self.lr)));
                }
                let mut out_lrs = Vec::with_capacity(ms.len());
                for (k, &c) in ms.iter().enumerate() {
                    let lk = if c == 1.0 { self.lr } else { reference::ops::mul(self.lr, c) };
                    if !lk.is_finite() {
                        return Err(Error::InvalidArgument(format!(
                            "AdamW: effective lr (lr={} * lr_mults[{k}]={c}) overflowed f32",
                            self.lr
                        )));
                    }
                    out_lrs.push(lk);
                }
                out_lrs
            }
        };
        self.t += 1;
        let pow = |b: f32| (0..self.t).fold(1.0f64, |acc, _| acc * f64::from(b));
        let (c1, c2) = ((1.0 - pow(self.b1)) as f32, (1.0 - pow(self.b2)) as f32);
        let mut out = vec![];
        for (k, (p, g)) in params.iter().zip(grads).enumerate() {
            let s = |v: f32| scalar(v, p);
            let (p32, g32) = (p.try_astype(Dtype::F32)?, g.try_astype(Dtype::F32)?);
            let m = bin(&bin(&self.m[k], &s(self.b1)?, BinaryOp::Mul)?, &bin(&g32, &s(1.0 - self.b1)?, BinaryOp::Mul)?, BinaryOp::Add)?;
            let g2 = bin(&g32, &g32, BinaryOp::Mul)?;
            let v = bin(&bin(&self.v[k], &s(self.b2)?, BinaryOp::Mul)?, &bin(&g2, &s(1.0 - self.b2)?, BinaryOp::Mul)?, BinaryOp::Add)?;
            let mhat = bin(&m, &s(c1)?, BinaryOp::Div)?;
            let denom = bin(&bin(&v, &s(c2)?, BinaryOp::Div)?.try_sqrt()?, &s(self.eps)?, BinaryOp::Add)?;
            let upd = bin(&bin(&mhat, &denom, BinaryOp::Div)?, &bin(&p32, &s(self.weight_decay)?, BinaryOp::Mul)?, BinaryOp::Add)?;
            let np = bin(&p32, &bin(&upd, &s(lr_ks[k])?, BinaryOp::Mul)?, BinaryOp::Sub)?.try_astype(p.dtype())?;
            self.m[k] = m;
            self.v[k] = v;
            out.push(np);
        }
        Ok(out)
    }

    /// The optimizer state arrays (evaluate them with the parameters each step).
    pub fn state(&self) -> Vec<&Array> {
        self.m.iter().chain(&self.v).collect()
    }
}

/// Global gradient norm (docs/FP_CONTRACT.md "Autodiff", gradient norm): `sqrt(S)` with
/// `S = tree-sum([s_1, .., s_P])` over the tensors in the given order and
/// `s_p = tree-sum(f32(g_p) * f32(g_p))` over each tensor's elements in row-major order
/// (one flattened row, the fixed reduction tree). A 0-d f32 graph: bit-identical on both
/// streams. `Err` for an empty list.
pub fn grad_norm(grads: &[Array]) -> Result<Array> {
    let Some(first) = grads.first() else {
        return Err(Error::InvalidArgument("grad_norm of no tensors".into()));
    };
    let dev = first.device();
    let mut parts = vec![];
    for g in grads {
        if g.device() != dev {
            return Err(Error::InvalidArgument("grad_norm: tensors on different devices".into()));
        }
        let g = g.try_astype(Dtype::F32)?.try_reshape(&[g.size()])?;
        parts.push(bin(&g, &g, BinaryOp::Mul)?.try_sum(-1)?.try_reshape(&[1])?);
    }
    let refs: Vec<&Array> = parts.iter().collect();
    Array::try_concatenate(&refs, 0)?.try_sum(-1)?.try_sqrt()
}

/// Learning-rate decay curve after any linear warmup (`docs/FP_CONTRACT_LR_SCHEDULE.md`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum LrScheduleKind {
    #[default]
    Constant,
    Cosine,
    Linear,
}

impl std::str::FromStr for LrScheduleKind {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "constant" | "const" => Ok(Self::Constant),
            "cosine" | "cos" => Ok(Self::Cosine),
            "linear" | "lin" => Ok(Self::Linear),
            other => Err(Error::InvalidArgument(format!(
                "unknown --lr-schedule {other:?} (expected constant, cosine, or linear)"
            ))),
        }
    }
}

/// Deterministic host IEEE-754 `f64` learning-rate schedule (`docs/FP_CONTRACT_LR_SCHEDULE.md`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct LrSchedule {
    pub kind: LrScheduleKind,
    pub max_lr: f32,
    pub min_lr: f32,
    pub warmup_steps: usize,
    pub total_steps: usize,
}

impl LrSchedule {
    /// Validate and construct an [`LrSchedule`].
    pub fn new(kind: LrScheduleKind, max_lr: f32, min_lr: f32, warmup_steps: usize, total_steps: usize) -> Result<Self> {
        if !max_lr.is_finite() || max_lr < 0.0 {
            return Err(Error::InvalidArgument(format!("max_lr {max_lr} must be finite and >= 0")));
        }
        if !min_lr.is_finite() || min_lr < 0.0 || min_lr > max_lr {
            return Err(Error::InvalidArgument(format!("min_lr {min_lr} must be finite and in [0, max_lr ({max_lr})]")));
        }
        Ok(Self { kind, max_lr, min_lr, warmup_steps, total_steps })
    }

    /// Learning rate for `0`-indexed optimiser step `step` (`docs/FP_CONTRACT_LR_SCHEDULE.md`).
    pub fn lr_at(&self, step: usize) -> f32 {
        if self.kind == LrScheduleKind::Constant && self.warmup_steps == 0 {
            return self.max_lr;
        }
        if step < self.warmup_steps {
            let frac = (step + 1) as f64 / self.warmup_steps as f64;
            return (frac * f64::from(self.max_lr)) as f32;
        }
        if self.kind == LrScheduleKind::Constant {
            return self.max_lr;
        }
        let peak_step = self.warmup_steps.saturating_sub(1);
        if self.total_steps <= peak_step + 1 {
            return if self.total_steps <= 1 && self.warmup_steps == 0 && step == 0 { self.max_lr } else { self.min_lr };
        }
        if step >= self.total_steps - 1 {
            return self.min_lr;
        }
        let span = (self.total_steps - 1 - peak_step) as f64;
        let p = (step - peak_step) as f64 / span;
        let hi = f64::from(self.max_lr);
        let lo = f64::from(self.min_lr);
        match self.kind {
            LrScheduleKind::Constant => self.max_lr,
            LrScheduleKind::Linear => (lo + (1.0 - p) * (hi - lo)) as f32,
            LrScheduleKind::Cosine => {
                let (_, c) = reference::rope::sin_cos_f64(reference::rope::PI * p);
                (lo + 0.5 * (1.0 + c) * (hi - lo)) as f32
            }
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn lr_schedule_endpoints_monotonicity_and_validation() {
        assert!(LrSchedule::new(LrScheduleKind::Cosine, -1e-4, 0.0, 0, 10).is_err());
        assert!(LrSchedule::new(LrScheduleKind::Cosine, 1e-4, 2e-4, 0, 10).is_err());
        assert!(LrSchedule::new(LrScheduleKind::Cosine, f32::NAN, 0.0, 0, 10).is_err());
        assert_eq!("cosine".parse::<LrScheduleKind>().unwrap(), LrScheduleKind::Cosine);
        assert_eq!("LINEAR".parse::<LrScheduleKind>().unwrap(), LrScheduleKind::Linear);
        assert_eq!("constant".parse::<LrScheduleKind>().unwrap(), LrScheduleKind::Constant);
        assert!("exponential".parse::<LrScheduleKind>().is_err());

        // Constant without warmup returns max_lr bit-for-bit.
        let c = LrSchedule::new(LrScheduleKind::Constant, 2e-4, 0.0, 0, 50).unwrap();
        for s in [0, 1, 49, 100] {
            assert_eq!(c.lr_at(s).to_bits(), 2e-4f32.to_bits());
        }

        // Cosine with warmup = 4, total = 14: steps 0..3 warm linearly to max_lr at step 3,
        // then decay monotonically to min_lr at step 13 (and clamp at min_lr beyond).
        let cos = LrSchedule::new(LrScheduleKind::Cosine, 1e-3, 1e-4, 4, 14).unwrap();
        assert_eq!(cos.lr_at(0), 2.5e-4);
        assert_eq!(cos.lr_at(1), 5.0e-4);
        assert_eq!(cos.lr_at(2), 7.5e-4);
        assert_eq!(cos.lr_at(3).to_bits(), 1e-3f32.to_bits());
        let mut prev = cos.lr_at(3);
        for s in 4..14 {
            let cur = cos.lr_at(s);
            assert!(cur < prev, "cosine did not decrease at step {s}: {cur} >= {prev}");
            prev = cur;
        }
        // Midpoint of decay (step 8: p = 0.5, cos(pi/2) = 0 -> midpoint 5.5e-4)
        assert!((cos.lr_at(8) - 5.5e-4).abs() < 1e-9);
        assert_eq!(cos.lr_at(13).to_bits(), 1e-4f32.to_bits());
        assert_eq!(cos.lr_at(20).to_bits(), 1e-4f32.to_bits());

        // Linear without warmup: step 0 = max_lr, midpoint = average, step T-1 = min_lr.
        let lin = LrSchedule::new(LrScheduleKind::Linear, 1e-3, 2e-4, 0, 5).unwrap();
        assert_eq!(lin.lr_at(0).to_bits(), 1e-3f32.to_bits());
        assert!((lin.lr_at(2) - 6e-4).abs() < 1e-9);
        assert_eq!(lin.lr_at(4).to_bits(), 2e-4f32.to_bits());
    }
}
