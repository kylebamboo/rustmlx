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
            t: 0,
            m: params.iter().map(zeros).collect::<Result<_>>()?,
            v: params.iter().map(zeros).collect::<Result<_>>()?,
        })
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
            let np = bin(&p32, &bin(&upd, &s(self.lr)?, BinaryOp::Mul)?, BinaryOp::Sub)?.try_astype(p.dtype())?;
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
