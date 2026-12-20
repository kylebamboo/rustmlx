//! Adapted feed-forward (`FeedForward::Dense` and `FeedForward::Moe`) and standalone linear
//! projection helpers supporting LoRA, QLoRA, DoRA, QDoRA, and IA³ (both output-scaled and
//! pre-projection input-scaled `feedforward_modules`).

use super::ia3::{scale_input, scale_input_gathered};
use super::{LoraLayer, Module, adapt_all, adapt_gathered_all};
use crate::nn::{Block, FeedForward, Linear, LlamaModel};
use crate::{Array, BinaryOp, Dtype, Error, MatmulImpl, Result};

/// Run standalone `Linear` `lin` on `x` with optional LoRA / DoRA / IA³ (including input-scaled
/// `feedforward_modules` IA³ on `down_proj`, `o_proj`, or `shared_expert.down_proj`).
pub(crate) fn linear_adapted(
    lin: &Linear,
    x: &Array,
    lora: Option<&LoraLayer>,
    mm: MatmulImpl,
) -> Result<Array> {
    let Some(l) = lora else {
        return lin.forward_with(x, mm);
    };
    let x_in = scale_input(x, Some(l))?;
    let y = lin.forward_with(&x_in, mm)?;
    l.apply(&x_in.try_astype(Dtype::F32)?, &y)
}

/// Block `i`'s feed-forward layer on its normed input `h`, with its LoRA / DoRA / IA³ adapters.
pub(crate) fn feed_forward(model: &LlamaModel, i: usize, layer: &Block, h: &Array) -> Result<Array> {
    use Module as M;
    let mm = model.effective_matmul();
    let lora_ad = model.active_adapter();
    let lora = |m: M| lora_ad.get(i, m);
    match &layer.mlp {
        FeedForward::Dense(mlp) => {
            if lora(M::Gate).is_none()
                && lora(M::Up).is_none()
                && let Some(s) = mlp.gate_up.try_fast_gguf_act(h, false, mm)?
            {
                return linear_adapted(&mlp.down, &s, lora(M::Down), mm);
            }
            let gu = adapt_all(mlp.gate_up.forward_with(h, mm)?, h, &[lora(M::Gate), lora(M::Up)])?;
            let [g, u] = gu.as_slice() else {
                return Err(Error::Internal("gate_up yields two outputs".into()));
            };
            let s = Array::try_swiglu(g, u)?;
            linear_adapted(&mlp.down, &s, lora(M::Down), mm)
        }
        FeedForward::Moe(moe) => moe_forward_adapted(
            moe,
            h,
            [lora(M::Gate), lora(M::Up), lora(M::Down)],
            [lora(M::SharedGate), lora(M::SharedUp), lora(M::SharedDown)],
            mm,
        ),
    }
}

/// Sparse MoE forward with optional packed-expert and shared-expert LoRA / DoRA / IA³ adapters.
fn moe_forward_adapted(
    moe: &crate::moe::SparseMoe,
    x: &Array,
    [gate_l, up_l, down_l]: [Option<&LoraLayer>; 3],
    [sh_gate_l, sh_up_l, sh_down_l]: [Option<&LoraLayer>; 3],
    mm: MatmulImpl,
) -> Result<Array> {
    if gate_l.is_none()
        && up_l.is_none()
        && down_l.is_none()
        && sh_gate_l.is_none()
        && sh_up_l.is_none()
        && sh_down_l.is_none()
    {
        return moe.forward_with(x, mm);
    }
    let d = x.shape().last().copied().unwrap_or(0);
    let t = x.size().checked_div(d).unwrap_or(0);
    let h = x.try_reshape(&[t, d])?;
    let dt = h.dtype();
    let logits = moe.router.forward_with(&h, mm)?;
    let (idx, w, hb) = if moe.sigmoid_pre_input {
        let l32 = logits.try_astype(Dtype::F32)?;
        let idx = l32.try_top_k(moe.top_k)?;
        let w = crate::moe::sigmoid(&l32.try_gather_last(&idx)?, dt)?;
        let hb = h
            .try_reshape(&[t, 1, d])?
            .try_broadcast_to(&[t, moe.top_k, d])?
            .try_binary(&w.try_reshape(&[t, moe.top_k, 1])?, BinaryOp::Mul)?;
        (idx, w, hb)
    } else {
        let (idx, w) = crate::moe::route(&logits, moe.top_k, moe.norm_topk_prob, dt)?;
        let hb = h.try_reshape(&[t, 1, d])?.try_broadcast_to(&[t, moe.top_k, d])?;
        (idx, w, hb)
    };
    let a = if gate_l.is_none() && up_l.is_none() {
        match (&moe.gate, &moe.up) {
            (crate::moe::Experts::Gguf { w: g }, crate::moe::Experts::Gguf { w: u }) => {
                hb.try_gather_gguf_swiglu(&idx, g, u)?
            }
            (
                crate::moe::Experts::Quantized { wq: gq, scales: gs, biases: gb, group: gg, bits: gbits },
                crate::moe::Experts::Quantized { wq: uq, scales: us, biases: ub, group: ug, bits: ubits },
            ) => hb.try_gather_q_swiglu(&idx, (gq, gs, gb, *gg, *gbits), (uq, us, ub, *ug, *ubits))?,
            _ => Array::try_swiglu(&moe.gate.forward_with(&hb, &idx, mm)?, &moe.up.forward_with(&hb, &idx, mm)?)?,
        }
    } else {
        let g_base = moe.gate.forward_with(&hb, &idx, mm)?;
        let u_base = moe.up.forward_with(&hb, &idx, mm)?;
        let gu = adapt_gathered_all(vec![g_base, u_base], &hb, &idx, &[gate_l, up_l])?;
        let [g, u] = gu.as_slice() else {
            return Err(Error::Internal("expert gate_up yields two outputs".into()));
        };
        Array::try_swiglu(g, u)?
    };
    let a_in = scale_input_gathered(&a, &idx, down_l)?;
    let y_base = moe.down.forward_with(&a_in, &idx, mm)?;
    let [y] = adapt_gathered_all(vec![y_base], &a_in, &idx, &[down_l])?
        .try_into()
        .map_err(|_| Error::Internal("expert down yields one output".into()))?;
    let mut out = if moe.sigmoid_pre_input {
        let mut acc = y.try_slice(1, 0, 1)?.try_reshape(&[t, d])?;
        for s in 1..moe.top_k {
            acc = acc.try_binary(&y.try_slice(1, s, s + 1)?.try_reshape(&[t, d])?, BinaryOp::Add)?;
        }
        acc
    } else {
        crate::moe::combine(&w, &y)?
    };
    if let Some(s) = &moe.shared {
        let mut sh = if sh_gate_l.is_none() && sh_up_l.is_none() && sh_down_l.is_none() {
            s.mlp.forward_with(&h, mm)?
        } else {
            let gu = adapt_all(s.mlp.gate_up.forward_with(&h, mm)?, &h, &[sh_gate_l, sh_up_l])?;
            let [sg, su] = gu.as_slice() else {
                return Err(Error::Internal("shared gate_up yields two outputs".into()));
            };
            let sa = Array::try_swiglu(sg, su)?;
            linear_adapted(&s.mlp.down, &sa, sh_down_l, mm)?
        };
        if let Some(g) = &s.gate {
            sh = crate::moe::sigmoid(&g.forward_with(&h, mm)?, dt)?.try_binary(&sh, BinaryOp::Mul)?;
        }
        out = out.try_binary(&sh, BinaryOp::Add)?;
    }
    out.try_reshape(x.shape())
}
