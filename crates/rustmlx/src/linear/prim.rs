//! `Prim::GatedDeltaRule` (GDN scalar `alpha` or KDA channel-wise `alpha`) and its VJP:
//! the lazy op builders on [`Array`], the GPU encoder and the CPU spec stream.

use crate::alloc::Storage;
use crate::array::{Array, Prim, invalid};
use crate::layout::{Win, span};
use crate::{Dtype, Error, Result};
use kernels::GdrParams;
use kernels::metal::MTLSize;
use reference::linear_attention::{GdrDims, LANES, MAX_DK};
use std::sync::Arc;

/// Value columns per threadgroup (`RX_GDR_COLS`).
const GDR_COLS: usize = 4;
/// Value columns per simdgroup of the bulk `gdr_f32` kernel (`RX_GDR_CPS`).
const GDR_CPS: usize = 4;

impl Array {
    /// Row-major copy in its own buffer, even if already contiguous.
    pub fn try_copy(&self) -> Result<Array> {
        Array::op(Prim::Copy, self.dtype(), self.shape().to_vec(), self.device(), vec![self.clone()])
    }

    /// Gated delta rule over `T` tokens (f32): `q,k [B,T,Hk,Dk]`, `v [B,T,Hv,Dv]`, `alpha`
    /// (`[B,T,Hv]` GDN or `[B,T,Hv,Dk]` KDA), `beta [B,T,Hv]`, `state [B,Hv,Dv,Dk]`.
    /// Returns `(new_state, y)` viewing one new `[state | y]` buffer.
    pub fn try_gated_delta_rule(q: &Array, k: &Array, v: &Array, alpha: &Array, beta: &Array, state: &Array) -> Result<(Array, Array)> {
        let all = [q, k, v, alpha, beta, state];
        if all.iter().any(|a| a.dtype() != Dtype::F32 || a.device() != q.device()) {
            return Err(invalid("gated_delta_rule: every input must be F32 on one device".into()));
        }
        let is_kda = alpha.ndim() == 4;
        let ok_rank = q.ndim() == 4 && k.ndim() == 4 && v.ndim() == 4 && (alpha.ndim() == 3 || is_kda) && beta.ndim() == 3 && state.ndim() == 4;
        if !ok_rank {
            return Err(invalid(format!("gated_delta_rule: ranks of q {:?}, v {:?}, alpha {:?}, state {:?}", q.shape(), v.shape(), alpha.shape(), state.shape())));
        }
        let (b, t, hk, dk) = (q.shape()[0], q.shape()[1], q.shape()[2], q.shape()[3]);
        let (hv, dv) = (v.shape()[2], v.shape()[3]);
        let alpha_ok = if is_kda { alpha.shape() == [b, t, hv, dk] } else { alpha.shape() == [b, t, hv] };
        let fits = k.shape() == q.shape()
            && v.shape()[..2] == [b, t]
            && alpha_ok
            && beta.shape() == [b, t, hv]
            && state.shape() == [b, hv, dv, dk]
            && hk > 0
            && hv.is_multiple_of(hk)
            && (1..=MAX_DK).contains(&dk)
            && dv > 0
            && t > 0;
        if !fits {
            return Err(invalid(format!(
                "gated_delta_rule shapes q {:?} k {:?} v {:?} alpha {:?} beta {:?} state {:?}: need q, k [B, T, Hk, Dk], v [B, T, Hv, Dv], alpha, beta [B, T, Hv], state [B, Hv, Dv, Dk], Hv % Hk == 0, 1 <= Dk <= {MAX_DK}, T >= 1",
                q.shape(),
                k.shape(),
                v.shape(),
                alpha.shape(),
                beta.shape(),
                state.shape()
            )));
        }
        let d = GdrDims { b, t, hk, hv, dk, dv };
        let (sn, yn) = (d.state_len(), d.y_len());
        let inputs = all.iter().map(|a| a.try_contiguous()).collect::<Result<Vec<_>>>()?;
        let packed = Array::op(Prim::GatedDeltaRule, Dtype::F32, vec![sn + yn], q.device(), inputs)?;
        let s1 = packed.try_slice(0, 0, sn)?.try_reshape(&[b, hv, dv, dk])?;
        let y = packed.try_slice(0, sn, sn + yn)?.try_reshape(&[b, t, hv, dv])?;
        Ok((s1, y))
    }
}

fn dims_of(inputs: &[Array]) -> GdrDims {
    let (q, v) = (&inputs[0], &inputs[2]);
    GdrDims { b: q.shape()[0], t: q.shape()[1], hk: q.shape()[2], hv: v.shape()[2], dk: q.shape()[3], dv: v.shape()[3] }
}

fn u32_of(v: usize, what: &str) -> Result<u32> {
    u32::try_from(v).map_err(|_| Error::Unsupported(format!("gated_delta_rule {what} beyond 2^32-1")))
}

/// GPU stream of `Prim::GatedDeltaRule` and `Prim::GatedDeltaRuleVjp`: one dispatch into a new
/// output buffer (`GDR_COLS` simdgroups per threadgroup, each `GDR_CPS` value columns in the bulk kernel, one in the others).
pub(crate) fn encode_gpu((ctx, enc): (&kernels::Context, &crate::eval::NodeEncoder), prim: Prim, inputs: &[Array], ins: &[Arc<Storage>], out: &Storage) -> Result<usize> {
    let d = dims_of(inputs);
    let ne = d.dk.div_ceil(LANES);
    // (kernel, value columns per simdgroup): only the bulk kernel packs `GDR_CPS` columns per simdgroup
    let (name, per_sg) = if prim == Prim::GatedDeltaRuleVjp {
        ("gdr_vjp_f32", 1)
    } else if inputs[3].ndim() == 4 {
        ("gdr_kda_f32", 1)
    } else if d.t == 1 {
        ("gdr_t1_f32", 1)
    } else {
        ("gdr_f32", GDR_CPS)
    };
    enc.set_pipeline(&*ctx.pipeline(&format!("{name}_e{ne}"))?);
    for (j, (a, s)) in inputs.iter().zip(ins).enumerate() {
        enc.set_buffer(j, s.buffer(), a.offset() * 4);
    }
    enc.set_buffer(inputs.len(), out.buffer(), 0);
    let u = |x| u32_of(x, "dimension");
    let params = GdrParams { b: u(d.b)?, t: u(d.t)?, hk: u(d.hk)?, hv: u(d.hv)?, dk: u(d.dk)?, dv: u(d.dv)? };
    enc.set_bytes(inputs.len() + 1, &params.to_bytes());
    enc.dispatch_threadgroups(MTLSize::new(d.dv.div_ceil(GDR_COLS * per_sg), d.hv, d.b), MTLSize::x(GDR_COLS * LANES));
    Ok(1)
}

pub(crate) fn values(st: &Storage, a: &Array) -> Result<Vec<f32>> {
    let (lo, hi) = span(a.shape(), a.strides(), a.offset());
    let w = Win::new(st.read_bits_range(a.dtype(), lo, hi)?, lo);
    Ok((0..a.size()).map(|i| f32::from_bits(w[a.offset() + i])).collect()) // row-major inputs
}

/// CPU stream (the spec, executed directly): stored bits of `[state | y]` (or of the VJP's output).
pub(crate) fn run_cpu(prim: Prim, inputs: &[Array], ins: &[Arc<Storage>]) -> Result<Vec<u32>> {
    let d = dims_of(inputs);
    let vals = inputs.iter().zip(ins).map(|(a, s)| values(s, a)).collect::<Result<Vec<_>>>()?;
    if prim == Prim::GatedDeltaRuleVjp {
        return super::grad::run_cpu(&d, &vals);
    }
    let [q, k, v, alpha, beta, state] = vals.as_slice() else { return Err(Error::Internal("gated_delta_rule takes six inputs".into())) };
    let cols = d.b * d.hv * d.dv;
    let is_kda = inputs[3].ndim() == 4;
    let per_col: Vec<(Vec<f32>, Vec<f32>)> = crate::moe::par_map(cols, |c| {
        let (b, h, j) = (c / (d.hv * d.dv), (c / d.dv) % d.hv, c % d.dv);
        let mut s = state[c * d.dk..(c + 1) * d.dk].to_vec();
        let y = if is_kda {
            reference::linear_attention::kda_column(d, b, h, j, q, k, v, alpha, beta, &mut s)
        } else {
            reference::linear_attention::column(&d, q, k, v, alpha, beta, b, h, j, &mut s)
        };
        (s, y)
    })?;
    let f = Dtype::F32;
    let mut out = vec![0u32; d.state_len() + d.y_len()];
    let (so, yo) = out.split_at_mut(d.state_len());
    for (c, (s, y)) in per_col.iter().enumerate() {
        for (i, &x) in s.iter().enumerate() {
            so[c * d.dk + i] = f.store(x);
        }
        let (b, h, j) = (c / (d.hv * d.dv), (c / d.dv) % d.hv, c % d.dv);
        for (t, &x) in y.iter().enumerate() {
            yo[((b * d.t + t) * d.hv + h) * d.dv + j] = f.store(x);
        }
    }
    Ok(out)
}
