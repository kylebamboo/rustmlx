//! `Prim::Mamba2Scan`: the lazy op builder on [`Array`], the GPU encoder and the CPU spec stream
//! (`reference::mamba2`, docs/FP_CONTRACT_NEMOTRON_H.md).

use crate::alloc::Storage;
use crate::array::{Array, Prim, invalid};
use crate::{Dtype, Error, Result};
use kernels::Mamba2Params;
use kernels::metal::MTLSize;
use reference::linear_attention::{LANES, MAX_DK};
use reference::mamba2::ScanDims;
use std::sync::Arc;

/// Channels per threadgroup (`RX_M2_COLS`).
const COLS: usize = 4;

impl Array {
    /// Mamba2 scan over `T` tokens (f32): `x [B,T,H,P]`, `dt`, `da [B,T,H]` (`dt` =
    /// `softplus(dt_raw + bias)`, `da = exp(dt * A)`), `b`, `c [B,T,G,N]`, `state [B,H,P,N]`.
    /// Returns `(new_state, y)` viewing one new `[state | y]` buffer; `y` has no `D * x` skip.
    pub fn try_mamba2_scan(x: &Array, dt: &Array, da: &Array, b: &Array, c: &Array, state: &Array) -> Result<(Array, Array)> {
        let all = [x, dt, da, b, c, state];
        if all.iter().any(|a| a.dtype() != Dtype::F32 || a.device() != x.device()) {
            return Err(invalid("mamba2_scan: every input must be F32 on one device".into()));
        }
        let ok_rank = x.ndim() == 4 && dt.ndim() == 3 && da.ndim() == 3 && b.ndim() == 4 && c.ndim() == 4 && state.ndim() == 4;
        if !ok_rank {
            return Err(invalid(format!("mamba2_scan: ranks of x {:?}, dt {:?}, b {:?}, state {:?}", x.shape(), dt.shape(), b.shape(), state.shape())));
        }
        let (bs, t, h, p) = (x.shape()[0], x.shape()[1], x.shape()[2], x.shape()[3]);
        let (g, n) = (b.shape()[2], b.shape()[3]);
        let fits = dt.shape() == [bs, t, h]
            && da.shape() == [bs, t, h]
            && b.shape() == [bs, t, g, n]
            && c.shape() == b.shape()
            && state.shape() == [bs, h, p, n]
            && g > 0
            && h.is_multiple_of(g)
            && (1..=MAX_DK).contains(&n)
            && p > 0
            && t > 0;
        if !fits {
            return Err(invalid(format!(
                "mamba2_scan shapes x {:?} dt {:?} da {:?} b {:?} c {:?} state {:?}: need x [B, T, H, P], dt, da [B, T, H], b, c [B, T, G, N], state [B, H, P, N], H % G == 0, 1 <= N <= {MAX_DK}, T >= 1",
                x.shape(),
                dt.shape(),
                da.shape(),
                b.shape(),
                c.shape(),
                state.shape()
            )));
        }
        let d = ScanDims { b: bs, t, g, h, n, p };
        let (sn, yn) = (d.state_len(), d.y_len());
        let inputs = all.iter().map(|a| a.try_contiguous()).collect::<Result<Vec<_>>>()?;
        let packed = Array::op(Prim::Mamba2Scan, Dtype::F32, vec![sn + yn], x.device(), inputs)?;
        let s1 = packed.try_slice(0, 0, sn)?.try_reshape(&[bs, h, p, n])?;
        let y = packed.try_slice(0, sn, sn + yn)?.try_reshape(&[bs, t, h, p])?;
        Ok((s1, y))
    }
}

fn dims_of(inputs: &[Array]) -> ScanDims {
    let (x, b) = (&inputs[0], &inputs[3]);
    ScanDims { b: x.shape()[0], t: x.shape()[1], g: b.shape()[2], h: x.shape()[2], n: b.shape()[3], p: x.shape()[3] }
}

fn u32_of(v: usize) -> Result<u32> {
    u32::try_from(v).map_err(|_| Error::Unsupported("mamba2_scan dimension beyond 2^32-1".into()))
}

/// GPU stream: one dispatch into a new output buffer (one simdgroup per channel).
pub(crate) fn encode_gpu((ctx, enc): (&kernels::Context, &crate::eval::NodeEncoder), inputs: &[Array], ins: &[Arc<Storage>], out: &Storage) -> Result<usize> {
    let d = dims_of(inputs);
    enc.set_pipeline(&*ctx.pipeline(&format!("mamba2_scan_f32_e{}", d.n.div_ceil(LANES)))?);
    for (j, (a, s)) in inputs.iter().zip(ins).enumerate() {
        enc.set_buffer(j, s.buffer(), a.offset() * 4);
    }
    enc.set_buffer(inputs.len(), out.buffer(), 0);
    let params = Mamba2Params { b: u32_of(d.b)?, t: u32_of(d.t)?, g: u32_of(d.g)?, h: u32_of(d.h)?, n: u32_of(d.n)?, p: u32_of(d.p)? };
    enc.set_bytes(inputs.len() + 1, &params.to_bytes());
    enc.dispatch_threadgroups(MTLSize::new(d.p.div_ceil(COLS), d.h, d.b), MTLSize::x(COLS * LANES));
    Ok(1)
}

/// CPU stream (the spec, executed directly): stored bits of `[state | y]`.
pub(crate) fn run_cpu(inputs: &[Array], ins: &[Arc<Storage>]) -> Result<Vec<u32>> {
    let d = dims_of(inputs);
    let vals = inputs.iter().zip(ins).map(|(a, s)| crate::linear::values(s, a)).collect::<Result<Vec<_>>>()?;
    let [x, dt, da, b, c, state] = vals.as_slice() else { return Err(Error::Internal("mamba2_scan takes six inputs".into())) };
    let cols = d.b * d.h * d.p;
    let per_col: Vec<(Vec<f32>, Vec<f32>)> = crate::moe::par_map(cols, |col| {
        let (bi, h, p) = (col / (d.h * d.p), (col / d.p) % d.h, col % d.p);
        let mut s = state[col * d.n..(col + 1) * d.n].to_vec();
        let y = reference::mamba2::column(&d, x, dt, da, b, c, bi, h, p, &mut s);
        (s, y)
    })?;
    let f = Dtype::F32;
    let mut out = vec![0u32; d.state_len() + d.y_len()];
    let (so, yo) = out.split_at_mut(d.state_len());
    for (col, (s, y)) in per_col.iter().enumerate() {
        for (i, &v) in s.iter().enumerate() {
            so[col * d.n + i] = f.store(v);
        }
        let (bi, h, p) = (col / (d.h * d.p), (col / d.p) % d.h, col % d.p);
        for (t, &v) in y.iter().enumerate() {
            yo[((bi * d.t + t) * d.h + h) * d.p + p] = f.store(v);
        }
    }
    Ok(out)
}
