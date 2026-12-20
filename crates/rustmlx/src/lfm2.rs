//! LFM2 / LFM2-MoE (`general.architecture = "lfm2"` / `"lfm2moe"`; Liquid AI LFM2-8B-A1B and the dense
//! LFM2 models): every decoder layer is `x = x + op(norm(x))` then `x = x + ffn(norm(x))`, where `op` is
//! a gated short convolution ([`ShortConv`]) or a grouped-query attention with per-head q/k RMSNorm and
//! RoPE, and `ffn` is a SwiGLU MLP or a sparse MoE (sigmoid routing with a selection bias, no shared
//! expert). The contract is docs/FP_CONTRACT_LFM2.md.
//!
//! The model runs on the Nemotron-H block machinery ([`crate::nemotron_h`]): each layer is two
//! single-mixer blocks (the operator, then the feed-forward), so the cache, serve and refusal paths of
//! that architecture apply unchanged. The short-convolution layers keep their window in the cache's
//! linear-state slots.

use crate::array::Array;
use crate::linear::{LinearState, conv_of_rows, conv_taps};
use crate::nn::Linear;
use crate::{BinaryOp, Device, Dtype, Error, Result};

/// LFM2 hyper-parameters beyond [`crate::nn::Config`].
#[derive(Clone, Debug, PartialEq)]
pub struct Lfm2Config {
    /// Conv taps `K` (`shortconv.l_cache`, 3 on the released models); the state holds `K - 1` rows.
    pub conv_kernel: usize,
}

/// The gated short convolution: `y = out_proj(c * conv(b * x))` with `[b | c | x] = in_proj(h)`, `conv` a
/// depthwise causal convolution (no bias, no activation) over the previous `K - 1` rows of `b * x`.
pub struct ShortConv {
    /// `[3 * D, D]`: `b`, `c` and `x` stacked.
    pub in_proj: Linear,
    pub out_proj: Linear,
    /// Conv weight `[D, K]`, f32, and its taps (`[D]` each).
    pub conv_w: Array,
    taps: Vec<Array>,
}

impl ShortConv {
    /// Assemble a layer from its projections and the conv weight `[D, K]` (any float dtype, widened to f32).
    pub fn new(in_proj: Linear, out_proj: Linear, conv_w: &Array) -> Result<ShortConv> {
        let d = match conv_w.shape() {
            &[d, k] if d > 0 && k >= 2 => d,
            s => return Err(Error::Format(format!("short-conv weight is {s:?}, expected [D, K] with K >= 2"))),
        };
        if in_proj.in_features() != d || in_proj.out_features() != 3 * d || out_proj.in_features() != d || out_proj.out_features() != d {
            return Err(Error::Format(format!("short-conv projections {}x{} / {}x{} do not fit a width of {d}", in_proj.out_features(), in_proj.in_features(), out_proj.out_features(), out_proj.in_features())));
        }
        let conv_w = conv_w.try_astype(Dtype::F32)?.try_contiguous()?;
        let taps = conv_taps(&conv_w)?;
        crate::eval(&std::iter::once(&conv_w).chain(&taps).collect::<Vec<_>>())?;
        Ok(ShortConv { in_proj, out_proj, conv_w, taps })
    }

    /// Conv taps `K`.
    pub fn kernel(&self) -> usize {
        self.taps.len()
    }

    /// Width `D`.
    pub fn dim(&self) -> usize {
        self.conv_w.shape()[0]
    }

    /// A zero state for `b` sequences: the `K - 1` row window and a one-element placeholder for the
    /// slot's unused scan state.
    pub fn zero_state(&self, b: usize, device: Device) -> Result<LinearState> {
        let zeros = |shape: &[usize]| Array::scalar(0.0, device)?.try_broadcast_to(shape)?.try_contiguous();
        Ok(LinearState { conv: zeros(&[b, self.kernel() - 1, self.dim()])?, s: zeros(&[b, 1, 1, 1])? })
    }

    /// The layer on `h` `[B, T, D]` after `state` (`None`: from the start): the output `[B, T, D]` in
    /// `h`'s dtype and the state after the `T` tokens. All arithmetic but the projections is f32 over
    /// contracted ops (products and sums rounded separately, taps in ascending order).
    pub fn forward(&self, h: &Array, state: Option<&LinearState>, mm: crate::MatmulImpl) -> Result<(Array, LinearState)> {
        let (b, t, d, k) = (h.shape()[0], h.shape()[1], self.dim(), self.kernel());
        let zero;
        let st = match state {
            Some(s) => s,
            None => {
                zero = self.zero_state(b, h.device())?;
                &zero
            }
        };
        let proj = self.in_proj.forward_with(h, mm)?.try_astype(Dtype::F32)?;
        let part = |i: usize| proj.try_slice(-1, i * d, (i + 1) * d);
        let bx = part(0)?.try_binary(&part(2)?, BinaryOp::Mul)?;
        let xp = Array::try_concatenate(&[&st.conv, &bx], 1)?;
        let rows = (0..k).map(|j| xp.try_slice(1, j, j + t)).collect::<Result<Vec<_>>>()?;
        let next = xp.try_slice(1, t, t + k - 1)?.try_copy()?;
        let y = part(1)?.try_binary(&conv_of_rows(&rows, &self.taps, Dtype::F32)?, BinaryOp::Mul)?;
        let out = self.out_proj.forward_with(&y.try_astype(h.dtype())?, mm)?;
        Ok((out, LinearState { conv: next, s: st.s.clone() }))
    }

    /// Every array of the layer (resident-weight accounting).
    pub fn arrays(&self) -> Vec<Array> {
        let mut v = vec![self.conv_w.clone()];
        v.extend(self.taps.iter().cloned());
        for l in [&self.in_proj, &self.out_proj] {
            crate::mtp::lin_arrays(l, &mut v);
        }
        v
    }
}
