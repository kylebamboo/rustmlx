//! The Mamba2 (state-space duality) mixer of Nemotron-H (docs/FP_CONTRACT_NEMOTRON_H.md):
//! `in_proj` -> depthwise causal conv + bias + SiLU -> selective scan ([`Array::try_mamba2_scan`])
//! -> `+ D * x` -> gated grouped RMSNorm (gate first, then the norm) -> `out_proj`.
//!
//! Everything but the projections runs in f32 over contracted ops, so a layer's output is
//! bit-identical on the GPU and CPU streams. The recurrent state reuses [`LinearState`]: the
//! conv window `[B, K-1, C]` and the scan state `[B, H, P, N]`, both f32.

use crate::array::Array;
use crate::linear::{LinearState, conv_of_rows, conv_taps, silu_f32, softplus_f32};
use crate::nn::Linear;
use crate::{BinaryOp, Device, Dtype, Error, Result};

mod prim;
pub(crate) use prim::{encode_gpu, run_cpu};

/// Mamba2 hyper-parameters (the GGUF `ssm.*` keys).
#[derive(Clone, Debug, PartialEq)]
pub struct Mamba2Config {
    /// Heads `H` (`ssm.time_step_rank`).
    pub heads: usize,
    /// Channels per head `P` (`inner_size / heads`).
    pub head_dim: usize,
    /// State size per channel `N` (`ssm.state_size`).
    pub state: usize,
    /// B / C groups `G` (`ssm.group_count`); the norm also runs per group.
    pub groups: usize,
    /// Conv kernel `K` (`ssm.conv_kernel`).
    pub conv_kernel: usize,
    pub eps: f32,
}

impl Mamba2Config {
    /// `H * P` (`ssm.inner_size`).
    pub fn inner(&self) -> usize {
        self.heads * self.head_dim
    }
    /// Conv channels: x, B and C (`inner + 2 * G * N`).
    pub fn conv_dim(&self) -> usize {
        self.inner() + 2 * self.groups * self.state
    }
    /// `in_proj` outputs: z, x B C and dt.
    pub fn in_proj_dim(&self) -> usize {
        self.inner() + self.conv_dim() + self.heads
    }
    /// Checks the shape constraints the scan kernel and the grouped norm need.
    pub fn validate(&self) -> Result<()> {
        let ok = self.heads > 0
            && self.head_dim > 0
            && self.groups > 0
            && self.heads.is_multiple_of(self.groups)
            && self.inner().is_multiple_of(self.groups)
            && (1..=reference::linear_attention::MAX_DK).contains(&self.state)
            && self.conv_kernel >= 1;
        if ok { Ok(()) } else { Err(Error::Unsupported(format!("Mamba2 configuration {self:?}: need H % G == 0, inner % G == 0, 1 <= N <= 256, K >= 1"))) }
    }
}

/// One Mamba2 mixer.
pub struct Mamba2Layer {
    pub cfg: Mamba2Config,
    /// `[z | x B C | dt]` projection (`ssm_in`).
    pub in_proj: Linear,
    /// Depthwise conv weight `[C, K]` and its taps widened to f32 (`[C]` each).
    pub conv_w: Array,
    pub(crate) taps: Vec<Array>,
    /// Conv bias `[C]`, f32.
    pub conv_b: Array,
    /// `dt_bias` `[H]`, `A` (negative, `-exp(A_log)`) `[H]` and `D` `[H]`, all f32.
    pub dt_bias: Array,
    pub a: Array,
    pub d: Array,
    /// Gated-norm weight `[G, inner / G]` and a ones vector `[inner / G]`, f32.
    pub norm_w: Array,
    ones: Array,
    pub out_proj: Linear,
}

impl Mamba2Layer {
    /// Assemble a layer from its tensors: the projections, the conv weight `[C, K]`, conv bias `[C]`,
    /// `dt_bias`, `A` (negative: `-exp(A_log)`, as GGUF files store it) and `D` (`[H]`) and the
    /// gated-norm weight (`[G, inner / G]`), the small ones in any float dtype (widened to f32).
    #[allow(clippy::too_many_arguments)]
    pub fn new(cfg: &Mamba2Config, in_proj: Linear, out_proj: Linear, conv_w: &Array, conv_b: &Array, dt_bias: &Array, a: &Array, d: &Array, norm_w: &Array) -> Result<Mamba2Layer> {
        cfg.validate()?;
        let (c, h, di, g) = (cfg.conv_dim(), cfg.heads, cfg.inner(), cfg.groups);
        let f32_of = |name: &str, a: &Array, want: &[usize]| -> Result<Array> {
            if a.size() != want.iter().product::<usize>() {
                return Err(Error::Format(format!("Mamba2 {name} is {:?}, expected {want:?}", a.shape())));
            }
            a.try_astype(Dtype::F32)?.try_reshape(want)?.try_contiguous()
        };
        if in_proj.out_features() != cfg.in_proj_dim() {
            return Err(Error::Format(format!("Mamba2 in_proj has {} outputs, the config needs {}", in_proj.out_features(), cfg.in_proj_dim())));
        }
        if out_proj.in_features() != di {
            return Err(Error::Format(format!("Mamba2 out_proj takes {} inputs, the config needs {di}", out_proj.in_features())));
        }
        let conv_w = f32_of("conv1d.weight", conv_w, &[c, cfg.conv_kernel])?;
        let taps = conv_taps(&conv_w)?;
        let ones = Array::scalar(1.0, conv_w.device())?.try_broadcast_to(&[di / g])?.try_contiguous()?;
        let l = Mamba2Layer {
            cfg: cfg.clone(),
            in_proj,
            conv_b: f32_of("conv1d.bias", conv_b, &[c])?,
            dt_bias: f32_of("dt_bias", dt_bias, &[h])?,
            a: f32_of("A", a, &[h])?,
            d: f32_of("D", d, &[h])?,
            norm_w: f32_of("norm.weight", norm_w, &[g, di / g])?,
            conv_w,
            taps,
            ones,
            out_proj,
        };
        crate::eval(&l.small_arrays())?;
        Ok(l)
    }

    /// The layer's small f32 arrays (not the projections).
    pub fn small_arrays(&self) -> Vec<&Array> {
        let mut v = vec![&self.conv_w, &self.conv_b, &self.dt_bias, &self.a, &self.d, &self.norm_w, &self.ones];
        v.extend(&self.taps);
        v
    }

    /// A zero state for `b` sequences.
    pub fn zero_state(&self, b: usize, device: Device) -> Result<LinearState> {
        let c = &self.cfg;
        let zeros = |shape: &[usize]| Array::scalar(0.0, device)?.try_broadcast_to(shape)?.try_contiguous();
        Ok(LinearState { conv: zeros(&[b, c.conv_kernel - 1, c.conv_dim()])?, s: zeros(&[b, c.heads, c.head_dim, c.state])? })
    }

    /// The layer on `h` `[B, T, D]` after `state` (`None`: from the start): the output `[B, T, D]`
    /// (in `h`'s dtype) and the state after the T tokens.
    pub fn forward(&self, h: &Array, state: Option<&LinearState>, mm: crate::MatmulImpl) -> Result<(Array, LinearState)> {
        let cfg = &self.cfg;
        let (b, t) = (h.shape()[0], h.shape()[1]);
        let (di, g, n, hh, p, kk) = (cfg.inner(), cfg.groups, cfg.state, cfg.heads, cfg.head_dim, cfg.conv_kernel);
        let dt_in = h.dtype();
        let zero;
        let st = match state {
            Some(s) => s,
            None => {
                zero = self.zero_state(b, h.device())?;
                &zero
            }
        };
        let proj = self.in_proj.forward_with(h, mm)?.try_astype(Dtype::F32)?;
        let z = proj.try_slice(-1, 0, di)?;
        let cd = cfg.conv_dim();
        let xbc = proj.try_slice(-1, di, di + cd)?;
        let dt_raw = proj.try_slice(-1, di + cd, di + cd + hh)?;
        // conv over [previous window | new rows], + bias, SiLU; the next window is the last K-1 rows
        let xp = Array::try_concatenate(&[&st.conv, &xbc], 1)?;
        let rows = (0..kk).map(|j| xp.try_slice(1, j, j + t)).collect::<Result<Vec<_>>>()?;
        let conv_next = xp.try_slice(1, t, t + kk - 1)?.try_copy()?;
        let u = silu_f32(&conv_of_rows(&rows, &self.taps, Dtype::F32)?.try_binary(&self.conv_b, BinaryOp::Add)?)?;
        let x = u.try_slice(-1, 0, di)?.try_reshape(&[b, t, hh, p])?;
        let bm = u.try_slice(-1, di, di + g * n)?.try_reshape(&[b, t, g, n])?;
        let cm = u.try_slice(-1, di + g * n, di + 2 * g * n)?.try_reshape(&[b, t, g, n])?;
        let dt = softplus_f32(&dt_raw.try_binary(&self.dt_bias, BinaryOp::Add)?)?;
        let da = dt.try_binary(&self.a, BinaryOp::Mul)?.try_exp()?;
        let (s1, y) = Array::try_mamba2_scan(&x, &dt, &da, &bm, &cm, &st.s)?;
        let y = y.try_binary(&x.try_binary(&self.d.try_reshape(&[hh, 1])?, BinaryOp::Mul)?, BinaryOp::Add)?;
        // gate first (SiLU(z) * y), then the RMSNorm of each of the G groups
        let gated = y.try_reshape(&[b, t, di])?.try_binary(&silu_f32(&z)?, BinaryOp::Mul)?;
        let normed = gated.try_reshape(&[b, t, g, di / g])?.try_rms_norm(&self.ones, cfg.eps)?.try_binary(&self.norm_w, BinaryOp::Mul)?;
        let out = self.out_proj.forward_with(&normed.try_reshape(&[b, t, di])?.try_astype(dt_in)?, mm)?;
        Ok((out, LinearState { conv: conv_next, s: s1 }))
    }
}
