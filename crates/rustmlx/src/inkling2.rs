//! Inkling 2 (`inkling2`) and Inkling 2 Loop (`inkling2_loop`) decoder subsystems
//! (`docs/FP_CONTRACT_INKLING2.md`):
//!
//! 1. Owned `tanh_f32`, `softcap_f32`, and `situ_f32` MoE activation.
//! 2. Per-head `l2_clip_f32`, logarithmic position scale `tau`, 16-D relative-position bias,
//!    and dynamic per-query attention sinks.
//! 3. 4-tap causal depthwise short convolutions (static + global dynamic KV head taps).
//! 4. Depth-wise Block Attention Residuals (`attn_res`) and rank-`R` cross-pass loop controllers.

use crate::kvcache::{KvCacheConfig, KvEstimate, KvUse};
use crate::linear::{conv_of_rows, conv_taps, sigmoid_f32};
use crate::moe::{Experts, combine};
use crate::nn::{Config, Linear, Projections, RmsNorm};
use crate::{Array, BinaryOp, CompareOp, Device, Dtype, Error, MatmulImpl, Result};

mod forward;
mod rel_attn;
pub use forward::forward_hidden;
pub use rel_attn::{REL_SINK_ATTN_MAX_D, try_fast_rel_sink_attention, try_rel_sink_attention};
pub(crate) use rel_attn::{
    encode_gpu as encode_rel_sink_gpu, run_cpu as run_rel_sink_cpu, unfused_rel_sink_attention,
};

const TANH_SPLIT: f32 = 0.625;
const TANH_P0: f32 = -3.333_328e-1;
const TANH_P1: f32 = 1.333_144_2e-1;
const TANH_P2: f32 = -5.373_971_6e-2;
const TANH_P3: f32 = 2.063_909e-2;
const TANH_P4: f32 = -5.704_988_7e-3;
pub(crate) const MIX_RMS_EPS: f32 = 1e-6;
const ROUTER_NORM_EPS: f32 = 1e-20;

/// Fixed-pass looped core schedule (`inkling2_loop.loop.*`, `docs/FP_CONTRACT_INKLING2.md` §6).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Inkling2LoopConfig {
    pub core_start: usize,
    pub core_end: usize,
    pub num_passes: usize,
    pub gate_rank: usize,
}

/// Inkling 2 (`inkling2` / `inkling2_loop`) architecture hyper-parameters beyond [`Config`].
#[derive(Clone, Debug, PartialEq)]
pub struct Inkling2Config {
    pub vocab_size_unpadded: usize,
    pub is_swa: Vec<bool>,
    pub sliding_window: usize,
    pub relative_length: usize,
    pub relative_extent: usize,
    pub qk_clip: f32,
    pub relative_clip: f32,
    pub log_scale_floor: u32,
    pub log_scale_alpha: f32,
    pub shortconv_l_cache: usize,
    pub attn_res_block_size: usize,
    pub situ_beta: f32,
    pub situ_linear_beta: f32,
    pub route_scale: f32,
    pub final_logit_softcapping: f32,
    pub loop_cfg: Option<Inkling2LoopConfig>,
}

impl Inkling2Config {
    /// Total logical KV + shortconv cache slots (`N_phys + (num_passes - 1) * (core_end - core_start)`).
    pub fn cache_slots(&self) -> usize {
        let n_phys = self.is_swa.len();
        match &self.loop_cfg {
            None => n_phys,
            Some(l) => n_phys + (l.num_passes - 1) * (l.core_end - l.core_start),
        }
    }

    /// Concatenated shortconv channel width per logical slot: `2 * (H_kv * D_h) + 2 * D`.
    pub fn sconv_channels(&self, c: &Config) -> usize {
        2 * (c.num_kv_heads * c.head_dim) + 2 * c.hidden_size
    }
}

/// Input RMSNorms + optional dynamic conv projections of one physical Inkling 2 layer.
pub enum Inkling2AttnKind {
    /// Sliding-window (`is_swa = true`) layer: shared `attn_norm`.
    Swa { norm: RmsNorm },
    /// Full-attention (`is_swa = false`) layer: split Q/K/V norms and dynamic K/V conv projections.
    Global {
        q_norm: RmsNorm,
        k_norm: RmsNorm,
        v_norm: RmsNorm,
        k_conv_proj: Linear,
        v_conv_proj: Linear,
    },
}

/// One of the 4 rank-`R` cross-pass loop controllers (`Q`, `K`, `V`, `FFN`) on a looped layer.
pub struct Inkling2Controller {
    pub down: Linear,
    /// `gain` (`[D, R]`) and `forget` (`[D, R]`), fused when possible.
    pub gain_forget: Projections,
}

/// Cross-pass message query (`[4, D]`) and 4 controllers (`[Q, K, V, FFN]`) of a core layer.
pub struct Inkling2LoopLayer {
    pub msg_query: Array,
    pub ctrls: [Inkling2Controller; 4],
}

/// Pre-widened `f32` taps of a `[C, K_conv]` causal shortconv weight.
pub struct ShortConvWeight {
    pub taps: Vec<Array>,
    /// Pre-transposed `[K, C]` `f32` weight for fused T1 `FastShortConv`.
    pub w_kc: Array,
    pub channels: usize,
    pub kernel: usize,
}

impl ShortConvWeight {
    pub fn from_weight(w: &Array) -> Result<ShortConvWeight> {
        let &[c, k] = w.shape() else {
            return Err(Error::Format(format!("shortconv weight must be 2-D [C, K], got {:?}", w.shape())));
        };
        if c == 0 || k < 2 {
            return Err(Error::Format(format!("invalid shortconv shape [{c}, {k}]")));
        }
        let w_kc = w.try_astype(Dtype::F32)?.try_transpose(&[1, 0])?.try_contiguous()?;
        Ok(ShortConvWeight { taps: conv_taps(w)?, w_kc, channels: c, kernel: k })
    }
}

/// Biased sigmoid top-`k` scaled MoE with merged `gate_up` experts and `SiTU` activation (`§5`).
pub struct Inkling2Moe {
    pub router: Linear,
    pub exp_probs_b: Option<Array>,
    pub gate_up: Experts,
    pub down: Experts,
    pub top_k: usize,
    pub intermediate_size: usize,
    pub situ_beta: f32,
    pub situ_linear_beta: f32,
    pub route_scale: f32,
}

impl Inkling2Moe {
    pub fn forward_with(&self, x: &Array, mm: MatmulImpl) -> Result<Array> {
        self.forward_adapted_with(x, [None, None, None], mm)
    }

    pub(crate) fn forward_adapted_with(
        &self,
        x: &Array,
        [gate_l, up_l, down_l]: [Option<&crate::lora::LoraLayer>; 3],
        mm: MatmulImpl,
    ) -> Result<Array> {
        let d = x.shape().last().copied().unwrap_or(0);
        let n_tok = x.size().checked_div(d).unwrap_or(0);
        let h = x.try_reshape(&[n_tok, d])?;
        let (dt, dev) = (h.dtype(), h.device());

        let logits = self.router.forward_with(&h.try_astype(Dtype::F32)?, mm)?;
        let probs = sigmoid_f32(&logits)?;
        let sel = match &self.exp_probs_b {
            Some(b) => probs.try_binary(b, BinaryOp::Add)?,
            None => probs.clone(),
        };
        let idx = sel.try_top_k(self.top_k)?;
        let w_raw = probs.try_gather_last(&idx)?;
        let w_sum = w_raw
            .try_sum(-1)?
            .try_reshape(&[n_tok, 1])?
            .try_binary(&Array::scalar(ROUTER_NORM_EPS, dev)?, BinaryOp::Add)?;
        let w = w_raw
            .try_binary(&w_sum, BinaryOp::Div)?
            .try_binary(&Array::scalar(self.route_scale, dev)?, BinaryOp::Mul)?
            .try_astype(dt)?;

        let hb = h.try_reshape(&[n_tok, 1, d])?.try_broadcast_to(&[n_tok, self.top_k, d])?;
        let gu = self.gate_up.forward_with(&hb, &idx, mm)?;
        let im = self.intermediate_size;
        let (gate, up) = if gate_l.is_none() && up_l.is_none() {
            (
                gu.try_slice(-1, 0, im)?.try_astype(Dtype::F32)?,
                gu.try_slice(-1, im, 2 * im)?.try_astype(Dtype::F32)?,
            )
        } else {
            let g0 = gu.try_slice(-1, 0, im)?;
            let u0 = gu.try_slice(-1, im, 2 * im)?;
            let adapted = crate::lora::adapt_gathered_all(vec![g0, u0], &hb, &idx, &[gate_l, up_l])?;
            let [ga, ua] = adapted.as_slice() else {
                return Err(Error::Internal("inkling2 expert gate_up yields two outputs".into()));
            };
            (ga.try_astype(Dtype::F32)?, ua.try_astype(Dtype::F32)?)
        };
        let act = situ_f32(&gate, &up, self.situ_beta, self.situ_linear_beta)?.try_astype(dt)?;
        let y = if down_l.is_none() {
            self.down.forward_with(&act, &idx, mm)?
        } else {
            let act_in = crate::lora::scale_input_gathered(&act, &idx, down_l)?;
            let y0 = self.down.forward_with(&act_in, &idx, mm)?;
            let [ya] = crate::lora::adapt_gathered_all(vec![y0], &act_in, &idx, &[down_l])?
                .try_into()
                .map_err(|_| Error::Internal("inkling2 expert down yields one output".into()))?;
            ya
        };
        combine(&w, &y)?.try_reshape(x.shape())
    }
}

/// One physical layer (`0..N_phys`) of an Inkling 2 decoder.
pub struct Inkling2Layer {
    pub kind: Inkling2AttnKind,
    /// `[attn_q, attn_rel, attn_sink_proj, attn_gate]` sharing `inp_q`, fused when quant types match.
    pub q_rel_sink_gate: Projections,
    pub k_proj: Linear,
    pub v_proj: Linear,
    pub o_proj: Linear,
    pub q_clip: Array,
    pub rel_clip: Array,
    /// `[E_layer + 1, D_rel]` in `f32` (`attn_rel_bias` padded with 1 trailing zero row).
    pub rel_bias_padded: Array,
    pub k_conv: ShortConvWeight,
    pub v_conv: ShortConvWeight,
    pub attn_post_conv: ShortConvWeight,
    pub ffn_post_conv: ShortConvWeight,
    /// `[1, D]` on SWA (`i > 0`), `[3, D]` on global (`i > 0`), `None` on layer `0`.
    pub attn_res_query: Option<Array>,
    /// `[1, D]` on every layer.
    pub ffn_res_query: Array,
    pub ffn_norm: RmsNorm,
    pub moe: Inkling2Moe,
}

/// Loaded Inkling 2 / Inkling 2 Loop subsystem attached to [`crate::nn::LlamaModel`].
pub struct Inkling2Extra {
    pub config: Inkling2Config,
    pub tok_norm: RmsNorm,
    /// Unit-gamma `[D]` vector of `1.0_f32` for `mix` and `loop_control` RMSNorms.
    pub unit_d: Array,
    /// Unit-gamma `[head_dim]` vector of `1.0_f32` for parameterless V-norm.
    pub unit_hd: Array,
    pub output_res_query: Array,
    pub layers: Vec<Inkling2Layer>,
    /// Indexed by `ip - core_start` (`core_end - core_start` entries when `loop_cfg.is_some()`).
    pub loop_layers: Vec<Inkling2LoopLayer>,
}

/// Owned `tanh(x)` on an `f32` [`Array`] (`docs/FP_CONTRACT_INKLING2.md` §1).
pub fn tanh_f32(x: &Array) -> Result<Array> {
    let dev = x.device();
    let s = |v: f32| Array::scalar(v, dev);
    let a = x.try_abs()?;
    let z = x.try_binary(x, BinaryOp::Mul)?;
    let mut p = z.try_binary(&s(TANH_P4)?, BinaryOp::Mul)?.try_binary(&s(TANH_P3)?, BinaryOp::Add)?;
    for &c in &[TANH_P2, TANH_P1, TANH_P0] {
        p = p.try_binary(&z, BinaryOp::Mul)?.try_binary(&s(c)?, BinaryOp::Add)?;
    }
    let poly = x.try_binary(&x.try_binary(&z.try_binary(&p, BinaryOp::Mul)?, BinaryOp::Mul)?, BinaryOp::Add)?;

    let one = s(1.0)?;
    let e = a.try_binary(&s(-2.0)?, BinaryOp::Mul)?.try_exp()?;
    let mag = one.try_binary(&e, BinaryOp::Sub)?.try_binary(&one.try_binary(&e, BinaryOp::Add)?, BinaryOp::Div)?;
    let neg_cond = x.try_compare(&s(0.0)?, CompareOp::Lt)?;
    let rat = Array::try_where(&neg_cond, &mag.try_neg()?, &mag)?;

    let small_cond = a.try_compare(&s(TANH_SPLIT)?, CompareOp::Lt)?;
    Array::try_where(&small_cond, &poly, &rat)
}

/// `tanh_f32(x * (1 / cap)) * cap` on an `f32` [`Array`] (`§1`).
pub fn softcap_f32(x: &Array, cap: f32) -> Result<Array> {
    let dev = x.device();
    let inv = reference::ops::div(1.0, cap);
    let scaled = x.try_binary(&Array::scalar(inv, dev)?, BinaryOp::Mul)?;
    tanh_f32(&scaled)?.try_binary(&Array::scalar(cap, dev)?, BinaryOp::Mul)
}

/// `SiTU(gate, up)` on `f32` [`Array`]s (`§1`).
pub fn situ_f32(gate: &Array, up: &Array, beta: f32, linear_beta: f32) -> Result<Array> {
    let g_act = softcap_f32(gate, beta)?.try_binary(&sigmoid_f32(gate)?, BinaryOp::Mul)?;
    let u_act = if linear_beta > 0.0 { softcap_f32(up, linear_beta)? } else { up.clone() };
    g_act.try_binary(&u_act, BinaryOp::Mul)
}

/// Per-head L2 clip over the last axis of an `f32` [`Array`] (`§2.1`).
pub fn l2_clip_f32(x: &Array, scale: Option<&Array>, threshold: f32) -> Result<Array> {
    let dev = x.device();
    let u = match scale {
        Some(s) => x.try_binary(s, BinaryOp::Mul)?,
        None => x.clone(),
    };
    let mut keep = u.shape().to_vec();
    if let Some(last) = keep.last_mut() {
        *last = 1;
    }
    let ss = u.try_binary(&u, BinaryOp::Mul)?.try_sum(-1)?.try_reshape(&keep)?;
    let thr = Array::scalar(threshold, dev)?;
    let denom = ss.try_sqrt()?.try_binary(&thr, BinaryOp::Maximum)?;
    u.try_binary(&denom, BinaryOp::Div)?.try_binary(&thr, BinaryOp::Mul)
}

/// Pre-normalize a `[B, T, D]` residual block into `[B, T, 1, D]` `f32` once for [`depth_mix_normed`].
pub(crate) fn norm_depth_block(x: &Array, unit_d: &Array) -> Result<Array> {
    let &[b, t, d] = x.shape() else {
        return Err(Error::InvalidArgument(format!("norm_depth_block expects 3-D [B, T, D], got {:?}", x.shape())));
    };
    x.try_astype(Dtype::F32)?.try_rms_norm(unit_d, MIX_RMS_EPS)?.try_reshape(&[b, t, 1, d])
}

/// Depth-wise block attention residual mix (`§4.1`) over pre-normalized `[B, T, 1, D]` `f32` blocks.
pub(crate) fn depth_mix_normed(
    normed_blocks: &[Array],
    cur_normed: &Array,
    dt: Dtype,
    query: &Array,
    mm: MatmulImpl,
) -> Result<Array> {
    let &[b, t, _, d] = cur_normed.shape() else {
        return Err(Error::InvalidArgument(format!("depth_mix_normed expects 4-D [B, T, 1, D], got {:?}", cur_normed.shape())));
    };
    let &[q_cnt, qd] = query.shape() else {
        return Err(Error::InvalidArgument(format!("depth_mix expects 2-D query [Q, D], got {:?}", query.shape())));
    };
    if qd != d {
        return Err(Error::InvalidArgument(format!("depth_mix query width {qd} != hidden_size {d}")));
    }
    let mut refs: Vec<&Array> = Vec::with_capacity(normed_blocks.len() + 1);
    for blk in normed_blocks.iter().rev() {
        refs.push(blk);
    }
    refs.push(cur_normed);
    let states = Array::try_concatenate(&refs, 2)?; // [B, T, M, D] in f32
    let q_b = query.try_reshape(&[1, 1, q_cnt, d])?.try_broadcast_to(&[b, t, q_cnt, d])?;
    let scale = Array::scalar(reference::ops::rsqrt(d as f32), cur_normed.device())?;
    let scores = mm.matmul(&q_b, &states.try_transpose(&[0, 1, 3, 2])?)?.try_binary(&scale, BinaryOp::Mul)?;
    let probs = scores.try_softmax(-1)?; // [B, T, Q_cnt, M]
    mm.matmul(&probs, &states)?.try_astype(dt)
}

/// Depth-wise block attention residual mix (`§4.1`): returns `[B, T, Q_cnt, D]` in `cur.dtype()`.
pub fn depth_mix(blocks: &[Array], cur: &Array, query: &Array, unit_d: &Array, mm: MatmulImpl) -> Result<Array> {
    let normed: Vec<Array> = blocks.iter().map(|blk| norm_depth_block(blk, unit_d)).collect::<Result<_>>()?;
    let cur_normed = norm_depth_block(cur, unit_d)?;
    depth_mix_normed(&normed, &cur_normed, cur.dtype(), query, mm)
}

/// Causal shortconv (`§3`): `past` `[B, K-1, C]` (`f32`), `cur` `[B, T, C]` (`dt`), optional
/// `dynamic` `[B, T, H_kv, K]` (`f32`); returns `(output [B, T, C] in dt, new_past [B, K-1, C] in f32)`.
pub fn shortconv(
    past: &Array,
    cur: &Array,
    w: &ShortConvWeight,
    dynamic: Option<&Array>,
) -> Result<(Array, Array)> {
    shortconv_mode(past, cur, w, dynamic, false)
}

/// As [`shortconv`], optionally using the fused Tier T1 Metal kernel (`fast = true` on GPU).
pub(crate) fn shortconv_mode(
    past: &Array,
    cur: &Array,
    w: &ShortConvWeight,
    dynamic: Option<&Array>,
    fast: bool,
) -> Result<(Array, Array)> {
    let &[b, t, c] = cur.shape() else {
        return Err(Error::InvalidArgument(format!("shortconv expects 3-D [B, T, C], got {:?}", cur.shape())));
    };
    let k = w.kernel;
    if c != w.channels || past.shape() != [b, k - 1, c] {
        return Err(Error::InvalidArgument(format!(
            "shortconv mismatch: past {:?}, cur {:?}, weight [{}, {k}]",
            past.shape(),
            cur.shape(),
            w.channels
        )));
    }
    let dt = cur.dtype();
    let n_eff = ((if dynamic.is_some() { 2 } else { 1 }) * k + 1) as f32;
    let scale_f32 = reference::ops::rsqrt(n_eff);
    let fits_u32 = b.checked_mul(t).and_then(|bt| bt.checked_mul(c)).is_some_and(|n| n <= u32::MAX as usize);
    if fast && cur.device() == Device::Gpu && fits_u32 {
        let h_kv = if let Some(dyn_taps) = dynamic {
            let &[db, dt_q, h_kv, dk] = dyn_taps.shape() else {
                return Err(Error::InvalidArgument(format!("dynamic conv taps must be 4-D, got {:?}", dyn_taps.shape())));
            };
            if db != b || dt_q != t || dk != k || h_kv == 0 || !c.is_multiple_of(h_kv) {
                return Err(Error::InvalidArgument(format!("dynamic conv taps {:?} do not fit cur {:?}", dyn_taps.shape(), cur.shape())));
            }
            h_kv as u32
        } else {
            0u32
        };
        let past_c = past.try_astype(Dtype::F32)?.try_contiguous()?;
        let cur_c = cur.try_contiguous()?;
        let mut ins = Vec::with_capacity(if dynamic.is_some() { 4 } else { 3 });
        ins.push(past_c.clone());
        ins.push(cur_c.clone());
        ins.push(w.w_kc.clone());
        if let Some(d) = dynamic {
            ins.push(d.try_astype(Dtype::F32)?.try_contiguous()?);
        }
        let y = Array::op(
            crate::array::Prim::FastShortConv { k: k as u32, h_kv, scale_bits: scale_f32.to_bits() },
            dt,
            vec![b, t, c],
            Device::Gpu,
            ins,
        )?;
        let km1 = k - 1;
        let new_past = if t >= km1 {
            cur_c.try_slice(1, t - km1, t)?.try_astype(Dtype::F32)?.try_contiguous()?
        } else {
            let cur32 = cur_c.try_astype(Dtype::F32)?;
            Array::try_concatenate(&[&past_c.try_slice(1, t, km1)?, &cur32], 1)?
        };
        return Ok((y, new_past));
    }
    let cur32 = cur.try_astype(Dtype::F32)?;
    let (rows, new_past) = if t == 1 {
        let mut r = Vec::with_capacity(k);
        for j in 0..k - 1 {
            r.push(past.try_slice(1, j, j + 1)?);
        }
        r.push(cur32.clone());
        let np = if k > 2 {
            Array::try_concatenate(&[&past.try_slice(1, 1, k - 1)?, &cur32], 1)?
        } else {
            cur32.clone()
        };
        (r, np)
    } else {
        let x = Array::try_concatenate(&[past, &cur32], 1)?; // [B, K - 1 + T, C]
        let np = x.try_slice(1, t, t + k - 1)?.try_contiguous()?;
        let r = (0..k).map(|j| x.try_slice(1, j, j + t)).collect::<Result<Vec<_>>>()?;
        (r, np)
    };
    let mut out = conv_of_rows(&rows, &w.taps, Dtype::F32)?;

    if let Some(dyn_taps) = dynamic {
        let &[db, dt_q, h_kv, dk] = dyn_taps.shape() else {
            return Err(Error::InvalidArgument(format!("dynamic conv taps must be 4-D, got {:?}", dyn_taps.shape())));
        };
        if db != b || dt_q != t || dk != k || h_kv == 0 || !c.is_multiple_of(h_kv) {
            return Err(Error::InvalidArgument(format!("dynamic conv taps {:?} do not fit cur {:?}", dyn_taps.shape(), cur.shape())));
        }
        let d_h = c / h_kv;
        for lag in 0..k {
            let off = k - 1 - lag;
            let win = rows[off].try_reshape(&[b, t, h_kv, d_h])?;
            let tap = dyn_taps.try_slice(3, lag, lag + 1)?;
            let term = win.try_binary(&tap, BinaryOp::Mul)?.try_reshape(&[b, t, c])?;
            out = out.try_binary(&term, BinaryOp::Add)?;
        }
    }

    let n_eff = ((if dynamic.is_some() { 2 } else { 1 }) * k + 1) as f32;
    let scale = Array::scalar(reference::ops::rsqrt(n_eff), cur.device())?;
    let y = cur32.try_binary(&out, BinaryOp::Add)?.try_binary(&scale, BinaryOp::Mul)?.try_astype(dt)?;
    Ok((y, new_past))
}

/// Cross-pass rank-`R` loop controller (`§6.3`): `(cur - forget * cur) + gain * message`.
pub fn loop_control(
    cur: &Array,
    message: &Array,
    ctrl: &Inkling2Controller,
    unit_d: &Array,
    mm: MatmulImpl,
) -> Result<Array> {
    let dt = cur.dtype();
    let cn = cur.try_astype(Dtype::F32)?.try_rms_norm(unit_d, MIX_RMS_EPS)?;
    let mn = message.try_astype(Dtype::F32)?.try_rms_norm(unit_d, MIX_RMS_EPS)?;
    let gate_in = Array::try_concatenate(&[&cn, &mn], -1)?.try_astype(dt)?;
    let h_r = ctrl.down.forward_with(&gate_in, mm)?;
    let gf = ctrl.gain_forget.forward_with(&h_r, mm)?;
    let [gain_pre, forget_pre] = gf.as_slice() else {
        return Err(Error::Internal("gain_forget yields two outputs".into()));
    };
    let gain = tanh_f32(&gain_pre.try_astype(Dtype::F32)?)?.try_astype(dt)?;
    let forget = tanh_f32(&forget_pre.try_astype(Dtype::F32)?)?.try_astype(dt)?;
    let kept = cur.try_binary(&forget.try_binary(cur, BinaryOp::Mul)?, BinaryOp::Sub)?;
    kept.try_binary(&gain.try_binary(message, BinaryOp::Mul)?, BinaryOp::Add)
}

/// Logarithmic position scaling table `tau` (`[1, T, 1, 1]` in `f32`) for positions `offset .. offset + t`.
pub(crate) fn tau_table(offset: u32, t: usize, floor: u32, alpha: f32, dev: Device) -> Result<Array> {
    let mut vals = Vec::with_capacity(t);
    for i in 0..t {
        let pos = offset.checked_add(u32::try_from(i).map_err(|_| Error::Unsupported("context beyond 2^32 tokens".into()))?)
            .ok_or_else(|| Error::Unsupported("context beyond 2^32 tokens".into()))?;
        vals.push(reference::inkling2::tau_pos(pos, floor, alpha));
    }
    Array::from_slice(&vals, &[1, t, 1, 1], dev)
}

/// Account for Inkling 2's 48 per-slot `f32` shortconv caches, rollback checkpoints, and tiled
/// relative-attention score/softmax scratch in [`KvEstimate`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn adjust_kv_estimate(
    est: &mut KvEstimate,
    ink: &Inkling2Extra,
    c: &Config,
    _dt: Dtype,
    device: Device,
    prompt: usize,
    context: usize,
    config: &KvCacheConfig,
    usage: KvUse,
) {
    let bucket = crate::alloc::bucket;
    let slots = ink.config.cache_slots();
    let k_hist = ink.config.shortconv_l_cache.saturating_sub(1);
    let c_sconv = ink.config.sconv_channels(c);
    let conv_buf = bucket(k_hist.saturating_mul(c_sconv).saturating_mul(4));
    let conv_total = slots.saturating_mul(conv_buf);

    est.bytes = est.bytes.saturating_add(conv_total);
    est.peak_bytes = est.peak_bytes.saturating_add(conv_total);
    if usage == KvUse::MultiTurn || config.chunk().is_some_and(|ch| prompt > ch) {
        est.checkpoint_bytes = est.checkpoint_bytes.saturating_add(conv_total);
        est.peak_bytes = est.peak_bytes.saturating_add(conv_total);
    }

    if device == Device::Gpu {
        let call = if usage == KvUse::MultiTurn { prompt.max(context.saturating_sub(prompt)) } else { prompt };
        let t_call = config.chunk().map_or(call, |ch| ch.min(call)).max(1);
        let max_vis = if ink.config.is_swa.iter().all(|&s| s) && ink.config.sliding_window > 0 {
            context.max(1).min(ink.config.sliding_window)
        } else {
            context.max(1)
        };
        let row_bytes = c.num_heads.saturating_mul(max_vis).saturating_mul(4).max(1);
        let max_buf = crate::context().map_or(usize::MAX, |ctx| ctx.max_buffer_length);
        let dec_cap = crate::eval::attention_decode_cap(max_buf);
        let qc = (dec_cap / row_bytes).clamp(1, t_call);
        let s = if slots == 0 { 0 } else { bucket(row_bytes.saturating_mul(qc)) };
        let total_scratch = s.saturating_add((256usize << 20).min(slots.saturating_sub(1).saturating_mul(s)));
        est.peak_bytes = est
            .peak_bytes
            .saturating_sub(est.attention_scratch_bytes)
            .saturating_add(total_scratch);
        est.attention_scratch_bytes = total_scratch;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_shortconv_matches_exact_static_and_dynamic() {
        let (b, c, k, h_kv) = (2usize, 16usize, 4usize, 4usize);
        let w_vals: Vec<f32> = (0..c * k).map(|i| ((i as f32) * 0.13).sin() * 0.4).collect();
        let w = Array::from_slice(&w_vals, &[c, k], Device::Gpu).unwrap_or_else(|_| unreachable!());
        let scw = ShortConvWeight::from_weight(&w).unwrap_or_else(|_| unreachable!());
        for t in [1usize, 7] {
            let p_vals: Vec<f32> = (0..b * (k - 1) * c).map(|i| ((i as f32) * 0.07).cos() * 0.5).collect();
            let c_vals: Vec<f32> = (0..b * t * c).map(|i| ((i as f32) * 0.11).sin() * 0.5).collect();
            let d_vals: Vec<f32> = (0..b * t * h_kv * k).map(|i| ((i as f32) * 0.19).cos() * 0.3).collect();
            let past = Array::from_slice(&p_vals, &[b, k - 1, c], Device::Gpu).unwrap_or_else(|_| unreachable!());
            let dyn_t = Array::from_slice(&d_vals, &[b, t, h_kv, k], Device::Gpu).unwrap_or_else(|_| unreachable!());
            for dt in [Dtype::F32, Dtype::BF16] {
                let cur = Array::from_slice(&c_vals, &[b, t, c], Device::Gpu)
                    .unwrap_or_else(|_| unreachable!())
                    .try_astype(dt)
                    .unwrap_or_else(|_| unreachable!());
                for with_dyn in [false, true] {
                    let dy = with_dyn.then_some(&dyn_t);
                    let (yf, pf) = shortconv_mode(&past, &cur, &scw, dy, true).unwrap_or_else(|_| unreachable!());
                    let (ye, pe) = shortconv_mode(&past, &cur, &scw, dy, false).unwrap_or_else(|_| unreachable!());
                    let yfv = yf.try_astype(Dtype::F32).unwrap_or_else(|_| unreachable!()).to_vec().unwrap_or_else(|_| unreachable!());
                    let yev = ye.try_astype(Dtype::F32).unwrap_or_else(|_| unreachable!()).to_vec().unwrap_or_else(|_| unreachable!());
                    let tol = if dt == Dtype::F32 { 1e-5 } else { 1e-2 };
                    for (a, b) in yfv.iter().zip(&yev) {
                        assert!((a - b).abs() <= tol, "t={t} dt={dt:?} dyn={with_dyn}: {a} vs {b}");
                    }
                    assert_eq!(pf.to_vec().unwrap_or_else(|_| unreachable!()), pe.to_vec().unwrap_or_else(|_| unreachable!()));
                }
            }
        }
    }
}
