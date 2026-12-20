//! Hybrid linear attention (`docs/FP_CONTRACT.md`): `Prim::GatedDeltaRule` (GDN scalar `alpha`
//! or KDA channel-wise `alpha`) and the Gated DeltaNet layer of Qwen3.5 (`docs/LINEAR_ATTENTION.md`).

use crate::array::{Array, invalid};
use crate::nn::{Linear, Projections, Quantization, Weights};
use crate::{BinaryOp, CompareOp, Device, Dtype, Error, Result};

/// Recurrent state of one linear-attention layer for one batch of sequences: the conv
/// window (the last K-1 projected inputs, [B, K-1, C], activation dtype) and the delta-rule
/// state S ([B, Hv, Dv, Dk], f32).
#[derive(Clone)]
pub struct LinearState {
    pub conv: Array,
    pub s: Array,
}

/// One Gated DeltaNet layer (`linear_attn` of a Qwen3.5 decoder layer).
pub struct GatedDeltaNet {
    /// in_proj_qkv, in_proj_z, in_proj_b, in_proj_a (stacked when possible).
    pub proj: Projections,
    /// Depthwise conv weight [C, K] (activation dtype): [`GatedDeltaNet::conv_w`], set only
    /// through [`GatedDeltaNet::set_conv_w`], which rebuilds the taps.
    pub(crate) conv_w: Array,
    /// Original file shape of `conv1d.weight` (`[C, 1, K]`, `[C, K, 1]`, or `[C, K]`) for export.
    pub(crate) conv_file_shape: Vec<usize>,
    /// Derived: its taps widened to f32 once ([`conv_taps`]); what `forward` reads.
    pub(crate) conv_taps: Vec<Array>,
    /// Stored `dt_bias` before widening (`[Hv]`, file dtype), and its widened f32 runtime view.
    pub(crate) dt_bias_raw: Array,
    /// `dt_bias` widened to f32 [Hv].
    pub dt_bias: Array,
    /// Stored `A_log` (`[Hv]`, file dtype) when loaded from Hugging Face `A_log` (`None` for GGUF `A`).
    pub(crate) a_log: Option<Array>,
    /// `A = -exp(f32(A_log))` [Hv], f32, computed at load.
    pub neg_a: Array,
    /// Gated RMSNorm weight [Dv] (plain, not zero-centred) and a ones vector of the same dtype.
    pub norm_w: Array,
    pub ones: Array,
    /// Precomputed `[1, 1, 2 * Hk, 1]` `F32` `[rsqrt(Dk); Hk | 1.0; Hk]` for `B=1, T=1` batched `qk` L2 norm.
    pub(crate) qk_scale: Array,
    pub out: Linear,
    pub cfg: LinearAttnConfig,
    pub eps: f32,
    /// `Some(Hk)`: `out`'s input columns are in the GGUF reference's tiled value-head order (a
    /// block-quantised GGUF `ssm_out`, whose columns cannot be moved), so the heads are put in
    /// that order before it (a bit copy). `None`: Hugging Face order.
    pub out_tiled: Option<usize>,
    /// Post-recurrence gated RMSNorm uses `sigmoid(z)` (`qwen4exp`) instead of `silu(z)` (`qwen35`).
    pub sigmoid_gate: bool,
}

/// `x / (1 + exp(-x))` on an f32 array (each op rounded once).
pub fn silu_f32(x: &Array) -> Result<Array> {
    let one = Array::scalar(1.0, x.device())?;
    let d = one.try_binary(&x.try_neg()?.try_exp()?, BinaryOp::Add)?;
    x.try_binary(&d, BinaryOp::Div)
}

/// `1 / (1 + exp(-x))` on an f32 array.
pub fn sigmoid_f32(x: &Array) -> Result<Array> {
    let one = Array::scalar(1.0, x.device())?;
    let d = one.try_binary(&x.try_neg()?.try_exp()?, BinaryOp::Add)?;
    one.try_binary(&d, BinaryOp::Div)
}

/// `where(x > 20, x, log(1 + exp(x)))` on an f32 array (PyTorch's threshold).
pub fn softplus_f32(x: &Array) -> Result<Array> {
    let dev = x.device();
    let big = x.try_compare(&Array::scalar(20.0, dev)?, CompareOp::Gt)?;
    let l = Array::scalar(1.0, dev)?.try_binary(&x.try_exp()?, BinaryOp::Add)?.try_log()?;
    Array::try_where(&big, x, &l)
}

/// L2 norm over the last axis of an f32 array: `x * rsqrt(tree_sum(x * x) + eps)`.
pub fn l2_normalize_f32(x: &Array, eps: f32) -> Result<Array> {
    let mut keep = x.shape().to_vec();
    if let Some(l) = keep.last_mut() {
        *l = 1;
    }
    let s = x.try_binary(x, BinaryOp::Mul)?.try_sum(-1)?.try_reshape(&keep)?;
    let r = s.try_binary(&Array::scalar(eps, x.device())?, BinaryOp::Add)?.try_rsqrt()?;
    x.try_binary(&r, BinaryOp::Mul)
}

/// Depthwise causal conv over time (docs/FP_CONTRACT.md, step 2): `xp` [B, K-1+T, C] (the
/// previous window then the new rows), `w` [C, K]; returns [B, T, C] in xp's dtype:
/// `R(((x_0 w_0 + x_1 w_1) + x_2 w_2) + ...)` in f32, products and sums rounded separately.
pub fn causal_conv(xp: &Array, w: &Array) -> Result<Array> {
    let kk = w.shape()[1];
    let t = xp.shape()[1] + 1 - kk;
    let taps = conv_taps(w)?;
    let rows = (0..kk).map(|j| xp.try_slice(1, j, j + t)).collect::<Result<Vec<_>>>()?;
    conv_of_rows(&rows, &taps, xp.dtype())
}

/// The conv weight's taps widened to f32 (`f32(w[:, j])`, [C] each, row-major): exact, so
/// computing them once at load gives the bits `causal_conv` computes per call.
pub(crate) fn conv_taps(w: &Array) -> Result<Vec<Array>> {
    (0..w.shape()[1]).map(|j| w.try_slice(1, j, j + 1)?.try_reshape(&[w.shape()[0]])?.try_astype(Dtype::F32)?.try_contiguous()).collect()
}

/// `causal_conv` given the K input windows (`rows[j]` = rows j..j+T of `[window | new rows]`,
/// [B, T, C]) and the f32 taps: the same ops in the same order.
pub(crate) fn conv_of_rows(rows: &[Array], taps: &[Array], dt: Dtype) -> Result<Array> {
    let mut acc: Option<Array> = None;
    for (x, wj) in rows.iter().zip(taps) {
        let p = x.try_astype(Dtype::F32)?.try_binary(wj, BinaryOp::Mul)?;
        acc = Some(match acc {
            None => p,
            Some(a) => a.try_binary(&p, BinaryOp::Add)?,
        });
    }
    acc.ok_or_else(|| invalid("conv with kernel size 0".into()))?.try_astype(dt)
}

impl GatedDeltaNet {
    /// `{prefix}.in_proj_{qkv,z,b,a}`, `conv1d.weight` ([C, 1, K] or [C, K, 1]), `dt_bias`,
    /// `A_log` (or `A` = -exp(A_log) as GGUF files store it), `norm.weight`, `out_proj`.
    pub fn load(w: &Weights, prefix: &str, cfg: &LinearAttnConfig, eps: f32, quant: Option<&Quantization>) -> Result<GatedDeltaNet> {
        let lin = |n: &str| Linear::load(w, &format!("{prefix}.{n}"), quant);
        let (c, hv, dv) = (cfg.conv_dim(), cfg.num_v_heads, cfg.v_head_dim);
        let parts = vec![lin("in_proj_qkv")?, lin("in_proj_z")?, lin("in_proj_b")?, lin("in_proj_a")?];
        let want = [c, hv * dv, hv, hv];
        if let Some((i, p)) = parts.iter().enumerate().find(|(i, p)| p.out_features() != want[*i]) {
            return Err(Error::Format(format!("{prefix}: projection {i} has {} outputs, the config needs {}", p.out_features(), want[i])));
        }
        let cw = w.get(&format!("{prefix}.conv1d.weight"))?;
        let k = cfg.conv_kernel;
        if k == 0 {
            return Err(Error::Format(format!("{prefix}: conv kernel size 0")));
        }
        if cw.size() != c * k || cw.shape().first() != Some(&c) || !(cw.shape() == [c, 1, k] || cw.shape() == [c, k, 1] || cw.shape() == [c, k]) {
            return Err(Error::Format(format!("{prefix}.conv1d.weight is {:?}, expected [{c}, 1, {k}]", cw.shape())));
        }
        let vec_of = |n: &str, len: usize| -> Result<Array> {
            let a = w.get(&format!("{prefix}.{n}"))?;
            if a.shape() != [len] {
                return Err(Error::Format(format!("{prefix}.{n} is {:?}, expected [{len}]", a.shape())));
            }
            Ok(a)
        };
        let norm_w = vec_of("norm.weight", dv)?;
        // the usual activation dtype; `forward` builds the ones in another if the activations differ
        let dt = match &parts[0] {
            Linear::Dense { w, .. } => w.dtype(),
            Linear::Quantized { scales, .. } => scales.dtype(),
            Linear::Gguf { .. } => Dtype::F32,
        };
        let dt_bias_raw = vec_of("dt_bias", hv)?;
        let dt_bias = dt_bias_raw.try_astype(Dtype::F32)?;
        let (a_log, neg_a) = match w.contains(&format!("{prefix}.A")) {
            true => (None, vec_of("A", hv)?.try_astype(Dtype::F32)?),
            false => {
                let raw = vec_of("A_log", hv)?;
                let na = raw.try_astype(Dtype::F32)?.try_exp()?.try_neg()?;
                (Some(raw), na)
            }
        };
        let ones = Array::scalar(1.0, norm_w.device())?.try_astype(dt)?.try_broadcast_to(&[dv])?.try_contiguous()?;
        let mut qk_sv = vec![reference::ops::rsqrt(cfg.k_head_dim as f32); cfg.num_k_heads];
        qk_sv.resize(2 * cfg.num_k_heads, 1.0);
        let qk_scale = Array::from_slice(&qk_sv, &[1, 1, 2 * cfg.num_k_heads, 1], norm_w.device())?;
        let conv_file_shape = cw.shape().to_vec();
        let conv_w = cw.try_reshape(&[c, k])?.try_contiguous()?;
        let conv_taps = conv_taps(&conv_w)?;
        let mut held = vec![&dt_bias_raw, &dt_bias, &neg_a, &ones, &qk_scale, &conv_w];
        if let Some(al) = &a_log {
            held.push(al);
        }
        held.extend(&conv_taps);
        crate::eval(&held)?;
        Ok(GatedDeltaNet {
            proj: Projections::new(parts)?,
            conv_w,
            conv_file_shape,
            conv_taps,
            dt_bias_raw,
            dt_bias,
            a_log,
            neg_a,
            norm_w,
            ones,
            qk_scale,
            out: lin("out_proj")?,
            cfg: cfg.clone(),
            eps,
            out_tiled: None,
            sigmoid_gate: false,
        })
    }

    /// The depthwise conv weight [C, K].
    pub fn conv_w(&self) -> &Array {
        &self.conv_w
    }

    /// Replace the conv weight ([C, K], any float dtype, on the layer's device), stored
    /// contiguous and evaluated with its rebuilt taps (as `load`). Unchanged on an error.
    pub fn set_conv_w(&mut self, w: Array) -> Result<()> {
        let (want, dev) = ([self.cfg.conv_dim(), self.cfg.conv_kernel], self.conv_w.device());
        if w.shape() != want || !w.dtype().is_float() || w.device() != dev {
            return Err(invalid(format!("conv weight {:?} {:?} on {:?}, expected {want:?} float on {dev:?}", w.shape(), w.dtype(), w.device())));
        }
        let w = w.try_contiguous()?;
        let taps = conv_taps(&w)?;
        crate::eval(&std::iter::once(&w).chain(&taps).collect::<Vec<_>>())?;
        (self.conv_w, self.conv_taps) = (w, taps);
        Ok(())
    }

    /// A zero state for `b` sequences: conv window of `dtype`, S in f32.
    pub fn zero_state(&self, b: usize, dtype: Dtype, device: Device) -> Result<LinearState> {
        let cfg = &self.cfg;
        let zeros = |shape: &[usize], dt: Dtype| Array::scalar(0.0, device)?.try_astype(dt)?.try_broadcast_to(shape)?.try_contiguous();
        Ok(LinearState {
            conv: zeros(&[b, cfg.conv_kernel.saturating_sub(1), cfg.conv_dim()], dtype)?,
            s: zeros(&[b, cfg.num_v_heads, cfg.v_head_dim, cfg.k_head_dim], Dtype::F32)?,
        })
    }

    /// The layer on `h` [B, T, D] after `state` (`None`: from the start). Returns the output
    /// [B, T, D] and the state after the T tokens.
    pub fn forward(&self, h: &Array, state: Option<&LinearState>) -> Result<(Array, LinearState)> {
        self.forward_adapted_with(h, state, &[None; 5], crate::MatmulImpl::Exact)
    }

    /// [`GatedDeltaNet::forward`] with LoRA adapters on in_proj_qkv, in_proj_z, in_proj_b,
    /// in_proj_a and out_proj (in that order; docs/FP_CONTRACT_LINEAR_ATTENTION_GRAD.md, "LoRA on
    /// hybrid models"). With none it is `forward`'s graph.
    pub fn forward_adapted(&self, h: &Array, state: Option<&LinearState>, lora: &[Option<&crate::lora::LoraLayer>; 5]) -> Result<(Array, LinearState)> {
        self.forward_adapted_with(h, state, lora, crate::MatmulImpl::Exact)
    }

    pub fn forward_adapted_with(
        &self,
        h: &Array,
        state: Option<&LinearState>,
        lora: &[Option<&crate::lora::LoraLayer>; 5],
        mm: crate::MatmulImpl,
    ) -> Result<(Array, LinearState)> {
        self.forward_adapted_spec(h, state, lora, mm, false)
            .map(|(o, st, _, _)| (o, st))
    }

    #[allow(clippy::type_complexity)]
    pub(crate) fn forward_adapted_spec(
        &self,
        h: &Array,
        state: Option<&LinearState>,
        lora: &[Option<&crate::lora::LoraLayer>; 5],
        mm: crate::MatmulImpl,
        capture_steps: bool,
    ) -> Result<(Array, LinearState, Vec<LinearState>, Vec<Array>)> {
        let cfg = &self.cfg;
        let (b, t) = (h.shape()[0], h.shape()[1]);
        let (hk, hv, dk, dv, kk) = (cfg.num_k_heads, cfg.num_v_heads, cfg.k_head_dim, cfg.v_head_dim, cfg.conv_kernel);
        let dt = h.dtype();
        let ys = crate::lora::adapt_all(self.proj.forward_with(h, mm)?, h, &lora[..4])?;
        let [qkv, z, bl, al] = ys.as_slice() else { return Err(Error::Internal("linear attention projections yield four outputs".into())) };
        let zero;
        let st = match state {
            Some(s) => s,
            None => {
                zero = self.zero_state(b, dt, h.device())?;
                &zero
            }
        };
        // Fused B=1, T<=8 GDN fast path (0-ULP T2): collapses 10-15 non-projection dispatches per
        // GDN layer into 3 (`gdn_pre_t1`, `gdr`, `gdn_post_norm_t1`) for cached decode (T=1) and
        // MTP verify (T<=8). Large prefill chunks (T>8) stay on the bulk prefill path so `conv_w`
        // is not re-read T times across T*80 half-occupied threadgroups. LoRA on the input
        // projections is already in `qkv`/`z`/`bl`/`al`; with one on out_proj the kernel emits the
        // Hugging Face head order and the adapted projection runs as on the unfused path.
        if (state.is_some() || mm == crate::MatmulImpl::Fast)
            && crate::eval::params::use_gdn_fused_decode(b, t)
            && self.conv_w.dtype() == dt
            && st.conv.dtype() == dt
            && qkv.dtype() == dt
            && bl.dtype() == dt
            && al.dtype() == dt
            && z.dtype() == dt
            && self.dt_bias.dtype() == Dtype::F32
            && self.neg_a.dtype() == Dtype::F32
            && (self.norm_w.dtype() == dt || self.norm_w.dtype() == Dtype::F32)
            && dk <= 256
            && kk >= 1
        {
            let out_tiled_hk = match lora[4] {
                Some(_) => 0,
                None => self.out_tiled.filter(|&k| k > 0 && hv.is_multiple_of(k)).unwrap_or(0),
            };
            let (post, conv_next, s1, steps, lazy_keep) = fused_t1::forward_t1_fused(
                &st.conv,
                qkv,
                &self.conv_w,
                bl,
                al,
                &self.dt_bias,
                &self.neg_a,
                &st.s,
                &self.norm_w,
                z,
                hk,
                hv,
                dk,
                dv,
                kk,
                out_tiled_hk,
                self.sigmoid_gate,
                self.eps,
                capture_steps,
            )?;
            let out = match lora[4] {
                Some(_) => self.out_adapted(&post, b, t, lora[4], mm)?,
                None => self.out.forward_with(&post, mm)?,
            };
            return Ok((out, LinearState { conv: conv_next, s: s1 }, steps, lazy_keep));
        }
        // conv over [previous window | new rows], then SiLU; the next window is the last K-1 rows
        let xp = Array::try_concatenate(&[&st.conv, qkv], 1)?;
        let rows = (0..kk).map(|j| xp.try_slice(1, j, j + t)).collect::<Result<Vec<_>>>()?;
        let c = conv_of_rows(&rows, &self.conv_taps, dt)?;
        let conv_next = xp.try_slice(1, t, t + kk - 1)?.try_copy()?;
        let u = silu_f32(&c.try_astype(Dtype::F32)?)?.try_astype(dt)?;
        let split = |lo: usize, n: usize, heads: usize, hd: usize| -> Result<Array> { u.try_slice(-1, lo, lo + n)?.try_reshape(&[b, t, heads, hd]) };
        let (nk, nv) = (hk * dk, hv * dv);
        let (q, k) = if b == 1 && t == 1 {
            let qk = l2_normalize_f32(&split(0, 2 * nk, 2 * hk, dk)?.try_astype(Dtype::F32)?, 1e-6)?
                .try_binary(&self.qk_scale.on(h.device()), BinaryOp::Mul)?;
            (qk.try_slice(2, 0, hk)?, qk.try_slice(2, hk, 2 * hk)?)
        } else {
            let q = l2_normalize_f32(&split(0, nk, hk, dk)?.try_astype(Dtype::F32)?, 1e-6)?;
            let scale = Array::scalar(reference::ops::rsqrt(dk as f32), h.device())?;
            let q = q.try_binary(&scale, BinaryOp::Mul)?;
            let k = l2_normalize_f32(&split(nk, nk, hk, dk)?.try_astype(Dtype::F32)?, 1e-6)?;
            (q, k)
        };
        let v = split(2 * nk, nv, hv, dv)?.try_astype(Dtype::F32)?;
        let beta = sigmoid_f32(&bl.try_astype(Dtype::F32)?)?.try_astype(dt)?.try_astype(Dtype::F32)?;
        let x = al.try_astype(Dtype::F32)?.try_binary(&self.dt_bias, BinaryOp::Add)?;
        let alpha = self.neg_a.try_binary(&softplus_f32(&x)?, BinaryOp::Mul)?.try_exp()?;
        let (s1, y, step_states) =
            spec::gdr_with_steps(&xp, kk, &q, &k, &v, &alpha, &beta, &st.s, t, capture_steps)?;
        let lazy_keep = if capture_steps && t > 1 {
            vec![xp, q, k, v, alpha, beta]
        } else {
            Vec::new()
        };
        let o = y.try_astype(dt)?;
        let ones = if self.ones.dtype() == dt { self.ones.clone() } else { Array::scalar(1.0, o.device())?.try_astype(dt)?.try_broadcast_to(&[dv])? };
        let n = o.try_rms_norm(&ones, self.eps)?;
        // w · n in the promoted dtype (HF/PyTorch): rounded to dt for a dt weight, kept in f32
        // for an f32 weight (the published checkpoints store this weight in f32)
        let m = if self.norm_w.dtype() == Dtype::F32 {
            n.try_astype(Dtype::F32)?.try_binary(&self.norm_w, BinaryOp::Mul)?
        } else {
            n.try_binary(&self.norm_w, BinaryOp::Mul)?.try_astype(Dtype::F32)?
        };
        let zf = z.try_reshape(&[b, t, hv, dv])?.try_astype(Dtype::F32)?;
        let gate = if self.sigmoid_gate { sigmoid_f32(&zf)? } else { silu_f32(&zf)? };
        let g = m.try_binary(&gate, BinaryOp::Mul)?.try_astype(dt)?;
        let out = self.out_adapted(&g.try_reshape(&[b, t, nv])?, b, t, lora[4], mm)?;
        Ok((out, LinearState { conv: conv_next, s: s1 }, step_states, lazy_keep))
    }

    /// out_proj (with its adapter `lora`) on the gated output `g` [B, T, Hv * Dv] in the Hugging
    /// Face head order: the base reads the file's (possibly tiled) order, the adapter the HF one.
    fn out_adapted(&self, g: &Array, b: usize, t: usize, lora: Option<&crate::lora::LoraLayer>, mm: crate::MatmulImpl) -> Result<Array> {
        let (hv, dv) = (self.cfg.num_v_heads, self.cfg.v_head_dim);
        let g_flat = crate::lora::scale_input(g, lora)?;
        let g = g_flat.try_reshape(&[b, t, hv, dv])?;
        let mut gt = g.clone();
        if let Some(hk) = self.out_tiled.filter(|&k| k > 0 && hv.is_multiple_of(k)) {
            // grouped head g * R + r -> tiled position r * Hk + g
            gt = g.try_reshape(&[b, t, hk, hv / hk, dv])?.try_transpose(&[0, 1, 3, 2, 4])?.try_contiguous()?;
        }
        let out = self.out.forward_with(&gt.try_reshape(&[b, t, hv * dv])?, mm)?;
        let [out] = crate::lora::adapt_all(vec![out], &g_flat, &[lora])?.try_into().map_err(|_| Error::Internal("out_proj yields one output".into()))?;
        Ok(out)
    }
}

mod config;
mod hybrid;
mod prim;
pub use config::{HybridConfig, LayerKind, LinearAttnConfig};
pub(crate) use config::{hybrid_from_json, layer_kind};
pub(crate) use hybrid::{Call, activation_dtype, atomic_call, kv_estimate};
pub(crate) use prim::{encode_gpu, run_cpu, values};

pub(crate) mod batch_t1;
pub(crate) mod fused_t1;
mod spec;
pub(crate) use spec::state_estimate;

pub mod grad;

#[cfg(test)]
mod tests;
