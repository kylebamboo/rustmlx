//! Hybrid linear attention (`docs/FP_CONTRACT.md`): `Prim::GatedDeltaRule` (GDN scalar `alpha`
//! or KDA channel-wise `alpha`) and the Gated DeltaNet layer of Qwen3.5 (`docs/LINEAR_ATTENTION.md`).

use crate::alloc::Storage;
use crate::array::{Array, Prim, invalid};
use crate::layout::{Win, span};
use crate::json::Json;
use crate::nn::{Linear, Projections, Quantization, Weights};
use crate::{BinaryOp, CompareOp, Device, Dtype, Error, Result};
use kernels::GdrParams;
use kernels::metal::MTLSize;
use reference::linear_attention::{GdrDims, LANES, MAX_DK};
use std::sync::Arc;

/// Value columns per threadgroup (`RX_GDR_COLS`).
const GDR_COLS: usize = 4;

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
/// output buffer (the same grid: one simdgroup per value column).
pub(crate) fn encode_gpu((ctx, enc): (&kernels::Context, &crate::eval::NodeEncoder), prim: Prim, inputs: &[Array], ins: &[Arc<Storage>], out: &Storage) -> Result<usize> {
    let d = dims_of(inputs);
    let ne = d.dk.div_ceil(LANES);
    let name = if prim == Prim::GatedDeltaRuleVjp {
        "gdr_vjp_f32"
    } else if inputs[3].ndim() == 4 {
        "gdr_kda_f32"
    } else if d.t == 1 {
        "gdr_t1_f32"
    } else {
        "gdr_f32"
    };
    enc.set_pipeline(&*ctx.pipeline(&format!("{name}_e{ne}"))?);
    for (j, (a, s)) in inputs.iter().zip(ins).enumerate() {
        enc.set_buffer(j, s.buffer(), a.offset() * 4);
    }
    enc.set_buffer(inputs.len(), out.buffer(), 0);
    let u = |x| u32_of(x, "dimension");
    let params = GdrParams { b: u(d.b)?, t: u(d.t)?, hk: u(d.hk)?, hv: u(d.hv)?, dk: u(d.dk)?, dv: u(d.dv)? };
    enc.set_bytes(inputs.len() + 1, &params.to_bytes());
    enc.dispatch_threadgroups(MTLSize::new(d.dv.div_ceil(GDR_COLS), d.hv, d.b), MTLSize::x(GDR_COLS * LANES));
    Ok(1)
}

fn values(st: &Storage, a: &Array) -> Result<Vec<f32>> {
    let (lo, hi) = span(a.shape(), a.strides(), a.offset());
    let w = Win::new(st.read_bits_range(a.dtype(), lo, hi)?, lo);
    Ok((0..a.size()).map(|i| f32::from_bits(w[a.offset() + i])).collect()) // row-major inputs
}

/// CPU stream (the spec, executed directly): stored bits of `[state | y]` (or of the VJP's output).
pub(crate) fn run_cpu(prim: Prim, inputs: &[Array], ins: &[Arc<Storage>]) -> Result<Vec<u32>> {
    let d = dims_of(inputs);
    let vals = inputs.iter().zip(ins).map(|(a, s)| values(s, a)).collect::<Result<Vec<_>>>()?;
    if prim == Prim::GatedDeltaRuleVjp {
        return grad::run_cpu(&d, &vals);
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

// ---- the layer -------------------------------------------------------------------------------

/// The token mixer of one decoder layer.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum LayerKind {
    /// Softmax attention with the KV cache.
    Full,
    /// Gated DeltaNet (gated delta rule) with a recurrent state.
    Linear,
}

/// Qwen3.5 hybrid decoder (docs/LINEAR_ATTENTION.md): which layers are linear, their
/// hyper-parameters, and the full-attention layers' differences from Qwen3.
#[derive(Clone, Debug, PartialEq)]
pub struct HybridConfig {
    pub layer_types: Vec<LayerKind>,
    pub linear: crate::linear::LinearAttnConfig,
    /// Features rotated by RoPE: `head_dim * partial_rotary_factor` (the rest pass through).
    pub rotary_dim: usize,
    /// `q_proj` also yields a per-head output gate (`attn_output_gate`).
    pub attn_output_gate: bool,
    /// Decoder RMSNorm weights are stored zero-centred (applied as `1 + w`, in f32).
    pub zero_centred_norms: bool,
    /// Post-recurrence `ssm_norm` output gate is `sigmoid(z)` (`qwen4exp`) rather than `silu(z)` (`qwen35`).
    pub sigmoid_gate: bool,
}

/// The hybrid part of a text config: `None` for a config without linear layers; errors for
/// hybrids we do not support.
pub(crate) fn hybrid_from_json(t: &Json, head_dim: usize, num_layers: usize, has_moe: bool) -> Result<Option<HybridConfig>> {
    let mt = t.get("model_type").and_then(Json::as_str).unwrap_or("");
    if mt == "qwen3_next" {
        return Err(Error::Unsupported(format!("model_type {mt:?}: qwen3_next hybrid linear attention is not supported (docs/LINEAR_ATTENTION.md)")));
    }
    let Some(lt) = t.get("layer_types").filter(|l| !l.is_null()) else {
        if mt.starts_with("qwen3_5") {
            return Err(crate::nn::cfg_err(format!("model_type {mt:?} without layer_types")));
        }
        return Ok(None);
    };
    if !mt.starts_with("qwen3_5") {
        // transformers v5 writes layer_types for every model (e.g. all "full_attention"
        // for Qwen3): only a linear layer makes a hybrid, which we support for Qwen3.5 only
        if matches!(lt, Json::Array(a) if a.iter().any(|x| x.as_str() == Some("linear_attention"))) {
            return Err(Error::Unsupported(format!("linear_attention layers in a {mt:?} config: only Qwen3.5 (qwen3_5_text / qwen3_5_moe_text) hybrids are supported")));
        }
        return Ok(None);
    }
    let is_moe_type = mt.starts_with("qwen3_5_moe");
    if has_moe != is_moe_type {
        return Err(crate::nn::cfg_err(format!(
            "model_type {mt:?} disagrees with MoE expert keys (has_moe = {has_moe})"
        )));
    }
    let arr = match lt {
        Json::Array(a) => a,
        _ => return Err(crate::nn::cfg_err("layer_types is not a list")),
    };
    let layer_types = arr
        .iter()
        .map(|x| match x.as_str() {
            Some("linear_attention") => Ok(LayerKind::Linear),
            Some("full_attention") => Ok(LayerKind::Full),
            other => Err(Error::Unsupported(format!("layer type {other:?}"))),
        })
        .collect::<Result<Vec<_>>>()?;
    if layer_types.len() != num_layers {
        return Err(crate::nn::cfg_err(format!("{} layer_types for {num_layers} layers", layer_types.len())));
    }
    let int = |k: &str| t.get(k).and_then(Json::as_u64).and_then(|v| usize::try_from(v).ok()).ok_or_else(|| crate::nn::cfg_err(format!("missing integer {k}")));
    let linear = crate::linear::LinearAttnConfig {
        num_k_heads: int("linear_num_key_heads")?,
        num_v_heads: int("linear_num_value_heads")?,
        k_head_dim: int("linear_key_head_dim")?,
        v_head_dim: int("linear_value_head_dim")?,
        conv_kernel: int("linear_conv_kernel_dim")?,
    };
    let l = &linear;
    if l.num_k_heads == 0 || !l.num_v_heads.is_multiple_of(l.num_k_heads) || l.k_head_dim == 0 || l.k_head_dim > reference::linear_attention::MAX_DK || l.v_head_dim == 0 || l.conv_kernel == 0 {
        return Err(Error::Unsupported(format!("linear attention {l:?}: need Hv % Hk == 0, 1 <= Dk <= {}, Dv >= 1, kernel >= 1", reference::linear_attention::MAX_DK)));
    }
    // the config's value (null = absent), else the table's for qwen3_5 (0.25); shared validator
    let rotary_dim = crate::rope::rotary_dim(head_dim, crate::rope::resolve_partial_factor(t)?)?;
    let attn_output_gate = t.get("attn_output_gate").and_then(Json::as_bool).unwrap_or(true);
    Ok(Some(HybridConfig { layer_types, linear, rotary_dim, attn_output_gate, zero_centred_norms: true, sigmoid_gate: false }))
}

/// Gated DeltaNet hyper-parameters (`linear_*` keys of a Qwen3.5 text config).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinearAttnConfig {
    pub num_k_heads: usize,
    pub num_v_heads: usize,
    pub k_head_dim: usize,
    pub v_head_dim: usize,
    pub conv_kernel: usize,
}

impl LinearAttnConfig {
    /// Conv channels: q, k and v of every head (2·Hk·Dk + Hv·Dv).
    pub fn conv_dim(&self) -> usize {
        2 * self.num_k_heads * self.k_head_dim + self.num_v_heads * self.v_head_dim
    }
}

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
    /// `Some(Hk)`: `out`'s input columns are in llama.cpp's tiled value-head order (a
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
        // is not re-read T times across T*80 half-occupied threadgroups.
        if (state.is_some() || mm == crate::MatmulImpl::Fast)
            && crate::eval::params::use_gdn_fused_decode(b, t)
            && lora.iter().all(Option::is_none)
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
            let out_tiled_hk = self.out_tiled.filter(|&k| k > 0 && hv.is_multiple_of(k)).unwrap_or(0);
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
            let out = self.out.forward_with(&post, mm)?;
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
        let g_flat = crate::lora::scale_input(&g.try_reshape(&[b, t, nv])?, lora[4])?;
        let g = g_flat.try_reshape(&[b, t, hv, dv])?;
        let mut gt = g.clone();
        if let Some(hk) = self.out_tiled.filter(|&k| k > 0 && hv.is_multiple_of(k)) {
            // grouped head g * R + r -> tiled position r * Hk + g
            gt = g.try_reshape(&[b, t, hk, hv / hk, dv])?.try_transpose(&[0, 1, 3, 2, 4])?.try_contiguous()?;
        }
        let out = self.out.forward_with(&gt.try_reshape(&[b, t, nv])?, mm)?;
        // out_proj's adapter reads the Hugging Face head order (the base reads the file's)
        let [out] = crate::lora::adapt_all(vec![out], &g_flat, &lora[4..])?.try_into().map_err(|_| Error::Internal("out_proj yields one output".into()))?;
        Ok((out, LinearState { conv: conv_next, s: s1 }, step_states, lazy_keep))
    }
}

impl crate::kvcache::KvEstimate {
    /// Adds the linear-attention layers' recurrent states: `bytes` stored (constant in the
    /// context), `checkpoint` (the pre-call states a chunked call holds for its rollback) and
    /// `transient` (one multi-token call's state buffers), each to its field and to the peak.
    pub fn with_linear_states(mut self, bytes: usize, checkpoint: usize, transient: usize) -> crate::kvcache::KvEstimate {
        self.bytes = self.bytes.saturating_add(bytes);
        self.checkpoint_bytes = self.checkpoint_bytes.saturating_add(checkpoint);
        self.transient_bytes = self.transient_bytes.saturating_add(transient);
        self.peak_bytes = self.peak_bytes.saturating_add(bytes).saturating_add(checkpoint).saturating_add(transient);
        self
    }
}

/// Layer `i`'s mixer kind under `config` (a format error past the end of `layer_types`).
pub(crate) fn layer_kind(config: &crate::nn::Config, i: usize) -> Result<LayerKind> {
    match &config.hybrid {
        Some(h) => h.layer_types.get(i).copied().ok_or_else(|| Error::Format(format!("{} layer_types for {} layers", h.layer_types.len(), config.num_layers))),
        None => Ok(LayerKind::Full),
    }
}

/// How `LlamaModel::forward_in` runs: as a call of its own, or as one chunk of a chunked call,
/// which holds the call's checkpoint (the chunk is not atomic by itself) and passes the call's
/// end as dynamic NTK RoPE's L.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Call {
    Own,
    Chunk { rope_end: u64 },
}

impl Call {
    /// Dynamic NTK's L for `hidden` (`None`: offset + T).
    pub(crate) fn rope_len(self) -> Option<u64> {
        match self {
            Call::Own => None,
            Call::Chunk { rope_end } => Some(rope_end),
        }
    }
}

/// A hybrid's multi-token call of `t` tokens that runs as one chunk at the top level
/// (`atomic = Some(t)`) builds and evaluates its logits with the new linear states inside
/// `forward`, so it is atomic: a one-chunk checkpoint, rolled back on any error. Otherwise `run`
/// just builds the lazy logits (decode steps; a chunked call's chunks, under its checkpoint).
pub(crate) fn atomic_call(cache: &mut crate::kvcache::KvCache, atomic: Option<usize>, run: impl FnOnce(&mut crate::kvcache::KvCache) -> Result<Array>) -> Result<Array> {
    let Some(t) = atomic else { return run(cache) };
    let ck = cache.checkpoint_chunk(t)?;
    let out = run(cache).and_then(|y| eval_with_states(&y, cache).map(|()| y));
    if out.is_err() {
        cache.rollback(ck);
    }
    out
}

/// Evaluate `y` with every array `cache` holds (a multi-token call's new linear states are not
/// inputs of its logits; left pending they would pin each layer's conv input and `[S | y]`).
pub(crate) fn eval_with_states(y: &Array, cache: &crate::kvcache::KvCache) -> Result<()> {
    let mut roots = cache.arrays();
    if let Some(ref hc) = cache.qwen4_last_res_hc {
        roots.push(hc);
    }
    roots.push(y);
    crate::eval(&roots)
}

/// `LlamaModel::kv_estimate`: KV rows for the full-attention layers only (activations in the
/// embedding's dtype), plus the linear layers' states ([`state_estimate`]).
pub(crate) fn kv_estimate(m: &crate::nn::LlamaModel, prompt: usize, context: usize, config: &crate::kvcache::KvCacheConfig, usage: crate::kvcache::KvUse) -> crate::kvcache::KvEstimate {
    let c = &m.config;
    let layers = m.inkling2.as_ref().map_or_else(|| m.layers.iter().filter(|l| l.attn().is_some()).count(), |ink| ink.config.cache_slots());
    let dt = m.activation_dtype();
    let dims = crate::kvcache::KvDims { layers, heads: c.num_heads, kv_heads: c.num_kv_heads, head_dim: c.head_dim, dt, device: m.device, attn: m.attn_impl };
    let mut est = crate::kvcache::estimate(&dims, prompt, context, config, usage);
    if let Some(q4) = &m.qwen4 {
        crate::qwen4::adjust_kv_estimate(&mut est, q4, c, dt, prompt, context, config, usage);
    }
    if let Some(ink) = &m.inkling2 {
        crate::inkling2::adjust_kv_estimate(&mut est, ink, c, dt, m.device, prompt, context, config, usage);
    }
    if let Some(g4) = &m.gemma4 {
        crate::gemma4::adjust_kv_estimate(&mut est, g4, c, dt, m.device, m.attn_impl, prompt, context, config, usage);
    }
    if let Some(ds) = &m.deepseek2 {
        crate::deepseek2::adjust_kv_estimate(&mut est, ds, dt, context, config);
    }
    if let Some(l4) = &m.llama4
        && l4.config.attn_chunk_size > 0
        && context > l4.config.attn_chunk_size
        && config.store_dt(dt) != dt
    {
        let span = l4.config.attn_chunk_size;
        let widen = 2usize.saturating_mul(crate::alloc::bucket(c.num_kv_heads.saturating_mul(span).saturating_mul(c.head_dim).saturating_mul(dt.size())));
        est.transient_bytes = est.transient_bytes.saturating_add(widen);
        est.peak_bytes = est.peak_bytes.saturating_add(widen);
    }
    let Some((b, ck, tr)) = state_estimate(m, dt, prompt, context, config, usage) else { return est };
    // a later unchunked multi-token call is atomic on a hybrid too: on the CPU stream in window
    // mode its checkpoint holds the whole KV stores (at most what they store), not only a
    // chunked call's
    if usage == crate::kvcache::KvUse::MultiTurn && config.window.is_some() && m.device == crate::Device::Cpu {
        let extra = est.bytes.saturating_sub(est.checkpoint_bytes);
        est.checkpoint_bytes = est.checkpoint_bytes.saturating_add(extra);
        est.peak_bytes = est.peak_bytes.saturating_add(extra);
    }
    est.with_linear_states(b, ck, tr)
}

/// The activation dtype of a model whose embedding is `l` (the weights' dtype; f32 for GGUF).
pub(crate) fn activation_dtype(l: &Linear) -> Dtype {
    match l {
        Linear::Dense { w, .. } => w.dtype(),
        Linear::Quantized { scales, .. } => scales.dtype(),
        Linear::Gguf { .. } => Dtype::F32,
    }
}

pub(crate) mod batch_t1;
pub(crate) mod fused_t1;
mod spec;
pub(crate) use spec::state_estimate;

pub mod grad;

#[cfg(test)]
mod tests;
