//! Neural-network primitive constructors: SwiGLU, softmax, norms, matmul, RoPE, and attention.

use super::{Array, AttnMask, Dtype, Prim, invalid, or_panic};
use crate::layout::{broadcast_shapes, collapse_batch, kv_head_stride};
use kernels::metal::{Error, Result};

/// Most rows (`B * T`) a fused norm pair takes; more rows (prefill) keep the separate ops.
pub(crate) const FAST_NORM_PAIR_MAX_ROWS: usize = 16;

/// Top-level execution precision tier (`--exact` / `--t2` vs default fast production inference).
///
/// - [`ExecMode::Fast`] (Tier T1): uses Apple Silicon hardware matrix units (`simdgroup_matrix`
///   8x8, and future Metal-4 tensor ops) with fast rounding/reduction. Default for production
///   inference CLIs (`serve`, `generate`, `long-context`, `bench-*`, `eval-ppl`).
/// - [`ExecMode::Exact`] (Tier T2): pure-FMA, fixed-order, `fp contract(off)` kernels
///   guaranteeing `0-ULP` `GPU == CPU` bit-identity with `reference::ops`. Default for low-level
///   library APIs, training (`lora-train`, `dpo-train`, `full-train`, `imatrix`), and tests.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum ExecMode {
    Fast,
    #[default]
    Exact,
}

/// Dense/GGUF matrix-multiply implementation (`LlamaModel::matmul_impl`, `--matmul exact|split-k`):
/// [`MatmulImpl::Exact`] (default, single `0..K` chain), opt-in [`MatmulImpl::SplitK`]
/// (pinned `QSEG = 256` segments folded left-to-right; `docs/FP_CONTRACT_DENSE_SPLIT_K.md`),
/// or [`MatmulImpl::Fast`] (Tier T1 hardware `simdgroup_matrix` selected by [`ExecMode::Fast`]).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum MatmulImpl {
    #[default]
    Exact,
    SplitK,
    Fast,
}

impl MatmulImpl {
    pub fn matmul(self, a: &Array, b: &Array) -> Result<Array> {
        match self {
            MatmulImpl::Exact => a.try_matmul(b),
            MatmulImpl::SplitK => a.try_seg_matmul(b),
            MatmulImpl::Fast => a.try_fast_matmul(b),
        }
    }

    pub fn matmul_f32(self, a: &Array, b: &Array) -> Result<Array> {
        match self {
            MatmulImpl::Exact => a.try_matmul_f32(b),
            MatmulImpl::SplitK => a.try_seg_matmul_f32(b),
            MatmulImpl::Fast => a.try_fast_matmul_f32(b),
        }
    }

    pub fn gguf_matmul(self, x: &Array, w: &crate::GgufWeight) -> Result<Array> {
        match self {
            MatmulImpl::Fast => x.try_fast_gguf_matmul(w),
            MatmulImpl::Exact | MatmulImpl::SplitK => x.try_gguf_matmul(w),
        }
    }

    pub fn gather_matmul(self, x: &Array, idx: &Array, w: &Array) -> Result<Array> {
        match self {
            MatmulImpl::Exact => x.try_gather_matmul(idx, w),
            MatmulImpl::SplitK => x.try_gather_seg_matmul(idx, w),
            MatmulImpl::Fast => x.try_fast_gather_matmul(idx, w),
        }
    }

    pub fn gather_matmul_f32(self, x: &Array, idx: &Array, w: &Array) -> Result<Array> {
        match self {
            MatmulImpl::Exact => x.try_gather_matmul_f32(idx, w),
            MatmulImpl::SplitK => x.try_gather_seg_matmul_f32(idx, w),
            MatmulImpl::Fast => x.try_fast_gather_matmul_f32(idx, w),
        }
    }

    pub fn gather_gguf_matmul(self, x: &Array, idx: &Array, w: &crate::GgufWeight) -> Result<Array> {
        match self {
            MatmulImpl::Fast => x.try_fast_gather_gguf_matmul(idx, w),
            MatmulImpl::Exact | MatmulImpl::SplitK => x.try_gather_gguf_matmul(idx, w),
        }
    }

    pub fn gather_gguf_swiglu(
        self,
        x: &Array,
        idx: &Array,
        gate: &crate::GgufWeight,
        up: &crate::GgufWeight,
    ) -> Result<Array> {
        match self {
            MatmulImpl::Fast => x.try_fast_gather_gguf_swiglu(idx, gate, up),
            MatmulImpl::Exact | MatmulImpl::SplitK => x.try_gather_gguf_swiglu(idx, gate, up),
        }
    }
}

impl std::str::FromStr for MatmulImpl {
    type Err = Error;
    fn from_str(s: &str) -> Result<MatmulImpl> {
        match s {
            "exact" => Ok(MatmulImpl::Exact),
            "split-k" | "split_k" => Ok(MatmulImpl::SplitK),
            _ => Err(invalid(format!("unknown matmul implementation {s:?} (expected `exact` or `split-k`)"))),
        }
    }
}

impl Array {
    /// SwiGLU, `astype(silu(gate as f32) * (up as f32), dtype)` with
    /// `silu(x) = x / (1 + exp(-x))`: one kernel, bit-identical to that graph of separate ops
    /// (see `reference::elementwise::swiglu_f32`).
    pub fn try_swiglu(gate: &Array, up: &Array) -> Result<Array> {
        gate.require_float("swiglu")?;
        if up.shape() != gate.shape() || up.dtype() != gate.dtype() || up.device() != gate.device() {
            return Err(invalid(format!(
                "swiglu needs gate and up of one shape, dtype and device: {:?} {:?} vs {:?} {:?}",
                gate.shape(),
                gate.dtype(),
                up.shape(),
                up.dtype()
            )));
        }
        Array::op(Prim::SwiGlu, gate.dtype(), gate.shape().to_vec(), gate.device(), vec![gate.try_contiguous()?, up.try_contiguous()?])
    }

    /// # Panics
    /// As [`Array::try_swiglu`].
    pub fn swiglu(gate: &Array, up: &Array) -> Array {
        or_panic(Array::try_swiglu(gate, up))
    }

    /// Softmax along `axis` (max-subtracted; fixed-tree max and sum; one rounding per element).
    pub fn try_softmax(&self, axis: isize) -> Result<Array> {
        self.require_float("softmax")?;
        let (ax, src) = self.axis_last(axis)?;
        let y = Array::op(Prim::Softmax, src.dtype(), src.shape().to_vec(), src.device(), vec![src])?;
        if ax + 1 == self.ndim() {
            return Ok(y);
        }
        // move the last axis back to position `ax`
        let mut perm: Vec<usize> = (0..self.ndim() - 1).collect();
        perm.insert(ax, self.ndim() - 1);
        y.try_transpose(&perm)
    }

    /// # Panics
    /// As [`Array::sum`].
    pub fn softmax(&self, axis: isize) -> Array {
        or_panic(self.try_softmax(axis))
    }

    fn check_param(&self, p: &Array, what: &str) -> Result<Array> {
        let n = self.shape().last().copied().unwrap_or(0);
        if p.shape() != [n] || p.dtype() != self.dtype() || p.device() != self.device() {
            return Err(invalid(format!(
                "{what} must be [{n}] {:?} on {:?}, got {:?} {:?} on {:?}",
                self.dtype(),
                self.device(),
                p.shape(),
                p.dtype(),
                p.device()
            )));
        }
        p.try_contiguous()
    }

    /// RMSNorm over the last axis: `(x * rsqrt(mean(x^2) + eps)) * weight`.
    pub fn try_rms_norm(&self, weight: &Array, eps: f32) -> Result<Array> {
        self.require_float("rms_norm")?;
        if self.ndim() == 0 {
            return Err(invalid("rms_norm of a 0-d array".into()));
        }
        let w = self.check_param(weight, "rms_norm weight")?;
        let x = self.try_contiguous()?;
        Array::op(Prim::RmsNorm { eps_bits: eps.to_bits() }, x.dtype(), x.shape().to_vec(), x.device(), vec![x, w])
    }

    /// Tier T1 fused residual norm pair for decode rows (`ExecMode::Fast`): `self` is the sublayer output
    /// `yo [.., n]`; returns `(s, h)` with `s = R(x + R(rms_norm(yo, w1)))` and `h = R(rms_norm(s, w2))`, the
    /// two norms and the add as one dispatch (f32 weights on narrower rows norm in f32 and round once, as
    /// `RmsNorm::forward` does). The sums of squares use a 1024-thread tree, not the exact tier's 256-thread
    /// one, so values may differ from the unfused chain in the last place. The fused op is built for at most
    /// `FAST_NORM_PAIR_MAX_ROWS` (16) rows, on the GPU, when the device runs 1024-thread groups; anything else
    /// composes the separate ops (same shapes, same dtypes, the exact tier's norm).
    pub fn try_fast_norm_add_norm(&self, w1: &Array, x: &Array, w2: &Array, eps1: f32, eps2: f32) -> Result<(Array, Array)> {
        self.require_float("fast_norm_add_norm")?;
        let n = self.shape().last().copied().unwrap_or(0);
        let ok = n > 0
            && x.shape() == self.shape()
            && [w1, w2].iter().all(|w| w.shape() == [n] && (w.dtype() == self.dtype() || w.dtype() == Dtype::F32) && w2.dtype() == w1.dtype() && w.device() == self.device())
            && x.dtype() == self.dtype()
            && x.device() == self.device()
            && u32::try_from(self.size()).is_ok();
        if !ok {
            return Err(invalid(format!("fast_norm_add_norm: yo {:?} {:?}, x {:?}, weights {:?} {:?}", self.shape(), self.dtype(), x.shape(), w1.shape(), w2.shape())));
        }
        if self.device() != crate::Device::Gpu || self.size() / n > FAST_NORM_PAIR_MAX_ROWS || !crate::eval::fast_norm::fast_fusion_caps().1 {
            let norm = |a: &Array, w: &Array, e: f32| -> Result<Array> {
                if w.dtype() == a.dtype() { a.try_rms_norm(w, e) } else { a.try_astype(w.dtype())?.try_rms_norm(w, e)?.try_astype(a.dtype()) }
            };
            let s = x.try_binary(&norm(self, w1, eps1)?, crate::BinaryOp::Add)?;
            let h = norm(&s, w2, eps2)?;
            return Ok((s, h));
        }
        let mut shape = vec![2];
        shape.extend_from_slice(self.shape());
        let both = Array::op(
            Prim::FastNormAddNorm { eps1_bits: eps1.to_bits(), eps2_bits: eps2.to_bits() },
            self.dtype(),
            shape,
            self.device(),
            // dense weights: a broadcast or strided view is materialised, never read as dense
            vec![self.try_contiguous()?, w1.try_contiguous()?, x.try_contiguous()?, w2.try_contiguous()?],
        )?;
        Ok((both.try_slice(0, 0, 1)?.try_reshape(self.shape())?, both.try_slice(0, 1, 2)?.try_reshape(self.shape())?))
    }

    /// LayerNorm over the last axis (two-pass variance): `((x - mu) * rsqrt(var + eps)) * w + b`.
    pub fn try_layer_norm(&self, weight: &Array, bias: &Array, eps: f32) -> Result<Array> {
        self.require_float("layer_norm")?;
        if self.ndim() == 0 {
            return Err(invalid("layer_norm of a 0-d array".into()));
        }
        let w = self.check_param(weight, "layer_norm weight")?;
        let b = self.check_param(bias, "layer_norm bias")?;
        let x = self.try_contiguous()?;
        Array::op(Prim::LayerNorm { eps_bits: eps.to_bits() }, x.dtype(), x.shape().to_vec(), x.device(), vec![x, w, b])
    }

    /// # Panics
    /// If `weight` is not `[last_dim]` with the same dtype and device, or `self` is 0-d.
    pub fn rms_norm(&self, weight: &Array, eps: f32) -> Array {
        or_panic(self.try_rms_norm(weight, eps))
    }

    /// # Panics
    /// As [`Array::rms_norm`], for both `weight` and `bias`.
    pub fn layer_norm(&self, weight: &Array, bias: &Array, eps: f32) -> Array {
        or_panic(self.try_layer_norm(weight, bias, eps))
    }

    /// Matrix product `[..., M, K] @ [..., K, N] -> [..., M, N]` (batch dims broadcast).
    /// Each output is one FMA chain in k order (T2); transposed/strided operands are used in
    /// place (e.g. `x.matmul(&w.t())` does not copy `w`).
    pub fn try_matmul(&self, other: &Array) -> Result<Array> {
        self.matmul_out(other, self.dtype(), Prim::Matmul)
    }

    /// Mixed-output matrix product `(T_w, T_w) -> F32` (`T_w in {F32, BF16, F16}`): identical
    /// single `f32` FMA chain as [`Array::try_matmul`], stored directly as `Dtype::F32` without
    /// intermediate rounding to `T_w` (`docs/FP_CONTRACT_GGUF_F32_RESIDUAL.md`).
    pub fn try_matmul_f32(&self, other: &Array) -> Result<Array> {
        self.matmul_out(other, Dtype::F32, Prim::Matmul)
    }

    /// Opt-in segmented split-K matrix product `[..., M, K] @ [..., K, N] -> [..., M, N]`:
    /// each output partitions `0..K` into `QSEG = 256`-element FMA chains from `+0.0` and folds
    /// them left-to-right in ascending segment order (`reference::linalg::seg_dot`,
    /// `docs/FP_CONTRACT_DENSE_SPLIT_K.md`).
    pub fn try_seg_matmul(&self, other: &Array) -> Result<Array> {
        self.matmul_out(other, self.dtype(), Prim::SegMatmul)
    }

    /// Mixed-output segmented split-K matrix product `(T_w, T_w) -> F32`
    /// (`docs/FP_CONTRACT_DENSE_SPLIT_K.md`).
    pub fn try_seg_matmul_f32(&self, other: &Array) -> Result<Array> {
        self.matmul_out(other, Dtype::F32, Prim::SegMatmul)
    }

    /// Tier T1 fast matrix product (`ExecMode::Fast`, hardware `simdgroup_matrix` on GPU).
    pub fn try_fast_matmul(&self, other: &Array) -> Result<Array> {
        self.matmul_out(other, self.dtype(), Prim::FastMatmul)
    }

    /// Tier T1 fast mixed-output matrix product `(T_w, T_w) -> F32` (`ExecMode::Fast`).
    pub fn try_fast_matmul_f32(&self, other: &Array) -> Result<Array> {
        self.matmul_out(other, Dtype::F32, Prim::FastMatmul)
    }

    fn matmul_out(&self, other: &Array, out_dt: Dtype, prim: Prim) -> Result<Array> {
        self.require_float("matmul")?;
        if self.dtype() != other.dtype() || self.device() != other.device() {
            return Err(invalid(format!(
                "matmul inputs are {:?} on {:?} and {:?} on {:?}",
                self.dtype(),
                self.device(),
                other.dtype(),
                other.device()
            )));
        }
        let (an, bn) = (self.ndim(), other.ndim());
        if an < 2 || bn < 2 {
            return Err(invalid(format!("matmul needs rank >= 2 operands, got {:?} and {:?}", self.shape(), other.shape())));
        }
        let (m, k) = (self.shape()[an - 2], self.shape()[an - 1]);
        let (k2, n) = (other.shape()[bn - 2], other.shape()[bn - 1]);
        if k != k2 {
            return Err(invalid(format!("matmul inner dims differ: {:?} @ {:?}", self.shape(), other.shape())));
        }
        if bn == 2 && an > 2 && self.is_row_major() {
            // A batch-shared 2-D weight: one [rows, K] @ [K, N] matmul over the flattened rows
            // of a row-major activation. Forward bits are unchanged (each output is the same
            // K-order FMA chain); the weight's gradient becomes one chain over all rows instead
            // of per-batch matmuls + a batch reduce (docs/FP_CONTRACT.md, autodiff).
            let rows = self.size() / k.max(1);
            let out_shape = [&self.shape()[..an - 1], &[n]].concat();
            return self.try_reshape(&[rows, k])?.matmul_out(other, out_dt, prim)?.try_reshape(&out_shape);
        }
        let batch = broadcast_shapes(&self.shape()[..an - 2], &other.shape()[..bn - 2])?;
        let operand = |x: &Array, r: usize, c: usize| -> Result<Array> {
            let v = x.try_broadcast_to(&[batch.clone(), vec![r, c]].concat())?;
            let nb = batch.len();
            if collapse_batch(&v.shape()[..nb], &v.strides()[..nb]).is_some() { Ok(v) } else { Ok(v.try_contiguous()?) }
        };
        let (a, b) = (operand(self, m, k)?, operand(other, k, n)?);
        let out_shape = [batch.clone(), vec![m, n]].concat();
        Array::op(prim, out_dt, out_shape, self.device(), vec![a, b])
    }

    /// # Panics
    /// On rank < 2, mismatched inner dims, non-broadcastable batches, or dtype/device mismatch.
    pub fn matmul(&self, other: &Array) -> Array {
        or_panic(self.try_matmul(other))
    }

    /// # Panics
    /// As [`Array::matmul`].
    pub fn matmul_f32(&self, other: &Array) -> Array {
        or_panic(self.try_matmul_f32(other))
    }

    /// # Panics
    /// As [`Array::matmul`].
    pub fn seg_matmul(&self, other: &Array) -> Array {
        or_panic(self.try_seg_matmul(other))
    }

    /// # Panics
    /// As [`Array::matmul`].
    pub fn seg_matmul_f32(&self, other: &Array) -> Array {
        or_panic(self.try_seg_matmul_f32(other))
    }

    /// Rotary position embedding over the last two axes `[..., T, D]`, using f32 `cos`/`sin`
    /// tables of shape `[T, dims/2]` (see [`crate::rope_tables`]). The first `dims` features
    /// are rotated in pairs, `(i, i + dims/2)` or, if `traditional`, `(2i, 2i+1)`; the rest
    /// pass through. Computes in f32, stores in `self`'s dtype.
    pub fn try_rope(&self, cos: &Array, sin: &Array, traditional: bool) -> Result<Array> {
        self.require_float("rope")?;
        let nd = self.ndim();
        if nd < 2 {
            return Err(invalid(format!("rope needs [..., T, D], got {:?}", self.shape())));
        }
        let (t, d) = (self.shape()[nd - 2], self.shape()[nd - 1]);
        for (name, tab) in [("cos", cos), ("sin", sin)] {
            if tab.ndim() != 2 || tab.shape()[0] != t || tab.dtype() != Dtype::F32 || tab.device() != self.device() {
                return Err(invalid(format!(
                    "rope {name} table must be F32 [{t}, dims/2] on {:?}, got {:?} {:?} on {:?}",
                    self.device(),
                    tab.shape(),
                    tab.dtype(),
                    tab.device()
                )));
            }
        }
        if cos.shape() != sin.shape() || 2 * cos.shape()[1] > d {
            return Err(invalid(format!("rope tables {:?}/{:?} do not fit feature dim {d}", cos.shape(), sin.shape())));
        }
        let x = self.try_contiguous()?;
        Array::op(Prim::Rope { traditional }, x.dtype(), x.shape().to_vec(), x.device(), vec![x, cos.try_contiguous()?, sin.try_contiguous()?])
    }

    /// # Panics
    /// As [`Array::try_rope`].
    pub fn rope(&self, cos: &Array, sin: &Array, traditional: bool) -> Array {
        or_panic(self.try_rope(cos, sin, traditional))
    }

    /// Fused scaled dot-product attention, bit-identical to
    /// `softmax((q @ k^T) * scale + mask) @ v` built from the individual ops (see
    /// `reference::attention`). `q`: [B, H, Tq, D]; `k`, `v`: [B, Hkv, Tk, D] with H a multiple
    /// of Hkv (grouped-query attention); D <= 512.
    pub fn try_attention(q: &Array, k: &Array, v: &Array, scale: f32, mask: AttnMask) -> Result<Array> {
        q.require_float("attention")?;
        let same = |a: &Array| crate::kvcache::operand_ok(q, k, a);
        if q.ndim() != 4 || !same(k) || !same(v) {
            return Err(invalid(format!(
                "attention needs rank-4 q/k/v on one device, k/v of q's dtype (or 16-bit under f32 q), got {:?} {:?} {:?}",
                q.shape(),
                k.shape(),
                v.shape()
            )));
        }
        let (qs, ks) = (q.shape(), k.shape());
        let (b, h, tq, d) = (qs[0], qs[1], qs[2], qs[3]);
        let hkv = ks[1];
        if ks[0] != b || ks[3] != d || v.shape() != ks || hkv == 0 || h % hkv != 0 || d > 512 || !scale.is_finite() {
            return Err(invalid(format!(
                "attention shapes q {qs:?}, k {ks:?}, v {:?}: need k == v == [B, Hkv, Tk, D], H % Hkv == 0, D <= 512, finite scale",
                v.shape()
            )));
        }
        kernels::row_len(ks[2])?;
        // the GPU computes query positions offset + i in uint; keep them exact
        if let AttnMask::Causal { offset, .. } = mask
            && u64::from(offset) + tq as u64 > u64::from(u32::MAX)
        {
            return Err(invalid(format!("attention mask offset {offset} + Tq {tq} exceeds 2^32-1")));
        }
        Array::op(
            Prim::Attention { scale_bits: scale.to_bits(), mask },
            q.dtype(),
            qs.to_vec(),
            q.device(),
            {
                // K/V may stay views of a cache buffer (heads spaced apart, rows contiguous)
                let hs = |a: &Array| kv_head_stride(a.shape(), a.strides());
                let (k, v) = match (hs(k), hs(v)) {
                    (Some(a), Some(b)) if a == b && k.strides() == v.strides() => (k.clone(), v.clone()),
                    _ => (k.try_contiguous()?, v.try_contiguous()?),
                };
                vec![q.try_contiguous()?, k, v]
            },
        )
    }

    /// # Panics
    /// As [`Array::try_attention`].
    pub fn attention(q: &Array, k: &Array, v: &Array, scale: f32, mask: AttnMask) -> Array {
        or_panic(Array::try_attention(q, k, v, scale, mask))
    }
}
