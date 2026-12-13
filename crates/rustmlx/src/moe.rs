//! Mixture of experts (docs/FP_CONTRACT.md "Mixture of experts"): deterministic routing,
//! packed experts, the gathered matmul, and the sparse MoE layer of Qwen3-MoE / Qwen2-MoE.
//!
//! Routing is data, not structure: the selected experts are a U32 graph node (`idx`) that
//! feeds one gathered-matmul node per projection. A forward's graph therefore has the same
//! structure whatever the routing, so evaluation plans are reused across steps, and the
//! backward pass uses exactly the forward's selection.
//!
//! ```ignore
//! let p = logits.try_astype(Dtype::F32)?.try_softmax(-1)?;   // [T, E] f32
//! let idx = p.try_top_k(k)?;                                  // U32 [T, k], ascending ids
//! let y = x.try_gather_qmatmul(&idx, &wq, &scales, &biases, 64, 4)?; // x [T, k, K] -> [T, k, N]
//! ```

use crate::GgufWeight;
use crate::alloc::Storage;
use crate::array::{Array, Prim, invalid};
use crate::layout::{Win, span};
use crate::{BinaryOp, Dtype, Error, Result};
use kernels::metal::MTLSize;
use kernels::{GatherParams, MatmulParams, THREADGROUP};
use std::sync::Arc;

mod layer;
pub use layer::{Experts, MoeConfig, MoeTrace, SharedExpert, SparseMoe};

/// Experts per row the top-k kernel accepts (`RX_MOE_MAX_E` in moe.metal).
pub const MAX_EXPERTS: usize = 4096;

/// Rows (tokens x slots) up to which a quantised gathered matmul uses the matrix-vector
/// schedule (one row per threadgroup row, qmatvec's one lane per (column, K segment), folded
/// in segment order); above, rows are bucketed by expert and tiled. Both give the same bits.
pub(crate) const GATHER_QMV_MAX_ROWS: usize = 32;

/// Average rows per expert up to which the bucketed prefill schedule uses 32-row tiles
/// (`RxMmSmall`) instead of 64-row ones. Bit-identical either way.
pub(crate) const GATHER_SMALL_ROWS_PER_EXPERT: usize = 48;

/// Buffer slots a single-projection gathered-matmul dispatch binds (x, idx, weight planes,
/// output, params, bucket scratch): a constant, whatever the number of experts (fused
/// two-projection SwiGLU decode kernels bind the second projection's planes in slots 7..=9).
pub const GATHER_BUFFER_SLOTS: usize = 8;

/// Pre-allocated or reused expert-bucketing scratch passed into [`encode_gpu`] by `eval`.
#[derive(Copy, Clone)]
pub(crate) enum MoeBucket<'a> {
    None,
    Build(&'a Storage),
    Reuse(&'a Storage),
}

/// `(rows, experts, bm, scratch_bytes)` when `prim` runs the bucketed MoE prefill schedule.
pub(crate) fn bucket_spec(prim: Prim, inputs: &[Array]) -> Result<Option<(usize, usize, usize, usize)>> {
    let is_gather = matches!(
        prim,
        Prim::GatherMatmul
            | Prim::GatherSegMatmul
            | Prim::GatherQMatmul { .. }
            | Prim::GatherQMatmulT { .. }
            | Prim::GatherGgufMatmul(_)
            | Prim::GatherGgufMatmulT(_)
    );
    if !is_gather {
        return Ok(None);
    }
    let rows = inputs[0].shape()[0] * inputs[0].shape()[1];
    if matches!(prim, Prim::GatherSegMatmul | Prim::GatherQMatmul { .. } | Prim::GatherGgufMatmul(_)) && rows <= GATHER_QMV_MAX_ROWS {
        return Ok(None);
    }
    let e = inputs[2].shape()[0];
    let small = !matches!(prim, Prim::GatherMatmul) && rows <= e * GATHER_SMALL_ROWS_PER_EXPERT;
    let bm = if small { MatmulParams::SMALL_TILE_M } else { MatmulParams::TILE_M };
    let max_items = rows.div_ceil(bm) + e + 1;
    if max_items > 65535 {
        return Err(Error::Unsupported(format!("gather_matmul over {rows} rows and {e} experts: too many tiles")));
    }
    let words = 1 + 3 * max_items + rows + (e + 1) * (1 + THREADGROUP / 32);
    Ok(Some((rows, e, bm, words * 4)))
}

impl Array {
    /// The `k` largest entries of each row (last axis) in the selection order of
    /// docs/FP_CONTRACT.md "Mixture of experts": values flushed by bit manipulation, -0 ==
    /// +0, ties to the lower index, NaN after every number. Returns their indices (U32
    /// [.., k]) in **ascending index order**. No gradient flows through it.
    pub fn try_top_k(&self, k: usize) -> Result<Array> {
        self.require_float("top_k")?;
        let nd = self.ndim();
        let n = if nd == 0 { 0 } else { self.shape()[nd - 1] };
        if nd == 0 || k == 0 || k > n || n > MAX_EXPERTS || u32::try_from(k).is_err() {
            return Err(invalid(format!("top_k: k = {k} over a last axis of {n} (need 1 <= k <= n <= {MAX_EXPERTS})")));
        }
        let mut shape = self.shape().to_vec();
        shape[nd - 1] = k;
        let x = self.try_contiguous()?;
        Array::op(Prim::TopK { k: k as u32 }, Dtype::U32, shape, self.device(), vec![x])
    }

    fn gather_checks(&self, idx: &Array, e: usize, k: usize, what: &str) -> Result<(usize, usize)> {
        self.require_float(what)?;
        let ok = self.ndim() == 3
            && idx.dtype() == Dtype::U32
            && idx.shape() == &self.shape()[..2]
            && idx.device() == self.device()
            && self.shape()[2] == k
            // moe_bucket counts E + 1 buckets in 32-bit `uint`s (`b < E + 1`, stepping by 32 or
            // the threadgroup): the bound keeps E + 1 and every step below 2^32
            && kernels::row_len(e).is_ok();
        if !ok {
            return Err(invalid(format!(
                "{what}: x {:?} must be [T, slots, K={k}] with idx U32 [T, slots] on its device and at most {} experts; got idx {:?} {:?}, {e} experts",
                self.shape(),
                kernels::MAX_ROW,
                idx.shape(),
                idx.dtype()
            )));
        }
        Ok((self.shape()[0], self.shape()[1]))
    }

    /// Gathered matmul over dense packed experts: `y[t, j, :] = x[t, j, :] @ w[idx[t, j]]^T`
    /// with x [T, slots, K], idx U32 [T, slots], w [E, N, K] (any strided view of one dtype
    /// with x) -> [T, slots, N]. Each output is one FMA chain over K from +0 (as `matmul`);
    /// an index >= E gives a row of canonical NaN. Differentiable w.r.t. x and w
    /// (docs/FP_CONTRACT_MOE_LORA.md).
    pub fn try_gather_matmul(&self, idx: &Array, w: &Array) -> Result<Array> {
        self.gather_matmul_out(idx, w, self.dtype(), Prim::GatherMatmul)
    }

    /// Mixed-output gathered matmul `(T_w, U32, T_w) -> F32` (`docs/FP_CONTRACT_GGUF_F32_RESIDUAL.md`).
    pub fn try_gather_matmul_f32(&self, idx: &Array, w: &Array) -> Result<Array> {
        self.gather_matmul_out(idx, w, Dtype::F32, Prim::GatherMatmul)
    }

    /// Opt-in segmented split-K gathered matmul over dense experts (`docs/FP_CONTRACT_DENSE_SPLIT_K.md`).
    pub fn try_gather_seg_matmul(&self, idx: &Array, w: &Array) -> Result<Array> {
        self.gather_matmul_out(idx, w, self.dtype(), Prim::GatherSegMatmul)
    }

    /// Mixed-output segmented split-K gathered matmul `(T_w, U32, T_w) -> F32`
    /// (`docs/FP_CONTRACT_DENSE_SPLIT_K.md`).
    pub fn try_gather_seg_matmul_f32(&self, idx: &Array, w: &Array) -> Result<Array> {
        self.gather_matmul_out(idx, w, Dtype::F32, Prim::GatherSegMatmul)
    }

    fn gather_matmul_out(&self, idx: &Array, w: &Array, out_dt: Dtype, prim: Prim) -> Result<Array> {
        if w.ndim() != 3 || w.dtype() != self.dtype() || w.device() != self.device() {
            return Err(invalid(format!("gather_matmul: experts {:?} {:?} must be [E, N, K] of x's dtype {:?}", w.shape(), w.dtype(), self.dtype())));
        }
        let (t, s) = self.gather_checks(idx, w.shape()[0], w.shape()[2], "gather_matmul")?;
        let shape = vec![t, s, w.shape()[1]];
        Array::op(prim, out_dt, shape, self.device(), vec![self.clone(), idx.try_contiguous()?, w.clone()])
    }

    /// Gathered matmul over MLX-quantised packed experts: `wq` U32 [E, N, K*bits/32],
    /// `scales`/`biases` [E, N, K/group] in x's dtype. `y[t, j] = quantized_matmul(x[t, j],
    /// expert idx[t, j])`, bit for bit (see [`Array::try_gather_matmul`]).
    pub fn try_gather_qmatmul(&self, idx: &Array, wq: &Array, scales: &Array, biases: &Array, group: usize, bits: u32) -> Result<Array> {
        let (e, n, k) = check_packed(wq, scales, biases, group, bits)?;
        if scales.dtype() != self.dtype() || scales.device() != self.device() {
            return Err(invalid(format!("gather_qmatmul: x {:?} on {:?}, experts {:?} on {:?}", self.dtype(), self.device(), scales.dtype(), scales.device())));
        }
        let (t, s) = self.gather_checks(idx, e, k, "gather_qmatmul")?;
        let ins = vec![self.clone(), idx.try_contiguous()?, wq.try_contiguous()?, scales.try_contiguous()?, biases.try_contiguous()?];
        Array::op(Prim::GatherQMatmul { group: group as u32, bits }, self.dtype(), vec![t, s, n], self.device(), ins)
    }

    /// `swiglu(x.gather_qmatmul(idx, gate..), x.gather_qmatmul(idx, up..))` for MLX-affine
    /// quantised MoE experts. One fused node (`moe.metal` `gather_qmatvec_swiglu`) on decode rows
    /// (`T * slots <= GATHER_QMV_MAX_ROWS`) when `gate` and `up` share `(group, bits)` and shape;
    /// otherwise the separate ops. Bit-identical either way (3 dispatches per layer become 1).
    pub fn try_gather_q_swiglu(
        &self,
        idx: &Array,
        gate: (&Array, &Array, &Array, usize, u32),
        up: (&Array, &Array, &Array, usize, u32),
    ) -> Result<Array> {
        let (gw, gs, gb, gg, gbits) = gate;
        let (uw, us, ub, ug, ubits) = up;
        let (ge, gn, gk) = check_packed(gw, gs, gb, gg, gbits)?;
        let (ue, un, uk) = check_packed(uw, us, ub, ug, ubits)?;
        if gs.dtype() != self.dtype() || gs.device() != self.device() || us.dtype() != self.dtype() || us.device() != self.device() {
            return Err(invalid(format!(
                "gather_q_swiglu: x {:?} on {:?}, gate {:?} on {:?}, up {:?} on {:?}",
                self.dtype(),
                self.device(),
                gs.dtype(),
                gs.device(),
                us.dtype(),
                us.device()
            )));
        }
        let (t, s) = self.gather_checks(idx, ge, gk, "gather_q_swiglu")?;
        if (gg, gbits, ge, gn, gk) != (ug, ubits, ue, un, uk) || t * s > GATHER_QMV_MAX_ROWS {
            return Array::try_swiglu(
                &self.try_gather_qmatmul(idx, gw, gs, gb, gg, gbits)?,
                &self.try_gather_qmatmul(idx, uw, us, ub, ug, ubits)?,
            );
        }
        let ins = vec![
            self.clone(),
            idx.try_contiguous()?,
            gw.try_contiguous()?,
            gs.try_contiguous()?,
            gb.try_contiguous()?,
            uw.try_contiguous()?,
            us.try_contiguous()?,
            ub.try_contiguous()?,
        ];
        Array::op(Prim::GatherQSwiGlu { group: gg as u32, bits: gbits }, self.dtype(), vec![t, s, gn], self.device(), ins)
    }

    /// Gathered matmul over GGUF block-quantised packed experts: `w` of shape [E, N, K] (an
    /// `ffn_*_exps` tensor, K the quantised axis). `y[t, j] = gguf_matmul(x[t, j], expert
    /// idx[t, j])`, bit for bit (the quantised matmul family; see [`Array::try_gather_matmul`]).
    pub fn try_gather_gguf_matmul(&self, idx: &Array, w: &GgufWeight) -> Result<Array> {
        let (ins, shape) = self.gguf_gather_inputs(idx, w)?;
        Array::op(Prim::GatherGgufMatmul(w.format()), self.dtype(), shape, self.device(), ins)
    }

    /// `swiglu(x.gather_gguf_matmul(idx, gate), x.gather_gguf_matmul(idx, up))` (the MoE
    /// layer's gate and up). One fused node (gguf_moe.metal `gather_gguf_qmatvec_swiglu`) when
    /// the rows take the matrix-vector schedule (T * slots <= `GATHER_QMV_MAX_ROWS`: decode)
    /// and gate and up share format and shape; otherwise the separate ops. Same bits either
    /// way. Measured on M3 Ultra, Qwen3-30B-A3B decode: 3 dispatches per layer become one.
    pub fn try_gather_gguf_swiglu(&self, idx: &Array, gate: &GgufWeight, up: &GgufWeight) -> Result<Array> {
        let (gi, shape) = self.gguf_gather_inputs(idx, gate)?;
        let (ui, _) = self.gguf_gather_inputs(idx, up)?;
        if gate.format() != up.format() || gate.shape() != up.shape() || shape[0] * shape[1] > GATHER_QMV_MAX_ROWS {
            return Array::try_swiglu(&self.try_gather_gguf_matmul(idx, gate)?, &self.try_gather_gguf_matmul(idx, up)?);
        }
        let ins = gi.into_iter().chain(ui.into_iter().skip(2)).collect();
        Array::op(Prim::GatherGgufSwiGlu(gate.format()), self.dtype(), shape, self.device(), ins)
    }

    /// The inputs [x, idx, qs, meta] and output shape [T, slots, N] of a GGUF gathered matmul.
    fn gguf_gather_inputs(&self, idx: &Array, w: &GgufWeight) -> Result<(Vec<Array>, Vec<usize>)> {
        let &[e, n, k] = w.shape() else {
            return Err(invalid(format!("gather_gguf_matmul: experts of shape {:?} must be [E, N, K]", w.shape())));
        };
        if w.device() != self.device() || e.checked_mul(n).is_none_or(|r| u32::try_from(r).is_err()) {
            return Err(invalid(format!("gather_gguf_matmul: x on {:?}, experts {:?} on {:?} (E * N must be below 2^32)", self.device(), w.shape(), w.device())));
        }
        let (t, s) = self.gather_checks(idx, e, k, "gather_gguf_matmul")?;
        let (qs, meta) = w.planes();
        let r3 = |a: &Array| a.try_contiguous()?.try_reshape(&[e, n, a.shape()[1]]);
        Ok((vec![self.clone(), idx.try_contiguous()?, r3(qs)?, r3(meta)?], vec![t, s, n]))
    }
}

/// (E, N, K) of MLX-format packed experts, validated.
pub(super) fn check_packed(wq: &Array, scales: &Array, biases: &Array, group: usize, bits: u32) -> Result<(usize, usize, usize)> {
    reference::quant::check(group, group, bits).map_err(invalid)?;
    let bad = || {
        invalid(format!(
            "packed experts: wq {:?} {:?}, scales {:?} {:?}, biases {:?} {:?} are not MLX-format [E, N, K] (group {group}, bits {bits})",
            wq.shape(),
            wq.dtype(),
            scales.shape(),
            scales.dtype(),
            biases.shape(),
            biases.dtype()
        ))
    };
    if wq.ndim() != 3 || scales.ndim() != 3 {
        return Err(bad());
    }
    let (e, n) = (wq.shape()[0], wq.shape()[1]);
    let k = scales.shape()[2].checked_mul(group).ok_or_else(bad)?;
    reference::quant::check(k, group, bits).map_err(invalid)?;
    let ok = wq.dtype() == Dtype::U32
        && wq.shape()[2] == reference::quant::words_per_row(k, bits)
        && scales.dtype().is_float()
        && scales.shape()[..2] == [e, n]
        && biases.shape() == scales.shape()
        && biases.dtype() == scales.dtype()
        && wq.device() == scales.device()
        && biases.device() == scales.device()
        && u32::try_from(e).is_ok();
    if !ok {
        return Err(bad());
    }
    Ok((e, n, k))
}

fn u32_of(v: usize, what: &str) -> Result<u32> {
    u32::try_from(v).map_err(|_| Error::Unsupported(format!("{what} beyond 2^32-1")))
}

fn gather_params(x: &Array, idx: &Array, e: usize, n: usize, k: usize) -> Result<GatherParams> {
    let st = x.strides();
    Ok(GatherParams {
        x_ts: st[0] as i64,
        x_js: st[1] as i64,
        x_cs: st[2] as i64,
        x_off: x.offset() as i64,
        t: u32_of(x.shape()[0], "tokens")?,
        kk: u32_of(x.shape()[1], "slots")?,
        n: u32_of(n, "gather_matmul N")?,
        k: u32_of(k, "gather_matmul K")?,
        e: u32_of(e, "experts")?,
        idx_off: u32_of(idx.offset(), "index offset")?,
        ..GatherParams::default()
    })
}

/// GPU stream of the MoE prims. Returns the number of dispatches.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_gpu(
    (ctx, enc): (&kernels::Context, &crate::eval::NodeEncoder),
    prim: Prim,
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
    bucket: MoeBucket<'_>,
) -> Result<usize> {
    let dt = node.dtype();
    match prim {
        Prim::TopK { k } => {
            let x = &inputs[0];
            let e = x.shape()[x.ndim() - 1];
            let rows = node.size() / (k as usize);
            enc.set_pipeline(&*ctx.pipeline(&format!("moe_topk_{}", x.dtype().name()))?);
            enc.set_buffer(0, ins[0].buffer(), 0);
            enc.set_buffer(1, out.buffer(), 0);
            enc.set_value(2, u32_of(e, "experts")?);
            enc.set_value(3, k);
            enc.set_value(4, u32_of(x.offset(), "top_k offset")?);
            enc.dispatch_threadgroups(MTLSize::x(rows), MTLSize::x(THREADGROUP));
            Ok(1)
        }
        Prim::RouteTopK { k } => {
            let x = &inputs[0];
            enc.set_pipeline(&*ctx.pipeline(&format!("moe_route_topk_{}", x.dtype().name()))?);
            enc.set_buffer(0, ins[0].buffer(), 0);
            enc.set_buffer(1, out.buffer(), 0);
            enc.set_value(2, u32_of(x.shape()[1], "experts")?);
            enc.set_value(3, k);
            enc.set_value(4, u32_of(x.offset(), "route offset")?);
            enc.dispatch_threadgroups(MTLSize::x(x.shape()[0]), MTLSize::x(THREADGROUP));
            Ok(1)
        }
        Prim::RouteWeights { norm } => {
            let (x, idx) = (&inputs[0], &inputs[1]);
            enc.set_pipeline(&*ctx.pipeline(&format!("moe_route_weights_{}_{}", x.dtype().name(), dt.name()))?);
            enc.set_buffer(0, ins[0].buffer(), 0);
            enc.set_buffer(1, ins[1].buffer(), idx.offset() * 4);
            enc.set_buffer(2, out.buffer(), 0);
            enc.set_value(3, u32_of(x.shape()[1], "experts")?);
            enc.set_value(4, u32_of(idx.shape()[1], "slots")?);
            enc.set_value(5, u32_of(x.offset(), "route offset")?);
            enc.set_value(6, u32::from(norm));
            enc.dispatch_threadgroups(MTLSize::x(x.shape()[0]), MTLSize::x(THREADGROUP));
            Ok(1)
        }
        Prim::GatherQSwiGlu { group, bits } => {
            let (x, idx) = (&inputs[0], &inputs[1]);
            let (n, k) = (node.shape()[2], x.shape()[2]);
            let mut p = gather_params(x, idx, inputs[2].shape()[0], n, k)?;
            p.aux = (-1.0f32).to_bits();
            enc.set_pipeline(&*ctx.pipeline(&format!("gather_qmatvec_swiglu{bits}_{group}_{}", dt.name()))?);
            enc.set_buffer(0, ins[0].buffer(), 0);
            for (slot, j) in [(1, 2), (2, 3), (3, 4), (7, 5), (8, 6), (9, 7)] {
                enc.set_buffer(slot, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
            }
            enc.set_buffer(4, out.buffer(), 0);
            enc.set_bytes(5, &p.to_bytes());
            enc.set_buffer(6, ins[1].buffer(), 0);
            enc.dispatch_threadgroups(MTLSize::new(n.div_ceil(32), x.shape()[0] * x.shape()[1], 1), MTLSize::x(crate::eval::qmv_threads(k)));
            Ok(1)
        }
        Prim::GatherGgufSwiGlu(fmt) => {
            let (x, idx) = (&inputs[0], &inputs[1]);
            let (n, k) = (node.shape()[2], x.shape()[2]);
            let mut p = gather_params(x, idx, inputs[2].shape()[0], n, k)?;
            p.aux = (-1.0f32).to_bits();
            enc.set_pipeline(&*ctx.pipeline(&format!("gather_gguf_qmatvec_swiglu_{}_{}", fmt.name(), dt.name()))?);
            enc.set_buffer(0, ins[0].buffer(), 0);
            for (slot, j) in [(1, 2), (2, 3), (3, 4), (7, 5)] {
                enc.set_buffer(slot, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
            }
            enc.set_buffer(4, out.buffer(), 0);
            enc.set_bytes(5, &p.to_bytes());
            enc.set_buffer(6, ins[1].buffer(), 0);
            enc.dispatch_threadgroups(MTLSize::new(n.div_ceil(32), x.shape()[0] * x.shape()[1], 1), MTLSize::x(crate::eval::qmv_threads(k)));
            Ok(1)
        }
        Prim::GatherMatmul
        | Prim::GatherSegMatmul
        | Prim::GatherQMatmul { .. }
        | Prim::GatherQMatmulT { .. }
        | Prim::GatherGgufMatmul(_)
        | Prim::GatherGgufMatmulT(_) => {
            let (x, idx) = (&inputs[0], &inputs[1]);
            let n = node.shape()[2];
            let (e, k) = (inputs[2].shape()[0], x.shape()[2]);
            let mut p = gather_params(x, idx, e, n, k)?;
            let rows = x.shape()[0] * x.shape()[1];
            // GGUF experts: the planes in buffers 1 and 2 (offsets in their own elements)
            let planes = |enc: &crate::eval::NodeEncoder| {
                for j in 2..4 {
                    enc.set_buffer(j - 1, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
                }
            };
            if prim == Prim::GatherSegMatmul && rows <= GATHER_QMV_MAX_ROWS {
                let w = &inputs[2];
                let ws = w.strides();
                (p.w_es, p.w_ns, p.w_ks, p.w_off) = (ws[0] as i64, ws[1] as i64, ws[2] as i64, w.offset() as i64);
                let tag = crate::eval::matmul::dtype_tag(x.dtype(), node.dtype());
                enc.set_pipeline(&*ctx.pipeline(&format!("gather_seg_matvec_{tag}"))?);
                enc.set_buffer(0, ins[0].buffer(), 0);
                enc.set_buffer(1, ins[2].buffer(), 0);
                enc.set_buffer(4, out.buffer(), 0);
                enc.set_bytes(5, &p.to_bytes());
                enc.set_buffer(6, ins[1].buffer(), 0);
                enc.dispatch_threadgroups(
                    MTLSize::new(n.div_ceil(crate::eval::matmul::SEG_MV_COLS), rows, 1),
                    MTLSize::x(crate::eval::matmul::seg_mv_threads(k)),
                );
                return Ok(1);
            }
            if let Prim::GatherGgufMatmul(fmt) = prim
                && rows <= GATHER_QMV_MAX_ROWS
            {
                enc.set_pipeline(&*ctx.pipeline(&format!("gather_gguf_qmatvec_{}_{}", fmt.name(), dt.name()))?);
                enc.set_buffer(0, ins[0].buffer(), 0);
                planes(enc);
                enc.set_buffer(4, out.buffer(), 0);
                enc.set_bytes(5, &p.to_bytes());
                enc.set_buffer(6, ins[1].buffer(), 0);
                enc.dispatch_threadgroups(MTLSize::new(n.div_ceil(32), rows, 1), MTLSize::x(crate::eval::qmv_threads(k)));
                return Ok(1);
            }
            if let Prim::GatherQMatmul { group, bits } = prim
                && rows <= GATHER_QMV_MAX_ROWS
            {
                enc.set_pipeline(&*ctx.pipeline(&format!("gather_qmatvec{bits}_{group}_{}", dt.name()))?);
                enc.set_buffer(0, ins[0].buffer(), 0);
                for j in 2..5 {
                    enc.set_buffer(j - 1, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
                }
                enc.set_buffer(4, out.buffer(), 0);
                enc.set_bytes(5, &p.to_bytes());
                enc.set_buffer(6, ins[1].buffer(), 0);
                enc.dispatch_threadgroups(MTLSize::new(n.div_ceil(32), rows, 1), MTLSize::x(crate::eval::qmv_threads(k)));
                return Ok(1);
            }
            // bucket the rows by expert (deterministic counting sort), then one tile per
            // (expert, up to TILE_M rows) and TILE_N columns
            // few rows per expert (prefill of a many-expert layer: T * k / E): 32-row tiles
            let small = !matches!(prim, Prim::GatherMatmul) && rows <= e * GATHER_SMALL_ROWS_PER_EXPERT;
            let bm = if small { MatmulParams::SMALL_TILE_M } else { MatmulParams::TILE_M };
            let max_items = rows.div_ceil(bm) + e + 1;
            if max_items > 65535 {
                return Err(Error::Unsupported(format!("gather_matmul over {rows} rows and {e} experts: too many tiles")));
            }
            p.max_items = max_items as u32;
            let (sc, built) = match bucket {
                MoeBucket::Build(sc) => {
                    enc.set_pipeline(&*ctx.pipeline("moe_bucket")?);
                    enc.set_buffer(0, ins[1].buffer(), 0);
                    enc.set_buffer(1, sc.buffer(), 0);
                    enc.set_bytes(2, &p.to_bytes());
                    enc.set_value(3, bm as u32);
                    enc.dispatch_threadgroups(MTLSize::x(1), MTLSize::x(THREADGROUP));
                    (sc, 1usize)
                }
                MoeBucket::Reuse(sc) => (sc, 0usize),
                MoeBucket::None => return Err(Error::Internal("bucketed gather_matmul without moe_bucket scratch".into())),
            };
            match prim {
                Prim::GatherQMatmul { group, bits } => {
                    let kind = if small { "gather_qmatmul_small" } else { "gather_qmatmul" };
                    enc.set_pipeline(&*ctx.pipeline(&format!("{kind}{bits}_{group}_{}", dt.name()))?);
                    for j in 2..5 {
                        enc.set_buffer(j - 1, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
                    }
                }
                Prim::GatherQMatmulT { group, bits } => {
                    let kind = if small { "gather_qmatmul_t_small" } else { "gather_qmatmul_t" };
                    enc.set_pipeline(&*ctx.pipeline(&format!("{kind}{bits}_{group}_{}", dt.name()))?);
                    for j in 2..5 {
                        enc.set_buffer(j - 1, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
                    }
                }
                Prim::GatherGgufMatmul(fmt) => {
                    let kind = if small { "gather_gguf_qmatmul_small" } else { "gather_gguf_qmatmul" };
                    enc.set_pipeline(&*ctx.pipeline(&format!("{kind}_{}_{}", fmt.name(), dt.name()))?);
                    planes(enc);
                }
                Prim::GatherGgufMatmulT(fmt) => {
                    let kind = if small { "gather_gguf_qmatmul_t_small" } else { "gather_gguf_qmatmul_t" };
                    enc.set_pipeline(&*ctx.pipeline(&format!("{kind}_{}_{}", fmt.name(), dt.name()))?);
                    planes(enc);
                }
                Prim::GatherSegMatmul => {
                    let w = &inputs[2];
                    let ws = w.strides();
                    (p.w_es, p.w_ns, p.w_ks, p.w_off) = (ws[0] as i64, ws[1] as i64, ws[2] as i64, w.offset() as i64);
                    let tag = crate::eval::matmul::dtype_tag(x.dtype(), node.dtype());
                    let kind = if small { "gather_seg_matmul_small" } else { "gather_seg_matmul" };
                    enc.set_pipeline(&*ctx.pipeline(&format!("{kind}_{tag}"))?);
                    enc.set_buffer(1, ins[2].buffer(), 0);
                }
                _ => {
                    let w = &inputs[2];
                    let ws = w.strides();
                    (p.w_es, p.w_ns, p.w_ks, p.w_off) = (ws[0] as i64, ws[1] as i64, ws[2] as i64, w.offset() as i64);
                    let tag = crate::eval::matmul::dtype_tag(x.dtype(), node.dtype());
                    enc.set_pipeline(&*ctx.pipeline(&format!("gather_matmul_{tag}"))?);
                    enc.set_buffer(1, ins[2].buffer(), 0);
                }
            }
            enc.set_buffer(0, ins[0].buffer(), 0);
            enc.set_buffer(4, out.buffer(), 0);
            enc.set_bytes(5, &p.to_bytes());
            enc.set_buffer(7, sc.buffer(), 0);
            enc.dispatch_threadgroups(MTLSize::new(n.div_ceil(MatmulParams::TILE_N), max_items, 1), MTLSize::new(MatmulParams::THREADS_X, MatmulParams::THREADS_Y, 1));
            Ok(built + 1)
        }
        p => Err(Error::Internal(format!("{p:?} is not a MoE prim"))),
    }
}

/// The window of `st` that view `a` addresses, as stored bits.
fn bits_of(st: &Storage, a: &Array) -> Result<Win<u32>> {
    let (lo, hi) = span(a.shape(), a.strides(), a.offset());
    Ok(Win::new(st.read_bits_range(a.dtype(), lo, hi)?, lo))
}

/// Run `f(i)` for i in 0..n on a few threads, results in index order (each result is
/// computed independently, so the split never changes a bit).
pub(crate) fn par_map<T: Send>(n: usize, f: impl Fn(usize) -> T + Sync) -> Result<Vec<T>> {
    let threads = std::thread::available_parallelism().map_or(1, |p| p.get()).clamp(1, 16).min(n.max(1));
    let chunk = n.div_ceil(threads).max(1);
    std::thread::scope(|s| {
        let handles: Vec<_> = (0..n)
            .step_by(chunk)
            .map(|lo| {
                let f = &f;
                s.spawn(move || (lo..(lo + chunk).min(n)).map(f).collect::<Vec<T>>())
            })
            .collect();
        // join every worker before returning: an unjoined panicked scoped thread would make
        // the scope itself panic
        let joined: Vec<_> = handles.into_iter().map(|h| h.join()).collect();
        let mut out = Vec::with_capacity(n);
        for j in joined {
            out.extend(j.map_err(|_| Error::Internal("CPU worker thread panicked".into()))?);
        }
        Ok(out)
    })
}

/// CPU stream of the MoE prims (the spec, executed directly): stored bits of the output.
pub(crate) fn run_cpu(prim: Prim, node: &Array, inputs: &[Array], ins: &[Arc<Storage>]) -> Result<Vec<u32>> {
    let odt = node.dtype();
    match prim {
        Prim::TopK { k } => {
            let x = &inputs[0];
            let xb = bits_of(&ins[0], x)?;
            let e = x.shape()[x.ndim() - 1];
            let rows = node.size() / k as usize;
            Ok((0..rows)
                .flat_map(|r| {
                    let row: Vec<f32> = (0..e).map(|c| x.dtype().load(xb[x.offset() + r * e + c])).collect();
                    reference::moe::top_k_row(&row, k as usize)
                })
                .collect())
        }
        Prim::RouteTopK { .. } | Prim::RouteWeights { .. } => {
            // the unfused ops' spec: softmax (stored f32), top_k; gather, tree-sum, div, store
            let x = &inputs[0];
            let xb = bits_of(&ins[0], x)?;
            let (t, e) = (x.shape()[0], x.shape()[1]);
            let f32b = |v: f32| f32::from_bits(Dtype::F32.store(v));
            let p_row = |r: usize| -> Vec<f32> {
                let row: Vec<f32> = (0..e).map(|c| x.dtype().load(xb[x.offset() + r * e + c])).collect();
                reference::norm::softmax_row(&row).into_iter().map(f32b).collect()
            };
            if let Prim::RouteTopK { k } = prim {
                return Ok((0..t).flat_map(|r| reference::moe::top_k_row(&p_row(r), k as usize)).collect());
            }
            let idx = &inputs[1];
            let ib = bits_of(&ins[1], idx)?;
            let k = idx.shape()[1];
            let norm = matches!(prim, Prim::RouteWeights { norm: true });
            let mut out = Vec::with_capacity(t * k);
            for r in 0..t {
                let p = p_row(r);
                let w: Vec<f32> = (0..k).map(|j| p.get(ib[idx.offset() + r * k + j] as usize).copied().unwrap_or(f32::NAN)).collect();
                let s = f32b(reference::reduce::sum_row_f32(&w));
                out.extend(w.iter().map(|&v| odt.store(if norm { f32b(reference::ops::div(v, s)) } else { v })));
            }
            Ok(out)
        }
        Prim::GatherQSwiGlu { group, bits } => {
            let part = |j: usize| {
                let i = [inputs[0].clone(), inputs[1].clone(), inputs[j].clone(), inputs[j + 1].clone(), inputs[j + 2].clone()];
                let s = [ins[0].clone(), ins[1].clone(), ins[j].clone(), ins[j + 1].clone(), ins[j + 2].clone()];
                run_cpu(Prim::GatherQMatmul { group, bits }, node, &i, &s)
            };
            let (g, u) = (part(2)?, part(5)?);
            Ok(g.iter().zip(&u).map(|(&a, &b)| odt.store(reference::elementwise::swiglu_f32(odt.load(a), odt.load(b)))).collect())
        }
        Prim::GatherGgufSwiGlu(fmt) => {
            // the unfused definition: both gathered matmuls (stored), then swiglu
            let part = |j: usize| {
                let (i, s) = ([inputs[0].clone(), inputs[1].clone(), inputs[j].clone(), inputs[j + 1].clone()], [ins[0].clone(), ins[1].clone(), ins[j].clone(), ins[j + 1].clone()]);
                run_cpu(Prim::GatherGgufMatmul(fmt), node, &i, &s)
            };
            let (g, u) = (part(2)?, part(4)?);
            Ok(g.iter().zip(&u).map(|(&a, &b)| odt.store(reference::elementwise::swiglu_f32(odt.load(a), odt.load(b)))).collect())
        }
        Prim::GatherMatmul
        | Prim::GatherSegMatmul
        | Prim::GatherQMatmul { .. }
        | Prim::GatherQMatmulT { .. }
        | Prim::GatherGgufMatmul(_)
        | Prim::GatherGgufMatmulT(_) => {
            let (x, idx) = (&inputs[0], &inputs[1]);
            let (xb, ib) = (bits_of(&ins[0], x)?, bits_of(&ins[1], idx)?);
            let (t, s, k) = (x.shape()[0], x.shape()[1], x.shape()[2]);
            let n = node.shape()[2];
            let transposed = matches!(prim, Prim::GatherQMatmulT { .. } | Prim::GatherGgufMatmulT(_));
            // w_rows, w_cols: stored shape [E, w_rows, w_cols] of each expert's matrix
            let (w_rows, w_cols) = if transposed { (k, n) } else { (n, k) };
            let e_count = inputs[2].shape()[0];
            let st = x.strides();
            let xrow = |r: usize| -> Vec<f32> {
                let (tt, j) = (r / s, r % s);
                let base = x.offset() as isize + tt as isize * st[0] + j as isize * st[1];
                (0..k).map(|c| x.dtype().load(xb[(base + c as isize * st[2]) as usize])).collect()
            };
            let ex: Vec<u32> = (0..t * s).map(|r| ib[idx.offset() + r]).collect();
            // the weights each used expert needs, as f32 values w[row * w_cols + col]
            let mut used: Vec<usize> = ex.iter().map(|&e| e as usize).filter(|&e| e < e_count).collect();
            used.sort_unstable();
            used.dedup();
            let round = |v: f32| if transposed { odt.load(odt.store(v)) } else { v };
            let slabs: Vec<Vec<f32>> = match prim {
                Prim::GatherGgufMatmul(fmt) | Prim::GatherGgufMatmulT(fmt) => {
                    // expert e's weights are stored rows e*w_rows .. (e+1)*w_rows of the planes
                    let rows = |j: usize, e: usize| {
                        let (a, w) = (&inputs[j], inputs[j].shape()[2]);
                        ins[j].read_bits_range(a.dtype(), a.offset() + e * w_rows * w, a.offset() + (e + 1) * w_rows * w)
                    };
                    let per = par_map(used.len(), |u| -> Result<Vec<f32>> {
                        let planes = reference::gguf::Planes { qs: rows(2, used[u])?, meta: rows(3, used[u])? };
                        Ok((0..w_rows * w_cols).map(|i| round(reference::gguf::dequant_f32(fmt, &planes, w_cols, i / w_cols, i % w_cols))).collect())
                    })?;
                    per.into_iter().collect::<Result<_>>()?
                }
                Prim::GatherQMatmul { group, bits } | Prim::GatherQMatmulT { group, bits } => {
                    // only the used experts' rows of the planes, as for GGUF experts
                    let rows = |j: usize, e: usize| {
                        let (a, w) = (&inputs[j], inputs[j].shape()[2]);
                        ins[j].read_bits_range(a.dtype(), a.offset() + e * w_rows * w, a.offset() + (e + 1) * w_rows * w)
                    };
                    let spec = reference::quant::QuantSpec { k: w_cols, group: group as usize, bits, dt: odt };
                    let per = par_map(used.len(), |u| -> Result<Vec<f32>> {
                        let (wq, sc, bi) = (rows(2, used[u])?, rows(3, used[u])?, rows(4, used[u])?);
                        Ok((0..w_rows * w_cols).map(|i| round(reference::quant::dequant_f32(&spec, &wq, &sc, &bi, i / w_cols, i % w_cols))).collect())
                    })?;
                    per.into_iter().collect::<Result<_>>()?
                }
                _ => {
                    let w = &inputs[2];
                    let wb = bits_of(&ins[2], w)?;
                    let ws = w.strides();
                    par_map(used.len(), |u| {
                        let e = used[u];
                        (0..n * k)
                            .map(|i| {
                                let off = w.offset() as isize + e as isize * ws[0] + (i / k) as isize * ws[1] + (i % k) as isize * ws[2];
                                w.dtype().load(wb[off as usize])
                            })
                            .collect()
                    })?
                }
            };
            let nan = odt.canonical_nan().unwrap_or(0);
            let segmented = matches!(prim, Prim::GatherSegMatmul | Prim::GatherQMatmul { .. } | Prim::GatherGgufMatmul(_));
            let rows: Vec<Vec<u32>> = par_map(t * s, |r| {
                let e = ex[r] as usize;
                match used.binary_search(&e) {
                    Ok(u) => {
                        let (xr, w) = (xrow(r), &slabs[u]);
                        if transposed {
                            (0..n).map(|j| odt.store(reference::linalg::dot_chain(k, |c| xr[c], |c| w[c * w_cols + j]))).collect()
                        } else if segmented {
                            (0..n).map(|j| odt.store(reference::linalg::seg_dot(k, |c| xr[c], |c| w[j * k + c]))).collect()
                        } else {
                            (0..n).map(|j| odt.store(reference::linalg::dot_chain(k, |c| xr[c], |c| w[j * k + c]))).collect()
                        }
                    }
                    Err(_) => vec![nan; n],
                }
            })?;
            Ok(rows.into_iter().flatten().collect())
        }
        p => Err(Error::Internal(format!("{p:?} is not a MoE prim"))),
    }
}

mod vjp;
pub(crate) use vjp::vjp;

// ---- routing ----------------------------------------------------------------------------

/// Routing of `logits` [T, E] (any float dtype): `(idx, w)` with `idx` U32 [T, k] the
/// selected experts in ascending id and `w` [T, k] their combine weights in `dt`:
/// `p = softmax(f32(logits))`, `w = gather_last(p, idx)`, renormalised by its fixed-tree sum
/// if `norm`, then rounded once to `dt` (docs/FP_CONTRACT.md "Mixture of experts").
///
/// Two fused nodes (moe.metal "fused routing"), always: `idx` (softmax and top-k) and `w`
/// (softmax, gather, sum, divide, cast), each one dispatch and equal bit for bit to
/// [`route_ops`], the same function as separate ops (tests/moe_ops.rs). Measured on M3
/// Ultra, Qwen3-30B-A3B decode: the separate ops are 5 dispatches per layer.
pub fn route(logits: &Array, k: usize, norm: bool, dt: Dtype) -> Result<(Array, Array)> {
    let (t, e) = match logits.shape() {
        &[t, e] if logits.dtype().is_float() => (t, e),
        s => return Err(invalid(format!("route: logits {s:?} {:?} must be float [T, E]", logits.dtype()))),
    };
    let fail = || invalid(format!("route: k = {k} over {e} experts (need 1 <= k <= E <= {MAX_EXPERTS}) or dtype {dt:?}"));
    if k == 0 || k > e || e > MAX_EXPERTS || !dt.is_float() {
        return Err(fail());
    }
    let l = logits.try_contiguous()?;
    let idx = Array::op(Prim::RouteTopK { k: k as u32 }, Dtype::U32, vec![t, k], l.device(), vec![l.clone()])?;
    let w = Array::op(Prim::RouteWeights { norm }, dt, vec![t, k], l.device(), vec![l, idx.clone()])?;
    Ok((idx, w))
}

/// [`route`] as separate ops: the definition the fused nodes equal.
pub fn route_ops(logits: &Array, k: usize, norm: bool, dt: Dtype) -> Result<(Array, Array)> {
    let idx = logits.try_astype(Dtype::F32)?.try_softmax(-1)?.try_top_k(k)?;
    let w = route_weights_ops(logits, &idx, norm, dt)?;
    Ok((idx, w))
}

/// The combine weights of selection `idx` as separate ops: `gather_last(p, idx)`,
/// renormalised by its fixed-tree sum if `norm`, rounded once to `dt`.
fn route_weights_ops(logits: &Array, idx: &Array, norm: bool, dt: Dtype) -> Result<Array> {
    let mut w = logits.try_astype(Dtype::F32)?.try_softmax(-1)?.try_gather_last(idx)?;
    if norm {
        let s = w.try_sum_axes(&[-1], true)?;
        w = w.try_binary(&s, BinaryOp::Div)?;
    }
    w.try_astype(dt)
}

/// `matmul(w [T, 1, k], y [T, k, D])` -> [T, D]: per output one FMA chain over the slots in
/// ascending expert id from +0, rounded once.
pub fn combine(w: &Array, y: &Array) -> Result<Array> {
    let (t, k, d) = (y.shape()[0], y.shape()[1], y.shape()[2]);
    w.try_reshape(&[t, 1, k])?.try_matmul(y)?.try_reshape(&[t, d])
}

/// `1 / (1 + exp(-z))` in f32 as separate ops, rounded once to `dt`.
pub fn sigmoid(z: &Array, dt: Dtype) -> Result<Array> {
    let dev = z.device();
    let z = z.try_astype(Dtype::F32)?;
    let one = Array::scalar(1.0, dev)?;
    let d = one.try_binary(&z.try_neg()?.try_exp()?, BinaryOp::Add)?;
    one.try_binary(&d, BinaryOp::Div)?.try_astype(dt)
}

#[cfg(test)]
mod tests;
