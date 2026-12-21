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
use crate::{BinaryOp, Dtype, Error, Result};
use kernels::{MatmulParams, THREADGROUP};

mod cpu;
mod dispatch;
mod fast_dispatch;
mod layer;
mod vjp;

pub(crate) use cpu::{par_map, run_cpu};
pub(crate) use dispatch::encode_gpu;
pub use layer::{Experts, MoeConfig, MoeTrace, SharedExpert, SparseMoe, V3RoutingConfig, route_v3};
pub(crate) use vjp::vjp;

/// Experts per row the top-k kernel accepts (`RX_MOE_MAX_E` in moe.metal).
pub const MAX_EXPERTS: usize = 4096;

/// Rows (tokens x slots) up to which a quantised gathered matmul uses the matrix-vector
/// schedule (one row per threadgroup row, qmatvec's one lane per (column, K segment), folded
/// in segment order); above, rows are bucketed by expert and tiled. Both give the same bits.
/// Rows (`T * slots`) up to which T2 gathered matmuls use the decode matrix-vector schedule.
pub(crate) const GATHER_QMV_MAX_ROWS: usize = 32;

/// Minimum rows (`T * slots`) at which T1 `ExecMode::Fast` gathered matmuls use indirect-dispatched
/// Minimum `rows` (`T * top_k`) at which T1 fast MoE may switch to `moe_bucket` + indirect
/// dispatch. Sparse MoE layers with `rows <= 48 && rows * 4 < E` (e.g. `M = 4, k = 8, E = 256`
/// MTP verify: `rows = 32`, ~4.6% expert collision rate) stay on direct unbucketed
/// `t1_moe_gguf_qmv{_act}` to skip the bucket sort, full-GPU barrier, and indirect dispatch.
pub(crate) const FAST_GATHER_BUCKET_MIN_ROWS: usize = 32;

/// Whether bucketed T1 MoE (`moe_bucket` + indirect dispatch) is worthwhile over direct
/// per-row `(tok, topk_slot)` QMV dispatch.
#[inline]
pub(crate) const fn use_fast_bucketed_moe(rows: usize, e: usize) -> bool {
    rows >= FAST_GATHER_BUCKET_MIN_ROWS && (rows > 48 || rows.saturating_mul(4) >= e)
}

/// Maximum average rows per expert at which bucketed T1 GGUF MoE (`rows >= 32`) uses the coalesced
/// bucketed QMV kernels (`t1_moe_gguf_bucket_qmv{_act}`, `BN = 8`, fused `gate+up+SwiGLU|GeGLU`,
/// reading each active expert's weights once across 2 rows per chunk) instead of `mm32`.
pub(crate) const FAST_GATHER_BUCKET_QMV_MAX_PER_EXPERT: usize = 4;

/// Average rows per expert up to which the bucketed prefill schedule uses 32-row tiles
/// (`RxMmSmall` / `t1_moe_gguf_mm32`, `8.25 KiB` SRAM = 3 TGs/CU) instead of 64-row ones
/// (`RxMmBig` / `t1_moe_gguf_mm64`, `18.5 KiB` SRAM = 1 TG/CU). `256` keeps both 128-expert
/// (`Gemma 4`, `128` avg rows/expert) and 64-expert (`GLM-4.7`, `128` avg rows/expert) `M = 2048`
/// prefill chunks on the 3-TG/CU `32 x 64` tile while halving ragged tail-tile padding waste.
/// Bit-identical either way.
pub(crate) const GATHER_SMALL_ROWS_PER_EXPERT: usize = 256;

/// Buffer slots a single-projection gathered-matmul dispatch binds (x, idx, weight planes,
/// output, params, bucket scratch): a constant, whatever the number of experts (fused
/// two-projection SwiGLU decode kernels bind the second projection's planes in slots 7..=9).
pub const GATHER_BUFFER_SLOTS: usize = 8;

/// Pre-allocated or reused expert-bucketing scratch (plus indirect-dispatch table metadata) passed
/// into [`encode_gpu`] by `eval`.
#[derive(Copy, Clone)]
pub(crate) enum MoeBucket<'a> {
    None,
    Build { sc: &'a Storage, ind_off: usize, gx: [u32; 4] },
    Reuse { sc: &'a Storage, ind_off: usize, gx: [u32; 4] },
}

/// Serialize 4 indirect `grid.x` entries as Metal `uint4` (16 little-endian bytes).
pub(super) fn gx_bytes(gx: [u32; 4]) -> [u8; 16] {
    let mut b = [0u8; 16];
    for (i, v) in gx.into_iter().enumerate() {
        b[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    b
}

/// Bucket scratch layout + 4 indirect-dispatch `grid.x` slots written at `ind_off` bytes.
pub(crate) struct MoeBucketSpec {
    pub rows: usize,
    pub e: usize,
    pub bm: usize,
    pub bytes: usize,
    pub ind_off: usize,
    pub gx: [u32; 4],
}

/// Bucket scratch specification when `prim` runs the bucketed MoE schedule.
pub(crate) fn bucket_spec(
    prim: Prim,
    node: &Array,
    inputs: &[Array],
    has_simdgroup_f16: bool,
) -> Result<Option<MoeBucketSpec>> {
    let is_gather = matches!(
        prim,
        Prim::GatherMatmul
            | Prim::FastGatherMatmul
            | Prim::GatherMatmulDw { .. }
            | Prim::GatherSegMatmul
            | Prim::GatherQMatmul { .. }
            | Prim::GatherQMatmulT { .. }
            | Prim::GatherGgufMatmul(_)
            | Prim::FastGatherGgufMatmul(_)
            | Prim::FastGatherGgufAct { .. }
            | Prim::FastGatherGgufSwiGluOai { .. }
            | Prim::FastGatherGgufMatmulBias(_)
            | Prim::GatherGgufMatmulT(_)
    );
    if !is_gather {
        return Ok(None);
    }
    let rows = inputs[0].shape()[0] * inputs[0].shape()[1];
    let k = inputs[0].shape()[2];
    let e = match prim {
        Prim::GatherMatmulDw { e } => e as usize,
        _ => inputs[2].shape()[0],
    };
    let fast_bucket = use_fast_bucketed_moe(rows, e);
    let is_fast_bucketed = has_simdgroup_f16
        && match prim {
            Prim::FastGatherMatmul => fast_bucket,
            Prim::FastGatherGgufMatmul(fmt) => {
                fast_bucket && crate::eval::fast_quant::supports_t1_fused_gguf(fmt)
            }
            Prim::FastGatherGgufAct { fmt, .. }
            | Prim::FastGatherGgufSwiGluOai { fmt, .. }
            | Prim::FastGatherGgufMatmulBias(fmt) => {
                fast_bucket
                    && k.is_multiple_of(32)
                    && crate::eval::fast_quant::supports_t1_fused_gguf(fmt)
            }
            _ => false,
        };
    if !is_fast_bucketed
        && matches!(
            prim,
            Prim::FastGatherGgufAct { .. }
                | Prim::FastGatherGgufSwiGluOai { .. }
                | Prim::FastGatherGgufMatmulBias(_)
        )
    {
        return Ok(None);
    }
    if !is_fast_bucketed
        && matches!(
            prim,
            Prim::FastGatherGgufMatmul(fmt)
                if has_simdgroup_f16
                    && crate::eval::fast_quant::supports_t1_fused_gguf(fmt)
                    && k.is_multiple_of(32)
        )
    {
        return Ok(None);
    }
    if !is_fast_bucketed
        && matches!(
            prim,
            Prim::GatherMatmul
                | Prim::FastGatherMatmul
                | Prim::GatherSegMatmul
                | Prim::GatherQMatmul { .. }
                | Prim::GatherGgufMatmul(_)
                | Prim::FastGatherGgufMatmul(_)
        )
        && rows <= GATHER_QMV_MAX_ROWS
    {
        return Ok(None);
    }
    let is_fast_act = matches!(
        prim,
        Prim::FastGatherGgufAct { .. }
            | Prim::FastGatherGgufSwiGluOai { .. }
            | Prim::FastGatherGgufMatmulBias(_)
    );
    let small = is_fast_act || rows <= e * GATHER_SMALL_ROWS_PER_EXPERT;
    let bm = if small { MatmulParams::SMALL_TILE_M } else { MatmulParams::TILE_M };
    let max_items = rows.div_ceil(bm) + e + 1;
    if max_items > 65535 {
        return Err(Error::Unsupported(format!("gather_matmul over {rows} rows and {e} experts: too many tiles")));
    }
    let base_words = 1 + 3 * max_items + rows + (e + 1) * (1 + THREADGROUP / 32);
    let n = if matches!(prim, Prim::GatherMatmulDw { .. }) { 0 } else { node.shape()[2] };
    let gx = [
        u32::try_from(n.div_ceil(8)).unwrap_or(0),
        u32::try_from(k.div_ceil(8)).unwrap_or(0),
        u32::try_from(n.div_ceil(64)).unwrap_or(0),
        u32::try_from(k.div_ceil(64)).unwrap_or(0),
    ];
    Ok(Some(MoeBucketSpec {
        rows,
        e,
        bm,
        bytes: (base_words + 12) * 4,
        ind_off: base_words * 4,
        gx,
    }))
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

    /// Tier T1 fast gathered dense matmul (`ExecMode::Fast`, hardware `simdgroup_matrix`).
    pub fn try_fast_gather_matmul(&self, idx: &Array, w: &Array) -> Result<Array> {
        self.gather_matmul_out(idx, w, self.dtype(), Prim::FastGatherMatmul)
    }

    /// Tier T1 fast mixed-output gathered dense matmul `(T_w, U32, T_w) -> F32` (`ExecMode::Fast`).
    pub fn try_fast_gather_matmul_f32(&self, idx: &Array, w: &Array) -> Result<Array> {
        self.gather_matmul_out(idx, w, Dtype::F32, Prim::FastGatherMatmul)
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

    /// Tier T1 fast gathered GGUF matmul (`ExecMode::Fast`, hardware `simdgroup_matrix`).
    pub fn try_fast_gather_gguf_matmul(&self, idx: &Array, w: &GgufWeight) -> Result<Array> {
        let (ins, shape) = self.gguf_gather_inputs(idx, w)?;
        Array::op(Prim::FastGatherGgufMatmul(w.format()), self.dtype(), shape, self.device(), ins)
    }

    /// Tier T1 fast `swiglu(gather_gguf(gate), gather_gguf(up))`: sparse decode uses direct
    /// `t1_moe_gguf_qmv_act`, `rows <= E*4` uses `t1_moe_gguf_bucket_qmv_act`, and prefill
    /// (`rows > E*4`) uses SG-split `t1_moe_gguf_mm32_act` (sharing `moe_bucket` with `down`).
    pub fn try_fast_gather_gguf_swiglu(&self, idx: &Array, gate: &GgufWeight, up: &GgufWeight) -> Result<Array> {
        let (gi, shape) = self.gguf_gather_inputs(idx, gate)?;
        let (ui, _) = self.gguf_gather_inputs(idx, up)?;
        let rows = shape[0] * shape[1];
        let e = gate.shape()[0];
        let k = self.shape()[2];
        let fused_t1 = crate::eval::fast_quant::supports_t1_fused_gguf(gate.format());
        let max_rows = if fused_t1 {
            if k.is_multiple_of(32) { e.saturating_mul(4) } else { 0 }
        } else {
            GATHER_QMV_MAX_ROWS
        };
        if !fusable_experts(gate, up) || rows > max_rows {
            return Array::try_swiglu(
                &self.try_fast_gather_gguf_matmul(idx, gate)?,
                &self.try_fast_gather_gguf_matmul(idx, up)?,
            );
        }
        let ins = gi.into_iter().chain(ui.into_iter().skip(2)).collect();
        let prim = if fused_t1 {
            Prim::FastGatherGgufAct { fmt: gate.format(), is_geglu: false }
        } else {
            Prim::GatherGgufSwiGlu(gate.format())
        };
        Array::op(prim, self.dtype(), shape, self.device(), ins)
    }

    /// `swiglu(x.gather_gguf_matmul(idx, gate), x.gather_gguf_matmul(idx, up))` (the MoE
    /// layer's gate and up). One fused node (gguf_moe.metal `gather_gguf_qmatvec_swiglu`) when
    /// the rows take the matrix-vector schedule (T * slots <= `GATHER_QMV_MAX_ROWS`: decode)
    /// and gate and up share format and shape; otherwise the separate ops. Same bits either
    /// way. Measured on M3 Ultra, Qwen3-30B-A3B decode: 3 dispatches per layer become one.
    pub fn try_gather_gguf_swiglu(&self, idx: &Array, gate: &GgufWeight, up: &GgufWeight) -> Result<Array> {
        let (gi, shape) = self.gguf_gather_inputs(idx, gate)?;
        let (ui, _) = self.gguf_gather_inputs(idx, up)?;
        if !fusable_experts(gate, up) || shape[0] * shape[1] > GATHER_QMV_MAX_ROWS {
            return Array::try_swiglu(&self.try_gather_gguf_matmul(idx, gate)?, &self.try_gather_gguf_matmul(idx, up)?);
        }
        let ins = gi.into_iter().chain(ui.into_iter().skip(2)).collect();
        Array::op(Prim::GatherGgufSwiGlu(gate.format()), self.dtype(), shape, self.device(), ins)
    }

    /// `geglu(x.gather_gguf_matmul(idx, gate), x.gather_gguf_matmul(idx, up))` (Gemma 4 MoE,
    /// `0-ULP` T2): one fused dispatch when `T * slots <= GATHER_QMV_MAX_ROWS` and gate/up share
    /// format and shape, otherwise falls back to separate matmuls + `geglu`.
    pub fn try_gather_gguf_geglu(
        &self,
        idx: &Array,
        gate: &GgufWeight,
        up: &GgufWeight,
        mm: crate::MatmulImpl,
    ) -> Result<Array> {
        let (gi, shape) = self.gguf_gather_inputs(idx, gate)?;
        let (ui, _) = self.gguf_gather_inputs(idx, up)?;
        let use_fast = mm == crate::MatmulImpl::Fast
            && crate::eval::fast_quant::supports_t1_fused_gguf(gate.format());
        let rows = shape[0] * shape[1];
        let e = gate.shape()[0];
        let k = self.shape()[2];
        let max_qmv = if use_fast {
            if k.is_multiple_of(32) { e.saturating_mul(4) } else { 0 }
        } else {
            GATHER_QMV_MAX_ROWS
        };
        if !fusable_experts(gate, up) || rows > max_qmv {
            let g = if mm == crate::MatmulImpl::Fast {
                self.try_fast_gather_gguf_matmul(idx, gate)?
            } else {
                self.try_gather_gguf_matmul(idx, gate)?
            };
            let u = if mm == crate::MatmulImpl::Fast {
                self.try_fast_gather_gguf_matmul(idx, up)?
            } else {
                self.try_gather_gguf_matmul(idx, up)?
            };
            return crate::gemma4::geglu(&g, &u);
        }
        let ins = gi.into_iter().chain(ui.into_iter().skip(2)).collect();
        let prim = if use_fast {
            Prim::FastGatherGgufAct { fmt: gate.format(), is_geglu: true }
        } else {
            Prim::GatherGgufGeglu(gate.format())
        };
        Array::op(prim, self.dtype(), shape, self.device(), ins)
    }

    /// Tier T1 fast fused `swiglu_oai(gather_gguf(gate) + gate_bias, gather_gguf(up) + up_bias)`
    /// for gpt-oss decode (`rows <= E * 4`, `k % 32 == 0`, supported T1 GGUF format). Falls back
    /// cleanly to the separate Fast matmuls + expert bias + `swiglu_oai` on prefill or ineligible shapes.
    #[allow(clippy::too_many_arguments)]
    pub fn try_fast_gather_gguf_swiglu_oai(
        &self,
        idx: &Array,
        gate: &GgufWeight,
        up: &GgufWeight,
        gate_bias: &Array,
        up_bias: &Array,
        alpha: f32,
        limit: f32,
    ) -> Result<Array> {
        let (gi, shape) = self.gguf_gather_inputs(idx, gate)?;
        let (ui, _) = self.gguf_gather_inputs(idx, up)?;
        let (e, n, k) = (gate.shape()[0], shape[2], self.shape()[2]);
        for (name, b) in [("gate_bias", gate_bias), ("up_bias", up_bias)] {
            if b.shape() != [e, n] || !b.dtype().is_float() || b.device() != self.device() {
                return Err(invalid(format!(
                    "fast_gather_gguf_swiglu_oai: {name} {:?} {:?} on {:?} must be float [{e}, {n}] on {:?}",
                    b.shape(),
                    b.dtype(),
                    b.device(),
                    self.device()
                )));
            }
        }
        let rows = shape[0] * shape[1];
        let can_fuse = self.device() == crate::Device::Gpu
            && crate::eval::fast_norm::fast_fusion_caps().0
            && fusable_experts(gate, up)
            && crate::eval::fast_quant::supports_t1_fused_gguf(gate.format())
            && k.is_multiple_of(32)
            && rows <= e.saturating_mul(FAST_GATHER_BUCKET_QMV_MAX_PER_EXPERT);
        if !can_fuse {
            let g = crate::gpt_oss::add_expert_bias(&self.try_fast_gather_gguf_matmul(idx, gate)?, gate_bias, idx)?;
            let u = crate::gpt_oss::add_expert_bias(&self.try_fast_gather_gguf_matmul(idx, up)?, up_bias, idx)?;
            return crate::gpt_oss::swiglu_oai(&g, &u, alpha, limit);
        }
        let gb = gate_bias.try_astype(self.dtype())?.try_contiguous()?;
        let ub = up_bias.try_astype(self.dtype())?.try_contiguous()?;
        let mut ins: Vec<Array> = gi.into_iter().chain(ui.into_iter().skip(2)).collect();
        ins.push(gb);
        ins.push(ub);
        Array::op(
            Prim::FastGatherGgufSwiGluOai {
                fmt: gate.format(),
                alpha_bits: alpha.to_bits(),
                limit_bits: limit.to_bits(),
            },
            self.dtype(),
            shape,
            self.device(),
            ins,
        )
    }

    /// Tier T1 fast fused `gather_gguf_matmul(w) + bias[idx]` for gpt-oss decode (`down_proj` +
    /// `down_bias`, `rows <= E * 4`, `k % 32 == 0`, supported T1 GGUF format). Falls back cleanly
    /// to `try_fast_gather_gguf_matmul` + `add_expert_bias` on prefill or ineligible shapes.
    pub fn try_fast_gather_gguf_matmul_bias(&self, idx: &Array, w: &GgufWeight, bias: &Array) -> Result<Array> {
        let (mut ins, shape) = self.gguf_gather_inputs(idx, w)?;
        let (e, n, k) = (w.shape()[0], shape[2], self.shape()[2]);
        if bias.shape() != [e, n] || !bias.dtype().is_float() || bias.device() != self.device() {
            return Err(invalid(format!(
                "fast_gather_gguf_matmul_bias: bias {:?} {:?} on {:?} must be float [{e}, {n}] on {:?}",
                bias.shape(),
                bias.dtype(),
                bias.device(),
                self.device()
            )));
        }
        let rows = shape[0] * shape[1];
        let can_fuse = self.device() == crate::Device::Gpu
            && crate::eval::fast_norm::fast_fusion_caps().0
            && crate::eval::fast_quant::supports_t1_fused_gguf(w.format())
            && k.is_multiple_of(32)
            && rows <= e.saturating_mul(FAST_GATHER_BUCKET_QMV_MAX_PER_EXPERT);
        if !can_fuse {
            let y = self.try_fast_gather_gguf_matmul(idx, w)?;
            return crate::gpt_oss::add_expert_bias(&y, bias, idx);
        }
        ins.push(bias.try_astype(self.dtype())?.try_contiguous()?);
        Array::op(Prim::FastGatherGgufMatmulBias(w.format()), self.dtype(), shape, self.device(), ins)
    }

    /// The inputs [x, idx, qs, meta] and output shape [T, slots, N] of a GGUF gathered matmul.
    fn gguf_gather_inputs(&self, idx: &Array, w: &GgufWeight) -> Result<(Vec<Array>, Vec<usize>)> {
        let &[e, n, k] = w.shape() else {
            return Err(invalid(format!("gather_gguf_matmul: experts of shape {:?} must be [E, N, K]", w.shape())));
        };
        if w.device() != self.device() || e.checked_mul(w.expert_stride_rows()).is_none_or(|r| u32::try_from(r).is_err()) {
            return Err(invalid(format!("gather_gguf_matmul: x on {:?}, experts {:?} on {:?} (E * rows per expert must be below 2^32)", self.device(), w.shape(), w.device())));
        }
        let (t, s) = self.gather_checks(idx, e, k, "gather_gguf_matmul")?;
        let (qs, meta) = w.expert_planes()?;
        Ok((vec![self.clone(), idx.try_contiguous()?, qs, meta], vec![t, s, n]))
    }
}

/// Whether one fused dispatch can read `gate` and `up`: the kernels take a single expert stride (rows between
/// experts in the stored planes), so a split view of a fused stack and a contiguous weight do not pair.
fn fusable_experts(gate: &GgufWeight, up: &GgufWeight) -> bool {
    gate.format() == up.format() && gate.shape() == up.shape() && gate.expert_stride_rows() == up.expert_stride_rows()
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
    let l = if logits.strides()[1] == 1 && logits.strides()[0] >= 0 && u32::try_from(logits.strides()[0]).is_ok() {
        logits.clone()
    } else {
        logits.try_contiguous()?
    };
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
/// ascending expert id from +0, rounded once. Uses coalesced `Prim::MoeCombine` for multi-token
/// prefill (`T > 4`), keeping `Prim::Matmul` for decode (`T <= 4`) so fused `matvec` heads and
/// decode dispatch counts remain identical.
pub fn combine(w: &Array, y: &Array) -> Result<Array> {
    if y.ndim() != 3 || w.ndim() != 2 {
        return Err(invalid(format!("moe::combine expects w [T, k] and y [T, k, D], got {:?} and {:?}", w.shape(), y.shape())));
    }
    let (t, k, d) = (y.shape()[0], y.shape()[1], y.shape()[2]);
    if w.shape() != [t, k] || w.dtype() != y.dtype() || w.device() != y.device() || !y.dtype().is_float() {
        return w.try_reshape(&[t, 1, k])?.try_matmul(y)?.try_reshape(&[t, d]);
    }
    if t > 4 && t.checked_mul(d).and_then(|n| u32::try_from(n).ok()).is_some() && u32::try_from(k).is_ok() {
        let wc = w.try_contiguous()?;
        let yc = y.try_contiguous()?;
        return Array::op(Prim::MoeCombine, y.dtype(), vec![t, d], y.device(), vec![wc, yc]);
    }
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
