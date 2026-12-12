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

use crate::alloc::Storage;
use crate::array::{Array, Prim, invalid};
use crate::layout::{Win, span};
use crate::nn::{Linear, Mlp, Quantization, Weights};
use crate::GgufWeight;
use crate::{BinaryOp, Dtype, Error, Result};
use kernels::metal::MTLSize;
use kernels::{GatherParams, MatmulParams, THREADGROUP};
use std::sync::Arc;

/// Experts per row the top-k kernel accepts (`RX_MOE_MAX_E` in moe.metal).
pub const MAX_EXPERTS: usize = 4096;

/// Rows (tokens x slots) up to which a quantised gathered matmul uses the matrix-vector
/// schedule (one row per threadgroup row, qmatvec's one lane per (column, K segment), folded
/// in segment order); above, rows are bucketed by expert and tiled. Both give the same bits.
pub(crate) const GATHER_QMV_MAX_ROWS: usize = 32;

/// Average rows per expert up to which the bucketed prefill schedule uses 32-row tiles
/// (`RxMmSmall`) instead of 64-row ones. Bit-identical either way.
pub(crate) const GATHER_SMALL_ROWS_PER_EXPERT: usize = 48;

/// Buffer slots a gathered-matmul dispatch binds (x, idx, weight planes, output, params,
/// bucket scratch): a constant, whatever the number of experts.
pub const GATHER_BUFFER_SLOTS: usize = 8;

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
            && kernels::row_len(e).is_ok(); // moe_bucket's `b <= E` loop steps by the threadgroup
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
    /// an index >= E gives a row of canonical NaN. Differentiable w.r.t. x only (experts are
    /// frozen).
    pub fn try_gather_matmul(&self, idx: &Array, w: &Array) -> Result<Array> {
        if w.ndim() != 3 || w.dtype() != self.dtype() || w.device() != self.device() {
            return Err(invalid(format!("gather_matmul: experts {:?} {:?} must be [E, N, K] of x's dtype {:?}", w.shape(), w.dtype(), self.dtype())));
        }
        let (t, s) = self.gather_checks(idx, w.shape()[0], w.shape()[2], "gather_matmul")?;
        let shape = vec![t, s, w.shape()[1]];
        Array::op(Prim::GatherMatmul, self.dtype(), shape, self.device(), vec![self.clone(), idx.try_contiguous()?, w.clone()])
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
fn check_packed(wq: &Array, scales: &Array, biases: &Array, group: usize, bits: u32) -> Result<(usize, usize, usize)> {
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
    scratch: &mut Vec<Arc<Storage>>,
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
        Prim::GatherMatmul | Prim::GatherQMatmul { .. } | Prim::GatherGgufMatmul(_) => {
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
            // + the bucketing's per-simdgroup counts (moe.metal `moe_bucket`)
            let words = 1 + 3 * max_items + rows + (e + 1) * (1 + THREADGROUP / 32);
            let sc = Arc::new(Storage::alloc(words * 4)?);
            enc.set_pipeline(&*ctx.pipeline("moe_bucket")?);
            enc.set_buffer(0, ins[1].buffer(), 0);
            enc.set_buffer(1, sc.buffer(), 0);
            enc.set_bytes(2, &p.to_bytes());
            enc.set_value(3, bm as u32);
            enc.dispatch_threadgroups(MTLSize::x(1), MTLSize::x(THREADGROUP));
            match prim {
                Prim::GatherQMatmul { group, bits } => {
                    let kind = if small { "gather_qmatmul_small" } else { "gather_qmatmul" };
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
                _ => {
                    let w = &inputs[2];
                    let ws = w.strides();
                    (p.w_es, p.w_ns, p.w_ks, p.w_off) = (ws[0] as i64, ws[1] as i64, ws[2] as i64, w.offset() as i64);
                    enc.set_pipeline(&*ctx.pipeline(&format!("gather_matmul_{}", dt.name()))?);
                    enc.set_buffer(1, ins[2].buffer(), 0);
                }
            }
            enc.set_buffer(0, ins[0].buffer(), 0);
            enc.set_buffer(4, out.buffer(), 0);
            enc.set_bytes(5, &p.to_bytes());
            enc.set_buffer(7, sc.buffer(), 0);
            enc.dispatch_threadgroups(MTLSize::new(n.div_ceil(MatmulParams::TILE_N), max_items, 1), MTLSize::new(MatmulParams::THREADS_X, MatmulParams::THREADS_Y, 1));
            scratch.push(sc);
            Ok(2)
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
        Prim::GatherGgufSwiGlu(fmt) => {
            // the unfused definition: both gathered matmuls (stored), then swiglu
            let part = |j: usize| {
                let (i, s) = ([inputs[0].clone(), inputs[1].clone(), inputs[j].clone(), inputs[j + 1].clone()], [ins[0].clone(), ins[1].clone(), ins[j].clone(), ins[j + 1].clone()]);
                run_cpu(Prim::GatherGgufMatmul(fmt), node, &i, &s)
            };
            let (g, u) = (part(2)?, part(4)?);
            Ok(g.iter().zip(&u).map(|(&a, &b)| odt.store(reference::elementwise::swiglu_f32(odt.load(a), odt.load(b)))).collect())
        }
        Prim::GatherMatmul | Prim::GatherQMatmul { .. } | Prim::GatherGgufMatmul(_) => {
            let (x, idx) = (&inputs[0], &inputs[1]);
            let (xb, ib) = (bits_of(&ins[0], x)?, bits_of(&ins[1], idx)?);
            let (t, s, k) = (x.shape()[0], x.shape()[1], x.shape()[2]);
            let n = node.shape()[2];
            let e_count = inputs[2].shape()[0];
            let st = x.strides();
            let xrow = |r: usize| -> Vec<f32> {
                let (tt, j) = (r / s, r % s);
                let base = x.offset() as isize + tt as isize * st[0] + j as isize * st[1];
                (0..k).map(|c| x.dtype().load(xb[(base + c as isize * st[2]) as usize])).collect()
            };
            let ex: Vec<u32> = (0..t * s).map(|r| ib[idx.offset() + r]).collect();
            // the weights each used expert needs, as f32 values w[n * K + c]
            let mut used: Vec<usize> = ex.iter().map(|&e| e as usize).filter(|&e| e < e_count).collect();
            used.sort_unstable();
            used.dedup();
            let slabs: Vec<Vec<f32>> = match prim {
                Prim::GatherGgufMatmul(fmt) => {
                    // expert e's weights are stored rows e*N .. e*N + N-1 of the planes: read only
                    // the used experts' rows (decode uses k of E), never the whole planes
                    let rows = |j: usize, e: usize| {
                        let (a, w) = (&inputs[j], inputs[j].shape()[2]);
                        ins[j].read_bits_range(a.dtype(), a.offset() + e * n * w, a.offset() + (e + 1) * n * w)
                    };
                    let per = par_map(used.len(), |u| -> Result<Vec<f32>> {
                        let planes = reference::gguf::Planes { qs: rows(2, used[u])?, meta: rows(3, used[u])? };
                        Ok((0..n * k).map(|i| reference::gguf::dequant_f32(fmt, &planes, k, i / k, i % k)).collect())
                    })?;
                    per.into_iter().collect::<Result<_>>()?
                }
                Prim::GatherQMatmul { group, bits } => {
                    // only the used experts' rows of the planes, as for GGUF experts
                    let rows = |j: usize, e: usize| {
                        let (a, w) = (&inputs[j], inputs[j].shape()[2]);
                        ins[j].read_bits_range(a.dtype(), a.offset() + e * n * w, a.offset() + (e + 1) * n * w)
                    };
                    let spec = reference::quant::QuantSpec { k, group: group as usize, bits, dt: odt };
                    let per = par_map(used.len(), |u| -> Result<Vec<f32>> {
                        let (wq, sc, bi) = (rows(2, used[u])?, rows(3, used[u])?, rows(4, used[u])?);
                        Ok((0..n * k).map(|i| reference::quant::dequant_f32(&spec, &wq, &sc, &bi, i / k, i % k)).collect())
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
            let quantised = !matches!(prim, Prim::GatherMatmul);
            let rows: Vec<Vec<u32>> = par_map(t * s, |r| {
                let e = ex[r] as usize;
                match used.binary_search(&e) {
                    Ok(u) => {
                        let (xr, w) = (xrow(r), &slabs[u]);
                        // quantised experts: the segmented definition over f32 weights; dense: one chain
                        if quantised {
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

/// Input cotangents of the MoE prims. Expert weights are frozen and `idx` is an index:
/// neither gets a gradient. `dx[t, j, :] = g[t, j, :] @ W_e` (the transposed gathered
/// matmul over the dense or dequantised experts).
pub(crate) fn vjp(prim: Prim, inputs: &[Array], g: &Array) -> Result<Vec<Option<Array>>> {
    match prim {
        Prim::TopK { .. } | Prim::RouteTopK { .. } => Ok(vec![None]),
        Prim::GatherGgufSwiGlu(fmt) => {
            // the unfused graph's VJP (both gathered matmuls, then swiglu)
            let (x, idx) = (&inputs[0], &inputs[1]);
            let mk = |p: &Array, j: usize| Array::op(Prim::GatherGgufMatmul(fmt), g.dtype(), g.shape().to_vec(), g.device(), vec![p.clone(), idx.clone(), inputs[j].clone(), inputs[j + 1].clone()]);
            let f = |p: &[Array]| Ok(vec![Array::try_swiglu(&mk(&p[0], 2)?, &mk(&p[0], 4)?)?]);
            let (_, gx) = crate::grad::vjp(f, std::slice::from_ref(x), std::slice::from_ref(g))?;
            Ok(vec![gx.into_iter().next(), None, None, None, None, None])
        }
        Prim::RouteWeights { norm } => {
            // the unfused graph's VJP, with the forward's selection node
            let idx = &inputs[1];
            let f = |p: &[Array]| Ok(vec![route_weights_ops(&p[0], idx, norm, g.dtype())?]);
            let (_, gl) = crate::grad::vjp(f, &inputs[..1], std::slice::from_ref(g))?;
            Ok(vec![gl.into_iter().next(), None])
        }
        Prim::GatherMatmul => {
            let wt = inputs[2].try_transpose(&[0, 2, 1])?;
            Ok(vec![Some(g.try_gather_matmul(&inputs[1], &wt)?), None, None])
        }
        Prim::GatherQMatmul { group, bits } => {
            let (wq, sc, bi) = (&inputs[2], &inputs[3], &inputs[4]);
            let (e, n) = (wq.shape()[0], wq.shape()[1]);
            let flat = |a: &Array| a.try_reshape(&[e * n, a.shape()[2]]);
            let w = Array::try_dequantize(&flat(wq)?, &flat(sc)?, &flat(bi)?, group as usize, bits)?;
            let k = w.shape()[1];
            let wt = w.try_reshape(&[e, n, k])?.try_transpose(&[0, 2, 1])?;
            Ok(vec![Some(g.try_gather_matmul(&inputs[1], &wt)?), None, None, None, None])
        }
        Prim::GatherGgufMatmul(fmt) => {
            // the stored dequantised experts in g's dtype (as gguf_matmul's VJP), transposed
            let (qs, meta) = (&inputs[2], &inputs[3]);
            let (e, n, k) = (qs.shape()[0], qs.shape()[1], qs.shape()[2] * fmt.per_word());
            let flat = |a: &Array| a.try_reshape(&[e * n, a.shape()[2]]);
            let w = Array::op(Prim::GgufDequantize(fmt), g.dtype(), vec![e * n, k], g.device(), vec![flat(qs)?, flat(meta)?])?;
            let wt = w.try_reshape(&[e, n, k])?.try_transpose(&[0, 2, 1])?;
            Ok(vec![Some(g.try_gather_matmul(&inputs[1], &wt)?), None, None, None])
        }
        p => Err(Error::Internal(format!("{p:?} is not a MoE prim"))),
    }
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

// ---- the layer -----------------------------------------------------------------------------

/// One projection of every expert, packed: dense [E, N, K], MLX-quantised, or GGUF
/// block-quantised (an `ffn_*_exps` tensor).
pub enum Experts {
    Dense { w: Array },
    Quantized { wq: Array, scales: Array, biases: Array, group: usize, bits: u32 },
    Gguf { w: GgufWeight },
}

impl Experts {
    /// `{name}.weight` [E, N, K] (+ `.scales` / `.biases` if quantised; group and bits from
    /// the config's quantisation for `name`).
    pub fn load(w: &Weights, name: &str, quant: Option<&Quantization>) -> Result<Experts> {
        if let Some(g) = w.gguf(&format!("{name}.weight")) {
            if g.shape().len() != 3 {
                return Err(Error::Format(format!("{name}: GGUF packed experts of shape {:?}", g.shape())));
            }
            return Ok(Experts::Gguf { w: g.clone() });
        }
        let weight = w.get(&format!("{name}.weight"))?;
        if !w.contains(&format!("{name}.scales")) {
            if weight.ndim() != 3 {
                return Err(Error::Format(format!("{name}: packed experts of shape {:?}", weight.shape())));
            }
            return Ok(Experts::Dense { w: weight });
        }
        let q = quant.ok_or_else(|| Error::Format(format!("{name} is quantised but config.json has no quantization")))?;
        let (group, bits) = q.for_module(name).ok_or_else(|| Error::Format(format!("{name} is quantised but configured unquantised")))?;
        let (scales, biases) = (w.get(&format!("{name}.scales"))?, w.get(&format!("{name}.biases"))?);
        check_packed(&weight, &scales, &biases, group, bits).map_err(|e| Error::Format(format!("{name}: {e}")))?;
        Ok(Experts::Quantized { wq: weight, scales, biases, group, bits })
    }

    /// The arrays holding the experts (weights, or quantised planes).
    pub fn arrays(&self) -> Vec<Array> {
        match self {
            Experts::Dense { w } => vec![w.clone()],
            Experts::Quantized { wq, scales, biases, .. } => vec![wq.clone(), scales.clone(), biases.clone()],
            Experts::Gguf { w } => {
                let (qs, meta) = w.planes();
                vec![qs.clone(), meta.clone()]
            }
        }
    }

    /// Experts E.
    pub fn num_experts(&self) -> usize {
        match self {
            Experts::Dense { w } => w.shape()[0],
            Experts::Quantized { wq, .. } => wq.shape()[0],
            Experts::Gguf { w } => w.shape()[0],
        }
    }

    /// (N, K): outputs and inputs per expert.
    pub fn dims(&self) -> (usize, usize) {
        match self {
            Experts::Dense { w } => (w.shape()[1], w.shape()[2]),
            Experts::Quantized { wq, scales, group, .. } => (wq.shape()[1], scales.shape()[2] * group),
            Experts::Gguf { w } => (w.shape()[1], w.shape()[2]),
        }
    }

    /// `y[t, j] = x[t, j] @ W[idx[t, j]]^T`.
    pub fn forward(&self, x: &Array, idx: &Array) -> Result<Array> {
        match self {
            Experts::Dense { w } => x.try_gather_matmul(idx, w),
            Experts::Quantized { wq, scales, biases, group, bits } => x.try_gather_qmatmul(idx, wq, scales, biases, *group, *bits),
            Experts::Gguf { w } => x.try_gather_gguf_matmul(idx, w),
        }
    }
}

/// Qwen2-MoE's shared expert: `sigmoid(gate(x)) * mlp(x)`, added once after the routed combine.
pub struct SharedExpert {
    pub mlp: Mlp,
    /// `shared_expert_gate`, [1, D].
    pub gate: Linear,
}

/// MoE hyper-parameters (`config.json`, or its `text_config`).
#[derive(Clone, Debug, PartialEq)]
pub struct MoeConfig {
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub norm_topk_prob: bool,
    /// Layer i is sparse iff i is not in `mlp_only_layers` and (i + 1) % step == 0 (HF).
    pub decoder_sparse_step: usize,
    pub mlp_only_layers: Vec<usize>,
}

impl MoeConfig {
    /// `None` if the config has no `num_experts` (or 0): a dense model.
    pub fn from_json(t: &crate::json::Json) -> Result<Option<MoeConfig>> {
        use crate::json::Json;
        let int = |k: &str| t.get(k).and_then(Json::as_u64).and_then(|v| usize::try_from(v).ok());
        let Some(num_experts) = int("num_experts").filter(|&e| e > 0) else { return Ok(None) };
        if num_experts > MAX_EXPERTS {
            return Err(Error::Unsupported(format!("config.json: {num_experts} experts (at most {MAX_EXPERTS})")));
        }
        let need = |k: &str| int(k).ok_or_else(|| Error::Format(format!("config.json: MoE model without integer {k}")));
        let k = need("num_experts_per_tok")?;
        if k == 0 || k > num_experts {
            return Err(Error::Format(format!("config.json: num_experts_per_tok {k} with {num_experts} experts")));
        }
        let only = match t.get("mlp_only_layers") {
            Some(Json::Array(v)) => v.iter().map(|x| x.as_u64().and_then(|v| usize::try_from(v).ok()).ok_or_else(|| Error::Format("config.json: mlp_only_layers".into()))).collect::<Result<_>>()?,
            _ => vec![],
        };
        Ok(Some(MoeConfig {
            num_experts,
            num_experts_per_tok: k,
            moe_intermediate_size: need("moe_intermediate_size")?,
            // HF's defaults when the key is absent: Qwen3-VL-MoE always renormalises; Qwen3-MoE
            // and Qwen2-MoE configs default to false
            norm_topk_prob: match t.get("norm_topk_prob") {
                Some(v) => v.as_bool().ok_or_else(|| Error::Format("config.json: norm_topk_prob must be a boolean".into()))?,
                None => t.get("model_type").and_then(Json::as_str).is_some_and(|m| m.starts_with("qwen3_vl_moe")),
            },
            decoder_sparse_step: int("decoder_sparse_step").unwrap_or(1).max(1),
            mlp_only_layers: only,
        }))
    }

    /// Whether layer `i` is a sparse MoE layer.
    pub fn is_sparse(&self, i: usize) -> bool {
        !self.mlp_only_layers.contains(&i) && (i + 1).is_multiple_of(self.decoder_sparse_step)
    }
}

/// A sparse MoE feed-forward layer (Qwen3-MoE; Qwen2-MoE with its shared expert).
pub struct SparseMoe {
    /// Router `gate`: [E, D].
    pub router: Linear,
    pub gate: Experts,
    pub up: Experts,
    pub down: Experts,
    pub top_k: usize,
    pub norm_topk_prob: bool,
    pub shared: Option<SharedExpert>,
}

/// The intermediate arrays of one MoE forward (tests, diagnostics).
pub struct MoeTrace {
    pub idx: Array,
    pub weights: Array,
    pub out: Array,
}

impl SparseMoe {
    /// mlx-lm / mlx-vlm layout: `{p}.gate` (router), `{p}.switch_mlp.{gate,up,down}_proj`
    /// (packed experts), optionally `{p}.shared_expert.*` and `{p}.shared_expert_gate`.
    pub fn load(w: &Weights, p: &str, cfg: &MoeConfig, quant: Option<&Quantization>) -> Result<SparseMoe> {
        if !w.contains(&format!("{p}.switch_mlp.gate_proj.weight")) {
            return Err(Error::Unsupported(format!("{p}: MoE experts must be packed ({p}.switch_mlp.*, as mlx-lm stores them)")));
        }
        let lin = |n: &str| Linear::load(w, n, quant);
        let ex = |n: &str| Experts::load(w, &format!("{p}.switch_mlp.{n}"), quant);
        let shared = if w.contains(&format!("{p}.shared_expert.gate_proj.weight")) {
            let (gp, up, dn, g) = (lin(&format!("{p}.shared_expert.gate_proj"))?, lin(&format!("{p}.shared_expert.up_proj"))?, lin(&format!("{p}.shared_expert.down_proj"))?, lin(&format!("{p}.shared_expert_gate"))?);
            // shapes against the router's input width D, checked here rather than at the
            // first forward
            let d = lin(&format!("{p}.gate"))?.in_features();
            let si = gp.out_features();
            if gp.in_features() != d || up.in_features() != d || up.out_features() != si || dn.in_features() != si || dn.out_features() != d || g.in_features() != d || g.out_features() != 1 {
                return Err(Error::Format(format!("{p}: shared expert shapes do not match hidden size {d}")));
            }
            Some(SharedExpert { mlp: Mlp { gate_up: crate::nn::Projections::new(vec![gp, up])?, down: dn }, gate: g })
        } else {
            None
        };
        let m = SparseMoe { router: lin(&format!("{p}.gate"))?, gate: ex("gate_proj")?, up: ex("up_proj")?, down: ex("down_proj")?, top_k: cfg.num_experts_per_tok, norm_topk_prob: cfg.norm_topk_prob, shared };
        let e = m.router.out_features();
        let (i, d) = m.gate.dims();
        let ok = e == cfg.num_experts
            && [&m.gate, &m.up, &m.down].iter().all(|x| x.num_experts() == e)
            && m.up.dims() == (i, d)
            && m.down.dims() == (d, i)
            && i == cfg.moe_intermediate_size
            && m.router.in_features() == d;
        if !ok {
            return Err(Error::Format(format!("{p}: router [{e}, {}] and experts gate {:?} up {:?} down {:?} do not match num_experts {} / moe_intermediate_size {}", m.router.in_features(), m.gate.dims(), m.up.dims(), m.down.dims(), cfg.num_experts, cfg.moe_intermediate_size)));
        }
        Ok(m)
    }

    /// The layer on `x` [.., D] (same shape out).
    pub fn forward(&self, x: &Array) -> Result<Array> {
        Ok(self.forward_traced(x)?.out)
    }

    /// As [`SparseMoe::forward`], also returning the routing.
    pub fn forward_traced(&self, x: &Array) -> Result<MoeTrace> {
        let d = x.shape().last().copied().unwrap_or(0);
        let t = x.size().checked_div(d).unwrap_or(0);
        let h = x.try_reshape(&[t, d])?;
        let dt = h.dtype();
        let (idx, w) = route(&self.router.forward(&h)?, self.top_k, self.norm_topk_prob, dt)?;
        let hb = h.try_reshape(&[t, 1, d])?.try_broadcast_to(&[t, self.top_k, d])?;
        let a = match (&self.gate, &self.up) {
            (Experts::Gguf { w: g }, Experts::Gguf { w: u }) => hb.try_gather_gguf_swiglu(&idx, g, u)?,
            _ => Array::try_swiglu(&self.gate.forward(&hb, &idx)?, &self.up.forward(&hb, &idx)?)?,
        };
        let y = self.down.forward(&a, &idx)?;
        let mut out = combine(&w, &y)?;
        if let Some(s) = &self.shared {
            let sh = sigmoid(&s.gate.forward(&h)?, dt)?.try_binary(&s.mlp.forward(&h)?, BinaryOp::Mul)?;
            out = out.try_binary(&sh, BinaryOp::Add)?;
        }
        Ok(MoeTrace { idx, weights: w, out: out.try_reshape(x.shape())? })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Device;
    use reference::gguf::GgufFormat;

    fn prim(a: &Array) -> Option<Prim> {
        a.pending().map(|(p, _)| p)
    }

    /// The kernel-selection rules: routing is always the two fused nodes; gate + up of GGUF
    /// experts is one fused node exactly for decode rows (T * slots <= GATHER_QMV_MAX_ROWS)
    /// with one format, else swiglu over two gathered matmuls (bits: tests/moe_ops.rs,
    /// tests/gguf_moe/ops.rs).
    #[test]
    fn selection_rules() -> Result<()> {
        let (idx, w) = route(&Array::from_slice(&[0.0; 32], &[4, 8], Device::Cpu)?, 2, true, Dtype::F32)?;
        assert_eq!((prim(&idx), prim(&w)), (Some(Prim::RouteTopK { k: 2 }), Some(Prim::RouteWeights { norm: true })));
        let (e, n, k) = (2, 4, 32);
        let q8 = |f: GgufFormat| GgufWeight::from_blocks(&vec![0u8; e * n * f.block_bytes()], f, &[e, n, k], Device::Cpu);
        let (a, b) = (q8(GgufFormat::Q8_0)?, q8(GgufFormat::Q4_0)?);
        for (t, s, same, fused) in [(1, 8, true, true), (4, 8, true, true), (33, 1, true, false), (5, 8, true, false), (1, 8, false, false)] {
            let x = Array::from_slice(&vec![0.0; t * s * k], &[t, s, k], Device::Cpu)?;
            let ix = Array::from_indices(&vec![0; t * s], &[t, s], Device::Cpu)?;
            let y = x.try_gather_gguf_swiglu(&ix, &a, if same { &a } else { &b })?;
            assert_eq!(prim(&y), Some(if fused { Prim::GatherGgufSwiGlu(GgufFormat::Q8_0) } else { Prim::SwiGlu }), "T {t} s {s}");
        }
        Ok(())
    }
}
