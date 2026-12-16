//! GPU Metal dispatch and bit-exact CPU reference execution for MoE primitives.

use super::{FAST_GATHER_BUCKET_MIN_ROWS, GATHER_QMV_MAX_ROWS, GATHER_SMALL_ROWS_PER_EXPERT, MoeBucket};
use crate::alloc::Storage;
use crate::array::{Array, Prim};
use crate::layout::{Win, span};
use crate::{Dtype, Error, Result};
use kernels::metal::MTLSize;
use kernels::{GatherParams, MatmulParams, THREADGROUP};
use std::sync::Arc;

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
        Prim::MoeCombine => {
            let (w, y) = (&inputs[0], &inputs[1]);
            let (t, k, d) = (y.shape()[0], y.shape()[1], y.shape()[2]);
            let total = t.checked_mul(d).ok_or_else(|| Error::Unsupported("moe_combine size overflow".into()))?;
            u32_of(total, "moe_combine elements")?;
            enc.set_pipeline(&*ctx.pipeline(&format!("moe_combine_{}", dt.name()))?);
            enc.set_buffer(0, ins[0].buffer(), w.offset() * dt.size());
            enc.set_buffer(1, ins[1].buffer(), y.offset() * dt.size());
            enc.set_buffer(2, out.buffer(), 0);
            enc.set_value(3, u32_of(t, "moe_combine T")?);
            enc.set_value(4, u32_of(k, "moe_combine k")?);
            enc.set_value(5, u32_of(d, "moe_combine D")?);
            enc.dispatch_threads(MTLSize::x(total.max(1)), MTLSize::x(THREADGROUP));
            Ok(1)
        }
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
            let rs = if x.shape()[0] <= 1 { x.shape()[1] } else { x.strides()[0] as usize };
            enc.set_pipeline(&*ctx.pipeline(&format!("moe_route_topk_{}", x.dtype().name()))?);
            enc.set_buffer(0, ins[0].buffer(), 0);
            enc.set_buffer(1, out.buffer(), 0);
            enc.set_value(2, u32_of(x.shape()[1], "experts")?);
            enc.set_value(3, k);
            enc.set_value(4, u32_of(x.offset(), "route offset")?);
            enc.set_value(5, u32_of(rs, "route row_stride")?);
            enc.dispatch_threadgroups(MTLSize::x(x.shape()[0]), MTLSize::x(THREADGROUP));
            Ok(1)
        }
        Prim::RouteWeights { norm } => {
            let (x, idx) = (&inputs[0], &inputs[1]);
            let rs = if x.shape()[0] <= 1 { x.shape()[1] } else { x.strides()[0] as usize };
            enc.set_pipeline(&*ctx.pipeline(&format!("moe_route_weights_{}_{}", x.dtype().name(), dt.name()))?);
            enc.set_buffer(0, ins[0].buffer(), 0);
            enc.set_buffer(1, ins[1].buffer(), idx.offset() * 4);
            enc.set_buffer(2, out.buffer(), 0);
            enc.set_value(3, u32_of(x.shape()[1], "experts")?);
            enc.set_value(4, u32_of(idx.shape()[1], "slots")?);
            enc.set_value(5, u32_of(x.offset(), "route offset")?);
            enc.set_value(6, u32::from(norm));
            enc.set_value(7, u32_of(rs, "route row_stride")?);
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
        Prim::FastGatherGgufAct { fmt, is_geglu } => {
            let (x, idx) = (&inputs[0], &inputs[1]);
            let (n, k, e) = (node.shape()[2], x.shape()[2], inputs[2].shape()[0]);
            let rows = x.shape()[0] * x.shape()[1];
            let mut p = gather_params(x, idx, e, n, k)?;
            if let Some(d) = super::fast_dispatch::try_encode_act(
                ctx, enc, fmt, is_geglu, dt, inputs, ins, out, bucket, &mut p, n, k, e, rows,
            )? {
                return Ok(d);
            }
            let fallback = if is_geglu { Prim::GatherGgufGeglu(fmt) } else { Prim::GatherGgufSwiGlu(fmt) };
            encode_gpu((ctx, enc), fallback, node, inputs, ins, out, bucket)
        }
        Prim::GatherGgufSwiGlu(fmt) | Prim::GatherGgufGeglu(fmt) => {
            let (x, idx) = (&inputs[0], &inputs[1]);
            let (n, k) = (node.shape()[2], x.shape()[2]);
            let rows = x.shape()[0] * x.shape()[1];
            let mut p = gather_params(x, idx, inputs[2].shape()[0], n, k)?;
            p.aux = if matches!(prim, Prim::GatherGgufGeglu(_)) { 1u32 } else { (-1.0f32).to_bits() };
            let use_n8 = n > 0 && rows <= 16 && n.div_ceil(32) * rows < 160;
            let (kname, cols, tpg) = if use_n8 {
                let nseg = k.div_ceil(reference::linalg::QSEG);
                (
                    format!("gather_gguf_qmatvec_swiglu_n8_{}_{}", fmt.name(), dt.name()),
                    8usize,
                    32 * nseg.div_ceil(4).clamp(1, 2),
                )
            } else {
                (
                    format!("gather_gguf_qmatvec_swiglu_{}_{}", fmt.name(), dt.name()),
                    32usize,
                    crate::eval::qmv_threads(k),
                )
            };
            enc.set_pipeline(&*ctx.pipeline(&kname)?);
            enc.set_buffer(0, ins[0].buffer(), 0);
            for (slot, j) in [(1, 2), (2, 3), (3, 4), (7, 5)] {
                enc.set_buffer(slot, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
            }
            enc.set_buffer(4, out.buffer(), 0);
            enc.set_bytes(5, &p.to_bytes());
            enc.set_buffer(6, ins[1].buffer(), 0);
            enc.dispatch_threadgroups(MTLSize::new(n.div_ceil(cols), rows, 1), MTLSize::x(tpg));
            Ok(1)
        }
        Prim::GatherMatmulDw { e } => {
            let (x, idx, g) = (&inputs[0], &inputs[1], &inputs[2]);
            let (e, n, k) = (e as usize, node.shape()[1], node.shape()[2]);
            let rows = x.shape()[0] * x.shape()[1];
            let small = rows <= e * GATHER_SMALL_ROWS_PER_EXPERT;
            let bm = if small { MatmulParams::SMALL_TILE_M } else { MatmulParams::TILE_M };
            let max_items = rows.div_ceil(bm) + e + 1;
            if max_items > 65535 {
                return Err(Error::Unsupported(format!("gather_matmul_dw over {rows} rows and {e} experts: too many tiles")));
            }
            let mut p = gather_params(x, idx, e, n, k)?;
            let gs = g.strides();
            (p.w_es, p.w_ns, p.w_ks, p.w_off) = (gs[0] as i64, gs[1] as i64, gs[2] as i64, g.offset() as i64);
            p.max_items = max_items as u32;
            let (sc, built) = match bucket {
                MoeBucket::Build { sc, gx, .. } => {
                    enc.set_pipeline(&*ctx.pipeline("moe_bucket")?);
                    enc.set_buffer(0, ins[1].buffer(), 0);
                    enc.set_buffer(1, sc.buffer(), 0);
                    enc.set_bytes(2, &p.to_bytes());
                    enc.set_value(3, bm as u32);
                    enc.set_bytes(4, &super::gx_bytes(gx));
                    enc.dispatch_threadgroups(MTLSize::x(1), MTLSize::x(THREADGROUP));
                    (sc, 1usize)
                }
                MoeBucket::Reuse { sc, .. } => (sc, 0usize),
                MoeBucket::None => return Err(Error::Internal("gather_matmul_dw without moe_bucket scratch".into())),
            };
            enc.set_pipeline(&*ctx.pipeline(&format!("gather_matmul_dw_{}", dt.name()))?);
            enc.set_buffer(0, ins[2].buffer(), 0);
            enc.set_buffer(1, ins[0].buffer(), 0);
            enc.set_buffer(4, out.buffer(), 0);
            enc.set_bytes(5, &p.to_bytes());
            enc.set_buffer(7, sc.buffer(), 0);
            enc.dispatch_threadgroups(
                MTLSize::new(k.div_ceil(64), n.div_ceil(64), e),
                MTLSize::new(16, 16, 1),
            );
            Ok(built + 1)
        }
        Prim::GatherMatmul
        | Prim::FastGatherMatmul
        | Prim::GatherSegMatmul
        | Prim::GatherQMatmul { .. }
        | Prim::GatherQMatmulT { .. }
        | Prim::GatherGgufMatmul(_)
        | Prim::FastGatherGgufMatmul(_)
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
            let fast_dense_bucket =
                prim == Prim::FastGatherMatmul && ctx.caps.simdgroup_f16_f32 && rows >= FAST_GATHER_BUCKET_MIN_ROWS;
            if matches!(prim, Prim::GatherMatmul | Prim::FastGatherMatmul)
                && !fast_dense_bucket
                && rows <= GATHER_QMV_MAX_ROWS
            {
                let w = &inputs[2];
                let ws = w.strides();
                (p.w_es, p.w_ns, p.w_ks, p.w_off) = (ws[0] as i64, ws[1] as i64, ws[2] as i64, w.offset() as i64);
                let tag = crate::eval::matmul::dtype_tag(x.dtype(), node.dtype());
                let try_narrow = n <= crate::eval::matmul::NARROW_MAX_N as usize;
                let (pso, cols) = if try_narrow {
                    let p_n = ctx.pipeline(&format!("gather_matvec1n_{tag}"))?;
                    if p_n.max_total_threads_per_threadgroup() >= MatmulParams::MV_THREADS {
                        (p_n, MatmulParams::MV_NARROW_COLS)
                    } else {
                        (ctx.pipeline(&format!("gather_matvec1_{tag}"))?, MatmulParams::MV_COLS)
                    }
                } else {
                    (ctx.pipeline(&format!("gather_matvec1_{tag}"))?, MatmulParams::MV_COLS)
                };
                if pso.max_total_threads_per_threadgroup() < MatmulParams::MV_THREADS {
                    return Err(Error::Unsupported("gather_matvec1 requires 288 threads per threadgroup".into()));
                }
                enc.set_pipeline(&pso);
                enc.set_buffer(0, ins[0].buffer(), 0);
                enc.set_buffer(1, ins[2].buffer(), 0);
                enc.set_buffer(4, out.buffer(), 0);
                enc.set_bytes(5, &p.to_bytes());
                enc.set_buffer(6, ins[1].buffer(), 0);
                enc.dispatch_threadgroups(MTLSize::new(n.div_ceil(cols), rows, 1), MTLSize::x(MatmulParams::MV_THREADS));
                return Ok(1);
            }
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
            if let Prim::FastGatherGgufMatmul(fmt) = prim
                && rows < FAST_GATHER_BUCKET_MIN_ROWS
                && super::fast_dispatch::try_encode_qmv(ctx, enc, fmt, dt, inputs, ins, out, &p, n, k, rows)?
            {
                return Ok(1);
            }
            if let Prim::GatherGgufMatmul(fmt) | Prim::FastGatherGgufMatmul(fmt) = prim
                && !(matches!(prim, Prim::FastGatherGgufMatmul(_))
                    && ctx.caps.simdgroup_f16_f32
                    && crate::eval::fast_quant::supports_t1_fused_gguf(fmt)
                    && rows >= FAST_GATHER_BUCKET_MIN_ROWS)
                && rows <= GATHER_QMV_MAX_ROWS
            {
                let use_n8 = n > 0 && rows <= 16 && n.div_ceil(32) * rows < 160;
                let (kname, cols, tpg) = if use_n8 {
                    let nseg = k.div_ceil(reference::linalg::QSEG);
                    (
                        format!("gather_gguf_qmatvec_n8_{}_{}", fmt.name(), dt.name()),
                        8usize,
                        32 * nseg.div_ceil(4).clamp(1, 2),
                    )
                } else {
                    (
                        format!("gather_gguf_qmatvec_{}_{}", fmt.name(), dt.name()),
                        32usize,
                        crate::eval::qmv_threads(k),
                    )
                };
                enc.set_pipeline(&*ctx.pipeline(&kname)?);
                enc.set_buffer(0, ins[0].buffer(), 0);
                planes(enc);
                enc.set_buffer(4, out.buffer(), 0);
                enc.set_bytes(5, &p.to_bytes());
                enc.set_buffer(6, ins[1].buffer(), 0);
                enc.dispatch_threadgroups(MTLSize::new(n.div_ceil(cols), rows, 1), MTLSize::x(tpg));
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
            let small = rows <= e * GATHER_SMALL_ROWS_PER_EXPERT;
            let bm = if small { MatmulParams::SMALL_TILE_M } else { MatmulParams::TILE_M };
            let max_items = rows.div_ceil(bm) + e + 1;
            if max_items > 65535 {
                return Err(Error::Unsupported(format!("gather_matmul over {rows} rows and {e} experts: too many tiles")));
            }
            p.max_items = max_items as u32;
            let (sc, ind_off, gx, built) = match bucket {
                MoeBucket::Build { sc, ind_off, gx } => {
                    enc.set_pipeline(&*ctx.pipeline("moe_bucket")?);
                    enc.set_buffer(0, ins[1].buffer(), 0);
                    enc.set_buffer(1, sc.buffer(), 0);
                    enc.set_bytes(2, &p.to_bytes());
                    enc.set_value(3, bm as u32);
                    enc.set_bytes(4, &super::gx_bytes(gx));
                    enc.dispatch_threadgroups(MTLSize::x(1), MTLSize::x(THREADGROUP));
                    (sc, ind_off, gx, 1usize)
                }
                MoeBucket::Reuse { sc, ind_off, gx } => (sc, ind_off, gx, 0usize),
                MoeBucket::None => return Err(Error::Internal("bucketed gather_matmul without moe_bucket scratch".into())),
            };
            if super::fast_dispatch::try_encode_bucketed(
                ctx, enc, prim, node, inputs, ins, out, sc, ind_off, gx, &mut p, n, max_items, small,
            )? {
                return Ok(built + 1);
            }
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
                Prim::GatherGgufMatmul(fmt) | Prim::FastGatherGgufMatmul(fmt) => {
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
                    let kind = if small { "gather_matmul_small" } else { "gather_matmul" };
                    enc.set_pipeline(&*ctx.pipeline(&format!("{kind}_{tag}"))?);
                    enc.set_buffer(1, ins[2].buffer(), 0);
                }
            }
            enc.set_buffer(0, ins[0].buffer(), 0);
            enc.set_buffer(4, out.buffer(), 0);
            enc.set_bytes(5, &p.to_bytes());
            enc.set_buffer(7, sc.buffer(), 0);
            let seg = matches!(
                prim,
                Prim::GatherQMatmul { .. }
                    | Prim::GatherGgufMatmul(_)
                    | Prim::FastGatherGgufMatmul(_)
                    | Prim::GatherSegMatmul
            );
            let (tx, ty) = if small {
                (MatmulParams::SMALL_THREADS_X, MatmulParams::SMALL_THREADS_Y)
            } else if seg {
                (MatmulParams::THREADS_X, MatmulParams::SEG_THREADS_Y)
            } else {
                (MatmulParams::THREADS_X, MatmulParams::THREADS_Y)
            };
            enc.dispatch_threadgroups(MTLSize::new(n.div_ceil(MatmulParams::TILE_N), max_items, 1), MTLSize::new(tx, ty, 1));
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
        Prim::MoeCombine => {
            let (w, y) = (&inputs[0], &inputs[1]);
            let (wb, yb) = (bits_of(&ins[0], w)?, bits_of(&ins[1], y)?);
            let (t, k, d) = (y.shape()[0], y.shape()[1], y.shape()[2]);
            let rows = par_map(t, |ti| -> Vec<u32> {
                let w_off = w.offset() + ti * k;
                let y_off = y.offset() + ti * k * d;
                let w_row: Vec<f32> = (0..k).map(|j| odt.load(wb[w_off + j])).collect();
                (0..d)
                    .map(|dd| {
                        odt.store(reference::linalg::dot_chain(k, |j| w_row[j], |j| odt.load(yb[y_off + j * d + dd])))
                    })
                    .collect()
            })?;
            Ok(rows.into_iter().flatten().collect())
        }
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
            let rs = if t <= 1 { e } else { x.strides()[0] as usize };
            let f32b = |v: f32| f32::from_bits(Dtype::F32.store(v));
            let p_row = |r: usize| -> Vec<f32> {
                let row: Vec<f32> = (0..e).map(|c| x.dtype().load(xb[x.offset() + r * rs + c])).collect();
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
        Prim::GatherGgufSwiGlu(fmt)
        | Prim::GatherGgufGeglu(fmt)
        | Prim::FastGatherGgufAct { fmt, .. } => {
            // the unfused definition: both gathered matmuls (stored), then swiglu or geglu
            let part = |j: usize| {
                let (i, s) = ([inputs[0].clone(), inputs[1].clone(), inputs[j].clone(), inputs[j + 1].clone()], [ins[0].clone(), ins[1].clone(), ins[j].clone(), ins[j + 1].clone()]);
                run_cpu(Prim::GatherGgufMatmul(fmt), node, &i, &s)
            };
            let (g, u) = (part(2)?, part(4)?);
            if matches!(prim, Prim::GatherGgufGeglu(_) | Prim::FastGatherGgufAct { is_geglu: true, .. }) {
                Ok(g.iter().zip(&u).map(|(&a, &b)| odt.store(geglu_f32_cpu(odt.load(a), odt.load(b)))).collect())
            } else {
                Ok(g.iter().zip(&u).map(|(&a, &b)| odt.store(reference::elementwise::swiglu_f32(odt.load(a), odt.load(b)))).collect())
            }
        }
        Prim::GatherMatmulDw { e } => {
            let (x, idx, g) = (&inputs[0], &inputs[1], &inputs[2]);
            let (xb, ib, gb) = (bits_of(&ins[0], x)?, bits_of(&ins[1], idx)?, bits_of(&ins[2], g)?);
            let (t, s, k) = (x.shape()[0], x.shape()[1], x.shape()[2]);
            let (e_count, n) = (e as usize, node.shape()[1]);
            let (xs, gs) = (x.strides(), g.strides());
            let mut acc = vec![0.0f32; e_count * n * k];
            for r in 0..t * s {
                let ex = ib[idx.offset() + r] as usize;
                if ex >= e_count {
                    continue;
                }
                let (tt, j) = (r / s, r % s);
                let xb0 = x.offset() as isize + tt as isize * xs[0] + j as isize * xs[1];
                let gb0 = g.offset() as isize + tt as isize * gs[0] + j as isize * gs[1];
                let x_vals: Vec<f32> = (0..k).map(|c| odt.load(xb[(xb0 + c as isize * xs[2]) as usize])).collect();
                let e_base = ex * n * k;
                for ni in 0..n {
                    let gv = odt.load(gb[(gb0 + ni as isize * gs[2]) as usize]);
                    let row = &mut acc[e_base + ni * k..e_base + (ni + 1) * k];
                    for ki in 0..k {
                        let prod_t = odt.load(odt.store(reference::ops::mul(gv, x_vals[ki])));
                        row[ki] = reference::ops::add(row[ki], prod_t);
                    }
                }
            }
            Ok(acc.into_iter().map(|v| odt.store(v)).collect())
        }
        Prim::GatherMatmul
        | Prim::FastGatherMatmul
        | Prim::GatherSegMatmul
        | Prim::GatherQMatmul { .. }
        | Prim::GatherQMatmulT { .. }
        | Prim::GatherGgufMatmul(_)
        | Prim::FastGatherGgufMatmul(_)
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
                Prim::GatherGgufMatmul(fmt)
                | Prim::FastGatherGgufMatmul(fmt)
                | Prim::GatherGgufMatmulT(fmt) => {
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
            let segmented = matches!(
                prim,
                Prim::GatherSegMatmul
                    | Prim::GatherQMatmul { .. }
                    | Prim::GatherGgufMatmul(_)
                    | Prim::FastGatherGgufMatmul(_)
            );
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

/// Exact 0-ULP CPU twin of `rx_geglu_f32` (`docs/FP_CONTRACT_GEMMA4.md` §1).
fn geglu_f32_cpu(g: f32, u: f32) -> f32 {
    use reference::fp::flush;
    use reference::ops::{add, div, mul, sub};
    let x2 = mul(g, g);
    let poly = add(1.0, mul(0.044_715, x2));
    let arg = mul(mul(0.797_884_6, g), poly);
    let a = arg.abs();
    let z = mul(arg, arg);
    let mut p = add(mul(z, -5.704_988_7e-3), 2.063_909e-2);
    for c in [-5.373_971_6e-2, 1.333_144_2e-1, -3.333_328e-1] {
        p = add(mul(z, p), c);
    }
    let t_poly = add(arg, mul(arg, mul(z, p)));
    let e = reference::math::exp_f32(mul(a, -2.0));
    let mag = div(sub(1.0, e), add(1.0, e));
    let rat = if flush(arg) < 0.0 { -mag } else { mag };
    let t = if flush(a) < 0.625 { t_poly } else { rat };
    mul(mul(mul(0.5, g), add(1.0, t)), u)
}
