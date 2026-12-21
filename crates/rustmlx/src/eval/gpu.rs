//! GPU primitive dispatch encoding.

use super::params::{binary_kernel, dims_u32, strides_i64, unary_kernel};
use super::{
    ATTN_DECODE_MAX_TQ, ATTN_PREFILL_MIN_TK, NodeEncoder, argmax, argsort, attention, attn_params,
    matmul, matmul_params, quant,
};
use crate::alloc::Storage;
use crate::array::{Array, Prim, ReduceOp};
use crate::layout::{broadcast_strides, row_major_strides, row_of};
use kernels::metal::{Error, MTLSize, Result};
use kernels::{Layout1, Layout2, MAX_DIMS, THREADGROUP};
use std::sync::Arc;

#[allow(clippy::too_many_arguments)]
pub(super) fn encode_gpu(
    (ctx, enc): (&kernels::Context, &NodeEncoder),
    prim: Prim,
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
    prefill_scratch: Option<(&Storage, &Storage)>,
    dequant_scratch: Option<&Storage>,
    moe_bucket: crate::moe::MoeBucket<'_>,
    scratch: &mut Vec<Arc<Storage>>,
) -> Result<usize> {
    let n = node.size();
    let shape = node.shape();
    if n == 0 {
        return Ok(0);
    }
    let mut dispatches = 1;
    match prim {
        Prim::Binary(op) => {
            let (a, b) = (&inputs[0], &inputs[1]);
            let layout = Layout2 {
                a_strides: strides_i64(&broadcast_strides(a.shape(), a.strides(), shape)?),
                b_strides: strides_i64(&broadcast_strides(b.shape(), b.strides(), shape)?),
                shape: dims_u32(shape),
                a_off: a.offset() as i64,
                b_off: b.offset() as i64,
                ndim: shape.len() as u32,
                n: n as u32,
            };
            enc.set_pipeline(&*ctx.pipeline(&binary_kernel(op, node.dtype()))?);
            enc.set_buffer(0, ins[0].buffer(), 0);
            enc.set_buffer(1, ins[1].buffer(), 0);
            enc.set_buffer(2, out.buffer(), 0);
            enc.set_bytes(3, &layout.to_bytes());
            enc.dispatch_threads(MTLSize::x(n), MTLSize::x(THREADGROUP));
        }
        Prim::Compare(op) => {
            let (a, b) = (&inputs[0], &inputs[1]);
            let layout = Layout2 {
                a_strides: strides_i64(&broadcast_strides(a.shape(), a.strides(), shape)?),
                b_strides: strides_i64(&broadcast_strides(b.shape(), b.strides(), shape)?),
                shape: dims_u32(shape),
                a_off: a.offset() as i64,
                b_off: b.offset() as i64,
                ndim: shape.len() as u32,
                n: n as u32,
            };
            let name = format!("{op:?}").to_lowercase();
            enc.set_pipeline(&*ctx.pipeline(&format!("{name}_strided_{}", a.dtype().name()))?);
            enc.set_buffer(0, ins[0].buffer(), 0);
            enc.set_buffer(1, ins[1].buffer(), 0);
            enc.set_buffer(2, out.buffer(), 0);
            enc.set_bytes(3, &layout.to_bytes());
            enc.dispatch_threads(MTLSize::x(n), MTLSize::x(THREADGROUP));
        }
        Prim::TakeAlongLast => {
            let (x, ix) = (&inputs[0], &inputs[1]);
            let u = |v: usize| u32::try_from(v).map_err(|_| Error::Unsupported("take_along_last size beyond 2^32-1".into()));
            enc.set_pipeline(&*ctx.pipeline(&format!("take_along_last_b{}", node.dtype().size() * 8))?);
            enc.set_buffer(0, ins[0].buffer(), 0);
            enc.set_buffer(1, ins[1].buffer(), 0);
            enc.set_buffer(2, out.buffer(), 0);
            enc.set_value(3, u(x.shape()[x.ndim() - 1])?);
            enc.set_value(4, u(x.offset())?);
            enc.set_value(5, u(ix.offset())?);
            enc.set_value(6, node.dtype().canonical_nan().unwrap_or(0));
            enc.set_value(7, u(n)?);
            enc.dispatch_threads(MTLSize::x(n), MTLSize::x(THREADGROUP));
        }
        Prim::ScatterAlongLast { v } => {
            let (g, ix) = (&inputs[0], &inputs[1]);
            let u = |x: usize| u32::try_from(x).map_err(|_| Error::Unsupported("scatter_along_last size beyond 2^32-1".into()));
            enc.set_pipeline(&*ctx.pipeline(&format!("scatter_along_last_b{}", node.dtype().size() * 8))?);
            enc.set_buffer(0, ins[0].buffer(), 0);
            enc.set_buffer(1, ins[1].buffer(), 0);
            enc.set_buffer(2, out.buffer(), 0);
            enc.set_value(3, u(v)?);
            enc.set_value(4, u(g.offset())?);
            enc.set_value(5, u(ix.offset())?);
            enc.set_value(6, u(n)?);
            enc.dispatch_threads(MTLSize::x(n), MTLSize::x(THREADGROUP));
        }
        Prim::ScatterAddRows => {
            let (base, ix, src) = (&inputs[0], &inputs[1], &inputs[2]);
            let u = |v: usize| u32::try_from(v).map_err(|_| Error::Unsupported("scatter_add_rows size beyond 2^32-1".into()));
            let (v, d, ni) = (base.shape()[0], base.shape()[1], ix.size());
            // out = bit copy of base
            let layout = Layout1 { a_strides: strides_i64(base.strides()), shape: dims_u32(shape), a_off: base.offset() as i64, ndim: shape.len() as u32, n: u(n)? };
            enc.set_pipeline(&*ctx.pipeline(&format!("copy_strided_b{}", node.dtype().size() * 8))?);
            enc.set_buffer(0, ins[0].buffer(), 0);
            enc.set_buffer(1, out.buffer(), 0);
            enc.set_bytes(2, &layout.to_bytes());
            enc.dispatch_threads(MTLSize::x(n), MTLSize::x(THREADGROUP));
            if ni > 0 && d > 0 {
                // scatter threads index n * d in uint
                u(ni.checked_mul(d).ok_or_else(|| Error::Unsupported("scatter_add_rows size overflows".into()))?)?;
                let npow2 = ni.next_power_of_two();
                let keys = Arc::new(Storage::alloc(npow2 * 8)?);
                let links = Arc::new(Storage::alloc(2 * ni * 4)?); // next | first
                enc.set_pipeline(&*ctx.pipeline("scatter_keys")?);
                enc.set_buffer(0, ins[1].buffer(), 0);
                enc.set_buffer(1, keys.buffer(), 0);
                enc.set_value(2, u(ix.offset())?);
                enc.set_value(3, u(ni)?);
                enc.set_value(4, u(npow2)?);
                enc.dispatch_threads(MTLSize::x(npow2), MTLSize::x(THREADGROUP));
                dispatches += 1;
                enc.set_pipeline(&*ctx.pipeline("bitonic_step")?);
                enc.set_buffer(0, keys.buffer(), 0);
                let mut k = 2usize;
                while k <= npow2 {
                    let mut j = k / 2;
                    while j > 0 {
                        enc.set_value(1, u(j)?);
                        enc.set_value(2, u(k)?);
                        enc.set_value(3, u(npow2)?);
                        enc.dispatch_threads(MTLSize::x(npow2), MTLSize::x(THREADGROUP));
                        dispatches += 1;
                        j /= 2;
                    }
                    k *= 2;
                }
                enc.set_pipeline(&*ctx.pipeline("scatter_links")?);
                enc.set_buffer(0, keys.buffer(), 0);
                enc.set_buffer(1, links.buffer(), 0);
                enc.set_buffer(2, links.buffer(), ni * 4);
                enc.set_value(3, u(ni)?);
                enc.dispatch_threads(MTLSize::x(ni), MTLSize::x(THREADGROUP));
                enc.set_pipeline(&*ctx.pipeline(&format!("scatter_add_rows_{}", node.dtype().name()))?);
                enc.set_buffer(0, ins[2].buffer(), 0);
                enc.set_buffer(1, ins[1].buffer(), 0);
                enc.set_buffer(2, links.buffer(), 0);
                enc.set_buffer(3, links.buffer(), ni * 4);
                enc.set_buffer(4, out.buffer(), 0);
                enc.set_value(5, u(v)?);
                enc.set_value(6, u(d)?);
                enc.set_value(7, u(ni)?);
                enc.set_value(8, u(src.offset())?);
                enc.set_value(9, u(ix.offset())?);
                enc.dispatch_threads(MTLSize::x(ni * d), MTLSize::x(THREADGROUP));
                dispatches += 2;
                scratch.push(keys);
                scratch.push(links);
            }
        }
        Prim::Where => {
            let st = |a: &Array| -> Result<[i64; MAX_DIMS]> { Ok(strides_i64(&broadcast_strides(a.shape(), a.strides(), shape)?)) };
            let (c, a, b) = (&inputs[0], &inputs[1], &inputs[2]);
            let layout = kernels::Layout3 {
                a_strides: st(c)?,
                b_strides: st(a)?,
                c_strides: st(b)?,
                shape: dims_u32(shape),
                a_off: c.offset() as i64,
                b_off: a.offset() as i64,
                c_off: b.offset() as i64,
                ndim: shape.len() as u32,
                n: n as u32,
            };
            enc.set_pipeline(&*ctx.pipeline(&format!("where_strided_b{}", node.dtype().size() * 8))?);
            for (k, st) in ins.iter().enumerate() {
                enc.set_buffer(k, st.buffer(), 0);
            }
            enc.set_buffer(3, out.buffer(), 0);
            enc.set_bytes(4, &layout.to_bytes());
            enc.dispatch_threads(MTLSize::x(n), MTLSize::x(THREADGROUP));
        }
        Prim::Unary(_) | Prim::Copy | Prim::Cast => {
            let a = &inputs[0];
            let layout = Layout1 {
                a_strides: strides_i64(a.strides()),
                shape: dims_u32(shape),
                a_off: a.offset() as i64,
                ndim: shape.len() as u32,
                n: n as u32,
            };
            enc.set_pipeline(&*ctx.pipeline(&unary_kernel(prim, a.dtype(), node.dtype())?)?);
            enc.set_buffer(0, ins[0].buffer(), 0);
            enc.set_buffer(1, out.buffer(), 0);
            enc.set_bytes(2, &layout.to_bytes());
            enc.dispatch_threads(MTLSize::x(n), MTLSize::x(THREADGROUP));
        }
        Prim::Reduce(_) | Prim::Softmax | Prim::RmsNorm { .. } | Prim::LayerNorm { .. } => {
            // Row kernels: one threadgroup per row of the row-major input. Buffers:
            // 0 x, 1 y, 2 n, 3 x_off, then op-specific parameters.
            let a = &inputs[0];
            let row = row_of(a.shape())?; // refused past kernels::MAX_ROW on both devices
            let rows = if matches!(prim, Prim::Reduce(_)) { n } else { n / row.max(1) };
            let u32_of = |v: usize, what: &str| u32::try_from(v).map_err(|_| Error::Unsupported(format!("{what} beyond 2^32-1")));
            let nf = row as f32; // RNE; the reference uses the same conversion
            let kernel = match prim {
                Prim::Reduce(ReduceOp::Sum) => "sum_rows",
                Prim::Reduce(ReduceOp::Mean) => "mean_rows",
                Prim::Reduce(ReduceOp::Max) => "max_rows",
                Prim::Reduce(ReduceOp::Argmax) => match argmax::encode(ctx, enc, a, &ins[0], out, (rows, row), scratch)? {
                    Some(d) => return Ok(d),
                    None => "argmax_rows",
                },
                Prim::Softmax => "softmax_rows",
                Prim::RmsNorm { .. } => "rms_norm_rows",
                _ => "layer_norm_rows",
            };
            enc.set_pipeline(&*ctx.pipeline(&format!("{kernel}_{}", a.dtype().name()))?);
            enc.set_buffer(0, ins[0].buffer(), 0);
            enc.set_buffer(1, out.buffer(), 0);
            enc.set_value(2, kernels::row_len(row)?);
            enc.set_value(3, u32_of(a.offset(), "offset")?);
            match prim {
                Prim::Reduce(ReduceOp::Mean) => enc.set_value(4, nf),
                Prim::RmsNorm { eps_bits } | Prim::LayerNorm { eps_bits } => {
                    enc.set_buffer(4, ins[1].buffer(), 0);
                    enc.set_value(5, u32_of(inputs[1].offset(), "offset")?);
                    enc.set_value(6, nf);
                    enc.set_value(7, f32::from_bits(eps_bits));
                    if matches!(prim, Prim::LayerNorm { .. }) {
                        enc.set_buffer(8, ins[2].buffer(), 0);
                        enc.set_value(9, u32_of(inputs[2].offset(), "offset")?);
                    }
                }
                _ => {}
            }
            enc.dispatch_threadgroups(MTLSize::x(rows), MTLSize::x(THREADGROUP));
        }
        Prim::Concat { axis } => {
            let out_strides = row_major_strides(shape);
            let bits = node.dtype().size() * 8;
            enc.set_pipeline(&*ctx.pipeline(&format!("copy_into_b{bits}"))?);
            let mut start = 0usize;
            dispatches = 0;
            for (a, s) in inputs.iter().zip(ins) {
                let len = a.size();
                if len > 0 {
                    let layout = Layout2 {
                        a_strides: strides_i64(a.strides()),
                        b_strides: strides_i64(&out_strides),
                        shape: dims_u32(a.shape()),
                        a_off: a.offset() as i64,
                        b_off: (start as isize * out_strides[axis]) as i64,
                        ndim: a.ndim() as u32,
                        n: len as u32,
                    };
                    enc.set_buffer(0, s.buffer(), 0);
                    enc.set_buffer(1, out.buffer(), 0);
                    enc.set_bytes(2, &layout.to_bytes());
                    enc.dispatch_threads(MTLSize::x(len), MTLSize::x(THREADGROUP));
                    dispatches += 1;
                }
                start += a.shape()[axis];
            }
        }
        Prim::WriteSlice { axis, at } => {
            // [copy dest unless its buffer was donated (out is dest's storage)], then src
            let out_strides = row_major_strides(shape);
            let bits = node.dtype().size() * 8;
            enc.set_pipeline(&*ctx.pipeline(&format!("copy_into_b{bits}"))?);
            let donated = std::ptr::eq(out, &*ins[0]);
            dispatches = 0;
            let parts: &[(usize, isize)] = if donated { &[(1, at as isize)] } else { &[(0, 0), (1, at as isize)] };
            for &(k, start) in parts {
                let a = &inputs[k];
                let len = a.size();
                if len == 0 {
                    continue;
                }
                let layout = Layout2 {
                    a_strides: strides_i64(a.strides()),
                    b_strides: strides_i64(&out_strides),
                    shape: dims_u32(a.shape()),
                    a_off: a.offset() as i64,
                    b_off: (start * out_strides[axis]) as i64,
                    ndim: a.ndim() as u32,
                    n: u32::try_from(len).map_err(|_| Error::Unsupported("write_slice size".into()))?,
                };
                enc.set_buffer(0, ins[k].buffer(), 0);
                enc.set_buffer(1, out.buffer(), 0);
                enc.set_bytes(2, &layout.to_bytes());
                enc.dispatch_threads(MTLSize::x(len), MTLSize::x(THREADGROUP));
                dispatches += 1;
            }
        }
        Prim::SwiGlu => {
            let u = |v: usize| u32::try_from(v).map_err(|_| Error::Unsupported("swiglu size beyond 2^32-1".into()));
            enc.set_pipeline(&*ctx.pipeline(&format!("swiglu_{}", node.dtype().name()))?);
            enc.set_buffer(0, ins[0].buffer(), 0);
            enc.set_buffer(1, ins[1].buffer(), 0);
            enc.set_buffer(2, out.buffer(), 0);
            enc.set_value(3, u(inputs[0].offset())?);
            enc.set_value(4, u(inputs[1].offset())?);
            enc.set_value(5, u(n)?);
            enc.set_value(6, -1.0f32);
            enc.dispatch_threads(MTLSize::x(n), MTLSize::x(THREADGROUP));
        }
        Prim::TakeRows => {
            let (t, ix) = (&inputs[0], &inputs[1]);
            let u = |v: usize| u32::try_from(v).map_err(|_| Error::Unsupported("take_rows size beyond 2^32-1".into()));
            enc.set_pipeline(&*ctx.pipeline(&format!("take_rows_b{}", node.dtype().size() * 8))?);
            enc.set_buffer(0, ins[0].buffer(), 0);
            enc.set_buffer(1, ins[1].buffer(), 0);
            enc.set_buffer(2, out.buffer(), 0);
            enc.set_value(3, u(t.shape()[0])?);
            enc.set_value(4, u(t.shape()[1])?);
            enc.set_value(5, u(t.offset())?);
            enc.set_value(6, u(ix.offset())?);
            enc.set_value(7, node.dtype().canonical_nan().unwrap_or(0));
            enc.set_value(8, u(n)?);
            enc.dispatch_threads(MTLSize::x(n), MTLSize::x(THREADGROUP));
        }
        Prim::Rope { traditional } => {
            let (x, c, sn) = (&inputs[0], &inputs[1], &inputs[2]);
            let u = |v: usize| u32::try_from(v).map_err(|_| Error::Unsupported("rope size beyond 2^32-1".into()));
            let nd = x.ndim();
            enc.set_pipeline(&*ctx.pipeline(&format!("rope_{}", node.dtype().name()))?);
            enc.set_buffer(0, ins[0].buffer(), 0);
            enc.set_buffer(1, out.buffer(), 0);
            enc.set_buffer(2, ins[1].buffer(), 0);
            enc.set_buffer(3, ins[2].buffer(), 0);
            enc.set_value(4, u(x.shape()[nd - 2])?);
            enc.set_value(5, u(x.shape()[nd - 1])?);
            enc.set_value(6, u(2 * c.shape()[1])?);
            enc.set_value(7, traditional as u32);
            enc.set_value(8, u(n)?);
            enc.set_value(9, u(x.offset())?);
            enc.set_value(10, u(c.offset())?);
            enc.set_value(11, u(sn.offset())?);
            enc.dispatch_threads(MTLSize::x(n), MTLSize::x(THREADGROUP));
        }
        Prim::Attention { scale_bits, mask } if inputs[0].shape()[2] <= ATTN_DECODE_MAX_TQ => {
            dispatches = attention::encode_decode((ctx, enc), node, inputs, ins, out, scratch, scale_bits, mask)?;
        }
        Prim::Attention { scale_bits, mask } if inputs[1].shape()[2] >= ATTN_PREFILL_MIN_TK => {
            let resident = prefill_scratch.ok_or_else(|| Error::Internal("prefill attention without resident scratch".into()))?;
            dispatches = attention::encode_prefill((ctx, enc), node, inputs, ins, out, resident, scale_bits, mask)?;
        }
        Prim::Attention { scale_bits, mask } => {
            dispatches = attention::encode_fused((ctx, enc), &attn_params(&inputs[0], &inputs[1], node.dtype(), scale_bits, mask)?, node, inputs, ins, out)?;
        }
        Prim::FastGgufAct { fmt, is_geglu } => {
            dispatches = super::fast_quant::encode_act_gpu(ctx, enc, fmt, is_geglu, node, inputs, ins, out)?;
        }
        Prim::Dequantize { .. }
        | Prim::QMatmul { .. }
        | Prim::QMatmulT { .. }
        | Prim::GgufDequantize(_)
        | Prim::GgufMatmul(_)
        | Prim::FastGgufMatmul(_)
        | Prim::GgufMatmulT(_) => {
            dispatches = quant::encode_gpu((ctx, enc), prim, node, inputs, ins, out, dequant_scratch, scratch)?;
        }
        Prim::Matmul => {
            let p = matmul_params(&inputs[0], &inputs[1])?;
            let tag = matmul::dtype_tag(inputs[0].dtype(), node.dtype());
            let (pso, narrow) = matmul::plain_pipeline(ctx, &p, tag)?;
            enc.set_pipeline(&pso);
            enc.set_buffer(0, ins[0].buffer(), 0);
            enc.set_buffer(1, ins[1].buffer(), 0);
            enc.set_buffer(2, out.buffer(), 0);
            enc.set_bytes(3, &p.to_bytes());
            matmul::dispatch_plain(enc, &p, narrow, pso.max_total_threads_per_threadgroup())?;
        }
        Prim::FastMatmul => {
            dispatches = super::fast_matmul::encode_gpu(ctx, enc, node, inputs, ins, out, scratch)?;
        }
        Prim::SegMatmul => {
            let p = matmul_params(&inputs[0], &inputs[1])?;
            let tag = matmul::dtype_tag(inputs[0].dtype(), node.dtype());
            let pso = ctx.pipeline(&format!("{}_{tag}", matmul::seg_kernel(&p, true)))?;
            enc.set_pipeline(&pso);
            enc.set_buffer(0, ins[0].buffer(), 0);
            enc.set_buffer(1, ins[1].buffer(), 0);
            enc.set_buffer(2, out.buffer(), 0);
            enc.set_bytes(3, &p.to_bytes());
            matmul::dispatch_seg(enc, &p, true, pso.max_total_threads_per_threadgroup())?;
        }
        Prim::Random { key, uniform } => {
            let u = |v: usize| u32::try_from(v).map_err(|_| Error::Unsupported("random size beyond 2^32-1".into()));
            enc.set_pipeline(&*ctx.pipeline(if uniform { "random_uniform" } else { "random_bits" })?);
            enc.set_buffer(0, out.buffer(), 0);
            enc.set_value(1, key[0]);
            enc.set_value(2, key[1]);
            enc.set_value(3, u(n)?);
            enc.dispatch_threads(MTLSize::x(n.div_ceil(4)), MTLSize::x(THREADGROUP));
        }
        Prim::Argsort => {
            dispatches = argsort::encode(ctx, enc, &inputs[0], &ins[0], out, scratch)?;
        }
        Prim::InvertPermutation => {
            let a = &inputs[0];
            let u = |v: usize| u32::try_from(v).map_err(|_| Error::Unsupported("permutation size beyond 2^32-1".into()));
            enc.set_pipeline(&*ctx.pipeline("invert_permutation")?);
            enc.set_buffer(0, ins[0].buffer(), 0);
            enc.set_buffer(1, out.buffer(), 0);
            enc.set_value(2, u(a.shape()[a.ndim() - 1])?);
            enc.set_value(3, u(a.offset())?);
            enc.set_value(4, u(n)?);
            enc.dispatch_threads(MTLSize::x(n), MTLSize::x(THREADGROUP));
        }
        Prim::GatherLast => {
            let (x, ix) = (&inputs[0], &inputs[1]);
            let u = |v: usize| u32::try_from(v).map_err(|_| Error::Unsupported("gather_last size beyond 2^32-1".into()));
            enc.set_pipeline(&*ctx.pipeline(&format!("gather_last_b{}", node.dtype().size() * 8))?);
            enc.set_buffer(0, ins[0].buffer(), 0);
            enc.set_buffer(1, ins[1].buffer(), 0);
            enc.set_buffer(2, out.buffer(), 0);
            enc.set_value(3, u(x.shape()[x.ndim() - 1])?);
            enc.set_value(4, u(ix.shape()[ix.ndim() - 1])?);
            enc.set_value(5, u(x.offset())?);
            enc.set_value(6, u(ix.offset())?);
            enc.set_value(7, node.dtype().canonical_nan().unwrap_or(0));
            enc.set_value(8, u(n)?);
            enc.dispatch_threads(MTLSize::x(n), MTLSize::x(THREADGROUP));
        }
        Prim::Cumsum => {
            let a = &inputs[0];
            let u = |v: usize| u32::try_from(v).map_err(|_| Error::Unsupported("cumsum size beyond 2^32-1".into()));
            let row = a.shape()[a.ndim() - 1];
            let rows = n / row; // n > 0, so row > 0
            enc.set_pipeline(&*ctx.pipeline(&format!("cumsum_rows_{}", a.dtype().name()))?);
            enc.set_buffer(0, ins[0].buffer(), 0);
            enc.set_buffer(1, out.buffer(), 0);
            enc.set_value(2, u(row)?);
            enc.set_value(3, u(a.offset())?);
            enc.set_value(4, u(rows)?);
            enc.dispatch_threads(MTLSize::x(rows), MTLSize::x(THREADGROUP));
        }
        Prim::MoeCombine
        | Prim::TopK { .. }
        | Prim::RouteTopK { .. }
        | Prim::RouteWeights { .. }
        | Prim::GatherMatmul
        | Prim::FastGatherMatmul
        | Prim::GatherMatmulDw { .. }
        | Prim::GatherSegMatmul
        | Prim::GatherQMatmul { .. }
        | Prim::GatherQMatmulT { .. }
        | Prim::GatherQSwiGlu { .. }
        | Prim::GatherGgufMatmul(_)
        | Prim::FastGatherGgufMatmul(_)
        | Prim::GatherGgufMatmulT(_)
        | Prim::GatherGgufSwiGlu(_)
        | Prim::GatherGgufGeglu(_)
        | Prim::FastGatherGgufAct { .. }
        | Prim::FastGatherGgufSwiGluOai { .. }
        | Prim::FastGatherGgufMatmulBias(_) => {
            dispatches = crate::moe::encode_gpu((ctx, enc), prim, node, inputs, ins, out, moe_bucket)?;
        }
        Prim::GatedDeltaRule | Prim::GatedDeltaRuleVjp => {
            dispatches = crate::linear::encode_gpu((ctx, enc), prim, inputs, ins, out)?;
        }
        Prim::Mamba2Scan => {
            dispatches = crate::mamba2::encode_gpu((ctx, enc), inputs, ins, out)?;
        }
        Prim::GdnPreT1 { hk, hv, dk, dv, kk } => {
            dispatches = crate::linear::fused_t1::encode_pre_gpu(
                (ctx, enc), hk, hv, dk, dv, kk, inputs, ins, out,
            )?;
        }
        Prim::GdnPostNormT1 { hv, dv, out_tiled_hk, sigmoid_gate, eps_bits } => {
            dispatches = crate::linear::fused_t1::encode_post_gpu(
                (ctx, enc), hv, dv, out_tiled_hk, sigmoid_gate, eps_bits, node, inputs, ins, out,
            )?;
        }
        Prim::GdnConvShiftBatch { kk } => {
            dispatches = crate::linear::batch_t1::encode_conv_shift_gpu((ctx, enc), kk, inputs, ins, out)?;
        }
        Prim::GdnPreBatch1 { hk, hv, dk, dv, kk } => {
            dispatches = crate::linear::batch_t1::encode_pre_batch_gpu(
                (ctx, enc), hk, hv, dk, dv, kk, inputs, ins, out,
            )?;
        }
        Prim::GdnGdrBatch1 => {
            dispatches = crate::linear::batch_t1::encode_gdr_batch_gpu((ctx, enc), inputs, ins, out)?;
        }
        Prim::HcReduce { hc } => {
            dispatches = crate::qwen4::hc::encode_hc_reduce_gpu((ctx, enc), hc, node, inputs, ins, out)?;
        }
        Prim::HcCombine { hc } => {
            dispatches = crate::qwen4::hc::encode_hc_combine_gpu((ctx, enc), hc, node, inputs, ins, out)?;
        }
        Prim::FlashAttention { scale_bits, mask } => {
            let p = attn_params(&inputs[0], &inputs[1], node.dtype(), scale_bits, mask)?;
            dispatches = crate::flash::encode_gpu((ctx, enc), &p, node, inputs, ins, out, scratch)?;
        }
        Prim::FastFlashAttention { scale_bits, mask } => {
            dispatches = super::fast_attn::encode_gpu(ctx, enc, scale_bits, mask, node, inputs, ins, out, scratch)?;
        }
        Prim::FastFlashDecodeBatch { scale_bits, num_slots, max_vis } => {
            dispatches = super::fast_attn_batch::encode_flash_decode_batch_gpu(
                ctx, enc, scale_bits, num_slots, max_vis, node, inputs, ins, out, scratch,
            )?;
        }
        Prim::KvQuantize(_) | Prim::KvDequantize(_) | Prim::KvAttention { .. } | Prim::KvSoftmaxDots { .. } | Prim::KvPvFix { .. } => {
            dispatches = crate::kvcache::encode_gpu((ctx, enc), prim, node, inputs, ins, out, scratch)?;
        }
        Prim::QsaSelect(params) => {
            dispatches = crate::qwen4::encode_qsa_select_gpu((ctx, enc), &params, inputs, ins, out, scratch)?;
        }
        Prim::QsaAttention { scale_bits } => {
            dispatches = crate::qwen4::encode_qsa_gpu((ctx, enc), scale_bits, node, inputs, ins, out, scratch)?;
        }
        Prim::FastQsaAttention { scale_bits } => {
            dispatches = super::fast_attn::encode_qsa_gpu(ctx, enc, scale_bits, node, inputs, ins, out, scratch)?;
        }
        Prim::RelSinkAttention { tk, offset, window, extent } => {
            dispatches = crate::inkling2::encode_rel_sink_gpu((ctx, enc), (tk, offset, window, extent), node, inputs, ins, out, scratch)?;
        }
        Prim::FastRelSinkAttention { tk, offset, window, extent } => {
            dispatches = super::fast_rel_sink::encode_rel_sink_gpu(ctx, enc, (tk, offset, window, extent), node, inputs, ins, out, scratch)?;
        }
        Prim::FastFlashDecodeGated { scale_bits, mask } => {
            dispatches = super::fast_attn::encode_flash_decode_gated(ctx, enc, scale_bits, mask, node, inputs, ins, out, scratch)?;
        }
        Prim::FastNormAddNorm { eps1_bits, eps2_bits } => {
            dispatches = super::fast_norm::encode_norm_add_norm_gpu(ctx, enc, (eps1_bits, eps2_bits), node, inputs, ins, out)?;
        }
        Prim::FastShortConv { k, h_kv, scale_bits } => {
            dispatches = super::fast_attn::encode_shortconv_gpu(ctx, enc, (k, h_kv, scale_bits), node, inputs, ins, out)?;
        }
        Prim::MlaAttention { dv, scale_bits, offset, causal } => {
            dispatches = crate::mla::encode_mla_gpu((ctx, enc), (dv, scale_bits, offset, causal), node, inputs, ins, out, scratch)?;
        }
        Prim::FastMlaAttention { dv, scale_bits, offset, causal } => {
            dispatches = crate::mla::encode_fast_mla_gpu((ctx, enc), (dv, scale_bits, offset, causal), node, inputs, ins, out, scratch)?;
        }
        Prim::FastMhcPreMix => {
            dispatches = crate::glm5::mhc_t1::encode_mhc_pre_gpu((ctx, enc), node, inputs, ins, out)?;
        }
        Prim::FastMhcSinkhornPost { iters } => {
            dispatches = crate::glm5::mhc_t1::encode_mhc_sinkhorn_post_gpu((ctx, enc), iters, node, inputs, ins, out)?;
        }
        Prim::FastKda => {
            dispatches = crate::glm5::mhc_t1::encode_fast_kda_gpu((ctx, enc), inputs, ins, out)?;
        }
        Prim::View => return Err(Error::Internal("views are not dispatched".into())),
    }
    Ok(dispatches)
}
