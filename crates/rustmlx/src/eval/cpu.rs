//! CPU reference evaluation stream.

use super::{attn_params, matmul_params, quant};
use crate::alloc::Storage;
use crate::array::{Array, Prim, ReduceOp};
use crate::layout::{Win, broadcast_strides, extent, row_major_strides, row_of, span, strided_offset};
use kernels::metal::{Error, Result};
use std::sync::Arc;

/// The window of `st` that view `a` addresses, as stored bits.
pub(super) fn bits_of(st: &Storage, a: &Array) -> Result<Win<u32>> {
    let (lo, hi) = span(a.shape(), a.strides(), a.offset());
    Ok(Win::new(st.read_bits_range(a.dtype(), lo, hi)?, lo))
}

/// As [`bits_of`], for an f32 view, as values.
fn f32_of(st: &Storage, a: &Array) -> Result<Win<f32>> {
    let (lo, hi) = span(a.shape(), a.strides(), a.offset());
    Ok(Win::new(st.read_f32_range(lo, hi)?, lo))
}

/// CPU stream: the reference implementation, applied with the same index decomposition
/// and the same load (exact) / compute (f32, `reference::ops`) / store (RNE) steps.
pub(super) fn run_cpu(prim: Prim, node: &Array, inputs: &[Array], ins: &[Arc<Storage>], out: &mut Storage) -> Result<()> {
    let n = node.size();
    let shape = node.shape();
    let odt = node.dtype();
    let check = |sh: &[usize], st: &[isize], off: usize, len: usize| -> Result<()> {
        let needed = extent(sh, st, off);
        if needed > len {
            return Err(Error::Internal(format!("input view needs {needed} elements, storage has {len}")));
        }
        Ok(())
    };
    let y: Vec<u32> = match prim {
        Prim::Binary(op) => {
            let (a, b) = (&inputs[0], &inputs[1]);
            let (xa, xb) = (bits_of(&ins[0], a)?, bits_of(&ins[1], b)?);
            let sa = broadcast_strides(a.shape(), a.strides(), shape)?;
            let sb = broadcast_strides(b.shape(), b.strides(), shape)?;
            check(shape, &sa, a.offset(), xa.len())?;
            check(shape, &sb, b.offset(), xb.len())?;
            (0..n)
                .map(|i| {
                    let x = a.dtype().load(xa[strided_offset(i, shape, &sa, a.offset())]);
                    let z = b.dtype().load(xb[strided_offset(i, shape, &sb, b.offset())]);
                    odt.store(reference::elementwise::binary_f32(op, x, z))
                })
                .collect()
        }
        Prim::Compare(op) => {
            let (a, b) = (&inputs[0], &inputs[1]);
            let (xa, xb) = (bits_of(&ins[0], a)?, bits_of(&ins[1], b)?);
            let sa = broadcast_strides(a.shape(), a.strides(), shape)?;
            let sb = broadcast_strides(b.shape(), b.strides(), shape)?;
            check(shape, &sa, a.offset(), xa.len())?;
            check(shape, &sb, b.offset(), xb.len())?;
            (0..n)
                .map(|i| {
                    let x = a.dtype().load(xa[strided_offset(i, shape, &sa, a.offset())]);
                    let z = b.dtype().load(xb[strided_offset(i, shape, &sb, b.offset())]);
                    u32::from(reference::elementwise::compare(op, x, z))
                })
                .collect()
        }
        Prim::TakeAlongLast => {
            let (x, ix) = (&inputs[0], &inputs[1]);
            let (xb, ib) = (bits_of(&ins[0], x)?, bits_of(&ins[1], ix)?);
            check(x.shape(), x.strides(), x.offset(), xb.len())?;
            check(ix.shape(), ix.strides(), ix.offset(), ib.len())?;
            let v = x.shape()[x.ndim() - 1];
            reference::index::take_along_last(&xb[x.offset()..x.offset() + n * v], n, v, &ib[ix.offset()..ix.offset() + n], odt)
        }
        Prim::ScatterAlongLast { v } => {
            let (g, ix) = (&inputs[0], &inputs[1]);
            let (gb, ib) = (bits_of(&ins[0], g)?, bits_of(&ins[1], ix)?);
            let rows = g.size();
            check(g.shape(), g.strides(), g.offset(), gb.len())?;
            check(ix.shape(), ix.strides(), ix.offset(), ib.len())?;
            reference::index::scatter_along_last(&gb[g.offset()..g.offset() + rows], rows, v, &ib[ix.offset()..ix.offset() + rows])
        }
        Prim::ScatterAddRows => {
            let (base, ix, src) = (&inputs[0], &inputs[1], &inputs[2]);
            let (bb, ib, sb) = (bits_of(&ins[0], base)?, bits_of(&ins[1], ix)?, bits_of(&ins[2], src)?);
            check(base.shape(), base.strides(), base.offset(), bb.len())?;
            check(ix.shape(), ix.strides(), ix.offset(), ib.len())?;
            check(src.shape(), src.strides(), src.offset(), sb.len())?;
            let (v, d, ni) = (base.shape()[0], base.shape()[1], ix.size());
            reference::index::scatter_add_rows(
                &bb[base.offset()..base.offset() + v * d],
                v,
                d,
                &ib[ix.offset()..ix.offset() + ni],
                &sb[src.offset()..src.offset() + ni * d],
                odt,
            )
        }
        Prim::Where => {
            let mut wins = vec![];
            let mut strides = vec![];
            for (k, a) in inputs.iter().enumerate() {
                let w = bits_of(&ins[k], a)?;
                let st = broadcast_strides(a.shape(), a.strides(), shape)?;
                check(shape, &st, a.offset(), w.len())?;
                wins.push(w);
                strides.push(st);
            }
            let at = |k: usize, i: usize| wins[k][strided_offset(i, shape, &strides[k], inputs[k].offset())];
            (0..n).map(|i| if at(0, i) != 0 { at(1, i) } else { at(2, i) }).collect()
        }
        Prim::Unary(_) | Prim::Copy | Prim::Cast => {
            let a = &inputs[0];
            let xa = bits_of(&ins[0], a)?;
            check(a.shape(), a.strides(), a.offset(), xa.len())?;
            let src = |i: usize| xa[strided_offset(i, shape, a.strides(), a.offset())];
            match prim {
                Prim::Unary(op) => (0..n).map(|i| odt.store(reference::elementwise::unary(op, a.dtype().load(src(i))))).collect(),
                Prim::Copy => (0..n).map(src).collect(), // bit copy
                _ => (0..n).map(|i| odt.store(a.dtype().load(src(i)))).collect(), // Cast
            }
        }
        Prim::Reduce(_) | Prim::Softmax | Prim::RmsNorm { .. } | Prim::LayerNorm { .. } => {
            use reference::{norm, reduce};
            let a = &inputs[0];
            let row = row_of(a.shape())?; // refused past kernels::MAX_ROW on both devices
            let rows = if matches!(prim, Prim::Reduce(_)) { n } else { n / row.max(1) };
            let xa = bits_of(&ins[0], a)?;
            check(a.shape(), a.strides(), a.offset(), xa.len())?;
            let vals: Vec<f32> = xa[a.offset()..a.offset() + rows * row].iter().map(|&b| a.dtype().load(b)).collect();
            // per-row parameter vectors (weight, bias), loaded exactly
            let param = |k: usize| -> Result<Vec<f32>> {
                let p = &inputs[k];
                let bits = bits_of(&ins[k], p)?;
                check(p.shape(), p.strides(), p.offset(), bits.len())?;
                Ok(bits[p.offset()..p.offset() + row].iter().map(|&b| p.dtype().load(b)).collect())
            };
            let rows_of = |r: usize| &vals[r * row..(r + 1) * row];
            match prim {
                Prim::Reduce(ReduceOp::Argmax) => (0..rows).map(|r| reduce::argmax_row_f32(rows_of(r))).collect(),
                Prim::Reduce(op) => (0..rows)
                    .map(|r| {
                        let x = rows_of(r);
                        odt.store(match op {
                            ReduceOp::Sum => reduce::sum_row_f32(x),
                            ReduceOp::Mean => reduce::mean_row_f32(x),
                            _ => reduce::max_row_f32(x),
                        })
                    })
                    .collect(),
                Prim::Softmax => (0..rows).flat_map(|r| norm::softmax_row(rows_of(r))).map(|v| odt.store(v)).collect(),
                Prim::RmsNorm { eps_bits } => {
                    let w = param(1)?;
                    let eps = f32::from_bits(eps_bits);
                    (0..rows).flat_map(|r| norm::rms_norm_row(rows_of(r), &w, eps)).map(|v| odt.store(v)).collect()
                }
                Prim::LayerNorm { eps_bits } => {
                    let (w, b) = (param(1)?, param(2)?);
                    let eps = f32::from_bits(eps_bits);
                    (0..rows).flat_map(|r| norm::layer_norm_row(rows_of(r), &w, &b, eps)).map(|v| odt.store(v)).collect()
                }
                _ => return Err(Error::Internal("unreachable row op".into())),
            }
        }
        Prim::Concat { axis } => {
            let out_strides = row_major_strides(shape);
            let mut y = vec![0u32; n];
            let mut start = 0usize;
            for (a, st) in inputs.iter().zip(ins) {
                let xa = bits_of(st, a)?;
                check(a.shape(), a.strides(), a.offset(), xa.len())?;
                let base = start as isize * out_strides[axis];
                for i in 0..a.size() {
                    let dst = strided_offset(i, a.shape(), &out_strides, 0) as isize + base;
                    y[dst as usize] = xa[strided_offset(i, a.shape(), a.strides(), a.offset())];
                }
                start += a.shape()[axis];
            }
            y
        }
        Prim::WriteSlice { axis, at } => {
            let (dst, src) = (&inputs[0], &inputs[1]);
            let (db, sb) = (bits_of(&ins[0], dst)?, bits_of(&ins[1], src)?);
            check(dst.shape(), dst.strides(), dst.offset(), db.len())?;
            check(src.shape(), src.strides(), src.offset(), sb.len())?;
            let out_strides = row_major_strides(shape);
            let mut y: Vec<u32> = (0..n).map(|i| db[strided_offset(i, shape, dst.strides(), dst.offset())]).collect();
            for i in 0..src.size() {
                let o = strided_offset(i, src.shape(), &out_strides, 0) as isize + at as isize * out_strides[axis];
                y[o as usize] = sb[strided_offset(i, src.shape(), src.strides(), src.offset())];
            }
            y
        }
        Prim::SwiGlu => {
            let (g, u) = (&inputs[0], &inputs[1]);
            let (gb, ub) = (bits_of(&ins[0], g)?, bits_of(&ins[1], u)?);
            check(g.shape(), g.strides(), g.offset(), gb.len())?;
            check(u.shape(), u.strides(), u.offset(), ub.len())?;
            (0..n).map(|i| odt.store(reference::elementwise::swiglu_f32(odt.load(gb[g.offset() + i]), odt.load(ub[u.offset() + i])))).collect()
        }
        Prim::TakeRows => {
            let (t, ix) = (&inputs[0], &inputs[1]);
            let (tb, ib) = (bits_of(&ins[0], t)?, bits_of(&ins[1], ix)?);
            check(t.shape(), t.strides(), t.offset(), tb.len())?;
            check(ix.shape(), ix.strides(), ix.offset(), ib.len())?;
            let (v, d) = (t.shape()[0], t.shape()[1]);
            reference::index::take_rows(&tb[t.offset()..t.offset() + v * d], v, d, &ib[ix.offset()..ix.offset() + ix.size()], odt)
        }
        Prim::Rope { traditional } => {
            let (x, c, sn) = (&inputs[0], &inputs[1], &inputs[2]);
            let xb = bits_of(&ins[0], x)?;
            let (cb, sb) = (f32_of(&ins[1], c)?, f32_of(&ins[2], sn)?);
            check(x.shape(), x.strides(), x.offset(), xb.len())?;
            check(c.shape(), c.strides(), c.offset(), cb.len())?;
            check(sn.shape(), sn.strides(), sn.offset(), sb.len())?;
            let nd = x.ndim();
            let (t, d, half) = (x.shape()[nd - 2], x.shape()[nd - 1], c.shape()[1]);
            let mut y = Vec::with_capacity(n);
            for r in 0..n / d.max(1) {
                let pos = r % t;
                let row: Vec<f32> = xb[x.offset() + r * d..x.offset() + (r + 1) * d].iter().map(|&b| x.dtype().load(b)).collect();
                let cr = &cb[c.offset() + pos * half..c.offset() + (pos + 1) * half];
                let sr = &sb[sn.offset() + pos * half..sn.offset() + (pos + 1) * half];
                y.extend(reference::rope::rotate(&row, cr, sr, 2 * half, traditional).into_iter().map(|v| odt.store(v)));
            }
            y
        }
        Prim::Attention { scale_bits, mask } => {
            let dt = node.dtype();
            let p = attn_params(&inputs[0], &inputs[1], dt, scale_bits, mask)?;
            let load = |k: usize| -> Result<Vec<f32>> {
                let a = &inputs[k];
                let bits = bits_of(&ins[k], a)?;
                check(a.shape(), a.strides(), a.offset(), bits.len())?;
                // k/v may be head-strided views of a (16-bit) cache store: gather, widen
                Ok((0..a.size()).map(|e| a.dtype().load(bits[strided_offset(e, a.shape(), a.strides(), a.offset())])).collect())
            };
            let (q, k, v) = (load(0)?, load(1)?, load(2)?);
            let (h, hkv, tq, tk, d) = (p.h as usize, p.hkv as usize, p.tq as usize, p.tk as usize, p.d as usize);
            let spec = reference::attention::AttnSpec { tk, d, scale_t: p.scale, mask, dt };
            let mut y = Vec::with_capacity(n);
            for row in 0..(p.b as usize) * h * tq {
                let (i, hh, bb) = (row % tq, (row / tq) % h, row / (tq * h));
                let kv = (bb * hkv + hh / (h / hkv)) * tk * d;
                let o = reference::attention::attention_row(&spec, &q[row * d..(row + 1) * d], &k[kv..kv + tk * d], &v[kv..kv + tk * d], i);
                y.extend(o.into_iter().map(|x| odt.store(x)));
            }
            y
        }
        Prim::FastGgufAct { .. } => {
            return Err(Error::Unsupported("FastGgufAct requires Device::Gpu".into()));
        }
        Prim::Dequantize { .. }
        | Prim::QMatmul { .. }
        | Prim::QMatmulT { .. }
        | Prim::GgufDequantize(_)
        | Prim::GgufMatmul(_)
        | Prim::FastGgufMatmul(_)
        | Prim::GgufMatmulT(_) => {
            quant::run_cpu(prim, node, inputs, ins)?
        }
        Prim::Matmul | Prim::FastMatmul | Prim::SegMatmul => {
            let (a, b) = (&inputs[0], &inputs[1]);
            let p = matmul_params(a, b)?;
            let (xa, xb) = (bits_of(&ins[0], a)?, bits_of(&ins[1], b)?);
            check(a.shape(), a.strides(), a.offset(), xa.len())?;
            check(b.shape(), b.strides(), b.offset(), xb.len())?;
            let (m, nn, k) = (p.m as usize, p.n as usize, p.k as usize);
            let at = |bz: usize, i: usize, kk: usize| {
                a.dtype().load(xa[(p.a_off + bz as i64 * p.a_bs + i as i64 * p.a_rs + kk as i64 * p.a_cs) as usize])
            };
            let bt = |bz: usize, kk: usize, j: usize| {
                b.dtype().load(xb[(p.b_off + bz as i64 * p.b_bs + kk as i64 * p.b_rs + j as i64 * p.b_cs) as usize])
            };
            let seg = prim == Prim::SegMatmul;
            if m == 0 || nn == 0 {
                vec![]
            } else {
                reference::linalg::par_generate(p.batch as usize * m * nn, k, |idx| {
                    let (j, rem) = (idx % nn, idx / nn);
                    let (i, bz) = (rem % m, rem / m);
                    let v = if seg {
                        reference::linalg::seg_dot(k, |kk| at(bz, i, kk), |kk| bt(bz, kk, j))
                    } else {
                        reference::linalg::dot_chain(k, |kk| at(bz, i, kk), |kk| bt(bz, kk, j))
                    };
                    odt.store(v)
                })
            }
        }
        Prim::Random { key, uniform } => {
            let b = reference::random::bits(key, n);
            if uniform { b.into_iter().map(|w| reference::random::uniform_from_bits(w).to_bits()).collect() } else { b }
        }
        Prim::Argsort | Prim::InvertPermutation | Prim::Cumsum => {
            let a = &inputs[0];
            let xa = bits_of(&ins[0], a)?;
            check(a.shape(), a.strides(), a.offset(), xa.len())?;
            let row = a.shape().last().copied().ok_or_else(|| Error::Internal("row op on a 0-d array".into()))?;
            let rows = n.checked_div(row).unwrap_or(0);
            let raw = &xa[a.offset()..a.offset() + n];
            let row_bits = |r: usize| &raw[r * row..(r + 1) * row];
            let row_vals = |r: usize| -> Vec<f32> { row_bits(r).iter().map(|&b| a.dtype().load(b)).collect() };
            match prim {
                Prim::Argsort => (0..rows).flat_map(|r| reference::sort::argsort_row(&row_vals(r))).collect(),
                Prim::InvertPermutation => (0..rows).flat_map(|r| reference::sort::invert_permutation(row_bits(r))).collect(),
                _ => (0..rows).flat_map(|r| reference::sort::cumsum_row(&row_vals(r))).map(|v| odt.store(v)).collect(),
            }
        }
        Prim::GatherLast => {
            let (x, ix) = (&inputs[0], &inputs[1]);
            let (xb, ib) = (bits_of(&ins[0], x)?, bits_of(&ins[1], ix)?);
            check(x.shape(), x.strides(), x.offset(), xb.len())?;
            check(ix.shape(), ix.strides(), ix.offset(), ib.len())?;
            let (nx, m) = (x.shape()[x.ndim() - 1], ix.shape()[ix.ndim() - 1]);
            let rows = n.checked_div(m).unwrap_or(0);
            reference::index::gather_last(&xb[x.offset()..x.offset() + rows * nx], nx, &ib[ix.offset()..ix.offset() + n], m, odt)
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
        | Prim::FastGatherGgufMatmulBias(_) => crate::moe::run_cpu(prim, node, inputs, ins)?,
        Prim::GatedDeltaRule | Prim::GatedDeltaRuleVjp => crate::linear::run_cpu(prim, inputs, ins)?,
        Prim::Mamba2Scan => crate::mamba2::run_cpu(inputs, ins)?,
        Prim::GdnPreT1 { hk, hv, dk, dv, kk } => {
            crate::linear::fused_t1::run_pre_cpu(hk, hv, dk, dv, kk, inputs, ins)?
        }
        Prim::GdnPostNormT1 { hv, dv, out_tiled_hk, sigmoid_gate, eps_bits } => {
            crate::linear::fused_t1::run_post_cpu(hv, dv, out_tiled_hk, sigmoid_gate, eps_bits, node, inputs, ins)?
        }
        Prim::GdnConvShiftBatch { kk } => crate::linear::batch_t1::run_conv_shift_cpu(kk, inputs, ins)?,
        Prim::GdnPreBatch1 { hk, hv, dk, dv, kk } => {
            crate::linear::batch_t1::run_pre_batch_cpu(hk, hv, dk, dv, kk, inputs, ins)?
        }
        Prim::GdnGdrBatch1 => crate::linear::batch_t1::run_gdr_batch_cpu(inputs, ins)?,
        Prim::HcReduce { hc } => crate::qwen4::hc::run_hc_reduce_cpu(hc, node, inputs, ins)?,
        Prim::HcCombine { hc } => crate::qwen4::hc::run_hc_combine_cpu(hc, node, inputs, ins)?,
        Prim::FlashAttention { scale_bits, mask } | Prim::FastFlashAttention { scale_bits, mask } => {
            crate::flash::run_cpu(&attn_params(&inputs[0], &inputs[1], odt, scale_bits, mask)?, mask, node, inputs, ins)?
        }
        Prim::FastFlashDecodeBatch { .. } => {
            return Err(Error::Unsupported("FastFlashDecodeBatch is GPU-only (use per-slot fallback on CPU)".into()));
        }
        Prim::KvQuantize(_) | Prim::KvDequantize(_) | Prim::KvAttention { .. } | Prim::KvSoftmaxDots { .. } | Prim::KvPvFix { .. } => crate::kvcache::run_cpu(prim, node, inputs, ins)?,
        Prim::QsaSelect(params) => crate::qwen4::run_qsa_select_cpu(&params, inputs, ins)?,
        Prim::QsaAttention { scale_bits } | Prim::FastQsaAttention { scale_bits } => {
            crate::qwen4::run_qsa_cpu(scale_bits, node, inputs, ins)?
        }
        Prim::RelSinkAttention { tk, offset, window, extent }
        | Prim::FastRelSinkAttention { tk, offset, window, extent } => {
            crate::inkling2::run_rel_sink_cpu((tk, offset, window, extent), node, inputs, ins)?
        }
        Prim::MlaAttention { dv, scale_bits, offset, causal }
        | Prim::FastMlaAttention { dv, scale_bits, offset, causal } => {
            crate::mla::run_mla_cpu((dv, scale_bits, offset, causal), inputs, ins)?
        }
        Prim::FastMhcPreMix => crate::glm5::mhc_t1::run_mhc_pre_cpu(node, inputs, ins)?,
        Prim::FastMhcSinkhornPost { iters } => {
            crate::glm5::mhc_t1::run_mhc_sinkhorn_post_cpu(iters, node, inputs, ins)?
        }
        Prim::FastKda => crate::linear::run_cpu(Prim::GatedDeltaRule, inputs, ins)?,
        Prim::FastFlashDecodeGated { .. } => {
            return Err(Error::Unsupported("FastFlashDecodeGated is GPU-only (ExecMode::Fast)".into()));
        }
        Prim::FastNormAddNorm { .. } => {
            return Err(Error::Unsupported("FastNormAddNorm is GPU-only (ExecMode::Fast)".into()));
        }
        Prim::FastShortConv { .. } => {
            return Err(Error::Unsupported("FastShortConv is GPU-only (ExecMode::Fast)".into()));
        }
        Prim::View => return Err(Error::Internal("views are not computed".into())),
    };
    out.write_bits(odt, &y)
}
