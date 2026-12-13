//! The GPU encoders of the KV-cache prims (quantise, dequantise, attention, the multi-row
//! softmax and P·V fix); see `kvcache.rs` and kvcache.metal.

use super::{KvLayout, KvQuant, QUERY_CHUNK_ROWS, u32_of};
use crate::alloc::Storage;
use crate::array::{Array, Prim};
use crate::{Error, Result};
use kernels::metal::MTLSize;
use kernels::{KvParams, THREADGROUP};
use std::sync::Arc;

/// Kernel parameters of a KV attention or dequantise node.
fn kv_params(q: &[usize], store: &Array, d: usize, offset: u32, layout: KvLayout, quant: Option<KvQuant>, scale: f32) -> Result<KvParams> {
    let ks = store.shape();
    let kv_hs = crate::layout::kv_head_stride(ks, store.strides()).ok_or_else(|| Error::Internal("KV store is not head-strided".into()))?;
    Ok(KvParams {
        b: u32_of(q[0], "batch")?,
        h: u32_of(q[1], "heads")?,
        hkv: u32_of(ks[1], "kv heads")?,
        tq: u32_of(q[2], "query rows")?,
        d: u32_of(d, "head dim")?,
        offset,
        sinks: layout.sinks,
        window: layout.window,
        ring: layout.ring,
        tk: 0,
        i0: 0,
        c: 0,
        r0: 0,
        scale,
        kv_hs: u32_of(kv_hs, "kv head stride")?,
        row_len: u32_of(ks[3], "kv row")?,
        group: quant.map_or(0, |q| q.group),
        shift: 0,
        nu: 0,
    })
}

fn kind(quant: Option<KvQuant>) -> &'static str {
    match quant.map(|q| q.bits) {
        Some(8) => "_q8",
        Some(_) => "_q4",
        None => "",
    }
}

/// GPU stream of the KV-cache prims. Returns the number of dispatches.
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
        Prim::KvQuantize(qz) => {
            let x = &inputs[0];
            let d = x.shape()[x.ndim() - 1];
            let rows = x.size() / d;
            let groups = rows * (d / qz.group as usize);
            enc.set_pipeline(&*ctx.pipeline(&format!("kv_quantize{}_{}", qz.bits, x.dtype().name()))?);
            enc.set_buffer(0, ins[0].buffer(), x.offset() * x.dtype().size());
            enc.set_buffer(1, out.buffer(), 0);
            enc.set_value(2, u32_of(rows, "kv rows")?);
            enc.set_value(3, u32_of(d, "head dim")?);
            enc.set_value(4, qz.group);
            enc.dispatch_threads(MTLSize::x(groups), MTLSize::x(THREADGROUP));
            Ok(1)
        }
        Prim::KvDequantize(qz) => {
            let st = &inputs[0];
            let s = st.shape();
            let d = node.shape()[3];
            let mut p = kv_params(&[s[0], s[1], 1, d], st, d, 0, KvLayout::FULL, Some(qz), 0.0)?;
            p.tk = u32_of(s[2], "kv rows")?;
            enc.set_pipeline(&*ctx.pipeline(&format!("kv_dequantize{}_{}", qz.bits, dt.name()))?);
            enc.set_buffer(0, ins[0].buffer(), st.offset() * 4);
            enc.set_buffer(1, out.buffer(), 0);
            enc.set_bytes(2, &p.to_bytes());
            enc.dispatch_threads(MTLSize::new(d, s[2], s[0] * s[1]), MTLSize::new(d.min(THREADGROUP), 1, 1));
            Ok(1)
        }
        Prim::KvAttention { scale_bits, offset, layout, quant, flash: true } => crate::flash::encode_kv_gpu((ctx, enc), (scale_bits, offset, layout, quant), node, inputs, ins, out, scratch),
        Prim::KvAttention { scale_bits, offset, layout, quant, .. } => {
            let (q, k) = (&inputs[0], &inputs[1]);
            let qs = q.shape().to_vec();
            let d = qs[3];
            let mut p = kv_params(&qs, k, d, offset, layout, quant, dt.load(dt.store(f32::from_bits(scale_bits))))?;
            let (heads, tq) = (qs[0] * qs[1], qs[2]);
            if tq <= 4 {
                crate::alloc::clear_prefill_scratch();
            }
            // visible counts never decrease with the position: the last row has the most keys
            let tk = layout.visible(offset as usize + tq - 1).n;
            p.tk = u32_of(tk, "visible keys")?;
            // head rows in passes under the decode cap (FP_CONTRACT_ATTENTION_SCRATCH.md); there is
            // no scratch-free KV kernel, so a row past the cap is refused
            let row_bytes = tk.checked_mul(dt.size()).ok_or_else(|| Error::Unsupported("kv attention scratch size".into()))?;
            let cap = crate::eval::attention_decode_cap(ctx.max_buffer_length);
            let forced = QUERY_CHUNK_ROWS.load(std::sync::atomic::Ordering::Relaxed);
            let c = if forced > 0 { forced.clamp(1, tq) } else { tq };
            let n = crate::eval::attention_decode_pass_rows(heads * c, row_bytes, cap).ok_or_else(|| {
                // flash attention keeps no score scratch: suggest it where it covers the mode
                let hint = match (crate::flash::kv_supported(layout.window != 0, quant), layout.window != 0) {
                    (Ok(()), _) => "use flash attention (--attn flash), which keeps no score scratch",
                    (Err(_), true) => "flash attention (--attn flash) keeps no score scratch but does not cover a quantised window cache: use an unquantised window cache with it, or a smaller window",
                    (Err(_), false) => "flash attention (--attn flash) keeps no score scratch but needs an 8-bit cache: use a q8 cache with it, or a window cache",
                };
                Error::Unsupported(format!("KV cache attention over {tk} visible keys needs {row_bytes} score bytes per head row, past the {cap}-byte decode scratch cap: {hint}"))
            })?;
            let sc = Arc::new(Storage::alloc(row_bytes * n)?); // n * row_bytes <= the cap
            let es = k.dtype().size();
            // a 16-bit store under f32: the mixed kernels (FP_CONTRACT_KV_DTYPE.md)
            let kd = if quant.is_none() && k.dtype() != dt { format!("_kv{}", k.dtype().name()) } else { kind(quant).to_string() };
            let (scores, softmax, pv) = (
                ctx.pipeline(&format!("kv_scores{kd}_{}", dt.name()))?,
                ctx.pipeline(&format!("kv_softmax_{}", dt.name()))?,
                ctx.pipeline(&format!("kv_pv{kd}_{}", dt.name()))?,
            );
            let mut dispatches = 0;
            for (i0, r0) in (0..tq).step_by(c).flat_map(|i0| (0..heads * c.min(tq - i0)).step_by(n).map(move |r0| (i0, r0))) {
                let cc = c.min(tq - i0);
                // i0 < tq and r0 < heads * tq (the query's element count), which fit u32
                (p.i0, p.c, p.r0) = (i0 as u32, cc as u32, r0 as u32);
                let rows = n.min(heads * cc - r0);
                let pbytes = p.to_bytes();
                enc.set_pipeline(&scores);
                enc.set_buffer(0, ins[0].buffer(), q.offset() * dt.size());
                enc.set_buffer(1, ins[1].buffer(), k.offset() * es);
                enc.set_buffer(2, sc.buffer(), 0);
                enc.set_bytes(3, &pbytes);
                enc.dispatch_threads(MTLSize::new(tk, rows, 1), MTLSize::x(THREADGROUP));
                enc.set_pipeline(&softmax);
                enc.set_buffer(0, sc.buffer(), 0);
                enc.set_bytes(1, &pbytes);
                enc.dispatch_threadgroups(MTLSize::x(rows), MTLSize::x(THREADGROUP));
                enc.set_pipeline(&pv);
                enc.set_buffer(0, sc.buffer(), 0);
                enc.set_buffer(1, ins[2].buffer(), inputs[2].offset() * es);
                enc.set_buffer(2, out.buffer(), 0);
                enc.set_bytes(3, &pbytes);
                let width = d.min(pv.max_total_threads_per_threadgroup());
                enc.dispatch_threads(MTLSize::new(d, rows, 1), MTLSize::new(width, 1, 1));
                dispatches += 3;
            }
            scratch.push(sc);
            Ok(dispatches)
        }
        Prim::KvSoftmaxDots { .. } | Prim::KvPvFix { .. } => {
            let (scale_bits, offset, layout, shift, tq) = match prim {
                Prim::KvSoftmaxDots { scale_bits, offset, layout, shift, tq } => (scale_bits, offset, layout, shift, tq),
                Prim::KvPvFix { offset, layout, shift, tq } => (0, offset, layout, shift, tq),
                _ => return Err(Error::Internal("not a multi-row KV prim".into())),
            };
            let ds = inputs[0].shape();
            let rows = ds[0] * ds[1] * ds[2];
            let g = ds[2] / tq as usize;
            let (nu, d) = match prim {
                Prim::KvPvFix { .. } => (inputs[1].shape()[3], ds[3]),
                _ => (ds[3], 0),
            };
            let mut p = KvParams {
                b: u32_of(ds[0], "batch")?,
                h: u32_of(ds[1] * g, "heads")?,
                hkv: u32_of(ds[1], "kv heads")?,
                tq,
                d: u32_of(d, "head dim")?,
                offset,
                sinks: layout.sinks,
                window: layout.window,
                ring: 0,
                scale: dt.load(dt.store(f32::from_bits(scale_bits))),
                shift,
                nu: u32_of(nu, "keys")?,
                ..KvParams::default()
            };
            p.c = tq;
            let es = dt.size();
            if let Prim::KvSoftmaxDots { .. } = prim {
                enc.set_pipeline(&*ctx.pipeline(&format!("kv_softmax_dots_{}", dt.name()))?);
                enc.set_buffer(0, ins[0].buffer(), inputs[0].offset() * es);
                enc.set_buffer(1, out.buffer(), 0);
                enc.set_bytes(2, &p.to_bytes());
                enc.dispatch_threadgroups(MTLSize::x(rows), MTLSize::x(THREADGROUP));
            } else {
                let fix = ctx.pipeline(&format!("kv_pv_fix_{}", dt.name()))?;
                enc.set_pipeline(&fix);
                for j in 0..3 {
                    enc.set_buffer(j, ins[j].buffer(), inputs[j].offset() * es);
                }
                enc.set_buffer(3, out.buffer(), 0);
                enc.set_bytes(4, &p.to_bytes());
                enc.dispatch_threads(MTLSize::new(d, rows, 1), MTLSize::new(d.min(fix.max_total_threads_per_threadgroup()), 1, 1));
            }
            Ok(1)
        }
        p => Err(Error::Internal(format!("{p:?} is not a KV-cache prim"))),
    }
}
