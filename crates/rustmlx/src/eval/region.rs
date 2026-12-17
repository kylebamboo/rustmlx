//! Dispatch of one planned fusion region (`crate::fuse`): the generated kernel with the
//! head's parameters bound exactly as the head's own kernel binds them.

use super::{GpuBatch, OpenBatch, ReadyRegion, RegionRun, RegionSpec, Resolved, count, matmul, matmul_params, storage_of};
use crate::alloc::Storage;
use crate::array::{Array, Prim};
use kernels::THREADGROUP;
use kernels::metal::{Error, MTLSize, Result};
use std::sync::Arc;

/// One fused region: every member's output from one generated dispatch (the head's kernel
/// with the region as its epilogue, or an elementwise grid).
pub(super) fn run_region(ctx: &kernels::Context, batch: &mut GpuBatch, resolved: &mut Resolved, region: &ReadyRegion) -> Result<()> {
    use crate::fuse::HeadKind;
    let RegionRun { spec, members, prims, externals, head_inputs } = region;
    let RegionSpec { pso, write, share, head, layout, .. } = &**spec;
    let ins = externals.iter().map(|e| storage_of(e, resolved)).collect::<Result<Vec<_>>>()?;
    // a prologue head's row input is computed in the region (no buffer)
    let prologue = head_inputs.first().is_some_and(|x| members.iter().any(|m| m.ptr_id() == x.ptr_id()));
    let head_ins = head_inputs.iter().skip(usize::from(prologue)).map(|e| storage_of(e, resolved)).collect::<Result<Vec<_>>>()?;
    let head_in = |k: usize| head_ins.get(k - usize::from(prologue)).ok_or_else(|| Error::Internal("fused head input missing".into()));
    let n = members[0].size();
    let written: Vec<&Array> = members.iter().zip(write).filter(|(_, w)| **w).map(|(m, _)| m).collect();
    let outs = written.iter().map(|m| Storage::alloc(m.size() * m.dtype().size()).map(Arc::new)).collect::<Result<Vec<_>>>()?;
    if batch.open.is_none() {
        batch.open = Some(OpenBatch::new(ctx)?);
    }
    if let Some(open) = &mut batch.open {
        let reads: Vec<&Storage> = ins.iter().chain(&head_ins).map(|s| &**s).collect();
        let writes: Vec<&Storage> = outs.iter().map(|s| &**s).collect();
        open.order(&reads, &writes)?;
        let enc = &open.node_encoder()?;
        let declared: Vec<&Storage> = reads.iter().chain(&writes).copied().collect();
        enc.set_pipeline(pso);
        let hs = head.map_or(0, |(_, h)| h.slots());
        for (k, st) in ins.iter().enumerate() {
            enc.set_buffer(hs + k, st.buffer(), 0);
        }
        for (j, st) in outs.iter().enumerate() {
            enc.set_buffer(hs + ins.len() + j, st.buffer(), 0);
        }
        enc.set_bytes(hs + ins.len() + outs.len(), layout);
        let u32_of = |v: usize, what: &str| u32::try_from(v).map_err(|_| Error::Unsupported(format!("{what} beyond 2^32-1")));
        match head {
            None => enc.dispatch_threads(MTLSize::x(n), MTLSize::x(THREADGROUP)),
            Some((_, HeadKind::Matmul | HeadKind::MatmulSmall | HeadKind::Matvec1 | HeadKind::Matvec4 | HeadKind::Matvec8 | HeadKind::Matvec16)) => {
                // identical to the plain matmul dispatch (the head kind is its schedule)
                let p = matmul_params(&head_inputs[0], &head_inputs[1])?;
                if !prologue {
                    enc.set_buffer(0, head_in(0)?.buffer(), 0);
                }
                enc.set_buffer(1, head_in(1)?.buffer(), 0);
                enc.set_bytes(2, &p.to_bytes());
                matmul::dispatch(enc, &p, matmul::generated_max_threads(pso))?; // backstop: planning checked
            }
            Some((_, HeadKind::SegMatmul | HeadKind::SegMatvec1 | HeadKind::SegMatvec4)) => {
                let p = matmul_params(&head_inputs[0], &head_inputs[1])?;
                if !prologue {
                    enc.set_buffer(0, head_in(0)?.buffer(), 0);
                }
                enc.set_buffer(1, head_in(1)?.buffer(), 0);
                enc.set_bytes(2, &p.to_bytes());
                matmul::dispatch_seg(enc, &p, false, matmul::generated_max_threads(pso))?;
            }
            Some((j, h)) => {
                // identical to the plain row-kernel dispatch: one threadgroup per row
                let a = &head_inputs[0];
                let row = a.shape().last().copied().ok_or_else(|| Error::Internal("row op on a 0-d array".into()))?;
                if !prologue {
                    enc.set_buffer(0, head_in(0)?.buffer(), 0);
                }
                enc.set_value(1, kernels::row_len(row)?);
                enc.set_value(2, u32_of(if prologue { 0 } else { a.offset() }, "offset")?);
                match h {
                    HeadKind::Mean => enc.set_value(3, row as f32),
                    HeadKind::RmsNorm => {
                        let (w, Prim::RmsNorm { eps_bits }) = (&head_inputs[1], prims[*j]) else {
                            return Err(Error::Internal("fused RMSNorm head without its weight".into()));
                        };
                        enc.set_buffer(3, head_in(1)?.buffer(), 0);
                        enc.set_value(4, u32_of(w.offset(), "offset")?);
                        enc.set_value(5, row as f32); // RNE, as the plain kernel
                        enc.set_value(6, f32::from_bits(eps_bits));
                    }
                    _ => {}
                }
                let rows = if *h == HeadKind::RmsNorm { members[*j].size() / row } else { members[*j].size() };
                enc.dispatch_threadgroups(MTLSize::x(rows), MTLSize::x(THREADGROUP));
            }
        }
        if enc.dispatch_count() != 1 {
            return Err(Error::Internal("a fused region must be exactly one dispatch".into()));
        }
        enc.check_bindings(&declared, &[])?;
    }
    batch.dispatches += 1;
    batch.open_dispatches += 1;
    count(1, 0);
    // each written member's buffer; shared alias views take their source's (members are in
    // evaluation order, so a source is resolved before its views)
    let mut storage: Vec<Option<Arc<Storage>>> = vec![None; members.len()];
    let mut outs = outs.into_iter();
    for (j, m) in members.iter().enumerate() {
        let st = if write[j] {
            let nb = m.size() * m.dtype().size();
            batch.bytes += nb;
            batch.open_bytes += nb;
            outs.next()
        } else {
            share[j].and_then(|src| storage[src].clone())
        };
        if let Some(st) = &st {
            resolved.insert(m.ptr_id(), st.clone());
            batch.nodes.push(m.clone());
        }
        storage[j] = st;
    }
    let _ = written;
    batch.keep_alive.extend(ins);
    batch.keep_alive.extend(head_ins);
    Ok(())
}

