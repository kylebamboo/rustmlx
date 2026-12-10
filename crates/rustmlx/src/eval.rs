//! Graph evaluation.
//!
//! Phase-1 rules:
//! - Topologically order all pending nodes reachable from the roots.
//! - GPU nodes are encoded into ONE command buffer / encoder, one dispatch per node.
//! - Before a CPU node runs, the pending GPU batch is committed and awaited (the CPU
//!   reads the same unified-memory buffers).
//! - A node becomes `Ready` only after the batch that computed it completed successfully,
//!   so a failed eval leaves the graph pending (and re-evaluable).
//! - Inputs (and therefore their buffers) stay alive until that point; only then can
//!   their storage return to the pool.
//! - One autorelease pool per eval.

use crate::alloc::Storage;
use crate::array::{Array, Device, Node, Prim, State};
use crate::layout::*;
use kernels::metal::{CommandBuffer, ComputeEncoder, Error, MTLSize, Result, autorelease_pool};
use kernels::{Layout1, Layout2, MAX_DIMS, THREADGROUP};
use reference::dtype::Dtype;
use reference::elementwise::{BinaryOp, UnaryOp};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

type Resolved = HashMap<*const Node, Arc<Storage>>;

/// Evaluate every array in `roots` (and everything they depend on).
pub fn eval(roots: &[&Array]) -> Result<()> {
    let order = topo_order(roots);
    if order.is_empty() {
        return Ok(());
    }
    autorelease_pool(|| run(&order))
}

/// Post-order DFS over pending nodes (iterative; graphs can be deep).
fn topo_order(roots: &[&Array]) -> Vec<Array> {
    let mut order = vec![];
    let mut visited: HashSet<*const Node> = HashSet::new();
    let mut stack: Vec<(Array, bool)> = roots.iter().rev().map(|a| ((*a).clone(), false)).collect();
    while let Some((a, expanded)) = stack.pop() {
        if expanded {
            order.push(a);
            continue;
        }
        if !visited.insert(a.ptr_id()) {
            continue;
        }
        let inputs = match &*a.0.state() {
            State::Ready(_) => continue,
            State::Pending { inputs, .. } => inputs.clone(),
        };
        stack.push((a, true));
        for i in inputs.into_iter().rev() {
            if !visited.contains(&i.ptr_id()) {
                stack.push((i, false));
            }
        }
    }
    order
}

struct GpuBatch {
    cb: Option<(CommandBuffer, ComputeEncoder)>,
    /// Nodes computed in this batch, committed to Ready after completion.
    nodes: Vec<Array>,
}

fn storage_of(a: &Array, resolved: &Resolved) -> Result<Arc<Storage>> {
    a.storage()
        .or_else(|| resolved.get(&a.ptr_id()).cloned())
        .ok_or_else(|| Error::Internal("input used before it was evaluated".into()))
}

fn run(order: &[Array]) -> Result<()> {
    let ctx = crate::context()?;
    // Storage for nodes computed during this eval but not yet committed to Ready.
    let mut resolved: Resolved = HashMap::new();
    let mut batch = GpuBatch { cb: None, nodes: vec![] };

    for node in order {
        let (prim, inputs) = match &*node.0.state() {
            State::Pending { prim, inputs } => (*prim, inputs.clone()),
            State::Ready(_) => continue,
        };

        if prim == Prim::View {
            let s = storage_of(&inputs[0], &resolved)?;
            resolved.insert(node.ptr_id(), s);
            // Views don't compute; commit immediately if the source is already final.
            if inputs[0].storage().is_some() {
                commit(node, &mut resolved)?;
            } else {
                batch.nodes.push(node.clone());
            }
            continue;
        }

        let ins = inputs.iter().map(|i| storage_of(i, &resolved)).collect::<Result<Vec<_>>>()?;
        match node.device() {
            Device::Gpu => {
                let out = Arc::new(Storage::alloc(node.size() * node.dtype().size())?);
                if batch.cb.is_none() {
                    let cb = ctx.queue.command_buffer()?;
                    let enc = cb.compute_encoder()?;
                    batch.cb = Some((cb, enc));
                }
                if let Some((_, enc)) = &batch.cb {
                    encode_gpu(ctx, enc, prim, node, &inputs, &ins, &out)?;
                }
                resolved.insert(node.ptr_id(), out);
                batch.nodes.push(node.clone());
            }
            Device::Cpu => {
                flush(&mut batch, &mut resolved)?;
                let mut out = Storage::alloc(node.size() * node.dtype().size())?;
                run_cpu(prim, node, &inputs, &ins, &mut out)?;
                resolved.insert(node.ptr_id(), Arc::new(out));
                commit(node, &mut resolved)?;
            }
        }
    }
    flush(&mut batch, &mut resolved)
}

fn commit(node: &Array, resolved: &mut Resolved) -> Result<()> {
    let s = resolved.remove(&node.ptr_id()).ok_or_else(|| Error::Internal("committing an unresolved node".into()))?;
    // Replacing the state drops the node's inputs: their buffers can now be reused.
    *node.0.state() = State::Ready(s);
    Ok(())
}

fn flush(batch: &mut GpuBatch, resolved: &mut Resolved) -> Result<()> {
    if let Some((cb, enc)) = batch.cb.take() {
        enc.end_encoding();
        cb.commit_and_wait()?;
    }
    for n in std::mem::take(&mut batch.nodes) {
        commit(&n, resolved)?;
    }
    Ok(())
}

fn dims_u32(shape: &[usize]) -> [u32; MAX_DIMS] {
    let mut s = [1u32; MAX_DIMS];
    for (d, &x) in shape.iter().enumerate() {
        s[d] = x as u32; // numel <= u32::MAX is enforced at node construction
    }
    s
}

fn strides_i64(strides: &[isize]) -> [i64; MAX_DIMS] {
    let mut s = [0i64; MAX_DIMS];
    for (d, &x) in strides.iter().enumerate() {
        s[d] = x as i64;
    }
    s
}

fn binary_kernel(op: BinaryOp, dt: Dtype) -> String {
    let name = match op {
        BinaryOp::Add => "add",
        BinaryOp::Sub => "sub",
        BinaryOp::Mul => "mul",
        BinaryOp::Div => "div",
    };
    format!("{name}_strided_{}", dt.name())
}

/// Kernel for a one-input elementwise prim producing `node` from `input`.
fn unary_kernel(prim: Prim, input: Dtype, out: Dtype) -> Result<String> {
    match prim {
        Prim::Unary(UnaryOp::Exp) => Ok(format!("exp_strided_{}", out.name())),
        Prim::Copy => Ok(format!("copy_strided_b{}", out.size() * 8)),
        Prim::Cast => Ok(format!("cast_strided_{}_{}", input.name(), out.name())),
        p => Err(Error::Internal(format!("{p:?} is not a one-input elementwise kernel"))),
    }
}

fn encode_gpu(
    ctx: &kernels::Context,
    enc: &ComputeEncoder,
    prim: Prim,
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
) -> Result<()> {
    let n = node.size();
    let shape = node.shape();
    if n == 0 {
        return Ok(());
    }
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
        Prim::SumLastAxis => {
            let a = &inputs[0];
            let row = a.shape().last().copied().ok_or_else(|| Error::Internal("sum of a 0-d array".into()))?;
            let row = u32::try_from(row).map_err(|_| Error::Unsupported("row longer than 2^32-1".into()))?;
            let off = u32::try_from(a.offset()).map_err(|_| Error::Unsupported("offset beyond 2^32-1".into()))?;
            enc.set_pipeline(&*ctx.pipeline(&format!("sum_rows_{}", a.dtype().name()))?);
            enc.set_buffer(0, ins[0].buffer(), 0);
            enc.set_buffer(1, out.buffer(), 0);
            enc.set_value(2, row);
            enc.set_value(3, off);
            enc.dispatch_threadgroups(MTLSize::x(n), MTLSize::x(THREADGROUP));
        }
        Prim::View => return Err(Error::Internal("views are not dispatched".into())),
    }
    Ok(())
}

/// CPU stream: the reference implementation, applied with the same index decomposition
/// and the same load (exact) / compute (f32, `reference::ops`) / store (RNE) steps.
fn run_cpu(prim: Prim, node: &Array, inputs: &[Array], ins: &[Arc<Storage>], out: &mut Storage) -> Result<()> {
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
            let (xa, xb) = (ins[0].read_bits(a.dtype())?, ins[1].read_bits(b.dtype())?);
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
        Prim::Unary(_) | Prim::Copy | Prim::Cast => {
            let a = &inputs[0];
            let xa = ins[0].read_bits(a.dtype())?;
            check(a.shape(), a.strides(), a.offset(), xa.len())?;
            let src = |i: usize| xa[strided_offset(i, shape, a.strides(), a.offset())];
            match prim {
                Prim::Unary(op) => (0..n).map(|i| odt.store(reference::elementwise::unary(op, a.dtype().load(src(i))))).collect(),
                Prim::Copy => (0..n).map(src).collect(), // bit copy
                _ => (0..n).map(|i| odt.store(a.dtype().load(src(i)))).collect(), // Cast
            }
        }
        Prim::SumLastAxis => {
            let a = &inputs[0];
            let row = a.shape().last().copied().ok_or_else(|| Error::Internal("sum of a 0-d array".into()))?;
            let xa = ins[0].read_bits(a.dtype())?;
            check(a.shape(), a.strides(), a.offset(), xa.len())?;
            let vals: Vec<f32> = xa[a.offset()..a.offset() + n * row].iter().map(|&b| a.dtype().load(b)).collect();
            (0..n).map(|r| odt.store(reference::reduce::sum_row_f32(&vals[r * row..(r + 1) * row]))).collect()
        }
        Prim::View => return Err(Error::Internal("views are not computed".into())),
    };
    out.write_bits(odt, &y)
}
