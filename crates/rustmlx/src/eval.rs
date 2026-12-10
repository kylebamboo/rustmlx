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

use crate::alloc::Storage;
use crate::array::{Array, Device, Prim, State};
use crate::layout::*;
use kernels::metal::{CommandBuffer, ComputeEncoder, Error, MTLSize, Result, autorelease_pool};
use kernels::{Layout1, Layout2, MAX_DIMS, THREADGROUP};
use reference::elementwise::{BinaryOp, UnaryOp};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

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
    let mut visited: HashSet<*const crate::array::Node> = HashSet::new();
    let mut stack: Vec<(Array, bool)> = roots.iter().map(|a| ((*a).clone(), false)).collect();
    stack.reverse();
    while let Some((a, expanded)) = stack.pop() {
        if expanded {
            order.push(a);
            continue;
        }
        if !visited.insert(a.ptr_id()) {
            continue;
        }
        let inputs = match &*a.0.state.lock().unwrap() {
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

fn run(order: &[Array]) -> Result<()> {
    let ctx = crate::context();
    // Storage for nodes computed during this eval but not yet committed to Ready.
    let mut resolved: HashMap<*const crate::array::Node, Arc<Storage>> = HashMap::new();
    let mut batch = GpuBatch { cb: None, nodes: vec![] };

    let storage_of = |a: &Array, resolved: &HashMap<_, Arc<Storage>>| -> Arc<Storage> {
        a.storage().or_else(|| resolved.get(&a.ptr_id()).cloned()).expect("input evaluated before use")
    };

    for node in order {
        let (prim, inputs) = match &*node.0.state.lock().unwrap() {
            State::Pending { prim, inputs } => (*prim, inputs.clone()),
            State::Ready(_) => continue,
        };

        if prim == Prim::View {
            let s = storage_of(&inputs[0], &resolved);
            resolved.insert(node.ptr_id(), s);
            // Views don't compute; commit immediately if the source is already final.
            if inputs[0].storage().is_some() {
                commit(node, &mut resolved);
            } else {
                batch.nodes.push(node.clone());
            }
            continue;
        }

        let out = Arc::new(Storage::alloc(node.size() * 4));
        let ins: Vec<Arc<Storage>> = inputs.iter().map(|i| storage_of(i, &resolved)).collect();
        resolved.insert(node.ptr_id(), out.clone());

        match node.device() {
            Device::Gpu => {
                let (_, enc) = batch.cb.get_or_insert_with(|| {
                    let cb = ctx.queue.command_buffer();
                    let enc = cb.compute_encoder();
                    (cb, enc)
                });
                encode_gpu(ctx, enc, prim, node, &inputs, &ins, &out)?;
                batch.nodes.push(node.clone());
            }
            Device::Cpu => {
                flush(&mut batch, &mut resolved)?;
                run_cpu(prim, node, &inputs, &ins, &out);
                commit(node, &mut resolved);
            }
        }
    }
    flush(&mut batch, &mut resolved)
}

fn commit(node: &Array, resolved: &mut HashMap<*const crate::array::Node, Arc<Storage>>) {
    let s = resolved.remove(&node.ptr_id()).expect("resolved storage");
    // Replacing the state drops the node's inputs: their buffers can now be reused.
    *node.0.state.lock().unwrap() = State::Ready(s);
}

fn flush(batch: &mut GpuBatch, resolved: &mut HashMap<*const crate::array::Node, Arc<Storage>>) -> Result<()> {
    if let Some((cb, enc)) = batch.cb.take() {
        enc.end_encoding();
        cb.commit_and_wait()?;
    }
    for n in batch.nodes.drain(..) {
        commit(&n, resolved);
    }
    Ok(())
}

fn dims_u32(shape: &[usize]) -> [u32; MAX_DIMS] {
    let mut s = [1u32; MAX_DIMS];
    for (d, &x) in shape.iter().enumerate() {
        s[d] = x as u32;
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

fn binary_kernel(op: BinaryOp) -> &'static str {
    match op {
        BinaryOp::Add => "add_strided_f32",
        BinaryOp::Sub => "sub_strided_f32",
        BinaryOp::Mul => "mul_strided_f32",
        BinaryOp::Div => "div_strided_f32",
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
    match prim {
        Prim::Binary(op) => {
            let (a, b) = (&inputs[0], &inputs[1]);
            let layout = Layout2 {
                a_strides: strides_i64(&broadcast_strides(a.shape(), a.strides(), shape)),
                b_strides: strides_i64(&broadcast_strides(b.shape(), b.strides(), shape)),
                shape: dims_u32(shape),
                a_off: a.offset() as i64,
                b_off: b.offset() as i64,
                ndim: shape.len() as u32,
                n: n as u32,
            };
            if n == 0 {
                return Ok(());
            }
            enc.set_pipeline(&*ctx.pipeline(binary_kernel(op))?);
            enc.set_buffer(0, ins[0].buffer(), 0);
            enc.set_buffer(1, ins[1].buffer(), 0);
            enc.set_buffer(2, out.buffer(), 0);
            enc.set_bytes(3, &layout);
            enc.dispatch_threads(MTLSize::x(n), MTLSize::x(THREADGROUP));
        }
        Prim::Unary(_) | Prim::Copy => {
            let a = &inputs[0];
            let layout = Layout1 {
                a_strides: strides_i64(a.strides()),
                shape: dims_u32(shape),
                a_off: a.offset() as i64,
                ndim: shape.len() as u32,
                n: n as u32,
            };
            if n == 0 {
                return Ok(());
            }
            let kernel = match prim {
                Prim::Unary(UnaryOp::Exp) => "exp_strided_f32",
                _ => "copy_strided_f32",
            };
            enc.set_pipeline(&*ctx.pipeline(kernel)?);
            enc.set_buffer(0, ins[0].buffer(), 0);
            enc.set_buffer(1, out.buffer(), 0);
            enc.set_bytes(2, &layout);
            enc.dispatch_threads(MTLSize::x(n), MTLSize::x(THREADGROUP));
        }
        Prim::SumLastAxis => {
            let a = &inputs[0];
            let row = *a.shape().last().unwrap();
            let rows = n; // output elements
            if rows == 0 {
                return Ok(());
            }
            let row_u32 = u32::try_from(row).map_err(|_| Error("row too long".into()))?;
            enc.set_pipeline(&*ctx.pipeline("sum_rows_f32")?);
            enc.set_buffer(0, ins[0].buffer(), a.offset() * 4);
            enc.set_buffer(1, out.buffer(), 0);
            enc.set_bytes(2, &row_u32);
            enc.dispatch_threadgroups(MTLSize::x(rows), MTLSize::x(THREADGROUP));
        }
        Prim::View => unreachable!(),
    }
    Ok(())
}

/// CPU stream: the reference implementation, applied with the same index decomposition.
fn run_cpu(prim: Prim, node: &Array, inputs: &[Array], ins: &[Arc<Storage>], out: &Storage) {
    let n = node.size();
    let shape = node.shape();
    let y = unsafe { std::slice::from_raw_parts_mut(out.ptr(), n) };
    match prim {
        Prim::Binary(op) => {
            let (a, b) = (&inputs[0], &inputs[1]);
            let sa = broadcast_strides(a.shape(), a.strides(), shape);
            let sb = broadcast_strides(b.shape(), b.strides(), shape);
            let (pa, pb) = (ins[0].ptr() as *const f32, ins[1].ptr() as *const f32);
            for (i, yi) in y.iter_mut().enumerate() {
                let x = unsafe { *pa.add(strided_offset(i, shape, &sa, a.offset())) };
                let z = unsafe { *pb.add(strided_offset(i, shape, &sb, b.offset())) };
                *yi = reference::elementwise::binary(op, x, z);
            }
        }
        Prim::Unary(op) => {
            let a = &inputs[0];
            let pa = ins[0].ptr() as *const f32;
            for (i, yi) in y.iter_mut().enumerate() {
                *yi = reference::elementwise::unary(op, unsafe { *pa.add(strided_offset(i, shape, a.strides(), a.offset())) });
            }
        }
        Prim::Copy => {
            let a = &inputs[0];
            let pa = ins[0].ptr() as *const u32; // bit copy
            let yu = out.ptr() as *mut u32;
            for i in 0..n {
                unsafe { *yu.add(i) = *pa.add(strided_offset(i, shape, a.strides(), a.offset())) };
            }
        }
        Prim::SumLastAxis => {
            let a = &inputs[0];
            let row = *a.shape().last().unwrap();
            let base = unsafe { (ins[0].ptr() as *const f32).add(a.offset()) };
            for (r, yi) in y.iter_mut().enumerate() {
                let xs = unsafe { std::slice::from_raw_parts(base.add(r * row), row) };
                *yi = reference::reduce::sum_row_f32(xs);
            }
        }
        Prim::View => unreachable!(),
    }
}
