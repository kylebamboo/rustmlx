//! Reverse-mode autodiff over the lazy graph: function transforms in the style of MLX.
//!
//! [`vjp`] runs `f` on the primals, walks the resulting (unevaluated) graph back from the
//! outputs, and builds the cotangent of every primal as another lazy graph. Gradients are
//! therefore ordinary arrays: exact on both streams by construction, and differentiable
//! again (higher-order gradients).
//!
//! **Determinism.** When a value feeds several consumers, its cotangent is the sum of their
//! contributions in a fixed order: consumers are visited in reverse topological order of
//! the forward graph (a deterministic DFS from the outputs), and each consumer's input
//! contributions are added in input order. The same program therefore produces the same
//! gradient bits every run, on the GPU and the CPU alike (docs/FP_CONTRACT.md).
//!
//! **Rules.** Fused attention is differentiated through the graph that defines it, so fused
//! and unfused forms have identical gradients. SwiGLU has an explicit derivative (finite for
//! every finite input; the defining graph's is NaN once `exp(-gate)` overflows). Index inputs
//! (u32) and quantised weights have no gradient. The graph must be unevaluated when `vjp`
//! walks it: an array evaluated inside `f` has dropped the record of how it was computed,
//! so it acts as a constant, and no gradient flows through it (undetectable afterwards;
//! do not evaluate inside `f`).

use crate::array::{Prim, ReduceOp, ViewKind};
use crate::{Array, AttnMask, BinaryOp, CompareOp, Dtype, Error, Result, UnaryOp};
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};

type Id = *const crate::array::Node;
type CustomRule = Box<dyn Fn(&Array, &HashSet<Id>) -> Result<Vec<Option<Array>>>>;

struct CustomVjp {
    inputs: Vec<Array>,
    rule: CustomRule,
}

thread_local! {
    /// Scoped custom VJP registrations for the active `vjp` / `value_and_grad` forward trace(s).
    /// Empty outside `vjp` / `value_and_grad` so inference never stores anything.
    static CUSTOM_STACK: RefCell<Vec<HashMap<Id, CustomVjp>>> = const { RefCell::new(vec![]) };
}

struct TraceGuard(usize);

impl TraceGuard {
    fn enter() -> Self {
        let depth = CUSTOM_STACK.with(|s| {
            let mut stack = s.borrow_mut();
            stack.push(HashMap::new());
            stack.len()
        });
        Self(depth)
    }

    fn finish(self) -> HashMap<Id, CustomVjp> {
        let map = CUSTOM_STACK.with(|s| s.borrow_mut().pop().unwrap_or_default());
        std::mem::forget(self);
        map
    }
}

impl Drop for TraceGuard {
    fn drop(&mut self) {
        CUSTOM_STACK.with(|s| {
            let mut stack = s.borrow_mut();
            if stack.len() >= self.0 {
                stack.truncate(self.0 - 1);
            }
        });
    }
}

/// Whether reverse-mode autodiff (`vjp` / `value_and_grad`) is actively tracing a forward graph
/// on the current thread. Inference-only caches (such as `LoraLayer::neg_b`) bypass pre-evaluated
/// `Ready` nodes while `is_tracing()` is `true` so gradients flow back to primal leaves.
pub(crate) fn is_tracing() -> bool {
    CUSTOM_STACK.with(|s| !s.borrow().is_empty())
}

/// Register a checkpointed custom reverse-mode VJP rule for `out` over `inputs` during the active
/// `vjp` / `value_and_grad` trace (no-op during ordinary forward evaluation outside autodiff).
pub(crate) fn register_custom_vjp(
    out: &Array,
    inputs: Vec<Array>,
    rule: impl Fn(&Array, &HashSet<Id>) -> Result<Vec<Option<Array>>> + 'static,
) {
    CUSTOM_STACK.with(|s| {
        if let Some(top) = s.borrow_mut().last_mut() {
            top.insert(out.ptr_id(), CustomVjp { inputs, rule: Box::new(rule) });
        }
    });
}

/// `(f(primals), cotangents of the primals)` given output cotangents (one per output, same
/// shape and dtype). A primal that does not influence any output gets a zero cotangent.
pub fn vjp(f: impl FnOnce(&[Array]) -> Result<Vec<Array>>, primals: &[Array], cotangents: &[Array]) -> Result<(Vec<Array>, Vec<Array>)> {
    let trace = TraceGuard::enter();
    let outs = f(primals)?;
    let custom = trace.finish();
    if outs.len() != cotangents.len() {
        return Err(Error::InvalidArgument(format!("vjp: {} outputs but {} cotangents", outs.len(), cotangents.len())));
    }
    for (o, c) in outs.iter().zip(cotangents) {
        if o.shape() != c.shape() || o.dtype() != c.dtype() {
            return Err(Error::InvalidArgument(format!("vjp: cotangent {:?} {:?} for output {:?} {:?}", c.shape(), c.dtype(), o.shape(), o.dtype())));
        }
    }
    let grads = backward(&outs, cotangents, primals, &custom)?;
    Ok((outs, grads))
}

/// `(f(primals), d f / d primals)` for a scalar-valued (0-d, or single-element) `f`.
pub fn value_and_grad(f: impl FnOnce(&[Array]) -> Result<Array>, primals: &[Array]) -> Result<(Array, Vec<Array>)> {
    let trace = TraceGuard::enter();
    let out = f(primals)?;
    let custom = trace.finish();
    if out.size() != 1 || !out.dtype().is_float() {
        return Err(Error::InvalidArgument(format!("value_and_grad needs a single float output, got {:?} {:?}", out.shape(), out.dtype())));
    }
    let one = constant(1.0, out.dtype(), out.device())?.try_broadcast_to(out.shape())?;
    let grads = backward(std::slice::from_ref(&out), &[one], primals, &custom)?;
    Ok((out, grads))
}

/// `d f / d primals` for a scalar-valued `f`.
pub fn grad(f: impl FnOnce(&[Array]) -> Result<Array>, primals: &[Array]) -> Result<Vec<Array>> {
    value_and_grad(f, primals).map(|(_, g)| g)
}

fn constant(v: f32, dtype: Dtype, device: crate::Device) -> Result<Array> {
    Array::scalar(v, device)?.try_astype(dtype)
}

fn zeros(shape: &[usize], dtype: Dtype, device: crate::Device) -> Result<Array> {
    constant(0.0, dtype, device)?.try_broadcast_to(shape)
}

fn backward(outs: &[Array], cotangents: &[Array], primals: &[Array], custom: &HashMap<Id, CustomVjp>) -> Result<Vec<Array>> {
    let primal_ids: HashSet<Id> = primals.iter().map(Array::ptr_id).collect();
    // deterministic post-order DFS from the outputs; stops at primals and evaluated leaves
    let mut order: Vec<Array> = vec![];
    let mut seen: HashSet<Id> = HashSet::new();
    let mut stack: Vec<(Array, bool)> = outs.iter().rev().map(|o| (o.clone(), false)).collect();
    while let Some((a, expanded)) = stack.pop() {
        if expanded {
            order.push(a);
            continue;
        }
        if !seen.insert(a.ptr_id()) {
            continue;
        }
        let inputs = if primal_ids.contains(&a.ptr_id()) {
            None
        } else if let Some(cv) = custom.get(&a.ptr_id()) {
            Some(cv.inputs.clone())
        } else {
            a.pending().map(|(_, i)| i)
        };
        stack.push((a, true));
        if let Some(inputs) = inputs {
            for i in inputs.into_iter().rev() {
                if !seen.contains(&i.ptr_id()) {
                    stack.push((i, false));
                }
            }
        }
    }
    // Nodes that depend on at least one primal (post-order: inputs precede consumers).
    let mut active: HashSet<Id> = HashSet::new();
    for node in &order {
        let id = node.ptr_id();
        let dep = if let Some(cv) = custom.get(&id) {
            cv.inputs.iter().any(|i| active.contains(&i.ptr_id()))
        } else {
            node.pending().is_some_and(|(_, ins)| ins.iter().any(|i| active.contains(&i.ptr_id())))
        };
        if primal_ids.contains(&id) || dep {
            active.insert(id);
        }
    }
    let mut grads: HashMap<Id, Array> = HashMap::new();
    let add = |grads: &mut HashMap<Id, Array>, a: &Array, c: Array| -> Result<()> {
        let c = if c.dtype() == a.dtype() { c } else { c.try_astype(a.dtype())? };
        match grads.remove(&a.ptr_id()) {
            Some(prev) => {
                grads.insert(a.ptr_id(), prev.try_binary(&c, BinaryOp::Add)?);
            }
            None => {
                grads.insert(a.ptr_id(), c);
            }
        }
        Ok(())
    };
    for (o, c) in outs.iter().zip(cotangents) {
        if o.dtype().is_float() {
            add(&mut grads, o, c.clone())?;
        }
    }
    // consumers before their inputs
    for node in order.iter().rev() {
        if primal_ids.contains(&node.ptr_id()) {
            continue;
        }
        let Some(g) = grads.get(&node.ptr_id()).cloned() else { continue };
        if let Some(cv) = custom.get(&node.ptr_id()) {
            let contribs = (cv.rule)(&g, &active)?;
            for (inp, c) in cv.inputs.iter().zip(contribs) {
                if let Some(c) = c
                    && inp.dtype().is_float()
                {
                    add(&mut grads, inp, c)?;
                }
            }
            continue;
        }
        let Some((prim, inputs)) = node.pending() else { continue }; // a leaf (evaluated)
        let contribs = rule(prim, node, &inputs, &g, &active)?;
        for (inp, c) in inputs.iter().zip(contribs) {
            if let Some(c) = c
                && inp.dtype().is_float()
            {
                add(&mut grads, inp, c)?;
            }
        }
    }
    // a primal reached only through an evaluated array has no recorded path
    primals
        .iter()
        .map(|p| match grads.get(&p.ptr_id()) {
            Some(g) => Ok(g.clone()),
            None if p.dtype().is_float() => zeros(p.shape(), p.dtype(), p.device()),
            // integer primals (indices) have no gradient: u32 zeros
            None => Array::from_indices(&vec![0; p.size()], p.shape(), p.device()),
        })
        .collect()
}

/// Input cotangents of one node (None: no gradient flows to that input).
fn rule(prim: Prim, node: &Array, inputs: &[Array], g: &Array, active: &HashSet<Id>) -> Result<Vec<Option<Array>>> {
    let dev = node.device();
    let dt = node.dtype();
    let c = |v: f32| constant(v, dt, dev);
    let sum_to = |x: Array, like: &Array| x.try_sum_to_shape(like.shape());
    Ok(match prim {
        Prim::Binary(op) => {
            let (a, b) = (&inputs[0], &inputs[1]);
            let (ga, gb) = match op {
                BinaryOp::Add => (g.clone(), g.clone()),
                BinaryOp::Sub => (g.clone(), g.try_neg()?),
                BinaryOp::Mul => (g.try_binary(b, BinaryOp::Mul)?, g.try_binary(a, BinaryOp::Mul)?),
                BinaryOp::Div => {
                    // d(a/b)/db = -(a/b)/b = -y/b
                    (g.try_binary(b, BinaryOp::Div)?, g.try_binary(node, BinaryOp::Mul)?.try_binary(b, BinaryOp::Div)?.try_neg()?)
                }
                BinaryOp::Maximum | BinaryOp::Minimum => {
                    // the gradient follows the selected operand; ties go to `a`
                    let sel = a.try_compare(b, if op == BinaryOp::Maximum { CompareOp::Ge } else { CompareOp::Le })?;
                    let z = c(0.0)?;
                    (Array::try_where(&sel, g, &z)?, Array::try_where(&sel, &z, g)?)
                }
            };
            vec![Some(sum_to(ga, a)?), Some(sum_to(gb, b)?)]
        }
        Prim::Unary(op) => {
            let x = &inputs[0];
            let gx = match op {
                UnaryOp::Exp => {
                    // g · y, but a zero g at y = +inf gives that zero, not 0 · inf = NaN
                    // (docs/FP_CONTRACT.md, autodiff): bit-identical to g · y whenever y is finite
                    let (z, inf) = (c(0.0)?, c(f32::INFINITY)?);
                    let y_inf = Array::try_where(&node.try_compare(&inf, CompareOp::Eq)?, &z, node)?;
                    let e = Array::try_where(&g.try_compare(&z, CompareOp::Eq)?, &y_inf, node)?;
                    g.try_binary(&e, BinaryOp::Mul)?
                }
                UnaryOp::Log => g.try_binary(x, BinaryOp::Div)?,
                UnaryOp::Neg => g.try_neg()?,
                UnaryOp::Abs => Array::try_where(&x.try_compare(&c(0.0)?, CompareOp::Lt)?, &g.try_neg()?, g)?,
                UnaryOp::Relu => Array::try_where(&x.try_compare(&c(0.0)?, CompareOp::Gt)?, g, &c(0.0)?)?,
                UnaryOp::Sqrt => g.try_binary(&c(0.5)?, BinaryOp::Mul)?.try_binary(node, BinaryOp::Div)?,
                UnaryOp::Rsqrt => {
                    // d x^-1/2 = -1/2 y^3
                    let y3 = node.try_binary(node, BinaryOp::Mul)?.try_binary(node, BinaryOp::Mul)?;
                    g.try_binary(&c(-0.5)?, BinaryOp::Mul)?.try_binary(&y3, BinaryOp::Mul)?
                }
            };
            vec![Some(gx)]
        }
        Prim::Copy => vec![Some(g.clone())],
        Prim::Cast => vec![Some(g.try_astype(inputs[0].dtype())?)],
        Prim::View => {
            let x = &inputs[0];
            let gx = match node.view_kind().ok_or_else(|| Error::Internal("view node without a kind".into()))? {
                ViewKind::Transpose(perm) => {
                    let mut inv = vec![0; perm.len()];
                    for (i, &p) in perm.iter().enumerate() {
                        inv[p] = i;
                    }
                    g.try_transpose(&inv)?
                }
                ViewKind::Broadcast => g.try_sum_to_shape(x.shape())?,
                ViewKind::Reshape => g.try_reshape(x.shape())?,
                ViewKind::Slice { axis, start } => Array::try_write_slice(&zeros(x.shape(), dt, dev)?, g, *axis as isize, *start)?,
                ViewKind::Device => g.on(x.device()),
            };
            vec![Some(gx)]
        }
        Prim::Compare(_) | Prim::Dequantize { .. } | Prim::GgufDequantize(_) | Prim::Random { .. } | Prim::Argsort | Prim::InvertPermutation | Prim::QsaSelect(_) => vec![None; inputs.len()],
        Prim::GatedDeltaRule => crate::linear::grad::vjp(inputs, g)?,
        Prim::GatedDeltaRuleVjp => return Err(Error::Unsupported("second-order gradient of the gated delta rule".into())),
        Prim::Mamba2Scan => return Err(Error::Unsupported("gradient of the Mamba2 scan (inference only)".into())),
        Prim::FlashAttention { .. } => return Err(Error::Unsupported("gradient of flash attention (v1: train with the default attention)".into())),
        Prim::SegMatmul | Prim::GatherSegMatmul => {
            return Err(Error::Unsupported("autodiff is not defined for split-K matmul (train with MatmulImpl::Exact)".into()));
        }
        Prim::GdnPreT1 { .. }
        | Prim::GdnPostNormT1 { .. }
        | Prim::GdnConvShiftBatch { .. }
        | Prim::GdnPreBatch1 { .. }
        | Prim::GdnGdrBatch1 => {
            return Err(Error::Unsupported("autodiff through fused GDN decode is not supported".into()));
        }
        Prim::HcReduce { .. } | Prim::HcCombine { .. } => {
            return Err(Error::Unsupported("autodiff through fused HC kernels is not supported".into()));
        }
        Prim::FastMatmul
        | Prim::FastGgufMatmul(_)
        | Prim::FastGgufAct { .. }
        | Prim::FastGatherMatmul
        | Prim::FastGatherGgufMatmul(_)
        | Prim::FastGatherGgufAct { .. }
        | Prim::FastGatherGgufSwiGluOai { .. }
        | Prim::FastGatherGgufMatmulBias(_)
        | Prim::FastFlashAttention { .. }
        | Prim::FastFlashDecodeBatch { .. }
        | Prim::FastQsaAttention { .. }
        | Prim::FastRelSinkAttention { .. }
        | Prim::FastShortConv { .. }
        | Prim::FastNormAddNorm { .. }
        | Prim::FastFlashDecodeGated { .. }
        | Prim::FastMlaAttention { .. }
        | Prim::FastMhcPreMix
        | Prim::FastMhcSinkhornPost { .. }
        | Prim::FastKda => {
            return Err(Error::Unsupported("autodiff requires ExecMode::Exact (T2)".into()));
        }
        Prim::Cumsum | Prim::MlaAttention { .. } => {
            return Err(Error::Unsupported(format!("gradient of {prim:?} is not implemented")));
        }
        Prim::GatherLast => {
            // each slot's gradient placed at its index, then summed over the slots with the
            // fixed tree (duplicates accumulate; out-of-range indices place nothing)
            let (x, idx) = (&inputs[0], &inputs[1]);
            let (n, m) = (x.shape()[x.ndim() - 1], idx.shape()[idx.ndim() - 1]);
            let placed = Array::try_scatter_along_last(&g.try_reshape(&[g.size()])?, &idx.try_reshape(&[idx.size()])?, n)?;
            let gx = placed.try_reshape(&[&idx.shape()[..idx.ndim() - 1], &[m, n]].concat())?.try_sum_axes(&[-2], false)?;
            vec![Some(gx), None]
        }
        Prim::GatherMatmul if node.dtype() != inputs[0].dtype() => {
            return Err(Error::Unsupported("gradient of mixed-output gather_matmul_f32 (--f32-residual is inference only)".into()));
        }
        Prim::MoeCombine => {
            let (w, y) = (&inputs[0], &inputs[1]);
            let (t, k, d) = (y.shape()[0], y.shape()[1], y.shape()[2]);
            let g3 = g.try_reshape(&[t, 1, d])?;
            let dw = g3.try_matmul(&y.try_transpose(&[0, 2, 1])?)?.try_reshape(&[t, k])?;
            let dy = w.try_reshape(&[t, k, 1])?.try_matmul(&g3)?;
            vec![Some(dw), Some(dy)]
        }
        Prim::TopK { .. }
        | Prim::RouteTopK { .. }
        | Prim::RouteWeights { .. }
        | Prim::GatherMatmul
        | Prim::GatherMatmulDw { .. }
        | Prim::GatherQMatmul { .. }
        | Prim::GatherQMatmulT { .. }
        | Prim::GatherQSwiGlu { .. }
        | Prim::GatherGgufMatmul(_)
        | Prim::GatherGgufMatmulT(_)
        | Prim::GatherGgufSwiGlu(_)
        | Prim::GatherGgufGeglu(_) => {
            let need_x = inputs.first().is_some_and(|a| active.contains(&a.ptr_id()));
            let need_w = inputs.get(2).is_some_and(|a| active.contains(&a.ptr_id()));
            crate::moe::vjp(prim, inputs, g, need_x, need_w)?
        }
        Prim::KvQuantize(_)
        | Prim::KvDequantize(_)
        | Prim::KvAttention { .. }
        | Prim::KvSoftmaxDots { .. }
        | Prim::KvPvFix { .. }
        | Prim::QsaAttention { .. } => {
            return Err(Error::Unsupported(format!("gradient of {prim:?}: the KV cache is inference only")));
        }
        Prim::Where => {
            let z = c(0.0)?;
            let (cond, a, b) = (&inputs[0], &inputs[1], &inputs[2]);
            vec![None, Some(sum_to(Array::try_where(cond, g, &z)?, a)?), Some(sum_to(Array::try_where(cond, &z, g)?, b)?)]
        }
        Prim::Reduce(op) => {
            let x = &inputs[0]; // row-major, reduced over its last axis
            let mut kept = node.shape().to_vec();
            kept.push(1);
            let gb = g.try_reshape(&kept)?.try_broadcast_to(x.shape())?;
            match op {
                ReduceOp::Sum => vec![Some(gb)],
                ReduceOp::Mean => {
                    // divide in f32: n need not be representable in a 16-bit dtype
                    let n = x.shape().last().copied().unwrap_or(1) as f32;
                    let g32 = gb.try_astype(Dtype::F32)?.try_binary(&constant(n, Dtype::F32, dev)?, BinaryOp::Div)?;
                    vec![Some(g32.try_astype(dt)?)]
                }
                ReduceOp::Max => {
                    // every position equal to the max receives the gradient (flushed compare)
                    let m = node.try_reshape(&kept)?.try_broadcast_to(x.shape())?;
                    vec![Some(Array::try_where(&x.try_compare(&m, CompareOp::Eq)?, &gb, &c(0.0)?)?)]
                }
                ReduceOp::Argmax => vec![None],
            }
        }
        Prim::Softmax => {
            // y * (g - sum(g * y))
            let gy = g.try_binary(node, BinaryOp::Mul)?;
            let s = gy.try_sum_axes(&[-1], true)?;
            vec![Some(node.try_binary(&g.try_binary(&s, BinaryOp::Sub)?, BinaryOp::Mul)?)]
        }
        Prim::RmsNorm { eps_bits } => rms_norm_vjp(&inputs[0], &inputs[1], f32::from_bits(eps_bits), g)?,
        Prim::LayerNorm { eps_bits } => layer_norm_vjp(&inputs[0], &inputs[1], &inputs[2], f32::from_bits(eps_bits), g)?,
        Prim::Matmul if node.dtype() != inputs[0].dtype() => {
            return Err(Error::Unsupported("gradient of mixed-output matmul_f32 (--f32-residual is inference only)".into()));
        }
        Prim::Matmul => {
            let (a, b) = (&inputs[0], &inputs[1]);
            let swap = |x: &Array| -> Result<Array> {
                let n = x.ndim();
                let mut p: Vec<usize> = (0..n).collect();
                p.swap(n - 2, n - 1);
                x.try_transpose(&p)
            };
            vec![Some(sum_to(g.try_matmul(&swap(b)?)?, a)?), Some(sum_to(swap(a)?.try_matmul(g)?, b)?)]
        }
        Prim::QMatmul { group, bits } => {
            // y = x @ W^T with W = dequantize(...): dx = g @ W read directly from packed weights
            // (docs/FP_CONTRACT_QMATMUL_T.md); the quantised weights are frozen
            let dx = g.try_quantized_matmul_t(&inputs[1], &inputs[2], &inputs[3], group as usize, bits)?;
            vec![Some(sum_to(dx, &inputs[0])?), None, None, None]
        }
        Prim::QMatmulT { group, bits } => {
            let w = Array::try_dequantize(&inputs[1], &inputs[2], &inputs[3], group as usize, bits)?;
            vec![Some(sum_to(g.try_matmul(&w.try_t()?)?, &inputs[0])?), None, None, None]
        }
        Prim::GgufMatmul(fmt) => {
            // y = x @ W^T with W = gguf_dequantize(planes, x dtype): dx = g @ W read directly from packed planes
            let dx = g.try_gguf_matmul_t(fmt, &inputs[1], &inputs[2])?;
            vec![Some(sum_to(dx, &inputs[0])?), None, None]
        }
        Prim::GgufMatmulT(fmt) => {
            let (qs, meta) = (&inputs[1], &inputs[2]);
            let shape = vec![qs.shape()[0], fmt.k_of_qs_row(qs.shape()[1]).ok_or_else(|| Error::InvalidArgument(format!("{fmt:?}: qs rows of {} words", qs.shape()[1])))?];
            let w = Array::op(Prim::GgufDequantize(fmt), inputs[0].dtype(), shape, qs.device(), vec![qs.clone(), meta.clone()])?;
            vec![Some(sum_to(g.try_matmul(&w.try_t()?)?, &inputs[0])?), None, None]
        }
        Prim::Concat { axis } => {
            let mut start = 0;
            let mut v = vec![];
            for x in inputs {
                let len = x.shape()[axis];
                v.push(Some(g.try_slice(axis as isize, start, start + len)?));
                start += len;
            }
            v
        }
        Prim::WriteSlice { axis, at } => {
            let src = &inputs[1];
            let len = src.shape()[axis];
            vec![Some(Array::try_write_slice(g, &zeros(src.shape(), dt, dev)?, axis as isize, at)?), Some(g.try_slice(axis as isize, at, at + len)?)]
        }
        Prim::TakeRows => {
            let (table, idx) = (&inputs[0], &inputs[1]);
            vec![Some(Array::try_scatter_add_rows(&zeros(table.shape(), dt, dev)?, idx, g)?), None]
        }
        Prim::TakeAlongLast => {
            let (x, idx) = (&inputs[0], &inputs[1]);
            let v = x.shape()[x.ndim() - 1];
            vec![Some(Array::try_scatter_along_last(g, idx, v)?), None]
        }
        Prim::ScatterAlongLast { v } => {
            // out-of-range indices placed nothing: their gradient is 0, not the NaN a gather gives
            let idx = &inputs[1];
            let ones = constant(1.0, dt, dev)?.try_broadcast_to(&[idx.size().max(1), v])?.try_slice(0, 0, idx.size())?;
            let hit = ones.try_reshape(&[idx.shape(), &[v]].concat())?.try_take_along_last(idx)?;
            let mask = hit.try_compare(&hit, CompareOp::Eq)?; // NaN (out of range) != itself
            vec![Some(Array::try_where(&mask, &g.try_take_along_last(idx)?, &c(0.0)?)?), None]
        }
        Prim::ScatterAddRows => {
            let (base, idx, src) = (&inputs[0], &inputs[1], &inputs[2]);
            // out-of-range indices were skipped: their gradient is 0, not the NaN a gather gives
            let ones = constant(1.0, dt, dev)?.try_broadcast_to(&[base.shape()[0], 1])?;
            let hit = ones.try_take_rows(idx)?; // [.., 1]: 1, or NaN where out of range
            let mask = hit.try_compare(&hit, CompareOp::Eq)?;
            let gsrc = Array::try_where(&mask, &g.try_take_rows(idx)?, &c(0.0)?)?;
            vec![Some(g.clone()), None, Some(gsrc.try_reshape(src.shape())?)]
        }
        Prim::Rope { traditional } => {
            // the transpose of a rotation is the rotation by -angle: rope(g, cos, -sin)
            vec![Some(g.try_rope(&inputs[1], &inputs[2].try_neg()?, traditional)?), None, None]
        }
        Prim::Attention { .. } if inputs[1].dtype() != inputs[0].dtype() => {
            return Err(Error::Unsupported("gradient of attention over a 16-bit KV store (an f32 model's default cache, docs/FP_CONTRACT_KV_DTYPE.md): train with hidden_states (no cache) or a cache with store_dtype Some(F32)".into()));
        }
        Prim::Attention { scale_bits, mask } => {
            let scale = f32::from_bits(scale_bits);
            let (_, gs) = vjp(|p| Ok(vec![unfused_attention(&p[0], &p[1], &p[2], scale, mask)?]), &inputs[..3], std::slice::from_ref(g))?;
            gs.into_iter().map(Some).collect()
        }
        Prim::RelSinkAttention { .. } if inputs[1].dtype() != inputs[0].dtype() => {
            return Err(Error::Unsupported("gradient of relative-sink attention over a 16-bit KV store (an f32 model's default cache, docs/FP_CONTRACT_KV_DTYPE.md): train with hidden_states (no cache) or a cache with store_dtype Some(F32)".into()));
        }
        Prim::RelSinkAttention { tk, offset, window, extent } => {
            let (_, gs) = vjp(
                |p| Ok(vec![crate::inkling2::unfused_rel_sink_attention(&p[0], &p[1], &p[2], &p[3], tk as usize, offset, window, extent)?]),
                &inputs[..4],
                std::slice::from_ref(g),
            )?;
            gs.into_iter().map(Some).collect()
        }
        Prim::SwiGlu => swiglu_vjp(&inputs[0], &inputs[1], g)?,
    })
}

/// y = (x * r) * w with r = rsqrt(mean(x^2) + eps) per row (last axis); computed in f32.
fn rms_norm_vjp(x: &Array, w: &Array, eps: f32, g: &Array) -> Result<Vec<Option<Array>>> {
    let f = Dtype::F32;
    let (x32, w32, g32) = (x.try_astype(f)?, w.try_astype(f)?, g.try_astype(f)?);
    let dev = x.device();
    let r = x32.try_binary(&x32, BinaryOp::Mul)?.try_mean_axes(&[-1], true)?.try_binary(&constant(eps, f, dev)?, BinaryOp::Add)?.try_rsqrt()?;
    let gw_ = g32.try_binary(&w32, BinaryOp::Mul)?; // g * w
    // dx = r * (g w) - x * r^3 * mean(g w x)
    let m = gw_.try_binary(&x32, BinaryOp::Mul)?.try_mean_axes(&[-1], true)?;
    let r3 = r.try_binary(&r, BinaryOp::Mul)?.try_binary(&r, BinaryOp::Mul)?;
    let gx = r.try_binary(&gw_, BinaryOp::Mul)?.try_binary(&x32.try_binary(&r3, BinaryOp::Mul)?.try_binary(&m, BinaryOp::Mul)?, BinaryOp::Sub)?;
    // dw = sum over rows of g * x * r
    let gw = g32.try_binary(&x32.try_binary(&r, BinaryOp::Mul)?, BinaryOp::Mul)?.try_sum_to_shape(w.shape())?;
    Ok(vec![Some(gx.try_astype(x.dtype())?), Some(gw.try_astype(w.dtype())?)])
}

/// y = xhat * w + b, xhat = (x - mean) * rsqrt(var + eps); computed in f32.
fn layer_norm_vjp(x: &Array, w: &Array, b: &Array, eps: f32, g: &Array) -> Result<Vec<Option<Array>>> {
    let f = Dtype::F32;
    let (x32, w32, g32) = (x.try_astype(f)?, w.try_astype(f)?, g.try_astype(f)?);
    let dev = x.device();
    let mu = x32.try_mean_axes(&[-1], true)?;
    let xc = x32.try_binary(&mu, BinaryOp::Sub)?;
    let var = xc.try_binary(&xc, BinaryOp::Mul)?.try_mean_axes(&[-1], true)?;
    let r = var.try_binary(&constant(eps, f, dev)?, BinaryOp::Add)?.try_rsqrt()?;
    let xhat = xc.try_binary(&r, BinaryOp::Mul)?;
    let gxh = g32.try_binary(&w32, BinaryOp::Mul)?;
    let t = gxh
        .try_binary(&gxh.try_mean_axes(&[-1], true)?, BinaryOp::Sub)?
        .try_binary(&xhat.try_binary(&gxh.try_binary(&xhat, BinaryOp::Mul)?.try_mean_axes(&[-1], true)?, BinaryOp::Mul)?, BinaryOp::Sub)?;
    let gx = r.try_binary(&t, BinaryOp::Mul)?;
    let gw = g32.try_binary(&xhat, BinaryOp::Mul)?.try_sum_to_shape(w.shape())?;
    let gb = g32.try_sum_to_shape(b.shape())?;
    Ok(vec![Some(gx.try_astype(x.dtype())?), Some(gw.try_astype(w.dtype())?), Some(gb.try_astype(b.dtype())?)])
}

/// The graph that defines fused attention (docs/FP_CONTRACT.md): softmax((q @ k^T) * scale +
/// mask) @ v with grouped-query broadcasting; bit-identical to `Array::attention`.
pub(crate) fn unfused_attention(q: &Array, k: &Array, v: &Array, scale: f32, mask: AttnMask) -> Result<Array> {
    let (b, h, tq, d) = (q.shape()[0], q.shape()[1], q.shape()[2], q.shape()[3]);
    let (hkv, tk) = (k.shape()[1], k.shape()[2]);
    let gq = h / hkv;
    let (dt, dev) = (q.dtype(), q.device());
    let q5 = q.try_reshape(&[b, hkv, gq, tq, d])?;
    let k5 = k.try_reshape(&[b, hkv, 1, tk, d])?;
    let v5 = v.try_reshape(&[b, hkv, 1, tk, d])?;
    let mut s = q5.try_matmul(&k5.try_transpose(&[0, 1, 2, 4, 3])?)?.try_binary(&constant(scale, dt, dev)?, BinaryOp::Mul)?;
    if !matches!(mask, AttnMask::None) {
        let m: Vec<f32> = (0..tq * tk).map(|e| if mask.visible(e / tk, e % tk).unwrap_or(false) { 0.0 } else { f32::NEG_INFINITY }).collect();
        s = s.try_binary(&Array::from_slice(&m, &[tq, tk], dev)?.try_astype(dt)?, BinaryOp::Add)?;
    }
    s.try_softmax(-1)?.try_matmul(&v5)?.try_reshape(&[b, h, tq, d])
}

/// SwiGLU's derivative in f32, rounded once to each input's dtype (docs/FP_CONTRACT.md,
/// autodiff): with `x = f32(gate)`, `e = exp(x * -1)`, `d = 1 + e`, `s = 1 / d`:
/// `d up = g * (x / d)` and `d gate = ((g * f32(up)) * s) * (1 + x * (1 - s))`. Finite for
/// every finite x: when e overflows, s = +0 and x / d = -0, where differentiating the
/// defining graph multiplies 0 by e = inf.
fn swiglu_vjp(gate: &Array, up: &Array, g: &Array) -> Result<Vec<Option<Array>>> {
    let f = Dtype::F32;
    let dev = gate.device();
    let (x, u, gy) = (gate.try_astype(f)?, up.try_astype(f)?, g.try_astype(f)?);
    let one = constant(1.0, f, dev)?;
    let e = x.try_binary(&constant(-1.0, f, dev)?, BinaryOp::Mul)?.try_exp()?;
    let d = one.try_binary(&e, BinaryOp::Add)?;
    let s = one.try_binary(&d, BinaryOp::Div)?;
    let du = gy.try_binary(&x.try_binary(&d, BinaryOp::Div)?, BinaryOp::Mul)?;
    let ds = one.try_binary(&x.try_binary(&one.try_binary(&s, BinaryOp::Sub)?, BinaryOp::Mul)?, BinaryOp::Add)?;
    let dx = gy.try_binary(&u, BinaryOp::Mul)?.try_binary(&s, BinaryOp::Mul)?.try_binary(&ds, BinaryOp::Mul)?;
    Ok(vec![Some(dx.try_astype(gate.dtype())?), Some(du.try_astype(up.dtype())?)])
}

