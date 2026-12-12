//! Lazy arrays: ops build a graph; `eval` materialises it on the GPU or CPU stream.
//!
//! Devices are explicit: constructors take a [`Device`], ops run on the device of their
//! inputs (which must agree), and [`Array::on`] moves a value to another stream without
//! copying (unified memory). There is no hidden default-device state.

use crate::alloc::Storage;
use crate::layout::*;
use kernels::metal::{Error, HostMem, Result};
pub use reference::attention::Mask as AttnMask;
pub use reference::dtype::Dtype;
use reference::elementwise::{BinaryOp, CompareOp, UnaryOp};
use std::sync::atomic::{AtomicIsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

/// Where a node's primitive runs. Both streams read/write the same unified-memory buffers.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Device {
    /// Metal kernels.
    Gpu,
    /// `reference` crate: the spec, executed directly. Bit-identical to `Gpu` by contract.
    Cpu,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum Prim {
    Binary(BinaryOp),
    Unary(UnaryOp),
    /// Materialise a strided input as a contiguous array (bit copy).
    Copy,
    /// Convert the input to the node's dtype (exact widen, RNE narrow).
    Cast,
    /// Reduce the last axis of a row-major input (fixed reduction tree).
    Reduce(ReduceOp),
    /// Softmax over the last axis of a row-major input.
    Softmax,
    /// RMSNorm over the last axis; inputs [x, weight].
    RmsNorm { eps_bits: u32 },
    /// LayerNorm over the last axis; inputs [x, weight, bias].
    LayerNorm { eps_bits: u32 },
    /// Comparison of two float inputs (broadcast) -> u32 0/1.
    Compare(CompareOp),
    /// Selection; inputs [cond u32, a, b] (broadcast); bit move.
    Where,
    /// Gather along the last axis; inputs [x [rows, v] row-major, idx u32 [rows] row-major].
    TakeAlongLast,
    /// Row scatter-add; inputs [base [v, d], idx u32 [n], src [n, d]], all row-major.
    ScatterAddRows,
    /// VJP placement of take_along_last; inputs [g [rows], idx u32 [rows]] -> [rows, v].
    ScatterAlongLast { v: usize },
    /// Fused SwiGLU; inputs [gate, up], same shape and dtype, row-major.
    SwiGlu,
    /// `dest` with `src` written at `at` along `axis`; inputs [dest, src]. May reuse dest's
    /// buffer in place when nothing else can observe it (see `Array::write_slice`).
    WriteSlice { axis: usize, at: usize },
    /// Concatenate inputs along `axis` (bit copies into one contiguous output).
    Concat { axis: usize },
    /// Row gather; inputs [table [V, D] row-major, indices (u32, row-major)].
    TakeRows,
    /// Rotary embedding; inputs [x row-major [.., T, D], cos [T, dims/2] f32, sin [T, dims/2] f32].
    Rope { traditional: bool },
    /// Fused attention; inputs [q [B,H,Tq,D], k [B,Hkv,Tk,D], v [B,Hkv,Tk,D]], row-major.
    Attention { scale_bits: u32, mask: reference::attention::Mask },
    /// Opt-in flash attention (`crate::flash`); inputs as `Attention`.
    FlashAttention { scale_bits: u32, mask: reference::attention::Mask },
    /// Dequantise; inputs [wq U32 [N, K*bits/32], scales [N, K/G], biases [N, K/G]] -> [N, K].
    Dequantize { group: u32, bits: u32 },
    /// x [.., M, K] @ W.T (quantised matmul family); inputs [x view, wq, scales, biases].
    QMatmul { group: u32, bits: u32 },
    /// GGUF dequantise; inputs [qs U32 [N, K/per_word], meta [N, ..]] -> [N, K] (node dtype).
    GgufDequantize(reference::gguf::GgufFormat),
    /// x [.., M, K] @ W.T (quantised matmul family); inputs [x view, qs, meta].
    GgufMatmul(reference::gguf::GgufFormat),
    /// Batched matmul; inputs are views [batch.., M, K] and [batch.., K, N] whose batch dims
    /// collapse to one stride. Output [batch.., M, N].
    Matmul,
    /// Philox-4x32-10 words (U32) or uniforms in (0, 1) (F32); no inputs.
    Random { key: [u32; 2], uniform: bool },
    /// Stable ascending argsort of the last axis of a row-major float input -> U32.
    Argsort,
    /// Inverse of a row-wise permutation -> U32. Its input is always an `Argsort` node
    /// (built only by `try_argsort_ranks`), so it is a permutation and the scatter is exact.
    InvertPermutation,
    /// Gather along the last axis; inputs [x [.., n], idx U32 [.., m]], both row-major.
    GatherLast,
    /// Sequential prefix sum over the last axis of a row-major input.
    Cumsum,
    /// Mixture of experts: the k largest of each row's last axis (selection order, ties to
    /// the lower index), as U32 indices in ascending order; input row-major float.
    TopK { k: u32 },
    /// MoE routing, fused (`moe::route`): `top_k(softmax(f32(l)), k)`; input logits [T, E].
    RouteTopK { k: u32 },
    /// MoE routing, fused: the combine weights; inputs [logits, idx (a `RouteTopK` node)].
    RouteWeights { norm: bool },
    /// Mixture of experts: x [T, s, K] (strided view) @ W[idx]^T; inputs [x, idx U32 [T, s],
    /// w [E, N, K] (strided view)] -> [T, s, N].
    GatherMatmul,
    /// As `GatherMatmul` over MLX-quantised experts; inputs [x, idx, wq [E, N, K*bits/32],
    /// scales [E, N, K/G], biases [E, N, K/G]].
    GatherQMatmul { group: u32, bits: u32 },
    /// As `GatherMatmul` over GGUF experts; inputs [x, idx, qs [E, N, K/per_word], meta [E, N, ..]].
    GatherGgufMatmul(reference::gguf::GgufFormat),
    /// `swiglu(GatherGgufMatmul(gate), GatherGgufMatmul(up))`, decode rows only (`moe`);
    /// inputs [x, idx, gate qs, gate meta, up qs, up meta].
    GatherGgufSwiGlu(reference::gguf::GgufFormat),
    /// Gated delta rule (`crate::linear`); inputs [q, k, v, alpha, beta, state] (f32,
    /// row-major) -> f32 [state | y]. Never updates its state input in place.
    GatedDeltaRule,
    /// Its VJP over one chunk (`crate::linear::grad`); inputs [q, k, v, alpha, beta, state, dy, dS] -> f32
    /// [Kc | Qc | dv | dbeta | dalpha | dS0] (docs/FP_CONTRACT_LINEAR_ATTENTION_GRAD.md).
    GatedDeltaRuleVjp,
    /// KV cache (docs/FP_CONTRACT.md "KV cache modes"): quantise rows; input x [.., D]
    /// row-major -> U32 [.., row words].
    KvQuantize(reference::kvcache::Quant),
    /// KV cache: the dense rows [B, Hkv, N, D] (node dtype) of a quantised store view
    /// [B, Hkv, N, row words] (rows contiguous, heads evenly spaced).
    KvDequantize(reference::kvcache::Quant),
    /// KV cache attention, exact or `flash`; inputs [q [B,H,Tq,D], k, v stores], each a
    /// row-major [B, Hkv, rows, D] (dtype) or [.., row words] (U32, quantised).
    KvAttention { scale_bits: u32, offset: u32, layout: reference::kvcache::Layout, quant: Option<reference::kvcache::Quant>, flash: bool },
    /// KV cache, multi-row calls: the probabilities [B, Hkv, G·Tq, nu] from rounded dot
    /// products (input, same shape) over a gathered key range: key position j at column j
    /// (j < sinks) or j - shift; +0 at invisible columns.
    KvSoftmaxDots { scale_bits: u32, offset: u32, layout: reference::kvcache::Layout, shift: u32, tq: u32 },
    /// KV cache, multi-row calls: inputs [o (a matmul P x V) [B, Hkv, G·Tq, D], P, values
    /// [B, Hkv, nu, D]]: o, with every zero or NaN element recomputed as the chain over the
    /// visible columns only.
    KvPvFix { offset: u32, layout: reference::kvcache::Layout, shift: u32, tq: u32 },
    /// Same storage as the single input, different shape/strides/offset/device.
    View,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum ReduceOp {
    Sum,
    Mean,
    Max,
    Argmax,
}

pub(crate) enum State {
    Pending { prim: Prim, inputs: Vec<Array> },
    Ready(Arc<Storage>),
}

/// Graph node. Everything except `state` is immutable after construction; `state` moves
/// once from `Pending` to `Ready` when the node is evaluated.
pub(crate) struct Node {
    dtype: Dtype,
    shape: Vec<usize>,
    strides: Vec<isize>,
    offset: usize,
    device: Device,
    state: Mutex<State>,
    /// For `Prim::View` nodes: which view op made it (what autodiff needs to invert it).
    view_kind: Option<ViewKind>,
}

/// The view op behind a `Prim::View` node.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ViewKind {
    Transpose(Vec<usize>),
    Broadcast,
    Reshape,
    Slice { axis: usize, start: usize },
    Device,
}

impl Node {
    /// State transitions are single assignments, so a poisoned lock (a panic elsewhere
    /// while held) still guards a consistent value: recover it instead of propagating.
    pub(crate) fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }
}

static LIVE_NODES: AtomicIsize = AtomicIsize::new(0);

/// Number of graph nodes alive (leak checks).
pub fn live_nodes() -> isize {
    LIVE_NODES.load(Ordering::Relaxed)
}

impl Drop for Node {
    fn drop(&mut self) {
        LIVE_NODES.fetch_sub(1, Ordering::Relaxed);
        // Drop long input chains iteratively to avoid deep recursion.
        let take = |n: &mut Node| match std::mem::replace(
            n.state.get_mut().unwrap_or_else(|e| e.into_inner()),
            State::Pending { prim: Prim::View, inputs: vec![] },
        ) {
            State::Pending { inputs, .. } => inputs,
            State::Ready(_) => vec![],
        };
        let mut stack = take(self);
        while let Some(a) = stack.pop() {
            if let Ok(mut node) = Arc::try_unwrap(a.0) {
                stack.extend(take(&mut node));
            }
        }
    }
}

/// A lazily evaluated n-dimensional array of f32, f16 or bf16. Every op computes in f32
/// ("widen, compute, round"; see docs/FP_CONTRACT.md) and stores in the array's dtype.
#[derive(Clone)]
pub struct Array(pub(crate) Arc<Node>);

impl std::fmt::Debug for Array {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Array({:?}, {:?}, {:?})", self.dtype(), self.shape(), self.device())
    }
}

pub(crate) fn invalid(msg: String) -> Error {
    Error::InvalidArgument(msg)
}

/// Operator sugar (`&a + &b`, `.sum(-1)`, ...) cannot return `Result`; on invalid input it
/// panics with the error from the corresponding `try_*` method, like std's operators do.
pub(crate) fn or_panic<T>(r: Result<T>) -> T {
    r.unwrap_or_else(|e| panic!("{e}"))
}

impl Array {
    fn new(dtype: Dtype, shape: Vec<usize>, strides: Vec<isize>, offset: usize, device: Device, state: State) -> Result<Array> {
        if shape.len() > kernels::MAX_DIMS {
            return Err(invalid(format!("rank {} exceeds the maximum of {}", shape.len(), kernels::MAX_DIMS)));
        }
        validate_shape(&shape)?;
        // every view op yields strides >= 0 (broadcast: 0); kernels and `extent` rely on it
        if strides.len() != shape.len() || strides.iter().any(|&st| st < 0) {
            return Err(Error::Internal(format!("strides {strides:?} for shape {shape:?}: negative or mismatched")));
        }
        LIVE_NODES.fetch_add(1, Ordering::Relaxed);
        Ok(Array(Arc::new(Node { dtype, shape, strides, offset, device, state: Mutex::new(state), view_kind: None })))
    }

    /// Contiguous pending result of `prim` with `dtype`, on `device`.
    pub(crate) fn op(prim: Prim, dtype: Dtype, shape: Vec<usize>, device: Device, inputs: Vec<Array>) -> Result<Array> {
        // an op allocates its output: reject a size no buffer can hold now, not at eval
        crate::alloc::check_buffer_bytes(crate::alloc::bucket(validate_shape(&shape)?.saturating_mul(dtype.size())))?;
        let strides = row_major_strides(&shape);
        Array::new(dtype, shape, strides, 0, device, State::Pending { prim, inputs })
    }

    /// The single constructor for every view (transpose, broadcast, reshape, slice, `on`).
    /// Central rule: a view with zero elements keeps the source offset, so no view can ever
    /// point past its storage (empty arrays get minimal storage).
    fn view(&self, shape: Vec<usize>, strides: Vec<isize>, offset: usize, device: Device, kind: ViewKind) -> Result<Array> {
        let offset = if shape.contains(&0) { self.offset() } else { offset };
        let a = Array::new(self.dtype(), shape, strides, offset, device, State::Pending { prim: Prim::View, inputs: vec![self.clone()] })?;
        // fresh node: no other reference exists yet
        let mut a = a;
        if let Some(n) = Arc::get_mut(&mut a.0) {
            n.view_kind = Some(kind);
        }
        Ok(a)
    }

    /// The primitive and inputs of a not-yet-evaluated node (autodiff walks these).
    pub(crate) fn pending(&self) -> Option<(Prim, Vec<Array>)> {
        match &*self.0.state() {
            State::Pending { prim, inputs } => Some((*prim, inputs.clone())),
            State::Ready(_) => None,
        }
    }

    /// Handles to this node (fusion uses it to see holders the graph does not account for).
    pub(crate) fn ref_count(&self) -> usize {
        Arc::strong_count(&self.0)
    }

    pub(crate) fn view_kind(&self) -> Option<&ViewKind> {
        self.0.view_kind.as_ref()
    }

    // ---- construction -----------------------------------------------------------------

    /// Copy f32 `data` into a new row-major f32 array of `shape` on `device`.
    pub fn from_slice(data: &[f32], shape: &[usize], device: Device) -> Result<Array> {
        if data.len() != validate_shape(shape)? {
            return Err(invalid(format!("data length {} != element count of {shape:?}", data.len())));
        }
        let mut s = Storage::alloc(data.len() * 4)?;
        s.write(0, data)?;
        Array::new(Dtype::F32, shape.to_vec(), row_major_strides(shape), 0, device, State::Ready(Arc::new(s)))
    }

    /// Copy raw 16-bit element bits into a new row-major f16 or bf16 array.
    pub fn from_bits16(data: &[u16], shape: &[usize], dtype: Dtype, device: Device) -> Result<Array> {
        if dtype.size() != 2 {
            return Err(invalid(format!("from_bits16 needs a 16-bit dtype, got {dtype:?}")));
        }
        if data.len() != validate_shape(shape)? {
            return Err(invalid(format!("data length {} != element count of {shape:?}", data.len())));
        }
        let mut s = Storage::alloc(data.len() * 2)?;
        s.write(0, data)?;
        Array::new(dtype, shape.to_vec(), row_major_strides(shape), 0, device, State::Ready(Arc::new(s)))
    }

    /// Copy u32 `data` (indices) into a new row-major `U32` array.
    pub fn from_indices(data: &[u32], shape: &[usize], device: Device) -> Result<Array> {
        if data.len() != validate_shape(shape)? {
            return Err(invalid(format!("data length {} != element count of {shape:?}", data.len())));
        }
        let mut s = Storage::alloc(data.len() * 4)?;
        s.write(0, data)?;
        Array::new(Dtype::U32, shape.to_vec(), row_major_strides(shape), 0, device, State::Ready(Arc::new(s)))
    }

    /// Zero-copy array over page-aligned host memory (row-major f32).
    pub fn from_host_mem(mem: HostMem, shape: &[usize], device: Device) -> Result<Array> {
        if mem.len() / 4 < validate_shape(shape)? {
            return Err(invalid(format!("host memory ({} bytes) too small for {shape:?}", mem.len())));
        }
        let s = Storage::from_host_mem(mem)?;
        Array::new(Dtype::F32, shape.to_vec(), row_major_strides(shape), 0, device, State::Ready(Arc::new(s)))
    }

    /// Row-major array of `dtype` over shared `storage`, starting at element `offset`
    /// (several arrays may share one storage, e.g. every tensor of a mapped file).
    pub(crate) fn from_storage(storage: Arc<Storage>, dtype: Dtype, shape: &[usize], offset: usize, device: Device) -> Result<Array> {
        let n = validate_shape(shape)?;
        let cap = storage.buffer().len() / dtype.size();
        if offset.checked_add(n).is_none_or(|end| end > cap) {
            return Err(Error::Internal(format!("tensor [{offset}, +{n}) beyond storage of {cap} elements")));
        }
        Array::new(dtype, shape.to_vec(), row_major_strides(shape), offset, device, State::Ready(storage))
    }

    /// 0-d array.
    pub fn scalar(x: f32, device: Device) -> Result<Array> {
        Array::from_slice(&[x], &[], device)
    }

    // ---- metadata -----------------------------------------------------------------------

    pub fn shape(&self) -> &[usize] {
        &self.0.shape
    }
    pub fn strides(&self) -> &[isize] {
        &self.0.strides
    }
    pub fn offset(&self) -> usize {
        self.0.offset
    }
    pub fn ndim(&self) -> usize {
        self.0.shape.len()
    }
    pub fn size(&self) -> usize {
        numel(&self.0.shape)
    }
    pub fn dtype(&self) -> Dtype {
        self.0.dtype
    }
    pub fn device(&self) -> Device {
        self.0.device
    }
    pub fn is_row_major(&self) -> bool {
        is_row_major(&self.0.shape, &self.0.strides)
    }
    pub fn is_evaluated(&self) -> bool {
        matches!(*self.0.state(), State::Ready(_))
    }

    // ---- device ---------------------------------------------------------------------------

    /// The same values, with subsequent ops on `device` (no copy: unified memory).
    pub fn on(&self, device: Device) -> Array {
        if device == self.device() {
            return self.clone();
        }
        // Same shape/strides as an existing node: cannot fail validation.
        or_panic(self.view(self.shape().to_vec(), self.strides().to_vec(), self.offset(), device, ViewKind::Device))
    }

    // ---- views ----------------------------------------------------------------------------

    /// Permute axes (no data movement).
    pub fn try_transpose(&self, perm: &[usize]) -> Result<Array> {
        let n = self.ndim();
        let mut seen = vec![false; n];
        if perm.len() != n || !perm.iter().all(|&p| p < n && !std::mem::replace(&mut seen[p], true)) {
            return Err(invalid(format!("invalid permutation {perm:?} for rank {n}")));
        }
        let shape = perm.iter().map(|&p| self.0.shape[p]).collect();
        let strides = perm.iter().map(|&p| self.0.strides[p]).collect();
        self.view(shape, strides, self.0.offset, self.device(), ViewKind::Transpose(perm.to_vec()))
    }

    /// # Panics
    /// If `perm` is not a permutation of `0..ndim` (see [`Array::try_transpose`]).
    pub fn transpose(&self, perm: &[usize]) -> Array {
        or_panic(self.try_transpose(perm))
    }

    /// Reverse all axes.
    pub fn t(&self) -> Array {
        let perm: Vec<usize> = (0..self.ndim()).rev().collect();
        self.transpose(&perm)
    }

    pub fn try_broadcast_to(&self, shape: &[usize]) -> Result<Array> {
        let strides = broadcast_strides(&self.0.shape, &self.0.strides, shape)?;
        self.view(shape.to_vec(), strides, self.0.offset, self.device(), ViewKind::Broadcast)
    }

    /// # Panics
    /// If `self` cannot broadcast to `shape`.
    pub fn broadcast_to(&self, shape: &[usize]) -> Array {
        or_panic(self.try_broadcast_to(shape))
    }

    /// Reshape (a view when row-major, otherwise copies first).
    pub fn try_reshape(&self, shape: &[usize]) -> Result<Array> {
        if validate_shape(shape)? != self.size() {
            return Err(invalid(format!("cannot reshape {:?} to {shape:?}", self.shape())));
        }
        let src = self.try_contiguous()?;
        src.view(shape.to_vec(), row_major_strides(shape), src.0.offset, src.device(), ViewKind::Reshape)
    }

    /// # Panics
    /// If the element counts differ.
    pub fn reshape(&self, shape: &[usize]) -> Array {
        or_panic(self.try_reshape(shape))
    }

    /// View of `start..stop` along `axis` (no copy). Negative `axis` counts from the end.
    pub fn try_slice(&self, axis: isize, start: usize, stop: usize) -> Result<Array> {
        let n = self.ndim() as isize;
        let ax = if axis < 0 { axis + n } else { axis };
        if !(0..n).contains(&ax) {
            return Err(invalid(format!("axis {axis} out of range for rank {n}")));
        }
        let ax = ax as usize;
        if start > stop || stop > self.shape()[ax] {
            return Err(invalid(format!("slice {start}..{stop} out of range for axis of length {}", self.shape()[ax])));
        }
        let mut shape = self.shape().to_vec();
        shape[ax] = stop - start;
        // `view` applies the zero-element offset rule
        let offset = (self.offset() as isize + start as isize * self.strides()[ax]) as usize;
        self.view(shape, self.strides().to_vec(), offset, self.device(), ViewKind::Slice { axis: ax, start })
    }

    /// # Panics
    /// If `axis` or the range is out of bounds.
    pub fn slice(&self, axis: isize, start: usize, stop: usize) -> Array {
        or_panic(self.try_slice(axis, start, stop))
    }

    /// Concatenate along `axis`. All inputs share dtype, device and every other dim.
    pub fn try_concatenate(arrays: &[&Array], axis: isize) -> Result<Array> {
        let first = arrays.first().ok_or_else(|| invalid("concatenate of no arrays".into()))?;
        let n = first.ndim() as isize;
        let ax = if axis < 0 { axis + n } else { axis };
        if !(0..n).contains(&ax) {
            return Err(invalid(format!("axis {axis} out of range for rank {n}")));
        }
        let ax = ax as usize;
        let mut shape = first.shape().to_vec();
        shape[ax] = 0;
        for a in arrays {
            let same_other_dims = a.ndim() == first.ndim() && (0..a.ndim()).all(|d| d == ax || a.shape()[d] == first.shape()[d]);
            if !same_other_dims || a.dtype() != first.dtype() || a.device() != first.device() {
                return Err(invalid(format!(
                    "concatenate: {:?} {:?} on {:?} does not match {:?} {:?} on {:?} outside axis {ax}",
                    a.shape(),
                    a.dtype(),
                    a.device(),
                    first.shape(),
                    first.dtype(),
                    first.device()
                )));
            }
            shape[ax] += a.shape()[ax];
        }
        let inputs = arrays.iter().map(|a| (*a).clone()).collect();
        Array::op(Prim::Concat { axis: ax }, first.dtype(), shape, first.device(), inputs)
    }

    /// # Panics
    /// As [`Array::try_concatenate`].
    pub fn concatenate(arrays: &[&Array], axis: isize) -> Array {
        or_panic(Array::try_concatenate(arrays, axis))
    }

    /// Embedding-style row gather: `self` is a [V, D] table, `indices` a u32 array of any
    /// shape; the result has shape `indices.shape + [D]`. An index >= V yields a row of the
    /// dtype's canonical NaN (kernels never read out of bounds).
    pub fn try_take_rows(&self, indices: &Array) -> Result<Array> {
        if self.ndim() != 2 {
            return Err(invalid(format!("take_rows needs a [V, D] table, got {:?}", self.shape())));
        }
        if indices.dtype() != Dtype::U32 || indices.device() != self.device() {
            return Err(invalid(format!("take_rows indices must be U32 on {:?}", self.device())));
        }
        let mut shape = indices.shape().to_vec();
        shape.push(self.shape()[1]);
        Array::op(Prim::TakeRows, self.dtype(), shape, self.device(), vec![self.try_contiguous()?, indices.try_contiguous()?])
    }

    /// # Panics
    /// As [`Array::try_take_rows`].
    pub fn take_rows(&self, indices: &Array) -> Array {
        or_panic(self.try_take_rows(indices))
    }

    /// Row-major version of this array (no-op if already row-major).
    pub fn try_contiguous(&self) -> Result<Array> {
        if self.is_row_major() {
            return Ok(self.clone());
        }
        Array::op(Prim::Copy, self.dtype(), self.shape().to_vec(), self.device(), vec![self.clone()])
    }

    /// # Panics
    /// As [`Array::try_contiguous`] (an output larger than the device's largest buffer).
    pub fn contiguous(&self) -> Array {
        or_panic(self.try_contiguous())
    }

    /// Convert to `dtype` (exact widening; round-to-nearest-even narrowing; canonical NaN).
    /// # Panics
    /// On integer dtypes (only `argmax` produces them; read them with `to_bits`).
    pub fn astype(&self, dtype: Dtype) -> Array {
        or_panic(self.try_astype(dtype))
    }

    /// As [`Array::astype`], returning `Err` instead of panicking.
    pub fn try_astype(&self, dtype: Dtype) -> Result<Array> {
        if dtype == self.dtype() {
            return Ok(self.clone());
        }
        self.require_float("astype")?;
        if !dtype.is_float() {
            return Err(Error::Unsupported(format!("astype to {dtype:?}")));
        }
        Array::op(Prim::Cast, dtype, self.shape().to_vec(), self.device(), vec![self.clone()])
    }

    // ---- compute ops ------------------------------------------------------------------------

    pub fn try_binary(&self, other: &Array, op: BinaryOp) -> Result<Array> {
        if self.device() != other.device() {
            return Err(invalid(format!(
                "{op:?} inputs are on {:?} and {:?}; move one with .on(device)",
                self.device(),
                other.device()
            )));
        }
        self.require_float(&format!("{op:?}"))?;
        if self.dtype() != other.dtype() {
            return Err(invalid(format!(
                "{op:?} inputs are {:?} and {:?}; convert one with .astype(dtype)",
                self.dtype(),
                other.dtype()
            )));
        }
        let shape = broadcast_shapes(self.shape(), other.shape())?;
        Array::op(Prim::Binary(op), self.dtype(), shape, self.device(), vec![self.clone(), other.clone()])
    }

    /// # Panics
    /// If the shapes do not broadcast, or the inputs differ in device or dtype.
    pub fn binary(&self, other: &Array, op: BinaryOp) -> Array {
        or_panic(self.try_binary(other, op))
    }

    fn unary_op(&self, op: UnaryOp) -> Result<Array> {
        self.require_float(&format!("{op:?}"))?;
        Array::op(Prim::Unary(op), self.dtype(), self.shape().to_vec(), self.device(), vec![self.clone()])
    }

    /// `-x` by sign-bit flip (exact; docs/FP_CONTRACT.md "Sign, selection and comparison ops").
    pub fn try_neg(&self) -> Result<Array> {
        self.unary_op(UnaryOp::Neg)
    }
    /// `|x|` by sign-bit clear (exact).
    pub fn try_abs(&self) -> Result<Array> {
        self.unary_op(UnaryOp::Abs)
    }
    /// Owned natural log (docs/FP_CONTRACT.md; <= 1 ulp, exact bits on both streams).
    pub fn try_log(&self) -> Result<Array> {
        self.unary_op(UnaryOp::Log)
    }
    /// Square root (hardware, correctly rounded under the FTZ model; measured).
    pub fn try_sqrt(&self) -> Result<Array> {
        self.unary_op(UnaryOp::Sqrt)
    }
    /// Reciprocal square root (hardware, correctly rounded under the FTZ model; measured).
    pub fn try_rsqrt(&self) -> Result<Array> {
        self.unary_op(UnaryOp::Rsqrt)
    }

    /// The max-shift used by `logsumexp` / `log_softmax`: the max over `axis` (kept), with
    /// infinite maxima replaced by 0, so `logsumexp` never computes inf - inf (all -inf rows
    /// give -inf, rows with +inf give +inf). `log_softmax` of an all -inf row is still NaN
    /// (docs/FP_CONTRACT.md).
    fn lse_shift(&self, axis: isize) -> Result<Array> {
        let m = self.try_max_axes(&[axis], true)?;
        let dev = self.device();
        let inf = Array::scalar(f32::INFINITY, dev)?.try_astype(self.dtype())?;
        let zero = Array::scalar(0.0, dev)?.try_astype(self.dtype())?;
        Array::try_where(&m.try_abs()?.try_compare(&inf, CompareOp::Eq)?, &zero, &m)
    }

    /// `log(sum(exp(x)))` over `axis` (removed), computed as the graph
    /// `m + log(sum(exp(x - m)))` with `m` the max-shift (docs/FP_CONTRACT.md).
    pub fn try_logsumexp(&self, axis: isize) -> Result<Array> {
        let m = self.lse_shift(axis)?;
        let s = self.try_binary(&m, BinaryOp::Sub)?.try_exp()?.try_sum_axes(&[axis], true)?;
        let out = m.try_binary(&s.try_log()?, BinaryOp::Add)?;
        let ax = if axis < 0 { (axis + self.ndim() as isize) as usize } else { axis as usize };
        let shape: Vec<usize> = self.shape().iter().enumerate().filter(|&(d, _)| d != ax).map(|(_, &v)| v).collect();
        out.try_reshape(&shape)
    }

    /// `x - logsumexp(x)` over `axis`, as the graph `(x - m) - log(sum(exp(x - m)))`.
    pub fn try_log_softmax(&self, axis: isize) -> Result<Array> {
        let m = self.lse_shift(axis)?;
        let y = self.try_binary(&m, BinaryOp::Sub)?;
        let l = y.try_exp()?.try_sum_axes(&[axis], true)?.try_log()?;
        y.try_binary(&l, BinaryOp::Sub)
    }

    /// `maximum(x, +0)` (flushed selection; NaN propagates).
    pub fn try_relu(&self) -> Result<Array> {
        self.unary_op(UnaryOp::Relu)
    }
    /// Elementwise maximum (flushed selection; NaN wins; +0 beats -0).
    pub fn try_maximum(&self, other: &Array) -> Result<Array> {
        self.try_binary(other, BinaryOp::Maximum)
    }
    /// Elementwise minimum (flushed selection; NaN wins; -0 beats +0).
    pub fn try_minimum(&self, other: &Array) -> Result<Array> {
        self.try_binary(other, BinaryOp::Minimum)
    }
    /// `minimum(maximum(x, lo), hi)`.
    pub fn try_clamp(&self, lo: &Array, hi: &Array) -> Result<Array> {
        self.try_maximum(lo)?.try_minimum(hi)
    }

    /// Comparison of bit-flushed operands (IEEE: -0 == +0, NaN unordered), broadcast, as a
    /// `u32` 0/1 mask.
    pub fn try_compare(&self, other: &Array, op: CompareOp) -> Result<Array> {
        self.require_float(&format!("{op:?}"))?;
        if self.dtype() != other.dtype() || self.device() != other.device() {
            return Err(invalid(format!("{op:?}: inputs {:?} on {:?} and {:?} on {:?}", self.dtype(), self.device(), other.dtype(), other.device())));
        }
        let shape = broadcast_shapes(self.shape(), other.shape())?;
        Array::op(Prim::Compare(op), Dtype::U32, shape, self.device(), vec![self.clone(), other.clone()])
    }

    /// `cond ? a : b` per element (cond `u32`, non-zero = true), all three broadcast; a bit
    /// move of the chosen value. `a` and `b` share a dtype.
    pub fn try_where(cond: &Array, a: &Array, b: &Array) -> Result<Array> {
        if cond.dtype() != Dtype::U32 || a.dtype() != b.dtype() || cond.device() != a.device() || a.device() != b.device() {
            return Err(invalid(format!(
                "where needs a u32 condition and two values of one dtype on one device: {:?} on {:?}, {:?} on {:?}, {:?} on {:?}",
                cond.dtype(),
                cond.device(),
                a.dtype(),
                a.device(),
                b.dtype(),
                b.device()
            )));
        }
        let shape = broadcast_shapes(&broadcast_shapes(cond.shape(), a.shape())?, b.shape())?;
        Array::op(Prim::Where, a.dtype(), shape, a.device(), vec![cond.clone(), a.clone(), b.clone()])
    }

    /// `x[..., idx[...]]`: for each position of `idx` (the shape of `x` without its last
    /// axis), the element of that row at `idx`. A bit move; an index past the last axis
    /// gives the dtype's canonical NaN (u32: 0).
    pub fn try_take_along_last(&self, idx: &Array) -> Result<Array> {
        let nd = self.ndim();
        if nd == 0 || idx.dtype() != Dtype::U32 || idx.device() != self.device() || idx.shape() != &self.shape()[..nd - 1] {
            return Err(invalid(format!(
                "take_along_last needs u32 indices shaped like x without its last axis: x {:?}, idx {:?} {:?}",
                self.shape(),
                idx.shape(),
                idx.dtype()
            )));
        }
        Array::op(Prim::TakeAlongLast, self.dtype(), idx.shape().to_vec(), self.device(), vec![self.try_contiguous()?, idx.try_contiguous()?])
    }

    /// The VJP placement of [`Array::try_take_along_last`]: an array shaped like `idx` plus
    /// a last axis of length `v`, zero except `out[..., idx[...]] = g[...]`.
    pub fn try_scatter_along_last(g: &Array, idx: &Array, v: usize) -> Result<Array> {
        if idx.dtype() != Dtype::U32 || g.shape() != idx.shape() || g.device() != idx.device() {
            return Err(invalid(format!("scatter_along_last: g {:?}, idx {:?} {:?}", g.shape(), idx.shape(), idx.dtype())));
        }
        let mut shape = idx.shape().to_vec();
        shape.push(v);
        Array::op(Prim::ScatterAlongLast { v }, g.dtype(), shape, g.device(), vec![g.try_contiguous()?, idx.try_contiguous()?])
    }

    /// `base` with `src` rows added into the rows named by `idx` (the VJP of `take_rows`):
    /// `base` [V, D], `idx` u32 (N indices, any shape), `src` [idx shape.., D]. Each touched
    /// row is `base` plus its contributions in index order, accumulated in f32 and rounded
    /// once; indices >= V are skipped (docs/FP_CONTRACT.md).
    pub fn try_scatter_add_rows(base: &Array, idx: &Array, src: &Array) -> Result<Array> {
        base.require_float("scatter_add_rows")?;
        let ok = base.ndim() == 2
            && idx.dtype() == Dtype::U32
            && src.dtype() == base.dtype()
            && src.ndim() == idx.ndim() + 1
            && src.shape()[..idx.ndim()] == *idx.shape()
            && src.shape()[idx.ndim()] == base.shape()[1]
            && idx.device() == base.device()
            && src.device() == base.device();
        if !ok {
            return Err(invalid(format!(
                "scatter_add_rows: base {:?} {:?}, idx {:?} {:?}, src {:?} {:?}",
                base.shape(),
                base.dtype(),
                idx.shape(),
                idx.dtype(),
                src.shape(),
                src.dtype()
            )));
        }
        let n = idx.size();
        let (idx, src) = (idx.try_reshape(&[n])?, src.try_reshape(&[n, base.shape()[1]])?);
        Array::op(Prim::ScatterAddRows, base.dtype(), base.shape().to_vec(), base.device(), vec![base.try_contiguous()?, idx, src])
    }

    /// Mean negative log-likelihood: `-mean(take_along_last(log_softmax(logits), targets))`
    /// over all positions; `logits` [.., V], `targets` u32 [..]. A scalar (0-d).
    pub fn try_cross_entropy(logits: &Array, targets: &Array) -> Result<Array> {
        let picked = logits.try_log_softmax(-1)?.try_take_along_last(targets)?;
        let axes: Vec<isize> = (0..picked.ndim() as isize).collect();
        picked.try_mean_axes(&axes, false)?.try_neg()
    }

    /// Sum over several axes at once (one flattened row per output, in row-major order of
    /// the original axes; one fixed tree). `keepdims` keeps reduced axes as size 1.
    pub fn try_sum_axes(&self, axes: &[isize], keepdims: bool) -> Result<Array> {
        self.reduce_axes(axes, keepdims, ReduceOp::Sum)
    }
    /// Mean over several axes (as `try_sum_axes`, divided once by the element count).
    pub fn try_mean_axes(&self, axes: &[isize], keepdims: bool) -> Result<Array> {
        self.reduce_axes(axes, keepdims, ReduceOp::Mean)
    }
    /// Max over several axes (as `try_sum_axes`, flushed selection). An empty axis list is
    /// the identity (no reduction, so no flush).
    pub fn try_max_axes(&self, axes: &[isize], keepdims: bool) -> Result<Array> {
        self.reduce_axes(axes, keepdims, ReduceOp::Max)
    }

    fn reduce_axes(&self, axes: &[isize], keepdims: bool, op: ReduceOp) -> Result<Array> {
        self.require_float(&format!("{op:?}"))?;
        if axes.is_empty() {
            return Ok(self.clone()); // reducing over no axes is the identity
        }
        let n = self.ndim() as isize;
        let mut red: Vec<usize> = vec![];
        for &a in axes {
            let ax = if a < 0 { a + n } else { a };
            if !(0..n).contains(&ax) || red.contains(&(ax as usize)) {
                return Err(invalid(format!("axes {axes:?} invalid for rank {n}")));
            }
            red.push(ax as usize);
        }
        red.sort_unstable();
        let kept: Vec<usize> = (0..self.ndim()).filter(|d| !red.contains(d)).collect();
        // kept axes first, then the reduced axes in their original order: one flat row
        let perm: Vec<usize> = kept.iter().chain(red.iter()).copied().collect();
        let mut shape: Vec<usize> = kept.iter().map(|&d| self.shape()[d]).collect();
        let row: usize = red.iter().map(|&d| self.shape()[d]).product();
        shape.push(row);
        let flat = self.try_transpose(&perm)?.try_reshape(&shape)?;
        let r = Array::op(Prim::Reduce(op), self.dtype(), shape[..shape.len() - 1].to_vec(), self.device(), vec![flat.try_contiguous()?])?;
        if keepdims {
            let full: Vec<usize> = (0..self.ndim()).map(|d| if red.contains(&d) { 1 } else { self.shape()[d] }).collect();
            r.try_reshape(&full)
        } else {
            Ok(r)
        }
    }

    /// Sum of this array down to `shape`, the shape it was broadcast from (the VJP of
    /// broadcasting): every broadcast axis (leading extra axes, and axes where `shape` has
    /// 1) is summed at once with `try_sum_axes`.
    pub fn try_sum_to_shape(&self, shape: &[usize]) -> Result<Array> {
        if broadcast_shapes(shape, self.shape())? != self.shape() {
            return Err(invalid(format!("{:?} is not a broadcast of {shape:?}", self.shape())));
        }
        let extra = self.ndim() - shape.len();
        let axes: Vec<isize> = (0..self.ndim()).filter(|&d| d < extra || (shape[d - extra] == 1 && self.shape()[d] != 1)).map(|d| d as isize).collect();
        if axes.is_empty() {
            return self.try_reshape(shape);
        }
        self.try_sum_axes(&axes, true)?.try_reshape(shape)
    }

    /// Elementwise owned `exp` (docs/FP_CONTRACT.md).
    pub fn try_exp(&self) -> Result<Array> {
        self.require_float("exp")?;
        Array::op(Prim::Unary(UnaryOp::Exp), self.dtype(), self.shape().to_vec(), self.device(), vec![self.clone()])
    }

    /// # Panics
    /// As [`Array::try_exp`] (integer dtype, or an output larger than the largest buffer).
    pub fn exp(&self) -> Array {
        or_panic(self.try_exp())
    }

    pub(crate) fn require_float(&self, what: &str) -> Result<()> {
        if self.dtype().is_float() {
            Ok(())
        } else {
            Err(Error::Unsupported(format!("{what} on a {:?} array", self.dtype())))
        }
    }

    /// Normalise `axis` and return (axis, view with that axis moved last and made row-major).
    fn axis_last(&self, axis: isize) -> Result<(usize, Array)> {
        let n = self.ndim() as isize;
        let ax = if axis < 0 { axis + n } else { axis };
        if !(0..n).contains(&ax) {
            return Err(invalid(format!("axis {axis} out of range for rank {n}")));
        }
        let ax = ax as usize;
        let moved = if ax + 1 == self.ndim() {
            self.clone()
        } else {
            let mut perm: Vec<usize> = (0..self.ndim()).filter(|&d| d != ax).collect();
            perm.push(ax);
            self.try_transpose(&perm)?
        };
        Ok((ax, moved.try_contiguous()?))
    }

    fn try_reduce(&self, axis: isize, op: ReduceOp) -> Result<Array> {
        self.require_float(&format!("{op:?}"))?;
        let (_, src) = self.axis_last(axis)?;
        let len = src.shape()[src.ndim() - 1];
        if op == ReduceOp::Argmax && len == 0 {
            return Err(invalid("argmax over an empty axis".into()));
        }
        let out_shape = src.shape()[..src.ndim() - 1].to_vec();
        let dtype = if op == ReduceOp::Argmax { Dtype::U32 } else { src.dtype() };
        Array::op(Prim::Reduce(op), dtype, out_shape, src.device(), vec![src])
    }

    /// Sum over `axis` (negative counts from the end) with the fixed reduction tree.
    pub fn try_sum(&self, axis: isize) -> Result<Array> {
        self.try_reduce(axis, ReduceOp::Sum)
    }

    /// Mean over `axis`: fixed-tree sum, then one division by n (rounded once).
    pub fn try_mean(&self, axis: isize) -> Result<Array> {
        self.try_reduce(axis, ReduceOp::Mean)
    }

    /// Max over `axis`. NaN propagates; +0 beats -0; subnormals compare as zero (FTZ).
    pub fn try_max(&self, axis: isize) -> Result<Array> {
        self.try_reduce(axis, ReduceOp::Max)
    }

    /// Index (u32) of the first maximum along `axis` (the first NaN, if any).
    pub fn try_argmax(&self, axis: isize) -> Result<Array> {
        self.try_reduce(axis, ReduceOp::Argmax)
    }

    /// # Panics
    /// If `axis` is out of range (including any axis of a 0-d array) or the dtype is not float.
    pub fn sum(&self, axis: isize) -> Array {
        or_panic(self.try_sum(axis))
    }

    /// # Panics
    /// As [`Array::sum`].
    pub fn mean(&self, axis: isize) -> Array {
        or_panic(self.try_mean(axis))
    }

    /// # Panics
    /// As [`Array::sum`].
    pub fn max(&self, axis: isize) -> Array {
        or_panic(self.try_max(axis))
    }

    /// # Panics
    /// As [`Array::sum`], or if the axis is empty.
    pub fn argmax(&self, axis: isize) -> Array {
        or_panic(self.try_argmax(axis))
    }

    // ---- sorting, gathers, prefix sums (docs/FP_CONTRACT.md "Sampling") ------------------

    /// Philox words (`uniform == false`, U32) or uniforms in (0, 1) (F32) of `shape`.
    pub(crate) fn random(key: [u32; 2], uniform: bool, shape: &[usize], device: Device) -> Result<Array> {
        let dtype = if uniform { Dtype::F32 } else { Dtype::U32 };
        Array::op(Prim::Random { key, uniform }, dtype, shape.to_vec(), device, vec![])
    }

    /// Apply a last-axis op `f` along `axis`: move the axis last (row-major), apply, and
    /// move it back (a transpose view).
    fn along_axis(&self, axis: isize, f: impl FnOnce(&Array) -> Result<Array>) -> Result<Array> {
        let (ax, src) = self.axis_last(axis)?;
        let y = f(&src)?;
        let nd = self.ndim();
        if ax + 1 == nd {
            return Ok(y);
        }
        // y's axes are [others.., ax]; put ax back at its place
        let mut inv: Vec<usize> = (0..nd - 1).collect();
        inv.insert(ax, nd - 1);
        y.try_transpose(&inv)
    }

    /// Row length and sort padding for a sort of `src`'s last axis: the GPU sorts rows of
    /// npow2 64-bit keys, so npow2 <= 2^30 and rows * npow2 < 2^32.
    fn check_sortable(src: &Array) -> Result<()> {
        src.require_float("argsort")?;
        let row = src.shape().last().copied().unwrap_or(1);
        let rows = src.size().checked_div(row).unwrap_or(0);
        let npow2 = row.max(1).next_power_of_two();
        if npow2 > 1 << 30 || rows.checked_mul(npow2).is_none_or(|t| t > u32::MAX as usize) {
            return Err(Error::Unsupported(format!("argsort of {:?}: rows too long or too many to sort", src.shape())));
        }
        Ok(())
    }

    /// Indices (U32) that sort `axis` ascending, stably: subnormals compare as zero,
    /// -0 == +0, NaN after +inf; ties go to the lower index. Descending: `x.neg().argsort()`.
    pub fn try_argsort(&self, axis: isize) -> Result<Array> {
        if self.ndim() == 0 {
            return Err(invalid("argsort of a 0-d array".into()));
        }
        self.along_axis(axis, |src| {
            Array::check_sortable(src)?;
            Array::op(Prim::Argsort, Dtype::U32, src.shape().to_vec(), src.device(), vec![src.clone()])
        })
    }

    /// `(order, ranks)` along the last axis: `order = argsort(-1)` and its inverse
    /// permutation, `ranks[.., order[.., j]] = j` (the position of each element in the order).
    pub fn try_argsort_ranks(&self) -> Result<(Array, Array)> {
        let order = self.try_argsort(-1)?;
        let ranks = Array::op(Prim::InvertPermutation, Dtype::U32, order.shape().to_vec(), order.device(), vec![order.clone()])?;
        Ok((order, ranks))
    }

    /// The values of `axis` in [`Array::try_argsort`] order (a bit move).
    pub fn try_sort(&self, axis: isize) -> Result<Array> {
        if self.ndim() == 0 {
            return Err(invalid("sort of a 0-d array".into()));
        }
        self.along_axis(axis, |src| src.try_gather_last(&src.try_argsort(-1)?))
    }

    /// `out[.., j] = x[.., idx[.., j]]` along the last axis: `idx` is U32 with x's leading
    /// dims and any last dim m. A bit move; an index past the axis gives the canonical NaN.
    pub fn try_gather_last(&self, idx: &Array) -> Result<Array> {
        let nd = self.ndim();
        if nd == 0 || idx.dtype() != Dtype::U32 || idx.device() != self.device() || idx.ndim() != nd || idx.shape()[..nd - 1] != self.shape()[..nd - 1] {
            return Err(invalid(format!(
                "gather_last needs u32 indices with x's leading dims on its device: x {:?}, idx {:?} {:?}",
                self.shape(),
                idx.shape(),
                idx.dtype()
            )));
        }
        Array::op(Prim::GatherLast, self.dtype(), idx.shape().to_vec(), self.device(), vec![self.try_contiguous()?, idx.try_contiguous()?])
    }

    /// Inclusive prefix sum along `axis`, accumulated sequentially in f32 from +0 (one
    /// rounding per add); each output is stored once in the dtype.
    pub fn try_cumsum(&self, axis: isize) -> Result<Array> {
        self.require_float("cumsum")?;
        if self.ndim() == 0 {
            return Err(invalid("cumsum of a 0-d array".into()));
        }
        self.along_axis(axis, |src| Array::op(Prim::Cumsum, src.dtype(), src.shape().to_vec(), src.device(), vec![src.clone()]))
    }

    /// # Panics
    /// As [`Array::try_argsort`].
    pub fn argsort(&self, axis: isize) -> Array {
        or_panic(self.try_argsort(axis))
    }

    /// # Panics
    /// As [`Array::try_sort`].
    pub fn sort(&self, axis: isize) -> Array {
        or_panic(self.try_sort(axis))
    }

    /// # Panics
    /// As [`Array::try_cumsum`].
    pub fn cumsum(&self, axis: isize) -> Array {
        or_panic(self.try_cumsum(axis))
    }

    /// `dest` with `src` written at index `at` along `axis` (the rest of dest unchanged):
    /// pure bit movement. Arrays stay immutable: if at evaluation time `dest` is evaluated,
    /// row-major, unshared (no other array, view or pending op refers to it or its buffer)
    /// and on the GPU, the result takes over dest's buffer and only `src` is written (no
    /// copy of dest). Otherwise dest is copied first. This is how a preallocated KV cache
    /// grows by one token per step without copying the cache.
    pub fn try_write_slice(dest: &Array, src: &Array, axis: isize, at: usize) -> Result<Array> {
        let n = dest.ndim() as isize;
        let ax = if axis < 0 { axis + n } else { axis };
        if !(0..n).contains(&ax) {
            return Err(invalid(format!("axis {axis} out of range for rank {n}")));
        }
        let ax = ax as usize;
        let fits = src.ndim() == dest.ndim()
            && (0..dest.ndim()).all(|d| d == ax || src.shape()[d] == dest.shape()[d])
            && at.checked_add(src.shape()[ax]).is_some_and(|end| end <= dest.shape()[ax]);
        if !fits || src.dtype() != dest.dtype() || src.device() != dest.device() {
            return Err(invalid(format!(
                "write_slice: {:?} {:?} at {at} along axis {ax} does not fit {:?} {:?}",
                src.shape(),
                src.dtype(),
                dest.shape(),
                dest.dtype()
            )));
        }
        Array::op(Prim::WriteSlice { axis: ax, at }, dest.dtype(), dest.shape().to_vec(), dest.device(), vec![dest.clone(), src.clone()])
    }

    /// # Panics
    /// As [`Array::try_write_slice`].
    pub fn write_slice(dest: &Array, src: &Array, axis: isize, at: usize) -> Array {
        or_panic(Array::try_write_slice(dest, src, axis, at))
    }

    /// Whether this array could donate its buffer to an op consuming it now: evaluated,
    /// row-major from offset 0, and referenced only by `holders` handles (the consuming
    /// op's input list plus the evaluator's copy) with a buffer nobody else shares.
    pub(crate) fn donatable(&self, holders: usize, storage_holders: usize) -> bool {
        self.offset() == 0
            && self.is_row_major()
            && Arc::strong_count(&self.0) == holders
            && matches!(&*self.0.state(), State::Ready(st) if Arc::strong_count(st) == storage_holders)
    }

    /// SwiGLU, `astype(silu(gate as f32) * (up as f32), dtype)` with
    /// `silu(x) = x / (1 + exp(-x))`: one kernel, bit-identical to that graph of separate ops
    /// (see `reference::elementwise::swiglu_f32`).
    pub fn try_swiglu(gate: &Array, up: &Array) -> Result<Array> {
        gate.require_float("swiglu")?;
        if up.shape() != gate.shape() || up.dtype() != gate.dtype() || up.device() != gate.device() {
            return Err(invalid(format!(
                "swiglu needs gate and up of one shape, dtype and device: {:?} {:?} vs {:?} {:?}",
                gate.shape(),
                gate.dtype(),
                up.shape(),
                up.dtype()
            )));
        }
        Array::op(Prim::SwiGlu, gate.dtype(), gate.shape().to_vec(), gate.device(), vec![gate.try_contiguous()?, up.try_contiguous()?])
    }

    /// # Panics
    /// As [`Array::try_swiglu`].
    pub fn swiglu(gate: &Array, up: &Array) -> Array {
        or_panic(Array::try_swiglu(gate, up))
    }

    /// Softmax along `axis` (max-subtracted; fixed-tree max and sum; one rounding per element).
    pub fn try_softmax(&self, axis: isize) -> Result<Array> {
        self.require_float("softmax")?;
        let (ax, src) = self.axis_last(axis)?;
        let y = Array::op(Prim::Softmax, src.dtype(), src.shape().to_vec(), src.device(), vec![src])?;
        if ax + 1 == self.ndim() {
            return Ok(y);
        }
        // move the last axis back to position `ax`
        let mut perm: Vec<usize> = (0..self.ndim() - 1).collect();
        perm.insert(ax, self.ndim() - 1);
        y.try_transpose(&perm)
    }

    /// # Panics
    /// As [`Array::sum`].
    pub fn softmax(&self, axis: isize) -> Array {
        or_panic(self.try_softmax(axis))
    }

    fn check_param(&self, p: &Array, what: &str) -> Result<Array> {
        let n = self.shape().last().copied().unwrap_or(0);
        if p.shape() != [n] || p.dtype() != self.dtype() || p.device() != self.device() {
            return Err(invalid(format!(
                "{what} must be [{n}] {:?} on {:?}, got {:?} {:?} on {:?}",
                self.dtype(),
                self.device(),
                p.shape(),
                p.dtype(),
                p.device()
            )));
        }
        p.try_contiguous()
    }

    /// RMSNorm over the last axis: `(x * rsqrt(mean(x^2) + eps)) * weight`.
    pub fn try_rms_norm(&self, weight: &Array, eps: f32) -> Result<Array> {
        self.require_float("rms_norm")?;
        if self.ndim() == 0 {
            return Err(invalid("rms_norm of a 0-d array".into()));
        }
        let w = self.check_param(weight, "rms_norm weight")?;
        let x = self.try_contiguous()?;
        Array::op(Prim::RmsNorm { eps_bits: eps.to_bits() }, x.dtype(), x.shape().to_vec(), x.device(), vec![x, w])
    }

    /// LayerNorm over the last axis (two-pass variance): `((x - mu) * rsqrt(var + eps)) * w + b`.
    pub fn try_layer_norm(&self, weight: &Array, bias: &Array, eps: f32) -> Result<Array> {
        self.require_float("layer_norm")?;
        if self.ndim() == 0 {
            return Err(invalid("layer_norm of a 0-d array".into()));
        }
        let w = self.check_param(weight, "layer_norm weight")?;
        let b = self.check_param(bias, "layer_norm bias")?;
        let x = self.try_contiguous()?;
        Array::op(Prim::LayerNorm { eps_bits: eps.to_bits() }, x.dtype(), x.shape().to_vec(), x.device(), vec![x, w, b])
    }

    /// # Panics
    /// If `weight` is not `[last_dim]` with the same dtype and device, or `self` is 0-d.
    pub fn rms_norm(&self, weight: &Array, eps: f32) -> Array {
        or_panic(self.try_rms_norm(weight, eps))
    }

    /// # Panics
    /// As [`Array::rms_norm`], for both `weight` and `bias`.
    pub fn layer_norm(&self, weight: &Array, bias: &Array, eps: f32) -> Array {
        or_panic(self.try_layer_norm(weight, bias, eps))
    }

    /// Matrix product `[..., M, K] @ [..., K, N] -> [..., M, N]` (batch dims broadcast).
    /// Each output is one FMA chain in k order (T2); transposed/strided operands are used in
    /// place (e.g. `x.matmul(&w.t())` does not copy `w`).
    pub fn try_matmul(&self, other: &Array) -> Result<Array> {
        self.require_float("matmul")?;
        if self.dtype() != other.dtype() || self.device() != other.device() {
            return Err(invalid(format!(
                "matmul inputs are {:?} on {:?} and {:?} on {:?}",
                self.dtype(),
                self.device(),
                other.dtype(),
                other.device()
            )));
        }
        let (an, bn) = (self.ndim(), other.ndim());
        if an < 2 || bn < 2 {
            return Err(invalid(format!("matmul needs rank >= 2 operands, got {:?} and {:?}", self.shape(), other.shape())));
        }
        let (m, k) = (self.shape()[an - 2], self.shape()[an - 1]);
        let (k2, n) = (other.shape()[bn - 2], other.shape()[bn - 1]);
        if k != k2 {
            return Err(invalid(format!("matmul inner dims differ: {:?} @ {:?}", self.shape(), other.shape())));
        }
        if bn == 2 && an > 2 && self.is_row_major() {
            // A batch-shared 2-D weight: one [rows, K] @ [K, N] matmul over the flattened rows
            // of a row-major activation. Forward bits are unchanged (each output is the same
            // K-order FMA chain); the weight's gradient becomes one chain over all rows instead
            // of per-batch matmuls + a batch reduce (docs/FP_CONTRACT.md, autodiff).
            let rows = self.size() / k.max(1);
            let out_shape = [&self.shape()[..an - 1], &[n]].concat();
            return self.try_reshape(&[rows, k])?.try_matmul(other)?.try_reshape(&out_shape);
        }
        let batch = broadcast_shapes(&self.shape()[..an - 2], &other.shape()[..bn - 2])?;
        let operand = |x: &Array, r: usize, c: usize| -> Result<Array> {
            let v = x.try_broadcast_to(&[batch.clone(), vec![r, c]].concat())?;
            let nb = batch.len();
            if collapse_batch(&v.shape()[..nb], &v.strides()[..nb]).is_some() { Ok(v) } else { Ok(v.try_contiguous()?) }
        };
        let (a, b) = (operand(self, m, k)?, operand(other, k, n)?);
        let out_shape = [batch.clone(), vec![m, n]].concat();
        Array::op(Prim::Matmul, self.dtype(), out_shape, self.device(), vec![a, b])
    }

    /// # Panics
    /// On rank < 2, mismatched inner dims, non-broadcastable batches, or dtype/device mismatch.
    pub fn matmul(&self, other: &Array) -> Array {
        or_panic(self.try_matmul(other))
    }

    /// Rotary position embedding over the last two axes `[..., T, D]`, using f32 `cos`/`sin`
    /// tables of shape `[T, dims/2]` (see [`crate::rope_tables`]). The first `dims` features
    /// are rotated in pairs, `(i, i + dims/2)` or, if `traditional`, `(2i, 2i+1)`; the rest
    /// pass through. Computes in f32, stores in `self`'s dtype.
    pub fn try_rope(&self, cos: &Array, sin: &Array, traditional: bool) -> Result<Array> {
        self.require_float("rope")?;
        let nd = self.ndim();
        if nd < 2 {
            return Err(invalid(format!("rope needs [..., T, D], got {:?}", self.shape())));
        }
        let (t, d) = (self.shape()[nd - 2], self.shape()[nd - 1]);
        for (name, tab) in [("cos", cos), ("sin", sin)] {
            if tab.ndim() != 2 || tab.shape()[0] != t || tab.dtype() != Dtype::F32 || tab.device() != self.device() {
                return Err(invalid(format!(
                    "rope {name} table must be F32 [{t}, dims/2] on {:?}, got {:?} {:?} on {:?}",
                    self.device(),
                    tab.shape(),
                    tab.dtype(),
                    tab.device()
                )));
            }
        }
        if cos.shape() != sin.shape() || 2 * cos.shape()[1] > d {
            return Err(invalid(format!("rope tables {:?}/{:?} do not fit feature dim {d}", cos.shape(), sin.shape())));
        }
        let x = self.try_contiguous()?;
        Array::op(Prim::Rope { traditional }, x.dtype(), x.shape().to_vec(), x.device(), vec![x, cos.try_contiguous()?, sin.try_contiguous()?])
    }

    /// # Panics
    /// As [`Array::try_rope`].
    pub fn rope(&self, cos: &Array, sin: &Array, traditional: bool) -> Array {
        or_panic(self.try_rope(cos, sin, traditional))
    }

    /// Fused scaled dot-product attention, bit-identical to
    /// `softmax((q @ k^T) * scale + mask) @ v` built from the individual ops (see
    /// `reference::attention`). `q`: [B, H, Tq, D]; `k`, `v`: [B, Hkv, Tk, D] with H a multiple
    /// of Hkv (grouped-query attention); D <= 256.
    pub fn try_attention(q: &Array, k: &Array, v: &Array, scale: f32, mask: AttnMask) -> Result<Array> {
        q.require_float("attention")?;
        let same = |a: &Array| a.dtype() == q.dtype() && a.device() == q.device() && a.ndim() == 4;
        if q.ndim() != 4 || !same(k) || !same(v) {
            return Err(invalid(format!(
                "attention needs rank-4 q/k/v of one dtype and device, got {:?} {:?} {:?}",
                q.shape(),
                k.shape(),
                v.shape()
            )));
        }
        let (qs, ks) = (q.shape(), k.shape());
        let (b, h, tq, d) = (qs[0], qs[1], qs[2], qs[3]);
        let hkv = ks[1];
        if ks[0] != b || ks[3] != d || v.shape() != ks || hkv == 0 || h % hkv != 0 || d > 256 || !scale.is_finite() {
            return Err(invalid(format!(
                "attention shapes q {qs:?}, k {ks:?}, v {:?}: need k == v == [B, Hkv, Tk, D], H % Hkv == 0, D <= 256, finite scale",
                v.shape()
            )));
        }
        kernels::row_len(ks[2])?;
        // the GPU computes query positions offset + i in uint; keep them exact
        if let AttnMask::Causal { offset, .. } = mask
            && u64::from(offset) + tq as u64 > u64::from(u32::MAX)
        {
            return Err(invalid(format!("attention mask offset {offset} + Tq {tq} exceeds 2^32-1")));
        }
        Array::op(
            Prim::Attention { scale_bits: scale.to_bits(), mask },
            q.dtype(),
            qs.to_vec(),
            q.device(),
            {
                // K/V may stay views of a cache buffer (heads spaced apart, rows contiguous)
                let hs = |a: &Array| kv_head_stride(a.shape(), a.strides());
                let (k, v) = match (hs(k), hs(v)) {
                    (Some(a), Some(b)) if a == b && k.strides() == v.strides() => (k.clone(), v.clone()),
                    _ => (k.try_contiguous()?, v.try_contiguous()?),
                };
                vec![q.try_contiguous()?, k, v]
            },
        )
    }

    /// # Panics
    /// As [`Array::try_attention`].
    pub fn attention(q: &Array, k: &Array, v: &Array, scale: f32, mask: AttnMask) -> Array {
        or_panic(Array::try_attention(q, k, v, scale, mask))
    }

    fn check_quant(wq: &Array, scales: &Array, biases: &Array, group: usize, bits: u32) -> Result<(usize, usize)> {
        let n = wq.shape().first().copied().unwrap_or(0);
        // validate group/bits before using group in arithmetic
        reference::quant::check(group, group, bits).map_err(invalid)?;
        let k = scales.shape().get(1).copied().unwrap_or(0).checked_mul(group).ok_or_else(|| invalid("quantised K overflows".to_string()))?;
        reference::quant::check(k, group, bits).map_err(invalid)?;
        let ok = wq.dtype() == Dtype::U32
            && wq.shape() == [n, reference::quant::words_per_row(k, bits)]
            && scales.dtype().is_float()
            && scales.ndim() == 2
            && scales.shape()[0] == n
            && biases.shape() == scales.shape()
            && biases.dtype() == scales.dtype()
            && wq.device() == scales.device()
            && biases.device() == scales.device();
        if !ok {
            return Err(invalid(format!(
                "quantised weight: wq {:?} {:?}, scales {:?} {:?}, biases {:?} {:?} do not form an MLX-format [N, K] matrix (group {group}, bits {bits})",
                wq.shape(),
                wq.dtype(),
                scales.shape(),
                scales.dtype(),
                biases.shape(),
                biases.dtype()
            )));
        }
        Ok((n, k))
    }

    /// Dequantise an MLX-format affine-quantised matrix to [N, K] in the scales' dtype:
    /// `w = R(fma(scale, q, bias))` (see `reference::quant`).
    pub fn try_dequantize(wq: &Array, scales: &Array, biases: &Array, group: usize, bits: u32) -> Result<Array> {
        let (n, k) = Array::check_quant(wq, scales, biases, group, bits)?;
        let ins = vec![wq.try_contiguous()?, scales.try_contiguous()?, biases.try_contiguous()?];
        Array::op(Prim::Dequantize { group: group as u32, bits }, scales.dtype(), vec![n, k], scales.device(), ins)
    }

    /// # Panics
    /// As [`Array::try_dequantize`].
    pub fn dequantize(wq: &Array, scales: &Array, biases: &Array, group: usize, bits: u32) -> Array {
        or_panic(Array::try_dequantize(wq, scales, biases, group, bits))
    }

    /// `self [..., M, K] @ W.T -> [..., M, N]`, FP_CONTRACT "Quantised matmul family": f32
    /// weights, 256-element K chains folded in order; not `matmul(self, dequantize(w).t())`.
    pub fn try_quantized_matmul(&self, wq: &Array, scales: &Array, biases: &Array, group: usize, bits: u32) -> Result<Array> {
        self.require_float("quantized_matmul")?;
        let (n, k) = Array::check_quant(wq, scales, biases, group, bits)?;
        let nd = self.ndim();
        if nd < 2 || self.shape()[nd - 1] != k || self.dtype() != scales.dtype() || self.device() != scales.device() {
            return Err(invalid(format!(
                "quantized_matmul: x {:?} {:?} on {:?} vs weight [N={n}, K={k}] {:?} on {:?}",
                self.shape(),
                self.dtype(),
                self.device(),
                scales.dtype(),
                scales.device()
            )));
        }
        let nb = nd - 2;
        let x = if collapse_batch(&self.shape()[..nb], &self.strides()[..nb]).is_some() { self.clone() } else { self.try_contiguous()? };
        let mut shape = self.shape().to_vec();
        shape[nd - 1] = n;
        let ins = vec![x, wq.try_contiguous()?, scales.try_contiguous()?, biases.try_contiguous()?];
        Array::op(Prim::QMatmul { group: group as u32, bits }, self.dtype(), shape, self.device(), ins)
    }

    /// # Panics
    /// As [`Array::try_quantized_matmul`].
    pub fn quantized_matmul(&self, wq: &Array, scales: &Array, biases: &Array, group: usize, bits: u32) -> Array {
        or_panic(self.try_quantized_matmul(wq, scales, biases, group, bits))
    }

    // ---- evaluation ---------------------------------------------------------------------------

    pub fn eval(&self) -> Result<()> {
        crate::eval::eval(&[self])
    }

    /// Evaluate and return the raw stored bits in logical row-major order
    /// (f16/bf16 bits zero-extended to u32).
    pub fn to_bits(&self) -> Result<Vec<u32>> {
        self.eval()?;
        let storage = self.storage().ok_or_else(|| Error::Internal("evaluated array has no storage".into()))?;
        // read only the addressed window: the storage may be a whole mapped weight file
        let (lo, hi) = span(self.shape(), self.strides(), self.offset());
        let data = Win::new(storage.read_bits_range(self.dtype(), lo, hi)?, lo);
        Ok((0..self.size()).map(|i| data[strided_offset(i, self.shape(), self.strides(), self.offset())]).collect())
    }

    /// Evaluate and return the values as f32 (exact widening for f16/bf16).
    pub fn to_vec(&self) -> Result<Vec<f32>> {
        let dt = self.dtype();
        Ok(self.to_bits()?.into_iter().map(|b| dt.load(b)).collect())
    }

    pub(crate) fn storage(&self) -> Option<Arc<Storage>> {
        match &*self.0.state() {
            State::Ready(s) => Some(s.clone()),
            State::Pending { .. } => None,
        }
    }

    pub(crate) fn ptr_id(&self) -> *const Node {
        Arc::as_ptr(&self.0)
    }
}

macro_rules! binop_trait {
    ($tr:ident, $m:ident, $op:expr) => {
        /// # Panics
        /// If the shapes do not broadcast, or the inputs differ in device or dtype.
        impl std::ops::$tr<&Array> for &Array {
            type Output = Array;
            fn $m(self, rhs: &Array) -> Array {
                self.binary(rhs, $op)
            }
        }
        /// # Panics
        /// If the shapes do not broadcast, or the inputs differ in device or dtype.
        impl std::ops::$tr<Array> for Array {
            type Output = Array;
            fn $m(self, rhs: Array) -> Array {
                self.binary(&rhs, $op)
            }
        }
    };
}
binop_trait!(Add, add, BinaryOp::Add);
binop_trait!(Sub, sub, BinaryOp::Sub);
binop_trait!(Mul, mul, BinaryOp::Mul);
binop_trait!(Div, div, BinaryOp::Div);
