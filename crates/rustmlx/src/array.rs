//! Lazy arrays: ops build a graph; `eval` materialises it on the GPU or CPU stream.
//!
//! Devices are explicit: constructors take a [`Device`], ops run on the device of their
//! inputs (which must agree), and [`Array::on`] moves a value to another stream without
//! copying (unified memory). There is no hidden default-device state.

use crate::alloc::Storage;
use crate::layout::*;
use kernels::metal::{Error, HostMem, Result};
pub use reference::dtype::Dtype;
use reference::elementwise::{BinaryOp, UnaryOp};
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
    /// Sum over the last axis of a row-major input (fixed reduction tree).
    SumLastAxis,
    /// Same storage as the single input, different shape/strides/offset/device.
    View,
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

fn invalid(msg: String) -> Error {
    Error::InvalidArgument(msg)
}

/// Operator sugar (`&a + &b`, `.sum(-1)`, ...) cannot return `Result`; on invalid input it
/// panics with the error from the corresponding `try_*` method, like std's operators do.
fn or_panic(r: Result<Array>) -> Array {
    r.unwrap_or_else(|e| panic!("{e}"))
}

impl Array {
    fn new(dtype: Dtype, shape: Vec<usize>, strides: Vec<isize>, offset: usize, device: Device, state: State) -> Result<Array> {
        if shape.len() > kernels::MAX_DIMS {
            return Err(invalid(format!("rank {} exceeds the maximum of {}", shape.len(), kernels::MAX_DIMS)));
        }
        if numel(&shape) > u32::MAX as usize {
            return Err(invalid(format!("{shape:?} has more than 2^32-1 elements")));
        }
        LIVE_NODES.fetch_add(1, Ordering::Relaxed);
        Ok(Array(Arc::new(Node { dtype, shape, strides, offset, device, state: Mutex::new(state) })))
    }

    /// Contiguous pending result of `prim` with `dtype`, on `device`.
    fn op(prim: Prim, dtype: Dtype, shape: Vec<usize>, device: Device, inputs: Vec<Array>) -> Result<Array> {
        let strides = row_major_strides(&shape);
        Array::new(dtype, shape, strides, 0, device, State::Pending { prim, inputs })
    }

    fn view(&self, shape: Vec<usize>, strides: Vec<isize>, offset: usize, device: Device) -> Result<Array> {
        Array::new(self.dtype(), shape, strides, offset, device, State::Pending { prim: Prim::View, inputs: vec![self.clone()] })
    }

    // ---- construction -----------------------------------------------------------------

    /// Copy f32 `data` into a new row-major f32 array of `shape` on `device`.
    pub fn from_slice(data: &[f32], shape: &[usize], device: Device) -> Result<Array> {
        if data.len() != numel(shape) {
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
        if data.len() != numel(shape) {
            return Err(invalid(format!("data length {} != element count of {shape:?}", data.len())));
        }
        let mut s = Storage::alloc(data.len() * 2)?;
        s.write(0, data)?;
        Array::new(dtype, shape.to_vec(), row_major_strides(shape), 0, device, State::Ready(Arc::new(s)))
    }

    /// Zero-copy array over page-aligned host memory (row-major f32).
    pub fn from_host_mem(mem: HostMem, shape: &[usize], device: Device) -> Result<Array> {
        if mem.len() < numel(shape) * 4 {
            return Err(invalid(format!("host memory ({} bytes) too small for {shape:?}", mem.len())));
        }
        let s = Storage::from_host_mem(mem)?;
        Array::new(Dtype::F32, shape.to_vec(), row_major_strides(shape), 0, device, State::Ready(Arc::new(s)))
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
        or_panic(self.view(self.shape().to_vec(), self.strides().to_vec(), self.offset(), device))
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
        self.view(shape, strides, self.0.offset, self.device())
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
        self.view(shape.to_vec(), strides, self.0.offset, self.device())
    }

    /// # Panics
    /// If `self` cannot broadcast to `shape`.
    pub fn broadcast_to(&self, shape: &[usize]) -> Array {
        or_panic(self.try_broadcast_to(shape))
    }

    /// Reshape (a view when row-major, otherwise copies first).
    pub fn try_reshape(&self, shape: &[usize]) -> Result<Array> {
        if numel(shape) != self.size() {
            return Err(invalid(format!("cannot reshape {:?} to {shape:?}", self.shape())));
        }
        let src = self.contiguous();
        src.view(shape.to_vec(), row_major_strides(shape), src.0.offset, src.device())
    }

    /// # Panics
    /// If the element counts differ.
    pub fn reshape(&self, shape: &[usize]) -> Array {
        or_panic(self.try_reshape(shape))
    }

    /// Row-major version of this array (no-op if already row-major).
    pub fn contiguous(&self) -> Array {
        if self.is_row_major() {
            return self.clone();
        }
        or_panic(Array::op(Prim::Copy, self.dtype(), self.shape().to_vec(), self.device(), vec![self.clone()]))
    }

    /// Convert to `dtype` (exact widening; round-to-nearest-even narrowing; canonical NaN).
    pub fn astype(&self, dtype: Dtype) -> Array {
        if dtype == self.dtype() {
            return self.clone();
        }
        or_panic(Array::op(Prim::Cast, dtype, self.shape().to_vec(), self.device(), vec![self.clone()]))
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

    pub fn exp(&self) -> Array {
        or_panic(Array::op(Prim::Unary(UnaryOp::Exp), self.dtype(), self.shape().to_vec(), self.device(), vec![self.clone()]))
    }

    /// Sum over `axis` (negative counts from the end) with the fixed reduction tree.
    pub fn try_sum(&self, axis: isize) -> Result<Array> {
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
        let src = moved.contiguous();
        let out_shape = src.shape()[..src.ndim() - 1].to_vec();
        Array::op(Prim::SumLastAxis, src.dtype(), out_shape, src.device(), vec![src])
    }

    /// # Panics
    /// If `axis` is out of range (including any axis of a 0-d array).
    pub fn sum(&self, axis: isize) -> Array {
        or_panic(self.try_sum(axis))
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
        let data = storage.read_bits(self.dtype())?;
        let needed = extent(self.shape(), self.strides(), self.offset());
        if needed > data.len() {
            return Err(Error::Internal(format!("view needs {needed} elements, storage has {}", data.len())));
        }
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
