//! Lazy arrays: ops build a graph; `eval` materialises it on the GPU or CPU stream.

use crate::alloc::Storage;
use crate::layout::*;
use kernels::metal::HostMem;
use reference::elementwise::{BinaryOp, UnaryOp};
use std::cell::Cell;
use std::sync::atomic::{AtomicIsize, Ordering};
use std::sync::{Arc, Mutex};

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Dtype {
    F32,
    F16,
    BF16,
    U32,
}

impl Dtype {
    pub fn size(self) -> usize {
        match self {
            Dtype::F32 | Dtype::U32 => 4,
            Dtype::F16 | Dtype::BF16 => 2,
        }
    }
}

/// Where a node's primitive runs. Both streams read/write the same unified-memory buffers.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Device {
    /// Metal kernels.
    Gpu,
    /// `reference` crate: the spec, executed directly. Bit-identical to `Gpu` by contract.
    Cpu,
}

thread_local! {
    static DEFAULT_DEVICE: Cell<Device> = const { Cell::new(Device::Gpu) };
}

pub fn default_device() -> Device {
    DEFAULT_DEVICE.with(|d| d.get())
}

pub fn set_default_device(d: Device) {
    DEFAULT_DEVICE.with(|c| c.set(d));
}

/// Run `f` with `d` as this thread's default device (restored afterwards).
pub fn with_device<R>(d: Device, f: impl FnOnce() -> R) -> R {
    let prev = default_device();
    set_default_device(d);
    struct Restore(Device);
    impl Drop for Restore {
        fn drop(&mut self) {
            set_default_device(self.0);
        }
    }
    let _r = Restore(prev);
    f()
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum Prim {
    Binary(BinaryOp),
    Unary(UnaryOp),
    /// Materialise a strided input as a contiguous array (bit copy).
    Copy,
    /// Sum over the last axis of a row-major input (fixed reduction tree).
    SumLastAxis,
    /// Same storage as the single input, different shape/strides/offset.
    View,
}

pub(crate) enum State {
    Pending { prim: Prim, inputs: Vec<Array> },
    Ready(Arc<Storage>),
}

pub(crate) struct Node {
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    pub strides: Vec<isize>,
    pub offset: usize,
    pub device: Device,
    pub state: Mutex<State>,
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
        let mut stack: Vec<Array> = match std::mem::replace(self.state.get_mut().unwrap(), State::Pending { prim: Prim::View, inputs: vec![] }) {
            State::Pending { inputs, .. } => inputs,
            State::Ready(_) => vec![],
        };
        while let Some(a) = stack.pop() {
            if let Ok(node) = Arc::try_unwrap(a.0) {
                let mut node = node;
                if let State::Pending { inputs, .. } = std::mem::replace(node.state.get_mut().unwrap(), State::Pending { prim: Prim::View, inputs: vec![] }) {
                    stack.extend(inputs);
                }
            }
        }
    }
}

/// A lazily evaluated n-dimensional array (f32 in Phase 1).
#[derive(Clone)]
pub struct Array(pub(crate) Arc<Node>);

impl std::fmt::Debug for Array {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Array({:?}, {:?}, {:?})", self.dtype(), self.shape(), self.0.device)
    }
}

impl Array {
    fn new(shape: Vec<usize>, strides: Vec<isize>, offset: usize, device: Device, state: State) -> Array {
        assert!(shape.len() <= kernels::MAX_DIMS, "rank {} > {}", shape.len(), kernels::MAX_DIMS);
        assert!(numel(&shape) <= u32::MAX as usize, "arrays are limited to 2^32-1 elements");
        LIVE_NODES.fetch_add(1, Ordering::Relaxed);
        Array(Arc::new(Node { dtype: Dtype::F32, shape, strides, offset, device, state: Mutex::new(state) }))
    }

    /// Contiguous pending result of `prim` on the default device.
    fn op(prim: Prim, shape: Vec<usize>, inputs: Vec<Array>) -> Array {
        let strides = row_major_strides(&shape);
        Array::new(shape, strides, 0, default_device(), State::Pending { prim, inputs })
    }

    fn view(&self, shape: Vec<usize>, strides: Vec<isize>, offset: usize) -> Array {
        Array::new(shape, strides, offset, self.0.device, State::Pending { prim: Prim::View, inputs: vec![self.clone()] })
    }

    // ---- construction -----------------------------------------------------------------

    /// Copy `data` into a new array of `shape`.
    pub fn from_slice(data: &[f32], shape: &[usize]) -> Array {
        assert_eq!(data.len(), numel(shape), "data length {} != numel of {shape:?}", data.len());
        let s = Storage::alloc(data.len() * 4);
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), s.ptr(), data.len()) };
        Array::new(shape.to_vec(), row_major_strides(shape), 0, default_device(), State::Ready(Arc::new(s)))
    }

    /// Zero-copy array over page-aligned host memory (row-major f32).
    pub fn from_host_mem(mem: HostMem, shape: &[usize]) -> Array {
        assert!(mem.len() >= numel(shape) * 4, "host memory too small for {shape:?}");
        let s = Storage::from_host_mem(mem);
        Array::new(shape.to_vec(), row_major_strides(shape), 0, default_device(), State::Ready(Arc::new(s)))
    }

    pub fn scalar(x: f32) -> Array {
        Array::from_slice(&[x], &[])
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
        matches!(*self.0.state.lock().unwrap(), State::Ready(_))
    }

    // ---- views ----------------------------------------------------------------------------

    /// Permute axes (no data movement).
    pub fn transpose(&self, perm: &[usize]) -> Array {
        let n = self.ndim();
        assert_eq!(perm.len(), n, "perm {perm:?} for rank {n}");
        let mut seen = vec![false; n];
        for &p in perm {
            assert!(p < n && !seen[p], "invalid permutation {perm:?}");
            seen[p] = true;
        }
        let shape = perm.iter().map(|&p| self.0.shape[p]).collect();
        let strides = perm.iter().map(|&p| self.0.strides[p]).collect();
        self.view(shape, strides, self.0.offset)
    }

    /// Reverse all axes.
    pub fn t(&self) -> Array {
        let perm: Vec<usize> = (0..self.ndim()).rev().collect();
        self.transpose(&perm)
    }

    pub fn broadcast_to(&self, shape: &[usize]) -> Array {
        let strides = broadcast_strides(&self.0.shape, &self.0.strides, shape);
        self.view(shape.to_vec(), strides, self.0.offset)
    }

    /// Reshape (a view when row-major, otherwise copies first).
    pub fn reshape(&self, shape: &[usize]) -> Array {
        assert_eq!(numel(shape), self.size(), "cannot reshape {:?} to {shape:?}", self.shape());
        let src = self.contiguous();
        src.view(shape.to_vec(), row_major_strides(shape), src.0.offset)
    }

    /// Row-major version of this array (no-op if already row-major).
    pub fn contiguous(&self) -> Array {
        if self.is_row_major() {
            return self.clone();
        }
        Array::op(Prim::Copy, self.shape().to_vec(), vec![self.clone()])
    }

    // ---- compute ops ------------------------------------------------------------------------

    pub fn binary(&self, other: &Array, op: BinaryOp) -> Array {
        let shape = broadcast_shapes(self.shape(), other.shape())
            .unwrap_or_else(|| panic!("shapes {:?} and {:?} do not broadcast", self.shape(), other.shape()));
        Array::op(Prim::Binary(op), shape, vec![self.clone(), other.clone()])
    }

    pub fn exp(&self) -> Array {
        Array::op(Prim::Unary(UnaryOp::Exp), self.shape().to_vec(), vec![self.clone()])
    }

    /// Sum over `axis` (negative counts from the end) with the fixed reduction tree.
    pub fn sum(&self, axis: isize) -> Array {
        let n = self.ndim() as isize;
        assert!(n > 0, "sum of a 0-d array");
        let ax = if axis < 0 { axis + n } else { axis };
        assert!((0..n).contains(&ax), "axis {axis} out of range for rank {n}");
        let ax = ax as usize;
        let moved = if ax + 1 == self.ndim() {
            self.clone()
        } else {
            let mut perm: Vec<usize> = (0..self.ndim()).filter(|&d| d != ax).collect();
            perm.push(ax);
            self.transpose(&perm)
        };
        let src = moved.contiguous();
        let out_shape = src.shape()[..src.ndim() - 1].to_vec();
        Array::op(Prim::SumLastAxis, out_shape, vec![src])
    }

    // ---- evaluation ---------------------------------------------------------------------------

    pub fn eval(&self) -> kernels::metal::Result<()> {
        crate::eval::eval(&[self])
    }

    /// Evaluate and copy out in logical row-major order.
    pub fn to_vec(&self) -> kernels::metal::Result<Vec<f32>> {
        self.eval()?;
        let storage = self.storage().expect("evaluated");
        let p = storage.ptr();
        Ok((0..self.size())
            .map(|i| unsafe { *p.add(strided_offset(i, self.shape(), self.strides(), self.offset())) })
            .collect())
    }

    pub(crate) fn storage(&self) -> Option<Arc<Storage>> {
        match &*self.0.state.lock().unwrap() {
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
        impl std::ops::$tr<&Array> for &Array {
            type Output = Array;
            fn $m(self, rhs: &Array) -> Array {
                self.binary(rhs, $op)
            }
        }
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
