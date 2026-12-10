//! rustmlx: lazy, bit-exact arrays on Apple silicon.
//!
//! ```ignore
//! use rustmlx::Array;
//! let a = Array::from_slice(&[1.0, 2.0, 3.0], &[3]);
//! let b = Array::from_slice(&[10.0], &[1]);
//! let c = (&a + &b).sum(-1);          // builds a graph
//! assert_eq!(c.to_vec()?, vec![36.0]); // evaluates it
//! ```
//!
//! Every op runs on the GPU (Metal) or the CPU (`reference` crate) stream; both produce
//! identical bits by contract (docs/FP_CONTRACT.md).

pub mod alloc;
mod array;
mod eval;
pub mod layout;

pub use array::{Array, Device, Dtype, default_device, live_nodes, set_default_device, with_device};
pub use eval::eval;
pub use reference::elementwise::{BinaryOp, UnaryOp};

use std::sync::OnceLock;

static CONTEXT: OnceLock<kernels::Context> = OnceLock::new();

/// The process-wide Metal context (device, queue, compiled library, pipeline cache).
pub fn context() -> &'static kernels::Context {
    CONTEXT.get_or_init(|| kernels::Context::new().expect("Metal initialisation failed"))
}
