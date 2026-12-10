//! rustmlx: lazy, bit-exact arrays on Apple silicon.
//!
//! ```ignore
//! use rustmlx::{Array, Device};
//! let a = Array::from_slice(&[1.0, 2.0, 3.0], &[3], Device::Gpu)?;
//! let b = Array::from_slice(&[10.0], &[1], Device::Gpu)?;
//! let c = (&a + &b).sum(-1);           // builds a graph
//! assert_eq!(c.to_vec()?, vec![36.0]); // evaluates it
//! ```
//!
//! Every op runs on the GPU (Metal) or the CPU (`reference` crate) stream; both produce
//! identical bits by contract (docs/FP_CONTRACT.md). Devices are always explicit.

#![deny(unsafe_code)]

pub mod alloc;
mod array;
mod eval;
mod layout;

pub use array::{Array, Device, Dtype, live_nodes};
pub use eval::eval;
pub use kernels::metal::{Error, Result};
pub use reference::elementwise::{BinaryOp, UnaryOp};

use std::sync::OnceLock;

static CONTEXT: OnceLock<std::result::Result<kernels::Context, Error>> = OnceLock::new();

/// The process-wide Metal context (device, queue, compiled library, pipeline cache).
/// Initialised on first use; an initialisation failure is cached and returned every time.
pub fn context() -> Result<&'static kernels::Context> {
    CONTEXT.get_or_init(kernels::Context::new).as_ref().map_err(Clone::clone)
}
