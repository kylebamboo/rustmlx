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

pub use array::{Array, AttnMask, Device, Dtype, live_nodes};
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

/// RoPE cos/sin tables for positions `offset..offset + t` and `dims` rotary features, as
/// F32 arrays `[t, dims/2]` on `device`. Computed on the host by `reference::rope::tables`
/// (owned f64 trig, no libm): bit-identical on every OS. `scale` multiplies positions.
pub fn rope_tables(offset: u32, t: usize, dims: usize, base: f64, scale: f64, device: Device) -> Result<(Array, Array)> {
    if dims == 0 || !dims.is_multiple_of(2) {
        return Err(Error::InvalidArgument(format!("rope dims must be even and > 0, got {dims}")));
    }
    // largest |angle| is |(offset + t - 1) * scale| * inv_freq_0 (= 1)
    let last = if t == 0 { 0.0 } else { (offset as f64 + (t - 1) as f64) * scale };
    let ok = base.is_finite() && base > 1.0 && scale.is_finite() && scale > 0.0 && last.abs() <= reference::rope::SIN_COS_MAX_ARG;
    if !ok {
        return Err(Error::InvalidArgument(format!("rope base {base}, scale {scale}: |angle| up to {} out of range", last.abs())));
    }
    let (c, s) = reference::rope::tables(offset, t, dims, base, scale);
    Ok((Array::from_slice(&c, &[t, dims / 2], device)?, Array::from_slice(&s, &[t, dims / 2], device)?))
}
