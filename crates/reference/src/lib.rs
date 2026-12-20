//! Pure-Rust scalar reference implementations: the *specification* of every op.
//!
//! Each GPU kernel must reproduce the operation order written here exactly, so that
//! GPU output == reference output bit-for-bit (contract tier T2, see docs/FP_CONTRACT.md).
//! Only the primitives in [`ops`] (IEEE + Apple-GPU FTZ/DAZ semantics) are allowed,
//! plus exact operations (comparisons, bit manipulation). Never use raw `+`/`*` on f32
//! in a reference op, and never call `f32::exp` etc.

#![deny(unsafe_code)]

pub mod abliterate;
pub mod attention;
pub mod dtype;
pub mod elementwise;
pub mod flash_attention;
pub mod fp;
pub mod gemma4;
pub mod gguf;
pub mod gguf_quant;
pub mod index;
pub mod inkling2;
pub mod kvcache;
pub mod linalg;
pub mod linear_attention;
pub mod mamba2;
pub mod math;
pub mod mla;
pub mod moe;
pub mod muse;
pub mod norm;
pub mod ops;
pub mod procrustes;
pub mod quant;
pub mod qwen4;
pub mod random;
pub mod reduce;
pub mod rng;
pub mod rope;
pub mod sampler;
mod sampler_sparse;
pub mod sort;
