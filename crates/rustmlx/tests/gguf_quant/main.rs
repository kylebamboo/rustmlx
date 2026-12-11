#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! GGUF block quantisation (every `GgufFormat`). The pinned dequantisation (docs/FP_CONTRACT.md,
//! "GGUF quantisation") on both streams equals an independent decoder of the raw bytes
//! written here (f64 arithmetic, no `reference` code), on random and adversarial blocks;
//! `gguf_matmul` (decode matvec and tiled prefill) equals the contract's unfused graph (f32
//! weights, 256-element K segments folded in order) and a host oracle over the decoder's f32
//! weights; the x-gradient matches the dense twin. Real tensors: ignored tests, see `real.rs`.

#[path = "../support/qmm.rs"]
mod qmm;
use reference::dtype::Dtype;
use reference::rng::Rng;
use rustmlx::grad::grad;
use rustmlx::{Array, Device, GgufFormat, GgufWeight, Result};

mod blocks;
mod decoder;
mod real;
mod synthetic;

const DTYPES: [Dtype; 3] = [Dtype::F32, Dtype::F16, Dtype::BF16];

fn on_both(build: impl Fn(Device) -> Array) -> Vec<u32> {
    let g = build(Device::Gpu).to_bits().unwrap();
    let c = build(Device::Cpu).to_bits().unwrap();
    assert_eq!(g, c, "GPU and CPU streams differ");
    g
}
