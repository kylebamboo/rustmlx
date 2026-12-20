//! Nemotron-H (`nemotron_h` / `nemotron_h_moe`; docs/FP_CONTRACT_NEMOTRON_H.md): the Mamba2 scan
//! primitive, the Mamba2 layer and a tiny synthetic GGUF decoder. GPU == CPU == independent host
//! oracles, chunked == one call == decode.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::too_many_arguments)]

use reference::rng::Rng;
use rustmlx::{Array, Device};

mod ref_files;
mod scan;
mod stream;
mod synth;
mod template;

/// One test at a time: the plan cache is process-wide and bounded.
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());
fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

fn rand(n: usize, seed: u64, lo: f32, hi: f32) -> Vec<f32> {
    let mut r = Rng::new(seed);
    (0..n).map(|_| r.uniform(lo, hi)).collect()
}

fn arr(v: &[f32], shape: &[usize], dev: Device) -> Array {
    Array::from_slice(v, shape, dev).unwrap()
}

fn bits(a: &Array) -> Vec<u32> {
    a.to_vec().unwrap().iter().map(|x| x.to_bits()).collect()
}
