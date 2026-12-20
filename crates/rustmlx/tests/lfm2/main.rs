//! LFM2 / LFM2-MoE (`lfm2`, `lfm2moe`; docs/FP_CONTRACT_LFM2.md): a tiny synthetic GGUF decoder against an
//! independent f64 oracle, GPU == CPU bit for bit, chunked == one call == decode, and the chat template.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::too_many_arguments)]

use reference::rng::Rng;
use rustmlx::Device;

mod real;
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

