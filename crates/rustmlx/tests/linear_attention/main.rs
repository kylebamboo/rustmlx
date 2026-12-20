//! Linear attention (docs/FP_CONTRACT.md, "Linear attention (gated delta rule)"): the gated
//! delta rule primitive, the Gated DeltaNet layer and the Qwen3.5 hybrid decoder.
//! GPU == CPU == independent host oracles, chunked == one call == decode, and oracle mutants
//! (each a non-equivalent change of the definition) are detected.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::too_many_arguments)]

#[path = "../support/tmp_path.rs"]
mod tmp_path;
use tmp_path::TmpPath;

use reference::dtype::Dtype;
use reference::linear_attention::GdrDims;
use reference::math::{exp_f32, log_f32};
use reference::ops::{add, div, fma, mul, rsqrt, sub};
use reference::rng::Rng;
use rustmlx::linear::{GatedDeltaNet, LinearAttnConfig};
use rustmlx::nn::{LlamaModel, Weights};
use rustmlx::{Array, AttnMask, Device};
use std::collections::HashMap;
use std::path::PathBuf;

#[path = "../support/decode_plan.rs"]
mod decode_plan;
mod recurrence;
mod layer;
mod model;
mod kv_cache;
mod config;
mod real;
mod grad;

/// One test at a time: the decode plan-reuse test counts plan-cache misses, and the cache
/// (process-wide, bounded) clears itself when other tests' graphs fill it.
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());
fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

use recurrence::*;
use layer::*;
use model::*;
