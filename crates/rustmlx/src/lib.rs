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

pub mod abliterate;
pub mod alloc;
mod array;
pub mod bert;
pub mod deepseek2;
pub mod dpo;
pub mod embed;
pub mod encoder;
mod eval;
mod filemap;
pub mod finetune;
mod flash;
mod fuse;
pub mod gemma4;
pub mod gemma_embed;
pub mod gguf;
mod gguf_quant;
pub mod gguf_quantize;
pub mod gguf_write;
pub mod glm5;
pub mod gpt_oss;
pub mod grad;
pub mod grammar;
pub mod image;
pub mod hf_to_gguf;
pub mod imatrix;
pub mod inkling2;
pub mod json;
pub mod kvcache;
pub mod lfm2;
pub mod linear;
pub mod llama4;
pub mod lora;
pub mod mamba2;
pub mod mla;
pub mod moe;
pub mod mtp;
pub mod muse;
pub mod nanbeige;
pub mod nemotron_h;
pub mod nn;
mod nn_config_checks;
pub mod optim;
pub mod qwen4;
mod layout;
pub mod random;
pub mod rope;
pub mod safetensors;
pub mod serve;
mod sha256;
pub mod spec;
pub mod steer;
pub mod t5;
pub mod tokenizer;
pub mod vision;
/// The tests' temp-file guard (shared with the integration tests).
#[cfg(test)]
#[path = "../tests/support/tmp_path.rs"]
mod tmp_path;

pub use array::{Array, AttnMask, Device, Dtype, ExecMode, MatmulImpl, live_nodes};
pub use flash::AttnImpl;

/// Test hook: make the Fast tier build its decode ops as on a device without the capabilities the fused norm pair and
/// the gated decode attention need (they then compose the unfused ops).
#[doc(hidden)]
pub fn force_no_fast_fusion(off: bool) {
    eval::fast_norm::force_no_fast_fusion(off);
}
pub use filemap::{map_weight_files, set_map_weight_files, set_prefetch_weight_files};
pub use gguf_quant::{GgufFormat, GgufWeight};
pub use eval::{plan_cache_stats, plan_cache_thread_stats, EvalOptions, eval, eval_with, graph_stats};
pub use kernels::metal::{Error, Result};
pub use reference::elementwise::{BinaryOp, CompareOp, UnaryOp};

use std::sync::OnceLock;

static CONTEXT: OnceLock<std::result::Result<kernels::Context, Error>> = OnceLock::new();

/// The process-wide Metal context (device, queue, compiled library, pipeline cache).
/// Initialised on first use; an initialisation failure is cached and returned every time.
pub fn context() -> Result<&'static kernels::Context> {
    CONTEXT.get_or_init(kernels::Context::new).as_ref().map_err(Clone::clone)
}

/// **Test-only** (mutation testing, docs/MUTATION.md): evaluate `roots` unfused with the
/// kernels of a fold-mutant context (`kernels::Context::new_fold_mutant`) instead of the process
/// context, so a test can check that the quantised matmul family's tests kill each mutant.
/// Refuses any other context. Nothing in the runtime calls it, and it leaves no state behind:
/// the process context and its pipelines are untouched (the arrays it evaluates hold the
/// mutant's values, so tests build fresh graphs for it).
#[doc(hidden)]
pub fn eval_with_fold_mutant(ctx: &kernels::Context, roots: &[&Array]) -> Result<()> {
    if ctx.fold_mutant() == 0 {
        return Err(Error::InvalidArgument("eval_with_fold_mutant: not a fold-mutant context".into()));
    }
    eval::eval_in(Some(ctx), roots, EvalOptions { fuse: false })
}

/// Generated (fused) kernel cache statistics: hits, misses, cached entries.
pub fn fusion_cache_stats() -> Result<kernels::GeneratedStats> {
    Ok(context()?.generated_stats())
}

/// The first error building generated (fused) kernels since the last `clear_kernel_cache`, if
/// any (diagnostics; `kernels::generated` has the rules). A kernel that fails on its own while
/// the compiler works is marked `Failed` for good (its regions run per node; the mark persists
/// across `clear_kernel_cache`). A compiler (environment) failure marks nothing: regions run
/// per node until it recovers, retried every `kernels::ENV_RETRY_EVALS` fused evals and on
/// `clear_kernel_cache`.
pub fn fusion_last_error() -> Result<Option<String>> {
    Ok(context()?.generated_last_error())
}

/// Drop every generated (fused) kernel, every cached plan, the compiler's unhealthy state and the
/// last error; later evals recompile what they need. Kernels marked `Failed` stay so (they
/// follow from the source). Kernels belong to the process context and are otherwise unbounded
/// (patterns are few in practice); plans are keyed by (context, epoch) and bounded.
pub fn clear_kernel_cache() -> Result<()> {
    context()?.clear_generated();
    eval::clear_plan_cache();
    Ok(())
}

/// The device rustmlx runs on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceInfo {
    pub gpu: String,
    /// Largest single buffer in bytes (`maxBufferLength`): no array that needs storage
    /// may be larger (such shapes are rejected with `InvalidArgument` when built).
    pub max_buffer_length: usize,
    /// Metal's recommended working-set size in bytes.
    pub recommended_working_set: u64,
    /// Physical memory in bytes (`hw.memsize`), if readable.
    pub physical_memory: Option<u64>,
    /// Cap on idle pooled buffer bytes now in effect ([`alloc::max_cached_bytes`]).
    pub max_cached_bytes: usize,
}

/// Facts about the GPU, read once at context creation.
pub fn device_info() -> Result<DeviceInfo> {
    let ctx = context()?;
    Ok(DeviceInfo {
        gpu: ctx.device.name(),
        max_buffer_length: ctx.max_buffer_length,
        recommended_working_set: ctx.device.recommended_max_working_set_size(),
        physical_memory: kernels::metal::sys::physical_memory(),
        max_cached_bytes: alloc::max_cached_bytes(),
    })
}

/// The hardware and OS on which [`verify_fp_contract`] confirmed the FP contract.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ContractReport {
    pub gpu: String,
    pub macos: String,
    pub os_build: String,
    /// Contract checks run (all passed); informational probes are not counted.
    pub checks: usize,
    /// Largest single buffer in bytes (see [`DeviceInfo`]).
    pub max_buffer_length: usize,
    /// Cap on idle pooled buffer bytes in effect (see [`DeviceInfo`]).
    pub max_cached_bytes: usize,
}

/// Measure, on this GPU and OS, the floating-point behaviour the bit-exact contract rests
/// on (docs/FP_CONTRACT.md): flush-to-zero with tininess before rounding, correctly
/// rounded + - * / sqrt rsqrt fma, no contraction, the f32 -> f16 conversion, the owned exp
/// and log on all f16/bf16 inputs. Probes of hardware behaviour the kernels do not rely on
/// (hardware `bfloat()`, whether compares flush subnormal operands) are informational: they
/// are neither counted in `checks` nor able to fail this check. About a second. Call it once at startup on hardware or an OS without
/// a committed `docs/fp-baselines/` file. A divergence is reported as
/// `Error::Unsupported`, naming each failed check; nothing is checked implicitly.
/// (`fpcheck --full` adds the exhaustive 2^32 sweeps and writes a baseline.)
pub fn verify_fp_contract() -> Result<ContractReport> {
    let ctx = context()?;
    let env = kernels::probe::environment(ctx);
    let checks = kernels::probe::fast(ctx)?;
    let failed: Vec<String> = checks
        .iter()
        .filter(|c| c.breaks_contract())
        .map(|c| format!("{} ({} of {} mismatched{})", c.name, c.mismatches, c.checked, c.example.as_ref().map(|e| format!("; first: {e}")).unwrap_or_default()))
        .collect();
    if !failed.is_empty() {
        return Err(Error::Unsupported(format!(
            "FP contract does not hold on {} (macOS {} {}): {}",
            env.gpu,
            env.macos,
            env.os_build,
            failed.join("; ")
        )));
    }
    let relied_on = checks.iter().filter(|c| !c.informational()).count();
    Ok(ContractReport { gpu: env.gpu, macos: env.macos, os_build: env.os_build, checks: relied_on, max_buffer_length: ctx.max_buffer_length, max_cached_bytes: alloc::max_cached_bytes() })
}

/// RoPE cos/sin tables for positions `offset..offset + t` and `dims` rotary features, as
/// F32 arrays `[t, dims/2]` on `device`. Computed on the host by `reference::rope::tables`
/// (owned f64 trig, no libm): bit-identical on every OS. `scale` multiplies positions. For a
/// config's frequency scaling (linear, dynamic NTK, llama3, YaRN) see [`rope::scaled_tables`].
pub fn rope_tables(offset: u32, t: usize, dims: usize, base: f64, scale: f64, device: Device) -> Result<(Array, Array)> {
    if dims == 0 || !dims.is_multiple_of(2) {
        return Err(Error::InvalidArgument(format!("rope dims must be even and > 0, got {dims}")));
    }
    if !(base.is_finite() && base > 1.0) {
        return Err(Error::InvalidArgument(format!("rope base {base} must be finite and > 1")));
    }
    rope::upload(offset, t, &reference::rope::default_inv_freq(dims, base), scale, 1.0, device)
}

/// Quantise a 2-D float weight `w` [N, K] to MLX's affine format: `(wq U32 [N, K*bits/32],
/// scales [N, K/group], biases [N, K/group])` in `w`'s dtype, on `w`'s device. Host-side
/// (evaluates `w`), deterministic: see `reference::quant::quantize`. Non-finite weights, or a
/// group whose range overflows f32, are rejected.
pub fn quantize(w: &Array, group: usize, bits: u32) -> Result<(Array, Array, Array)> {
    if w.ndim() != 2 || !w.dtype().is_float() {
        return Err(Error::InvalidArgument(format!("quantize needs a 2-D float matrix, got {:?} {:?}", w.shape(), w.dtype())));
    }
    let (n, k) = (w.shape()[0], w.shape()[1]);
    reference::quant::check(k, group, bits).map_err(Error::InvalidArgument)?;
    let (dt, dev) = (w.dtype(), w.device());
    let (p, s, b) = reference::quant::quantize(&w.to_vec()?, n, k, group, bits, dt).map_err(Error::InvalidArgument)?;
    let params = |bits_: &[u32]| match dt {
        Dtype::F32 => Array::from_slice(&bits_.iter().map(|&x| f32::from_bits(x)).collect::<Vec<_>>(), &[n, k / group], dev),
        _ => Array::from_bits16(&bits_.iter().map(|&x| x as u16).collect::<Vec<_>>(), &[n, k / group], dt, dev),
    };
    Ok((Array::from_indices(&p, &[n, reference::quant::words_per_row(k, bits)], dev)?, params(&s)?, params(&b)?))
}
