//! Metal kernels + dispatch. Every kernel here has a bit-exact twin in the `reference` crate.

#![deny(unsafe_code)]

use metal::*;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

pub use metal;

mod generated;
pub mod probe;
pub use generated::{CacheEntry, ENV_RETRY_EVALS, Environment, GeneratedStats, GeneratedStatus};

pub const PRELUDE: &str = include_str!("msl/prelude.metal");

/// Op library sources (concatenated after the prelude into one MTLLibrary).
pub const SOURCES: &[(&str, &str)] = &[
    ("dtype.metal", include_str!("msl/dtype.metal")),
    ("math.metal", include_str!("msl/math.metal")),
    ("reduce.metal", include_str!("msl/reduce.metal")),
    ("norm.metal", include_str!("msl/norm.metal")),
    ("matmul.metal", include_str!("msl/matmul.metal")),
    ("matvec.metal", include_str!("msl/matvec.metal")),
    ("rope.metal", include_str!("msl/rope.metal")),
    ("attention.metal", include_str!("msl/attention.metal")),
    ("flash_attention.metal", include_str!("msl/flash_attention.metal")),
    ("quant.metal", include_str!("msl/quant.metal")),
    ("gguf.metal", include_str!("msl/gguf.metal")),
    ("elementwise.metal", include_str!("msl/elementwise.metal")),
    ("random.metal", include_str!("msl/random.metal")),
    ("sort.metal", include_str!("msl/sort.metal")),
    ("moe.metal", include_str!("msl/moe.metal")),
    ("gguf_moe.metal", include_str!("msl/gguf_moe.metal")),
    ("linear_attention.metal", include_str!("msl/linear_attention.metal")),
    ("linear_attention_grad.metal", include_str!("msl/linear_attention_grad.metal")),
    ("kvcache.metal", include_str!("msl/kvcache.metal")),
    ("probe.metal", include_str!("msl/probe.metal")),
];

pub fn full_source() -> String {
    source_of(|_| true)
}

/// The library sources generated (fused) kernels build on: dtype helpers, transcendentals,
/// the reduction tree and row bodies (reductions, RMSNorm), the tiled matmul core, and the elementwise op structs
/// (`rx_flush`, `RxAdd`, ...). Generated kernels compile against these only, not the whole
/// library: the same code, about a third of the source (2-3x less front-end compile time
/// per new fused pattern; docs/ROADMAP.md, "Performance analysis").
pub const GENERATED_DEPS: &[&str] = &["dtype.metal", "math.metal", "reduce.metal", "norm.metal", "matmul.metal", "matvec.metal", "elementwise.metal"];

/// Source for generated kernels: the prelude and [`GENERATED_DEPS`], templates only
/// (`RX_GENERATED` skips the library's own instantiations).
pub fn generated_source() -> String {
    let mut s = String::from("#define RX_GENERATED 1\n");
    s.push_str(&source_of(|name| GENERATED_DEPS.contains(&name)));
    s
}

fn source_of(keep: impl Fn(&str) -> bool) -> String {
    let mut s = String::from(PRELUDE);
    for (name, src) in SOURCES.iter().filter(|(name, _)| keep(name)) {
        s.push_str(&format!("\n// ===== {name} =====\n"));
        s.push_str(src);
    }
    s
}

/// Max rank supported by the strided elementwise kernels.
pub const MAX_DIMS: usize = 8;

/// Strided layout of one input over a contiguous output. Mirrors `RxLayout1` in
/// elementwise.metal; [`Layout1::to_bytes`] produces the exact MSL byte layout.
#[derive(Copy, Clone, Debug, Default)]
pub struct Layout1 {
    pub a_strides: [i64; MAX_DIMS],
    pub shape: [u32; MAX_DIMS],
    pub a_off: i64,
    pub ndim: u32,
    pub n: u32,
}

/// Strided layouts of two inputs over a contiguous output. Mirrors `RxLayout2`.
#[derive(Copy, Clone, Debug, Default)]
pub struct Layout2 {
    pub a_strides: [i64; MAX_DIMS],
    pub b_strides: [i64; MAX_DIMS],
    pub shape: [u32; MAX_DIMS],
    pub a_off: i64,
    pub b_off: i64,
    pub ndim: u32,
    pub n: u32,
}

/// Strided layouts of three inputs over a contiguous output (`where`). Mirrors `RxLayout3`.
#[derive(Copy, Clone, Debug, Default)]
pub struct Layout3 {
    pub a_strides: [i64; MAX_DIMS],
    pub b_strides: [i64; MAX_DIMS],
    pub c_strides: [i64; MAX_DIMS],
    pub shape: [u32; MAX_DIMS],
    pub a_off: i64,
    pub b_off: i64,
    pub c_off: i64,
    pub ndim: u32,
    pub n: u32,
}

impl Layout3 {
    pub const MSL_SIZE: usize = 256;
    pub fn to_bytes(&self) -> Vec<u8> {
        Bytes(Vec::with_capacity(Self::MSL_SIZE))
            .i64s(&self.a_strides)
            .i64s(&self.b_strides)
            .i64s(&self.c_strides)
            .u32s(&self.shape)
            .i64s(&[self.a_off, self.b_off, self.c_off])
            .u32s(&[self.ndim, self.n])
            .0
    }
}

/// Field-by-field native-endian serialisation (no `unsafe` struct reinterpretation).
/// Field order and widths follow the MSL structs, which have no padding.
struct Bytes(Vec<u8>);
impl Bytes {
    fn i64s(mut self, v: &[i64]) -> Self {
        v.iter().for_each(|x| self.0.extend_from_slice(&x.to_ne_bytes()));
        self
    }
    fn u32s(mut self, v: &[u32]) -> Self {
        v.iter().for_each(|x| self.0.extend_from_slice(&x.to_ne_bytes()));
        self
    }
}

impl Layout1 {
    pub const MSL_SIZE: usize = 112;
    pub fn to_bytes(&self) -> Vec<u8> {
        Bytes(Vec::with_capacity(Self::MSL_SIZE))
            .i64s(&self.a_strides)
            .u32s(&self.shape)
            .i64s(&[self.a_off])
            .u32s(&[self.ndim, self.n])
            .0
    }
}

impl Layout2 {
    pub const MSL_SIZE: usize = 184;
    pub fn to_bytes(&self) -> Vec<u8> {
        Bytes(Vec::with_capacity(Self::MSL_SIZE))
            .i64s(&self.a_strides)
            .i64s(&self.b_strides)
            .u32s(&self.shape)
            .i64s(&[self.a_off, self.b_off])
            .u32s(&[self.ndim, self.n])
            .0
    }
}

/// Matmul operand layout. Mirrors `RxMatmulParams` in matmul.metal.
#[derive(Copy, Clone, Debug, Default)]
pub struct MatmulParams {
    pub a_rs: i64,
    pub a_cs: i64,
    pub a_bs: i64,
    pub a_off: i64,
    pub b_rs: i64,
    pub b_cs: i64,
    pub b_bs: i64,
    pub b_off: i64,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub batch: u32,
}

impl MatmulParams {
    pub const MSL_SIZE: usize = 80;
    /// Tiled matmul geometry (`RxMmBig` in matmul.metal): each threadgroup of
    /// THREADS_X x THREADS_Y threads covers a TILE_M x TILE_N block of outputs.
    pub const TILE_M: usize = 64;
    pub const TILE_N: usize = 64;
    pub const THREADS_X: usize = 16;
    pub const THREADS_Y: usize = 8;
    /// The small configuration (`RxMmSmall`, the `qmatmul_small*` kernels).
    pub const SMALL_TILE_M: usize = 32;
    pub const SMALL_TILE_N: usize = 64;
    pub const SMALL_THREADS_X: usize = 16;
    pub const SMALL_THREADS_Y: usize = 8;
    /// The dense matrix-vector schedule (`RxMv` in matvec.metal): each threadgroup of
    /// MV_THREADS threads (MV_COLS consumers, then the producers) covers MV_COLS output
    /// columns and every row (M <= MV_MAX_M).
    pub const MV_COLS: usize = 32;
    pub const MV_THREADS: usize = 288;
    pub const MV_MAX_M: usize = 4;
    /// Columns per threadgroup of `matvec1n` (`RxMvCfg<T, 8, ..>`; same MV_THREADS).
    pub const MV_NARROW_COLS: usize = 8;
    pub fn to_bytes(&self) -> Vec<u8> {
        Bytes(Vec::with_capacity(Self::MSL_SIZE))
            .i64s(&[self.a_rs, self.a_cs, self.a_bs, self.a_off, self.b_rs, self.b_cs, self.b_bs, self.b_off])
            .u32s(&[self.m, self.n, self.k, self.batch])
            .0
    }
}

/// Fused attention parameters. Mirrors `RxAttnParams` in attention.metal.
/// `BOUND_GROUPS` is RX_ATTN_BOUND_TG (threadgroups of the causal-skip predicate).
#[derive(Copy, Clone, Debug, Default)]
pub struct AttnParams {
    pub b: u32,
    pub h: u32,
    pub hkv: u32,
    pub tq: u32,
    pub tk: u32,
    pub d: u32,
    pub offset: u32,
    pub window: u32,
    pub masked: u32,
    /// Already rounded to the dtype (R(scale)).
    pub scale: f32,
    /// Elements between consecutive KV heads of K and V (>= tk * d; > when K/V are views of
    /// a larger cache buffer). Batch stride is hkv * kv_hs.
    pub kv_hs: u32,
}

impl AttnParams {
    pub const MSL_SIZE: usize = 44;
    pub const BOUND_GROUPS: usize = 256;
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut b = Bytes(Vec::with_capacity(Self::MSL_SIZE))
            .u32s(&[self.b, self.h, self.hkv, self.tq, self.tk, self.d, self.offset, self.window, self.masked])
            .0;
        b.extend_from_slice(&self.scale.to_ne_bytes());
        b.extend_from_slice(&self.kv_hs.to_ne_bytes());
        b
    }
}

/// KV-cache attention parameters. Mirrors `RxKvParams` in kvcache.metal.
#[derive(Copy, Clone, Debug, Default)]
pub struct KvParams {
    pub b: u32,
    pub h: u32,
    pub hkv: u32,
    pub tq: u32,
    pub d: u32,
    /// Position of query row 0.
    pub offset: u32,
    pub sinks: u32,
    /// 0: unlimited.
    pub window: u32,
    /// 0: position j at row j.
    pub ring: u32,
    /// Scratch row stride (most visible keys of a dispatched row).
    pub tk: u32,
    /// This dispatch covers query rows `i0 .. i0 + c` of every head.
    pub i0: u32,
    pub c: u32,
    /// Already rounded to the dtype.
    pub scale: f32,
    /// Storage elements between KV heads.
    pub kv_hs: u32,
    /// Storage elements per position row.
    pub row_len: u32,
    /// Quantised: values per group.
    pub group: u32,
    /// Ring 0: position j >= sinks is at row j - shift (a gathered key range).
    pub shift: u32,
    /// `kv_softmax_dots`: keys per row of the dot-product matrix.
    pub nu: u32,
    /// First row of this pass within the dispatch's `[b, h, c]` rows (the scratch holds rows
    /// `r0 ..`; docs/FP_CONTRACT_ATTENTION_SCRATCH.md).
    pub r0: u32,
}

impl KvParams {
    pub const MSL_SIZE: usize = 76;
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut b = Bytes(Vec::with_capacity(Self::MSL_SIZE))
            .u32s(&[self.b, self.h, self.hkv, self.tq, self.d, self.offset, self.sinks, self.window, self.ring, self.tk, self.i0, self.c])
            .0;
        b.extend_from_slice(&self.scale.to_ne_bytes());
        Bytes(b).u32s(&[self.kv_hs, self.row_len, self.group, self.shift, self.nu, self.r0]).0
    }
}

/// Gathered (mixture-of-experts) matmul parameters. Mirrors `RxGatherParams` in moe.metal.
/// x [t, kk, k] by strides; dense W by expert / output-column / contraction strides.
#[derive(Copy, Clone, Debug, Default)]
pub struct GatherParams {
    pub x_ts: i64,
    pub x_js: i64,
    pub x_cs: i64,
    pub x_off: i64,
    pub w_es: i64,
    pub w_ns: i64,
    pub w_ks: i64,
    pub w_off: i64,
    pub t: u32,
    pub kk: u32,
    pub n: u32,
    pub k: u32,
    pub e: u32,
    pub idx_off: u32,
    pub max_items: u32,
    /// Kernel-specific word (`gather_gguf_qmatvec_swiglu`: the bits of -1.0).
    pub aux: u32,
}

impl GatherParams {
    pub const MSL_SIZE: usize = 96;
    pub fn to_bytes(&self) -> Vec<u8> {
        Bytes(Vec::with_capacity(Self::MSL_SIZE))
            .i64s(&[self.x_ts, self.x_js, self.x_cs, self.x_off, self.w_es, self.w_ns, self.w_ks, self.w_off])
            .u32s(&[self.t, self.kk, self.n, self.k, self.e, self.idx_off, self.max_items, self.aux])
            .0
    }
}

/// Flash-attention per-dispatch constants beyond [`AttnParams`]. Mirrors `RxFlashParams` in
/// flash_attention.metal.
#[derive(Copy, Clone, Debug, Default)]
pub struct FlashParams {
    /// Decode: segment partials per row (the dispatched segments). Prefill: ceil(tk / SEGMENT).
    pub nseg: u32,
    /// 0: write segment partials (decode, nseg > 1); 1: final output; 2: prefill running every
    /// segment (a test knob, same bits).
    pub mode: u32,
    /// KV cache (docs/FP_CONTRACT_FLASH_KV.md): attention sinks S (0 without a cache).
    pub sinks: u32,
    /// KV cache: ring rows R (0: position j at row j).
    pub ring: u32,
    /// Decode: dispatched segment x is segment x when x < nsk, else `wseg + x - nsk` (the sink
    /// segments, then the window's); 0, 0 dispatch every segment.
    pub nsk: u32,
    pub wseg: u32,
    /// K/V storage elements per key row: D, or a packed quantised row's u32 words.
    pub row_len: u32,
    /// Packed 8-bit rows: values per group (0 otherwise).
    pub group: u32,
}

impl FlashParams {
    pub const MSL_SIZE: usize = 32;
    pub fn to_bytes(&self) -> Vec<u8> {
        Bytes(Vec::with_capacity(Self::MSL_SIZE)).u32s(&[self.nseg, self.mode, self.sinks, self.ring, self.nsk, self.wseg, self.row_len, self.group]).0
    }
}

/// Gated-delta-rule dimensions. Mirrors `RxGdrParams` in linear_attention.metal.
#[derive(Copy, Clone, Debug, Default)]
pub struct GdrParams {
    pub b: u32,
    pub t: u32,
    pub hk: u32,
    pub hv: u32,
    pub dk: u32,
    pub dv: u32,
}

impl GdrParams {
    pub const MSL_SIZE: usize = 24;
    pub fn to_bytes(&self) -> Vec<u8> {
        Bytes(Vec::with_capacity(Self::MSL_SIZE)).u32s(&[self.b, self.t, self.hk, self.hv, self.dk, self.dv]).0
    }
}

/// Threads per threadgroup for every dispatch (and the reduction tree's fixed width).
pub const THREADGROUP: usize = reference::reduce::TG;

/// Elements per RMSNorm loop step and thread (`RX_NORM_U` in norm.metal).
pub const NORM_UNROLL: usize = 4;

/// Threads per flash-attention prefill threadgroup (`RX_FT_NT` in flash_attention.metal).
pub const FLASH_PREFILL_THREADS: usize = 256;
/// The same for f32 queries over f32 K/V with head dim <= 128 (`RX_FT_NT_F32`; a 16-bit KV
/// store under f32 queries takes `FLASH_PREFILL_THREADS`, rustmlx's `flash::prefill_threads`).
pub const FLASH_PREFILL_THREADS_F32: usize = 128;
/// Query rows per flash-attention prefill threadgroup (`RX_FT_R`).
pub const FLASH_PREFILL_ROWS: usize = 16;
// pipeline creation guarantees THREADGROUP threads (`Context::pipeline`)
const _: () = assert!(FLASH_PREFILL_THREADS <= THREADGROUP && FLASH_PREFILL_THREADS_F32 <= THREADGROUP);

/// Longest row a row kernel (sum/mean/max/argmax, softmax, RMSNorm, LayerNorm; plain or a
/// fused head) accepts. Row indices are 32-bit: a thread forms `i0 + k * RX_TG` (k <
/// `RX_NORM_U`) and the next `i0 + RX_TG * RX_NORM_U` from an `i0 < n`, so a longer row
/// would wrap (reading the wrong elements, or never ending the loop).
pub const MAX_ROW: usize = u32::MAX as usize - THREADGROUP * NORM_UNROLL;

/// A row length as the row kernels' `uint n`; `Unsupported` beyond [`MAX_ROW`].
pub fn row_len(row: usize) -> metal::Result<u32> {
    match u32::try_from(row) {
        Ok(n) if row <= MAX_ROW => Ok(n),
        _ => Err(metal::Error::Unsupported(format!("row length {row} beyond {MAX_ROW} (32-bit row indices)"))),
    }
}

/// The ids of the contexts alive now (`Context::id`; removed when a context drops).
fn live_contexts() -> std::sync::MutexGuard<'static, std::collections::BTreeSet<u64>> {
    static LIVE: Mutex<std::collections::BTreeSet<u64>> = Mutex::new(std::collections::BTreeSet::new());
    LIVE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether the context with this id (`Context::id`) is still alive: state cached per context
/// (rustmlx's plans) can be dropped once it is not.
pub fn context_alive(id: u64) -> bool {
    live_contexts().contains(&id)
}

/// Run by every `Context` drop with its id (`on_context_drop`).
static CONTEXT_DROPPED: std::sync::OnceLock<fn(u64)> = std::sync::OnceLock::new();

/// Register `f` to run with a context's id when it drops (once per process; later calls are
/// ignored): rustmlx drops that context's cached plans, which hold its pipelines.
pub fn on_context_drop(f: fn(u64)) {
    let _ = CONTEXT_DROPPED.set(f);
}

impl Drop for Context {
    fn drop(&mut self) {
        live_contexts().remove(&self.id);
        if let Some(f) = CONTEXT_DROPPED.get() {
            f(self.id);
        }
    }
}

/// Device + queue + compiled library + pipeline cache.
pub struct Context {
    pub device: Device,
    pub queue: CommandQueue,
    pub library: Library,
    /// The device's largest buffer in bytes (`maxBufferLength`), read once.
    pub max_buffer_length: usize,
    pipelines: Mutex<HashMap<String, Arc<ComputePipeline>>>,
    /// Generated (fused) kernels, compiled and failed (`generated`). Context-global.
    generated: Mutex<generated::Generated>,
    generated_hits: std::sync::atomic::AtomicUsize,
    generated_misses: std::sync::atomic::AtomicUsize,
    /// The fold mutant this library was built with: 0 (the definition) except in a
    /// [`Context::new_fold_mutant`] context.
    fold_mutant: u32,
    /// unique per context (`Context::id`)
    id: u64,
}

/// Fold mutants of the quantised matmul family (`RX_MUTANT` 1..=FOLD_MUTANTS in matmul.metal
/// and quant.metal), for mutation testing only (docs/MUTATION.md).
#[doc(hidden)]
pub const FOLD_MUTANTS: u32 = 6;

/// The sources of a fold-mutant library: the quantised matmul family's kernels (affine, GGUF,
/// MoE) and what they build on, plus the elementwise casts and copies of their inputs. Less
/// than the whole library, so the six mutant libraries compile faster.
const FOLD_MUTANT_SOURCES: &[&str] =
    &["dtype.metal", "math.metal", "reduce.metal", "matmul.metal", "matvec.metal", "quant.metal", "gguf.metal", "elementwise.metal", "sort.metal", "moe.metal", "gguf_moe.metal"];

impl Context {
    pub fn new() -> Result<Self> {
        Self::with_library_source(&full_source(), 0)
    }

    /// **Test-only** (mutation testing, docs/MUTATION.md): a separate context, with its own
    /// queue and pipeline cache, whose library is compiled with `#define RX_MUTANT mutant`
    /// (1..=[`FOLD_MUTANTS`]), so the quantised matmul family's kernels compute a known-wrong
    /// fold. Its library holds only the family's sources (`FOLD_MUTANT_SOURCES`): a graph
    /// needing another kernel fails with a missing-function error. Nothing in the runtime
    /// constructs one; the process context ([`Context::new`]) never defines `RX_MUTANT`, so its
    /// kernels are the definition.
    #[doc(hidden)]
    pub fn new_fold_mutant(mutant: u32) -> Result<Self> {
        if !(1..=FOLD_MUTANTS).contains(&mutant) {
            return Err(Error::InvalidArgument(format!("fold mutant {mutant} not in 1..={FOLD_MUTANTS}")));
        }
        let src = source_of(|name| FOLD_MUTANT_SOURCES.contains(&name));
        Self::with_library_source(&format!("#define RX_MUTANT {mutant}\n{src}"), mutant)
    }

    /// The fold mutant of this context's library (0: the definition).
    #[doc(hidden)]
    pub fn fold_mutant(&self) -> u32 {
        self.fold_mutant
    }

    fn with_library_source(source: &str, fold_mutant: u32) -> Result<Self> {
        let device = Device::system_default()?;
        let queue = device.new_command_queue()?;
        let library = device.new_library_with_source(source, &CompileOptions::bit_exact()?)?;
        let max_buffer_length = device.max_buffer_length();
        Ok(Context {
            device,
            queue,
            library,
            max_buffer_length,
            pipelines: Mutex::new(HashMap::new()),
            generated: Mutex::new(generated::Generated::default()),
            generated_hits: std::sync::atomic::AtomicUsize::new(0),
            generated_misses: std::sync::atomic::AtomicUsize::new(0),
            fold_mutant,
            id: {
                static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                let id = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                live_contexts().insert(id);
                id
            },
        })
    }

    /// Compile an ad-hoc source with explicit options (used by probes).
    pub fn library_from(&self, src: &str, opts: &CompileOptions) -> Result<Library> {
        self.device.new_library_with_source(src, opts)
    }

    /// Cached pipeline for `name`. Rejects pipelines that violate the dispatch contract
    /// (SIMD width 32, at least 256 threads per threadgroup).
    pub fn pipeline(&self, name: &str) -> Result<Arc<ComputePipeline>> {
        // A poisoned lock only means another thread panicked mid-insert; the map itself
        // is always in a consistent state, so recover it.
        let mut map = self.pipelines.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(p) = map.get(name) {
            return Ok(p.clone());
        }
        let p = Arc::new(self.device.new_compute_pipeline(&self.library.function(name)?)?);
        if p.thread_execution_width() != 32 {
            return Err(Error::Unsupported(format!("{name}: SIMD width {} != 32 (contract assumes 32)", p.thread_execution_width())));
        }
        if p.max_total_threads_per_threadgroup() < THREADGROUP {
            return Err(Error::Unsupported(format!(
                "{name}: max {} threads/threadgroup < {THREADGROUP} required",
                p.max_total_threads_per_threadgroup()
            )));
        }
        map.insert(name.to_string(), p.clone());
        Ok(p)
    }

    pub fn buffer<T: Pod>(&self, data: &[T]) -> Result<Buffer> {
        self.device.new_buffer_with_data(data, ResourceOptions::SHARED)
    }

    pub fn empty<T: Pod>(&self, len: usize) -> Result<Buffer> {
        self.device.new_buffer(len * size_of::<T>(), ResourceOptions::SHARED)
    }

    /// Run `encode` in a fresh command buffer + compute encoder, then commit and wait.
    pub fn run(&self, encode: impl FnOnce(&ComputeEncoder) -> Result<()>) -> Result<()> {
        autorelease_pool(|| {
            let cb = self.queue.command_buffer()?;
            let enc = cb.compute_encoder()?;
            let r = encode(&enc);
            enc.end_encoding();
            r?;
            cb.commit_and_wait()
        })
    }

    /// One 1-D elementwise dispatch: buffers bound at 0.., then `n` as a u32 constant.
    pub fn run_elementwise(&self, kernel: &str, bufs: &[&Buffer], n: usize) -> Result<()> {
        let pso = self.pipeline(kernel)?;
        let n32 = u32::try_from(n).map_err(|_| Error::InvalidArgument(format!("n = {n} exceeds u32")))?;
        self.run(|enc| {
            enc.set_pipeline(&pso);
            for (i, b) in bufs.iter().enumerate() {
                enc.set_buffer(i, b, 0);
            }
            enc.set_value(bufs.len(), n32);
            enc.dispatch_threads(MTLSize::x(n.max(1)), MTLSize::x(THREADGROUP));
            Ok(())
        })
    }

    /// y[i] = op(a[i]) or op(a[i], b[i]) for f32 vectors of equal length.
    pub fn map_f32(&self, kernel: &str, inputs: &[&[f32]]) -> Result<Vec<f32>> {
        let n = inputs.first().ok_or_else(|| Error::InvalidArgument("map_f32: no inputs".into()))?.len();
        if let Some(bad) = inputs.iter().find(|x| x.len() != n) {
            return Err(Error::InvalidArgument(format!("map_f32: input lengths differ ({} vs {n})", bad.len())));
        }
        let ins = inputs.iter().map(|x| self.buffer(x)).collect::<Result<Vec<_>>>()?;
        let out = self.empty::<f32>(n)?;
        let mut refs: Vec<&Buffer> = ins.iter().collect();
        refs.push(&out);
        self.run_elementwise(kernel, &refs, n)?;
        out.to_vec(0, n)
    }

    /// Sum each row of a [rows, n] matrix with the fixed reduction tree.
    pub fn sum_rows_f32(&self, x: &[f32], rows: usize) -> Result<Vec<f32>> {
        if rows == 0 || !x.len().is_multiple_of(rows) {
            return Err(Error::InvalidArgument(format!("sum_rows_f32: {} elements not divisible into {rows} rows", x.len())));
        }
        let n = u32::try_from(x.len() / rows).map_err(|_| Error::InvalidArgument("sum_rows_f32: row length exceeds u32".into()))?;
        let pso = self.pipeline("sum_rows_f32")?;
        let xb = self.buffer(x)?;
        let yb = self.empty::<f32>(rows)?;
        self.run(|enc| {
            enc.set_pipeline(&pso);
            enc.set_buffer(0, &xb, 0);
            enc.set_buffer(1, &yb, 0);
            enc.set_value(2, n);
            enc.set_value(3, 0u32); // x_off
            // threadgroup size is part of the op spec: exactly reference::reduce::TG
            enc.dispatch_threadgroups(MTLSize::x(rows), MTLSize::x(THREADGROUP));
            Ok(())
        })?;
        yb.to_vec(0, rows)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Review finding: a row near 2^32 wrapped the RMSNorm loop's 32-bit indices. The guard's
    /// bound matches the MSL constants it is derived from, accepts up to it and refuses past it.
    #[test]
    fn row_lengths_past_the_32_bit_index_bound_are_refused() {
        let norm = SOURCES.iter().find(|(n, _)| *n == "norm.metal").map(|(_, s)| *s).unwrap();
        assert!(norm.contains(&format!("#define RX_NORM_U {NORM_UNROLL}\n")), "norm.metal's RX_NORM_U is not NORM_UNROLL");
        let reduce = SOURCES.iter().find(|(n, _)| *n == "reduce.metal").map(|(_, s)| *s).unwrap();
        assert!(reduce.contains(&format!("constexpr uint RX_TG = {THREADGROUP};")), "reduce.metal's RX_TG is not THREADGROUP");
        let flash = SOURCES.iter().find(|(n, _)| *n == "flash_attention.metal").map(|(_, s)| *s).unwrap();
        // the flash prefill tile: the defines the host constants mirror, and every instantiation
        // (named from the same defines, so the host's names match)
        for (def, v) in [("RX_FT_NT", FLASH_PREFILL_THREADS), ("RX_FT_NT_F32", FLASH_PREFILL_THREADS_F32), ("RX_FT_R", FLASH_PREFILL_ROWS)] {
            assert!(flash.contains(&format!("#define {def} {v}\n")) || flash.contains(&format!("#define {def} {v} ")), "flash_attention.metal's {def} is not {v}");
        }
        for inst in ["RX_INST_FLASH(f32, RxF32, RX_FT_NT_F32)", "RX_INST_FLASH(f16, RxF16, RX_FT_NT)", "RX_INST_FLASH(bf16, RxBF16, RX_FT_NT)"] {
            assert!(flash.contains(inst), "missing {inst}");
        }
        // dense ("") and packed 8-bit ("_q8") K/V readers, both named from the same defines
        assert!(flash.contains(r#""flash_prefill" Q "_r" RX_FT_STR(RX_FT_R) "_t" RX_FT_STR(NT1) "_d1_" #TN, flash_prefill, T, KS, 1, NT1)"#), "d1 prefill names");
        assert!(flash.contains(r#""flash_prefill" Q "_r" RX_FT_STR(RX_FT_R) "_t" RX_FT_STR(RX_FT_NT) "_d2_" #TN, flash_prefill, T, KS, 2, RX_FT_NT)"#), "d2 prefill names");
        assert!(flash.contains(r#"RX_INST_FLASH_KS(TN, "", T, RxFlDense<T>, NT1)"#) && flash.contains(r#"RX_INST_FLASH_KS(TN, "_q8", T, RxFlQ8<T>, NT1)"#), "K/V readers");
        // a 16-bit KV store under f32 activations takes the 256-thread tile (flash.rs, measured)
        for kv in ["f16", "bf16"] {
            let inst = format!(r#"RX_INST_FLASH_KS(f32_kv{kv}, "", RxF32, RxFlDenseF32Kv{}, RX_FT_NT)"#, kv.to_uppercase());
            assert!(flash.contains(&inst), "missing {inst}");
        }
        // the last index a thread forms from i0 < n stays below 2^32
        assert!(MAX_ROW - 1 + THREADGROUP * NORM_UNROLL <= u32::MAX as usize);
        assert_eq!(row_len(1), Ok(1));
        assert_eq!(row_len(MAX_ROW), Ok(MAX_ROW as u32));
        for bad in [MAX_ROW + 1, u32::MAX as usize, u32::MAX as usize + 1] {
            assert!(matches!(row_len(bad), Err(metal::Error::Unsupported(_))), "{bad}");
        }
    }

    /// The Rust serialisation must match the sizes the MSL compiler assigns.
    #[test]
    fn layout_bytes_match_msl_struct_sizes() {
        let ctx = Context::new().unwrap();
        let y = ctx.empty::<u32>(3).unwrap();
        ctx.run_elementwise("layout_sizes", &[&y], 1).unwrap();
        let sizes: Vec<u32> = y.to_vec(0, 3).unwrap();
        assert_eq!(sizes, vec![Layout1::MSL_SIZE as u32, Layout2::MSL_SIZE as u32, Layout3::MSL_SIZE as u32]);
        assert_eq!(Layout3::default().to_bytes().len(), Layout3::MSL_SIZE);
        assert_eq!(Layout1::default().to_bytes().len(), Layout1::MSL_SIZE);
        assert_eq!(Layout2::default().to_bytes().len(), Layout2::MSL_SIZE);
        let y = ctx.empty::<u32>(1).unwrap();
        ctx.run_elementwise("matmul_params_size", &[&y], 1).unwrap();
        assert_eq!(y.to_vec::<u32>(0, 1).unwrap(), vec![MatmulParams::MSL_SIZE as u32]);
        assert_eq!(MatmulParams::default().to_bytes().len(), MatmulParams::MSL_SIZE);
        ctx.run_elementwise("attn_params_size", &[&y], 1).unwrap();
        assert_eq!(y.to_vec::<u32>(0, 1).unwrap(), vec![AttnParams::MSL_SIZE as u32]);
        assert_eq!(AttnParams::default().to_bytes().len(), AttnParams::MSL_SIZE);
        ctx.run_elementwise("gather_params_size", &[&y], 1).unwrap();
        assert_eq!(y.to_vec::<u32>(0, 1).unwrap(), vec![GatherParams::MSL_SIZE as u32]);
        assert_eq!(GatherParams::default().to_bytes().len(), GatherParams::MSL_SIZE);
        ctx.run_elementwise("kv_params_size", &[&y], 1).unwrap();
        assert_eq!(y.to_vec::<u32>(0, 1).unwrap(), vec![KvParams::MSL_SIZE as u32]);
        assert_eq!(KvParams::default().to_bytes().len(), KvParams::MSL_SIZE);
    }

    /// Binds `bytes` as the kernel's constant struct and returns what it echoes: the MSL
    /// `sizeof`, then every field in MSL declaration order.
    fn echo(ctx: &Context, kernel: &str, bytes: &[u8], fields: usize) -> Vec<u32> {
        let pso = ctx.pipeline(kernel).unwrap();
        let y = ctx.empty::<u32>(1 + fields).unwrap();
        ctx.run(|enc| {
            enc.set_pipeline(&pso);
            enc.set_bytes(0, bytes);
            enc.set_buffer(1, &y, 0);
            enc.dispatch_threads(MTLSize::x(1), MTLSize::x(1));
            Ok(())
        })
        .unwrap();
        y.to_vec(0, 1 + fields).unwrap()
    }

    /// Size and field order of the all-`u32` structs: distinct values per field, so a reordered,
    /// inserted or dropped field on either side changes the echo.
    #[test]
    fn flash_and_gdr_params_match_msl_layout() {
        let ctx = Context::new().unwrap();
        let f = FlashParams { nseg: 11, mode: 22, sinks: 33, ring: 44, nsk: 55, wseg: 66, row_len: 77, group: 88 };
        assert_eq!(f.to_bytes().len(), FlashParams::MSL_SIZE);
        assert_eq!(echo(&ctx, "flash_params_layout", &f.to_bytes(), 8), vec![FlashParams::MSL_SIZE as u32, 11, 22, 33, 44, 55, 66, 77, 88]);
        let g = GdrParams { b: 1, t: 2, hk: 3, hv: 4, dk: 5, dv: 6 };
        assert_eq!(g.to_bytes().len(), GdrParams::MSL_SIZE);
        assert_eq!(echo(&ctx, "gdr_params_layout", &g.to_bytes(), 6), vec![GdrParams::MSL_SIZE as u32, 1, 2, 3, 4, 5, 6]);
    }
}
