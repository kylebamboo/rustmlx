//! Metal kernels + dispatch. Every kernel here has a bit-exact twin in the `reference` crate.

#![deny(unsafe_code)]

use metal::*;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

pub use metal;

mod archive;
mod domains;
mod generated;
mod params;
pub mod probe;
use archive::{open_pipeline_archive, schedule_background_archive_flush};
pub use generated::{CacheEntry, ENV_RETRY_EVALS, Environment, GeneratedStats, GeneratedStatus};
pub use params::{AttnParams, FlashParams, GatherParams, GdrParams, KvParams, Mamba2Params, Layout1, Layout2, Layout3, MAX_DIMS, MatmulParams, MlaAttnParams, QsaAttnParams, QsaSelectParams, RelSinkAttnParams};

pub const PRELUDE: &str = include_str!("msl/prelude.metal");
pub(crate) const FAST_PRELUDE: &str = include_str!("msl/fast/prelude_t1.metal");

/// Isolated Tier T1 fast shader sources (`msl/fast/*.metal`). Never included in `SOURCES`,
/// `full_source()`, or `generated_source()`.
pub(crate) const FAST_SOURCES: &[(&str, &str)] = &[
    ("dense_matmul_t1.metal", include_str!("msl/fast/dense_matmul_t1.metal")),
    ("dense_mv_t1.metal", include_str!("msl/fast/dense_mv_t1.metal")),
    ("gguf_policies_t1.metal", include_str!("msl/fast/gguf_policies_t1.metal")),
    ("gguf_iq3_t1.metal", include_str!("msl/fast/gguf_iq3_t1.metal")),
    ("gguf_iq2_t1.metal", include_str!("msl/fast/gguf_iq2_t1.metal")),
    ("gguf_iq2s_t1.metal", include_str!("msl/fast/gguf_iq2s_t1.metal")),
    ("gguf_fp4_t1.metal", include_str!("msl/fast/gguf_fp4_t1.metal")),
    ("gguf_lowbit_t1.metal", include_str!("msl/fast/gguf_lowbit_t1.metal")),
    ("gguf_mm_t1.metal", include_str!("msl/fast/gguf_mm_t1.metal")),
    ("gguf_qmv_t1.metal", include_str!("msl/fast/gguf_qmv_t1.metal")),
    ("gguf_q4k_t1.metal", include_str!("msl/fast/gguf_q4k_t1.metal")),
    ("gguf_q5k_t1.metal", include_str!("msl/fast/gguf_q5k_t1.metal")),
    ("gguf_q6k_t1.metal", include_str!("msl/fast/gguf_q6k_t1.metal")),
    ("gguf_q40_t1.metal", include_str!("msl/fast/gguf_q40_t1.metal")),
    ("moe_mm_t1.metal", include_str!("msl/fast/moe_mm_t1.metal")),
    ("moe_qmv_t1.metal", include_str!("msl/fast/moe_qmv_t1.metal")),
    ("moe_bucket_qmv_t1.metal", include_str!("msl/fast/moe_bucket_qmv_t1.metal")),
    ("flash_attn_t1.metal", include_str!("msl/fast/flash_attn_t1.metal")),
    ("flash_attn_wide_t1.metal", include_str!("msl/fast/flash_attn_wide_t1.metal")),
    ("flash_attn_mla_t1.metal", include_str!("msl/fast/flash_attn_mla_t1.metal")),
    ("flash_decode_t1.metal", include_str!("msl/fast/flash_decode_t1.metal")),
    ("decode_pv_splitk_t1.metal", include_str!("msl/fast/decode_pv_splitk_t1.metal")),
    ("qsa_attn_t1.metal", include_str!("msl/fast/qsa_attn_t1.metal")),
    ("rel_sink_attn_t1.metal", include_str!("msl/fast/rel_sink_attn_t1.metal")),
    ("shortconv_t1.metal", include_str!("msl/fast/shortconv_t1.metal")),
    ("norm_t1.metal", include_str!("msl/fast/norm_t1.metal")),
    ("mla_attn_t1.metal", include_str!("msl/fast/mla_attn_t1.metal")),
    ("mla_prefill_t1.metal", include_str!("msl/fast/mla_prefill_t1.metal")),
    ("mla_decode_mm_t1.metal", include_str!("msl/fast/mla_decode_mm_t1.metal")),
    ("mhc_t1.metal", include_str!("msl/fast/mhc_t1.metal")),
    ("kda_t1.metal", include_str!("msl/fast/kda_t1.metal")),
];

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
    ("flash_attention_prefill.metal", include_str!("msl/flash_attention_prefill.metal")),
    ("quant.metal", include_str!("msl/quant.metal")),
    ("gguf.metal", include_str!("msl/gguf.metal")),
    ("gguf_qmv.metal", include_str!("msl/gguf_qmv.metal")),
    ("elementwise.metal", include_str!("msl/elementwise.metal")),
    ("random.metal", include_str!("msl/random.metal")),
    ("sort.metal", include_str!("msl/sort.metal")),
    ("moe.metal", include_str!("msl/moe.metal")),
    ("moe_grad.metal", include_str!("msl/moe_grad.metal")),
    ("gguf_moe.metal", include_str!("msl/gguf_moe.metal")),
    ("gguf_iq3.metal", include_str!("msl/gguf_iq3.metal")),
    ("gguf_iq2.metal", include_str!("msl/gguf_iq2.metal")),
    ("gguf_iq2s.metal", include_str!("msl/gguf_iq2s.metal")),
    ("gguf_fp4.metal", include_str!("msl/gguf_fp4.metal")),
    ("gguf_iq1.metal", include_str!("msl/gguf_iq1.metal")),
    ("linear_attention.metal", include_str!("msl/linear_attention.metal")),
    ("gdn_decode.metal", include_str!("msl/gdn_decode.metal")),
    ("linear_attention_grad.metal", include_str!("msl/linear_attention_grad.metal")),
    ("mamba2.metal", include_str!("msl/mamba2.metal")),
    ("kvcache.metal", include_str!("msl/kvcache.metal")),
    ("qsa_select.metal", include_str!("msl/qsa_select.metal")),
    ("qsa_attention.metal", include_str!("msl/qsa_attention.metal")),
    ("rel_sink_attention.metal", include_str!("msl/rel_sink_attention.metal")),
    ("mla_attention.metal", include_str!("msl/mla_attention.metal")),
    ("probe.metal", include_str!("msl/probe.metal")),
];

pub fn full_source() -> String {
    source_of(|_| true)
}

/// The library sources generated (fused) kernels build on: dtype helpers, transcendentals,
/// the reduction tree and row bodies (reductions, RMSNorm), the tiled matmul core, and the elementwise op structs
/// (`rx_flush`, `RxAdd`, ...). Generated kernels compile against these only, not the whole
/// library: the same code, about a third of the source (2-3x less front-end compile time
/// per new fused pattern; docs/PERFORMANCE.md, "Performance analysis").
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
/// Query rows per flash-attention prefill threadgroup for head dims 257..=512 (`RX_FT_R_WIDE`;
/// `FLASH_PREFILL_THREADS` threads, one 128-key chunk per segment: a 16-row q tile of 512 dims
/// would fill the 32 KiB of threadgroup memory on its own).
pub const FLASH_PREFILL_ROWS_WIDE: usize = 8;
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
        let last_live = {
            let mut live = live_contexts();
            live.remove(&self.id);
            live.is_empty()
        };
        if last_live {
            self.flush_binary_archive();
        }
        if let Some(f) = CONTEXT_DROPPED.get() {
            f(self.id);
        }
    }
}

type DomainEntry = Result<(Library, Option<Arc<PipelineArchive>>)>;
type DomainCache = Box<[std::sync::OnceLock<DomainEntry>; domains::NUM_DOMAINS]>;

/// Cached Metal hardware matrix-unit capabilities queried once per [`Context`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct GpuCaps {
    /// Apple7+ (M1+): hardware 8x8 `half`/`float` `simdgroup_matrix`.
    pub simdgroup_f16_f32: bool,
    /// Apple9+ (M3/M4+): native hardware 8x8 `bfloat` `simdgroup_matrix`.
    pub simdgroup_bf16: bool,
    /// Apple10 / Metal 4 future tensor-ops hook.
    pub metal4_tensor: bool,
}

impl GpuCaps {
    pub fn probe(device: &Device) -> Self {
        Self {
            simdgroup_f16_f32: device.supports_family(GpuFamily::Apple7),
            simdgroup_bf16: device.supports_family(GpuFamily::Apple9),
            metal4_tensor: device.supports_family(GpuFamily::Apple10)
                && device.supports_family(GpuFamily::Metal4),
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
    /// Hardware matrix-unit capabilities queried once at context creation.
    pub caps: GpuCaps,
    pipelines: Mutex<HashMap<String, Arc<ComputePipeline>>>,
    unarchived_compile: Mutex<()>,
    /// Process-shared persistent `MTLBinaryArchive` cache for `Domain::Core` (when `fold_mutant == 0`).
    binary_archive: Option<Arc<PipelineArchive>>,
    /// Lazily compiled per-domain `MTLLibrary` + sharded `PipelineArchive` slices (`fold_mutant == 0`).
    domain_libs: Option<DomainCache>,
    use_pipeline_cache: bool,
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
const FOLD_MUTANT_SOURCES: &[&str] = &[
    "dtype.metal",
    "math.metal",
    "reduce.metal",
    "matmul.metal",
    "matvec.metal",
    "quant.metal",
    "gguf.metal",
    "gguf_qmv.metal",
    "elementwise.metal",
    "sort.metal",
    "moe.metal",
    "gguf_moe.metal",
];

impl Context {
    pub fn new() -> Result<Self> {
        Self::with_library_source(&domains::Domain::Core.source(false), 0)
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
        let caps = GpuCaps::probe(&device);
        let queue = device.new_command_queue()?;
        let library = device.new_library_with_source(source, &CompileOptions::bit_exact()?)?;
        let max_buffer_length = device.max_buffer_length();
        let use_pipeline_cache = fold_mutant == 0 && std::env::var_os("RUSTMLX_NO_PIPELINE_CACHE").is_none();
        let binary_archive = if use_pipeline_cache {
            open_pipeline_archive(&device, domains::Domain::Core.tag(), source, false)
        } else {
            None
        };
        let domain_libs = if fold_mutant == 0 {
            Some(Box::new(std::array::from_fn(|_| std::sync::OnceLock::new())))
        } else {
            None
        };
        Ok(Context {
            device,
            queue,
            library,
            max_buffer_length,
            caps,
            pipelines: Mutex::new(HashMap::new()),
            unarchived_compile: Mutex::new(()),
            binary_archive,
            domain_libs,
            use_pipeline_cache,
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

    fn library_and_archive_for(&self, name: &str) -> Result<(&Library, Option<&PipelineArchive>)> {
        let Some(slots) = &self.domain_libs else {
            return Ok((&self.library, self.binary_archive.as_deref()));
        };
        let dom = domains::Domain::for_kernel(name);
        if dom == domains::Domain::Core {
            return Ok((&self.library, self.binary_archive.as_deref()));
        }
        let res = slots[dom as usize].get_or_init(|| {
            let is_fast = dom.is_fast();
            let src = dom.source(self.caps.simdgroup_bf16);
            let opts = if is_fast {
                CompileOptions::fast_t1()?
            } else {
                CompileOptions::bit_exact()?
            };
            let lib = self.device.new_library_with_source(&src, &opts)?;
            let arch = if self.use_pipeline_cache {
                open_pipeline_archive(&self.device, dom.tag(), &src, is_fast)
            } else {
                None
            };
            Ok((lib, arch))
        });
        let (lib, arch) = res.as_ref().map_err(Clone::clone)?;
        Ok((lib, arch.as_deref()))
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
        let map = self.pipelines.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(p) = map.get(name) {
            return Ok(p.clone());
        }
        drop(map);
        let (lib, archive) = self.library_and_archive_for(name)?;
        let _serial = if archive.is_none() {
            let g = self.unarchived_compile.lock().unwrap_or_else(|e| e.into_inner());
            let map2 = self.pipelines.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(p) = map2.get(name) {
                return Ok(p.clone());
            }
            drop(map2);
            Some(g)
        } else {
            None
        };
        let p = Arc::new(self.device.new_compute_pipeline_with_archive(&lib.function(name)?, archive)?);
        if archive.is_some_and(|a| a.dirty_count() > 0) {
            schedule_background_archive_flush();
        }
        if p.thread_execution_width() != 32 {
            return Err(Error::Unsupported(format!("{name}: SIMD width {} != 32 (contract assumes 32)", p.thread_execution_width())));
        }
        let min_threads = if domains::Domain::for_kernel(name).is_fast() { 128 } else { THREADGROUP };
        if p.max_total_threads_per_threadgroup() < min_threads {
            return Err(Error::Unsupported(format!(
                "{name}: max {} threads/threadgroup < {min_threads} required",
                p.max_total_threads_per_threadgroup()
            )));
        }
        let mut map = self.pipelines.lock().unwrap_or_else(|e| e.into_inner());
        let out = map.entry(name.to_string()).or_insert_with(|| p.clone()).clone();
        drop(map);
        Ok(out)
    }

    /// Persist all dirty `MTLBinaryArchive` shards across initialized domains to disk atomically.
    pub fn flush_binary_archive(&self) {
        if let Some(arch) = &self.binary_archive {
            arch.flush();
        }
        if let Some(slots) = &self.domain_libs {
            for slot in slots.iter() {
                if let Some(Ok((_, Some(arch)))) = slot.get() {
                    arch.flush();
                }
            }
        }
    }

    /// Aggregate `(hits, misses)` across all initialized `PipelineArchive` domains.
    pub fn binary_archive_stats(&self) -> (usize, usize) {
        let (mut h, mut m) = self.binary_archive.as_ref().map_or((0, 0), |a| a.stats());
        if let Some(slots) = &self.domain_libs {
            for slot in slots.iter() {
                if let Some(Ok((_, Some(arch)))) = slot.get() {
                    let (sh, sm) = arch.stats();
                    h += sh;
                    m += sm;
                }
            }
        }
        (h, m)
    }

    pub fn buffer<T: Pod>(&self, data: &[T]) -> Result<Buffer> {
        self.device.new_buffer_with_data(data, ResourceOptions::SHARED)
    }

    pub fn empty<T: Pod>(&self, len: usize) -> Result<Buffer> {
        let bytes = len
            .checked_mul(size_of::<T>())
            .ok_or_else(|| Error::InvalidArgument(format!("buffer of {len} x {}B overflows usize", size_of::<T>())))?;
        self.device.new_buffer(bytes, ResourceOptions::SHARED)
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
        let flash = format!(
            "{}\n{}",
            SOURCES.iter().find(|(n, _)| *n == "flash_attention.metal").map(|(_, s)| *s).unwrap(),
            SOURCES.iter().find(|(n, _)| *n == "flash_attention_prefill.metal").map(|(_, s)| *s).unwrap(),
        );
        // the flash prefill tile: the defines the host constants mirror, and every instantiation
        // (named from the same defines, so the host's names match)
        for (def, v) in [("RX_FT_NT", FLASH_PREFILL_THREADS), ("RX_FT_NT_F32", FLASH_PREFILL_THREADS_F32), ("RX_FT_R", FLASH_PREFILL_ROWS), ("RX_FT_R_WIDE", FLASH_PREFILL_ROWS_WIDE)] {
            assert!(flash.contains(&format!("#define {def} {v}\n")) || flash.contains(&format!("#define {def} {v} ")), "flash_attention.metal's {def} is not {v}");
        }
        for inst in ["RX_INST_FLASH_PRE(f32, RxF32, RX_FT_NT_F32)", "RX_INST_FLASH_PRE(f16, RxF16, RX_FT_NT)", "RX_INST_FLASH_PRE(bf16, RxBF16, RX_FT_NT)"] {
            assert!(flash.contains(inst), "missing {inst}");
        }
        // dense ("") and packed 8-bit ("_q8") K/V readers, both named from the same defines
        assert!(flash.contains(r#""flash_prefill" Q "_r" RX_FT_STR(RX_FT_R) "_t" RX_FT_STR(NT1) "_d1_" #TN, flash_prefill, T, KS, RX_FT_R, 1, NT1, RX_FT_KC)"#), "d1 prefill names");
        assert!(flash.contains(r#""flash_prefill" Q "_r" RX_FT_STR(RX_FT_R) "_t" RX_FT_STR(RX_FT_NT) "_d2_" #TN, flash_prefill, T, KS, RX_FT_R, 2, RX_FT_NT, RX_FT_KC)"#), "d2 prefill names");
        assert!(flash.contains(r#""flash_prefill" Q "_r" RX_FT_STR(RX_FT_R_WIDE) "_t" RX_FT_STR(RX_FT_NT) "_d4_" #TN, flash_prefill, T, KS, RX_FT_R_WIDE, 4, RX_FT_NT, RX_FT_KC_WIDE)"#), "d4 prefill names");
        assert!(flash.contains(r#"RX_INST_FLASH_PRE_KS(TN, "", T, RxFlDense<T>, NT1)"#) && flash.contains(r#"RX_INST_FLASH_PRE_KS(TN, "_q8", T, RxFlQ8<T>, NT1)"#), "K/V readers");
        // a 16-bit KV store under f32 activations takes the 256-thread tile (flash.rs, measured)
        for kv in ["f16", "bf16"] {
            let inst = format!(r#"RX_INST_FLASH_PRE_KS(f32_kv{kv}, "", RxF32, RxFlDenseF32Kv{}, RX_FT_NT)"#, kv.to_uppercase());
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
        let m2 = Mamba2Params { b: 1, t: 2, g: 3, h: 4, n: 5, p: 6 };
        assert_eq!(m2.to_bytes().len(), Mamba2Params::MSL_SIZE);
        assert_eq!(echo(&ctx, "mamba2_params_layout", &m2.to_bytes(), 6), vec![Mamba2Params::MSL_SIZE as u32, 1, 2, 3, 4, 5, 6]);
        let qsa = QsaAttnParams {
            b: 1, h: 16, hkv: 2, tq: 2048, max_keys: 2051, cap: 4096, d: 256,
            kv_bs: 8192, kv_hs: 4096, q_i0: 7, q_c: 9, g0: 0, gc: 8, scale: 0.0625,
        };
        assert_eq!(qsa.to_bytes().len(), QsaAttnParams::MSL_SIZE);
        assert_eq!(
            echo(&ctx, "qsa_attn_params_layout", &qsa.to_bytes(), 14),
            vec![QsaAttnParams::MSL_SIZE as u32, 1, 16, 2, 2048, 2051, 4096, 256, 8192, 4096, 7, 9, 0, 8, 0.0625f32.to_bits()]
        );
        let qsel = QsaSelectParams {
            b: 2, tq: 4, pool_width: 4096, n_pool: 3650, offset: 14599, r: 4, b_top: 512, max_keys: 2051,
        };
        assert_eq!(qsel.to_bytes().len(), QsaSelectParams::MSL_SIZE);
        assert_eq!(
            echo(&ctx, "qsa_select_params_layout", &qsel.to_bytes(), 8),
            vec![QsaSelectParams::MSL_SIZE as u32, 2, 4, 4096, 3650, 14599, 4, 512, 2051]
        );
        let rs = RelSinkAttnParams {
            b: 2, h: 24, hkv: 4, tq: 8, tk: 14300, d: 128, offset: 14292, window: 512,
            extent: 4096, max_vis: 512, kv_bs: 65536, kv_hs: 16384, q_i0: 3, q_c: 5,
            g0: 0, gc: 6, scale_bits: 0.08838835f32.to_bits(),
        };
        assert_eq!(rs.to_bytes().len(), RelSinkAttnParams::MSL_SIZE);
        assert_eq!(
            echo(&ctx, "rel_sink_attn_params_layout", &rs.to_bytes(), 17),
            vec![
                RelSinkAttnParams::MSL_SIZE as u32,
                2, 24, 4, 8, 14300, 128, 14292, 512, 4096, 512, 65536, 16384, 3, 5, 0, 6,
                0.08838835f32.to_bits()
            ]
        );
    }

    #[test]
    fn empty_rejects_overflow_and_oversized_buffers() {
        let ctx = Context::new().unwrap();
        // (1 << 62) * 4 wraps to 0 in unchecked usize arithmetic
        assert!(matches!(ctx.empty::<f32>(1usize << 62), Err(Error::InvalidArgument(_))));
        assert!(matches!(ctx.empty::<u8>(ctx.device.max_buffer_length() + 1), Err(Error::InvalidArgument(_))));
    }

    #[test]
    fn all_domains_compile_resolve_and_hit_sharded_archive() {
        use domains::Domain;
        let probes: &[(Domain, &str)] = &[
            (Domain::Core, "sum_rows_f32"),
            (Domain::AttnKv, "attention_f32"),
            (Domain::FlashAttn, "flash_decode_r1_d1_f32"),
            (Domain::RelSinkAttn, "rel_sink_scores_f32"),
            (Domain::QsaAttn, "qsa_pv_wide_f32"),
            (Domain::LinearAttn, "gdr_params_layout"),
            (Domain::QuantAffine, "qmatvec4_32_f32"),
            (Domain::GgufBase, "gguf_qmatvec_n8_q8_0_f32"),
            (Domain::MoeAndGgufMoe, "gather_gguf_qmatvec_q4_k_f32"),
            (Domain::GgufIq, "gguf_qmatvec_iq2_xxs_f32"),
            (Domain::Probe, "probe_add"),
            (Domain::FastDense, "t1_dense_mm64_f32"),
            (Domain::FastGguf, "t1_gguf_mm64_q8_0_f32"),
            (Domain::FastMoe, "t1_moe_gguf_mm64_q8_0_f32"),
            (Domain::FastAttn, "t1_attn_flash_prefill_d64_f32"),
            (Domain::MlaAttn, "mla_scores_f32"),
            (Domain::FastGlm5, "t1_mhc_pre_mix_f32"),
        ];
        assert_eq!(probes.len(), domains::NUM_DOMAINS);
        let ctx1 = Context::new().unwrap();
        for &(dom, k) in probes {
            assert_eq!(Domain::for_kernel(k), dom, "domain routing for {k}");
            let _ = ctx1.pipeline(k).unwrap();
        }
        ctx1.flush_binary_archive();
        let (h0, _) = ctx1.binary_archive_stats();

        let ctx2 = Context::new().unwrap();
        for &(_, k) in probes {
            let _ = ctx2.pipeline(k).unwrap();
        }
        let (h1, _) = ctx2.binary_archive_stats();
        assert!(h1 >= h0 + probes.len(), "expected archive hits on second context ({h0} -> {h1})");
    }
}
