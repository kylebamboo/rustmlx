//! KV cache modes (docs/FP_CONTRACT.md "KV cache modes"): the per-layer key/value cache of
//! [`crate::nn::LlamaModel`], with opt-in modes that are different models from the default:
//!
//! - **full** (default): every position is kept; buffers double from 256 rows.
//! - **window W with S sinks**: query p sees positions `j < S` and `p - j < W`; keys keep the
//!   RoPE position they were written with. Storage is bounded (`S + W + chunk` rows per layer)
//!   and evicted rows are reused as a ring.
//! - **quantised** (8-bit; 4-bit as an experiment): each (token, KV head) row is quantised on
//!   write with MLX's affine scheme in groups of 64 (or 32); attention is defined over the
//!   dequantised cache.
//! - **store dtype** (f32 activations): K/V rounded to bf16 (the default) or f16 on write,
//!   widened on read; `store_dtype` f32 opts out (docs/FP_CONTRACT_KV_DTYPE.md).
//!
//! Each mode is exact GPU == CPU under its own definition. [`estimate`] gives the cache's
//! memory for a model, context and mode; [`check_memory`] refuses a context that would not fit.
//!
//! ```ignore
//! let cfg = KvCacheConfig { window: Some(32768), sinks: 4, quant: Some(KvQuant::Q8), ..Default::default() };
//! let mut cache = model.new_cache_with(cfg)?;
//! let logits = model.forward(&prompt, &mut cache, true)?; // long prompts run in chunks
//! ```

#[cfg(test)]
use crate::alloc::Storage;
use crate::array::{Array, Prim, invalid};
use crate::{AttnMask, Dtype, Error, Result};
pub use reference::kvcache::{Layout as KvLayout, Quant as KvQuant};

mod checkpoint;
mod encode;
pub(crate) use encode::encode_gpu;
pub use checkpoint::checkpoints_taken;
pub(crate) use checkpoint::{KvPrefixSnapshot, KvSharedPrefix};
mod estimate;
mod ops;
pub mod pool;
pub use pool::{BlockAllocator, KV_BLOCK_SIZE, PagedKvPool, SeqBlocks};
pub(crate) use ops::run_cpu;
pub(crate) mod store;
pub(crate) use store::{kernel_dt, operand_ok};
pub use store::{parse_kv_dtype, parse_kv_quant};
pub use estimate::{KvDims, KvEstimate, KvUse, WORKING_SET_FRACTION, check_memory, estimate};

/// Smallest cache capacity, in tokens.
const KV_MIN_CAPACITY: usize = 256;

/// Rows from which the cache grows by this many rows instead of doubling (a doubled 128k cache
/// would reserve 256k rows).
pub const KV_GROWTH_STEP: usize = 32768;

/// Tokens per forward call in window mode when no `prefill_chunk` is given.
pub const DEFAULT_WINDOW_CHUNK: usize = 512;

/// Bytes of one block of the multi-row (window-mode) schedule's dot products
/// [1, Hkv, G·rows, keys] in the dtype: a call's query rows run in blocks of at most this many
/// score bytes (the probabilities have the same size). Rows are independent, so only the
/// schedule changes, never a bit.
pub(crate) const KV_PREFILL_SCRATCH: usize = 128 << 20;

/// Query rows per KV-attention dispatch, and per block of the multi-row window schedule, when
/// nonzero (tests: forces several dispatches / blocks); 0 = every query row in one dispatch
/// (its head rows in passes under the decode cap) / sized by KV_PREFILL_SCRATCH. Only the
/// schedule changes, never a bit.
static QUERY_CHUNK_ROWS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Force the query rows per KV-attention dispatch and per multi-row window block (0 restores
/// the default). A schedule knob for tests: results are identical for every value.
pub fn set_query_chunk_rows(rows: usize) {
    QUERY_CHUNK_ROWS.store(rows, std::sync::atomic::Ordering::Relaxed);
}

static FLASH_EVERY_SEGMENT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// While the returned guard lives, flash attention over a KV cache runs every key segment
/// instead of only those holding a key some query row sees (docs/FP_CONTRACT_FLASH_KV.md).
/// Guards nest (the knob is on while any lives). A process-wide schedule knob for tests: the
/// skipped segments change nothing, so results are identical either way.
#[doc(hidden)]
#[must_use = "the knob is off once the guard drops"]
pub fn flash_every_segment_for_tests() -> FlashEverySegment {
    FLASH_EVERY_SEGMENT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    FlashEverySegment(())
}

/// Guard of [`flash_every_segment_for_tests`].
#[doc(hidden)]
#[must_use = "the knob is off once the guard drops"]
pub struct FlashEverySegment(());

impl Drop for FlashEverySegment {
    fn drop(&mut self) {
        FLASH_EVERY_SEGMENT.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    }
}

pub(crate) fn flash_every_segment() -> bool {
    FLASH_EVERY_SEGMENT.load(std::sync::atomic::Ordering::Relaxed) > 0
}

/// Storage row runs of positions `a .. b` through `layout`'s map, in position order:
/// (first row, rows). At most three runs (sinks, the ring to its end, the ring from its
/// start); one without a ring.
fn row_runs(layout: KvLayout, a: usize, b: usize) -> Vec<(usize, usize)> {
    let (s, r) = (layout.sinks as usize, layout.ring as usize);
    let mut runs = vec![];
    let mut pos = a;
    while pos < b {
        let row = layout.row(pos);
        let end = if r == 0 {
            b
        } else if pos < s {
            b.min(s)
        } else {
            b.min(pos + (s + r - row))
        };
        runs.push((row, end - pos));
        pos = end;
    }
    runs
}

/// Query rows per block of the multi-row window schedule: scores of `row_bytes` per query row
/// (all heads) within KV_PREFILL_SCRATCH, at least 1, at most `t`.
fn block_rows(row_bytes: usize, t: usize) -> usize {
    (KV_PREFILL_SCRATCH / row_bytes.max(1)).clamp(1, t.max(1))
}

/// [`block_rows`], or the rows forced by [`set_query_chunk_rows`].
fn prefill_block_rows(row_bytes: usize, t: usize) -> usize {
    match QUERY_CHUNK_ROWS.load(std::sync::atomic::Ordering::Relaxed) {
        0 => block_rows(row_bytes, t),
        forced => forced.clamp(1, t),
    }
}

/// How a [`KvCache`] stores and exposes keys and values.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct KvCacheConfig {
    /// Sliding window W: query p sees keys with `p - j < W` (plus the sinks). `None`: every key.
    pub window: Option<usize>,
    /// Attention sinks: the first `sinks` positions stay visible forever (needs a window).
    pub sinks: usize,
    /// Quantised storage; `None`: rows in the store dtype ([`KvCacheConfig::store_dt`]).
    pub quant: Option<KvQuant>,
    /// K/V store dtype ([`KvCacheConfig::store_dt`]): `None` is bf16 for an unquantised cache
    /// under f32 activations, else the activation dtype; `Some(F32)` the f32 cache; `Some(F16)`.
    /// A 16-bit store never with `quant` (docs/FP_CONTRACT_KV_DTYPE.md).
    pub store_dtype: Option<Dtype>,
    /// Most tokens one forward call processes; longer calls run as chunks of this size (bounded
    /// activation memory). `None`: unchunked in full mode, [`DEFAULT_WINDOW_CHUNK`] in window mode.
    pub prefill_chunk: Option<usize>,
}

impl KvCacheConfig {
    pub fn validate(&self, head_dim: usize) -> Result<()> {
        if self.window == Some(0) {
            return Err(invalid("KV window must be at least 1".into()));
        }
        if self.sinks > 0 && self.window.is_none() {
            return Err(invalid("KV sinks need a window".into()));
        }
        if self.prefill_chunk == Some(0) {
            return Err(invalid("prefill chunk must be at least 1 token".into()));
        }
        if let Some(q) = self.quant {
            q.check(head_dim).map_err(invalid)?;
        }
        self.check_store_dtype()?;
        if let Some(rows) = self.max_rows()
            && u32::try_from(rows).is_err()
        {
            return Err(invalid(format!("KV window {:?} + sinks {} + chunk is beyond 2^32 rows", self.window, self.sinks)));
        }
        Ok(())
    }

    /// Tokens per forward call (longer calls are split), if bounded.
    pub fn chunk(&self) -> Option<usize> {
        self.prefill_chunk.or(self.window.map(|_| DEFAULT_WINDOW_CHUNK))
    }

    /// Visibility and storage map: ring `R = W + chunk` after the sinks (FP_CONTRACT).
    /// Saturates cleanly on unvalidated extreme values so `ring == 0 || ring >= window` holds.
    pub fn layout(&self) -> KvLayout {
        match self.window {
            None | Some(0) => KvLayout::FULL,
            Some(w) => {
                let s = u32::try_from(self.sinks).unwrap_or(u32::MAX);
                let w32 = u32::try_from(w).unwrap_or(u32::MAX);
                let c32 = u32::try_from(self.chunk().unwrap_or(DEFAULT_WINDOW_CHUNK)).unwrap_or(u32::MAX);
                KvLayout { sinks: s, window: w32, ring: w32.saturating_add(c32) }
            }
        }
    }

    /// Storage rows per layer at most (window mode): `S + W + chunk`.
    pub fn max_rows(&self) -> Option<usize> {
        self.window.map(|w| self.sinks.saturating_add(w).saturating_add(self.chunk().unwrap_or(DEFAULT_WINDOW_CHUNK)))
    }

    /// Storage rows reserved per layer once `context` tokens are cached: doubling from 256 up to
    /// [`KV_GROWTH_STEP`], then the next multiple of it (at most one step unused), capped at
    /// [`KvCacheConfig::max_rows`] in window mode.
    pub fn rows_at(&self, context: usize) -> usize {
        let grown = if context <= KV_GROWTH_STEP {
            context.next_power_of_two().max(KV_MIN_CAPACITY)
        } else {
            context.div_ceil(KV_GROWTH_STEP).saturating_mul(KV_GROWTH_STEP)
        };
        match self.max_rows() {
            Some(m) => grown.min(m),
            None => grown,
        }
    }

    /// Bytes of one stored (token, KV head) row of K or V.
    pub fn row_bytes(&self, head_dim: usize, dt: Dtype) -> usize {
        match self.quant {
            Some(q) => q.row_words(head_dim, dt) * 4,
            None => head_dim * self.store_dt(dt).size(),
        }
    }
}

/// Per-layer keys and values of the tokens processed so far, in the mode of its
/// [`KvCacheConfig`]. Each layer keeps K and V in buffers [1, Hkv, rows, D] (or packed rows when
/// quantised); a step writes its new rows with `Array::write_slice`, which reuses the buffer in
/// place because the cache is its only holder. Full mode doubles the rows from 256 (then grows by
/// [`KV_GROWTH_STEP`]) when
/// exhausted; window mode grows the same way up to `S + W + chunk` rows and then reuses evicted
/// rows as a ring.
pub struct KvCache {
    config: KvCacheConfig,
    layers: Vec<Option<(Array, Array)>>,
    /// Linear-attention layers' recurrent states (`crate::linear`; `None` for attention layers
    /// and before the first token). Constant size, whatever the mode or context.
    pub(crate) linear: NewLinear,
    /// Qwen4 QSA raw indexer keys per layer (`[1, cap, idx_dim]` f32 on QSA layers).
    pub(crate) qwen4_idx_k: Vec<Option<Array>>,
    /// Qwen4 QSA finalized normed + RoPE-rotated block pool keys (`[1, 1, pool_cap, idx_dim]` f32).
    pub(crate) qwen4_idx_pool: Vec<Option<Array>>,
    /// Qwen4 PLE dilated conv history per layer (`[1, hist, hc_dim]` on the PLE layer).
    pub(crate) qwen4_ple_conv: Vec<Option<Array>>,
    /// Up to `ngram_size - 1` most recent cached token IDs for Qwen4 PLE hashing.
    pub(crate) qwen4_prev_tokens: Vec<u32>,
    /// Inkling 2 per-slot shortconv histories (`[1, K_conv - 1, C_total]` in `f32`).
    pub(crate) inkling2_conv: Vec<Option<Array>>,
    /// Per-layer compressed MLA latent KV stores (`[1, 1, cap, d_c + d_r]`).
    pub(crate) mla_kv: Vec<Option<Array>>,
    /// When `true` (`rustmlx serve` / `--mtp`), `qwen4::forward_hidden` records the post-block
    /// multi-stream residual `res_hc` (`[1, T, H_c, D]`) in `qwen4_last_res_hc` for MTP drafting.
    pub(crate) qwen4_capture_res_hc: bool,
    pub(crate) qwen4_last_res_hc: Option<Array>,
    pub(crate) capture_spec_steps: bool,
    pub(crate) spec_steps: Option<checkpoint::KvSpecSteps>,
    pub(crate) len: usize,
    /// Set when a failed chunked forward could not be rolled back: every later forward is
    /// refused (a retry would otherwise append at wrong positions).
    pub(crate) poisoned: bool,
}

/// Per-layer (K, V) stores produced by one forward, committed only if it succeeds.
pub(crate) type NewKv = Vec<Option<(Array, Array)>>;
/// Per-layer recurrent states produced by one forward (linear-attention layers).
pub(crate) type NewLinear = Vec<Option<crate::linear::LinearState>>;

pub(crate) struct KvGraphUndo {
    layers: NewKv,
    linear: NewLinear,
    qwen4_idx_k: Vec<Option<Array>>,
    qwen4_idx_pool: Vec<Option<Array>>,
    qwen4_ple_conv: Vec<Option<Array>>,
    qwen4_prev_tokens: Vec<u32>,
    inkling2_conv: Vec<Option<Array>>,
    mla_kv: Vec<Option<Array>>,
    spec_steps: Option<checkpoint::KvSpecSteps>,
    pub(crate) len: usize,
}

impl KvCache {
    /// An empty cache for `layers` layers (checked against the model in `LlamaModel::new_cache_with`).
    pub(crate) fn new(layers: usize, config: KvCacheConfig) -> KvCache {
        KvCache {
            config,
            layers: (0..layers).map(|_| None).collect(),
            linear: (0..layers).map(|_| None).collect(),
            qwen4_idx_k: (0..layers).map(|_| None).collect(),
            qwen4_idx_pool: (0..layers).map(|_| None).collect(),
            qwen4_ple_conv: (0..layers).map(|_| None).collect(),
            qwen4_prev_tokens: Vec::new(),
            inkling2_conv: (0..layers).map(|_| None).collect(),
            mla_kv: (0..layers).map(|_| None).collect(),
            qwen4_capture_res_hc: false,
            qwen4_last_res_hc: None,
            capture_spec_steps: false,
            spec_steps: None,
            len: 0,
            poisoned: false,
        }
    }

    pub fn config(&self) -> &KvCacheConfig {
        &self.config
    }

    /// Tokens cached (positions written so far, including evicted ones).
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub(crate) fn num_layers(&self) -> usize {
        self.layers.len()
    }

    /// Rows of storage currently reserved per layer.
    pub fn capacity(&self) -> usize {
        self.layers.iter().flatten().map(|(k, _)| k.shape()[2]).next()
            .or_else(|| self.mla_kv.iter().flatten().map(|z| z.shape()[2]).next())
            .unwrap_or(0)
    }

    /// Bytes of the buffers the cache holds: every layer's K and V stores and the linear layers'
    /// states, each the page-rounded buffer it lives in (as [`crate::kvcache::estimate`] counts
    /// them; a decode step's S is a view into that step's `[S | y]` buffer).
    pub fn bytes(&self) -> usize {
        // a pending view (a decode step's S) lives in its source's buffer
        let buffer = |a: &Array| {
            let mut a = a.clone();
            loop {
                match (a.storage(), a.pending()) {
                    (Some(s), _) => return s.buffer().len(),
                    (None, Some((Prim::View, ins))) => a = ins[0].clone(),
                    _ => return crate::alloc::bucket(a.size().saturating_mul(a.dtype().size())),
                }
            }
        };
        self.arrays().into_iter().map(buffer).sum()
    }

    /// Layer `i`'s recurrent state, if it is a linear-attention layer that has seen tokens.
    pub fn linear_state(&self, i: usize) -> Option<&crate::linear::LinearState> {
        self.linear.get(i).and_then(Option::as_ref)
    }

    /// The stores of every layer (to evaluate them, e.g. between prefill chunks).
    pub(crate) fn arrays(&self) -> Vec<&Array> {
        let states = self.linear.iter().flatten().flat_map(|s| [&s.conv, &s.s]);
        let q4 = self.qwen4_idx_k.iter().flatten().chain(self.qwen4_idx_pool.iter().flatten()).chain(self.qwen4_ple_conv.iter().flatten());
        let ink = self.inkling2_conv.iter().flatten().chain(self.mla_kv.iter().flatten());
        let spec_lin = self.spec_steps.iter().filter(|sp| sp.lazy_keep.is_empty()).flat_map(|sp| sp.linear.iter().flatten().flatten()).flat_map(|s| [&s.conv, &s.s]);
        let spec_lazy = self.spec_steps.iter().flat_map(|sp| sp.lazy_keep.iter());
        let spec_ple = self.spec_steps.iter().flat_map(|sp| sp.qwen4_ple_conv.iter().flatten().flatten());
        self.layers.iter().flatten().flat_map(|(k, v)| [k, v]).chain(states).chain(q4).chain(ink).chain(spec_lin).chain(spec_lazy).chain(spec_ple).collect()
    }

    /// Layer `layer`'s raw K and V stores (the physical layout of docs/FP_CONTRACT.md "KV cache
    /// modes": position j at row `config().layout().row(j)`; packed U32 rows when quantised),
    /// or `None` before the first forward. For inspection and tests.
    pub fn stores(&self, layer: usize) -> Option<(&Array, &Array)> {
        self.layers.get(layer)?.as_ref().map(|(k, v)| (k, v))
    }

    pub(crate) fn commit(&mut self, new: NewKv, linear: NewLinear, t: usize) {
        self.commit_spec(new, linear, t, Vec::new());
    }

    pub(crate) fn commit_spec(
        &mut self,
        new: NewKv,
        linear: NewLinear,
        t: usize,
        spec_lin: Vec<NewLinear>,
    ) {
        let base_len = self.len;
        self.layers = new;
        self.linear = linear;
        self.spec_steps = if !spec_lin.is_empty() {
            Some(checkpoint::KvSpecSteps {
                base_len,
                linear: spec_lin,
                lazy_keep: Vec::new(),
                qwen4_ple_conv: Vec::new(),
                qwen4_prev_tokens: Vec::new(),
            })
        } else {
            None
        };
        self.len += t;
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn commit_qwen4(
        &mut self,
        new: NewKv,
        linear: NewLinear,
        idx_k: Vec<Option<Array>>,
        idx_pool: Vec<Option<Array>>,
        ple_conv: Vec<Option<Array>>,
        tokens: &[u32],
        ngram_hist: usize,
        spec_lin: Vec<NewLinear>,
        spec_ple: Vec<Vec<Option<Array>>>,
    ) {
        let base_len = self.len;
        let mut spec_prev_toks = Vec::new();
        if !spec_lin.is_empty() {
            spec_prev_toks.reserve(spec_lin.len());
            for p in 1..=spec_lin.len() {
                if ngram_hist > 0 {
                    let mut v = Vec::with_capacity(self.qwen4_prev_tokens.len() + p);
                    v.extend_from_slice(&self.qwen4_prev_tokens);
                    v.extend_from_slice(&tokens[..p]);
                    if v.len() > ngram_hist {
                        v.drain(..v.len() - ngram_hist);
                    }
                    spec_prev_toks.push(v);
                } else {
                    spec_prev_toks.push(Vec::new());
                }
            }
        }
        self.layers = new;
        self.linear = linear;
        self.qwen4_idx_k = idx_k;
        self.qwen4_idx_pool = idx_pool;
        self.qwen4_ple_conv = ple_conv;
        if ngram_hist > 0 {
            self.qwen4_prev_tokens.extend_from_slice(tokens);
            if self.qwen4_prev_tokens.len() > ngram_hist {
                let drop_n = self.qwen4_prev_tokens.len() - ngram_hist;
                self.qwen4_prev_tokens.drain(..drop_n);
            }
        }
        self.spec_steps = if !spec_lin.is_empty() {
            Some(checkpoint::KvSpecSteps {
                base_len,
                linear: spec_lin,
                lazy_keep: Vec::new(),
                qwen4_ple_conv: spec_ple,
                qwen4_prev_tokens: spec_prev_toks,
            })
        } else {
            None
        };
        self.len += tokens.len();
    }

    pub(crate) fn set_spec_lazy_keep(&mut self, keep: Vec<Array>) {
        if let Some(sp) = self.spec_steps.as_mut() {
            sp.lazy_keep = keep;
        }
    }

    pub(crate) fn commit_inkling2(&mut self, new: NewKv, conv: Vec<Option<Array>>, t: usize) {
        self.layers = new;
        self.inkling2_conv = conv;
        self.spec_steps = None;
        self.len += t;
    }

    /// Lightweight pre-graph-construction snapshot so a lazy `forward` / `forward_tapped` whose
    /// `logits_from_hidden` fails after `hidden` committed can restore `self` before returning `Err`.
    /// Dropped before `forward` returns `Ok`, so no extra `Arc` reference survives into `eval`.
    pub(crate) fn graph_undo(&self) -> KvGraphUndo {
        KvGraphUndo {
            layers: self.layers.clone(),
            linear: self.linear.clone(),
            qwen4_idx_k: self.qwen4_idx_k.clone(),
            qwen4_idx_pool: self.qwen4_idx_pool.clone(),
            qwen4_ple_conv: self.qwen4_ple_conv.clone(),
            qwen4_prev_tokens: self.qwen4_prev_tokens.clone(),
            inkling2_conv: self.inkling2_conv.clone(),
            mla_kv: self.mla_kv.clone(),
            spec_steps: self.spec_steps.clone(),
            len: self.len,
        }
    }

    pub(crate) fn restore_graph_undo(&mut self, undo: KvGraphUndo) {
        self.layers = undo.layers;
        self.linear = undo.linear;
        self.qwen4_idx_k = undo.qwen4_idx_k;
        self.qwen4_idx_pool = undo.qwen4_idx_pool;
        self.qwen4_ple_conv = undo.qwen4_ple_conv;
        self.qwen4_prev_tokens = undo.qwen4_prev_tokens;
        self.inkling2_conv = undo.inkling2_conv;
        self.mla_kv = undo.mla_kv;
        self.spec_steps = undo.spec_steps;
        self.len = undo.len;
    }

    /// Deep-copy all evaluated stores and states into independent single-owner buffers so fault-sweep
    /// tests can prefill a long prefix once and still test in-place buffer donation (`donatable(2, 2)`).
    #[cfg(test)]
    pub(crate) fn deep_clone_for_tests(&self) -> Result<KvCache> {
        let cp_opt = |x: &Option<Array>| -> Result<Option<Array>> { x.as_ref().map(Array::try_copy).transpose() };
        let layers = self
            .layers
            .iter()
            .map(|l| match l {
                Some((k, v)) => Ok(Some((k.try_copy()?, v.try_copy()?))),
                None => Ok(None),
            })
            .collect::<Result<_>>()?;
        let linear = self
            .linear
            .iter()
            .map(|st| match st {
                Some(s) => Ok(Some(crate::linear::LinearState { conv: s.conv.try_copy()?, s: s.s.try_copy()? })),
                None => Ok(None),
            })
            .collect::<Result<_>>()?;
        let qwen4_idx_k = self.qwen4_idx_k.iter().map(cp_opt).collect::<Result<_>>()?;
        let qwen4_idx_pool = self.qwen4_idx_pool.iter().map(cp_opt).collect::<Result<_>>()?;
        let qwen4_ple_conv = self.qwen4_ple_conv.iter().map(cp_opt).collect::<Result<_>>()?;
        let inkling2_conv = self.inkling2_conv.iter().map(cp_opt).collect::<Result<_>>()?;
        let mla_kv = self.mla_kv.iter().map(cp_opt).collect::<Result<_>>()?;
        let out = KvCache {
            config: self.config,
            layers,
            linear,
            qwen4_idx_k,
            qwen4_idx_pool,
            qwen4_ple_conv,
            qwen4_prev_tokens: self.qwen4_prev_tokens.clone(),
            inkling2_conv,
            mla_kv,
            qwen4_capture_res_hc: self.qwen4_capture_res_hc,
            qwen4_last_res_hc: cp_opt(&self.qwen4_last_res_hc)?,
            capture_spec_steps: false,
            spec_steps: None,
            len: self.len,
            poisoned: self.poisoned,
        };
        crate::eval(&out.arrays())?;
        Ok(out)
    }

    /// Write layer `i`'s new keys and values (k, v [1, Hkv, T, D], post-RoPE) at positions
    /// `len .. len + T` and attend `q` [1, H, T, D] over the cache. Returns the attention output
    /// [1, H, T, D] and the layer's new stores (to commit).
    pub(crate) fn attend(&self, i: usize, q: &Array, k: &Array, v: &Array, scale: f32, attn: crate::AttnImpl) -> Result<(Array, (Array, Array))> {
        self.attend_window_mode(i, q, k, v, scale, 0, attn, false)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attend_mode(&self, i: usize, q: &Array, k: &Array, v: &Array, scale: f32, attn: crate::AttnImpl, fast_attn: bool) -> Result<(Array, (Array, Array))> {
        self.attend_window_mode(i, q, k, v, scale, 0, attn, fast_attn)
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attend_window(&self, i: usize, q: &Array, k: &Array, v: &Array, scale: f32, layer_window: u32, attn: crate::AttnImpl) -> Result<(Array, (Array, Array))> {
        self.attend_window_mode(i, q, k, v, scale, layer_window, attn, false)
    }

    /// As [`KvCache::attend`], with an optional intrinsic per-layer sliding-window width `layer_window`
    /// (`0`: full causal history; `> 0`: `AttnMask::Causal { offset, window: layer_window }` when the
    /// cache itself is in full unquantised mode) and `fast_attn` for T1 `simdgroup_matrix` prefill.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attend_window_mode(&self, i: usize, q: &Array, k: &Array, v: &Array, scale: f32, layer_window: u32, attn: crate::AttnImpl, fast_attn: bool) -> Result<(Array, (Array, Array))> {
        let cfg = &self.config;
        if layer_window > 0 && (cfg.window.is_some() || cfg.quant.is_some()) {
            return Err(Error::Unsupported("per-layer sliding-window attention does not support --kv-window or --kv-quant cache overrides".into()));
        }
        if self.poisoned {
            return Err(Error::Unsupported("this KV cache was left inconsistent by a failed forward whose rollback also failed: start a new cache".into()));
        }
        if attn == crate::AttnImpl::Flash {
            crate::flash::kv_supported(cfg.window.is_some(), cfg.quant)?;
        }
        let (offset, t) = (self.len, k.shape()[2]);
        if t <= 4 {
            crate::alloc::clear_prefill_scratch();
        }
        let need = offset + t;
        let (hkv, d) = (k.shape()[1], k.shape()[3]);
        if let Some(c) = cfg.chunk()
            && cfg.window.is_some()
            && t > c
        {
            return Err(Error::Internal(format!("window-mode forward of {t} tokens exceeds the chunk of {c}")));
        }
        let layout = cfg.layout();
        let (kn, vn) = match cfg.quant {
            Some(qz) => (k.try_kv_quantize(qz)?, v.try_kv_quantize(qz)?),
            None => (self.store_rows(k)?, self.store_rows(v)?),
        };
        let target = cfg.rows_at(need);
        let append = |buf: Option<&Array>, new: &Array| -> Result<Array> {
            let mut store = match buf {
                Some(b) if b.shape()[2] >= target && (layout.ring > 0 || b.shape()[2] == target || !b.is_shared_storage()) => b.clone(),
                _ => {
                    // (re)allocate: zeros of the new capacity, then the old rows (identity map
                    // region: below S + R every position is at its own row)
                    let w = new.shape()[3];
                    let zero = if new.dtype() == Dtype::U32 { Array::from_indices(&[0], &[1, 1, 1, 1], new.device())? } else { Array::scalar(0.0, new.device())?.try_astype(new.dtype())? };
                    let (s, r) = (layout.sinks as usize, layout.ring as usize);
                    let old = buf.map_or(0, |b| offset.min(b.shape()[2]));
                    if old == offset && (r == 0 || need <= s + r) {
                        // the new rows land at their own rows too: one buffer, written once (old
                        // rows, new rows, zeros), instead of zeros plus chained copies (each
                        // write_slice on a store pending in the same evaluation copies it)
                        let mut parts = vec![];
                        if let Some(b) = buf.filter(|_| old > 0) {
                            parts.push(b.try_slice(2, 0, old)?);
                        }
                        parts.push(new.clone());
                        if target > need {
                            parts.push(zero.try_broadcast_to(&[1, hkv, target - need, w])?);
                        }
                        let refs: Vec<&Array> = parts.iter().collect();
                        return Array::try_concatenate(&refs, 2);
                    }
                    let zeros = zero.try_broadcast_to(&[1, hkv, target, w])?.try_contiguous()?;
                    match buf {
                        Some(b) if offset > 0 => Array::try_write_slice(&zeros, &b.try_slice(2, 0, offset.min(b.shape()[2]))?, 2, 0)?,
                        _ => zeros,
                    }
                }
            };
            // the new rows as contiguous storage runs
            let mut src = 0;
            for (row, n) in row_runs(layout, offset, need) {
                store = Array::try_write_slice(&store, &new.try_slice(2, src, src + n)?, 2, row)?;
                src += n;
            }
            Ok(store)
        };
        let (pk, pv) = match &self.layers[i] {
            Some((a, b)) => (Some(a), Some(b)),
            None => (None, None),
        };
        let (kb, vb) = (append(pk, &kn)?, append(pv, &vn)?);
        let off32 = u32::try_from(offset).map_err(|_| Error::Unsupported("context beyond 2^32 tokens".into()))?;
        let o = match (cfg.window, cfg.quant) {
            (None, None) => {
                let eff = if d > 256 { crate::AttnImpl::Exact } else { attn };
                let tk_eff = need - match (layer_window as usize, eff) {
                    (w, crate::AttnImpl::Exact) if w > 0 => (offset + 1).saturating_sub(w) & !255,
                    (w, crate::AttnImpl::Flash) if w > 0 => (offset + 1).saturating_sub(w) & !127,
                    _ => 0,
                };
                let use_t1_prefill = fast_attn && t >= crate::eval::fast_attn::T1_FLASH_MIN_TQ && matches!(d, 64 | 128 | 256 | 512);
                let use_t1_decode_splitk = fast_attn && t <= crate::eval::fast_attn::T1_DECODE_SPLITK_MAX_TQ && matches!(d, 64 | 128 | 256 | 512) && tk_eff >= 256;
                let use_t1 = use_t1_prefill || use_t1_decode_splitk;
                let w0 = match (layer_window as usize, eff) {
                    (w, crate::AttnImpl::Exact) if w > 0 => (offset + 1).saturating_sub(w) & !255,
                    (w, crate::AttnImpl::Flash) if w > 0 => (offset + 1).saturating_sub(w) & !127,
                    _ => 0,
                };
                let sub_off = u32_of(offset - w0, "context")?;
                let ks = kb.try_slice(2, w0, need)?;
                let vs = vb.try_slice(2, w0, need)?;
                let mask = AttnMask::Causal { offset: sub_off, window: layer_window };
                if use_t1 {
                    Array::try_fast_flash_attention(q, &ks, &vs, scale, mask)?
                } else {
                    eff.attend(q, &ks, &vs, scale, mask)?
                }
            }
            // T1 FlashDecoding directly over packed KvQuant::Q8 rows (GPU only, zero dequant copy)
            (None, Some(KvQuant::Q8))
                if fast_attn
                    && q.device() == crate::Device::Gpu
                    && t <= crate::eval::fast_attn::T1_DECODE_SPLITK_MAX_TQ
                    && matches!(d, 64 | 128 | 256 | 512) =>
            {
                let ks = kb.try_slice(2, 0, need)?;
                let vs = vb.try_slice(2, 0, need)?;
                Array::try_fast_flash_attention_q8(q, &ks, &vs, scale, AttnMask::Causal { offset: off32, window: layer_window })?
            }
            // flash over the 8-bit cache: one node reading the packed rows, any T
            (None, Some(qz)) if attn == crate::AttnImpl::Flash => Array::try_kv_attention_with(q, &kb, &vb, scale, off32, layout, Some(qz), attn)?,
            (None, Some(qz)) if t > 1 => {
                // multi-row calls: attention over the dequantised rows (T1 flash prefill when fast)
                let dk = Array::try_kv_dequantize(&kb.try_slice(2, 0, need)?, d, qz, q.dtype())?;
                let dv = Array::try_kv_dequantize(&vb.try_slice(2, 0, need)?, d, qz, q.dtype())?;
                let mask = AttnMask::Causal { offset: off32, window: layer_window };
                if fast_attn && t >= crate::eval::fast_attn::T1_FLASH_MIN_TQ && matches!(d, 64 | 128 | 256 | 512) {
                    Array::try_fast_flash_attention(q, &dk, &dv, scale, mask)?
                } else {
                    Array::try_attention(q, &dk, &dv, scale, mask)?
                }
            }
            // flash over the window (+ sinks) cache: one node, any T (docs/FP_CONTRACT_FLASH_KV.md)
            (Some(_), None) if attn == crate::AttnImpl::Flash => Array::try_kv_attention_with(q, &kb, &vb, scale, off32, layout, None, attn)?,
            (Some(_), quant) if t > 1 => {
                // multi-row calls: the call's key range (sinks, then the first row's window start
                // to the last position) gathered dense (only those rows dequantised), the dot
                // products by matmul (each R(dot_chain_d) exactly), then the per-row softmax and
                // P.V over the visible keys. Query rows are independent, so they run in blocks
                // whose scores fit KV_PREFILL_SCRATCH: bounded memory, the same bits.
                let (s, first, last) = (layout.sinks as usize, layout.visible(offset), need - 1);
                let su = s.min(need);
                let wl = first.w0.max(s);
                let gather = |store: &Array| -> Result<Array> {
                    let mut parts = vec![];
                    if su > 0 {
                        parts.push(store.try_slice(2, 0, su)?);
                    }
                    for (row, n) in row_runs(layout, wl, last + 1) {
                        parts.push(store.try_slice(2, row, row + n)?);
                    }
                    let refs: Vec<&Array> = parts.iter().collect();
                    let rows = if refs.len() == 1 { parts[0].clone() } else { Array::try_concatenate(&refs, 2)? };
                    match quant {
                        Some(qz) => Array::try_kv_dequantize(&rows, d, qz, q.dtype()),
                        None => store::widened(&rows, q.dtype()),
                    }
                };
                let (ku, vu) = (gather(&kb)?, gather(&vb)?);
                let kt = ku.try_transpose(&[0, 1, 3, 2])?;
                let g = q.shape()[1] / hkv;
                let flat = KvLayout { ring: 0, ..layout };
                let shift = u32::try_from(wl - su).map_err(|_| Error::Unsupported("context beyond 2^32 tokens".into()))?;
                let block = prefill_block_rows(hkv * g * ku.shape()[2] * q.dtype().size(), t);
                let mut outs = vec![];
                for i0 in (0..t).step_by(block) {
                    let tb = block.min(t - i0);
                    let qb = if tb == t { q.try_contiguous()? } else { q.try_slice(2, i0, i0 + tb)?.try_contiguous()? };
                    let dots = qb.try_reshape(&[1, hkv, g * tb, d])?.try_matmul(&kt)?;
                    let off = u32::try_from(offset + i0).map_err(|_| Error::Unsupported("context beyond 2^32 tokens".into()))?;
                    outs.push(Array::try_kv_attention_dots(&dots, &vu, scale, off, tb, flat, shift)?);
                }
                let refs: Vec<&Array> = outs.iter().collect();
                if refs.len() == 1 { outs.swap_remove(0) } else { Array::try_concatenate(&refs, 2)? }
            }
            (_, quant) => Array::try_kv_attention(q, &kb, &vb, scale, off32, layout, quant)?,
        };
        Ok((o, (kb, vb)))
    }
}

fn u32_of(v: usize, what: &str) -> Result<u32> {
    u32::try_from(v).map_err(|_| Error::Unsupported(format!("{what} beyond 2^32-1")))
}

#[cfg(test)]
mod tests;
