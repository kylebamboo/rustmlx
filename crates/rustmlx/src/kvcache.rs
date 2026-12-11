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
//!
//! Each mode is exact GPU == CPU under its own definition. [`estimate`] gives the cache's
//! memory for a model, context and mode; [`check_memory`] refuses a context that would not fit.
//!
//! ```ignore
//! let cfg = KvCacheConfig { window: Some(32768), sinks: 4, quant: Some(KvQuant::Q8), ..Default::default() };
//! let mut cache = model.new_cache_with(cfg)?;
//! let logits = model.forward(&prompt, &mut cache, true)?; // long prompts run in chunks
//! ```

use crate::alloc::Storage;
use crate::array::{Array, Prim, invalid};
use crate::layout::{Win, span};
use crate::{AttnMask, Dtype, Error, Result};
use kernels::metal::MTLSize;
use kernels::{KvParams, THREADGROUP};
pub use reference::kvcache::{Layout as KvLayout, Quant as KvQuant};
use std::sync::Arc;

/// Smallest cache capacity, in tokens.
const KV_MIN_CAPACITY: usize = 256;

/// Rows from which the cache grows by this many rows instead of doubling (a doubled 128k cache
/// would reserve 256k rows).
pub const KV_GROWTH_STEP: usize = 32768;

/// Tokens per forward call in window mode when no `prefill_chunk` is given.
pub const DEFAULT_WINDOW_CHUNK: usize = 512;

/// Scratch bytes per dispatch of the KV attention scores ([rows, keys] in the dtype).
const KV_SCRATCH: usize = 128 << 20;

/// Bytes of one block of the multi-row (window-mode) schedule's dot products
/// [1, Hkv, G·rows, keys] in the dtype: a call's query rows run in blocks of at most this many
/// score bytes (the probabilities have the same size). Rows are independent, so only the
/// schedule changes, never a bit.
const KV_PREFILL_SCRATCH: usize = 128 << 20;

/// Query rows per KV-attention dispatch, and per block of the multi-row window schedule, when
/// nonzero (tests: forces several dispatches / blocks); 0 = sized by KV_SCRATCH /
/// KV_PREFILL_SCRATCH. Only the schedule changes, never a bit.
static QUERY_CHUNK_ROWS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Force the query rows per KV-attention dispatch and per multi-row window block (0 restores
/// the default). A schedule knob for tests: results are identical for every value.
pub fn set_query_chunk_rows(rows: usize) {
    QUERY_CHUNK_ROWS.store(rows, std::sync::atomic::Ordering::Relaxed);
}

/// Parse a KV storage name as the `generate` CLI takes it: `none` (keys and values stored in
/// the model's activation dtype), `q8`, or `q4` (an experiment). Dtype names (`bf16`, `f16`,
/// ...) are refused: the unquantised cache always stores the activation dtype, so naming one
/// would suggest a choice that does not exist.
pub fn parse_kv_quant(s: &str) -> Result<Option<KvQuant>> {
    match s {
        "none" => Ok(None),
        "q8" => Ok(Some(KvQuant::Q8)),
        "q4" => Ok(Some(KvQuant::Q4)),
        "bf16" | "f16" | "f32" | "fp16" | "fp32" | "half" | "float" => Err(invalid(format!(
            "KV storage {s:?}: an unquantised cache always stores the model's activation dtype; use \"none\" (or q8, or the q4 experiment)"
        ))),
        _ => Err(invalid(format!("KV storage {s:?}: expected none or q8 (or the q4 experiment)"))),
    }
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
fn prefill_block_rows(row_bytes: usize, t: usize) -> usize {
    let forced = QUERY_CHUNK_ROWS.load(std::sync::atomic::Ordering::Relaxed);
    if forced > 0 { forced } else { KV_PREFILL_SCRATCH / row_bytes.max(1) }.clamp(1, t)
}

/// How a [`KvCache`] stores and exposes keys and values.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct KvCacheConfig {
    /// Sliding window W: query p sees keys with `p - j < W` (plus the sinks). `None`: every key.
    pub window: Option<usize>,
    /// Attention sinks: the first `sinks` positions stay visible forever (needs a window).
    pub sinks: usize,
    /// Quantised storage; `None` stores keys and values in the activation dtype.
    pub quant: Option<KvQuant>,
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
    pub fn layout(&self) -> KvLayout {
        match self.window {
            None => KvLayout::FULL,
            Some(w) => {
                let c = self.chunk().unwrap_or(DEFAULT_WINDOW_CHUNK);
                KvLayout { sinks: self.sinks as u32, window: w as u32, ring: (w + c) as u32 }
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
            None => head_dim * dt.size(),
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
    linear: NewLinear,
    len: usize,
    /// Set when a failed chunked forward could not be rolled back: every later forward is
    /// refused (a retry would otherwise append at wrong positions).
    poisoned: bool,
}

/// Per-layer (K, V) stores produced by one forward, committed only if it succeeds.
pub(crate) type NewKv = Vec<Option<(Array, Array)>>;
/// Per-layer recurrent states produced by one forward (linear-attention layers).
pub(crate) type NewLinear = Vec<Option<crate::linear::LinearState>>;

/// What [`KvCache::rollback`] needs to undo a chunked forward (see [`KvCache::checkpoint`]).
pub(crate) struct Checkpoint {
    len: usize,
    /// Per layer: (first storage row, K rows, V rows), copies of rows the call will overwrite
    /// while they are still visible after `len`.
    saved: Vec<Vec<(usize, Array, Array)>>,
    /// The linear layers' states before the call (handles: while held, the chunks cannot update
    /// those buffers in place, so they stay intact).
    linear: NewLinear,
}

impl KvCache {
    /// An empty cache for `layers` layers (checked against the model in `LlamaModel::new_cache_with`).
    pub(crate) fn new(layers: usize, config: KvCacheConfig) -> KvCache {
        KvCache { config, layers: (0..layers).map(|_| None).collect(), linear: (0..layers).map(|_| None).collect(), len: 0, poisoned: false }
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
        self.layers.iter().flatten().map(|(k, _)| k.shape()[2]).next().unwrap_or(0)
    }

    /// Bytes of K and V storage currently reserved, all layers, plus the linear layers' states.
    pub fn bytes(&self) -> usize {
        let kv: usize = self.layers.iter().flatten().map(|(k, v)| (k.size() + v.size()) * k.dtype().size()).sum();
        kv + self.linear.iter().flatten().map(|s| s.conv.size() * s.conv.dtype().size() + s.s.size() * s.s.dtype().size()).sum::<usize>()
    }

    /// Layer `i`'s recurrent state, if it is a linear-attention layer that has seen tokens.
    pub fn linear_state(&self, i: usize) -> Option<&crate::linear::LinearState> {
        self.linear.get(i).and_then(Option::as_ref)
    }

    /// The stores of every layer (to evaluate them, e.g. between prefill chunks).
    pub(crate) fn arrays(&self) -> Vec<&Array> {
        let states = self.linear.iter().flatten().flat_map(|s| [&s.conv, &s.s]);
        self.layers.iter().flatten().flat_map(|(k, v)| [k, v]).chain(states).collect()
    }

    /// Layer `layer`'s raw K and V stores (the physical layout of docs/FP_CONTRACT.md "KV cache
    /// modes": position j at row `config().layout().row(j)`; packed U32 rows when quantised),
    /// or `None` before the first forward. For inspection and tests.
    pub fn stores(&self, layer: usize) -> Option<(&Array, &Array)> {
        self.layers.get(layer)?.as_ref().map(|(k, v)| (k, v))
    }

    pub(crate) fn commit(&mut self, new: NewKv, linear: NewLinear, t: usize) {
        self.layers = new;
        self.linear = linear;
        self.len += t;
    }

    /// Prepare to undo a forward of `t` tokens that runs as several chunks, each evaluated and
    /// committed in turn. The chunks keep updating the cache's buffers in place (no copy of the
    /// cache): rows below `len` are never written in full mode, so the checkpoint is `len` plus,
    /// in window mode, evaluated copies of the ring rows the call will overwrite while a query
    /// at `len` still sees them, positions `[max(S, len + 1 - W), min(len, len + t - R))`: at
    /// most `min(W - 1, t - chunk)` rows per layer, none for a fresh cache.
    pub(crate) fn checkpoint(&self, t: usize) -> Result<Checkpoint> {
        let (len, layout) = (self.len, self.config.layout());
        let mut saved: Vec<Vec<(usize, Array, Array)>> = self.layers.iter().map(|_| vec![]).collect();
        let (s, w, r) = (layout.sinks as usize, layout.window as usize, layout.ring as usize);
        let (a, b) = (s.max((len + 1).saturating_sub(w)), len.min((len + t).saturating_sub(r)));
        if r > 0 && a < b {
            // real copies: a slice would be a view of the buffer the chunks overwrite in place
            let copy = |x: &Array, row: usize, n: usize| -> Result<Array> {
                let sl = x.try_slice(2, row, row + n)?;
                Array::op(Prim::Copy, sl.dtype(), sl.shape().to_vec(), sl.device(), vec![sl])
            };
            for (keep, layer) in saved.iter_mut().zip(&self.layers) {
                if let Some((k, v)) = layer {
                    for (row, n) in row_runs(layout, a, b) {
                        keep.push((row, copy(k, row, n)?, copy(v, row, n)?));
                    }
                }
            }
            let roots: Vec<&Array> = saved.iter().flatten().flat_map(|(_, k, v)| [k, v]).collect();
            crate::eval(&roots)?;
        }
        Ok(Checkpoint { len, saved, linear: self.linear.clone() })
    }

    /// Undo a failed chunked forward: `len` and every row visible after it return to their
    /// state at [`KvCache::checkpoint`]. Rows at or beyond `len` (and evicted ring rows) may keep
    /// the failed call's data; nothing reads them before they are rewritten. The stores are
    /// evaluated here, so a cache left holding a failed chunk's pending graph re-runs it once;
    /// if that fails too, the cache refuses every later forward.
    pub(crate) fn rollback(&mut self, ck: Checkpoint) {
        self.len = ck.len;
        self.linear = ck.linear;
        let restored = (|| -> Result<()> {
            for (layer, keep) in self.layers.iter_mut().zip(ck.saved) {
                if let Some((k, v)) = layer {
                    for (row, sk, sv) in keep {
                        *k = Array::try_write_slice(k, &sk, 2, row)?;
                        *v = Array::try_write_slice(v, &sv, 2, row)?;
                    }
                }
            }
            crate::eval(&self.arrays())
        })();
        if restored.is_err() {
            self.poisoned = true;
        }
    }

    /// Write layer `i`'s new keys and values (k, v [1, Hkv, T, D], post-RoPE) at positions
    /// `len .. len + T` and attend `q` [1, H, T, D] over the cache. Returns the attention output
    /// [1, H, T, D] and the layer's new stores (to commit).
    pub(crate) fn attend(&self, i: usize, q: &Array, k: &Array, v: &Array, scale: f32, attn: crate::AttnImpl) -> Result<(Array, (Array, Array))> {
        let cfg = &self.config;
        if self.poisoned {
            return Err(Error::Unsupported("this KV cache was left inconsistent by a failed forward whose rollback also failed: start a new cache".into()));
        }
        if attn != crate::AttnImpl::Exact && (cfg.window.is_some() || cfg.quant.is_some()) {
            return Err(Error::Unsupported(format!(
                "flash attention runs on the full bf16 cache only; the KV cache mode {cfg:?} defines its own (exact) attention: use the default attention"
            )));
        }
        let (offset, t) = (self.len, k.shape()[2]);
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
            None => (k.clone(), v.clone()),
        };
        let target = cfg.rows_at(need);
        let append = |buf: Option<&Array>, new: &Array| -> Result<Array> {
            let mut store = match buf {
                Some(b) if b.shape()[2] >= target => b.clone(),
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
            (None, None) => attn.attend(q, &kb.try_slice(2, 0, need)?, &vb.try_slice(2, 0, need)?, scale, AttnMask::Causal { offset: off32, window: 0 })?,
            (None, Some(qz)) if t > 1 => {
                // multi-row calls: attention over the dequantised rows (FP_CONTRACT)
                let dk = Array::try_kv_dequantize(&kb.try_slice(2, 0, need)?, d, qz, q.dtype())?;
                let dv = Array::try_kv_dequantize(&vb.try_slice(2, 0, need)?, d, qz, q.dtype())?;
                Array::try_attention(q, &dk, &dv, scale, AttnMask::Causal { offset: off32, window: 0 })?
            }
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
                        None => rows.try_contiguous(),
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

// ---- memory accounting --------------------------------------------------------------------

/// KV memory of a model at a context length in a mode (see [`estimate`]).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct KvEstimate {
    /// K + V bytes per cached token, all layers (one stored row each).
    pub bytes_per_token: usize,
    /// Storage rows reserved per layer at that context.
    pub rows: usize,
    /// K + V bytes reserved, all layers.
    pub bytes: usize,
    /// Extra bytes while the last growth copies the old rows into the new buffers: growing
    /// from C to C' rows holds C + C' rows per layer until the copy completes. An upper bound:
    /// every layer's old buffer, since one evaluation may keep all of them alive together.
    pub growth_bytes: usize,
    /// Temporaries of one layer's multi-row (prefill) KV attention beyond the stores: full
    /// quantised mode dequantises every cached row of the layer to dense K and V; window mode
    /// gathers the call's key range (at most `S + W + chunk` rows, dequantised when quantised)
    /// and splits the scores and probabilities into blocks of at most 128 MiB each. Eval's
    /// batch flushes (256 MiB) bound how many layers' temporaries are alive together.
    pub transient_bytes: usize,
    /// `bytes + growth_bytes + transient_bytes`: what [`check_memory`] counts.
    pub peak_bytes: usize,
}

/// Rows of the growth step below `rows` (the capacity a cache of `rows` rows grew from), or 0
/// if `rows` is the first allocation's size.
fn rows_before_growth(rows: usize) -> usize {
    if rows <= KV_MIN_CAPACITY {
        0
    } else if rows <= KV_GROWTH_STEP {
        (rows - 1).next_power_of_two() / 2
    } else {
        (rows - 1) / KV_GROWTH_STEP * KV_GROWTH_STEP
    }
}

/// KV bytes for `context` tokens of a model with `layers`, `kv_heads` and `head_dim`, activations
/// in `dt`, in mode `cfg`. Full mode reserves [`KvCacheConfig::rows_at`] rows (growth); window
/// mode at most `S + W + chunk` rows. The peak adds the growth overlap and the prefill
/// attention temporaries (see [`KvEstimate`]).
pub fn estimate(layers: usize, kv_heads: usize, head_dim: usize, dt: Dtype, context: usize, cfg: &KvCacheConfig) -> KvEstimate {
    let per_row = cfg.row_bytes(head_dim, dt);
    let bytes_per_token = 2 * layers * kv_heads * per_row;
    let rows = cfg.rows_at(context);
    let bytes = bytes_per_token.saturating_mul(rows);
    let growth_bytes = bytes_per_token.saturating_mul(rows_before_growth(rows));
    // dense K + V rows of one layer
    let dense = |n: usize| 2usize.saturating_mul(kv_heads).saturating_mul(n).saturating_mul(head_dim * dt.size());
    let transient_bytes = match (cfg.max_rows(), cfg.quant) {
        (None, None) => 0, // attention reads the stores directly
        (None, Some(_)) => dense(context),
        (Some(m), quant) => {
            let keys = context.min(m);
            // the packed gather (quantised), its dense copy, scores and probabilities blocks
            let packed = if quant.is_some() { 2usize.saturating_mul(kv_heads).saturating_mul(keys).saturating_mul(per_row) } else { 0 };
            dense(keys).saturating_add(packed).saturating_add(2 * KV_PREFILL_SCRATCH)
        }
    };
    let peak_bytes = bytes.saturating_add(growth_bytes).saturating_add(transient_bytes);
    KvEstimate { bytes_per_token, rows, bytes, growth_bytes, transient_bytes, peak_bytes }
}

/// Fraction of Metal's recommended working set that weights plus KV may use.
pub const WORKING_SET_FRACTION: f64 = 0.9;

/// Refuse a context whose peak KV estimate ([`KvEstimate::peak_bytes`]: stores, growth overlap,
/// prefill temporaries) plus `weight_bytes` exceeds [`WORKING_SET_FRACTION`] of the device's
/// recommended working set (or of physical memory, if smaller). Returns the limit.
pub fn check_memory(weight_bytes: usize, kv: &KvEstimate) -> Result<u64> {
    let info = crate::device_info()?;
    let mut limit = (info.recommended_working_set as f64 * WORKING_SET_FRACTION) as u64;
    if let Some(p) = info.physical_memory {
        limit = limit.min((p as f64 * WORKING_SET_FRACTION) as u64);
    }
    let want = weight_bytes as u64 + kv.peak_bytes as u64;
    if want > limit {
        let gb = |b: u64| b as f64 / 1e9;
        return Err(Error::Unsupported(format!(
            "weights {:.1} GB + KV cache {:.1} GB at peak ({:.1} GB stored, {:.1} GB while growing, {:.1} GB prefill temporaries; {} rows/layer, {} bytes/token) exceed {:.0}% of the recommended working set ({:.1} GB): use a window, KV quantisation or a shorter context",
            gb(weight_bytes as u64),
            gb(kv.peak_bytes as u64),
            gb(kv.bytes as u64),
            gb(kv.growth_bytes as u64),
            gb(kv.transient_bytes as u64),
            kv.rows,
            kv.bytes_per_token,
            WORKING_SET_FRACTION * 100.0,
            gb(limit)
        )));
    }
    Ok(limit)
}

// ---- ops ----------------------------------------------------------------------------------

fn u32_of(v: usize, what: &str) -> Result<u32> {
    u32::try_from(v).map_err(|_| Error::Unsupported(format!("{what} beyond 2^32-1")))
}

impl Array {
    /// Quantise rows of the last axis (D values) into packed U32 rows [.., row words]
    /// (docs/FP_CONTRACT.md "KV cache modes", quantised cache). Never fails on data: a group
    /// with a non-finite value is stored poisoned (dequantises to NaN).
    pub fn try_kv_quantize(&self, quant: KvQuant) -> Result<Array> {
        self.require_float("kv_quantize")?;
        let nd = self.ndim();
        let d = if nd == 0 { 0 } else { self.shape()[nd - 1] };
        quant.check(d).map_err(|e| invalid(format!("kv_quantize: {e}")))?;
        u32_of(self.size() / d * (d / quant.group as usize), "kv_quantize groups")?;
        let mut shape = self.shape().to_vec();
        shape[nd - 1] = quant.row_words(d, self.dtype());
        Array::op(Prim::KvQuantize(quant), Dtype::U32, shape, self.device(), vec![self.try_contiguous()?])
    }

    /// The dense rows [B, Hkv, N, d] in `dt` of a quantised store view [B, Hkv, N, row words]
    /// (rows contiguous, heads evenly spaced: e.g. a slice of a cache buffer along axis 2).
    pub fn try_kv_dequantize(store: &Array, d: usize, quant: KvQuant, dt: Dtype) -> Result<Array> {
        quant.check(d).map_err(|e| invalid(format!("kv_dequantize: {e}")))?;
        let ok = store.dtype() == Dtype::U32
            && dt.is_float()
            && store.ndim() == 4
            && store.shape()[3] == quant.row_words(d, dt)
            && crate::layout::kv_head_stride(store.shape(), store.strides()).is_some();
        if !ok {
            return Err(invalid(format!("kv_dequantize: store {:?} {:?} is not [B, Hkv, N, {}] U32 rows", store.shape(), store.dtype(), quant.row_words(d, dt))));
        }
        let s = store.shape();
        Array::op(Prim::KvDequantize(quant), dt, vec![s[0], s[1], s[2], d], store.device(), vec![store.clone()])
    }

    /// Attention of `q` [B, H, Tq, D] (query row i at position `offset + i`) over KV-cache stores
    /// `k`, `v` [B, Hkv, rows, D] (q's dtype) or packed [B, Hkv, rows, row words] (U32, with
    /// `quant`), position j read from row `layout.row(j)`; each query sees its visible set in
    /// logical order (docs/FP_CONTRACT.md "KV cache modes").
    pub fn try_kv_attention(q: &Array, k: &Array, v: &Array, scale: f32, offset: u32, layout: KvLayout, quant: Option<KvQuant>) -> Result<Array> {
        q.require_float("kv_attention")?;
        let (qs, ks) = (q.shape(), k.shape());
        let shapes = q.ndim() == 4 && k.ndim() == 4 && ks == v.shape() && qs[0] == ks[0] && ks[1] > 0 && qs[1] % ks[1] == 0 && qs[3] <= 256 && qs[3] > 0;
        if !shapes || q.device() != k.device() || q.device() != v.device() || k.dtype() != v.dtype() || !scale.is_finite() {
            return Err(invalid(format!("kv_attention: q {qs:?}, k {ks:?}, v {:?}: need [B, H, Tq, D] and two equal [B, Hkv, rows, E], H % Hkv == 0, 0 < D <= 256", v.shape())));
        }
        let d = qs[3];
        let (want_dt, want_e) = match quant {
            Some(qz) => {
                qz.check(d).map_err(|e| invalid(format!("kv_attention: {e}")))?;
                (Dtype::U32, qz.row_words(d, q.dtype()))
            }
            None => (q.dtype(), d),
        };
        if k.dtype() != want_dt || ks[3] != want_e {
            return Err(invalid(format!("kv_attention: stores {:?} {ks:?} must be {want_dt:?} rows of {want_e}", k.dtype())));
        }
        let tq = qs[2];
        let last = (offset as usize).checked_add(tq).filter(|&e| e >= 1 && u32::try_from(e).is_ok()).ok_or_else(|| invalid(format!("kv_attention: offset {offset} + Tq {tq} must be in 1..2^32")))?;
        let (s, w, r) = (layout.sinks as usize, layout.window as usize, layout.ring as usize);
        if (r > 0 && (w == 0 || r < w)) || (s > 0 && w == 0) {
            return Err(invalid(format!("kv_attention: layout {layout:?} needs a window, and a ring of at least the window")));
        }
        // every row reads the store after all Tq writes: the last write must not have evicted
        // a key the first row sees, so R >= W + Tq - 1 (FP_CONTRACT "Physical layout")
        if r > 0 && r + 1 < w + tq {
            return Err(invalid(format!("kv_attention: a ring of {r} rows cannot serve {tq} query rows with window {w}: need ring >= window + Tq - 1")));
        }
        let rows_needed = if r == 0 { last } else { last.min(s + r) };
        if ks[2] < rows_needed {
            return Err(invalid(format!("kv_attention: stores hold {} rows; positions up to {} need {rows_needed}", ks[2], last - 1)));
        }
        u32_of(ks[0] * ks[1] * ks[2] * ks[3], "kv store elements")?;
        u32_of(qs[0] * qs[1] * tq, "attention rows")?;
        let ins = vec![q.try_contiguous()?, k.try_contiguous()?, v.try_contiguous()?];
        Array::op(Prim::KvAttention { scale_bits: scale.to_bits(), offset, layout, quant }, q.dtype(), qs.to_vec(), q.device(), ins)
    }

    /// [`Array::try_kv_attention`] from precomputed rounded dot products (the multi-row
    /// schedule): `dots` [B, Hkv, G·Tq, nu] holds `R(dot_chain_d(q, k_j))` for query head
    /// `hk·G + g` and query row i at row `g·Tq + i`, key position j at column j (j < sinks) or
    /// `j - shift`; `values` [B, Hkv, nu, D] the (dequantised) values at the same columns.
    /// Output [B, Hkv·G, Tq, D]. `layout` must have no ring (the columns are a gathered range).
    pub fn try_kv_attention_dots(dots: &Array, values: &Array, scale: f32, offset: u32, tq: usize, layout: KvLayout, shift: u32) -> Result<Array> {
        dots.require_float("kv_attention_dots")?;
        let (ds, vs) = (dots.shape(), values.shape());
        let ok = dots.ndim() == 4
            && values.ndim() == 4
            && dots.dtype() == values.dtype()
            && dots.device() == values.device()
            && ds[0] == vs[0]
            && ds[1] == vs[1]
            && ds[3] == vs[2]
            && tq > 0
            && ds[2] % tq == 0
            && vs[3] > 0
            && vs[3] <= 256
            && layout.ring == 0
            && scale.is_finite();
        if !ok {
            return Err(invalid(format!("kv_attention_dots: dots {ds:?}, values {vs:?}, Tq {tq}, layout {layout:?}")));
        }
        let last = (offset as usize).checked_add(tq - 1).filter(|&e| u32::try_from(e + 1).is_ok()).ok_or_else(|| invalid(format!("kv_attention_dots: offset {offset} + Tq {tq} beyond 2^32")))?;
        // every visible column exists: window positions (non-decreasing starts) are >= shift
        let (s, sh) = (layout.sinks as usize, shift as usize);
        let first = layout.visible(offset as usize);
        let max_col = if last < s { last } else { last.checked_sub(sh).unwrap_or(usize::MAX) };
        if max_col >= ds[3] || (first.n > first.s_vis && first.w0 < sh) {
            return Err(invalid(format!("kv_attention_dots: {} columns cannot hold positions up to {last} with shift {shift}", ds[3])));
        }
        u32_of(ds.iter().product(), "dot products")?;
        let tq32 = u32_of(tq, "query rows")?;
        let (dots, values) = (dots.try_contiguous()?, values.try_contiguous()?);
        let pm = Array::op(Prim::KvSoftmaxDots { scale_bits: scale.to_bits(), offset, layout, shift, tq: tq32 }, dots.dtype(), ds.to_vec(), dots.device(), vec![dots.clone()])?;
        let om = pm.try_matmul(&values)?;
        let o = Array::op(Prim::KvPvFix { offset, layout, shift, tq: tq32 }, om.dtype(), om.shape().to_vec(), om.device(), vec![om, pm, values])?;
        o.try_reshape(&[ds[0], ds[1] * (ds[2] / tq), tq, vs[3]])
    }
}

/// Kernel parameters of a KV attention or dequantise node.
fn kv_params(q: &[usize], store: &Array, d: usize, offset: u32, layout: KvLayout, quant: Option<KvQuant>, scale: f32) -> Result<KvParams> {
    let ks = store.shape();
    let kv_hs = crate::layout::kv_head_stride(ks, store.strides()).ok_or_else(|| Error::Internal("KV store is not head-strided".into()))?;
    Ok(KvParams {
        b: u32_of(q[0], "batch")?,
        h: u32_of(q[1], "heads")?,
        hkv: u32_of(ks[1], "kv heads")?,
        tq: u32_of(q[2], "query rows")?,
        d: u32_of(d, "head dim")?,
        offset,
        sinks: layout.sinks,
        window: layout.window,
        ring: layout.ring,
        tk: 0,
        i0: 0,
        c: 0,
        scale,
        kv_hs: u32_of(kv_hs, "kv head stride")?,
        row_len: u32_of(ks[3], "kv row")?,
        group: quant.map_or(0, |q| q.group),
        shift: 0,
        nu: 0,
    })
}

fn kind(quant: Option<KvQuant>) -> &'static str {
    match quant.map(|q| q.bits) {
        Some(8) => "_q8",
        Some(_) => "_q4",
        None => "",
    }
}

/// GPU stream of the KV-cache prims. Returns the number of dispatches.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_gpu(
    (ctx, enc): (&kernels::Context, &crate::eval::NodeEncoder),
    prim: Prim,
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
    scratch: &mut Vec<Arc<Storage>>,
) -> Result<usize> {
    let dt = node.dtype();
    match prim {
        Prim::KvQuantize(qz) => {
            let x = &inputs[0];
            let d = x.shape()[x.ndim() - 1];
            let rows = x.size() / d;
            let groups = rows * (d / qz.group as usize);
            enc.set_pipeline(&*ctx.pipeline(&format!("kv_quantize{}_{}", qz.bits, x.dtype().name()))?);
            enc.set_buffer(0, ins[0].buffer(), x.offset() * x.dtype().size());
            enc.set_buffer(1, out.buffer(), 0);
            enc.set_value(2, u32_of(rows, "kv rows")?);
            enc.set_value(3, u32_of(d, "head dim")?);
            enc.set_value(4, qz.group);
            enc.dispatch_threads(MTLSize::x(groups), MTLSize::x(THREADGROUP));
            Ok(1)
        }
        Prim::KvDequantize(qz) => {
            let st = &inputs[0];
            let s = st.shape();
            let d = node.shape()[3];
            let mut p = kv_params(&[s[0], s[1], 1, d], st, d, 0, KvLayout::FULL, Some(qz), 0.0)?;
            p.tk = u32_of(s[2], "kv rows")?;
            enc.set_pipeline(&*ctx.pipeline(&format!("kv_dequantize{}_{}", qz.bits, dt.name()))?);
            enc.set_buffer(0, ins[0].buffer(), st.offset() * 4);
            enc.set_buffer(1, out.buffer(), 0);
            enc.set_bytes(2, &p.to_bytes());
            enc.dispatch_threads(MTLSize::new(d, s[2], s[0] * s[1]), MTLSize::new(d.min(THREADGROUP), 1, 1));
            Ok(1)
        }
        Prim::KvAttention { scale_bits, offset, layout, quant } => {
            let (q, k) = (&inputs[0], &inputs[1]);
            let qs = q.shape().to_vec();
            let d = qs[3];
            let mut p = kv_params(&qs, k, d, offset, layout, quant, dt.load(dt.store(f32::from_bits(scale_bits))))?;
            let (heads, tq) = (qs[0] * qs[1], qs[2]);
            // visible counts never decrease with the position: the last row has the most keys
            let tk = layout.visible(offset as usize + tq - 1).n;
            p.tk = u32_of(tk, "visible keys")?;
            let row_bytes = heads.checked_mul(tk).and_then(|x| x.checked_mul(dt.size())).ok_or_else(|| Error::Unsupported("kv attention scratch size".into()))?;
            let forced = QUERY_CHUNK_ROWS.load(std::sync::atomic::Ordering::Relaxed);
            let c = if forced > 0 { forced } else { KV_SCRATCH / row_bytes.max(1) }.clamp(1, tq);
            let sc = Arc::new(Storage::alloc(row_bytes * c)?);
            let es = k.dtype().size();
            let (scores, softmax, pv) = (
                ctx.pipeline(&format!("kv_scores{}_{}", kind(quant), dt.name()))?,
                ctx.pipeline(&format!("kv_softmax_{}", dt.name()))?,
                ctx.pipeline(&format!("kv_pv{}_{}", kind(quant), dt.name()))?,
            );
            let mut dispatches = 0;
            for i0 in (0..tq).step_by(c) {
                let cc = c.min(tq - i0);
                (p.i0, p.c) = (i0 as u32, cc as u32); // < tq, which fits u32
                let rows = heads * cc;
                let pbytes = p.to_bytes();
                enc.set_pipeline(&scores);
                enc.set_buffer(0, ins[0].buffer(), q.offset() * dt.size());
                enc.set_buffer(1, ins[1].buffer(), k.offset() * es);
                enc.set_buffer(2, sc.buffer(), 0);
                enc.set_bytes(3, &pbytes);
                enc.dispatch_threads(MTLSize::new(tk, rows, 1), MTLSize::x(THREADGROUP));
                enc.set_pipeline(&softmax);
                enc.set_buffer(0, sc.buffer(), 0);
                enc.set_bytes(1, &pbytes);
                enc.dispatch_threadgroups(MTLSize::x(rows), MTLSize::x(THREADGROUP));
                enc.set_pipeline(&pv);
                enc.set_buffer(0, sc.buffer(), 0);
                enc.set_buffer(1, ins[2].buffer(), inputs[2].offset() * es);
                enc.set_buffer(2, out.buffer(), 0);
                enc.set_bytes(3, &pbytes);
                let width = d.min(pv.max_total_threads_per_threadgroup());
                enc.dispatch_threads(MTLSize::new(d, rows, 1), MTLSize::new(width, 1, 1));
                dispatches += 3;
            }
            scratch.push(sc);
            Ok(dispatches)
        }
        Prim::KvSoftmaxDots { .. } | Prim::KvPvFix { .. } => {
            let (scale_bits, offset, layout, shift, tq) = match prim {
                Prim::KvSoftmaxDots { scale_bits, offset, layout, shift, tq } => (scale_bits, offset, layout, shift, tq),
                Prim::KvPvFix { offset, layout, shift, tq } => (0, offset, layout, shift, tq),
                _ => return Err(Error::Internal("not a multi-row KV prim".into())),
            };
            let ds = inputs[0].shape();
            let rows = ds[0] * ds[1] * ds[2];
            let g = ds[2] / tq as usize;
            let (nu, d) = match prim {
                Prim::KvPvFix { .. } => (inputs[1].shape()[3], ds[3]),
                _ => (ds[3], 0),
            };
            let mut p = KvParams {
                b: u32_of(ds[0], "batch")?,
                h: u32_of(ds[1] * g, "heads")?,
                hkv: u32_of(ds[1], "kv heads")?,
                tq,
                d: u32_of(d, "head dim")?,
                offset,
                sinks: layout.sinks,
                window: layout.window,
                ring: 0,
                scale: dt.load(dt.store(f32::from_bits(scale_bits))),
                shift,
                nu: u32_of(nu, "keys")?,
                ..KvParams::default()
            };
            p.c = tq;
            let es = dt.size();
            if let Prim::KvSoftmaxDots { .. } = prim {
                enc.set_pipeline(&*ctx.pipeline(&format!("kv_softmax_dots_{}", dt.name()))?);
                enc.set_buffer(0, ins[0].buffer(), inputs[0].offset() * es);
                enc.set_buffer(1, out.buffer(), 0);
                enc.set_bytes(2, &p.to_bytes());
                enc.dispatch_threadgroups(MTLSize::x(rows), MTLSize::x(THREADGROUP));
            } else {
                let fix = ctx.pipeline(&format!("kv_pv_fix_{}", dt.name()))?;
                enc.set_pipeline(&fix);
                for j in 0..3 {
                    enc.set_buffer(j, ins[j].buffer(), inputs[j].offset() * es);
                }
                enc.set_buffer(3, out.buffer(), 0);
                enc.set_bytes(4, &p.to_bytes());
                enc.dispatch_threads(MTLSize::new(d, rows, 1), MTLSize::new(d.min(fix.max_total_threads_per_threadgroup()), 1, 1));
            }
            Ok(1)
        }
        p => Err(Error::Internal(format!("{p:?} is not a KV-cache prim"))),
    }
}

/// The window of `st` that view `a` addresses, as stored bits.
fn bits_of(st: &Storage, a: &Array) -> Result<Win<u32>> {
    let (lo, hi) = span(a.shape(), a.strides(), a.offset());
    Ok(Win::new(st.read_bits_range(a.dtype(), lo, hi)?, lo))
}

/// CPU stream of the KV-cache prims (the spec, executed directly): stored bits of the output.
pub(crate) fn run_cpu(prim: Prim, node: &Array, inputs: &[Array], ins: &[Arc<Storage>]) -> Result<Vec<u32>> {
    let odt = node.dtype();
    match prim {
        Prim::KvQuantize(qz) => {
            let x = &inputs[0];
            let xb = bits_of(&ins[0], x)?;
            let d = x.shape()[x.ndim() - 1];
            let rows = x.size() / d;
            let out = crate::moe::par_map(rows, |r| {
                let row: Vec<f32> = (0..d).map(|c| x.dtype().load(xb[x.offset() + r * d + c])).collect();
                reference::kvcache::quantize_row(&row, qz, x.dtype())
            })?;
            Ok(out.into_iter().flatten().collect())
        }
        Prim::KvDequantize(qz) => {
            let st = &inputs[0];
            let sb = bits_of(&ins[0], st)?;
            let s = st.shape();
            let (w, d) = (s[3], node.shape()[3]);
            let hs = crate::layout::kv_head_stride(s, st.strides()).ok_or_else(|| Error::Internal("KV store is not head-strided".into()))?;
            let out = crate::moe::par_map(s[0] * s[1] * s[2], |r| {
                let (hd, j) = (r / s[2], r % s[2]);
                let base = st.offset() + hd * hs + j * w;
                let row: Vec<u32> = (0..w).map(|c| sb[base + c]).collect();
                reference::kvcache::dequantize_row(&row, qz, d, odt).into_iter().map(|x| odt.store(x)).collect::<Vec<u32>>()
            })?;
            Ok(out.into_iter().flatten().collect())
        }
        Prim::KvAttention { scale_bits, offset, layout, quant } => {
            let (q, k, v) = (&inputs[0], &inputs[1], &inputs[2]);
            let qs = q.shape();
            let (b, h, tq, d) = (qs[0], qs[1], qs[2], qs[3]);
            let (hkv, rows, e) = (k.shape()[1], k.shape()[2], k.shape()[3]);
            let qb = bits_of(&ins[0], q)?;
            let qv: Vec<f32> = (0..q.size()).map(|i| odt.load(qb[q.offset() + i])).collect();
            // every stored row of every KV head as loaded / dequantised values
            let load = |a: &Array, st: &Storage| -> Result<Vec<Vec<f32>>> {
                let ab = bits_of(st, a)?;
                crate::moe::par_map(b * hkv, |hd| {
                    let base = a.offset() + hd * rows * e;
                    match quant {
                        Some(qz) => (0..rows)
                            .flat_map(|j| {
                                let row: Vec<u32> = (0..e).map(|c| ab[base + j * e + c]).collect();
                                reference::kvcache::dequantize_row(&row, qz, d, odt)
                            })
                            .collect(),
                        None => (0..rows * d).map(|x| odt.load(ab[base + x])).collect(),
                    }
                })
            };
            let (kh, vh) = (load(k, &ins[1])?, load(v, &ins[2])?);
            let spec = reference::kvcache::Spec { d, scale_t: odt.load(odt.store(f32::from_bits(scale_bits))), layout, dt: odt };
            let out = crate::moe::par_map(b * h * tq, |row| {
                let (i, hh, bb) = (row % tq, (row / tq) % h, row / (tq * h));
                let hd = bb * hkv + hh / (h / hkv);
                let (kr, vr) = (&kh[hd], &vh[hd]);
                let at = |j: usize| layout.row(j) * d;
                let o = reference::kvcache::attention_row(&spec, &qv[row * d..(row + 1) * d], |j| &kr[at(j)..at(j) + d], |j| &vr[at(j)..at(j) + d], offset as usize + i);
                o.into_iter().map(|x| odt.store(x)).collect::<Vec<u32>>()
            })?;
            Ok(out.into_iter().flatten().collect())
        }
        Prim::KvSoftmaxDots { scale_bits, offset, layout, shift, tq } => {
            let dm = &inputs[0];
            let ds = dm.shape();
            let (tq, nu) = (tq as usize, ds[3]);
            let db = bits_of(&ins[0], dm)?;
            let col = |j: usize| if j < layout.sinks as usize { j } else { j - shift as usize };
            let scale_t = odt.load(odt.store(f32::from_bits(scale_bits)));
            let out = crate::moe::par_map(ds[0] * ds[1] * ds[2], |r| {
                let p = offset as usize + r % tq;
                let base = dm.offset() + r * nu;
                let probs = reference::kvcache::probabilities_from_dots(odt, scale_t, layout, |j| odt.load(db[base + col(j)]), p);
                let mut row = vec![odt.store(0.0); nu];
                for (j, pr) in probs {
                    row[col(j)] = odt.store(pr);
                }
                row
            })?;
            Ok(out.into_iter().flatten().collect())
        }
        Prim::KvPvFix { offset, layout, shift, tq } => {
            let (om, pm, vals) = (&inputs[0], &inputs[1], &inputs[2]);
            let (os, nu) = (om.shape(), pm.shape()[3]);
            let (tq, d) = (tq as usize, os[3]);
            let g = os[2] / tq;
            let (ob, pb, vb) = (bits_of(&ins[0], om)?, bits_of(&ins[1], pm)?, bits_of(&ins[2], vals)?);
            let col = |j: usize| if j < layout.sinks as usize { j } else { j - shift as usize };
            let out = crate::moe::par_map(os[0] * os[1] * os[2], |r| {
                let (i, hd) = (r % tq, r / (tq * g));
                let vis = layout.visible(offset as usize + i);
                (0..d)
                    .map(|dd| {
                        let o = ob[om.offset() + r * d + dd];
                        let x = odt.load(o);
                        if x != 0.0 && !x.is_nan() {
                            return o;
                        }
                        let pr = |l: usize| odt.load(pb[pm.offset() + r * nu + col(vis.pos(l))]);
                        let v = |l: usize| odt.load(vb[vals.offset() + (hd * nu + col(vis.pos(l))) * d + dd]);
                        odt.store(reference::linalg::dot_chain(vis.n, pr, v))
                    })
                    .collect::<Vec<u32>>()
            })?;
            Ok(out.into_iter().flatten().collect())
        }
        p => Err(Error::Internal(format!("{p:?} is not a KV-cache prim"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// At the scale of the review finding (Qwen3-VL-4B: 8 KV heads x 4 query heads each, window
    /// 32k + 4 sinks, chunk 512, bf16) a window-mode chunk's scores run in blocks of at most
    /// KV_PREFILL_SCRATCH bytes instead of one block of over 1 GB.
    #[test]
    fn window_prefill_scores_are_split_within_the_scratch_budget() {
        let keys = 4 + 32_768 + 512 - 1;
        let row_bytes = 8 * 4 * keys * 2;
        let rows = prefill_block_rows(row_bytes, 512);
        assert!(rows > 1 && rows < 512 && rows * row_bytes <= KV_PREFILL_SCRATCH, "{rows} rows of {row_bytes} bytes");
        assert!(512 * row_bytes > 1_000_000_000, "the unsplit block is over 1 GB");
        assert_eq!(prefill_block_rows(100, 7), 7);
        assert_eq!(prefill_block_rows(usize::MAX, 7), 1);
    }

    #[test]
    fn rows_before_growth_follows_the_growth_steps() {
        for (rows, from) in [(256, 0), (300, 256), (512, 256), (32_768, 16_384), (33_284, 32_768), (65_536, 32_768), (98_304, 65_536)] {
            assert_eq!(rows_before_growth(rows), from, "{rows}");
        }
    }
}
