//! KV memory accounting: [`estimate`] and [`check_memory`] (docs/inference.md, "KV cache").
//!
//! Every term follows a code path: the stores ([`KvCacheConfig::rows_at`]), the old buffers a
//! growth keeps alive until eval's next batch flush, what a chunked call keeps for its
//! rollback (`KvCache::begin_chunk`: saved ring rows on the GPU, the whole stores on the CPU),
//! and the multi-row attention temporaries of the layers alive before a flush releases them
//! (`ceil(256 MiB / per layer) + 1` layers, at most every layer).

use super::{KV_MIN_CAPACITY, KV_GROWTH_STEP, KvCacheConfig, block_rows};
use crate::{Device, Dtype, Error, Result};
use kernels::metal::PAGE_SIZE;

/// Bytes of outputs eval can hold before the inputs they consumed are released. Eval's batch flush
/// (`BATCH_MAX_BYTES`, 256 MiB, in eval.rs) starts once the outputs since the last flush reach
/// that, but it waits for the oldest command buffer only while a newer one is queued behind it: the
/// waited-for buffer (up to the limit), the queued one and the open one (submitted at a quarter of
/// the limit, plus the node that crossed it) are all alive, so with node-sized outputs the real
/// worst case is about twice the limit. Counted as two limits; a release comes up to three command
/// buffers later than a single-limit count says.
const EVAL_FLUSH_BYTES: usize = 2 * (256 << 20);

/// The model dimensions a KV estimate needs.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct KvDims {
    pub layers: usize,
    /// Query heads (the multi-row window schedule's scores have one row per query head).
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// Activation dtype.
    pub dt: Dtype,
    /// The model's device: the CPU stream keeps a chunked call's rollback state differently
    /// (and allocates no GPU attention scratch).
    pub device: Device,
    /// The attention implementation (`LlamaModel::attn_impl`): flash attention allocates no
    /// score scratch.
    pub attn: crate::AttnImpl,
}

/// How a cache is used after its first call: whether [`estimate`] must allow for the
/// rollback copies of a later chunked call.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum KvUse {
    /// One prompt call, then single-token decode steps (`generate`, `bench_long`): no later
    /// call runs as several chunks, so no rollback copies.
    PromptThenDecode,
    /// Later calls of any length (multi-turn chat): a later chunked call saves ring rows.
    MultiTurn,
}

/// KV memory of a model at a context length in a mode (see [`estimate`]).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct KvEstimate {
    /// K + V bytes per cached token, all layers (one stored row each).
    pub bytes_per_token: usize,
    /// Storage rows reserved per layer at that context.
    pub rows: usize,
    /// K + V bytes reserved, all layers (each store a page-rounded buffer).
    pub bytes: usize,
    /// Old buffers alive while the cache grows to `rows`: 0 if the first call already
    /// allocates them. A growth replaces each layer's K and V store by a larger one; the old
    /// store is released at eval's next batch flush (256 MiB of outputs), so at most
    /// `ceil(256 MiB / new store)` old stores (of at most the previous capacity) are alive
    /// together, and never more than every layer's two.
    pub growth_bytes: usize,
    /// Window mode with [`KvUse::MultiTurn`]: the ring rows a later chunked call (more than
    /// `chunk` tokens) saves so a failure can be rolled back: rows still visible when the
    /// call starts that its chunks overwrite, at most `min(W - 1, (context - S - chunk -
    /// 1) / 2, context - prompt - chunk - 1)` per layer, saved as one buffer per layer and
    /// chunk (each rounded up to a 16 KiB page). On the CPU stream (which never writes in
    /// place) the call instead holds the stores it started from whole, until it commits or
    /// rolls back: exactly the K and V stores of every layer at its start, as allocated
    /// (page-rounded), the largest at the latest start, `context - chunk - 1` tokens, i.e.
    /// `rows_at(context - chunk - 1)` rows. When the call grows the stores, the grown-out-of
    /// buffers are these (kept for the call, not freed at a flush). 0 in full mode (rows
    /// below the length are never rewritten) and with [`KvUse::PromptThenDecode`].
    pub checkpoint_bytes: usize,
    /// Temporaries of the multi-row (prefill) KV attention beyond the stores: exact attention
    /// only (flash reads the stores, packed rows included: 0). Per layer: full
    /// quantised mode dequantises every cached row of the layer to dense K and V; window mode
    /// gathers the call's key range (at most `S + W + chunk - 1` rows, dequantised when
    /// quantised) and runs the scores and probabilities in blocks (two blocks of at most
    /// 128 MiB, or of one query row when a row is larger). A layer's temporaries are released
    /// at eval's next batch flush (256 MiB of outputs) after its attention, so the next
    /// layers' overlap them: `ceil(256 MiB / per layer) + 1` layers, at most every layer.
    /// A 16-bit store (docs/FP_CONTRACT_KV_DTYPE.md) adds per layer, in every mode and flash
    /// included, a call's new K and V rows rounded to it (the conversion buffers; a chunk's
    /// rows, or the prompt's without a chunk) and, in exact window mode only, the gathered
    /// range in the store dtype before its f32 widening.
    pub transient_bytes: usize,
    /// Full and quantised-full modes: the attention nodes' own buffers. Exact attention on the
    /// GPU: the score scratch of its schedule (`eval/attention.rs`; per node a bounded block,
    /// `s` at a call's query rows and key count). A node's scratch counts towards eval's batch
    /// flush (256 MiB) and is released by it: equal nodes (one evaluation) leave
    /// `min(ceil(256 MiB / s), layers) · s` alive, any nodes of at most `s` at most
    /// `s + min(256 MiB, (layers - 1) · s)`. Flash attention on the GPU (where it runs:
    /// docs/FP_CONTRACT_FLASH_KV.md; a refused combination is counted as exact,
    /// conservatively): its split decode's segment partials, likewise; it has no dense or
    /// gathered temporaries (one node reads the stores, packed rows included).
    /// The CPU stream: one node's copies of q, k, v (stored bits and f32) and its output rows,
    /// K and V over the stores' capacity. 0 for exact window mode (its blocks are in
    /// `transient_bytes`); flash window mode counts its decode partials over the sink and
    /// window segments, or the CPU stream's copies. `check_memory` reports this as "attention
    /// buffers".
    pub attention_scratch_bytes: usize,
    /// `bytes + growth_bytes + checkpoint_bytes + transient_bytes + attention_scratch_bytes`:
    /// what [`check_memory`] counts.
    pub peak_bytes: usize,
}

/// Rows of the growth step below `rows` (the capacity a cache of `rows` rows grew from), or 0
/// if `rows` is the first allocation's size.
pub(super) fn rows_before_growth(rows: usize) -> usize {
    if rows <= KV_MIN_CAPACITY {
        0
    } else if rows <= KV_GROWTH_STEP {
        (rows - 1).next_power_of_two() / 2
    } else {
        (rows - 1) / KV_GROWTH_STEP * KV_GROWTH_STEP
    }
}

/// KV bytes of model `m` for a cache whose first forward call has `prompt` tokens and which
/// then reaches `context` tokens, in mode `cfg`. Full mode reserves
/// [`KvCacheConfig::rows_at`] rows; window mode at most `S + W + chunk`. The peak adds the
/// growth overlap, the rollback copies of a chunked call and the prefill attention
/// temporaries (see [`KvEstimate`]); `usage` says whether later chunked calls happen.
pub fn estimate(m: &KvDims, prompt: usize, context: usize, cfg: &KvCacheConfig, usage: KvUse) -> KvEstimate {
    estimate_reserved(m, prompt, context, 0, cfg, usage)
}

/// [`estimate`] for a cache that [`KvCache::reserve`](crate::kvcache::KvCache::reserve)s `reserve` tokens before its
/// first append (0: no hint): the stores are allocated for `max(first call, reserve)` tokens, so a reserve of
/// `context` or more leaves no growth overlap, and `rows` / `bytes` follow `max(context, reserve)`. Only stores
/// that are sized by `KvCache::rows_at` honour a hint (see `LlamaModel::kv_estimate_reserved`).
pub fn estimate_reserved(m: &KvDims, prompt: usize, context: usize, reserve: usize, cfg: &KvCacheConfig, usage: KvUse) -> KvEstimate {
    let per_row = cfg.row_bytes(m.head_dim, m.dt);
    let bytes_per_token = 2 * m.layers * m.kv_heads * per_row;
    let rows = cfg.rows_at(context.max(reserve));
    let store = |r: usize| m.kv_heads.saturating_mul(r).saturating_mul(per_row);
    // each K and V store is one buffer, rounded up to a page as allocated
    let bytes = (2 * m.layers).saturating_mul(crate::alloc::bucket(store(rows)));
    // the first call allocates rows_at(its tokens) (a chunked one: its first chunk) directly
    let first = cfg.chunk().map_or(prompt, |c| prompt.min(c)).clamp(1, context.max(1));
    let growth_bytes = if cfg.rows_at(first.max(reserve)) < rows {
        let alive = EVAL_FLUSH_BYTES.div_ceil(store(rows).max(1)).min(2 * m.layers);
        alive.saturating_mul(store(rows_before_growth(rows)))
    } else {
        0
    };
    let c = cfg.chunk().unwrap_or(context);
    let checkpoint_bytes = match (cfg.window, usage) {
        // a later chunked call (more than `chunk` tokens) onto a cache holding the prompt
        (Some(_), KvUse::MultiTurn) if m.device == Device::Cpu => match context.checked_sub(c + 1) {
            Some(start) if start >= prompt.max(1) => (2 * m.layers).saturating_mul(crate::alloc::bucket(store(cfg.rows_at(start.max(reserve))))),
            _ => 0,
        },
        (Some(w), KvUse::MultiTurn) => {
            let lim = context.saturating_sub(cfg.sinks + c + 1) / 2;
            let saved = w.saturating_sub(1).min(lim).min(context.saturating_sub(prompt).saturating_sub(c + 1));
            // one buffer per layer and chunk that saves (the rows can straddle one more chunk)
            let buffers = if saved == 0 { 0 } else { m.layers.saturating_mul(saved.div_ceil(c.max(1)) + 1) };
            bytes_per_token.saturating_mul(saved).saturating_add(buffers.saturating_mul(PAGE_SIZE))
        }
        _ => 0,
    };
    // dense K + V rows of one layer
    let dense = |n: usize| 2usize.saturating_mul(m.kv_heads).saturating_mul(n).saturating_mul(m.head_dim * m.dt.size());
    // ... and in a 16-bit store's dtype (0 without one: no conversion)
    let sdt = cfg.store_dt(m.dt);
    let narrow = |n: usize| if sdt == m.dt { 0 } else { 2usize.saturating_mul(m.kv_heads).saturating_mul(n).saturating_mul(m.head_dim * sdt.size()) };
    let call = if usage == KvUse::PromptThenDecode { c.min(prompt) } else { c.min(context) }.max(1);
    // flash where it runs (crate::flash::kv_supported): one node reading the stores
    let flash = m.attn == crate::AttnImpl::Flash && crate::flash::kv_supported(cfg.window.is_some(), cfg.quant).is_ok();
    // a 16-bit store's conversion buffers in every mode, flash included
    let per_layer = narrow(call).saturating_add(match (cfg.max_rows(), cfg.quant) {
        (None, None) => 0, // attention reads the stores directly
        _ if flash => 0,   // flash reads the stores (packed rows included) directly
        (None, Some(_)) => dense(context),
        (Some(mr), quant) => {
            let keys = context.min(mr - 1);
            // the packed gather (quantised), its dense copy, a scores and a probabilities block
            let packed = if quant.is_some() { 2usize.saturating_mul(store(keys)) } else { 0 };
            let (t, row) = (c.min(context).max(1), m.heads.saturating_mul(keys).saturating_mul(m.dt.size()));
            let block = block_rows(row, t).saturating_mul(row);
            dense(keys).saturating_add(packed).saturating_add(narrow(keys)).saturating_add(2usize.saturating_mul(block))
        }
    });
    let layers = if per_layer == 0 { 0 } else { (EVAL_FLUSH_BYTES.div_ceil(per_layer) + 1).min(m.layers) };
    let transient_bytes = per_layer.saturating_mul(layers);
    let attention_scratch_bytes = if cfg.max_rows().is_some() && !flash {
        0 // exact window mode: the multi-row schedule's blocks are in transient_bytes
    } else {
        let win = cfg.window.map(|w| (cfg.sinks, w));
        attention_scratch(m, prompt, context, c, rows, flash, usage, win, sdt)
    };
    let peak_bytes = bytes.saturating_add(growth_bytes).saturating_add(checkpoint_bytes).saturating_add(transient_bytes).saturating_add(attention_scratch_bytes);
    KvEstimate { bytes_per_token, rows, bytes, growth_bytes, checkpoint_bytes, transient_bytes, attention_scratch_bytes, peak_bytes }
}

/// [`KvEstimate::attention_scratch_bytes`] in full and quantised-full modes and flash window
/// mode; `c` is the chunk, `capacity` the stores' rows at `context`, `flash` whether flash
/// attention runs, `win` the (sinks, window) of window mode, `sdt` the dtype of stored K and V
/// values (a 16-bit store's, or the activation dtype).
#[allow(clippy::too_many_arguments)]
fn attention_scratch(m: &KvDims, prompt: usize, context: usize, c: usize, capacity: usize, flash: bool, usage: KvUse, win: Option<(usize, usize)>, sdt: Dtype) -> usize {
    let (step, prompt) = (c.max(1), prompt.max(1));
    // the decode steps' (one row) or the later calls' (up to a chunk) query rows
    let later_rows = if usage == KvUse::PromptThenDecode { 1 } else { c.min(context).max(1) };
    if m.device == Device::Cpu {
        // the CPU stream, one node at a time (exact and flash alike): q's rows and the output
        // rows (f32 / u32), K and V gathered to f32, and the stored bits it gathers them from (a
        // u32 per element, plus a u16 copy for 16-bit dtypes) over a store's whole span: up to
        // every KV head's `capacity` rows (a head-strided view of the store; a quantised cache's
        // decode dequantises every stored row). Conservatively at `capacity` keys throughout.
        let bits = |dt: Dtype| 4 + if dt.size() < 4 { 2 } else { 0 };
        let kv = m.kv_heads.saturating_mul(capacity).saturating_mul(m.head_dim);
        let q = m.heads.saturating_mul(step.min(prompt).max(later_rows)).saturating_mul(m.head_dim);
        return q.saturating_mul(2 * 4 + bits(m.dt)).saturating_add(kv.saturating_mul(2 * 4 + bits(sdt)));
    }
    // A node's scratch counts towards eval's batch flush, which releases it: the nodes before
    // the last one since a flush hold less than EVAL_FLUSH_BYTES. Within one evaluation every
    // attention node has the same shapes, so `alive_eq(s)` nodes of `s` bytes (at most one per
    // layer) are alive. That is not monotonic in `s`: below EVAL_FLUSH_BYTES it is at most
    // `alive_any(s)`, sound for any sizes <= s and nondecreasing.
    let alive_eq = |s: usize| if s == 0 { 0 } else { EVAL_FLUSH_BYTES.div_ceil(s).min(m.layers).saturating_mul(s) };
    let alive_any = |s: usize| s.saturating_add(EVAL_FLUSH_BYTES.min(m.layers.saturating_sub(1).saturating_mul(s)));
    if flash {
        // flash attention (a refused combination is counted as exact): only its split decode
        // (at most 4 rows over more than one segment of keys) allocates, the segment partials
        // (m, l, o[D]) in f32 (flash.rs): a prompt of at most 4 rows or a chunked prompt's
        // short last chunk, then decode steps or later calls
        let partials = |tq: usize, tk: usize| {
            let seg = reference::flash_attention::SEGMENT;
            // window mode dispatches only the sink and window segments (flash::kv_segments): at
            // most ceil(S / 128) and the segments of W + tq - 1 positions, one more if unaligned
            let segments = tk.div_ceil(seg).min(win.map_or(usize::MAX, |(s, w)| s.div_ceil(seg) + (w + tq).div_ceil(seg) + 1));
            if tq == 0 || tq > 4 || segments <= 1 { 0 } else { crate::alloc::bucket(m.heads.saturating_mul(tq).saturating_mul(segments).saturating_mul((m.head_dim + 2) * 4)) }
        };
        let prompt_calls = partials(prompt.min(step), prompt).max(partials(prompt % step, prompt));
        return alive_any(prompt_calls.max(partials(later_rows.min(4), context)));
    }
    // Exact attention: multi-row prefill calls (`tq > 4`) share one resident `(scores, bound)`
    // scratch pair across all layers of the eval (and across chunks via `PREFILL_SCRATCH`), while
    // decode calls (`tq <= 4`) allocate pooled per-node scratch bounded by `alive_eq` / `alive_any`.
    const DECODE_MAX_TQ: usize = 4;
    let max_buffer = crate::context().map_or(usize::MAX, |ctx| ctx.max_buffer_length);
    let bound = |tq: usize, tk: usize| crate::eval::attention_scratch_bound(m.heads, tq.max(1), tk.max(1), m.dt.size(), max_buffer);
    let one_resident = |s: usize| if m.layers == 0 { 0 } else { s };
    // full chunks j = 0 .. n: `step` rows over (j + 1) · step keys; then `rest` rows
    let (n, rest) = (prompt / step, prompt % step);
    let full = |j: usize| bound(step, (j + 1).saturating_mul(step));
    let full_peak = if n == 0 {
        0
    } else if step > DECODE_MAX_TQ {
        one_resident(full(n - 1)) // monotonic in keys, one resident scratch across all layers
    } else {
        let (mut lo, mut hi) = (0, n);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if full(mid) < EVAL_FLUSH_BYTES { lo = mid + 1 } else { hi = mid }
        }
        let below = if lo > 0 { alive_any(full(lo - 1)) } else { 0 };
        below.max(alive_eq(full(n - 1)))
    };
    let partial = if rest == 0 {
        0
    } else if rest > DECODE_MAX_TQ {
        one_resident(bound(rest, prompt))
    } else {
        alive_eq(bound(rest, prompt))
    };
    let later_decode = alive_any(bound(later_rows.min(DECODE_MAX_TQ), context));
    let later_prefill = if later_rows > DECODE_MAX_TQ { one_resident(bound(later_rows, context)) } else { 0 };
    full_peak.max(partial).max(later_decode).max(later_prefill)
}

/// Fraction of Metal's recommended working set that weights plus KV may use.
pub const WORKING_SET_FRACTION: f64 = 0.9;

/// Refuse a context whose peak KV estimate ([`KvEstimate::peak_bytes`]: stores, growth
/// overlap, rollback copies, prefill temporaries) plus `weight_bytes` exceeds
/// [`WORKING_SET_FRACTION`] of the device's recommended working set (or of physical memory,
/// if smaller). Returns the limit.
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
            "weights {:.1} GB + KV cache {:.1} GB at peak ({:.1} GB stored, {:.1} GB while growing, {:.1} GB rollback copies, {:.1} GB prefill temporaries, {:.1} GB attention buffers; {} rows/layer, {} bytes/token) exceed {:.0}% of the recommended working set ({:.1} GB): use a window, KV quantisation or a shorter context",
            gb(weight_bytes as u64),
            gb(kv.peak_bytes as u64),
            gb(kv.bytes as u64),
            gb(kv.growth_bytes as u64),
            gb(kv.checkpoint_bytes as u64),
            gb(kv.transient_bytes as u64),
            gb(kv.attention_scratch_bytes as u64),
            kv.rows,
            kv.bytes_per_token,
            WORKING_SET_FRACTION * 100.0,
            gb(limit)
        )));
    }
    Ok(limit)
}
