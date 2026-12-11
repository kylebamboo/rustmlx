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

/// Eval's batch flush (`BATCH_MAX_BYTES` in eval.rs): once the outputs since the last flush
/// reach this many bytes, eval waits for them and the inputs they consumed are released.
const EVAL_FLUSH_BYTES: usize = 256 << 20;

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
    /// The model's device: the CPU stream keeps a chunked call's rollback state differently.
    pub device: Device,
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
    /// Temporaries of the multi-row (prefill) KV attention beyond the stores. Per layer: full
    /// quantised mode dequantises every cached row of the layer to dense K and V; window mode
    /// gathers the call's key range (at most `S + W + chunk - 1` rows, dequantised when
    /// quantised) and runs the scores and probabilities in blocks (two blocks of at most
    /// 128 MiB, or of one query row when a row is larger). A layer's temporaries are released
    /// at eval's next batch flush (256 MiB of outputs) after its attention, so the next
    /// layers' overlap them: `ceil(256 MiB / per layer) + 1` layers, at most every layer.
    pub transient_bytes: usize,
    /// `bytes + growth_bytes + checkpoint_bytes + transient_bytes`: what [`check_memory`]
    /// counts.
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
    let per_row = cfg.row_bytes(m.head_dim, m.dt);
    let bytes_per_token = 2 * m.layers * m.kv_heads * per_row;
    let rows = cfg.rows_at(context);
    let store = |r: usize| m.kv_heads.saturating_mul(r).saturating_mul(per_row);
    // each K and V store is one buffer, rounded up to a page as allocated
    let bytes = (2 * m.layers).saturating_mul(crate::alloc::bucket(store(rows)));
    // the first call allocates rows_at(its tokens) (a chunked one: its first chunk) directly
    let first = cfg.chunk().map_or(prompt, |c| prompt.min(c)).clamp(1, context.max(1));
    let growth_bytes = if cfg.rows_at(first) < rows {
        let alive = EVAL_FLUSH_BYTES.div_ceil(store(rows).max(1)).min(2 * m.layers);
        alive.saturating_mul(store(rows_before_growth(rows)))
    } else {
        0
    };
    let c = cfg.chunk().unwrap_or(context);
    let checkpoint_bytes = match (cfg.window, usage) {
        // a later chunked call (more than `chunk` tokens) onto a cache holding the prompt
        (Some(_), KvUse::MultiTurn) if m.device == Device::Cpu => match context.checked_sub(c + 1) {
            Some(start) if start >= prompt.max(1) => (2 * m.layers).saturating_mul(crate::alloc::bucket(store(cfg.rows_at(start)))),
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
    let per_layer = match (cfg.max_rows(), cfg.quant) {
        (None, None) => 0, // attention reads the stores directly
        (None, Some(_)) => dense(context),
        (Some(mr), quant) => {
            let keys = context.min(mr - 1);
            // the packed gather (quantised), its dense copy, a scores and a probabilities block
            let packed = if quant.is_some() { 2usize.saturating_mul(store(keys)) } else { 0 };
            let (t, row) = (c.min(context).max(1), m.heads.saturating_mul(keys).saturating_mul(m.dt.size()));
            let block = block_rows(row, t).saturating_mul(row);
            dense(keys).saturating_add(packed).saturating_add(2usize.saturating_mul(block))
        }
    };
    let layers = if per_layer == 0 { 0 } else { (EVAL_FLUSH_BYTES.div_ceil(per_layer) + 1).min(m.layers) };
    let transient_bytes = per_layer.saturating_mul(layers);
    let peak_bytes = bytes.saturating_add(growth_bytes).saturating_add(checkpoint_bytes).saturating_add(transient_bytes);
    KvEstimate { bytes_per_token, rows, bytes, growth_bytes, checkpoint_bytes, transient_bytes, peak_bytes }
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
            "weights {:.1} GB + KV cache {:.1} GB at peak ({:.1} GB stored, {:.1} GB while growing, {:.1} GB rollback copies, {:.1} GB prefill temporaries; {} rows/layer, {} bytes/token) exceed {:.0}% of the recommended working set ({:.1} GB): use a window, KV quantisation or a shorter context",
            gb(weight_bytes as u64),
            gb(kv.peak_bytes as u64),
            gb(kv.bytes as u64),
            gb(kv.growth_bytes as u64),
            gb(kv.checkpoint_bytes as u64),
            gb(kv.transient_bytes as u64),
            kv.rows,
            kv.bytes_per_token,
            WORKING_SET_FRACTION * 100.0,
            gb(limit)
        )));
    }
    Ok(limit)
}
