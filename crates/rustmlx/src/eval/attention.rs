//! The prefill schedule of exact attention (docs/FP_CONTRACT.md "Attention", attention.metal):
//! per pass of query rows, scores (tiled matmul), the softmax tree, then P·V (tiled matmul),
//! through a score scratch, after the causal-skip predicate. Only the schedule lives here; every
//! choice in it is a pure function of the shapes and gives the same bits.

use super::NodeEncoder;
use crate::alloc::Storage;
use crate::array::Array;
use kernels::metal::{Error, MTLSize, PAGE_SIZE, Result};
use kernels::{AttnParams, MatmulParams, THREADGROUP};
use reference::dtype::Dtype;
use std::sync::Arc;

/// Query rows per prefill-attention pass when nonzero (tests: forces several passes); 0 = the
/// rule ([`pass_rows`]). Only the schedule changes, never a bit.
pub(crate) static ATTN_CHUNK_ROWS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Score bytes ([B, H, rows, Tk]) a pass may hold before [`MIN_PASS_ROWS`] applies.
const ATTN_PREFILL_SCRATCH: usize = 512 << 20;

/// Query rows per pass at least (when the call has them), whatever the key count: each pass
/// streams all of K and V, and P·V has G·rows x D outputs per KV head, so few rows leave the
/// GPU idle and make a call's cost grow faster than its key count. Measured on M3 Ultra
/// (`bench_attn_stages`, Qwen3-8B shapes, f32, a 2048-row call, per layer): at 128k keys, 8 rows
/// (the old 128 MiB scratch) took 5.79 s, 64 rows 1.13 s, 128 rows 0.89 s, 256 rows 0.82 s, 512
/// rows 0.78 s; per 1k keys at 256 rows: 5.7 / 6.0 / 6.4 ms at 32k / 64k / 128k (flat). The
/// scratch is then 256·H·Tk elements: for the 8B (H = 32, 8 KV heads, D = 128) 4x one layer's
/// K + V, about 11% of the cache.
const MIN_PASS_ROWS: usize = 256;

/// A P·V tile configuration of `attn_pv_mm` (attention.metal): the pipeline name's infix, the
/// output tile (rows x columns) and the threadgroup (x, y). Every configuration computes each
/// output as the same single chain in key order; only the parallelism differs.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct PvTile {
    pub(crate) name: &'static str,
    pub(crate) bm: usize,
    pub(crate) bn: usize,
    pub(crate) tx: usize,
    pub(crate) ty: usize,
}

/// The P·V tiles (the instantiations of `attn_pv_mm` in attention.metal): the 64x64 matmul tile
/// (`RxMmBig`) and the 32x64 one (`RxMmSmall`), both 16x8 threads.
pub(crate) const PV_TILES: [PvTile; 2] = [
    PvTile { name: "", bm: MatmulParams::TILE_M, bn: MatmulParams::TILE_N, tx: MatmulParams::THREADS_X, ty: MatmulParams::THREADS_Y },
    PvTile {
        name: "small_",
        bm: MatmulParams::SMALL_TILE_M,
        bn: MatmulParams::SMALL_TILE_N,
        tx: MatmulParams::SMALL_THREADS_X,
        ty: MatmulParams::SMALL_THREADS_Y,
    },
];

/// Threadgroups of 64x64 P·V tiles below which a pass uses the 32x64 tile (twice as many).
/// Measured on M3 Ultra (`bench_attn_stages`, Qwen3-8B shapes, f32): at 128 64x64 groups the
/// 32x64 tile was faster (8k keys: 18.8 vs 23.5 ms a chunk per layer; 32k: 89.8 vs 98.3), at
/// 256 slower (32k: 86.6 vs 73.4); with 16 groups (the old 8-row passes) 4.29 vs 5.00 s.
const PV_SMALL_BELOW_GROUPS: usize = 256;

/// Test override of the P·V tile rule: 0 the rule, k = 1..=2 `PV_TILES[k - 1]`.
pub(crate) static PV_TILE_FORCE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// The P·V tile of a pass with `rows` matrix rows (G x query rows) per (batch, KV head),
/// `kv_groups` (batch, KV head) pairs and head dimension `d`.
pub(crate) fn pv_tile(rows: usize, kv_groups: usize, d: usize) -> PvTile {
    if let Some(&t) = PV_TILE_FORCE.load(std::sync::atomic::Ordering::Relaxed).checked_sub(1).and_then(|k| PV_TILES.get(k)) {
        return t;
    }
    let big = rows.div_ceil(PV_TILES[0].bm) * d.div_ceil(PV_TILES[0].bn) * kv_groups;
    if big < PV_SMALL_BELOW_GROUPS { PV_TILES[1] } else { PV_TILES[0] }
}

/// Query rows per pass of the prefill schedule (`tq` rows, `heads` = B·H query heads, `tk`
/// keys, `es` bytes per element): as many as keep the [B, H, rows, Tk] scores within
/// ATTN_PREFILL_SCRATCH, but at least MIN_PASS_ROWS; never more than one buffer of
/// `max_buffer` bytes (the device's `maxBufferLength`, a fixed property) holds, and 1 ..= `tq`.
/// A pure function of the shapes and that limit; only the schedule depends on it.
pub(crate) fn pass_rows(heads: usize, tq: usize, tk: usize, es: usize, max_buffer: usize) -> usize {
    let row = heads.saturating_mul(tk).saturating_mul(es).max(1);
    let by_budget = ATTN_PREFILL_SCRATCH / row;
    // allocations are whole pages: the largest that fits is the limit rounded down to a page
    let fits = max_buffer - max_buffer % PAGE_SIZE;
    by_budget.max(MIN_PASS_ROWS).min((fits / row).max(1)).clamp(1, tq.max(1))
}

/// The most bytes one attention node with `tq` query rows over at most `tk` keys allocates
/// (`heads` = B·H, `es` bytes per element, `max_buffer` as [`pass_rows`]), as allocated (whole
/// pages): what `kvcache::estimate` counts. The prefill schedule's score block holds
/// `pass_rows` rows: at most ATTN_PREFILL_SCRATCH bytes or `min(MIN_PASS_ROWS, tq)` rows,
/// whichever is larger, at most `tq` rows, and at most `max_buffer` bytes (or one row, if that
/// is larger), plus a page of causal-skip flags; the decode schedule (Tq <=
/// ATTN_DECODE_MAX_TQ, eval.rs) holds all its rows (and is not capped by `max_buffer`: a call
/// past it fails as before). Nondecreasing in `tk`, and in `tq` within each schedule.
pub(crate) fn scratch_bound(heads: usize, tq: usize, tk: usize, es: usize, max_buffer: usize) -> usize {
    let row = heads.saturating_mul(tk).saturating_mul(es);
    if tq <= super::ATTN_DECODE_MAX_TQ {
        return crate::alloc::bucket(row.saturating_mul(tq));
    }
    let floor = row.saturating_mul(MIN_PASS_ROWS.min(tq));
    let fits = max_buffer - max_buffer % PAGE_SIZE;
    let block = row.saturating_mul(tq).min(floor.max(ATTN_PREFILL_SCRATCH)).min(fits.max(row));
    crate::alloc::bucket(block).saturating_add(PAGE_SIZE)
}

/// Encode one prefill attention node; returns its dispatch count.
#[allow(clippy::too_many_arguments)]
pub(super) fn encode_prefill(
    (ctx, enc): (&kernels::Context, &NodeEncoder),
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
    scratch: &mut Vec<Arc<Storage>>,
    scale_bits: u32,
    mask: reference::attention::Mask,
) -> Result<usize> {
    // per chunk of query rows, scores (tiled matmul) -> softmax ->
    // P @ V (tiled matmul) through a [B, H, chunk, Tk] scratch buffer (bit-identical
    // to the fused kernel; see attention.metal)
    let p = super::attn_params(&inputs[0], &inputs[1], node.dtype(), scale_bits, mask)?;
    // a 16-bit KV store under f32: the mixed kernels, the f32 rules (FP_CONTRACT_KV_DTYPE.md)
    let dt = crate::kvcache::kernel_dt(node.dtype(), inputs[1].dtype());
    let (heads, tq, tk, g) = (p.b as usize * p.h as usize, p.tq as usize, p.tk as usize, (p.h / p.hkv) as usize);
    let row_bytes = heads.checked_mul(tk).and_then(|x| x.checked_mul(node.dtype().size())).ok_or_else(|| Error::Unsupported("attention scratch size".into()))?;
    let forced = ATTN_CHUNK_ROWS.load(std::sync::atomic::Ordering::Relaxed);
    let tc = if forced > 0 { forced.clamp(1, tq) } else { pass_rows(heads, tq, tk, node.dtype().size(), ctx.max_buffer_length) };
    let sc = Arc::new(Storage::alloc(row_bytes.checked_mul(tc).ok_or_else(|| Error::Unsupported("attention scratch size".into()))?)?);
    // causal-skip predicate: per-group maxima, then the flag (see attention.metal)
    let part_bytes = AttnParams::BOUND_GROUPS * 3 * 4;
    let bound = Arc::new(Storage::alloc(part_bytes + 4)?);
    let [qb, kb, vb] = [0, 1, 2].map(|k| inputs[k].offset() * inputs[k].dtype().size());
    let pbytes = p.to_bytes();
    // Q, K, V bindings at 4-element-aligned offsets: the tiled stages may read vectors
    let aligned = (0..3).fold(0u32, |a, k| a | (u32::from(inputs[k].offset().is_multiple_of(4)) << k));
    let kv_groups = p.b as usize * p.hkv as usize;
    let (scores, softmax) = (ctx.pipeline(&format!("attn_scores_mm_{dt}"))?, ctx.pipeline(&format!("attn_softmax_mm_{dt}"))?);
    let mut dispatches = 0;
    if p.masked != 0 {
        enc.set_pipeline(&*ctx.pipeline(&format!("attn_bound_part_{dt}"))?);
        enc.set_buffer(0, ins[0].buffer(), qb);
        enc.set_buffer(1, ins[1].buffer(), kb);
        enc.set_buffer(2, ins[2].buffer(), vb);
        enc.set_buffer(3, bound.buffer(), 0);
        enc.set_bytes(4, &pbytes);
        enc.dispatch_threadgroups(MTLSize::x(AttnParams::BOUND_GROUPS), MTLSize::x(THREADGROUP));
        enc.set_pipeline(&*ctx.pipeline("attn_bound_final")?);
        enc.set_buffer(0, bound.buffer(), 0);
        enc.set_buffer(1, bound.buffer(), part_bytes);
        enc.set_bytes(2, &pbytes);
        // scores stay finite below this (f16 overflows at 65504; see attention.metal)
        enc.set_value(3, if node.dtype() == Dtype::F16 { 16384.0f32 } else { 1e37f32 });
        enc.dispatch_threadgroups(MTLSize::x(1), MTLSize::x(THREADGROUP));
        dispatches += 2;
    }
    for i0 in (0..tq).step_by(tc) {
        let c = tc.min(tq - i0);
        let (i0u, cu) = (i0 as u32, c as u32); // < tq, which fits u32 (attn_params)
        // the tile by the rule for this pass's rows (a short last pass may take the small one)
        let tile = pv_tile(g * c, kv_groups, p.d as usize);
        let pv = ctx.pipeline(&format!("attn_pv_mm_{}{dt}", tile.name))?;
        enc.set_pipeline(&scores);
        enc.set_buffer(0, ins[0].buffer(), qb);
        enc.set_buffer(1, ins[1].buffer(), kb);
        enc.set_buffer(2, sc.buffer(), 0);
        enc.set_bytes(3, &pbytes);
        enc.set_value(4, i0u);
        enc.set_value(5, cu);
        enc.set_buffer(6, bound.buffer(), part_bytes); // read only when masked
        enc.set_value(7, aligned);
        enc.dispatch_threadgroups(MTLSize::new(tk.div_ceil(MatmulParams::TILE_N), (g * c).div_ceil(MatmulParams::TILE_M), kv_groups), MTLSize::new(MatmulParams::THREADS_X, MatmulParams::THREADS_Y, 1));
        enc.set_pipeline(&softmax);
        enc.set_buffer(0, sc.buffer(), 0);
        enc.set_bytes(1, &pbytes);
        enc.set_value(2, i0u);
        enc.set_value(3, cu);
        enc.set_buffer(4, bound.buffer(), part_bytes);
        enc.dispatch_threadgroups(MTLSize::x(heads * c), MTLSize::x(THREADGROUP));
        enc.set_pipeline(&pv);
        enc.set_buffer(0, sc.buffer(), 0);
        enc.set_buffer(1, ins[2].buffer(), vb);
        enc.set_buffer(2, out.buffer(), 0);
        enc.set_bytes(3, &pbytes);
        enc.set_value(4, i0u);
        enc.set_value(5, cu);
        enc.set_buffer(6, bound.buffer(), part_bytes);
        enc.set_value(7, aligned);
        enc.dispatch_threadgroups(MTLSize::new((p.d as usize).div_ceil(tile.bn), (g * c).div_ceil(tile.bm), kv_groups), MTLSize::new(tile.tx, tile.ty, 1));
        dispatches += 3;
    }
    scratch.push(sc);
    scratch.push(bound);
    Ok(dispatches)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The query rows per pass are the rule's: a 512 MiB score budget, but at least 256 rows
    /// (the floor that keeps a long call's cost per key flat), within 1 ..= Tq. Qwen3-8B shapes
    /// (32 query heads), f32: the old 128 MiB rule gave 8 rows at 128k keys.
    #[test]
    fn pass_rows_rule() {
        let (h, es, big) = (32, 4, usize::MAX);
        assert_eq!(pass_rows(h, 2048, 131_072, es, big), 256); // the floor (the budget alone: 32)
        assert_eq!(pass_rows(h, 2048, 32_768, es, big), 256); // floor = budget
        assert_eq!(pass_rows(h, 2048, 8192, es, big), 512); // the budget
        assert_eq!(pass_rows(h, 2048, 1024, es, big), 2048); // the whole call
        assert_eq!(pass_rows(h, 100, 131_072, es, big), 100); // a short call: all its rows
        assert_eq!(pass_rows(h, 2048, 1 << 30, es, big), 256); // never below the floor...
        assert_eq!(pass_rows(0, 0, 0, es, big), 1);
        // the bound kvcache::estimate counts covers every pass, exactly at the floor
        for (tq, tk) in [(2048, 131_072), (2048, 8192), (5, 3), (100, 131_072), (300, 70_000), (2048, 1)] {
            let actual = pass_rows(h, tq, tk, es, big) * h * tk * es;
            assert!(scratch_bound(h, tq, tk, es, big) >= actual, "tq {tq} tk {tk}");
        }
        assert_eq!(scratch_bound(h, 2048, 131_072, es, big), 256 * h * 131_072 * es + PAGE_SIZE); // 4 GiB + flags
        assert_eq!(scratch_bound(h, 1, 131_072, es, big), h * 131_072 * es); // decode: one row
    }

    /// Review finding: the 256-row floor had no cap, so a long row (64 heads, f32, 512k keys:
    /// 128 MiB) asked for a 32 GiB scratch beyond the device's largest buffer and the call
    /// failed where one row per pass used to run. Rows are capped by `maxBufferLength` (at
    /// least one row), in the schedule and in the estimate's bound alike.
    #[test]
    fn pass_rows_fit_the_largest_buffer() {
        let (h, es, tk, max) = (64, 4, 1 << 19, 9 << 30); // a 9 GiB limit: 72 rows of 128 MiB
        assert_eq!(pass_rows(h, 2048, tk, es, max), 72);
        assert_eq!(scratch_bound(h, 2048, tk, es, max), (9 << 30) + PAGE_SIZE);
        assert_eq!(pass_rows(h, 2048, tk, es, 100 << 20), 1); // one row past the limit: one row
        // buffers are whole pages: rows of 20000 bytes under a 60100-byte limit are 2 (40000,
        // a 49152-byte buffer), not 3 (60000, which allocates 65536)
        assert_eq!(pass_rows(1, 1000, 5000, 4, 60_100), 2);
        assert_eq!(scratch_bound(h, 2048, tk, es, 100 << 20), (128 << 20) + PAGE_SIZE);
        // this device's limit
        let max = crate::context().unwrap().max_buffer_length;
        let row = h * tk * es;
        assert!(pass_rows(h, 2048, tk, es, max) * row <= max.max(row));
        assert!(scratch_bound(h, 2048, tk, es, max) <= max.max(row) + PAGE_SIZE);
    }

    /// The P·V tile is the rule's: 32x64 tiles when 64x64 ones would give fewer than 256
    /// threadgroups, else 64x64; every tile's rows nest in the 64-row tile (attention.metal).
    #[test]
    fn pv_tile_rule() {
        // G = 4, D = 128, 8 KV heads: 256 query rows per pass are 1024 rows, 16 x 2 x 8 groups
        assert_eq!(pv_tile(1024, 8, 128), PV_TILES[0]);
        assert_eq!(pv_tile(961, 8, 128), PV_TILES[0]); // still 16 row tiles: 256 groups
        assert_eq!(pv_tile(960, 8, 128), PV_TILES[1]); // 15 x 2 x 8 = 240
        assert_eq!(pv_tile(32, 8, 128), PV_TILES[1]); // the old 8-row passes at 128k: 16 groups
        assert_eq!(pv_tile(4096, 1, 64), PV_TILES[1]); // 64 x 1 x 1
        assert_eq!(pv_tile(16_384, 1, 64), PV_TILES[0]); // 256 x 1 x 1
        assert!(PV_TILES.iter().all(|t| 64 % t.bm == 0), "{PV_TILES:?}");
    }
}
