//! Argmax over long rows in two stages (decode's greedy pick over the vocabulary). The argmax
//! combine (docs/FP_CONTRACT.md, "max / argmax are selections") selects under a strict total
//! order on (flushed value, index), so it is commutative and associative: blocks selected
//! separately and then merged give the element the one-threadgroup tree gives. Only the
//! schedule changes, never the result.

use super::NodeEncoder;
use crate::alloc::Storage;
use crate::array::Array;
use kernels::THREADGROUP;
use kernels::metal::{Error, MTLSize, Result};
use std::sync::Arc;

/// Elements per stage-1 threadgroup (8 per thread). Rows longer than this run in two stages;
/// shorter rows keep the one-threadgroup `argmax_rows`. A fixed constant, measured on an M3
/// Ultra with `bench_decode --trace` (GPU time of the argmax node's own command buffer, a
/// 248320-entry bf16 row): one threadgroup 382 us; blocks of 1024 / 2048 / 4096 / 8192 / 16384
/// take 16 / 16 / 19 / 24 / 35 us.
pub(crate) const BLOCK: usize = 2048;

/// Two-stage argmax of the `rows` rows of length `row` of row-major `a` (storage `x`) into
/// `out`, or `None` (nothing encoded) when the row fits one threadgroup's block.
pub(crate) fn encode(
    ctx: &kernels::Context,
    enc: &NodeEncoder,
    a: &Array,
    x: &Arc<Storage>,
    out: &Storage,
    (rows, row): (usize, usize),
    scratch: &mut Vec<Arc<Storage>>,
) -> Result<Option<usize>> {
    if row <= BLOCK {
        return Ok(None);
    }
    let u = |v: usize| u32::try_from(v).map_err(|_| Error::Unsupported("argmax size beyond 2^32-1".into()));
    let nb = row.div_ceil(BLOCK);
    let bytes = rows.checked_mul(nb).and_then(|c| c.checked_mul(8)).ok_or_else(|| Error::Unsupported("argmax scratch size".into()))?;
    let cand = Arc::new(Storage::alloc(bytes)?);
    enc.set_pipeline(&*ctx.pipeline(&format!("argmax_blocks_{}", a.dtype().name()))?);
    enc.set_buffer(0, x.buffer(), 0);
    enc.set_buffer(1, cand.buffer(), 0);
    enc.set_value(2, u(row)?);
    enc.set_value(3, u(a.offset())?);
    enc.set_value(4, u(BLOCK)?);
    enc.set_value(5, u(nb)?);
    enc.dispatch_threadgroups(MTLSize::x(nb * rows), MTLSize::x(THREADGROUP));
    enc.set_pipeline(&*ctx.pipeline("argmax_merge")?);
    enc.set_buffer(0, cand.buffer(), 0);
    enc.set_buffer(1, out.buffer(), 0);
    enc.set_value(2, u(nb)?);
    enc.dispatch_threadgroups(MTLSize::x(rows), MTLSize::x(THREADGROUP));
    scratch.push(cand);
    Ok(Some(2))
}
