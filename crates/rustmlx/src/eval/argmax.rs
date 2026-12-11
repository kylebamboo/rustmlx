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
    enc.set_value(2, kernels::row_len(row)?); // `i += RX_TG` below `hi` <= n must not wrap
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

#[cfg(test)]
mod tests {
    use super::BLOCK;
    use crate::{Array, Device};

    /// The selection rule, locked: rows up to BLOCK run `argmax_rows` (1 dispatch), longer rows
    /// the two stages (2 dispatches), whatever the row count; the index is the reference's.
    #[test]
    fn two_stages_exactly_for_rows_longer_than_a_block() {
        for (row, stages) in [(1, 1), (BLOCK - 1, 1), (BLOCK, 1), (BLOCK + 1, 2), (248_320, 2)] {
            for rows in [1, 3] {
                let x: Vec<f32> = (0..rows * row).map(|i| ((i * 7919) % 1009) as f32).collect();
                let a = Array::from_slice(&x, &[rows, row], Device::Gpu).unwrap();
                a.eval().unwrap();
                let y = a.argmax(-1);
                let d0 = super::super::LOCAL_COUNTS.with(|c| c.get()).0;
                let got = y.to_bits().unwrap();
                let d = super::super::LOCAL_COUNTS.with(|c| c.get()).0 - d0;
                assert_eq!(d, stages, "row {row} x {rows}: dispatches");
                let want: Vec<u32> = x.chunks(row).map(reference::reduce::argmax_row_f32).collect();
                assert_eq!(got, want, "row {row} x {rows}");
            }
        }
    }
}
