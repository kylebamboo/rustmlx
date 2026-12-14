//! Argsort dispatch: the bitonic network over unique per-row keys (docs/FP_CONTRACT.md,
//! "Sampling").

use super::NodeEncoder;
use crate::alloc::Storage;
use crate::array::Array;
use kernels::THREADGROUP;
use kernels::metal::{Error, MTLSize, Result};
use std::sync::Arc;

/// Keys per threadgroup pass of the bitonic sort (`RX_SORT_BLOCK` in sort.metal).
const SORT_BLOCK: usize = 2048;
/// Threads per threadgroup pass (`RX_SORT_TPG`).
const SORT_TPG: usize = 256;

/// Encode the in-place 64-bit bitonic sort network (`sort_bitonic_local` + `sort_bitonic_step`)
/// over `rows` independent rows of `npow2` (`2^m`) `u64` keys in `keys_buf`.
pub(crate) fn encode_bitonic_u64(
    ctx: &kernels::Context,
    enc: &NodeEncoder,
    keys_buf: &kernels::metal::Buffer,
    rows: usize,
    npow2: usize,
) -> Result<usize> {
    if npow2 < 2 {
        return Ok(0);
    }
    let u = |v: usize| u32::try_from(v).map_err(|_| Error::Unsupported("argsort size beyond 2^32-1".into()));
    let total = rows
        .checked_mul(npow2)
        .ok_or_else(|| Error::Unsupported("argsort size overflows".into()))?;
    let total32 = u(total)?;
    let npow2_32 = u(npow2)?;
    let mut dispatches = 0;
    let bs = npow2.min(SORT_BLOCK);
    let local = |k_start: usize, k_end: usize| -> Result<()> {
        enc.set_pipeline(&*ctx.pipeline("sort_bitonic_local")?);
        enc.set_buffer(0, keys_buf, 0);
        enc.set_value(1, u(k_start)?);
        enc.set_value(2, u(k_end)?);
        enc.set_value(3, npow2_32);
        enc.dispatch_threadgroups(MTLSize::x(total / bs), MTLSize::x(SORT_TPG));
        Ok(())
    };
    local(2, bs)?;
    dispatches += 1;
    let mut k = bs * 2;
    while k <= npow2 {
        enc.set_pipeline(&*ctx.pipeline("sort_bitonic_step")?);
        enc.set_buffer(0, keys_buf, 0);
        let mut j = k / 2;
        while j >= bs {
            enc.set_value(1, u(j)?);
            enc.set_value(2, u(k)?);
            enc.set_value(3, npow2_32);
            enc.set_value(4, total32);
            enc.dispatch_threads(MTLSize::x(total), MTLSize::x(THREADGROUP));
            dispatches += 1;
            j /= 2;
        }
        local(k, k)?;
        dispatches += 1;
        k *= 2;
    }
    Ok(dispatches)
}

/// Argsort of the last axis of row-major `a` into `out` (docs/FP_CONTRACT.md "Sampling"):
/// unique 64-bit keys per row, a bitonic network (global steps for distances >= SORT_BLOCK,
/// threadgroup passes below), then the low words. Returns the number of dispatches.
pub(super) fn encode(ctx: &kernels::Context, enc: &NodeEncoder, a: &Array, x: &Arc<Storage>, out: &Storage, scratch: &mut Vec<Arc<Storage>>) -> Result<usize> {
    let u = |v: usize| u32::try_from(v).map_err(|_| Error::Unsupported("argsort size beyond 2^32-1".into()));
    let n = a.size();
    let row = a.shape()[a.ndim() - 1];
    let rows = n / row; // n > 0, so row > 0
    let npow2 = row.next_power_of_two();
    let total = rows.checked_mul(npow2).ok_or_else(|| Error::Unsupported("argsort size overflows".into()))?;
    let keys = Arc::new(Storage::alloc(total * 8)?);
    let mut dispatches = 0;
    enc.set_pipeline(&*ctx.pipeline(&format!("sort_keys_{}", a.dtype().name()))?);
    enc.set_buffer(0, x.buffer(), 0);
    enc.set_buffer(1, keys.buffer(), 0);
    enc.set_value(2, u(row)?);
    enc.set_value(3, u(a.offset())?);
    enc.set_value(4, u(npow2)?);
    enc.set_value(5, u(total)?);
    enc.dispatch_threads(MTLSize::x(total), MTLSize::x(THREADGROUP));
    dispatches += 1;
    dispatches += encode_bitonic_u64(ctx, enc, keys.buffer(), rows, npow2)?;
    enc.set_pipeline(&*ctx.pipeline("sort_emit")?);
    enc.set_buffer(0, keys.buffer(), 0);
    enc.set_buffer(1, out.buffer(), 0);
    enc.set_value(2, u(row)?);
    enc.set_value(3, u(npow2)?);
    enc.set_value(4, u(n)?);
    enc.dispatch_threads(MTLSize::x(n), MTLSize::x(THREADGROUP));
    dispatches += 1;
    scratch.push(keys);
    Ok(dispatches)
}
