//! Batch-adaptive Qwen4 MTP draft depth for [`super::step_ready_decode_batch`]: the per-batch
//! `K(B)` cap, the per-slot EMA-acceptance policy, and the per-chunk minimum over its slots.

use super::ReadySlot;
use crate::serve::radix::EngineSlot;


/// Batch-adaptive Qwen4 MTP draft depth `K(B)`:
/// - `B == 1`: full `K = configured_k.min(3)` (`M_tot = 4, rows = 32`, `+30%` on M3 Ultra).
/// - `B >= 2`: `K = 0` (`M_tot = B <= 4, rows <= 32`) — avoids the `E = 256` MoE coupon-collector
///   fan-out (`30.5 -> 102` experts/layer) and 4× GDN spec-capture explosion (`+68%` at `B = 4`
///   on M3 Ultra: `49.6 -> 83.1 tok/s`, `1.82x` scaling). Skipping `blk.N` sync while `B >= 2`
///   also avoids both `blk.N` compute overhead and unbounded lazy graph buildup in `mtp_state`.
pub(crate) const fn effective_batch_mtp_k(batch_slots: usize, configured_k: usize) -> usize {
    if batch_slots <= 1 {
        if configured_k < 3 { configured_k } else { 3 }
    } else {
        0
    }
}

/// Chunk-aware adaptive MTP depth for `B >= 2` using slow EMA acceptance (`alpha = 0.10`):
/// - Strict-grammar slots: warmup (`< 8` steps) at `K <= 3`, then `>= 0.65 => K <= 3`,
///   `>= 0.35 => K <= 2`, else `0` (tolerant of short rejection bursts without clearing `mtp_state`).
/// - Non-grammar slots: 4-step probe at `K <= 2`, then `>= 0.85 => K <= 3`,
///   `>= 0.65 => K <= 2`, else `0` (disables MTP on low-acceptance creative prose).
///
/// A backed-off slot (`0`) proposes one token again once it has decoded
/// [`crate::mtp::MTP_REPROBE_INTERVAL`] tokens without a draft (as the single-slot
/// [`crate::mtp::adaptive_single_mtp_k`] does), so text that turns predictable later gets MTP back.
#[inline]
fn slot_batch_mtp_k(
    has_grammar: bool,
    draft_steps: usize,
    accept_rate: Option<f32>,
    undrafted_tokens: usize,
    configured_k: usize,
) -> usize {
    if configured_k == 0 {
        return 0;
    }
    let reprobe = usize::from(undrafted_tokens >= crate::mtp::MTP_REPROBE_INTERVAL);
    if has_grammar {
        if draft_steps < 8 {
            return configured_k.min(3);
        }
        match accept_rate {
            Some(r) if r >= 0.65 => configured_k.min(3),
            Some(r) if r >= 0.35 => configured_k.min(2),
            _ => reprobe,
        }
    } else if draft_steps < 4 {
        configured_k.min(2)
    } else {
        match accept_rate {
            Some(r) if r >= 0.85 => configured_k.min(3),
            Some(r) if r >= 0.65 => configured_k.min(2),
            _ => reprobe,
        }
    }
}

pub(super) fn effective_chunk_mtp_k(slots: &[EngineSlot], chunk: &[ReadySlot], configured_k: usize) -> usize {
    if configured_k == 0 {
        return 0;
    }
    let base = effective_batch_mtp_k(chunk.len(), configured_k);
    if base > 0 {
        return base;
    }
    chunk
        .iter()
        .map(|item| {
            slots[item.idx].active.as_ref().map_or(0, |act| {
                slot_batch_mtp_k(
                    act.grammar_engaged(),
                    act.mtp_stats.draft_steps,
                    act.mtp_stats.rolling_accept_rate(),
                    act.mtp_stats.undrafted_tokens,
                    configured_k,
                )
            })
        })
        .min()
        .unwrap_or(0)
}

#[cfg(test)]
mod tests;
