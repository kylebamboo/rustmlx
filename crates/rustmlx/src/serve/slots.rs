//! `--slots auto`: the slot count from RAM and kernel geometry (no per-model table).
//!
//! Three caps, the smallest wins:
//! - `ram_cap`: slots whose KV fits after the weights and a 4 GiB activation reserve, in the
//!   smaller of Metal's recommended working set and physical RAM less max(20 %, 16 GiB) (never
//!   more than all of it).
//! - `splitk_cap`: a batched decode step feeds `B * (1 + mtp_k)` rows to each projection; keep that
//!   within the `M <= 32` split-K quantised matmul path (`eval/fast_quant.rs`).
//! - `batch_cap`: [`MAX_DECODE_BATCH`] when the model has a native batched decode, else `2`
//!   (slots then only time-slice, so more of them add latency and no throughput).

use super::batch_step::MAX_DECODE_BATCH;
use crate::nn::LlamaModel;
use std::fmt;

const GIB: u64 = 1 << 30;
/// Rows a split-K quantised matmul accepts (`p.m <= 32` in `eval/fast_quant.rs`).
const SPLITK_MAX_M: usize = 32;
/// Kept free for activations, prefill scratch and the buffer pool.
const ACTIVATION_RESERVE: u64 = 4 * GIB;

/// The resolved slot count and every cap, for the startup log.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct AutoSlots {
    pub slots: usize,
    pub ram_cap: usize,
    pub splitk_cap: usize,
    pub batch_cap: usize,
    /// MTP draft depth in effect (0 without MTP): each slot verifies `1 + mtp_k` rows per step.
    pub mtp_k: usize,
}

impl fmt::Display for AutoSlots {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} (ram_cap={}, splitk_cap={} [mtp_k={}], batch_cap={})", self.slots, self.ram_cap, self.splitk_cap, self.mtp_k, self.batch_cap)
    }
}

/// Bytes the weights and KV caches may use: the smaller of `working_set` (Metal's recommended
/// working set) and `physical` RAM less max(20 %, 16 GiB) headroom; `None` when neither is known.
pub fn usable_memory(physical: Option<u64>, working_set: Option<u64>) -> Option<u64> {
    let by_ram = physical.map(|t| t - t.min((16 * GIB).max(t / 5)));
    match (by_ram, working_set) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    }
}

/// The caps for `usable` bytes (unbounded if `None`), `weight_bytes`, `kv_per_slot` bytes of KV
/// per slot, MTP depth `mtp_k`, and whether the model batches decode natively.
pub fn auto_slots_from(usable: Option<u64>, weight_bytes: u64, kv_per_slot: u64, mtp_k: usize, batched: bool) -> AutoSlots {
    let ram_cap = usable.map_or(usize::MAX, |u| {
        let free = u.saturating_sub(weight_bytes.saturating_add(ACTIVATION_RESERVE));
        usize::try_from(free / kv_per_slot.max(1)).unwrap_or(usize::MAX)
    });
    let splitk_cap = SPLITK_MAX_M / (1 + mtp_k);
    let batch_cap = if batched { MAX_DECODE_BATCH } else { 2 };
    let slots = ram_cap.min(splitk_cap).min(batch_cap).max(1);
    AutoSlots { slots, ram_cap, splitk_cap, batch_cap, mtp_k }
}

/// `--slots auto` for `model` as configured (attention and adapters set): `kv_per_slot` is one
/// slot's KV estimate and `mtp_draft_k` the `--mtp` override (`None` = the default depth).
pub fn auto_slots(model: &LlamaModel, weight_bytes: u64, kv_per_slot: u64, mtp_draft_k: Option<usize>) -> AutoSlots {
    let info = crate::device_info().ok();
    let working_set = info.as_ref().filter(|_| model.device == crate::Device::Gpu).map(|i| i.recommended_working_set);
    let physical = info.as_ref().and_then(|i| i.physical_memory).or_else(kernels::metal::sys::physical_memory);
    let mtp_k = if model.adapter.is_none() {
        model.mtp_head().map_or(0, |h| mtp_draft_k.unwrap_or(h.default_k()))
    } else {
        0
    };
    auto_slots_from(usable_memory(physical, working_set), weight_bytes, kv_per_slot, mtp_k, model.supports_batch_decode())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn headroom_is_max_of_20_percent_and_16_gib_capped_at_total() {
        assert_eq!(usable_memory(Some(96 * GIB), None), Some(96 * GIB - (96 * GIB) / 5));
        assert_eq!(usable_memory(Some(32 * GIB), None), Some(16 * GIB));
        assert_eq!(usable_memory(Some(512 * GIB), None), Some(512 * GIB - (512 * GIB) / 5));
        assert_eq!(usable_memory(Some(8 * GIB), None), Some(0));
        assert_eq!(usable_memory(Some(96 * GIB), Some(72 * GIB)), Some(72 * GIB));
        assert_eq!(usable_memory(None, Some(10 * GIB)), Some(10 * GIB));
        assert_eq!(usable_memory(None, None), None);
    }

    #[test]
    fn caps_bind_as_documented() {
        // Qwen4 MTP (k = 3) with ample RAM: the split-K cap binds at 32 / 4 = 8.
        let a = auto_slots_from(Some(72 * GIB), 20 * GIB, GIB, 3, true);
        assert_eq!((a.slots, a.splitk_cap, a.ram_cap), (8, 8, 48));
        // Tight RAM: weights + reserve leave less than one slot's KV -> still 1 slot.
        let a = auto_slots_from(Some(16 * GIB), 20 * GIB, GIB, 3, true);
        assert_eq!((a.slots, a.ram_cap), (1, 0));
        // Dense, no MTP, ample RAM: MAX_DECODE_BATCH binds.
        let a = auto_slots_from(Some(72 * GIB), 20 * GIB, GIB / 2, 0, true);
        assert_eq!((a.slots, a.splitk_cap, a.batch_cap), (MAX_DECODE_BATCH, 32, MAX_DECODE_BATCH));
        // No native batched decode: 2.
        assert_eq!(auto_slots_from(None, 0, 1, 0, false).slots, 2);
        // Zero KV per slot does not divide by zero.
        assert_eq!(auto_slots_from(Some(GIB << 6), 0, 0, 0, true).slots, MAX_DECODE_BATCH);
        assert_eq!(a.to_string(), "16 (ram_cap=96, splitk_cap=32 [mtp_k=0], batch_cap=16)");
    }
}
