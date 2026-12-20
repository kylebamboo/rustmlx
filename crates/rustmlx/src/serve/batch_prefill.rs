//! Continuous-batching prefill piggyback helpers for [`super::batch_step`] and [`super::radix`].
//!
//! Packs 1 prefilling slot (`512..=2048` prompt tokens) into the same ragged
//! `forward_batch_tokens_selected` pass as `B - 1` active decoding slots (`1 + forced_run` tokens
//! each), so all decoding slots ride for free on the prefill chunk's single model-weight read.

use super::engine::{JobEvent, SharedScheduler, pick_next_prefill_slot};
use super::radix::{
    ActiveJob, EngineSlot, MIN_LEARNED_PREFIX_TOKENS, PrefixAnchor, RadixPrefixCache,
    late_bind_radix_prefix, next_prefill_end, publish_completed_anchors,
};
use crate::kvcache::KvCacheConfig;
use crate::nn::LlamaModel;
use crate::mtp::{MtpHeadRef, MtpState};
use crate::{Array, Device, Error, Result};
use std::sync::mpsc;
use std::time::Instant;

/// Adaptive serving throughput vs. latency profile (`--profile auto|interactive|batch`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum ServeProfile {
    /// Switch automatically between the architecture-aware interactive floor and full batch
    /// prefill based on pending queue depth, slot saturation, and streaming mode.
    #[default]
    Auto,
    /// Pin cooperative prefill to the architecture-aware floor (`512` dense, `512..=2048` MoE)
    /// for smooth interactive SSE inter-token latency.
    Interactive,
    /// Pin cooperative prefill to the full chunk size (up to `2048`, capped by memory headroom)
    /// for maximum batch throughput (`filings/hr`).
    Batch,
}

impl ServeProfile {
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "auto" => Ok(ServeProfile::Auto),
            "interactive" => Ok(ServeProfile::Interactive),
            "batch" => Ok(ServeProfile::Batch),
            other => Err(Error::InvalidArgument(format!(
                "unknown --profile {other:?} (expected auto, interactive, or batch)"
            ))),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            ServeProfile::Auto => "auto",
            ServeProfile::Interactive => "interactive",
            ServeProfile::Batch => "batch",
        }
    }
}

/// Startup-resolved cooperative prefill chunk sizing policy.
#[derive(Copy, Clone, Debug)]
pub(super) struct CoopChunkPolicy {
    pub(super) profile: ServeProfile,
    pub(super) explicit_override: Option<usize>,
    pub(super) prefill_chunk: usize,
    pub(super) arch_floor: usize,
    pub(super) mem_ceiling: usize,
}

/// Minimum GPU-efficient prefill chunk from model MoE geometry (`(1, 1)` for dense -> `512`;
/// `(E, k)` for any MoE -> `((32 * E) / k).next_power_of_two().clamp(512, 2048)`).
pub(super) fn arch_prefill_floor(model: &LlamaModel) -> usize {
    let (e, k) = model.moe_geometry();
    ((32 * e) / k.max(1)).next_power_of_two().clamp(512, 2048)
}

/// Cap prefill chunk on memory-tight systems (`< 4 GiB => 512`, `< 8 GiB => 1024`, else `2048`).
pub(super) fn memory_headroom_ceiling(available_bytes: u64, used_bytes: u64) -> usize {
    const GIB: u64 = 1024 * 1024 * 1024;
    let headroom = available_bytes.saturating_sub(used_bytes);
    if headroom < 4 * GIB {
        512
    } else if headroom < 8 * GIB {
        1024
    } else {
        2048
    }
}

fn estimate_slot_kv_bytes(model: &LlamaModel, ctx_size: usize, kv_cfg: KvCacheConfig) -> u64 {
    model
        .kv_estimate(ctx_size, ctx_size, &kv_cfg, crate::kvcache::KvUse::PromptThenDecode)
        .bytes as u64
}

impl CoopChunkPolicy {
    pub(super) fn for_model(
        model: &LlamaModel,
        slots: usize,
        ctx_size: usize,
        kv_cfg: KvCacheConfig,
        prefill_chunk: usize,
        profile: ServeProfile,
        explicit_override: Option<usize>,
    ) -> Self {
        let arch_floor = arch_prefill_floor(model);
        let mem_ceiling = if model.device == Device::Gpu {
            let avail = crate::device_info().map_or(u64::MAX, |i| i.recommended_working_set);
            // every owned buffer of the process (other models, draft / projector weights, caches, scratch) plus the
            // quantised weights every loaded model views in place from a mapped file (`mapped_view_bytes`), or this
            // model's own mapped bytes if more (float tensors too): `live_bytes` would count each mapped file whole,
            // next to the tensors copied out of it
            let mapped = (crate::alloc::mapped_view_bytes().max(0) as u64).max(model.weight_bytes_split().1 as u64);
            let weights = (crate::alloc::owned_bytes().max(0) as u64).saturating_add(mapped);
            let kv_all = estimate_slot_kv_bytes(model, ctx_size, kv_cfg).saturating_mul(slots as u64);
            memory_headroom_ceiling(avail, weights.saturating_add(kv_all))
        } else {
            2048
        };
        CoopChunkPolicy {
            profile,
            explicit_override: explicit_override.map(|n| n.max(1)),
            prefill_chunk: prefill_chunk.max(1),
            arch_floor,
            mem_ceiling,
        }
    }

    pub(super) fn chunk_for_tick(
        self,
        has_active_decode: bool,
        pending_queue: usize,
        active_slots: usize,
        total_slots: usize,
        any_non_stream: bool,
        any_long_prompt: bool,
    ) -> usize {
        if let Some(pinned) = self.explicit_override {
            return if has_active_decode { self.prefill_chunk.min(pinned) } else { self.prefill_chunk };
        }
        let ceil = self.prefill_chunk.min(self.mem_ceiling);
        if !has_active_decode {
            return ceil;
        }
        let floor = self.arch_floor.min(ceil);
        match self.profile {
            ServeProfile::Interactive => floor,
            ServeProfile::Batch => ceil,
            ServeProfile::Auto => {
                let batch_pressure = pending_queue > 0
                    || any_non_stream
                    || (total_slots > 0 && active_slots >= total_slots && any_long_prompt);
                if batch_pressure { ceil } else { floor }
            }
        }
    }

    pub(super) fn chunk_for_slots(self, slots: &[EngineSlot], pending_queue: usize) -> usize {
        let (mut active, mut decoding, mut non_stream, mut long_prompt) = (0usize, false, false, false);
        for s in slots {
            if let Some(a) = s.active.as_ref() {
                active += 1;
                decoding |= a.prefill_pos >= a.job.prompt_tokens.len();
                non_stream |= !a.job.stream;
                long_prompt |= a.job.prompt_tokens.len() > 2048;
            }
        }
        self.chunk_for_tick(decoding, pending_queue, active, slots.len(), non_stream, long_prompt)
    }
}

/// Prefill chunk selected to piggyback onto a batched decode forward pass.
pub(super) struct PiggybackPrefill {
    pub(super) idx: usize,
    pub(super) start: usize,
    pub(super) end: usize,
    pub(super) tokens: Vec<u32>,
}

/// Outcome of committing one evaluated prefill chunk on a slot.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum PrefillOutcome {
    /// More prompt tokens remain before decoding can begin.
    Intermediate,
    /// Prompt finished and `max_new == 0` (already sent `JobEvent::Done`).
    DoneMaxNewZero,
    /// Prompt finished and `act.next_logits` is populated for first-token sampling.
    ReadyToDecode,
}

/// Select at most one eligible prefilling slot from `fallback_slots` (shortest remaining prompt
/// first) to piggyback onto the active decode batch, removing it from `fallback_slots`.
pub(super) fn select_piggyback_prefill(
    model: &LlamaModel,
    step_prefill_chunk: usize,
    allow_prefix_reuse: bool,
    radix: &mut RadixPrefixCache,
    clock: u64,
    slots: &mut [EngineSlot],
    fallback_slots: &mut Vec<usize>,
) -> Option<PiggybackPrefill> {
    let chosen = pick_next_prefill_slot(fallback_slots.iter().filter_map(|&idx| {
        let slot = &slots[idx];
        let act = slot.active.as_ref()?;
        let rem = act.job.prompt_tokens.len().saturating_sub(act.prefill_pos);
        Some((idx, rem, act.started_at, slot.id))
    }))?;
    let slot = &mut slots[chosen];
    let cache_ok = (model.qwen4.is_none() && model.gemma4.is_none())
        || (slot.cache.config().window.is_none() && slot.cache.config().quant.is_none());
    if !cache_ok {
        return None;
    }
    let mut act = slot.active.take()?;
    late_bind_radix_prefix(model, radix, clock, slot, &mut act, allow_prefix_reuse);
    let prompt_len = act.job.prompt_tokens.len();
    let start = act.prefill_pos;
    if start >= prompt_len {
        slot.active = Some(act);
        return None;
    }
    // `forward` splits calls longer than the cache's chunk; the batched forward does not
    let step_prefill_chunk = slot.cache.config().chunk().map_or(step_prefill_chunk, |c| step_prefill_chunk.min(c.max(1)));
    let end = next_prefill_end(
        start,
        step_prefill_chunk,
        prompt_len,
        &[
            act.sys_anchor_at,
            act.shared_anchor_at,
            act.body_anchor_at,
            act.prompt_anchor_at,
        ],
    );
    // a non-causal image block runs in the single-slot path, whole
    if end <= start || (model.whole_images_per_forward() && act.job.prompt_tokens[start..].iter().any(|&t| crate::vision::media::is_media(t))) {
        slot.active = Some(act);
        return None;
    }
    let tokens = act.job.prompt_tokens[start..end].to_vec();
    slot.active = Some(act);
    fallback_slots.retain(|&i| i != chosen);
    Some(PiggybackPrefill { idx: chosen, start, end, tokens })
}

/// Advance Qwen4 `blk.N` MTP state lazily for an evaluated/pending prefill chunk `chunk` starting
/// at `prefill_pos`. Returns the new `mtp_last_hc` to include in `crate::eval(&roots)`.
pub(super) fn advance_prefill_mtp(
    model: &LlamaModel,
    mtp_head: Option<MtpHeadRef<'_>>,
    slot: &mut EngineSlot,
    prefill_pos: usize,
    chunk: &[u32],
    ch_hc: Option<Array>,
) -> Result<Option<Array>> {
    match (mtp_head, slot.mtp_state.as_mut(), ch_hc) {
        (Some(mtp), Some(ms), Some(ch_hc))
            if (prefill_pos == 0 && ms.is_empty())
                || (prefill_pos > 0
                    && ms.len() + 1 == prefill_pos
                    && slot.mtp_last_hc.is_some()) =>
        {
            let prev = if prefill_pos == 0 { None } else { slot.mtp_last_hc.as_ref() };
            Ok(Some(mtp.advance_prefill_chunk(model, prev, &ch_hc, chunk, ms)?))
        }
        (_, ms_opt, _) => {
            if let Some(ms) = ms_opt {
                ms.clear();
            }
            Ok(None)
        }
    }
}

/// Commit one evaluated prefill chunk on `slot`, publishing any hit prefix anchors into `radix`.
#[allow(clippy::too_many_arguments)]
pub(super) fn finish_prefill_chunk(
    slot: &mut EngineSlot,
    act: &mut ActiveJob,
    end: usize,
    logits: Array,
    new_last_hc: Option<Array>,
    allow_prefix_reuse: bool,
    radix: &mut RadixPrefixCache,
    clock: u64,
    sched: Option<&SharedScheduler>,
) -> Result<PrefillOutcome> {
    let prompt_len = act.job.prompt_tokens.len();
    slot.mtp_last_hc = new_last_hc;
    slot.cached_tokens.extend_from_slice(&act.job.prompt_tokens[act.prefill_pos..end]);
    act.prefill_pos = end;
    let export_mtp = |s: &EngineSlot| -> Option<(MtpState, Option<Array>)> {
        match (s.mtp_state.as_ref(), s.mtp_last_hc.as_ref()) {
            (Some(ms), Some(hc)) if ms.len() + 1 == s.cached_tokens.len() => {
                Some((ms.clone(), Some(hc.clone())))
            }
            _ => None,
        }
    };
    if act.sys_anchor_at == Some(end) {
        slot.system_anchor = Some(PrefixAnchor {
            tokens: slot.cached_tokens.clone(),
            snap: slot.cache.snapshot_prefix()?,
            mtp_last_hc: slot.mtp_last_hc.clone(),
        });
        if allow_prefix_reuse
            && act.job.cache_prompt
            && let Ok(shared) = slot.cache.export_shared_prefix()
        {
            radix.insert(slot.cached_tokens.clone(), shared, export_mtp(slot), clock, &slot.lora.key);
        }
    }
    if act.shared_anchor_at == Some(end) {
        slot.shared_anchor = Some(PrefixAnchor {
            tokens: slot.cached_tokens.clone(),
            snap: slot.cache.snapshot_prefix()?,
            mtp_last_hc: slot.mtp_last_hc.clone(),
        });
        if allow_prefix_reuse
            && act.job.cache_prompt
            && let Ok(shared) = slot.cache.export_shared_prefix()
        {
            radix.insert(slot.cached_tokens.clone(), shared, export_mtp(slot), clock, &slot.lora.key);
        }
    }
    if act.body_anchor_at == Some(end) {
        slot.body_anchor = Some(PrefixAnchor {
            tokens: slot.cached_tokens.clone(),
            snap: slot.cache.snapshot_prefix()?,
            mtp_last_hc: slot.mtp_last_hc.clone(),
        });
    }
    if act.prompt_anchor_at == Some(end) {
        slot.prompt_anchor = Some(PrefixAnchor {
            tokens: slot.cached_tokens.clone(),
            snap: slot.cache.snapshot_prefix()?,
            mtp_last_hc: slot.mtp_last_hc.clone(),
        });
    }
    if end == prompt_len
        && allow_prefix_reuse
        && act.job.cache_prompt
        && prompt_len >= MIN_LEARNED_PREFIX_TOKENS
    {
        radix.record_prompt(slot.cached_tokens.clone());
    }
    if prompt_len - act.reused_tokens >= 2048 {
        eprintln!(
            "[slot {}] req #{}: prefill {end}/{prompt_len} ({:.0}%)",
            slot.id,
            act.job.req_id,
            100.0 * end as f64 / prompt_len as f64
        );
    }
    if let Some(s) = sched {
        s.update_slot(slot.id, true, Some(act.job.req_id), slot.cached_tokens.len(), act.completion_tokens);
    }
    if end < prompt_len {
        return Ok(PrefillOutcome::Intermediate);
    }
    act.prefill_done_at = Some(Instant::now());
    if act.job.max_new == 0 {
        let _ = act.job.tx.send(JobEvent::Done {
            finish_reason: "length",
            prompt_tokens: prompt_len,
            reused_tokens: act.reused_tokens,
            completion_tokens: 0,
            tool_calls: Vec::new(),
        });
        return Ok(PrefillOutcome::DoneMaxNewZero);
    }
    act.next_logits = Some(logits);
    Ok(PrefillOutcome::ReadyToDecode)
}

pub(super) fn complete_slot(
    slot: &mut EngineSlot, act: &ActiveJob, radix: &mut RadixPrefixCache,
    sched: &SharedScheduler, allow_prefix_reuse: bool, clock: &mut u64,
) {
    let elapsed = act.started_at.elapsed().as_secs_f64().max(1e-6);
    let dec_s = act.prefill_done_at.map_or(elapsed, |t| t.elapsed().as_secs_f64().max(1e-6));
    let n_gen = act.completion_tokens;
    eprintln!(
        "[slot {}] req #{}: done ({} prompt [{} cached] + {} gen tokens in {:.2}s, {:.1} tok/s decode{}{})",
        slot.id, act.job.req_id, act.job.prompt_tokens.len(), act.reused_tokens, n_gen, elapsed,
        n_gen.saturating_sub(1) as f64 / dec_s, act.mtp_stats.log_suffix(), act.spec_stats.log_suffix()
    );
    sched.metrics.record_completion(act);
    *clock += 1;
    slot.last_used = *clock;
    publish_completed_anchors(
        slot, radix, act.job.prompt_tokens.len(), allow_prefix_reuse && act.job.cache_prompt, *clock,
    );
    sched.update_slot(slot.id, false, None, slot.cached_tokens.len(), n_gen);
}

pub(super) fn fail_slot(
    model: &LlamaModel, kv_cfg: KvCacheConfig, sched: &SharedScheduler,
    slot: &mut EngineSlot, req_id: u64, tx: &mpsc::Sender<JobEvent>, err: &Error,
) {
    eprintln!("[slot {}] req #{req_id}: error: {err}", slot.id);
    let _ = tx.send(JobEvent::Error { code: 500, message: err.to_string() });
    if let Ok(mut fresh) = model.new_cache_with(kv_cfg) {
        fresh.qwen4_capture_res_hc = slot.mtp_state.is_some();
        slot.cache = fresh;
    }
    if let Some(ms) = slot.mtp_state.as_mut() {
        ms.clear();
    }
    slot.mtp_last_hc = None;
    slot.cached_tokens.clear();
    slot.system_anchor = None;
    slot.shared_anchor = None;
    slot.body_anchor = None;
    slot.prompt_anchor = None;
    slot.active = None;
    sched.update_slot(slot.id, false, None, 0, 0);
}

#[cfg(test)]
mod tests {
    use super::{CoopChunkPolicy, ServeProfile, memory_headroom_ceiling};

    #[test]
    fn memory_headroom_caps_tight_systems() {
        const GIB: u64 = 1024 * 1024 * 1024;
        assert_eq!(memory_headroom_ceiling(32 * GIB, 29 * GIB), 512);
        assert_eq!(memory_headroom_ceiling(32 * GIB, 26 * GIB), 1024);
        assert_eq!(memory_headroom_ceiling(96 * GIB, 40 * GIB), 2048);
    }

    #[test]
    fn auto_profile_switches_between_interactive_floor_and_batch_ceiling() {
        let p = CoopChunkPolicy {
            profile: ServeProfile::Auto,
            explicit_override: None,
            prefill_chunk: 2048,
            arch_floor: 1024,
            mem_ceiling: 2048,
        };
        // Interactive streaming with spare slots -> architecture floor (1024 for 256E MoE).
        assert_eq!(p.chunk_for_tick(true, 0, 2, 4, false, true), 1024);
        // Queued requests -> ramp to batch ceiling (2048).
        assert_eq!(p.chunk_for_tick(true, 1, 2, 4, false, false), 2048);
        // All slots saturated with long prompts -> ramp to batch ceiling (2048).
        assert_eq!(p.chunk_for_tick(true, 0, 4, 4, false, true), 2048);
        // Non-streaming request -> ramp to batch ceiling (2048).
        assert_eq!(p.chunk_for_tick(true, 0, 2, 4, true, false), 2048);
        // Explicit override pins deterministically regardless of profile/pressure.
        let pinned = CoopChunkPolicy { explicit_override: Some(768), ..p };
        assert_eq!(pinned.chunk_for_tick(true, 5, 4, 4, true, true), 768);
        assert_eq!(pinned.chunk_for_tick(false, 5, 4, 4, true, true), 2048);
        // Interactive profile always pins floor while decoding.
        let inter = CoopChunkPolicy { profile: ServeProfile::Interactive, ..p };
        assert_eq!(inter.chunk_for_tick(true, 5, 4, 4, true, true), 1024);
        // Batch profile always pins ceiling (respecting mem_ceiling).
        let tight = CoopChunkPolicy { profile: ServeProfile::Batch, mem_ceiling: 1024, ..p };
        assert_eq!(tight.chunk_for_tick(true, 0, 1, 4, false, false), 1024);
    }
}
