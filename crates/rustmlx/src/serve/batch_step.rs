//! Cooperative `B > 1` batched single-token decode step for [`super::engine::run_engine_loop`].
//!
//! Partitions active serving slots into ragged `B > 1` batched decode (`LlamaModel::forward_batch_decode`,
//! up to [`MAX_DECODE_BATCH`] slots sharing one weight read and one [`crate::eval`]) and fallback
//! slots (`step_slot`, keeping `K = 3` MTP / PLD speculation for `B == 1`, prefill, and Rank 8
//! grammar forced-token fast-forward).

use super::engine::{JobEvent, SharedScheduler};
use super::radix::{
    ActiveJob, EngineSlot, RadixPrefixCache, emit_verified_token, flush_pending_mtp,
    publish_completed_anchors, sample_one,
};
use crate::grammar::VocabByteTrie;
use crate::kvcache::KvCacheConfig;
use crate::nn::{KvCache, LlamaModel};
use crate::qwen4::Qwen4MtpHead;
use crate::tokenizer::Tokenizer;
use crate::{Array, Error, Result};
use std::sync::atomic::Ordering;
use std::sync::mpsc;

const MAX_DECODE_BATCH: usize = 4;

fn collect_mut_caches<'a>(slots: &'a mut [EngineSlot], indices: &[usize]) -> Result<Vec<&'a mut KvCache>> {
    let mut out = Vec::with_capacity(indices.len());
    let (mut rest, mut offset) = (slots, 0usize);
    for &idx in indices {
        if idx < offset || idx - offset >= rest.len() {
            return Err(Error::Internal("batch decode slot indices not strictly sorted".into()));
        }
        let (_, tail) = rest.split_at_mut(idx - offset);
        let (head, next_rest) = tail
            .split_first_mut()
            .ok_or_else(|| Error::Internal("batch decode empty tail".into()))?;
        out.push(&mut head.cache);
        rest = next_rest;
        offset = idx + 1;
    }
    Ok(out)
}

fn complete_slot(
    slot: &mut EngineSlot, act: &ActiveJob, radix: &mut RadixPrefixCache,
    sched: &SharedScheduler, allow_prefix_reuse: bool, clock: &mut u64,
) {
    let elapsed = act.started_at.elapsed().as_secs_f64().max(1e-6);
    let dec_s = act.prefill_done_at.map_or(elapsed, |t| t.elapsed().as_secs_f64().max(1e-6));
    let n_gen = act.completion_tokens;
    eprintln!(
        "[slot {}] req #{}: done ({} prompt [{} cached] + {} gen tokens in {:.2}s, {:.1} tok/s decode)",
        slot.id, act.job.req_id, act.job.prompt_tokens.len(), act.reused_tokens, n_gen, elapsed,
        n_gen.saturating_sub(1) as f64 / dec_s
    );
    *clock += 1;
    slot.last_used = *clock;
    publish_completed_anchors(
        slot, radix, act.job.prompt_tokens.len(), allow_prefix_reuse && act.job.cache_prompt, *clock,
    );
    sched.update_slot(slot.id, false, None, slot.cached_tokens.len(), n_gen);
}

fn fail_slot(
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

fn route_to_fallback(slots: &mut [EngineSlot], items: &[(usize, u32)], fallback: &mut Vec<usize>) {
    for &(idx, tok_s) in items {
        if let Some(act) = slots[idx].active.as_mut() {
            act.pending_token = Some(tok_s);
        }
        fallback.push(idx);
    }
}

fn sample_for_slot(
    tok: &Tokenizer, stop_ids: &[u32], vocab_trie: Option<&VocabByteTrie>,
    slot: &EngineSlot, act: &mut ActiveJob,
) -> Result<Option<u32>> {
    if let Some(t) = act.pending_token.take() {
        return Ok(Some(t));
    }
    let logits = act.next_logits.take().ok_or_else(|| Error::Internal("decode step missing next_logits".into()))?;
    if let Some(gs) = act.grammar_session.as_mut() {
        gs.update_channel_gate(act.decoder.answer_preamble_allowlist(tok), &act.emitted_answer);
    }
    let step_idx = act.completion_tokens;
    let g_arg = act.grammar_session.as_mut().zip(vocab_trie);
    let s = sample_one(&logits, &act.job.params, &mut act.sampler, g_arg, act.job.seed, step_idx)?;
    if emit_verified_token(tok, stop_ids, vocab_trie, act.job.prompt_tokens.len(), act, s)? {
        flush_pending_mtp(slot.mtp_state.as_ref())?;
        return Ok(None);
    }
    Ok(Some(s))
}

fn run_decode_chunk(
    model: &LlamaModel, q4_mtp: Option<&Qwen4MtpHead>, sched: &SharedScheduler,
    clock: &mut u64, slots: &mut [EngineSlot], chunk: &[(usize, u32)],
) -> Result<()> {
    let chunk_indices: Vec<usize> = chunk.iter().map(|&(i, _)| i).collect();
    let chunk_tokens: Vec<u32> = chunk.iter().map(|&(_, t)| t).collect();
    let logits = {
        let mut chunk_caches = collect_mut_caches(slots, &chunk_indices)?;
        model.forward_batch_decode(&chunk_tokens, &mut chunk_caches)?
    };
    let mut single_lhcs: Vec<Option<Array>> = Vec::with_capacity(chunk.len());
    for &(idx, tok_s) in chunk {
        let slot = &mut slots[idx];
        let lhc = match (
            q4_mtp, slot.mtp_state.as_mut(), slot.mtp_last_hc.as_ref(), slot.cache.qwen4_last_res_hc.take(),
        ) {
            (Some(mtp), Some(ms), Some(prev), Some(ch_hc)) if ms.len() + 1 == slot.cached_tokens.len() => {
                Some(mtp.advance_prefill_chunk(model, Some(prev), &ch_hc, &[tok_s], ms)?)
            }
            (_, ms_opt, _, _) => {
                if let Some(ms) = ms_opt {
                    ms.clear();
                }
                None
            }
        };
        single_lhcs.push(lhc);
    }
    {
        let mut roots: Vec<&Array> = Vec::new();
        for (k, &(idx, _)) in chunk.iter().enumerate() {
            let slot = &slots[idx];
            roots.extend(slot.cache.arrays());
            if let Some(ms) = slot.mtp_state.as_ref() {
                roots.extend(ms.arrays());
            }
            if let Some(ref h) = single_lhcs[k] {
                roots.push(h);
            }
        }
        roots.push(&logits);
        crate::eval(&roots)?;
    }
    let mut row_logits = Vec::with_capacity(chunk.len());
    for k in 0..chunk.len() {
        row_logits.push(logits.try_slice(0, k, k + 1)?);
    }
    *clock += 1;
    for ((&(idx, tok_s), lhc), row) in chunk.iter().zip(single_lhcs).zip(row_logits) {
        let slot = &mut slots[idx];
        slot.mtp_last_hc = lhc;
        slot.cached_tokens.push(tok_s);
        let cached_len = slot.cached_tokens.len();
        if let Some(act) = slot.active.as_mut() {
            act.next_logits = Some(row);
            sched.update_slot(slot.id, true, Some(act.job.req_id), cached_len, act.completion_tokens);
        }
    }
    Ok(())
}

/// Advance all ready `B >= 2` decoding slots in batched chunks of [`MAX_DECODE_BATCH`], and return
/// the sorted indices of remaining active slots that should run through [`super::radix::step_slot`].
#[allow(clippy::too_many_arguments)]
pub(super) fn step_ready_decode_batch(
    model: &LlamaModel, tok: &Tokenizer, stop_ids: &[u32], vocab_trie: Option<&VocabByteTrie>,
    kv_cfg: KvCacheConfig, allow_prefix_reuse: bool, mtp_draft_k: usize,
    radix: &mut RadixPrefixCache, sched: &SharedScheduler, clock: &mut u64, slots: &mut [EngineSlot],
) -> Vec<usize> {
    // 1. Cancellation pass across all active slots.
    for slot in slots.iter_mut() {
        if slot.active.as_ref().is_some_and(|a| a.job.cancelled.load(Ordering::Relaxed))
            && let Some(act) = slot.active.take()
        {
            eprintln!("[slot {}] req #{}: client disconnected, aborting slot", slot.id, act.job.req_id);
            if let Err(e) = flush_pending_mtp(slot.mtp_state.as_ref()) {
                eprintln!("[slot {}] req #{}: mtp flush on cancel failed: {e}", slot.id, act.job.req_id);
                if let Some(ms) = slot.mtp_state.as_mut() {
                    ms.clear();
                }
                slot.mtp_last_hc = None;
            }
            *clock += 1;
            publish_completed_anchors(
                slot, radix, act.job.prompt_tokens.len(), allow_prefix_reuse && act.job.cache_prompt, *clock,
            );
            sched.update_slot(slot.id, false, None, slot.cached_tokens.len(), 0);
        }
    }

    // 2. Pre-forward sample & partition pass across remaining active slots.
    let mut fallback_slots = Vec::new();
    let mut ready_decode: Vec<(usize, u32)> = Vec::new();
    for (idx, slot) in slots.iter_mut().enumerate() {
        let Some(mut act) = slot.active.take() else { continue };
        if act.prefill_pos < act.job.prompt_tokens.len() {
            slot.active = Some(act);
            fallback_slots.push(idx);
            continue;
        }
        let sampled = match sample_for_slot(tok, stop_ids, vocab_trie, slot, &mut act) {
            Ok(None) => {
                complete_slot(slot, &act, radix, sched, allow_prefix_reuse, clock);
                continue;
            }
            Ok(Some(s)) => s,
            Err(e) => {
                fail_slot(model, kv_cfg, sched, slot, act.job.req_id, &act.job.tx, &e);
                continue;
            }
        };
        let rem_budget = act.job.max_new.saturating_sub(act.completion_tokens);
        let has_forced_run = if rem_budget > 0
            && act.job.stop_strings.is_empty()
            && let (Some(gs), Some(trie)) = (act.grammar_session.as_ref(), vocab_trie)
        {
            match gs.peek_forced_run(trie, rem_budget) {
                Ok(run) => !run.is_empty(),
                Err(e) => {
                    fail_slot(model, kv_cfg, sched, slot, act.job.req_id, &act.job.tx, &e);
                    continue;
                }
            }
        } else {
            false
        };
        let cache_ok = model.qwen4.is_none()
            || (slot.cache.config().window.is_none() && slot.cache.config().quant.is_none());
        if has_forced_run || !cache_ok {
            act.pending_token = Some(sampled);
            slot.active = Some(act);
            fallback_slots.push(idx);
        } else {
            slot.active = Some(act);
            ready_decode.push((idx, sampled));
        }
    }

    // 3. Single-slot or unsupported models fall back to `step_slot` (preserving K=3 MTP / PLD).
    if ready_decode.len() < 2 || !model.supports_batch_decode() {
        route_to_fallback(slots, &ready_decode, &mut fallback_slots);
        fallback_slots.sort_unstable();
        return fallback_slots;
    }

    // 4. Batched forward in chunks of MAX_DECODE_BATCH.
    let q4_mtp = model
        .qwen4
        .as_deref()
        .and_then(|q| q.mtp.as_deref())
        .filter(|_| mtp_draft_k > 0 && model.adapter.is_none());
    for chunk in ready_decode.chunks(MAX_DECODE_BATCH) {
        if chunk.len() < 2 {
            route_to_fallback(slots, chunk, &mut fallback_slots);
            continue;
        }
        if let Err(e) = run_decode_chunk(model, q4_mtp, sched, clock, slots, chunk) {
            for &(idx, _) in chunk {
                let slot = &mut slots[idx];
                if let Some(act) = slot.active.take() {
                    fail_slot(model, kv_cfg, sched, slot, act.job.req_id, &act.job.tx, &e);
                }
            }
        }
    }
    fallback_slots.sort_unstable();
    fallback_slots
}
