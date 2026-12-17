//! Cooperative `B > 1` ragged batched decode step for [`super::engine::run_engine_loop`].
//!
//! Partitions active serving slots into ragged `B > 1` batched multi-token forward passes
//! (`LlamaModel::forward_batch_tokens`, up to [`MAX_DECODE_BATCH`] slots sharing ONE weight read and
//! ONE [`crate::eval`]) — keeping **both** Rank 8 grammar forced-token fast-forward runs AND Rank 9
//! Qwen4 `blk.N` MTP speculative verification (`K <= 3`, batched `propose_draft_batch` + batched
//! `populate_state_only_batch`) inside the same batch!

use super::engine::{JobEvent, SharedScheduler};
use super::radix::{
    ActiveJob, EngineSlot, RadixPrefixCache, emit_verified_token, flush_pending_mtp,
    publish_completed_anchors, sample_one,
};
use crate::grammar::{GrammarDraftProbe, GrammarSession, VocabByteTrie};
use crate::kvcache::KvCacheConfig;
use crate::nn::{KvCache, LlamaModel};
use crate::qwen4::{Qwen4MtpHead, Qwen4MtpState};
use crate::random::{Key, SamplingParams};
use crate::tokenizer::Tokenizer;
use crate::{Array, Device, Error, Result};
use std::sync::atomic::Ordering;
use std::sync::mpsc;

const MAX_DECODE_BATCH: usize = 4;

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
#[inline]
fn slot_batch_mtp_k(has_grammar: bool, draft_steps: usize, accept_rate: Option<f32>, configured_k: usize) -> usize {
    if configured_k == 0 {
        return 0;
    }
    if has_grammar {
        if draft_steps < 8 {
            return configured_k.min(3);
        }
        match accept_rate {
            Some(r) if r >= 0.65 => configured_k.min(3),
            Some(r) if r >= 0.35 => configured_k.min(2),
            _ => 0,
        }
    } else if draft_steps < 4 {
        configured_k.min(2)
    } else {
        match accept_rate {
            Some(r) if r >= 0.85 => configured_k.min(3),
            Some(r) if r >= 0.65 => configured_k.min(2),
            _ => 0,
        }
    }
}

fn effective_chunk_mtp_k(slots: &[EngineSlot], chunk: &[ReadySlot], configured_k: usize) -> usize {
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
                    act.grammar_session.is_some(),
                    act.mtp_stats.draft_steps,
                    act.mtp_stats.rolling_accept_rate(),
                    configured_k,
                )
            })
        })
        .min()
        .unwrap_or(0)
}

struct ReadySlot {
    idx: usize,
    sampled: u32,
    forced_run: Vec<u32>,
}

struct ChunkSlotPlan {
    idx: usize,
    tokens: Vec<u32>,
    draft_len: usize,
    mtp_anchor_committed: bool,
    base_len: usize,
}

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

#[allow(clippy::type_complexity)]
fn collect_mut_mtp_and_probes<'a>(
    slots: &'a mut [EngineSlot],
    indices: &[usize],
) -> Result<(Vec<&'a mut Qwen4MtpState>, Vec<Option<GrammarDraftProbe<'a>>>)> {
    let mut mtp_out = Vec::with_capacity(indices.len());
    let mut probe_out = Vec::with_capacity(indices.len());
    let (mut rest, mut offset) = (slots, 0usize);
    for &idx in indices {
        if idx < offset || idx - offset >= rest.len() {
            return Err(Error::Internal("batch mtp slot indices not strictly sorted".into()));
        }
        let (_, tail) = rest.split_at_mut(idx - offset);
        let (head, next_rest) = tail
            .split_first_mut()
            .ok_or_else(|| Error::Internal("batch mtp empty tail".into()))?;
        let ms = head
            .mtp_state
            .as_mut()
            .ok_or_else(|| Error::Internal("batch mtp slot missing mtp_state".into()))?;
        let probe = head
            .active
            .as_mut()
            .and_then(|a| a.grammar_session.as_mut())
            .map(GrammarSession::draft_probe);
        mtp_out.push(ms);
        probe_out.push(probe);
        rest = next_rest;
        offset = idx + 1;
    }
    Ok((mtp_out, probe_out))
}

fn complete_slot(
    slot: &mut EngineSlot, act: &ActiveJob, radix: &mut RadixPrefixCache,
    sched: &SharedScheduler, allow_prefix_reuse: bool, clock: &mut u64,
) {
    let elapsed = act.started_at.elapsed().as_secs_f64().max(1e-6);
    let dec_s = act.prefill_done_at.map_or(elapsed, |t| t.elapsed().as_secs_f64().max(1e-6));
    let n_gen = act.completion_tokens;
    eprintln!(
        "[slot {}] req #{}: done ({} prompt [{} cached] + {} gen tokens in {:.2}s, {:.1} tok/s decode{})",
        slot.id, act.job.req_id, act.job.prompt_tokens.len(), act.reused_tokens, n_gen, elapsed,
        n_gen.saturating_sub(1) as f64 / dec_s, act.mtp_stats.log_suffix()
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

fn route_to_fallback(slots: &mut [EngineSlot], items: &[ReadySlot], fallback: &mut Vec<usize>) {
    for item in items {
        if let Some(act) = slots[item.idx].active.as_mut() {
            act.pending_token = Some(item.sampled);
        }
        fallback.push(item.idx);
    }
}

fn pre_batch_gpu_sample(slots: &[EngineSlot]) -> Vec<Option<u32>> {
    let mut out = vec![None; slots.len()];
    let mut pending: Vec<(usize, Array)> = Vec::new();
    for (idx, slot) in slots.iter().enumerate() {
        let Some(act) = slot.active.as_ref() else { continue };
        if act.prefill_pos < act.job.prompt_tokens.len()
            || act.pending_token.is_some()
            || act.grammar_session.is_some()
            || !act.job.params.is_basic()
            || act.job.params.validate().is_err()
        {
            continue;
        }
        let Some(logits) = act.next_logits.as_ref() else { continue };
        let ok_shape = matches!(logits.shape(), [v] | [1, v] if *v > 0 && *v <= kernels::MAX_ROW);
        if !ok_shape || !logits.dtype().is_float() || logits.device() != Device::Gpu {
            continue;
        }
        let Ok(s32) = u32::try_from(act.completion_tokens) else { continue };
        let sp = SamplingParams {
            temperature: act.job.params.temperature,
            top_k: act.job.params.top_k,
            top_p: act.job.params.top_p,
        };
        let key = Key::new(act.job.seed).fold_in(s32);
        if let Ok(arr) = crate::random::sample(logits, &sp, key) {
            pending.push((idx, arr));
        }
    }
    if pending.len() < 2 {
        return out;
    }
    let refs: Vec<&Array> = pending.iter().map(|(_, a)| a).collect();
    if crate::eval(&refs).is_err() {
        return out;
    }
    for (idx, arr) in pending {
        if let Ok(bits) = arr.to_bits()
            && let Some(&tok) = bits.first()
        {
            out[idx] = Some(tok);
        }
    }
    out
}

fn sample_for_slot(
    tok: &Tokenizer, stop_ids: &[u32], vocab_trie: Option<&VocabByteTrie>,
    slot: &EngineSlot, act: &mut ActiveJob, pre_sampled: Option<u32>,
) -> Result<Option<u32>> {
    if let Some(t) = act.pending_token.take() {
        return Ok(Some(t));
    }
    let s = if let Some(s) = pre_sampled {
        act.next_logits = None;
        s
    } else {
        let logits = act.next_logits.take().ok_or_else(|| Error::Internal("decode step missing next_logits".into()))?;
        if let Some(gs) = act.grammar_session.as_mut() {
            gs.update_channel_gate(act.decoder.answer_preamble_allowlist(tok), &act.emitted_answer);
        }
        let step_idx = act.completion_tokens;
        let g_arg = act.grammar_session.as_mut().zip(vocab_trie);
        sample_one(&logits, &act.job.params, &mut act.sampler, g_arg, act.job.seed, step_idx)?
    };
    if emit_verified_token(tok, stop_ids, vocab_trie, act.job.prompt_tokens.len(), act, s)? {
        flush_pending_mtp(slot.mtp_state.as_ref(), slot.mtp_last_hc.as_ref())?;
        return Ok(None);
    }
    Ok(Some(s))
}

#[allow(clippy::too_many_arguments)]
fn run_decode_chunk(
    model: &LlamaModel, tok: &Tokenizer, stop_ids: &[u32], vocab_trie: Option<&VocabByteTrie>,
    q4_mtp: Option<&Qwen4MtpHead>, allow_prefix_reuse: bool, allow_spec_lookup: bool,
    mtp_draft_k: usize, radix: &mut RadixPrefixCache, sched: &SharedScheduler,
    clock: &mut u64, slots: &mut [EngineSlot], chunk: &[ReadySlot],
) -> Result<()> {
    // 1. Emit any grammar forced-run tokens up front (identical to `radix.rs:487-502`),
    //    and collect per-slot token plans (`forced_run` or candidate MTP / 1-token decode).
    let mut plans: Vec<ChunkSlotPlan> = Vec::with_capacity(chunk.len());
    let mut mtp_plan_pos: Vec<usize> = Vec::new();
    let mut mtp_slot_indices: Vec<usize> = Vec::new();
    let mut mtp_k_per_slot: Vec<usize> = Vec::new();
    let mut mtp_anchors: Vec<u32> = Vec::new();
    let mut mtp_prev_hcs: Vec<Array> = Vec::new();

    for item in chunk {
        let slot = &mut slots[item.idx];
        if !item.forced_run.is_empty() {
            let mut batch_in = Vec::with_capacity(1 + item.forced_run.len());
            batch_in.push(item.sampled);
            let mut finished = false;
            {
                let Some(act) = slot.active.as_mut() else { continue };
                let prompt_len = act.job.prompt_tokens.len();
                for &ftok in &item.forced_run {
                    if act.job.params.mirostat == 2 {
                        act.sampler.mirostat_mu = reference::ops::add(
                            act.sampler.mirostat_mu,
                            reference::ops::mul(act.job.params.mirostat_eta, act.job.params.mirostat_tau),
                        );
                    }
                    act.mtp_stats.forced_tokens += 1;
                    if emit_verified_token(tok, stop_ids, vocab_trie, prompt_len, act, ftok)? {
                        finished = true;
                        break;
                    }
                    batch_in.push(ftok);
                }
            }
            if finished {
                flush_pending_mtp(slot.mtp_state.as_ref(), slot.mtp_last_hc.as_ref())?;
                if let Some(act) = slot.active.take() {
                    complete_slot(slot, &act, radix, sched, allow_prefix_reuse, clock);
                }
                continue;
            }
            let base_len = slot.cache.len();
            plans.push(ChunkSlotPlan {
                idx: item.idx,
                tokens: batch_in,
                draft_len: 0,
                mtp_anchor_committed: false,
                base_len,
            });
            continue;
        }

        let Some(act) = slot.active.as_ref() else { continue };
        let rem_budget = act.job.max_new.saturating_sub(act.completion_tokens);
        let can_mtp = allow_spec_lookup
            && q4_mtp.is_some()
            && mtp_draft_k > 0
            && rem_budget > 0
            && slot.mtp_state.as_ref().is_some_and(|ms| ms.len() + 1 == slot.cached_tokens.len())
            && slot.mtp_last_hc.is_some()
            && slot.cache.config().chunk().is_none_or(|c| c > mtp_draft_k);
        if can_mtp && let Some(prev_hc) = slot.mtp_last_hc.clone() {
            let kd = mtp_draft_k.min(rem_budget);
            mtp_plan_pos.push(plans.len());
            mtp_slot_indices.push(item.idx);
            mtp_k_per_slot.push(kd);
            mtp_anchors.push(item.sampled);
            mtp_prev_hcs.push(prev_hc);
        }
        let base_len = slot.cache.len();
        plans.push(ChunkSlotPlan {
            idx: item.idx,
            tokens: vec![item.sampled],
            draft_len: 0,
            mtp_anchor_committed: false,
            base_len,
        });
    }
    if plans.is_empty() {
        return Ok(());
    }

    // 2. Propose greedy (optionally grammar-constrained) MTP drafts across all eligible slots
    //    in ONE batched `blk.N` weight read per draft step.
    if let Some(mtp) = q4_mtp
        && !mtp_slot_indices.is_empty()
    {
        let prev_refs: Vec<&Array> = mtp_prev_hcs.iter().collect();
        let drafts = {
            let (mut mtp_states, mut mtp_probes) = collect_mut_mtp_and_probes(slots, &mtp_slot_indices)?;
            let probe_args: Vec<Option<(&mut GrammarDraftProbe, &VocabByteTrie)>> = mtp_probes
                .iter_mut()
                .map(|p| p.as_mut().zip(vocab_trie))
                .collect();
            mtp.propose_draft_batch(
                model,
                &prev_refs,
                &mtp_anchors,
                &mut mtp_states,
                stop_ids,
                &mtp_k_per_slot,
                probe_args,
            )?
        };
        for (&ppos, draft) in mtp_plan_pos.iter().zip(drafts) {
            plans[ppos].mtp_anchor_committed = true;
            if !draft.is_empty() {
                plans[ppos].draft_len = draft.len();
                plans[ppos].tokens.extend_from_slice(&draft);
            }
        }
    }

    // 3. Execute ONE ragged multi-token batched forward pass (`forward_batch_tokens_selected`) +
    //    ONE `eval` across all slots, skipping unused `head_hc`/`lm_head` rows for forced-run slots.
    let any_spec = plans.iter().any(|p| p.draft_len > 0);
    let plan_indices: Vec<usize> = plans.iter().map(|p| p.idx).collect();
    let token_slices: Vec<&[u32]> = plans.iter().map(|p| p.tokens.as_slice()).collect();
    let all_rows_per_slot: Vec<bool> = plans.iter().map(|p| p.draft_len > 0).collect();
    let all_logits = {
        let mut chunk_caches = collect_mut_caches(slots, &plan_indices)?;
        model.forward_batch_tokens_selected(&token_slices, &mut chunk_caches, any_spec, &all_rows_per_slot)?
    };
    let mut batch_hcs: Vec<Option<Array>> = Vec::with_capacity(plans.len());
    for p in &plans {
        batch_hcs.push(slots[p.idx].cache.qwen4_last_res_hc.take());
    }
    {
        let mut roots: Vec<&Array> = Vec::new();
        for (p, hc_opt) in plans.iter().zip(&batch_hcs) {
            roots.extend(slots[p.idx].cache.arrays());
            if let Some(h) = hc_opt {
                roots.push(h);
            }
        }
        roots.push(&all_logits);
        crate::eval(&roots)?;
    }

    // 4. Verify MTP drafts (or commit forced-run / 1-token outputs) and collect all `blk.N`
    //    KV-sync inputs for ONE batched `populate_state_only_batch` call.
    //    Keep `slot.active` intact across `?` calls and defer `complete_slot` until after Step 5
    //    so any error cleanly triggers `fail_slot` on every slot in the chunk.
    let mut sync_slot_indices: Vec<usize> = Vec::new();
    let mut sync_hcs: Vec<Array> = Vec::new();
    let mut sync_tokens: Vec<Vec<u32>> = Vec::new();
    let mut completed_indices: Vec<usize> = Vec::new();
    let mut row_cursor = 0usize;
    *clock += 1;

    for (p, hc_opt) in plans.iter().zip(batch_hcs) {
        let m = p.tokens.len();
        let n_logit_rows = if p.draft_len > 0 { m } else { 1 };
        let (lo, hi) = (row_cursor, row_cursor + n_logit_rows);
        row_cursor = hi;
        let slot = &mut slots[p.idx];

        if p.draft_len == 0 {
            slot.cache.clear_speculative();
            // Non-speculative slot (forced-run, 1-token decode, or empty MTP draft).
            if p.mtp_anchor_committed {
                // `propose_draft_batch` already committed the anchor token (`ms.len() == L`);
                // keep `ms` intact and retain `hc_opt` for the next step (matching `radix.rs:554-568`).
                slot.mtp_last_hc = hc_opt;
            } else if let (Some(_), Some(ms), Some(prev), Some(ch_hc)) =
                (q4_mtp, slot.mtp_state.as_mut(), slot.mtp_last_hc.as_ref(), hc_opt)
            {
                if ms.len() + 1 == slot.cached_tokens.len() {
                    let mtp_in = if m == 1 {
                        prev.clone()
                    } else {
                        let prefix = ch_hc.try_slice(1, 0, m - 1)?;
                        Array::try_concatenate(&[prev, &prefix], 1)?
                    };
                    sync_slot_indices.push(p.idx);
                    sync_hcs.push(mtp_in);
                    sync_tokens.push(p.tokens.clone());
                    slot.mtp_last_hc = Some(ch_hc.try_slice(1, m - 1, m)?.try_copy()?);
                } else {
                    ms.clear();
                    slot.mtp_last_hc = None;
                }
            } else if let Some(ms) = slot.mtp_state.as_mut() {
                ms.clear();
                slot.mtp_last_hc = None;
            }
            slot.cached_tokens.extend_from_slice(&p.tokens);
            let cached_len = slot.cached_tokens.len();
            if let Some(act) = slot.active.as_mut() {
                act.next_logits = Some(all_logits.try_slice(0, hi - 1, hi)?);
                sched.update_slot(slot.id, true, Some(act.job.req_id), cached_len, act.completion_tokens);
            }
            continue;
        }

        // Speculative MTP verification slot (`tokens = [sampled, draft[0..draft_len]]`).
        let batch_hc = hc_opt.ok_or_else(|| Error::Internal("Qwen4 batch MTP verify missing res_hc".into()))?;
        if slot.active.is_none() {
            continue;
        }
        slot.cached_tokens.push(p.tokens[0]);
        let draft = &p.tokens[1..];
        let mut step_accepted = 0usize;
        let mut rejected_or_done = false;
        for (i, &d_tok) in draft.iter().enumerate() {
            let row = all_logits.try_slice(0, lo + i, lo + i + 1)?;
            let (v_tok, done) = {
                let Some(act_ref) = slot.active.as_mut() else { break };
                let prompt_len = act_ref.job.prompt_tokens.len();
                let g_step = act_ref.grammar_session.as_mut().zip(vocab_trie);
                let v_tok = sample_one(
                    &row, &act_ref.job.params, &mut act_ref.sampler, g_step, act_ref.job.seed, act_ref.completion_tokens,
                )?;
                let done = emit_verified_token(tok, stop_ids, vocab_trie, prompt_len, act_ref, v_tok)?;
                if v_tok == d_tok {
                    step_accepted += 1;
                }
                (v_tok, done)
            };
            if done || v_tok != d_tok {
                if let Some(act_ref) = slot.active.as_mut() {
                    act_ref.mtp_stats.record_step(draft.len(), step_accepted);
                }
                let keep = p.base_len + 1 + i;
                slot.cache.truncate_speculative_no_eval(keep)?;
                slot.cached_tokens.truncate(keep);
                if i > 0 {
                    sync_slot_indices.push(p.idx);
                    sync_hcs.push(batch_hc.try_slice(1, 0, i)?);
                    sync_tokens.push(draft[..i].to_vec());
                }
                if done {
                    slot.mtp_last_hc = Some(batch_hc.try_slice(1, i, i + 1)?.try_contiguous()?);
                    completed_indices.push(p.idx);
                } else {
                    slot.mtp_last_hc = Some(batch_hc.try_slice(1, i, i + 1)?.try_copy()?);
                    let cached_len = slot.cached_tokens.len();
                    if let Some(act_ref) = slot.active.as_mut() {
                        act_ref.pending_token = Some(v_tok);
                        sched.update_slot(slot.id, true, Some(act_ref.job.req_id), cached_len, act_ref.completion_tokens);
                    }
                }
                rejected_or_done = true;
                break;
            }
            slot.cached_tokens.push(v_tok);
        }
        if !rejected_or_done
            && let Some(act_ref) = slot.active.as_mut()
        {
            act_ref.mtp_stats.record_step(draft.len(), step_accepted);
        }
        if !rejected_or_done {
            slot.cache.clear_speculative();
            let n_d = draft.len();
            sync_slot_indices.push(p.idx);
            sync_hcs.push(batch_hc.try_slice(1, 0, n_d)?);
            sync_tokens.push(draft.to_vec());
            slot.mtp_last_hc = Some(batch_hc.try_slice(1, n_d, n_d + 1)?.try_copy()?);
            let cached_len = slot.cached_tokens.len();
            if let Some(act_ref) = slot.active.as_mut() {
                act_ref.next_logits = Some(all_logits.try_slice(0, lo + n_d, lo + n_d + 1)?);
                sched.update_slot(slot.id, true, Some(act_ref.job.req_id), cached_len, act_ref.completion_tokens);
            }
        }
    }

    // 5. Sync `blk.N` KV/QSA state across all slots in ONE batched `populate_state_only_batch` call.
    //    Keep BOTH non-completed slots' MTP sync AND lazy GDN rollback unevaluated here so they fuse
    //    into the next tick's `propose_draft_batch` / `forward_batch_tokens` command buffer (0 extra
    //    GPU drains on rejected ticks); only drain synchronously for slots completing this tick.
    if let Some(mtp) = q4_mtp
        && !sync_slot_indices.is_empty()
    {
        let hc_refs: Vec<&Array> = sync_hcs.iter().collect();
        let tok_refs: Vec<&[u32]> = sync_tokens.iter().map(Vec::as_slice).collect();
        {
            let (mut mtp_states, _) = collect_mut_mtp_and_probes(slots, &sync_slot_indices)?;
            mtp.populate_state_only_batch(model, &hc_refs, &tok_refs, &mut mtp_states)?;
        }
    }
    if !completed_indices.is_empty() {
        let mut roots: Vec<&Array> = Vec::new();
        for &idx in &completed_indices {
            roots.extend(slots[idx].cache.arrays());
            if let Some(ms) = slots[idx].mtp_state.as_ref() {
                roots.extend(ms.arrays());
            }
            if let Some(ref h) = slots[idx].mtp_last_hc {
                roots.push(h);
            }
        }
        if !roots.is_empty() {
            crate::eval(&roots)?;
        }
    }
    for idx in completed_indices {
        let slot = &mut slots[idx];
        if let Some(act) = slot.active.take() {
            complete_slot(slot, &act, radix, sched, allow_prefix_reuse, clock);
        }
    }
    Ok(())
}

/// Advance all ready `B >= 2` decoding slots in batched chunks of [`MAX_DECODE_BATCH`], and return
/// the sorted indices of remaining active slots that should run through [`super::radix::step_slot`].
#[allow(clippy::too_many_arguments)]
pub(super) fn step_ready_decode_batch(
    model: &LlamaModel, tok: &Tokenizer, stop_ids: &[u32], vocab_trie: Option<&VocabByteTrie>,
    kv_cfg: KvCacheConfig, allow_prefix_reuse: bool, allow_spec_lookup: bool, mtp_draft_k: usize,
    radix: &mut RadixPrefixCache, sched: &SharedScheduler, clock: &mut u64, slots: &mut [EngineSlot],
) -> Vec<usize> {
    // 1. Cancellation pass across all active slots.
    for slot in slots.iter_mut() {
        if slot.active.as_ref().is_some_and(|a| a.job.cancelled.load(Ordering::Relaxed))
            && let Some(act) = slot.active.take()
        {
            eprintln!("[slot {}] req #{}: client disconnected, aborting slot", slot.id, act.job.req_id);
            if let Err(e) = flush_pending_mtp(slot.mtp_state.as_ref(), slot.mtp_last_hc.as_ref()) {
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
    //    Batch basic GPU sampling across all eligible slots into ONE `crate::eval` round-trip.
    let pre_sampled = pre_batch_gpu_sample(slots);
    let mut fallback_slots = Vec::new();
    let mut ready_decode: Vec<ReadySlot> = Vec::new();
    for (idx, slot) in slots.iter_mut().enumerate() {
        let Some(mut act) = slot.active.take() else { continue };
        if act.prefill_pos < act.job.prompt_tokens.len() {
            slot.active = Some(act);
            fallback_slots.push(idx);
            continue;
        }
        let sampled = match sample_for_slot(tok, stop_ids, vocab_trie, slot, &mut act, pre_sampled[idx]) {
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
        let forced_run = if rem_budget > 0
            && act.job.stop_strings.is_empty()
            && let (Some(gs), Some(trie)) = (act.grammar_session.as_ref(), vocab_trie)
        {
            match gs.peek_forced_run(trie, rem_budget) {
                Ok(run) => run,
                Err(e) => {
                    fail_slot(model, kv_cfg, sched, slot, act.job.req_id, &act.job.tx, &e);
                    continue;
                }
            }
        } else {
            Vec::new()
        };
        let cache_ok = (model.qwen4.is_none() && model.gemma4.is_none())
            || (slot.cache.config().window.is_none() && slot.cache.config().quant.is_none());
        if !cache_ok {
            act.pending_token = Some(sampled);
            slot.active = Some(act);
            fallback_slots.push(idx);
        } else {
            slot.active = Some(act);
            ready_decode.push(ReadySlot { idx, sampled, forced_run });
        }
    }

    // 3. Single-slot or unsupported models fall back to `step_slot`.
    if ready_decode.len() < 2 || !model.supports_batch_decode() {
        route_to_fallback(slots, &ready_decode, &mut fallback_slots);
        fallback_slots.sort_unstable();
        return fallback_slots;
    }

    // 4. Ragged multi-token batched forward in chunks of MAX_DECODE_BATCH.
    let q4_mtp = model
        .qwen4
        .as_deref()
        .and_then(|q| q.mtp.as_deref())
        .filter(|_| allow_spec_lookup && mtp_draft_k > 0 && model.adapter.is_none());
    for chunk in ready_decode.chunks(MAX_DECODE_BATCH) {
        if chunk.len() < 2 {
            route_to_fallback(slots, chunk, &mut fallback_slots);
            continue;
        }
        let chunk_mtp_k = effective_chunk_mtp_k(slots, chunk, mtp_draft_k);
        let chunk_q4_mtp = q4_mtp.filter(|_| chunk_mtp_k > 0);
        if let Err(e) = run_decode_chunk(
            model, tok, stop_ids, vocab_trie, chunk_q4_mtp, allow_prefix_reuse, allow_spec_lookup,
            chunk_mtp_k, radix, sched, clock, slots, chunk,
        ) {
            for item in chunk {
                let slot = &mut slots[item.idx];
                if let Some(act) = slot.active.take() {
                    fail_slot(model, kv_cfg, sched, slot, act.job.req_id, &act.job.tx, &e);
                }
            }
        }
    }
    fallback_slots.sort_unstable();
    fallback_slots
}

#[cfg(test)]
mod tests {
    use super::{effective_batch_mtp_k, slot_batch_mtp_k};

    #[test]
    fn effective_batch_mtp_k_caps_single_and_disables_batched() {
        assert_eq!(effective_batch_mtp_k(0, 3), 3);
        assert_eq!(effective_batch_mtp_k(1, 0), 0);
        assert_eq!(effective_batch_mtp_k(1, 1), 1);
        assert_eq!(effective_batch_mtp_k(1, 3), 3);
        assert_eq!(effective_batch_mtp_k(1, 5), 3);
        assert_eq!(effective_batch_mtp_k(2, 3), 0);
        assert_eq!(effective_batch_mtp_k(4, 3), 0);
        assert_eq!(effective_batch_mtp_k(4, 0), 0);
    }

    #[test]
    fn adaptive_batch_mtp_tiers_by_grammar_and_rolling_acceptance() {
        assert_eq!(slot_batch_mtp_k(false, 0, None, 3), 2);
        assert_eq!(slot_batch_mtp_k(false, 4, Some(0.90), 3), 3);
        assert_eq!(slot_batch_mtp_k(false, 4, Some(0.70), 3), 2);
        assert_eq!(slot_batch_mtp_k(false, 4, Some(0.40), 3), 0);
        assert_eq!(slot_batch_mtp_k(true, 0, None, 3), 3);
        assert_eq!(slot_batch_mtp_k(true, 8, Some(0.88), 3), 3);
        assert_eq!(slot_batch_mtp_k(true, 8, Some(0.50), 3), 2);
        assert_eq!(slot_batch_mtp_k(true, 8, Some(0.34), 3), 0);
        assert_eq!(slot_batch_mtp_k(true, 8, None, 3), 0);
        // Short burst of 3 consecutive 0/3 rejections after a 94% run must not kill MTP.
        let mut st = crate::qwen4::MtpRequestStats::default();
        for _ in 0..20 {
            st.record_step(3, 3);
        }
        for _ in 0..3 {
            st.record_step(3, 0);
        }
        assert!(slot_batch_mtp_k(true, st.draft_steps, st.rolling_accept_rate(), 3) >= 2);
    }
}
