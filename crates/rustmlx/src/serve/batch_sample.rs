//! Parallel per-slot CPU grammar masking + sampling helpers for `B >= 2` batched decode.
//!
//! When `B >= 2` slots run strict-JSON grammar sampling (or CPU-side sampling at `temp > 0`),
//! each slot's `151k..262k`-vocab grammar mask + sparse/dense sampler is independent and operates
//! on an already-evaluated `logits` row. Running them concurrently via [`std::thread::scope`]
//! reduces `B = 4` CPU sampling/verification wall time by ~3–3.5× with bit-identical output.

use super::radix::{ActiveJob, EngineSlot, emit_verified_token, flush_pending_mtp, sample_one};
use crate::grammar::VocabByteTrie;
use crate::random::{Key, SamplingParams};
use crate::tokenizer::Tokenizer;
use crate::{Array, Device, Error, Result};

pub(super) fn sample_for_slot(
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
        sample_one(&logits, &act.job.params, &mut act.sampler, g_arg, act.job.seed, step_idx, &mut act.job.ext)?
    };
    if emit_verified_token(tok, stop_ids, vocab_trie, act.job.prompt_tokens.len(), act, s)? {
        flush_pending_mtp(slot.mtp_state.as_ref(), slot.mtp_last_hc.as_ref())?;
        return Ok(None);
    }
    Ok(Some(s))
}

/// Batch-sample non-grammar basic-params slots on GPU in a single `eval`.
pub(super) fn pre_batch_gpu_sample(slots: &[EngineSlot]) -> Vec<Option<u32>> {
    let mut out = vec![None; slots.len()];
    let mut pending: Vec<(usize, Array)> = Vec::new();
    for (idx, slot) in slots.iter().enumerate() {
        let Some(act) = slot.active.as_ref() else { continue };
        if act.prefill_pos < act.job.prompt_tokens.len()
            || act.pending_token.is_some()
            || act.grammar_engaged()
            || act.job.ext.is_active()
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

/// Parallel pre-forward CPU sampling across all ready decoding slots that were not pre-sampled on
/// GPU and do not already hold a `pending_token`.
///
/// Updates each eligible slot's `grammar_session` channel gate, consumes its `next_logits`, and
/// returns `Vec<Option<Result<u32>>>` indexed by slot position.
pub(super) fn parallel_pre_sample(
    tok: &Tokenizer,
    vocab_trie: Option<&VocabByteTrie>,
    slots: &mut [EngineSlot],
    gpu_pre_sampled: &[Option<u32>],
) -> Vec<Option<Result<u32>>> {
    let mut results: Vec<Option<Result<u32>>> = (0..slots.len()).map(|_| None).collect();
    let eligible: Vec<usize> = slots
        .iter()
        .enumerate()
        .filter_map(|(idx, slot)| {
            if gpu_pre_sampled[idx].is_some() {
                return None;
            }
            let act = slot.active.as_ref()?;
            if act.prefill_pos < act.job.prompt_tokens.len()
                || act.pending_token.is_some()
                || act.next_logits.is_none()
            {
                return None;
            }
            Some(idx)
        })
        .collect();
    if eligible.len() < 2 {
        return results;
    }

    let mut slot_refs: Vec<(usize, &mut EngineSlot)> = Vec::with_capacity(eligible.len());
    let (mut rest, mut offset) = (slots, 0usize);
    for &idx in &eligible {
        let (_, tail) = rest.split_at_mut(idx - offset);
        let Some((head, next_rest)) = tail.split_first_mut() else {
            break;
        };
        slot_refs.push((idx, head));
        rest = next_rest;
        offset = idx + 1;
    }

    let mut out_pairs: Vec<(usize, Option<Result<u32>>)> = slot_refs.iter().map(|(i, _)| (*i, None)).collect();
    std::thread::scope(|s| {
        for ((_, slot), (_, out_slot)) in slot_refs.into_iter().zip(out_pairs.iter_mut()) {
            s.spawn(move || {
                let Some(act) = slot.active.as_mut() else { return };
                let Some(logits) = act.next_logits.take() else { return };
                if let Some(gs) = act.grammar_session.as_mut() {
                    gs.update_channel_gate(act.decoder.answer_preamble_allowlist(tok), &act.emitted_answer);
                }
                let step_idx = act.completion_tokens;
                let g_arg = act.grammar_session.as_mut().zip(vocab_trie);
                *out_slot = Some(sample_one(&logits, &act.job.params, &mut act.sampler, g_arg, act.job.seed, step_idx, &mut act.job.ext));
            });
        }
    });
    for (idx, res) in out_pairs {
        results[idx] = res;
    }
    results
}

/// Per-slot outcome of parallel MTP draft verification.
pub(super) struct MtpVerifyOutcome {
    pub(super) step_accepted: usize,
    pub(super) rejected_or_done: bool,
    pub(super) stop_idx: usize,
    pub(super) done: bool,
    pub(super) rejected_tok: u32,
}

/// Verify `draft[0..draft_len]` for a single MTP slot against its pre-sliced `draft_rows`.
fn verify_one_mtp_slot(
    tok: &Tokenizer,
    stop_ids: &[u32],
    vocab_trie: Option<&VocabByteTrie>,
    slot: &mut EngineSlot,
    sampled_tok: u32,
    draft: &[u32],
    draft_rows: &[Array],
) -> Result<MtpVerifyOutcome> {
    slot.cached_tokens.push(sampled_tok);
    let mut step_accepted = 0usize;
    for (i, (&d_tok, row)) in draft.iter().zip(draft_rows.iter()).enumerate() {
        let Some(act_ref) = slot.active.as_mut() else {
            return Ok(MtpVerifyOutcome {
                step_accepted,
                rejected_or_done: true,
                stop_idx: i,
                done: true,
                rejected_tok: 0,
            });
        };
        let prompt_len = act_ref.job.prompt_tokens.len();
        let g_step = act_ref.grammar_session.as_mut().zip(vocab_trie);
        let v_tok = sample_one(
            row, &act_ref.job.params, &mut act_ref.sampler, g_step, act_ref.job.seed, act_ref.completion_tokens,
            &mut act_ref.job.ext,
        )?;
        let done = emit_verified_token(tok, stop_ids, vocab_trie, prompt_len, act_ref, v_tok)?;
        if v_tok == d_tok {
            step_accepted += 1;
        }
        if done || v_tok != d_tok {
            return Ok(MtpVerifyOutcome {
                step_accepted,
                rejected_or_done: true,
                stop_idx: i,
                done,
                rejected_tok: v_tok,
            });
        }
        slot.cached_tokens.push(v_tok);
    }
    Ok(MtpVerifyOutcome {
        step_accepted,
        rejected_or_done: false,
        stop_idx: draft.len(),
        done: false,
        rejected_tok: 0,
    })
}

/// Parallelize MTP draft verification across all speculative slots in a batch chunk.
///
/// `items` must have strictly increasing `slot_idx` values. When fewer than 2 slots are
/// speculative, runs inline without spawning threads.
pub(super) fn verify_mtp_slots(
    tok: &Tokenizer,
    stop_ids: &[u32],
    vocab_trie: Option<&VocabByteTrie>,
    slots: &mut [EngineSlot],
    items: &[(usize, u32, &[u32], Vec<Array>)],
) -> Vec<Result<MtpVerifyOutcome>> {
    if items.is_empty() {
        return Vec::new();
    }
    if items.len() == 1 {
        let (slot_idx, sampled_tok, draft, ref rows) = items[0];
        return vec![verify_one_mtp_slot(tok, stop_ids, vocab_trie, &mut slots[slot_idx], sampled_tok, draft, rows)];
    }

    let mut slot_refs: Vec<&mut EngineSlot> = Vec::with_capacity(items.len());
    let (mut rest, mut offset) = (slots, 0usize);
    for &(slot_idx, _, _, _) in items {
        if slot_idx < offset || slot_idx - offset >= rest.len() {
            return (0..items.len())
                .map(|_| Err(crate::Error::Internal("verify_mtp_slots indices not strictly sorted".into())))
                .collect();
        }
        let (_, tail) = rest.split_at_mut(slot_idx - offset);
        let Some((head, next_rest)) = tail.split_first_mut() else {
            return (0..items.len())
                .map(|_| Err(crate::Error::Internal("verify_mtp_slots empty tail".into())))
                .collect();
        };
        slot_refs.push(head);
        rest = next_rest;
        offset = slot_idx + 1;
    }

    let mut outcomes: Vec<Option<Result<MtpVerifyOutcome>>> = (0..items.len()).map(|_| None).collect();
    std::thread::scope(|s| {
        for ((slot, &(_, sampled_tok, draft, ref rows)), out) in
            slot_refs.into_iter().zip(items.iter()).zip(outcomes.iter_mut())
        {
            s.spawn(move || {
                *out = Some(verify_one_mtp_slot(tok, stop_ids, vocab_trie, slot, sampled_tok, draft, rows));
            });
        }
    });
    outcomes
        .into_iter()
        .map(|o| {
            o.unwrap_or_else(|| {
                Err(crate::Error::Internal("parallel MTP verify thread did not produce outcome".into()))
            })
        })
        .collect()
}
