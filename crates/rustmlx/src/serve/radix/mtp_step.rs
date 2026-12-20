//! Single-slot MTP speculative decode step (Qwen4, DeepSeek2 / GLM, GLM-5) and keeping a slot's
//! MTP state in step with tokens committed by other drafters (n-gram lookup).

use super::{ActiveJob, EngineSlot, emit_verified_token, sample_one};
use crate::grammar::{GrammarSession, VocabByteTrie};
use crate::mtp::MtpHeadRef;
use crate::nn::LlamaModel;
use crate::tokenizer::Tokenizer;
use crate::{Error, Result};

/// Lossless `0-ULP` MTP speculative verification. `Some(done)` when this step drafted and
/// verified; `None` when the slot is not eligible or the adaptive depth is `0` (the caller then
/// decodes `sampled` another way; an eligible slot counts that token towards the re-probe).
#[allow(clippy::too_many_arguments)]
pub(in crate::serve) fn mtp_verify_step(
    model: &LlamaModel,
    tok: &Tokenizer,
    stop_ids: &[u32],
    vocab_trie: Option<&VocabByteTrie>,
    mtp_draft_k: usize,
    mtp_head: Option<MtpHeadRef<'_>>,
    rem_budget: usize,
    slot: &mut EngineSlot,
    act: &mut ActiveJob,
    sampled: u32,
) -> Result<Option<bool>> {
    let prompt_len = act.job.prompt_tokens.len();
    let (Some(mtp), Some(ms), Some(prev_hc)) = (mtp_head, slot.mtp_state.as_mut(), slot.mtp_last_hc.clone()) else {
        return Ok(None);
    };
    if rem_budget == 0
        || slot.lora.adapter.is_some()
        || ms.len() + 1 != slot.cached_tokens.len()
        || slot.cache.config().chunk().is_some_and(|c| c <= mtp_draft_k.min(mtp.max_k()))
    {
        return Ok(None);
    }
    let kd = act.mtp_stats.adaptive_k(mtp_draft_k.min(mtp.max_k())).min(rem_budget);
    if kd == 0 {
        act.mtp_stats.note_undrafted_token();
        return Ok(None);
    }
    let mut g_probe = act.grammar_session.as_mut().map(GrammarSession::draft_probe);
    let g_draft = g_probe.as_mut().zip(vocab_trie);
    let draft = mtp.propose_draft_with_grammar(model, &prev_hc, sampled, ms, stop_ids, kd, g_draft)?;
    if draft.is_empty() {
        // `propose` already committed `sampled`'s MTP position.
        act.mtp_stats.note_undrafted_token();
        let next = model.forward(&[sampled], &mut slot.cache, true)?;
        let nhc = slot.cache.take_mtp_hidden();
        {
            let mut roots = slot.cache.arrays();
            if let Some(ref h) = nhc {
                roots.push(h);
            }
            roots.push(&next);
            crate::eval(&roots)?;
        }
        slot.mtp_last_hc = nhc;
        slot.cached_tokens.push(sampled);
        act.next_logits = Some(next);
        return Ok(Some(false));
    }
    let base_len = slot.cache.len();
    let mut verify_in = Vec::with_capacity(1 + draft.len());
    verify_in.push(sampled);
    verify_in.extend_from_slice(&draft);
    let all_logits = slot.cache.forward_speculative(model, &verify_in)?;
    let batch_hc = slot
        .cache
        .take_mtp_hidden()
        .ok_or_else(|| Error::Internal("MTP verify missing captured hidden state".into()))?;
    {
        let mut roots = slot.cache.arrays();
        roots.push(&all_logits);
        roots.push(&batch_hc);
        crate::eval(&roots)?;
    }
    slot.cached_tokens.push(sampled);
    let mut step_accepted = 0usize;
    for (i, &d_tok) in draft.iter().enumerate() {
        let row = all_logits.try_slice(0, i, i + 1)?;
        let g_step = act.grammar_session.as_mut().zip(vocab_trie);
        let v_tok = sample_one(&row, &act.job.params, &mut act.sampler, g_step, act.job.seed, act.completion_tokens, &mut act.job.ext)?;
        let done = emit_verified_token(tok, stop_ids, vocab_trie, prompt_len, act, v_tok)?;
        if v_tok == d_tok {
            step_accepted += 1;
        }
        if done || v_tok != d_tok {
            act.mtp_stats.record_step(draft.len(), step_accepted);
            let keep = base_len + 1 + i;
            slot.cache.truncate_speculative(keep)?;
            slot.cached_tokens.truncate(keep);
            if i > 0 {
                let mtp_in = batch_hc.try_slice(1, 0, i)?;
                mtp.populate_state_only(model, &mtp_in, &draft[..i], ms)?;
            }
            if done {
                let lhc = batch_hc.try_slice(1, i, i + 1)?.try_contiguous()?;
                let mut roots = slot.cache.arrays();
                if i > 0 {
                    roots.extend(ms.arrays());
                }
                roots.push(&lhc);
                crate::eval(&roots)?;
                slot.mtp_last_hc = Some(lhc);
                return Ok(Some(true));
            }
            slot.mtp_last_hc = Some(batch_hc.try_slice(1, i, i + 1)?);
            act.pending_token = Some(v_tok);
            return Ok(Some(false));
        }
        slot.cached_tokens.push(v_tok);
    }
    act.mtp_stats.record_step(draft.len(), step_accepted);
    slot.cache.clear_speculative();
    let n_d = draft.len();
    let mtp_in = batch_hc.try_slice(1, 0, n_d)?;
    mtp.populate_state_only(model, &mtp_in, &draft, ms)?;
    slot.mtp_last_hc = Some(batch_hc.try_slice(1, n_d, n_d + 1)?);
    act.next_logits = Some(all_logits.try_slice(0, n_d, n_d + 1)?);
    Ok(Some(false))
}

/// After another drafter (n-gram lookup) committed `slot.cached_tokens[n0..]` with one batched
/// forward, advance the MTP state over those positions from the hidden states that forward
/// captured, so MTP can draft again on the next step. Clears the state when it cannot follow.
pub(in crate::serve) fn sync_mtp_after_spec(
    model: &LlamaModel,
    mtp_head: Option<MtpHeadRef<'_>>,
    slot: &mut EngineSlot,
    n0: usize,
) -> Result<()> {
    let captured = slot.cache.take_mtp_hidden();
    let Some(ms) = slot.mtp_state.as_mut() else { return Ok(()) };
    let n1 = slot.cached_tokens.len();
    let rows = n1.saturating_sub(n0);
    let advanced = match (mtp_head, slot.mtp_last_hc.as_ref(), captured) {
        (Some(mtp), Some(prev), Some(h)) if rows > 0 && ms.len() + 1 == n0 && h.shape().get(1).is_some_and(|&t| t >= rows) => {
            let h_rows = h.try_slice(1, 0, rows)?;
            Some(mtp.advance_prefill_chunk(model, Some(prev), &h_rows, &slot.cached_tokens[n0..n1], ms)?)
        }
        _ => None,
    };
    match advanced {
        Some(last) => {
            let mut roots = ms.arrays();
            roots.push(&last);
            crate::eval(&roots)?;
            slot.mtp_last_hc = Some(last);
        }
        None => {
            ms.clear();
            slot.mtp_last_hc = None;
        }
    }
    Ok(())
}
