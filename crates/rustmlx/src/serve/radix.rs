//! Cross-slot Copy-on-Write LRU Radix Prefix KV Cache and Lossless Prompt-Lookup Speculative
//! Draft Generator for `rustmlx serve`.
//!
//! - [`RadixPrefixCache`] stores up to `MAX_RADIX_ENTRIES` evaluated [`KvSharedPrefix`] checkpoints
//!   keyed by token prefixes across all server slots. When any slot finishes prefilling a system
//!   prompt, explicit `cache_control` / `cache_prefix_tokens` boundary, or learned LCP prefix, it
//!   publishes a CoW handle so any other slot (even concurrently!) can adopt the longest matching
//!   prefix in `O(layers)` without copying KV bytes or re-prefilling.
//! - [`propose_prompt_lookup`] scans the slot's token history (`cached_tokens`) from most-recent to
//!   oldest for an N-gram suffix match (`N = 4` down to `2`) and proposes up to `MAX_DRAFT_TOKENS`
//!   (`3`) draft tokens, verified in a single `M = K + 1 <= 4` `model.forward` pass (`matvec4` /
//!   `qmatvec`, ~1.22x the cost of `M = 1`) with 100% lossless rollback on rejection.

use super::chat::TokenStreamDecoder;
use super::engine::{GenerationJob, JobEvent};
use super::tools::{ToolCallDelta, ToolStreamParser};
use crate::grammar::{GrammarSession, HostMaskStep, VocabByteTrie};
use crate::kvcache::KvPrefixSnapshot;
use crate::nn::{KvCache, LlamaModel};
use crate::qwen4::{MtpRequestStats, Qwen4MtpState};
use crate::random::{Key, SamplerChainParams, SamplerState, sample_chain, sample_chain_f32_in_place};
use crate::tokenizer::Tokenizer;
use crate::{Array, Error, Result};
use std::sync::atomic::Ordering;
use std::sync::mpsc;
use std::time::Instant;

/// Minimum shared-prefix extension (beyond an already-matched anchor) for automatic LCP anchor
/// learning on hybrid/recurrent models without explicit `cache_control` / `cache_prefix_tokens`.
pub(super) const MIN_LEARNED_PREFIX_TOKENS: usize = 16;

/// Pre-closure body anchor slack (`max_reuse - BODY_TAIL_SLACK`) captured on long recurrent prompts
/// so validation retries that append error feedback before `<|im_end|>\n<|im_start|>assistant\n`
/// still hit the full document body instead of falling back to the short system/learned prefix.
pub(super) const BODY_TAIL_SLACK: usize = 12;

#[derive(Clone)]
pub(super) struct PrefixAnchor {
    pub(super) tokens: Vec<u32>,
    pub(super) snap: KvPrefixSnapshot,
    pub(super) mtp_last_hc: Option<Array>,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum AnchorKind {
    System,
    Shared,
    Body,
    Prompt,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum ReusePlan {
    Fresh,
    Continue(usize),
    TruncateStateless(usize),
    RestoreAnchor(AnchorKind, usize),
}

impl ReusePlan {
    pub(super) fn tokens(self) -> usize {
        match self {
            ReusePlan::Fresh => 0,
            ReusePlan::Continue(n) | ReusePlan::TruncateStateless(n) | ReusePlan::RestoreAnchor(_, n) => n,
        }
    }
}

pub(super) struct ActiveJob {
    pub(super) job: GenerationJob,
    pub(super) reused_tokens: usize,
    pub(super) prefill_pos: usize,
    pub(super) sys_anchor_at: Option<usize>,
    pub(super) shared_anchor_at: Option<usize>,
    pub(super) body_anchor_at: Option<usize>,
    pub(super) prompt_anchor_at: Option<usize>,
    pub(super) next_logits: Option<Array>,
    pub(super) pending_token: Option<u32>,
    pub(super) sampler: SamplerState,
    pub(super) completion_tokens: usize,
    pub(super) decoder: TokenStreamDecoder,
    pub(super) emitted_answer: String,
    pub(super) grammar_session: Option<GrammarSession>,
    pub(super) tool_parser: ToolStreamParser,
    pub(super) started_at: Instant,
    pub(super) prefill_done_at: Option<Instant>,
    pub(super) pld_miss: bool,
    pub(super) mtp_stats: MtpRequestStats,
}

pub(super) struct EngineSlot {
    pub(super) id: usize,
    pub(super) cache: KvCache,
    pub(super) mtp_state: Option<Qwen4MtpState>,
    pub(super) mtp_last_hc: Option<Array>,
    pub(super) cached_tokens: Vec<u32>,
    pub(super) system_anchor: Option<PrefixAnchor>,
    pub(super) shared_anchor: Option<PrefixAnchor>,
    pub(super) body_anchor: Option<PrefixAnchor>,
    pub(super) prompt_anchor: Option<PrefixAnchor>,
    pub(super) last_used: u64,
    pub(super) active: Option<ActiveJob>,
}

pub(super) fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

mod reuse;
pub(super) use reuse::{apply_reuse_plan, import_radix_hit_into_slot, peer_prefix_lcp, plan_slot_reuse, select_idle_slot};

fn next_prefill_end(
    pos: usize,
    chunk: usize,
    prompt_len: usize,
    anchors: &[Option<usize>],
) -> usize {
    let mut end = (pos + chunk).min(prompt_len);
    for &b in anchors.iter().flatten() {
        if b > pos && b < end {
            end = b;
        }
    }
    end
}

/// Publish a slot's completed `body_anchor` and `prompt_anchor` (or stateless `max_reuse` prefix)
/// into `RadixPrefixCache` AFTER decoding finishes (or before eviction), avoiding any CoW buffer
/// sharing during the request's own decode loop while ensuring cross-slot and interleaved retries
/// hit the full 14k+ prompt anchor instead of a short learned prefix.
pub(super) fn publish_completed_anchors(
    slot: &EngineSlot,
    radix: &mut RadixPrefixCache,
    prompt_len: usize,
    enabled: bool,
    clock: u64,
) {
    if !enabled {
        return;
    }
    let mtp_at = |n: usize, lhc: Option<&Array>| -> Option<(Qwen4MtpState, Array)> {
        let (ms, hc) = (slot.mtp_state.as_ref()?, lhc?);
        if n == 0 || ms.len() < n - 1 {
            return None;
        }
        let mut ms_sub = ms.clone();
        ms_sub.truncate(n - 1);
        crate::eval(&ms_sub.arrays()).ok()?;
        Some((ms_sub, hc.clone()))
    };
    let mut published_any = false;
    for anch in [&slot.body_anchor, &slot.prompt_anchor].into_iter().flatten() {
        let n = anch.tokens.len();
        if n > 0
            && n <= slot.cache.len()
            && slot.cached_tokens.starts_with(&anch.tokens)
            && let Ok(shared) = slot.cache.export_shared_from_snapshot(&anch.snap)
        {
            radix.insert(
                anch.tokens.clone(),
                shared,
                mtp_at(n, anch.mtp_last_hc.as_ref()),
                clock,
            );
            published_any = true;
        }
    }
    if !published_any && !slot.cache.has_recurrent_state() && prompt_len > 1 {
        let n = (prompt_len - 1).min(slot.cache.len()).min(slot.cached_tokens.len());
        if n >= MIN_LEARNED_PREFIX_TOKENS
            && let Ok(shared) = slot.cache.export_shared_stateless_at(n)
        {
            radix.insert(slot.cached_tokens[..n].to_vec(), shared, None, clock);
        }
    }
}

pub(super) fn sample_one(
    logits: &Array,
    params: &SamplerChainParams,
    sampler: &mut SamplerState,
    grammar: Option<(&mut GrammarSession, &VocabByteTrie)>,
    seed: u64,
    step: usize,
) -> Result<u32> {
    let s32 = u32::try_from(step).map_err(|_| Error::Unsupported("more than 2^32 sampled tokens".into()))?;
    let key = Key::new(seed).fold_in(s32);
    if let Some((gs, trie)) = grammar {
        let vocab = logits.size();
        let mut need_dense = false;
        match gs.mask_evaluated_row(logits, trie)? {
            HostMaskStep::Forced(only_tok) => {
                if params.mirostat == 2 {
                    sampler.mirostat_mu = reference::ops::add(
                        sampler.mirostat_mu,
                        reference::ops::mul(params.mirostat_eta, params.mirostat_tau),
                    );
                }
                return Ok(only_tok);
            }
            HostMaskStep::Sparse(pairs) => {
                if let Some(tok) = reference::sampler::sample_token_sparse(pairs, vocab, params, sampler, key.0)
                    .map_err(Error::InvalidArgument)?
                {
                    return Ok(tok);
                }
                need_dense = true;
            }
            HostMaskStep::Masked(row) => return sample_chain_f32_in_place(row, params, sampler, key),
            HostMaskStep::Dormant => {}
        }
        if need_dense {
            return sample_chain_f32_in_place(gs.materialize_sparse_into_dense(vocab), params, sampler, key);
        }
    }
    sample_chain(logits, params, sampler, key)
}

pub(super) fn flush_pending_mtp(mtp_state: Option<&Qwen4MtpState>, mtp_last_hc: Option<&Array>) -> Result<()> {
    let mut roots: Vec<&Array> = mtp_state.map_or_else(Vec::new, Qwen4MtpState::arrays);
    if let Some(h) = mtp_last_hc {
        roots.push(h);
    }
    if roots.iter().any(|a| !a.is_evaluated()) {
        crate::eval(&roots)?;
    }
    Ok(())
}

fn send_delta(
    tx: &mpsc::Sender<JobEvent>,
    reasoning: String,
    content: String,
    tool_calls: Vec<ToolCallDelta>,
) -> bool {
    if reasoning.is_empty() && content.is_empty() && tool_calls.is_empty() {
        return true;
    }
    tx.send(JobEvent::Delta { reasoning, content, tool_calls }).is_ok()
}

/// Emit one verified token through `act.decoder`, `act.grammar_session`, `act.tool_parser`, and
/// `act.job.tx`. Returns `Ok(true)` if the job finished (`stop`, `tool_calls`, `max_new`, or
/// client disconnect), or `Ok(false)` to continue decoding.
pub(super) fn emit_verified_token(
    tok: &Tokenizer,
    stop_ids: &[u32],
    vocab_trie: Option<&VocabByteTrie>,
    prompt_len: usize,
    act: &mut ActiveJob,
    sampled: u32,
) -> Result<bool> {
    act.sampler.accept(sampled);
    if let (Some(gs), Some(trie)) = (act.grammar_session.as_mut(), vocab_trie) {
        gs.accept_token(trie, sampled)?;
    }
    let out = act.decoder.push_token(tok, stop_ids, sampled)?;
    if !out.stopped_by_token {
        act.completion_tokens += 1;
    }
    if !out.content_delta.is_empty() {
        act.emitted_answer.push_str(&out.content_delta);
    }
    if let Some(gs) = act.grammar_session.as_mut() {
        gs.update_channel_gate(act.decoder.answer_preamble_allowlist(tok), &act.emitted_answer);
    }
    let (vis_content, mut tc_deltas) = act.tool_parser.push(&out.content_delta);
    if !send_delta(&act.job.tx, out.reasoning_delta, vis_content, tc_deltas.split_off(0)) {
        act.job.cancelled.store(true, Ordering::Relaxed);
        return Ok(true);
    }
    if out.stopped {
        let (tail_c, tail_tc) = act.tool_parser.finish();
        let _ = send_delta(&act.job.tx, String::new(), tail_c, tail_tc);
        let reason = if act.tool_parser.has_tool_calls() {
            "tool_calls"
        } else {
            "stop"
        };
        let _ = act.job.tx.send(JobEvent::Done {
            finish_reason: reason,
            prompt_tokens: prompt_len,
            reused_tokens: act.reused_tokens,
            completion_tokens: act.completion_tokens,
            tool_calls: act.tool_parser.completed_calls().to_vec(),
        });
        return Ok(true);
    }
    if act.completion_tokens >= act.job.max_new {
        let (rf, cf) = act.decoder.finish_on_length(tok)?;
        let (vis_cf, mut tc_f) = act.tool_parser.push(&cf);
        let (tail_c, tail_tc) = act.tool_parser.finish();
        tc_f.extend(tail_tc);
        let combined_c = format!("{vis_cf}{tail_c}");
        let _ = send_delta(&act.job.tx, rf, combined_c, tc_f);
        let reason = if act.tool_parser.has_tool_calls() {
            "tool_calls"
        } else {
            "length"
        };
        let _ = act.job.tx.send(JobEvent::Done {
            finish_reason: reason,
            prompt_tokens: prompt_len,
            reused_tokens: act.reused_tokens,
            completion_tokens: act.completion_tokens,
            tool_calls: act.tool_parser.completed_calls().to_vec(),
        });
        return Ok(true);
    }
    Ok(false)
}

/// Execute one cooperative prefill chunk or one token (with Rank 8 Grammar PDA forced-token
/// batched fast-forward and lossless Prompt-Lookup speculative verification up to `M <= 4`)
/// decode step on `slot`.
#[allow(clippy::too_many_arguments)]
pub(super) fn step_slot(
    model: &LlamaModel,
    tok: &Tokenizer,
    stop_ids: &[u32],
    vocab_trie: Option<&VocabByteTrie>,
    prefill_chunk: usize,
    allow_prefix_reuse: bool,
    allow_spec_lookup: bool,
    mtp_draft_k: usize,
    radix: &mut RadixPrefixCache,
    clock: u64,
    slot: &mut EngineSlot,
    act: &mut ActiveJob,
) -> Result<bool> {
    let q4_mtp = model
        .qwen4
        .as_deref()
        .and_then(|q| q.mtp.as_deref())
        .filter(|_| mtp_draft_k > 0 && model.adapter.is_none());
    let prompt_len = act.job.prompt_tokens.len();
    if act.prefill_pos < prompt_len {
        reuse::late_bind_radix_prefix(radix, clock, slot, act, allow_prefix_reuse);
        let end = next_prefill_end(
            act.prefill_pos,
            prefill_chunk,
            prompt_len,
            &[
                act.sys_anchor_at,
                act.shared_anchor_at,
                act.body_anchor_at,
                act.prompt_anchor_at,
            ],
        );
        let chunk = &act.job.prompt_tokens[act.prefill_pos..end];
        let logits = model.forward(chunk, &mut slot.cache, true)?;
        let new_last_hc = match (q4_mtp, slot.mtp_state.as_mut(), slot.cache.qwen4_last_res_hc.take()) {
            (Some(mtp), Some(ms), Some(ch_hc))
                if (act.prefill_pos == 0 && ms.is_empty())
                    || (act.prefill_pos > 0
                        && ms.len() + 1 == act.prefill_pos
                        && slot.mtp_last_hc.is_some()) =>
            {
                let prev = if act.prefill_pos == 0 {
                    None
                } else {
                    slot.mtp_last_hc.as_ref()
                };
                Some(mtp.advance_prefill_chunk(model, prev, &ch_hc, chunk, ms)?)
            }
            (_, ms_opt, _) => {
                if let Some(ms) = ms_opt {
                    ms.clear();
                }
                None
            }
        };
        {
            let mut roots = slot.cache.arrays();
            if let Some(ms) = slot.mtp_state.as_ref() {
                roots.extend(ms.arrays());
            }
            if let Some(ref lhc) = new_last_hc {
                roots.push(lhc);
            }
            if end == prompt_len && act.job.max_new > 0 {
                roots.push(&logits);
            }
            crate::eval(&roots)?;
        }
        slot.mtp_last_hc = new_last_hc;
        slot.cached_tokens.extend_from_slice(chunk);
        act.prefill_pos = end;
        let export_mtp = |s: &EngineSlot| -> Option<(Qwen4MtpState, Array)> {
            match (s.mtp_state.as_ref(), s.mtp_last_hc.as_ref()) {
                (Some(ms), Some(hc)) if ms.len() + 1 == s.cached_tokens.len() => {
                    Some((ms.clone(), hc.clone()))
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
                radix.insert(slot.cached_tokens.clone(), shared, export_mtp(slot), clock);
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
                radix.insert(slot.cached_tokens.clone(), shared, export_mtp(slot), clock);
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
        if end == prompt_len && allow_prefix_reuse && act.job.cache_prompt && prompt_len >= MIN_LEARNED_PREFIX_TOKENS {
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
        if end < prompt_len {
            return Ok(false);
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
            return Ok(true);
        }
        act.next_logits = Some(logits);
    }

    let sampled = if let Some(tok) = act.pending_token.take() {
        tok
    } else {
        let logits = act
            .next_logits
            .take()
            .ok_or_else(|| Error::Internal("decode step missing next_logits".into()))?;
        if let Some(gs) = act.grammar_session.as_mut() {
            gs.update_channel_gate(act.decoder.answer_preamble_allowlist(tok), &act.emitted_answer);
        }
        let step_idx = act.completion_tokens;
        let g_arg = match (act.grammar_session.as_mut(), vocab_trie) {
            (Some(gs), Some(tr)) => Some((gs, tr)),
            _ => None,
        };
        let s = sample_one(&logits, &act.job.params, &mut act.sampler, g_arg, act.job.seed, step_idx)?;
        if emit_verified_token(tok, stop_ids, vocab_trie, prompt_len, act, s)? {
            flush_pending_mtp(slot.mtp_state.as_ref(), slot.mtp_last_hc.as_ref())?;
            return Ok(true);
        }
        s
    };

    let rem_budget = act.job.max_new.saturating_sub(act.completion_tokens);

    // Rank 8 Forced-Token Batched Fast-Forward (`docs/FP_CONTRACT_GRAMMAR_MASK.md` §5):
    // When the active grammar PDA deterministically forces a multi-token chain `[t_0, ..., t_{k-1}]`
    // (100% acceptance without evaluating logits at intermediate forced tokens, works on BOTH
    // stateless AND hybrid/recurrent Qwen4/Qwen3.5/Inkling2 models!), emit the forced run and
    // advance `[sampled, t_0, ..., t_{k-1}]` in ONE batched `model.forward` pass!
    if rem_budget > 0
        && act.job.stop_strings.is_empty()
        && let (Some(gs), Some(trie)) = (act.grammar_session.as_ref(), vocab_trie)
    {
        let forced_run = gs.peek_forced_run(trie, rem_budget)?;
        if !forced_run.is_empty() {
            let mut batch_in = Vec::with_capacity(1 + forced_run.len());
            batch_in.push(sampled);
            for &ftok in &forced_run {
                if act.job.params.mirostat == 2 {
                    act.sampler.mirostat_mu = reference::ops::add(
                        act.sampler.mirostat_mu,
                        reference::ops::mul(act.job.params.mirostat_eta, act.job.params.mirostat_tau),
                    );
                }
                act.mtp_stats.forced_tokens += 1;
                if emit_verified_token(tok, stop_ids, vocab_trie, prompt_len, act, ftok)? {
                    flush_pending_mtp(slot.mtp_state.as_ref(), slot.mtp_last_hc.as_ref())?;
                    return Ok(true);
                }
                batch_in.push(ftok);
            }
            let next = model.forward(&batch_in, &mut slot.cache, true)?;
            let ff_last_hc = match (
                q4_mtp,
                slot.mtp_state.as_mut(),
                slot.mtp_last_hc.as_ref(),
                slot.cache.qwen4_last_res_hc.take(),
            ) {
                (Some(mtp), Some(ms), Some(prev), Some(ch_hc))
                    if ms.len() + 1 == slot.cached_tokens.len() =>
                {
                    Some(mtp.advance_prefill_chunk(model, Some(prev), &ch_hc, &batch_in, ms)?)
                }
                (_, ms_opt, _, _) => {
                    if let Some(ms) = ms_opt {
                        ms.clear();
                    }
                    None
                }
            };
            {
                let mut roots = slot.cache.arrays();
                if let Some(ms) = slot.mtp_state.as_ref() {
                    roots.extend(ms.arrays());
                }
                if let Some(ref lhc) = ff_last_hc {
                    roots.push(lhc);
                }
                roots.push(&next);
                crate::eval(&roots)?;
            }
            slot.mtp_last_hc = ff_last_hc;
            slot.cached_tokens.extend_from_slice(&batch_in);
            act.next_logits = Some(next);
            return Ok(false);
        }
    }

    // Rank 9 Qwen4 `blk.40` NextN/MTP Lossless `0-ULP` Speculative Verification (`K = 3`, `M = 4`,
    // `docs/FP_CONTRACT_QWEN4.md` §5):
    if allow_spec_lookup
        && rem_budget > 0
        && let (Some(mtp), Some(ms), Some(prev_hc)) =
            (q4_mtp, slot.mtp_state.as_mut(), slot.mtp_last_hc.clone())
        && ms.len() + 1 == slot.cached_tokens.len()
        && slot.cache.config().chunk().is_none_or(|c| c > mtp_draft_k.min(3))
    {
        let kd = mtp_draft_k.min(3).min(rem_budget);
        let mut g_probe = act.grammar_session.as_mut().map(GrammarSession::draft_probe);
        let g_draft = g_probe.as_mut().zip(vocab_trie);
        let draft =
            mtp.propose_draft_with_grammar(model, &prev_hc, sampled, ms, stop_ids, kd, g_draft)?;
        if draft.is_empty() {
            let next = model.forward(&[sampled], &mut slot.cache, true)?;
            let nhc = slot.cache.qwen4_last_res_hc.take();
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
            return Ok(false);
        }
        let base_len = slot.cache.len();
        let mut verify_in = Vec::with_capacity(1 + draft.len());
        verify_in.push(sampled);
        verify_in.extend_from_slice(&draft);
        let all_logits = slot.cache.forward_speculative(model, &verify_in)?;
        let batch_hc = slot
            .cache
            .qwen4_last_res_hc
            .take()
            .ok_or_else(|| Error::Internal("Qwen4 MTP verify missing res_hc".into()))?;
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
            let v_tok = sample_one(&row, &act.job.params, &mut act.sampler, g_step, act.job.seed, act.completion_tokens)?;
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
                    return Ok(true);
                }
                slot.mtp_last_hc = Some(batch_hc.try_slice(1, i, i + 1)?);
                act.pending_token = Some(v_tok);
                return Ok(false);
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
        return Ok(false);
    }

    if allow_spec_lookup
        && q4_mtp.is_none()
        && !slot.cache.has_recurrent_state()
        && rem_budget > 1
    {
        slot.cached_tokens.push(sampled);
        let min_ng = if act.pld_miss && model.config.moe.is_some() { 3 } else { 2 };
        let draft = propose_prompt_lookup(
            &slot.cached_tokens,
            stop_ids,
            (rem_budget - 1).min(MAX_DRAFT_TOKENS),
            min_ng,
        );
        slot.cached_tokens.pop();
        if !draft.is_empty() && slot.cache.config().chunk().is_none_or(|c| c > draft.len()) {
            let base_len = slot.cache.len();
            let mut verify_in = Vec::with_capacity(1 + draft.len());
            verify_in.push(sampled);
            verify_in.extend_from_slice(&draft);
            let all_logits = model.forward(&verify_in, &mut slot.cache, false)?;
            {
                let mut roots = slot.cache.arrays();
                roots.push(&all_logits);
                crate::eval(&roots)?;
            }
            slot.cached_tokens.push(sampled);
            for (i, &d_tok) in draft.iter().enumerate() {
                let row = all_logits.try_slice(0, i, i + 1)?;
                let g_step = match (act.grammar_session.as_mut(), vocab_trie) {
                    (Some(gs), Some(tr)) => Some((gs, tr)),
                    _ => None,
                };
                let v_tok = sample_one(
                    &row,
                    &act.job.params,
                    &mut act.sampler,
                    g_step,
                    act.job.seed,
                    act.completion_tokens,
                )?;
                if emit_verified_token(tok, stop_ids, vocab_trie, prompt_len, act, v_tok)? {
                    let keep = base_len + 1 + i;
                    let _ = slot.cache.truncate_stateless(keep);
                    slot.cached_tokens.truncate(keep);
                    return Ok(true);
                }
                if v_tok != d_tok {
                    act.pld_miss = i == 0;
                    let keep = base_len + 1 + i;
                    slot.cache.truncate_stateless(keep)?;
                    slot.cached_tokens.truncate(keep);
                    act.pending_token = Some(v_tok);
                    return Ok(false);
                }
                slot.cached_tokens.push(v_tok);
            }
            act.pld_miss = false;
            act.next_logits = Some(all_logits.try_slice(0, draft.len(), draft.len() + 1)?);
            return Ok(false);
        }
    }

    let next = model.forward(&[sampled], &mut slot.cache, true)?;
    let single_lhc = match (
        q4_mtp,
        slot.mtp_state.as_mut(),
        slot.mtp_last_hc.as_ref(),
        slot.cache.qwen4_last_res_hc.take(),
    ) {
        (Some(mtp), Some(ms), Some(prev), Some(ch_hc))
            if ms.len() + 1 == slot.cached_tokens.len() =>
        {
            Some(mtp.advance_prefill_chunk(model, Some(prev), &ch_hc, &[sampled], ms)?)
        }
        (_, ms_opt, _, _) => {
            if let Some(ms) = ms_opt {
                ms.clear();
            }
            None
        }
    };
    {
        let mut roots = slot.cache.arrays();
        if let Some(ms) = slot.mtp_state.as_ref() {
            roots.extend(ms.arrays());
        }
        if let Some(ref h) = single_lhc {
            roots.push(h);
        }
        roots.push(&next);
        crate::eval(&roots)?;
    }
    slot.mtp_last_hc = single_lhc;
    slot.cached_tokens.push(sampled);
    act.next_logits = Some(next);
    Ok(false)
}

mod cache;
pub(super) use cache::{MAX_DRAFT_TOKENS, RadixPrefixCache, propose_prompt_lookup};
