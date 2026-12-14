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
use crate::grammar::{GrammarSession, MaskStep, VocabByteTrie};
use crate::kvcache::{KvCacheConfig, KvPrefixSnapshot};
use crate::nn::{KvCache, LlamaModel};
use crate::random::{Key, SamplerChainParams, SamplerState, sample_chain};
use crate::tokenizer::Tokenizer;
use crate::{Array, Error, Result};
use std::sync::atomic::Ordering;
use std::sync::mpsc;
use std::time::Instant;

/// Minimum shared-prefix extension (beyond an already-matched anchor) for automatic LCP anchor
/// learning on hybrid/recurrent models without explicit `cache_control` / `cache_prefix_tokens`.
pub(super) const MIN_LEARNED_PREFIX_TOKENS: usize = 16;

#[derive(Clone)]
pub(super) struct PrefixAnchor {
    pub(super) tokens: Vec<u32>,
    pub(super) snap: KvPrefixSnapshot,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum AnchorKind {
    System,
    Shared,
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
    pub(super) prompt_anchor_at: Option<usize>,
    pub(super) next_logits: Option<Array>,
    pub(super) sampler: SamplerState,
    pub(super) completion_tokens: usize,
    pub(super) decoder: TokenStreamDecoder,
    pub(super) emitted_answer: String,
    pub(super) grammar_session: Option<GrammarSession>,
    pub(super) tool_parser: ToolStreamParser,
    pub(super) started_at: Instant,
    pub(super) prefill_done_at: Option<Instant>,
}

pub(super) struct EngineSlot {
    pub(super) id: usize,
    pub(super) cache: KvCache,
    pub(super) cached_tokens: Vec<u32>,
    pub(super) system_anchor: Option<PrefixAnchor>,
    pub(super) shared_anchor: Option<PrefixAnchor>,
    pub(super) prompt_anchor: Option<PrefixAnchor>,
    pub(super) last_used: u64,
    pub(super) active: Option<ActiveJob>,
}

pub(super) fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

pub(super) fn plan_slot_reuse(slot: &EngineSlot, job: &GenerationJob, allow_prefix_reuse: bool) -> ReusePlan {
    if !allow_prefix_reuse || !job.cache_prompt || job.prompt_tokens.len() <= 1 || slot.cached_tokens.is_empty() {
        return ReusePlan::Fresh;
    }
    let max_reuse = job.prompt_tokens.len() - 1;
    if slot.cached_tokens.len() <= max_reuse && job.prompt_tokens.starts_with(&slot.cached_tokens) {
        return ReusePlan::Continue(slot.cached_tokens.len());
    }
    if !slot.cache.has_recurrent_state() {
        let lcp = common_prefix_len(&slot.cached_tokens, &job.prompt_tokens).min(max_reuse);
        return if lcp > 0 { ReusePlan::TruncateStateless(lcp) } else { ReusePlan::Fresh };
    }
    let valid_anchor = |a: &PrefixAnchor| -> Option<usize> {
        let n = a.tokens.len();
        (n > 0
            && n <= max_reuse
            && n <= slot.cache.len()
            && slot.cached_tokens.starts_with(&a.tokens)
            && job.prompt_tokens.starts_with(&a.tokens))
        .then_some(n)
    };
    let best = [
        slot.prompt_anchor.as_ref().and_then(valid_anchor).map(|n| (n, AnchorKind::Prompt)),
        slot.shared_anchor.as_ref().and_then(valid_anchor).map(|n| (n, AnchorKind::Shared)),
        slot.system_anchor.as_ref().and_then(valid_anchor).map(|n| (n, AnchorKind::System)),
    ]
    .into_iter()
    .flatten()
    .max_by_key(|&(n, _)| n);
    match best {
        Some((n, kind)) => ReusePlan::RestoreAnchor(kind, n),
        None => ReusePlan::Fresh,
    }
}

pub(super) fn apply_reuse_plan(
    model: &LlamaModel,
    kv_cfg: KvCacheConfig,
    slot: &mut EngineSlot,
    plan: ReusePlan,
) -> Result<usize> {
    let reused = match plan {
        ReusePlan::Continue(n) => n,
        ReusePlan::TruncateStateless(n) => {
            if slot.cache.truncate_stateless(n).is_ok() {
                slot.cached_tokens.truncate(n);
                n
            } else {
                slot.cache = model.new_cache_with(kv_cfg)?;
                slot.cached_tokens.clear();
                0
            }
        }
        ReusePlan::RestoreAnchor(kind, n) => {
            let snap = match kind {
                AnchorKind::System => slot.system_anchor.as_ref().map(|a| a.snap.clone()),
                AnchorKind::Shared => slot.shared_anchor.as_ref().map(|a| a.snap.clone()),
                AnchorKind::Prompt => slot.prompt_anchor.as_ref().map(|a| a.snap.clone()),
            };
            if let Some(sn) = snap
                && slot.cache.restore_prefix(&sn).is_ok()
            {
                slot.cached_tokens.truncate(n);
                n
            } else {
                slot.cache = model.new_cache_with(kv_cfg)?;
                slot.cached_tokens.clear();
                0
            }
        }
        ReusePlan::Fresh => {
            if !slot.cached_tokens.is_empty() || !slot.cache.is_empty() {
                slot.cache = model.new_cache_with(kv_cfg)?;
                slot.cached_tokens.clear();
            }
            0
        }
    };
    if slot
        .system_anchor
        .as_ref()
        .is_some_and(|a| a.tokens.len() > reused || !slot.cached_tokens.starts_with(&a.tokens))
    {
        slot.system_anchor = None;
    }
    if slot
        .shared_anchor
        .as_ref()
        .is_some_and(|a| a.tokens.len() > reused || !slot.cached_tokens.starts_with(&a.tokens))
    {
        slot.shared_anchor = None;
    }
    if slot
        .prompt_anchor
        .as_ref()
        .is_some_and(|a| a.tokens.len() > reused || !slot.cached_tokens.starts_with(&a.tokens))
    {
        slot.prompt_anchor = None;
    }
    Ok(reused)
}

pub(super) fn select_idle_slot(slots: &[EngineSlot], job: &GenerationJob, allow_prefix_reuse: bool) -> Option<usize> {
    if allow_prefix_reuse && job.cache_prompt && job.prompt_tokens.len() > 1 {
        let max_reuse = job.prompt_tokens.len() - 1;
        let best_prefix = slots
            .iter()
            .enumerate()
            .filter(|(_, s)| s.active.is_none())
            .filter_map(|(i, s)| {
                let n = plan_slot_reuse(s, job, true).tokens();
                let lcp = common_prefix_len(&s.cached_tokens, &job.prompt_tokens).min(max_reuse);
                let tier = if n > 0 {
                    (2u8, n)
                } else if lcp >= MIN_LEARNED_PREFIX_TOKENS {
                    (1u8, lcp)
                } else {
                    return None;
                };
                Some((i, tier, lcp, s.last_used))
            })
            .max_by_key(|&(_, tier, lcp, lu)| (tier, lcp, lu))
            .map(|(i, _, _, _)| i);
        if best_prefix.is_some() {
            return best_prefix;
        }
    }
    slots
        .iter()
        .enumerate()
        .filter(|(_, s)| s.active.is_none())
        .min_by_key(|(_, s)| (!s.cached_tokens.is_empty(), s.last_used))
        .map(|(i, _)| i)
}

fn next_prefill_end(
    pos: usize,
    chunk: usize,
    prompt_len: usize,
    a1: Option<usize>,
    a2: Option<usize>,
    a3: Option<usize>,
) -> usize {
    let mut end = (pos + chunk).min(prompt_len);
    for b in [a1, a2, a3].into_iter().flatten() {
        if b > pos && b < end {
            end = b;
        }
    }
    end
}

fn sample_one(
    logits: &Array,
    params: &SamplerChainParams,
    sampler: &mut SamplerState,
    grammar: Option<(&mut GrammarSession, &VocabByteTrie)>,
    seed: u64,
    step: usize,
) -> Result<u32> {
    let s32 = u32::try_from(step).map_err(|_| Error::Unsupported("more than 2^32 sampled tokens".into()))?;
    if let Some((gs, trie)) = grammar {
        match gs.mask_logits(logits, trie)? {
            Some(MaskStep::Forced(only_tok)) => {
                if params.mirostat == 2 {
                    // Surprise of probability-1 token is `-log2(1) = 0`: `mu -= eta * (0 - tau)`.
                    sampler.mirostat_mu = reference::ops::add(
                        sampler.mirostat_mu,
                        reference::ops::mul(params.mirostat_eta, params.mirostat_tau),
                    );
                }
                return Ok(only_tok);
            }
            Some(MaskStep::Masked(masked)) => {
                crate::eval(&[&masked])?;
                return sample_chain(&masked, params, sampler, Key::new(seed).fold_in(s32));
            }
            None => {}
        }
    }
    sample_chain(logits, params, sampler, Key::new(seed).fold_in(s32))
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
fn emit_verified_token(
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
    radix: &mut RadixPrefixCache,
    clock: u64,
    slot: &mut EngineSlot,
    act: &mut ActiveJob,
) -> Result<bool> {
    let prompt_len = act.job.prompt_tokens.len();
    if act.prefill_pos < prompt_len {
        let end = next_prefill_end(
            act.prefill_pos,
            prefill_chunk,
            prompt_len,
            act.sys_anchor_at,
            act.shared_anchor_at,
            act.prompt_anchor_at,
        );
        let chunk = &act.job.prompt_tokens[act.prefill_pos..end];
        let logits = model.forward(chunk, &mut slot.cache, true)?;
        {
            let mut roots = slot.cache.arrays();
            if end == prompt_len && act.job.max_new > 0 {
                roots.push(&logits);
            }
            crate::eval(&roots)?;
        }
        slot.cached_tokens.extend_from_slice(chunk);
        act.prefill_pos = end;
        if act.sys_anchor_at == Some(end) {
            slot.system_anchor = Some(PrefixAnchor {
                tokens: slot.cached_tokens.clone(),
                snap: slot.cache.snapshot_prefix()?,
            });
            if allow_prefix_reuse && act.job.cache_prompt
                && let Ok(shared) = slot.cache.export_shared_prefix()
            {
                radix.insert(slot.cached_tokens.clone(), shared, clock);
            }
        }
        if act.shared_anchor_at == Some(end) {
            slot.shared_anchor = Some(PrefixAnchor {
                tokens: slot.cached_tokens.clone(),
                snap: slot.cache.snapshot_prefix()?,
            });
            if allow_prefix_reuse && act.job.cache_prompt
                && let Ok(shared) = slot.cache.export_shared_prefix()
            {
                radix.insert(slot.cached_tokens.clone(), shared, clock);
            }
        }
        if act.prompt_anchor_at == Some(end) {
            slot.prompt_anchor = Some(PrefixAnchor {
                tokens: slot.cached_tokens.clone(),
                snap: slot.cache.snapshot_prefix()?,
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
    let sampled = sample_one(&logits, &act.job.params, &mut act.sampler, g_arg, act.job.seed, step_idx)?;
    if emit_verified_token(tok, stop_ids, vocab_trie, prompt_len, act, sampled)? {
        return Ok(true);
    }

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
                if emit_verified_token(tok, stop_ids, vocab_trie, prompt_len, act, ftok)? {
                    return Ok(true);
                }
                batch_in.push(ftok);
            }
            let next = model.forward(&batch_in, &mut slot.cache, true)?;
            {
                let mut roots = slot.cache.arrays();
                roots.push(&next);
                crate::eval(&roots)?;
            }
            slot.cached_tokens.extend_from_slice(&batch_in);
            act.next_logits = Some(next);
            return Ok(false);
        }
    }

    let draft = if allow_spec_lookup && rem_budget > 1 {
        slot.cached_tokens.push(sampled);
        let d = propose_prompt_lookup(&slot.cached_tokens, stop_ids, (rem_budget - 1).min(MAX_DRAFT_TOKENS));
        slot.cached_tokens.pop();
        d
    } else {
        Vec::new()
    };

    if draft.is_empty() {
        let next = model.forward(&[sampled], &mut slot.cache, true)?;
        {
            let mut roots = slot.cache.arrays();
            roots.push(&next);
            crate::eval(&roots)?;
        }
        slot.cached_tokens.push(sampled);
        act.next_logits = Some(next);
        return Ok(false);
    }

    if !slot.cache.has_recurrent_state() && slot.cache.config().chunk().is_none_or(|c| c > draft.len()) {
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
            let v_tok = sample_one(&row, &act.job.params, &mut act.sampler, g_step, act.job.seed, act.completion_tokens)?;
            if emit_verified_token(tok, stop_ids, vocab_trie, prompt_len, act, v_tok)? {
                let keep = base_len + 1 + i;
                let _ = slot.cache.truncate_stateless(keep);
                slot.cached_tokens.truncate(keep);
                return Ok(true);
            }
            if v_tok != d_tok {
                let keep = base_len + 1 + i;
                slot.cache.truncate_stateless(keep)?;
                slot.cached_tokens.truncate(keep);
                let next = model.forward(&[v_tok], &mut slot.cache, true)?;
                {
                    let mut roots = slot.cache.arrays();
                    roots.push(&next);
                    crate::eval(&roots)?;
                }
                slot.cached_tokens.push(v_tok);
                act.next_logits = Some(next);
                return Ok(false);
            }
            slot.cached_tokens.push(v_tok);
        }
        let last_row = all_logits.try_slice(0, draft.len(), draft.len() + 1)?.try_contiguous()?;
        crate::eval(&[&last_row])?;
        act.next_logits = Some(last_row);
        return Ok(false);
    }

    let next = model.forward(&[sampled], &mut slot.cache, true)?;
    {
        let mut roots = slot.cache.arrays();
        roots.push(&next);
        crate::eval(&roots)?;
    }
    slot.cached_tokens.push(sampled);
    act.next_logits = Some(next);
    Ok(false)
}

mod cache;
pub(super) use cache::{MAX_DRAFT_TOKENS, RadixPrefixCache, propose_prompt_lookup};
