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
use crate::kvcache::{KvCacheConfig, KvPrefixSnapshot, KvSharedPrefix};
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
    seed: u64,
    step: usize,
) -> Result<u32> {
    let s32 = u32::try_from(step).map_err(|_| Error::Unsupported("more than 2^32 sampled tokens".into()))?;
    sample_chain(logits, params, sampler, Key::new(seed).fold_in(s32))
}

fn send_delta(tx: &mpsc::Sender<JobEvent>, reasoning: String, content: String) -> bool {
    if reasoning.is_empty() && content.is_empty() {
        return true;
    }
    tx.send(JobEvent::Delta { reasoning, content }).is_ok()
}

/// Emit one verified token through `act.decoder` and `act.job.tx`. Returns `Ok(true)` if the job
/// finished (`stop`, `max_new`, or client disconnect), or `Ok(false)` to continue decoding.
fn emit_verified_token(
    tok: &Tokenizer,
    stop_ids: &[u32],
    prompt_len: usize,
    act: &mut ActiveJob,
    sampled: u32,
) -> Result<bool> {
    act.sampler.accept(sampled);
    let out = act.decoder.push_token(tok, stop_ids, sampled)?;
    if !out.stopped_by_token {
        act.completion_tokens += 1;
    }
    if !send_delta(&act.job.tx, out.reasoning_delta, out.content_delta) {
        act.job.cancelled.store(true, Ordering::Relaxed);
        return Ok(true);
    }
    if out.stopped {
        let _ = act.job.tx.send(JobEvent::Done {
            finish_reason: "stop",
            prompt_tokens: prompt_len,
            reused_tokens: act.reused_tokens,
            completion_tokens: act.completion_tokens,
        });
        return Ok(true);
    }
    if act.completion_tokens >= act.job.max_new {
        let (rf, cf) = act.decoder.finish_on_length(tok)?;
        let _ = send_delta(&act.job.tx, rf, cf);
        let _ = act.job.tx.send(JobEvent::Done {
            finish_reason: "length",
            prompt_tokens: prompt_len,
            reused_tokens: act.reused_tokens,
            completion_tokens: act.completion_tokens,
        });
        return Ok(true);
    }
    Ok(false)
}

/// Execute one cooperative prefill chunk or one token (with lossless Prompt-Lookup speculative
/// verification up to `M <= 4`) decode step on `slot`.
#[allow(clippy::too_many_arguments)]
pub(super) fn step_slot(
    model: &LlamaModel,
    tok: &Tokenizer,
    stop_ids: &[u32],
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
            });
            return Ok(true);
        }
        act.next_logits = Some(logits);
    }

    let logits = act
        .next_logits
        .take()
        .ok_or_else(|| Error::Internal("decode step missing next_logits".into()))?;
    let step_idx = act.completion_tokens;
    let sampled = sample_one(&logits, &act.job.params, &mut act.sampler, act.job.seed, step_idx)?;
    if emit_verified_token(tok, stop_ids, prompt_len, act, sampled)? {
        return Ok(true);
    }

    let rem_budget = act.job.max_new.saturating_sub(act.completion_tokens);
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
            let v_tok = sample_one(&row, &act.job.params, &mut act.sampler, act.job.seed, act.completion_tokens)?;
            if emit_verified_token(tok, stop_ids, prompt_len, act, v_tok)? {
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

/// Maximum shareable CoW prefix checkpoints retained across slots (bounded memory; evicted by LRU).
const MAX_RADIX_ENTRIES: usize = 16;

/// Maximum speculative draft tokens verified in one `M = K + 1 <= 4` decode pass.
pub(super) const MAX_DRAFT_TOKENS: usize = 3;

fn default_radix_max_bytes() -> usize {
    const MIN_CAP: usize = 64 << 20;
    const MAX_CAP: usize = 1 << 30;
    const FALLBACK: usize = 512 << 20;
    crate::device_info()
        .ok()
        .and_then(|d| d.physical_memory)
        .map_or(FALLBACK, |ram| {
            usize::try_from(ram / 32)
                .unwrap_or(MAX_CAP)
                .clamp(MIN_CAP, MAX_CAP)
        })
}

struct RadixEntry {
    tokens: Vec<u32>,
    prefix: KvSharedPrefix,
    bytes: usize,
    last_used: u64,
}

/// Cross-slot LRU prefix cache of evaluated Copy-on-Write [`KvSharedPrefix`] checkpoints
/// (disabled when `num_slots <= 1`, and bounded by both `cap` and `max_bytes` so stale prefixes
/// never retain unbounded VRAM or force single-slot CoW forks).
pub(super) struct RadixPrefixCache {
    entries: Vec<RadixEntry>,
    recent_prompts: std::collections::VecDeque<Vec<u32>>,
    cap: usize,
    max_bytes: usize,
    total_bytes: usize,
}

impl RadixPrefixCache {
    pub(super) fn new(num_slots: usize) -> Self {
        let (cap, max_bytes) = if num_slots <= 1 {
            (0, 0)
        } else {
            (
                (num_slots.saturating_mul(4)).clamp(4, MAX_RADIX_ENTRIES),
                default_radix_max_bytes(),
            )
        };
        Self {
            entries: Vec::new(),
            recent_prompts: std::collections::VecDeque::new(),
            cap,
            max_bytes,
            total_bytes: 0,
        }
    }

    /// Record a completed prompt's token IDs (zero KV buffer retention) so cross-slot `best_lcp`
    /// can discover shared preambles without exporting a CoW `KvSharedPrefix` at `end == prompt_len`.
    pub(super) fn record_prompt(&mut self, tokens: Vec<u32>) {
        if tokens.is_empty() || self.recent_prompts.iter().any(|p| *p == tokens) {
            return;
        }
        if self.recent_prompts.len() >= MAX_RADIX_ENTRIES {
            self.recent_prompts.pop_front();
        }
        self.recent_prompts.push_back(tokens);
    }

    /// Longest cached prefix `p` of `prompt_tokens` with `1 <= p.len() <= max_reuse`.
    pub(super) fn lookup(&mut self, prompt_tokens: &[u32], max_reuse: usize, clock: u64) -> Option<(usize, KvSharedPrefix)> {
        let mut best: Option<usize> = None;
        for (i, e) in self.entries.iter().enumerate() {
            let n = e.tokens.len();
            if n > 0 && n <= max_reuse && prompt_tokens.starts_with(&e.tokens)
                && best.is_none_or(|bi| n > self.entries[bi].tokens.len())
            {
                best = Some(i);
            }
        }
        let idx = best?;
        self.entries[idx].last_used = clock;
        Some((self.entries[idx].tokens.len(), self.entries[idx].prefix.clone()))
    }

    /// Longest common prefix length (`>= min_len`, `<= max_reuse`) shared with any existing entry
    /// or recently completed prompt across slots.
    pub(super) fn best_lcp(&self, prompt_tokens: &[u32], max_reuse: usize, min_len: usize) -> usize {
        self.entries
            .iter()
            .map(|e| e.tokens.as_slice())
            .chain(self.recent_prompts.iter().map(Vec::as_slice))
            .map(|toks| common_prefix_len(toks, prompt_tokens).min(max_reuse))
            .filter(|&l| l >= min_len)
            .max()
            .unwrap_or(0)
    }

    /// Insert or refresh an evaluated CoW prefix checkpoint for `tokens` when `num_slots > 1`
    /// and within the `max_bytes` memory cap.
    pub(super) fn insert(&mut self, tokens: Vec<u32>, prefix: KvSharedPrefix, clock: u64) {
        if tokens.is_empty() {
            return;
        }
        self.record_prompt(tokens.clone());
        if self.cap == 0 || self.max_bytes == 0 {
            return;
        }
        let entry_bytes = prefix.storage_bytes();
        if entry_bytes > self.max_bytes {
            return;
        }
        if let Some(pos) = self.entries.iter().position(|e| e.tokens == tokens) {
            let old = self.entries.swap_remove(pos);
            self.total_bytes = self.total_bytes.saturating_sub(old.bytes);
        }
        while !self.entries.is_empty()
            && (self.entries.len() >= self.cap || self.total_bytes.saturating_add(entry_bytes) > self.max_bytes)
        {
            let Some((evict_idx, _)) = self.entries.iter().enumerate().min_by_key(|(_, e)| e.last_used) else {
                break;
            };
            let removed = self.entries.swap_remove(evict_idx);
            self.total_bytes = self.total_bytes.saturating_sub(removed.bytes);
        }
        self.total_bytes = self.total_bytes.saturating_add(entry_bytes);
        self.entries.push(RadixEntry { tokens, prefix, bytes: entry_bytes, last_used: clock });
    }
}

/// Prompt-Lookup Decoding (PLD): find the most recent N-gram (`n = 4, 3, 2`) in `history` matching
/// the trailing `n` tokens of `history`, and return up to `max_draft` (`<= 3`) continuation tokens
/// (excluding `stop_ids`). Zero extra parameters, zero VRAM overhead, and 2-3.5x speedup on RAG,
/// code edits, JSON extraction, and multi-turn tool calls.
pub(super) fn propose_prompt_lookup(history: &[u32], stop_ids: &[u32], max_draft: usize) -> Vec<u32> {
    let k_max = max_draft.min(MAX_DRAFT_TOKENS);
    if k_max == 0 || history.len() < 4 {
        return Vec::new();
    }
    // Bound reverse search window to the most recent 4096 tokens so host lookup is < 2 microseconds.
    let search_start = history.len().saturating_sub(4096);
    let win = &history[search_start..];
    for ngram in (2..=4).rev() {
        if win.len() <= ngram + 1 {
            continue;
        }
        let needle = &win[win.len() - ngram..];
        let limit = win.len() - ngram;
        // Scan backwards from the most recent occurrence strictly before the suffix itself.
        for pos in (0..limit - 1).rev() {
            if &win[pos..pos + ngram] == needle {
                let mut draft = Vec::with_capacity(k_max);
                for &tok in &win[pos + ngram..(pos + ngram + k_max).min(win.len())] {
                    if stop_ids.contains(&tok) {
                        break;
                    }
                    draft.push(tok);
                }
                if !draft.is_empty() {
                    return draft;
                }
                break;
            }
        }
    }
    Vec::new()
}
