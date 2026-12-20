//! Generic speculative decoding for `rustmlx serve`: an external draft model (`--draft-model`)
//! or n-gram prompt lookup (`--spec-ngram`), in both the single-slot and batched decode paths.
//!
//! Exactness: drafts are only *guesses*. Every drafted position is verified by sampling the
//! target's logits row through the request's full sampler chain (penalties, DRY, top-k/p, min-p,
//! typical, XTC, Mirostat, grammar mask, ...) with the same per-step Philox key
//! (`Key::new(seed).fold_in(step)`) and the same [`crate::random::SamplerState`] that plain decoding
//! would use, and a draft token is kept only if it equals that sample. This is Leviathan/Chen
//! rejection sampling with a point-mass draft `q = δ_d`: `P(accept d) = p(d) = min(1, p(d)/q(d))`,
//! and on rejection the emitted token is distributed as `p` restricted to `x != d`, which is
//! exactly the residual `norm(max(0, p - q))`. So the output distribution equals the target's
//! under the full chain, and given a seed the emitted tokens are identical to non-speculative
//! decoding (greedy included). Coupled stochastic drafting only changes *which* guess is made.

mod draft;

use super::radix::{ActiveJob, EngineSlot, emit_verified_token, sample_one};
use crate::grammar::VocabByteTrie;
use crate::kvcache::KvCacheConfig;
use crate::nn::{KvCache, LlamaModel};
use crate::tokenizer::Tokenizer;
use crate::{Error, Result};
use std::sync::atomic::{AtomicU64, Ordering};

use draft::{DraftLane, propose_draft_model};

static BATCHED_DRAFT_FAULT: AtomicU64 = AtomicU64::new(0);

/// While the returned guard lives, every batched (more than one lane) draft-model step fails after
/// its forward, as an out-of-memory or kernel error would; single-lane draft steps are untouched.
/// A process-wide fault knob for tests of the batched-failure fallback; guards nest.
#[doc(hidden)]
#[must_use = "the fault is off once the guard drops"]
pub fn fail_batched_draft_steps_for_tests() -> BatchedDraftFault {
    BATCHED_DRAFT_FAULT.fetch_add(1, Ordering::Relaxed);
    BatchedDraftFault(())
}

/// Guard of [`fail_batched_draft_steps_for_tests`].
#[doc(hidden)]
#[must_use = "the fault is off once the guard drops"]
pub struct BatchedDraftFault(());

impl Drop for BatchedDraftFault {
    fn drop(&mut self) {
        BATCHED_DRAFT_FAULT.fetch_sub(1, Ordering::Relaxed);
    }
}

fn batched_draft_fault() -> bool {
    BATCHED_DRAFT_FAULT.load(Ordering::Relaxed) > 0
}

static LONE_DRAFT_FAULTS: AtomicU64 = AtomicU64::new(0);
static PICK_FAULT_TOKEN: AtomicU64 = AtomicU64::new(u64::MAX);

/// Make the next `n` single-lane draft forwards fail (process-wide fault knob for tests).
#[doc(hidden)]
pub fn fail_next_lone_draft_steps_for_tests(n: u64) {
    LONE_DRAFT_FAULTS.store(n, Ordering::Relaxed);
}

/// Make choosing a draft token fail for every lane whose un-fed tip is `token`, until `None`
/// (process-wide fault knob for tests).
#[doc(hidden)]
pub fn fail_draft_picks_after_token_for_tests(token: Option<u32>) {
    PICK_FAULT_TOKEN.store(token.map_or(u64::MAX, u64::from), Ordering::Relaxed);
}

static DRAFT_CACHE_FAULTS: AtomicU64 = AtomicU64::new(0);

/// Make the next `n` draft-cache rebuilds fail, leaving the stale cache poisoned as a failed
/// rollback would (process-wide fault knob for tests). Any rebuild consumes one: a half-fed cache
/// after a failed step and the reset of a request disabled by its second strike alike. The knob is
/// cleared when the returned guard drops.
#[doc(hidden)]
#[must_use = "the fault is cleared once the guard drops"]
pub fn fail_next_draft_cache_resets_for_tests(n: u64) -> DraftCacheFault {
    DRAFT_CACHE_FAULTS.store(n, Ordering::Relaxed);
    DraftCacheFault(())
}

/// Guard of [`fail_next_draft_cache_resets_for_tests`].
#[doc(hidden)]
#[must_use = "the fault is cleared once the guard drops"]
pub struct DraftCacheFault(());

impl Drop for DraftCacheFault {
    fn drop(&mut self) {
        DRAFT_CACHE_FAULTS.store(0, Ordering::Relaxed);
    }
}

/// Decrement `counter` unless it is zero; `true` when it was decremented. (A compare-exchange loop: `try_update`
/// needs Rust 1.95, and Rust 1.100's lint reports `fetch_update` as renamed to `try_update`, so neither is used.)
fn take_one(counter: &AtomicU64) -> bool {
    let mut cur = counter.load(Ordering::Relaxed);
    while cur > 0 {
        match counter.compare_exchange_weak(cur, cur - 1, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return true,
            Err(now) => cur = now,
        }
    }
    false
}

fn draft_cache_fault() -> bool {
    take_one(&DRAFT_CACHE_FAULTS)
}

fn lone_draft_fault() -> bool {
    take_one(&LONE_DRAFT_FAULTS)
}

fn pick_draft_fault(tip: u32) -> bool {
    PICK_FAULT_TOKEN.load(Ordering::Relaxed) == u64::from(tip)
}

/// Batched draft steps drafted one lane at a time after a batched draft forward fails; doubled per
/// repeated failure (no successful batched step between) up to the cap.
const SOLO_DRAFT_STEPS: u64 = 8;
const SOLO_DRAFT_STEPS_MAX: u64 = 1024;

/// Upper bound for `--draft-max` / `--spec-ngram-draft-max` (verify pass of `M = K + 1` rows).
pub const MAX_SERVE_DRAFT: usize = 16;

/// Largest tolerated `|vocab_target - vocab_draft|` (padding rows past the shared tokenizer).
pub const MAX_DRAFT_VOCAB_DIFF: usize = 128;

/// Speculative decoding knobs (`--draft-max`, `--draft-min`, `--draft-p-min`, `--spec-ngram*`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpecConfig {
    /// Max draft tokens per verify step for the draft model (`--draft-max`, default `4`).
    pub draft_max: usize,
    /// Drop drafts shorter than this (`--draft-min`, default `0`).
    pub draft_min: usize,
    /// Stop drafting once the draft model's top-token probability is below this (`--draft-p-min`,
    /// default `0.75`; `0` disables).
    pub draft_p_min: f32,
    /// N-gram prompt lookup: `None` = single-slot decode path only (default), `Some(true)` = also
    /// in the batched decode path (`--spec-ngram`), `Some(false)` = off (`--no-spec-ngram`).
    pub ngram: Option<bool>,
    /// Shortest n-gram suffix matched (`--spec-ngram-n-min`, default `2`).
    pub ngram_n_min: usize,
    /// Longest n-gram suffix matched (`--spec-ngram-n-max`, default `4`).
    pub ngram_n_max: usize,
    /// Max continuation tokens proposed per lookup (`--spec-ngram-draft-max`, default `3`).
    pub ngram_draft_max: usize,
}

impl Default for SpecConfig {
    fn default() -> Self {
        SpecConfig {
            draft_max: 4,
            draft_min: 0,
            draft_p_min: 0.75,
            ngram: None,
            ngram_n_min: 2,
            ngram_n_max: 4,
            ngram_draft_max: 3,
        }
    }
}

impl SpecConfig {
    pub fn validate(&self) -> Result<()> {
        let bad = |m: String| Err(Error::InvalidArgument(m));
        if !(1..=MAX_SERVE_DRAFT).contains(&self.draft_max) {
            return bad(format!("--draft-max must be in 1..={MAX_SERVE_DRAFT}"));
        }
        if self.draft_min > self.draft_max {
            return bad("--draft-min must be <= --draft-max".into());
        }
        if !(0.0..=1.0).contains(&self.draft_p_min) {
            return bad("--draft-p-min must be in [0, 1]".into());
        }
        if self.ngram_n_min == 0 || self.ngram_n_min > self.ngram_n_max || self.ngram_n_max > 64 {
            return bad("--spec-ngram-n-min/--spec-ngram-n-max need 1 <= n-min <= n-max <= 64".into());
        }
        if !(1..=MAX_SERVE_DRAFT).contains(&self.ngram_draft_max) {
            return bad(format!("--spec-ngram-draft-max must be in 1..={MAX_SERVE_DRAFT}"));
        }
        Ok(())
    }
}

/// Where a speculative draft came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SpecSource {
    DraftModel,
    Ngram,
}

/// Cumulative draft/accept counts for one draft source.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SpecSourceStats {
    /// Verify steps that carried at least one draft token.
    pub steps: u64,
    /// Draft tokens proposed (and verified).
    pub drafted: u64,
    /// Draft tokens accepted by the target.
    pub accepted: u64,
}

impl SpecSourceStats {
    fn add(&mut self, drafted: usize, accepted: usize) {
        self.steps += 1;
        self.drafted += drafted as u64;
        self.accepted += accepted as u64;
    }

    pub fn accept_rate(&self) -> Option<f64> {
        (self.drafted > 0).then(|| self.accepted as f64 / self.drafted as f64)
    }

    fn suffix(&self, name: &str) -> String {
        if self.drafted == 0 {
            return String::new();
        }
        let pct = 100.0 * self.accept_rate().unwrap_or(0.0);
        format!(", {name}={}/{} ({pct:.1}%, steps={})", self.accepted, self.drafted, self.steps)
    }
}

/// Server-wide speculative decoding counters (snapshot via [`SpecCounters::snapshot`], exposed on
/// [`super::engine::SharedScheduler::spec_counters`] for `/metrics`).
#[derive(Debug, Default)]
pub struct SpecCounters {
    draft: [AtomicU64; 3],
    ngram: [AtomicU64; 3],
    draft_failures: AtomicU64,
    draft_batch_failures: AtomicU64,
    draft_batched_calls: AtomicU64,
    draft_fed: AtomicU64,
    draft_catchup: AtomicU64,
    /// Batched draft steps left in which every lane drafts alone, and the next window's length
    /// (not counters: the fallback state).
    solo_steps: AtomicU64,
    solo_backoff: AtomicU64,
}

/// Point-in-time copy of [`SpecCounters`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SpecCountersSnapshot {
    pub draft_model: SpecSourceStats,
    pub ngram: SpecSourceStats,
    /// Requests whose draft-model drafting failed (they then decode without drafts).
    pub draft_failures: u64,
    /// Batched draft forwards that failed (the lanes then draft one at a time for a few steps).
    pub draft_batch_failures: u64,
    /// Draft calls that drafted several lanes in one batched forward.
    pub draft_batched_calls: u64,
    /// Tokens fed through the draft model (catch-up plus draft steps).
    pub draft_tokens_fed: u64,
    /// Of those, tokens re-fed by history catch-up (prompts, and re-prefills after a reset).
    pub draft_catchup_tokens: u64,
}

impl SpecCounters {
    fn record(&self, src: SpecSource, drafted: usize, accepted: usize) {
        let c = match src {
            SpecSource::DraftModel => &self.draft,
            SpecSource::Ngram => &self.ngram,
        };
        c[0].fetch_add(1, Ordering::Relaxed);
        c[1].fetch_add(drafted as u64, Ordering::Relaxed);
        c[2].fetch_add(accepted as u64, Ordering::Relaxed);
    }

    pub fn snapshot(&self) -> SpecCountersSnapshot {
        let load = |c: &[AtomicU64; 3]| SpecSourceStats {
            steps: c[0].load(Ordering::Relaxed),
            drafted: c[1].load(Ordering::Relaxed),
            accepted: c[2].load(Ordering::Relaxed),
        };
        SpecCountersSnapshot {
            draft_model: load(&self.draft),
            ngram: load(&self.ngram),
            draft_failures: self.draft_failures.load(Ordering::Relaxed),
            draft_batch_failures: self.draft_batch_failures.load(Ordering::Relaxed),
            draft_batched_calls: self.draft_batched_calls.load(Ordering::Relaxed),
            draft_tokens_fed: self.draft_fed.load(Ordering::Relaxed),
            draft_catchup_tokens: self.draft_catchup.load(Ordering::Relaxed),
        }
    }

    fn record_draft_failure(&self) {
        self.draft_failures.fetch_add(1, Ordering::Relaxed);
    }

    fn record_draft_batch_failure(&self) {
        self.draft_batch_failures.fetch_add(1, Ordering::Relaxed);
        // repeated batch-only failures back off exponentially (8, 16, ... 1024 solo steps)
        let w = self.solo_backoff.load(Ordering::Relaxed).max(SOLO_DRAFT_STEPS);
        self.solo_steps.store(w, Ordering::Relaxed);
        self.solo_backoff.store((2 * w).min(SOLO_DRAFT_STEPS_MAX), Ordering::Relaxed);
    }

    fn record_draft_batched_call(&self) {
        self.draft_batched_calls.fetch_add(1, Ordering::Relaxed);
        self.solo_backoff.store(SOLO_DRAFT_STEPS, Ordering::Relaxed);
    }

    fn record_draft_catchup(&self, tokens: usize) {
        self.draft_catchup.fetch_add(tokens as u64, Ordering::Relaxed);
        self.record_draft_fed(tokens);
    }

    /// Consume one step of the solo window; `false` when it is closed.
    fn take_solo_step(&self) -> bool {
        take_one(&self.solo_steps)
    }

    fn close_solo_window(&self) {
        self.solo_steps.store(0, Ordering::Relaxed);
    }

    fn record_draft_fed(&self, tokens: usize) {
        self.draft_fed.fetch_add(tokens as u64, Ordering::Relaxed);
    }
}

/// Per-request speculative stats (appended to the `done` log line as `draft=` / `ngram=`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct SpecRequestStats {
    pub(super) draft: SpecSourceStats,
    pub(super) ngram: SpecSourceStats,
}

impl SpecRequestStats {
    pub(super) fn log_suffix(&self) -> String {
        format!("{}{}", self.draft.suffix("draft"), self.ngram.suffix("ngram"))
    }
}

/// Per-slot draft-model KV cache plus the exact token history it holds (`tokens.len() == cache.len()`).
///
/// Re-synced lazily against the target slot's `cached_tokens` before every draft (longest common
/// prefix kept, the rest truncated and re-fed), so target prefix-cache reuse, radix imports, slot
/// reassignment and rejected drafts can never leave the draft KV inconsistent.
pub(super) struct SlotDraftState {
    pub(super) cache: KvCache,
    pub(super) tokens: Vec<u32>,
    kv_cfg: KvCacheConfig,
    /// The request whose last draft attempt failed on its own (a second failure in a row disables it).
    pub(super) strike: Option<u64>,
    /// The request whose drafting failed: no more draft-model speculation for it (a retry would
    /// re-prefill the whole history on the draft each token and fail again).
    pub(super) failed_req: Option<u64>,
}

impl SlotDraftState {
    pub(super) fn new(draft: &LlamaModel, kv_cfg: KvCacheConfig) -> Result<Self> {
        Ok(SlotDraftState { cache: draft.new_cache_with(kv_cfg)?, tokens: Vec::new(), kv_cfg, strike: None, failed_req: None })
    }

    /// Drop everything so the next sync re-feeds `req`'s history from scratch. When no fresh cache
    /// can be built, the stale one is emptied without evaluating it (poisoning cleared, so later
    /// requests on the slot draft again) and `req` stops drafting. Returns `false` only when this
    /// call newly stopped `req` (the caller counts and logs it once).
    pub(super) fn reset(&mut self, draft: &LlamaModel, req: u64) -> bool {
        self.tokens.clear();
        let fault = draft_cache_fault();
        let fresh = if fault { None } else { draft.new_cache_with(self.kv_cfg).ok() };
        if let Some(c) = fresh {
            self.cache = c;
            return true;
        }
        if fault {
            // the knob's stale cache is also one a failed rollback poisoned
            self.cache.poisoned = true;
        }
        // A draft cache is attention-only, so emptying cannot fail in practice; if it did, the
        // cache stays out of step with `tokens` and the sync invariant check refuses the lane
        // (this request no longer drafts; the slot's next request retries the rebuild).
        let newly = self.failed_req != Some(req);
        if let Err(e) = self.cache.forget_stateless()
            && newly
        {
            eprintln!("speculative draft cache could not be emptied either: {e}");
        }
        self.failed_req = Some(req);
        !newly
    }
}

/// Startup-resolved speculative decoding context shared by every decode path.
pub(super) struct SpecCtx<'a> {
    pub(super) draft: Option<&'a LlamaModel>,
    pub(super) cfg: SpecConfig,
    pub(super) counters: &'a SpecCounters,
    pub(super) target_vocab: usize,
    /// The vocabulary id an image row stands for in the draft model's context (the target's image
    /// placeholder when the draft's vocabulary has it, else `None` = id 0; `media::draft_placeholder`):
    /// the draft has no projector, so it sees that token where the target sees an image.
    pub(super) media_placeholder: Option<u32>,
}

impl SpecCtx<'_> {
    /// N-gram lookup enabled in the single-slot path (default on unless a draft model is used).
    pub(super) fn ngram_single(&self) -> bool {
        self.draft.is_none() && self.cfg.ngram != Some(false)
    }

    /// Generic (non-MTP) speculation enabled in the batched decode path.
    pub(super) fn batched_enabled(&self) -> bool {
        self.draft.is_some() || self.cfg.ngram == Some(true)
    }

    pub(super) fn batch_source(&self) -> SpecSource {
        if self.draft.is_some() { SpecSource::DraftModel } else { SpecSource::Ngram }
    }

    /// Record one verify step in the request stats and the server-wide counters.
    pub(super) fn record(&self, act: &mut ActiveJob, src: SpecSource, drafted: usize, accepted: usize) {
        if drafted == 0 {
            return;
        }
        match src {
            SpecSource::DraftModel => act.spec_stats.draft.add(drafted, accepted),
            SpecSource::Ngram => act.spec_stats.ngram.add(drafted, accepted),
        }
        self.counters.record(src, drafted, accepted);
    }

    /// Max draft length for `slot` given the remaining budget, its cache chunk and the source.
    pub(super) fn k_max(&self, slot: &EngineSlot, act: &ActiveJob, src: SpecSource) -> usize {
        let rem = act.job.max_new.saturating_sub(act.completion_tokens);
        if rem <= 1 || slot.cache.has_recurrent_state() {
            return 0;
        }
        if src == SpecSource::DraftModel && slot.draft.as_ref().is_some_and(|d| d.failed_req == Some(act.job.req_id)) {
            return 0;
        }
        let cap = match src {
            SpecSource::DraftModel => self.cfg.draft_max,
            SpecSource::Ngram => self.cfg.ngram_draft_max,
        };
        let chunk_cap = slot.cache.config().chunk().map_or(usize::MAX, |c| c.saturating_sub(1));
        cap.min(rem - 1).min(chunk_cap)
    }
}

/// Startup check that `draft` can speculate for `target`: attention-only (rewindable) KV on both,
/// no `--kv-window`, no dynamic RoPE, and a draft cache that builds under `kv_cfg`.
pub fn check_draft_arch(target: &LlamaModel, draft: &LlamaModel, kv_cfg: KvCacheConfig) -> Result<()> {
    let unsupported = |m: String| Err(Error::Unsupported(m));
    let recurrent = |m: &LlamaModel| {
        m.config.hybrid.is_some() || m.qwen4.is_some() || m.inkling2.is_some() || m.glm5.is_some() || m.nemotron_h.is_some()
    };
    if recurrent(target) {
        return unsupported(
            "--draft-model needs an attention-only target: hybrid/recurrent models (Qwen3.5/Qwen4, \
             Inkling-2, GLM-5) cannot rewind rejected drafts (Qwen4 targets use --mtp instead)"
                .into(),
        );
    }
    if recurrent(draft) {
        return unsupported("--draft-model must be an attention-only (non-recurrent) model".into());
    }
    if kv_cfg.window.is_some() {
        return unsupported("--draft-model is not supported with --kv-window (ring KV cannot rewind)".into());
    }
    if matches!(target.config.rope_scaling, crate::rope::Scaling::Dynamic { .. }) {
        return unsupported("--draft-model is not supported with dynamic NTK RoPE scaling".into());
    }
    draft.new_cache_with(kv_cfg).map(|_| ())
}

/// [`check_draft_arch`] plus vocabulary compatibility (row counts within
/// [`MAX_DRAFT_VOCAB_DIFF`] unless both tokenizers are given and agree token-for-token).
pub fn check_draft_model(
    target: &LlamaModel, target_tok: &Tokenizer, draft: &LlamaModel, draft_tok: Option<&Tokenizer>,
    kv_cfg: KvCacheConfig,
) -> Result<()> {
    check_draft_arch(target, draft, kv_cfg)?;
    let (vt, vd) = (target.config.vocab_size, draft.config.vocab_size);
    // With both tokenizers known, padding rows past the shared tokenizer may differ freely (e.g.
    // Qwen3 151669-token tokenizer on 151669- and 151936-row heads); otherwise bound the gap.
    let tok_checked = draft_tok.is_some_and(|dt| vd >= dt.vocab_size() && vt >= target_tok.vocab_size());
    if !tok_checked && vt.abs_diff(vd) > MAX_DRAFT_VOCAB_DIFF {
        return Err(Error::InvalidArgument(format!(
            "--draft-model vocab_size ({vd}) differs from target vocab_size ({vt}) by more than {MAX_DRAFT_VOCAB_DIFF}"
        )));
    }
    if let Some(dt) = draft_tok {
        let n = target_tok.vocab_size().min(dt.vocab_size());
        // Exactness never depends on the vocabularies (every token is verified); this only rejects
        // drafts that could not be useful. Trailing padding/added tokens may differ (<= 1%).
        if n * 100 < target_tok.vocab_size() * 99 {
            return Err(Error::InvalidArgument(format!(
                "--draft-model tokenizer has {} tokens, target has {}",
                dt.vocab_size(),
                target_tok.vocab_size()
            )));
        }
        for id in 0..u32::try_from(n).unwrap_or(u32::MAX) {
            if target_tok.id_to_token(id) != dt.id_to_token(id) {
                return Err(Error::InvalidArgument(format!(
                    "--draft-model tokenizer differs from the target at id {id} ({:?} vs {:?})",
                    dt.id_to_token(id),
                    target_tok.id_to_token(id)
                )));
            }
        }
    }
    Ok(())
}

/// Prompt-Lookup Decoding: find the most recent earlier occurrence of the trailing `n`-gram of
/// `history` (`n = n_max` down to `n_min`, last 4096 tokens) and return up to `max_draft`
/// continuation tokens (stopping before any `stop_ids`).
pub(super) fn propose_prompt_lookup(
    history: &[u32], stop_ids: &[u32], max_draft: usize, n_min: usize, n_max: usize,
) -> Vec<u32> {
    let lo = n_min.max(1);
    if max_draft == 0 || lo > n_max || history.len() < lo + 2 {
        return Vec::new();
    }
    let win = &history[history.len().saturating_sub(4096)..];
    for ngram in (lo..=n_max).rev() {
        if win.len() <= ngram + 1 {
            continue;
        }
        let needle = &win[win.len() - ngram..];
        let limit = win.len() - ngram;
        for pos in (0..limit - 1).rev() {
            if &win[pos..pos + ngram] == needle {
                let draft: Vec<u32> = win[pos + ngram..(pos + ngram + max_draft).min(win.len())]
                    .iter()
                    .copied()
                    .take_while(|&t| !stop_ids.contains(&t) && !crate::vision::media::is_media(t))
                    .collect();
                if !draft.is_empty() {
                    return draft;
                }
                break;
            }
        }
    }
    Vec::new()
}

/// Single-slot (`step_slot`) generic speculation after `sampled` was emitted: draft with the
/// draft model or n-gram lookup, verify `[sampled, d_0..d_{k-1}]` in one target forward, and emit
/// the accepted prefix plus the correction/bonus token. Returns `None` when nothing was drafted
/// (caller runs the plain 1-token decode), else `Some(job_done)`.
#[allow(clippy::too_many_arguments)]
pub(super) fn single_slot_step(
    spec: &SpecCtx<'_>, model: &LlamaModel, tok: &Tokenizer, stop_ids: &[u32],
    vocab_trie: Option<&VocabByteTrie>, is_moe: bool, slot: &mut EngineSlot, act: &mut ActiveJob, sampled: u32,
) -> Result<Option<bool>> {
    let (src, draft) = if let Some(dm) = spec.draft {
        let k = spec.k_max(slot, act, SpecSource::DraftModel);
        let Some(ds) = slot.draft.as_mut().filter(|_| k > 0) else {
            return Ok(None);
        };
        let lane = DraftLane::new(ds, &slot.cached_tokens, act, sampled, k, spec.media_placeholder);
        let (d, _) = propose_draft_model(dm, spec, stop_ids, vocab_trie, vec![lane]);
        (SpecSource::DraftModel, d.into_iter().next().unwrap_or_default())
    } else if spec.ngram_single() {
        let k = spec.k_max(slot, act, SpecSource::Ngram);
        if k == 0 {
            return Ok(None);
        }
        let n_min = if act.pld_miss && is_moe { spec.cfg.ngram_n_min.max(3) } else { spec.cfg.ngram_n_min };
        slot.cached_tokens.push(sampled);
        let d = propose_prompt_lookup(&slot.cached_tokens, stop_ids, k, n_min, spec.cfg.ngram_n_max);
        slot.cached_tokens.pop();
        (SpecSource::Ngram, d)
    } else {
        return Ok(None);
    };
    if draft.is_empty() || (src == SpecSource::DraftModel && draft.len() < spec.cfg.draft_min) {
        return Ok(None);
    }
    let prompt_len = act.job.prompt_tokens.len();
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
        let g_step = act.grammar_session.as_mut().zip(vocab_trie);
        let v_tok = sample_one(&row, &act.job.params, &mut act.sampler, g_step, act.job.seed, act.completion_tokens, &mut act.job.ext)?;
        let done = emit_verified_token(tok, stop_ids, vocab_trie, prompt_len, act, v_tok)?;
        if done || v_tok != d_tok {
            spec.record(act, src, draft.len(), i + usize::from(v_tok == d_tok));
            let keep = base_len + 1 + i;
            slot.cache.truncate_stateless(keep)?;
            slot.cached_tokens.truncate(keep);
            if !done {
                act.pld_miss = i == 0;
                act.pending_token = Some(v_tok);
            }
            return Ok(Some(done));
        }
        slot.cached_tokens.push(v_tok);
    }
    spec.record(act, src, draft.len(), draft.len());
    act.pld_miss = false;
    act.next_logits = Some(all_logits.try_slice(0, draft.len(), draft.len() + 1)?);
    Ok(Some(false))
}

/// Batched decode path: propose drafts for plain 1-token decode slots `cands = (slot_idx, sampled)`
/// (strictly increasing `slot_idx`). Returns one (possibly empty) draft per candidate.
pub(super) fn propose_batch_drafts(
    spec: &SpecCtx<'_>, stop_ids: &[u32], vocab_trie: Option<&VocabByteTrie>, slots: &mut [EngineSlot],
    cands: &[(usize, u32)],
) -> Result<Vec<Vec<u32>>> {
    let src = spec.batch_source();
    let mut out = vec![Vec::new(); cands.len()];
    let mut lanes = Vec::new();
    let mut lane_pos = Vec::new();
    let (mut rest, mut offset) = (slots, 0usize);
    for (ci, &(idx, sampled)) in cands.iter().enumerate() {
        if idx < offset || idx - offset >= rest.len() {
            return Err(Error::Internal("speculative batch slot indices not strictly sorted".into()));
        }
        let (_, tail) = rest.split_at_mut(idx - offset);
        let Some((slot, next_rest)) = tail.split_first_mut() else {
            return Err(Error::Internal("speculative batch empty tail".into()));
        };
        rest = next_rest;
        offset = idx + 1;
        let k = match slot.active.as_ref() {
            Some(act) => spec.k_max(slot, act, src),
            None => 0,
        };
        if k == 0 {
            continue;
        }
        let EngineSlot { draft, active, cached_tokens, .. } = slot;
        match (src, draft.as_mut(), active.as_mut()) {
            (SpecSource::DraftModel, Some(ds), Some(act)) => {
                lanes.push(DraftLane::new(ds, cached_tokens, act, sampled, k, spec.media_placeholder));
                lane_pos.push(ci);
            }
            (SpecSource::Ngram, _, Some(_)) => {
                cached_tokens.push(sampled);
                out[ci] = propose_prompt_lookup(cached_tokens, stop_ids, k, spec.cfg.ngram_n_min, spec.cfg.ngram_n_max);
                cached_tokens.pop();
            }
            _ => {}
        }
    }
    if let Some(dm) = spec.draft {
        // In the solo window (opened by a failed batched forward) every lane drafts alone; a lane
        // owning a failure closes it, so the others batch again on the next step.
        let solo = lanes.len() > 1 && spec.counters.take_solo_step();
        let runs: Vec<(Vec<usize>, Vec<DraftLane<'_>>)> = if solo {
            lane_pos.into_iter().zip(lanes).map(|(ci, l)| (vec![ci], vec![l])).collect()
        } else if lanes.is_empty() {
            Vec::new()
        } else {
            vec![(lane_pos, lanes)]
        };
        for (pos, lanes) in runs {
            let (drafts, owned) = propose_draft_model(dm, spec, stop_ids, vocab_trie, lanes);
            if solo && owned {
                spec.counters.close_solo_window();
            }
            for (ci, d) in pos.into_iter().zip(drafts) {
                if d.len() >= spec.cfg.draft_min {
                    out[ci] = d;
                }
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_lookup_prefers_longest_recent_ngram() {
        // ... 1 2 3 [9] ... 1 2 3 -> continuation after the most recent earlier "1 2 3".
        let h = [5, 1, 2, 3, 7, 8, 6, 1, 2, 3, 9, 4, 1, 2, 3];
        assert_eq!(propose_prompt_lookup(&h, &[], 2, 2, 4), vec![9, 4]);
        assert_eq!(propose_prompt_lookup(&h, &[4], 3, 2, 4), vec![9]);
        assert!(propose_prompt_lookup(&h, &[], 0, 2, 4).is_empty());
        assert!(propose_prompt_lookup(&[1, 2, 3], &[], 3, 2, 4).is_empty());
    }

    #[test]
    fn spec_config_validation_and_log_suffix() {
        assert!(SpecConfig::default().validate().is_ok());
        assert!(SpecConfig { draft_max: 0, ..SpecConfig::default() }.validate().is_err());
        assert!(SpecConfig { draft_min: 5, ..SpecConfig::default() }.validate().is_err());
        assert!(SpecConfig { draft_p_min: 1.5, ..SpecConfig::default() }.validate().is_err());
        assert!(SpecConfig { ngram_n_min: 5, ..SpecConfig::default() }.validate().is_err());
        let c = SpecCounters::default();
        c.record(SpecSource::DraftModel, 4, 3);
        c.record(SpecSource::DraftModel, 2, 0);
        c.record(SpecSource::Ngram, 3, 3);
        let s = c.snapshot();
        assert_eq!(s.draft_model, SpecSourceStats { steps: 2, drafted: 6, accepted: 3 });
        assert_eq!(s.ngram, SpecSourceStats { steps: 1, drafted: 3, accepted: 3 });
        let mut r = SpecRequestStats::default();
        assert_eq!(r.log_suffix(), "");
        r.draft.add(4, 2);
        assert_eq!(r.log_suffix(), ", draft=2/4 (50.0%, steps=1)");
    }
}
