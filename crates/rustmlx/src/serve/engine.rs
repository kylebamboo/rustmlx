//! Cooperative single-GPU-thread multi-slot inference scheduler (`--slots N`).
//!
//! One owner thread holds [`LlamaModel`], [`Tokenizer`], and `N` independent [`KvCache`] slots in
//! unified memory (`1x` model weight footprint regardless of `--slots`). Active slots interleave
//! chunked prompt prefill (`prefill_chunk` tokens/tick) and single-token decode (`1` token/tick)
//! round-robin, materializing `slot.cache.arrays()` via [`crate::eval`] on every tick, with
//! automatic multi-turn prefix KV cache reuse and LRU slot eviction.

use super::chat::{ThoughtProtocol, TokenStreamDecoder, default_stop_token_ids};
use crate::kvcache::{KvCacheConfig, KvPrefixSnapshot};
use crate::nn::{KvCache, LlamaModel};
use crate::random::{Key, SamplingParams};
use crate::tokenizer::Tokenizer;
use crate::{Array, Error, Result};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::time::Instant;

/// Streaming / completion events emitted by a slot to its waiting HTTP connection.
#[derive(Debug)]
pub enum JobEvent {
    Delta {
        reasoning: String,
        content: String,
    },
    Done {
        finish_reason: &'static str,
        prompt_tokens: usize,
        reused_tokens: usize,
        completion_tokens: usize,
    },
    Error {
        code: u16,
        message: String,
    },
}

/// Request queued from an HTTP worker thread onto the GPU scheduler.
pub struct GenerationJob {
    pub req_id: u64,
    pub prompt_tokens: Vec<u32>,
    pub system_prefix_len: usize,
    pub explicit_prefix_len: Option<usize>,
    pub cache_prompt: bool,
    pub protocol: ThoughtProtocol,
    pub split_reasoning: bool,
    pub max_new: usize,
    pub params: SamplingParams,
    pub seed: u64,
    pub stop_strings: Vec<String>,
    pub cancelled: Arc<AtomicBool>,
    pub tx: mpsc::Sender<JobEvent>,
}

/// Public snapshot of one server slot (`GET /slots`).
#[derive(Clone, Debug)]
pub struct SlotStatus {
    pub id: usize,
    pub is_processing: bool,
    pub req_id: Option<u64>,
    pub n_ctx: usize,
    pub n_past: usize,
    pub n_decoded: usize,
}

struct QueueInner {
    pending: VecDeque<GenerationJob>,
    slots: Vec<SlotStatus>,
    shutdown: bool,
}

/// Thread-safe handle shared between HTTP connection threads and the GPU scheduler loop.
pub struct SharedScheduler {
    inner: Mutex<QueueInner>,
    cv: Condvar,
    next_req_id: AtomicU64,
    pub alias: String,
    pub ctx_size: usize,
    pub num_slots: usize,
    pub default_max_tokens: usize,
    pub reasoning_split: bool,
    pub api_key: Option<String>,
    pub is_qwen4: bool,
}

impl SharedScheduler {
    pub fn new(
        alias: String,
        ctx_size: usize,
        num_slots: usize,
        default_max_tokens: usize,
        reasoning_split: bool,
        api_key: Option<String>,
        is_qwen4: bool,
    ) -> Arc<Self> {
        let slots = (0..num_slots)
            .map(|id| SlotStatus {
                id,
                is_processing: false,
                req_id: None,
                n_ctx: ctx_size,
                n_past: 0,
                n_decoded: 0,
            })
            .collect();
        Arc::new(SharedScheduler {
            inner: Mutex::new(QueueInner { pending: VecDeque::new(), slots, shutdown: false }),
            cv: Condvar::new(),
            next_req_id: AtomicU64::new(1),
            alias,
            ctx_size,
            num_slots,
            default_max_tokens,
            reasoning_split,
            api_key,
            is_qwen4,
        })
    }

    pub fn alloc_req_id(&self) -> u64 {
        self.next_req_id.fetch_add(1, Ordering::Relaxed)
    }

    pub fn enqueue(&self, job: GenerationJob) -> Result<()> {
        let mut g = self.inner.lock().map_err(|_| Error::Internal("scheduler mutex poisoned".into()))?;
        if g.shutdown {
            return Err(Error::Io("server is shutting down".into()));
        }
        g.pending.push_back(job);
        self.cv.notify_one();
        Ok(())
    }

    pub fn signal_shutdown(&self) {
        if let Ok(mut g) = self.inner.lock() {
            g.shutdown = true;
            self.cv.notify_all();
        }
    }

    pub fn is_shutdown(&self) -> bool {
        self.inner.lock().map_or(true, |g| g.shutdown)
    }

    pub fn slot_snapshots(&self) -> Vec<SlotStatus> {
        self.inner.lock().map_or_else(|_| Vec::new(), |g| g.slots.clone())
    }

    fn update_slot(&self, id: usize, is_processing: bool, req_id: Option<u64>, n_past: usize, n_decoded: usize) {
        if let Ok(mut g) = self.inner.lock()
            && let Some(s) = g.slots.get_mut(id)
        {
            s.is_processing = is_processing;
            s.req_id = req_id;
            s.n_past = n_past;
            s.n_decoded = n_decoded;
        }
    }
}

/// Minimum shared-prefix extension (beyond an already-matched anchor) for automatic LCP anchor
/// learning on hybrid/recurrent models without explicit `cache_control` / `cache_prefix_tokens`.
const MIN_LEARNED_PREFIX_TOKENS: usize = 16;

#[derive(Clone)]
struct PrefixAnchor {
    tokens: Vec<u32>,
    snap: KvPrefixSnapshot,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum AnchorKind {
    System,
    Shared,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum ReusePlan {
    Fresh,
    Continue(usize),
    TruncateStateless(usize),
    RestoreAnchor(AnchorKind, usize),
}

impl ReusePlan {
    fn tokens(self) -> usize {
        match self {
            ReusePlan::Fresh => 0,
            ReusePlan::Continue(n) | ReusePlan::TruncateStateless(n) | ReusePlan::RestoreAnchor(_, n) => n,
        }
    }
}

struct ActiveJob {
    job: GenerationJob,
    reused_tokens: usize,
    prefill_pos: usize,
    sys_anchor_at: Option<usize>,
    shared_anchor_at: Option<usize>,
    next_logits: Option<Array>,
    completion_tokens: usize,
    decoder: TokenStreamDecoder,
    started_at: Instant,
    prefill_done_at: Option<Instant>,
}

struct EngineSlot {
    id: usize,
    cache: KvCache,
    cached_tokens: Vec<u32>,
    system_anchor: Option<PrefixAnchor>,
    shared_anchor: Option<PrefixAnchor>,
    last_used: u64,
    active: Option<ActiveJob>,
}

fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

fn plan_slot_reuse(slot: &EngineSlot, job: &GenerationJob, allow_prefix_reuse: bool) -> ReusePlan {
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
    let shared_hit = slot.shared_anchor.as_ref().and_then(valid_anchor);
    let sys_hit = slot.system_anchor.as_ref().and_then(valid_anchor);
    match (shared_hit, sys_hit) {
        (Some(sh), Some(sy)) if sh >= sy => ReusePlan::RestoreAnchor(AnchorKind::Shared, sh),
        (_, Some(sy)) => ReusePlan::RestoreAnchor(AnchorKind::System, sy),
        (Some(sh), None) => ReusePlan::RestoreAnchor(AnchorKind::Shared, sh),
        (None, None) => ReusePlan::Fresh,
    }
}

fn sample_one(logits: &Array, params: &SamplingParams, seed: u64, step: usize) -> Result<u32> {
    let bits = if params.temperature == 0.0 {
        logits.try_argmax(-1)?.to_bits()?
    } else {
        let s32 = u32::try_from(step).map_err(|_| Error::Unsupported("more than 2^32 sampled tokens".into()))?;
        crate::random::sample(logits, params, Key::new(seed).fold_in(s32))?.to_bits()?
    };
    bits.first().copied().ok_or_else(|| Error::Internal("empty sampled token output".into()))
}

fn send_delta(tx: &mpsc::Sender<JobEvent>, reasoning: String, content: String) -> bool {
    if reasoning.is_empty() && content.is_empty() {
        return true;
    }
    tx.send(JobEvent::Delta { reasoning, content }).is_ok()
}

/// Run the cooperative multi-slot GPU scheduler loop on the calling thread until shutdown.
pub fn run_engine_loop(
    model: &LlamaModel,
    tok: &Tokenizer,
    sched: &Arc<SharedScheduler>,
    kv_cfg: KvCacheConfig,
    prefill_chunk: usize,
) -> Result<()> {
    let prefill_chunk = prefill_chunk.max(1);
    let mut kv_cfg = kv_cfg;
    kv_cfg.prefill_chunk = kv_cfg.prefill_chunk.or(Some(prefill_chunk));
    let stop_ids = default_stop_token_ids(tok);
    let allow_prefix_reuse = kv_cfg.window.is_none();
    let mut clock: u64 = 0;
    let mut slots: Vec<EngineSlot> = (0..sched.num_slots)
        .map(|id| {
            Ok(EngineSlot {
                id,
                cache: model.new_cache_with(kv_cfg)?,
                cached_tokens: Vec::new(),
                system_anchor: None,
                shared_anchor: None,
                last_used: 0,
                active: None,
            })
        })
        .collect::<Result<_>>()?;

    loop {
        // 1. Dequeue pending jobs into available idle slots (longest prefix match first, else LRU).
        {
            let mut g = sched.inner.lock().map_err(|_| Error::Internal("scheduler mutex poisoned".into()))?;
            while !g.shutdown && g.pending.is_empty() && slots.iter().all(|s| s.active.is_none()) {
                g = sched.cv.wait(g).map_err(|_| Error::Internal("scheduler condvar poisoned".into()))?;
            }
            if g.shutdown {
                return Ok(());
            }
            while slots.iter().any(|s| s.active.is_none()) {
                let Some(job) = g.pending.pop_front() else {
                    break;
                };
                if job.cancelled.load(Ordering::Relaxed) {
                    continue;
                }
                let best_idx = select_idle_slot(&slots, &job, allow_prefix_reuse);
                let Some(slot_idx) = best_idx else {
                    g.pending.push_front(job);
                    break;
                };
                clock += 1;
                let slot = &mut slots[slot_idx];
                slot.last_used = clock;
                let max_reuse = job.prompt_tokens.len().saturating_sub(1);
                let prev_lcp = if allow_prefix_reuse && job.cache_prompt {
                    common_prefix_len(&slot.cached_tokens, &job.prompt_tokens).min(max_reuse)
                } else {
                    0
                };
                let plan = plan_slot_reuse(slot, &job, allow_prefix_reuse);
                let reused = match apply_reuse_plan(model, kv_cfg, slot, plan) {
                    Ok(n) => n,
                    Err(e) => {
                        let _ = job.tx.send(JobEvent::Error { code: 500, message: e.to_string() });
                        continue;
                    }
                };
                let sys_anchor_at = (allow_prefix_reuse
                    && job.cache_prompt
                    && job.system_prefix_len > reused
                    && job.system_prefix_len <= max_reuse)
                    .then_some(job.system_prefix_len);
                let explicit_at = job
                    .explicit_prefix_len
                    .filter(|&n| allow_prefix_reuse && job.cache_prompt && n > reused && n <= max_reuse);
                let learned_at = (allow_prefix_reuse
                    && job.cache_prompt
                    && prev_lcp >= reused.saturating_add(MIN_LEARNED_PREFIX_TOKENS)
                    && Some(prev_lcp) != sys_anchor_at)
                    .then_some(prev_lcp);
                let shared_anchor_at = explicit_at.or(learned_at);

                let req_id = job.req_id;
                let prompt_len = job.prompt_tokens.len();
                eprintln!(
                    "[slot {}] req #{req_id}: start (prompt={} tokens, reused_kv={}, max_new={})",
                    slot.id, prompt_len, reused, job.max_new
                );
                if let Some(st) = g.slots.get_mut(slot.id) {
                    st.is_processing = true;
                    st.req_id = Some(req_id);
                    st.n_past = reused;
                    st.n_decoded = 0;
                }
                let decoder = TokenStreamDecoder::new(job.protocol, job.split_reasoning, job.stop_strings.clone());
                slot.active = Some(ActiveJob {
                    job,
                    reused_tokens: reused,
                    prefill_pos: reused,
                    sys_anchor_at,
                    shared_anchor_at,
                    next_logits: None,
                    completion_tokens: 0,
                    decoder,
                    started_at: Instant::now(),
                    prefill_done_at: None,
                });
            }
        }

        // 2. Cooperative round-robin step across all active slots.
        for slot in &mut slots {
            let Some(mut act) = slot.active.take() else {
                continue;
            };
            if act.job.cancelled.load(Ordering::Relaxed) {
                eprintln!("[slot {}] req #{}: client disconnected, aborting slot", slot.id, act.job.req_id);
                sched.update_slot(slot.id, false, None, slot.cached_tokens.len(), 0);
                continue;
            }
            let step_res = step_slot(model, tok, &stop_ids, prefill_chunk, slot, &mut act);
            match step_res {
                Ok(true) => {
                    let elapsed = act.started_at.elapsed().as_secs_f64().max(1e-6);
                    let dec_s = act.prefill_done_at.map_or(elapsed, |t| t.elapsed().as_secs_f64().max(1e-6));
                    let n_gen = act.completion_tokens;
                    eprintln!(
                        "[slot {}] req #{}: done ({} prompt [{} cached] + {} gen tokens in {:.2}s, {:.1} tok/s decode)",
                        slot.id,
                        act.job.req_id,
                        act.job.prompt_tokens.len(),
                        act.reused_tokens,
                        n_gen,
                        elapsed,
                        n_gen.saturating_sub(1) as f64 / dec_s
                    );
                    clock += 1;
                    slot.last_used = clock;
                    sched.update_slot(slot.id, false, None, slot.cached_tokens.len(), n_gen);
                }
                Ok(false) => {
                    sched.update_slot(
                        slot.id,
                        true,
                        Some(act.job.req_id),
                        slot.cached_tokens.len(),
                        act.completion_tokens,
                    );
                    slot.active = Some(act);
                }
                Err(e) => {
                    eprintln!("[slot {}] req #{}: error: {e}", slot.id, act.job.req_id);
                    let _ = act.job.tx.send(JobEvent::Error { code: 500, message: e.to_string() });
                    if let Ok(fresh) = model.new_cache_with(kv_cfg) {
                        slot.cache = fresh;
                    }
                    slot.cached_tokens.clear();
                    slot.system_anchor = None;
                    slot.shared_anchor = None;
                    sched.update_slot(slot.id, false, None, 0, 0);
                }
            }
        }
    }
}

fn apply_reuse_plan(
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
    Ok(reused)
}

fn select_idle_slot(slots: &[EngineSlot], job: &GenerationJob, allow_prefix_reuse: bool) -> Option<usize> {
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
                Some((i, tier, s.last_used))
            })
            .max_by_key(|&(_, tier, lu)| (tier, lu))
            .map(|(i, _, _)| i);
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

fn next_prefill_end(pos: usize, chunk: usize, prompt_len: usize, a1: Option<usize>, a2: Option<usize>) -> usize {
    let mut end = (pos + chunk).min(prompt_len);
    for b in [a1, a2].into_iter().flatten() {
        if b > pos && b < end {
            end = b;
        }
    }
    end
}

/// Execute one cooperative prefill chunk or one token decode step on `slot`.
/// Materializes `slot.cache.arrays()` via [`crate::eval`] on every tick so lazy graphs never
/// accumulate across chunks or linger after cancellation / `max_new == 0`.
fn step_slot(
    model: &LlamaModel,
    tok: &Tokenizer,
    stop_ids: &[u32],
    prefill_chunk: usize,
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
        }
        if act.shared_anchor_at == Some(end) {
            slot.shared_anchor = Some(PrefixAnchor {
                tokens: slot.cached_tokens.clone(),
                snap: slot.cache.snapshot_prefix()?,
            });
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

    // Decode 1 token from `act.next_logits`.
    let logits = act
        .next_logits
        .take()
        .ok_or_else(|| Error::Internal("decode step missing next_logits".into()))?;
    let step_idx = act.completion_tokens;
    let sampled = sample_one(&logits, &act.job.params, act.job.seed, step_idx)?;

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
