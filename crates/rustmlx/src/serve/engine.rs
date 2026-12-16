//! Cooperative single-GPU-thread multi-slot inference scheduler (`--slots N`).
//!
//! One owner thread holds [`LlamaModel`], [`Tokenizer`], and `N` independent [`KvCache`] slots in
//! unified memory (`1x` model weight footprint regardless of `--slots`). Active slots interleave
//! chunked prompt prefill (`prefill_chunk` tokens/tick) and single-token decode (`1` token/tick)
//! round-robin, materializing `slot.cache.arrays()` via [`crate::eval`] on every tick, with
//! automatic multi-turn prefix KV cache reuse and LRU slot eviction.

use super::chat::{ChatRenderConfig, ThoughtProtocol, TokenStreamDecoder, default_stop_token_ids};
use super::embed::{EmbedJob, RerankJob};
use super::radix::{
    ActiveJob, BODY_TAIL_SLACK, EngineSlot, MIN_LEARNED_PREFIX_TOKENS, RadixPrefixCache,
    apply_reuse_plan, common_prefix_len, plan_slot_reuse, publish_completed_anchors,
    select_idle_slot, step_slot,
};
use super::tools::{ParsedToolCall, ToolCallDelta, ToolDef, ToolFamily, ToolStreamParser};
use super::watcher::{DisconnectGuard, DisconnectWatcher};
use crate::grammar::{Grammar, GrammarActivation, GrammarSession, VocabByteTrie};
use crate::kvcache::KvCacheConfig;
use crate::nn::LlamaModel;
use crate::random::{
    DryBreakers, SamplerChainParams, SamplerState, default_dry_breakers,
    dry_breakers_from_tokenizer,
};
use crate::tokenizer::Tokenizer;
use crate::{Error, Result};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::time::Instant;

/// Streaming / completion events emitted by a slot to its waiting HTTP connection.
#[derive(Debug)]
pub enum JobEvent {
    Delta {
        reasoning: String,
        content: String,
        tool_calls: Vec<ToolCallDelta>,
    },
    Done {
        finish_reason: &'static str,
        prompt_tokens: usize,
        reused_tokens: usize,
        completion_tokens: usize,
        tool_calls: Vec<ParsedToolCall>,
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
    pub params: SamplerChainParams,
    pub custom_dry_breakers: bool,
    pub seed: u64,
    pub stop_strings: Vec<String>,
    pub grammar: Option<(Grammar, GrammarActivation)>,
    pub tools: Option<(ToolFamily, Vec<ToolDef>)>,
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

/// Adaptive prefill micro-chunk cap when sibling slots are actively decoding SSE tokens
/// (cuts multi-slot p99 inter-token latency jitter 8x while preserving 0-ULP chunk invariance).
const COOP_PREFILL_MICRO_CHUNK: usize = 256;

struct AtomicSlotStatus {
    id: usize,
    n_ctx: usize,
    is_processing: AtomicBool,
    req_id: AtomicU64, // 0 => None
    n_past: AtomicUsize,
    n_decoded: AtomicUsize,
}

impl AtomicSlotStatus {
    fn new(id: usize, n_ctx: usize) -> Self {
        AtomicSlotStatus {
            id,
            n_ctx,
            is_processing: AtomicBool::new(false),
            req_id: AtomicU64::new(0),
            n_past: AtomicUsize::new(0),
            n_decoded: AtomicUsize::new(0),
        }
    }

    fn store(&self, is_processing: bool, req_id: Option<u64>, n_past: usize, n_decoded: usize) {
        self.req_id.store(req_id.unwrap_or(0), Ordering::Relaxed);
        self.n_past.store(n_past, Ordering::Relaxed);
        self.n_decoded.store(n_decoded, Ordering::Relaxed);
        self.is_processing.store(is_processing, Ordering::Release);
    }

    fn snapshot(&self) -> SlotStatus {
        let is_processing = self.is_processing.load(Ordering::Acquire);
        let raw_id = self.req_id.load(Ordering::Relaxed);
        SlotStatus {
            id: self.id,
            is_processing,
            req_id: (raw_id != 0).then_some(raw_id),
            n_ctx: self.n_ctx,
            n_past: self.n_past.load(Ordering::Relaxed),
            n_decoded: self.n_decoded.load(Ordering::Relaxed),
        }
    }
}

struct QueueInner {
    pending: VecDeque<GenerationJob>,
    pending_embed: VecDeque<EmbedJob>,
    pending_rerank: VecDeque<RerankJob>,
    shutdown: bool,
}

/// Thread-safe handle shared between HTTP connection threads and the GPU scheduler loop.
pub struct SharedScheduler {
    inner: Mutex<QueueInner>,
    cv: Condvar,
    slots: Vec<AtomicSlotStatus>,
    watcher: Option<Arc<DisconnectWatcher>>,
    next_req_id: AtomicU64,
    pub alias: String,
    pub ctx_size: usize,
    pub num_slots: usize,
    pub default_max_tokens: usize,
    pub reasoning_split: bool,
    pub api_key: Option<String>,
    pub is_qwen4: bool,
    pub exec_mode: crate::ExecMode,
    pub chat_render: Arc<ChatRenderConfig>,
}

impl SharedScheduler {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        alias: String,
        ctx_size: usize,
        num_slots: usize,
        default_max_tokens: usize,
        reasoning_split: bool,
        api_key: Option<String>,
        is_qwen4: bool,
        exec_mode: crate::ExecMode,
        chat_render: Arc<ChatRenderConfig>,
    ) -> Arc<Self> {
        let slots = (0..num_slots).map(|id| AtomicSlotStatus::new(id, ctx_size)).collect();
        Arc::new(SharedScheduler {
            inner: Mutex::new(QueueInner {
                pending: VecDeque::new(),
                pending_embed: VecDeque::new(),
                pending_rerank: VecDeque::new(),
                shutdown: false,
            }),
            cv: Condvar::new(),
            slots,
            watcher: DisconnectWatcher::new(),
            next_req_id: AtomicU64::new(1),
            alias,
            ctx_size,
            num_slots,
            default_max_tokens,
            reasoning_split,
            api_key,
            is_qwen4,
            exec_mode,
            chat_render,
        })
    }

    pub(crate) fn watch_disconnect(
        &self,
        stream: &std::net::TcpStream,
        cancelled: &Arc<AtomicBool>,
    ) -> Option<DisconnectGuard> {
        self.watcher.as_ref()?.watch(stream, cancelled)
    }

    pub(crate) fn watcher(&self) -> Option<Arc<DisconnectWatcher>> {
        self.watcher.clone()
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

    pub fn enqueue_embed(&self, job: EmbedJob) -> Result<()> {
        let mut g = self.inner.lock().map_err(|_| Error::Internal("scheduler mutex poisoned".into()))?;
        if g.shutdown {
            return Err(Error::Io("server is shutting down".into()));
        }
        g.pending_embed.push_back(job);
        self.cv.notify_one();
        Ok(())
    }

    pub fn enqueue_rerank(&self, job: RerankJob) -> Result<()> {
        let mut g = self.inner.lock().map_err(|_| Error::Internal("scheduler mutex poisoned".into()))?;
        if g.shutdown {
            return Err(Error::Io("server is shutting down".into()));
        }
        g.pending_rerank.push_back(job);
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
        self.slots.iter().map(AtomicSlotStatus::snapshot).collect()
    }

    pub(super) fn update_slot(&self, id: usize, is_processing: bool, req_id: Option<u64>, n_past: usize, n_decoded: usize) {
        if let Some(s) = self.slots.get(id) {
            s.store(is_processing, req_id, n_past, n_decoded);
        }
    }
}

/// Pick at most one prefilling slot per tick (fewest remaining tokens, earliest `started_at`, lowest `slot_id`).
fn pick_next_prefill_slot(candidates: impl IntoIterator<Item = (usize, usize, Instant, usize)>) -> Option<usize> {
    candidates.into_iter().filter(|&(_, rem, _, _)| rem > 0).min_by_key(|&(_, r, t, id)| (r, t, id)).map(|(i, ..)| i)
}

/// Run the cooperative multi-slot GPU scheduler loop on the calling thread until shutdown.
pub fn run_engine_loop(
    model: &LlamaModel,
    tok: &Tokenizer,
    sched: &Arc<SharedScheduler>,
    kv_cfg: KvCacheConfig,
    prefill_chunk: usize,
    mtp_draft_k: usize,
) -> Result<()> {
    let prefill_chunk = prefill_chunk.max(1);
    let mut kv_cfg = kv_cfg;
    kv_cfg.prefill_chunk = kv_cfg.prefill_chunk.or(Some(prefill_chunk));
    let stop_ids = default_stop_token_ids(tok);
    let default_breakers = dry_breakers_from_tokenizer(tok, &default_dry_breakers())?;
    let allow_prefix_reuse = kv_cfg.window.is_none()
        && !matches!(model.config.rope_scaling, crate::rope::Scaling::Dynamic { .. });
    let allow_spec_lookup = allow_prefix_reuse;
    let is_recurrent_model =
        model.config.hybrid.is_some() || model.qwen4.is_some() || model.inkling2.is_some();
    let use_q4_mtp = allow_spec_lookup
        && mtp_draft_k > 0
        && model.adapter.is_none()
        && model.qwen4.as_deref().is_some_and(|q| q.mtp.is_some());
    let mut radix = RadixPrefixCache::new(sched.num_slots);
    let mut clock: u64 = 0;
    let mut slots: Vec<EngineSlot> = (0..sched.num_slots)
        .map(|id| {
            let mut cache = model.new_cache_with(kv_cfg)?;
            cache.qwen4_capture_res_hc = use_q4_mtp;
            Ok(EngineSlot {
                id,
                cache,
                mtp_state: use_q4_mtp.then(|| crate::qwen4::Qwen4MtpState::new(kv_cfg)),
                mtp_last_hc: None,
                cached_tokens: Vec::new(),
                system_anchor: None,
                shared_anchor: None,
                body_anchor: None,
                prompt_anchor: None,
                last_used: 0,
                active: None,
            })
        })
        .collect::<Result<_>>()?;

    let mut rerank_cache = model.new_cache_with(kv_cfg)?;
    let mut vocab_trie: Option<VocabByteTrie> =
        VocabByteTrie::build(tok, &stop_ids, model.config.vocab_size).ok();

    loop {
        // 1. Pop pending jobs under a brief mutex hold, then run all admission/prep off-mutex
        //    so HTTP enqueue() and GET /slots never stall behind vocab scans or radix lookups.
        let idle_slots = slots.iter().filter(|s| s.active.is_none()).count();
        let has_active_slots = idle_slots < slots.len();
        let (admit_jobs, embed_jobs, rerank_jobs) = {
            let mut g = sched.inner.lock().map_err(|_| Error::Internal("scheduler mutex poisoned".into()))?;
            while !g.shutdown
                && g.pending.is_empty()
                && g.pending_embed.is_empty()
                && g.pending_rerank.is_empty()
                && !has_active_slots
            {
                g = sched.cv.wait(g).map_err(|_| Error::Internal("scheduler condvar poisoned".into()))?;
            }
            if g.shutdown {
                return Ok(());
            }
            let mut admit_jobs = Vec::with_capacity(idle_slots);
            while admit_jobs.len() < idle_slots {
                let Some(job) = g.pending.pop_front() else {
                    break;
                };
                if job.cancelled.load(Ordering::Relaxed) {
                    continue;
                }
                admit_jobs.push(job);
            }
            // Interleave at most 1 embed + 1 rerank job per tick when generation slots are active
            // so bursty embed/rerank traffic never freezes active SSE decode streams.
            let any_gen = has_active_slots || !admit_jobs.is_empty();
            let embed_jobs: Vec<EmbedJob> = if any_gen {
                g.pending_embed.pop_front().into_iter().collect()
            } else {
                g.pending_embed.drain(..).collect()
            };
            let rerank_jobs: Vec<RerankJob> = if any_gen {
                g.pending_rerank.pop_front().into_iter().collect()
            } else {
                g.pending_rerank.drain(..).collect()
            };
            (admit_jobs, embed_jobs, rerank_jobs)
        };

        let mut admit_iter = admit_jobs.into_iter();
        while let Some(job) = admit_iter.next() {
            if job.cancelled.load(Ordering::Relaxed) {
                continue;
            }
            let max_reuse = job.prompt_tokens.len().saturating_sub(1);
            let radix_reuse = if allow_prefix_reuse && job.cache_prompt && max_reuse > 0 {
                radix.best_prefix_len(&job.prompt_tokens, max_reuse)
            } else {
                0
            };
            let Some(slot_idx) = select_idle_slot(&slots, &job, allow_prefix_reuse, radix_reuse) else {
                if let Ok(mut g) = sched.inner.lock() {
                    let rest: Vec<GenerationJob> = admit_iter.collect();
                    for rem in rest.into_iter().rev() {
                        g.pending.push_front(rem);
                    }
                    g.pending.push_front(job);
                }
                break;
            };
            clock += 1;
            let slot = &mut slots[slot_idx];
            slot.last_used = clock;
            let slot_lcp = if allow_prefix_reuse && job.cache_prompt {
                common_prefix_len(&slot.cached_tokens, &job.prompt_tokens).min(max_reuse)
            } else {
                0
            };
            let radix_lcp = if allow_prefix_reuse && job.cache_prompt {
                radix.best_lcp(&job.prompt_tokens, max_reuse, MIN_LEARNED_PREFIX_TOKENS)
            } else {
                0
            };
            let prev_lcp = slot_lcp.max(radix_lcp);
            let plan = plan_slot_reuse(slot, &job, allow_prefix_reuse);
            let radix_hit = if allow_prefix_reuse && job.cache_prompt {
                radix.lookup(&job.prompt_tokens, max_reuse, clock)
            } else {
                None
            };
            let reused = match radix_hit.filter(|(rn, _, _)| *rn > plan.tokens()) {
                Some((rn, shared_pfx, shared_mtp)) => match slot.cache.import_shared_prefix(&shared_pfx) {
                    Ok(()) => {
                        slot.cache.qwen4_capture_res_hc = slot.mtp_state.is_some();
                        if slot.mtp_state.is_some() {
                            match shared_mtp {
                                Some((ms, lhc)) => {
                                    slot.mtp_state = Some(ms);
                                    slot.mtp_last_hc = Some(lhc);
                                }
                                None => {
                                    if let Some(ms) = slot.mtp_state.as_mut() {
                                        ms.clear();
                                    }
                                    slot.mtp_last_hc = None;
                                }
                            }
                        }
                        slot.cached_tokens.clear();
                        slot.cached_tokens.extend_from_slice(&job.prompt_tokens[..rn]);
                        slot.system_anchor = None;
                        slot.shared_anchor = Some(super::radix::PrefixAnchor {
                            tokens: job.prompt_tokens[..rn].to_vec(),
                            snap: shared_pfx.snapshot().clone(),
                            mtp_last_hc: slot.mtp_last_hc.clone(),
                        });
                        slot.body_anchor = None;
                        slot.prompt_anchor = None;
                        rn
                    }
                    Err(_) => match apply_reuse_plan(model, kv_cfg, slot, plan) {
                        Ok(n) => n,
                        Err(e) => {
                            let _ = job.tx.send(JobEvent::Error { code: 500, message: e.to_string() });
                            continue;
                        }
                    },
                },
                None => match apply_reuse_plan(model, kv_cfg, slot, plan) {
                    Ok(n) => n,
                    Err(e) => {
                        let _ = job.tx.send(JobEvent::Error { code: 500, message: e.to_string() });
                        continue;
                    }
                },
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
            let body_cand = max_reuse.saturating_sub(BODY_TAIL_SLACK);
            let body_anchor_at = (allow_prefix_reuse
                && job.cache_prompt
                && is_recurrent_model
                && body_cand > reused.saturating_add(MIN_LEARNED_PREFIX_TOKENS)
                && Some(body_cand) != sys_anchor_at
                && Some(body_cand) != shared_anchor_at)
                .then_some(body_cand);
            let prompt_anchor_at = (allow_prefix_reuse
                && job.cache_prompt
                && is_recurrent_model
                && max_reuse > reused
                && Some(max_reuse) != sys_anchor_at
                && Some(max_reuse) != shared_anchor_at
                && Some(max_reuse) != body_anchor_at)
                .then_some(max_reuse);

            let req_id = job.req_id;
            let prompt_len = job.prompt_tokens.len();
            let breakers = if job.params.dry_multiplier > 0.0 && job.params.dry_penalty_last_n != 0 {
                if job.custom_dry_breakers {
                    match dry_breakers_from_tokenizer(tok, &job.params.dry_sequence_breakers) {
                        Ok(b) => b,
                        Err(e) => {
                            let _ = job.tx.send(JobEvent::Error { code: 400, message: e.to_string() });
                            continue;
                        }
                    }
                } else {
                    default_breakers.clone()
                }
            } else {
                DryBreakers::default()
            };
            let sampler = SamplerState::new(&job.params, breakers, &job.prompt_tokens);
            let decoder = TokenStreamDecoder::new(job.protocol, job.split_reasoning, job.stop_strings.clone());
            let grammar_session = if let Some((ref g_spec, ref act_mode)) = job.grammar {
                if vocab_trie.is_none() {
                    match VocabByteTrie::build(tok, &stop_ids, model.config.vocab_size) {
                        Ok(vt) => vocab_trie = Some(vt),
                        Err(e) => {
                            let _ = job.tx.send(JobEvent::Error { code: 500, message: e.to_string() });
                            continue;
                        }
                    }
                }
                let v_sz = vocab_trie.as_ref().map_or(model.config.vocab_size, |t| t.vocab_size);
                match GrammarSession::new(g_spec, act_mode.clone(), false, v_sz) {
                    Ok(mut gs) => {
                        gs.update_channel_gate(decoder.answer_preamble_allowlist(tok), "");
                        Some(gs)
                    }
                    Err(e) => {
                        let _ = job.tx.send(JobEvent::Error { code: 400, message: e.to_string() });
                        continue;
                    }
                }
            } else {
                None
            };
            let tool_parser = match &job.tools {
                Some((fam, defs)) => ToolStreamParser::new(true, *fam, defs.clone(), job.req_id),
                None => ToolStreamParser::new(false, ToolFamily::QwenJson, Vec::new(), job.req_id),
            };
            eprintln!(
                "[slot {}] req #{req_id}: start (prompt={} tokens, reused_kv={}, max_new={})",
                slot.id, prompt_len, reused, job.max_new
            );
            sched.update_slot(slot.id, true, Some(req_id), reused, 0);
            slot.active = Some(ActiveJob {
                job,
                reused_tokens: reused,
                prefill_pos: reused,
                sys_anchor_at,
                shared_anchor_at,
                body_anchor_at,
                prompt_anchor_at,
                next_logits: None,
                pending_token: None,
                sampler,
                completion_tokens: 0,
                decoder,
                emitted_answer: String::new(),
                grammar_session,
                tool_parser,
                started_at: Instant::now(),
                prefill_done_at: None,
                pld_miss: false,
                mtp_stats: crate::qwen4::MtpRequestStats::default(),
            });
        }

        for ej in embed_jobs {
            let mut out_vecs = Vec::with_capacity(ej.inputs.len());
            let mut err_out: Option<(u16, String)> = None;
            for toks in &ej.inputs {
                match crate::embed::embed_tokens(model, toks, ej.opts) {
                    Ok(v) => out_vecs.push(v),
                    Err(Error::InvalidArgument(m)) => {
                        err_out = Some((400, m));
                        break;
                    }
                    Err(e) => {
                        err_out = Some((500, e.to_string()));
                        break;
                    }
                }
            }
            let _ = ej.tx.send(match err_out {
                Some(err) => Err(err),
                None => Ok(out_vecs),
            });
        }

        for rj in rerank_jobs {
            let res = crate::embed::rerank_documents(
                model,
                tok,
                &mut rerank_cache,
                &rj.query,
                &rj.documents,
                rj.instruction.as_deref(),
                rj.top_n,
            );
            let mapped = res.map_err(|e| match e {
                Error::InvalidArgument(m) | Error::Unsupported(m) => (400, m),
                other => (500, other.to_string()),
            });
            let _ = rj.tx.send(mapped);
        }

        // 2. Cooperative batched decode + shortest-remaining-prefill-first scheduling.
        //    Pick at most ONE prefilling slot per tick (fewest remaining prompt tokens, then
        //    earliest `started_at`, then lowest `slot.id`) so concurrent cold bursts finish
        //    sequentially (`1x, 2x, 3x, 4x`) instead of stalling every slot to `Nx` TTFT.
        let fallback_slots = super::batch_step::step_ready_decode_batch(
            model,
            tok,
            &stop_ids,
            vocab_trie.as_ref(),
            kv_cfg,
            allow_prefix_reuse,
            allow_spec_lookup,
            mtp_draft_k,
            &mut radix,
            sched,
            &mut clock,
            &mut slots,
        );
        let has_active_decode = slots
            .iter()
            .any(|s| s.active.as_ref().is_some_and(|a| a.prefill_pos >= a.job.prompt_tokens.len()));
        let step_prefill_chunk = if has_active_decode {
            prefill_chunk.min(COOP_PREFILL_MICRO_CHUNK)
        } else {
            prefill_chunk
        };
        let chosen_prefill = pick_next_prefill_slot(fallback_slots.iter().filter_map(|&idx| {
            let slot = &slots[idx];
            let act = slot.active.as_ref()?;
            let rem = act.job.prompt_tokens.len().saturating_sub(act.prefill_pos);
            Some((idx, rem, act.started_at, slot.id))
        }));
        for slot_idx in fallback_slots {
            let is_prefilling = slots[slot_idx]
                .active
                .as_ref()
                .is_some_and(|a| a.prefill_pos < a.job.prompt_tokens.len());
            if is_prefilling && chosen_prefill != Some(slot_idx) {
                continue;
            }
            let slot = &mut slots[slot_idx];
            let Some(mut act) = slot.active.take() else {
                continue;
            };
            if act.job.cancelled.load(Ordering::Relaxed) {
                eprintln!("[slot {}] req #{}: client disconnected, aborting slot", slot.id, act.job.req_id);
                if let Err(e) = super::radix::flush_pending_mtp(slot.mtp_state.as_ref(), slot.mtp_last_hc.as_ref()) {
                    eprintln!("[slot {}] req #{}: mtp flush on cancel failed: {e}", slot.id, act.job.req_id);
                    if let Some(ms) = slot.mtp_state.as_mut() {
                        ms.clear();
                    }
                    slot.mtp_last_hc = None;
                }
                clock += 1;
                publish_completed_anchors(
                    slot,
                    &mut radix,
                    act.job.prompt_tokens.len(),
                    allow_prefix_reuse && act.job.cache_prompt,
                    clock,
                );
                sched.update_slot(slot.id, false, None, slot.cached_tokens.len(), 0);
                continue;
            }
            clock += 1;
            let step_res = step_slot(
                model,
                tok,
                &stop_ids,
                vocab_trie.as_ref(),
                step_prefill_chunk,
                allow_prefix_reuse,
                allow_spec_lookup,
                mtp_draft_k,
                &mut radix,
                clock,
                slot,
                &mut act,
            );
            match step_res {
                Ok(true) => {
                    let elapsed = act.started_at.elapsed().as_secs_f64().max(1e-6);
                    let dec_s = act.prefill_done_at.map_or(elapsed, |t| t.elapsed().as_secs_f64().max(1e-6));
                    let n_gen = act.completion_tokens;
                    eprintln!(
                        "[slot {}] req #{}: done ({} prompt [{} cached] + {} gen tokens in {:.2}s, {:.1} tok/s decode{})",
                        slot.id,
                        act.job.req_id,
                        act.job.prompt_tokens.len(),
                        act.reused_tokens,
                        n_gen,
                        elapsed,
                        n_gen.saturating_sub(1) as f64 / dec_s,
                        act.mtp_stats.log_suffix()
                    );
                    clock += 1;
                    slot.last_used = clock;
                    publish_completed_anchors(
                        slot,
                        &mut radix,
                        act.job.prompt_tokens.len(),
                        allow_prefix_reuse && act.job.cache_prompt,
                        clock,
                    );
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
                    sched.update_slot(slot.id, false, None, 0, 0);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::pick_next_prefill_slot;
    use std::time::{Duration, Instant};

    #[test]
    fn shortest_remaining_prefill_finishes_cold_burst_sequentially() {
        let (t0, mut rem, mut order) = (Instant::now(), [8192usize; 4], Vec::new());
        while rem.iter().any(|&r| r > 0) {
            let Some(c) = pick_next_prefill_slot((0..4).map(|i| (i, rem[i], t0 + Duration::from_millis(i as u64), i))) else { break };
            rem[c] = rem[c].saturating_sub(2048);
            if rem[c] == 0 { order.push(c); }
        }
        assert_eq!(order, vec![0, 1, 2, 3]);
        assert_eq!(pick_next_prefill_slot([(0, 0, t0, 0), (1, 0, t0, 1)]), None);
    }
}
