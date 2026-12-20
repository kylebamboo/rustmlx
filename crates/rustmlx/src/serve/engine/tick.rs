//! The per-tick scheduler loop behind [`run_engine_loop`]: pop queued work, admit jobs onto slots,
//! serve embed/rerank requests, then step active slots (batched decode + one fallback prefill).

use super::admit::admit_jobs;
use super::{GenerationJob, JobEvent, SharedScheduler, pick_next_prefill_slot};
use crate::grammar::VocabByteTrie;
use crate::kvcache::{KvCache, KvCacheConfig};
use crate::nn::LlamaModel;
use crate::random::{DryBreakers, default_dry_breakers, dry_breakers_from_tokenizer};
use crate::serve::batch_prefill::{CoopChunkPolicy, ServeProfile};
use crate::serve::chat::default_stop_token_ids;
use crate::serve::embed::{EmbedJob, RerankJob};
use crate::serve::spec::{SlotDraftState, SpecConfig, SpecCtx};
use crate::serve::radix::{ActiveJob, EngineSlot, RadixPrefixCache, publish_completed_anchors, step_slot};
use crate::tokenizer::Tokenizer;
use crate::{Error, Result};
use std::sync::Arc;
use std::sync::atomic::Ordering;

/// Startup-resolved, read-only inputs shared by every phase of the loop.
pub(in crate::serve) struct EngineCtx<'a> {
    pub(in crate::serve) model: &'a LlamaModel,
    pub(in crate::serve) tok: &'a Tokenizer,
    pub(in crate::serve) sched: &'a Arc<SharedScheduler>,
    pub(in crate::serve) kv_cfg: KvCacheConfig,
    pub(in crate::serve) chunk_policy: CoopChunkPolicy,
    pub(in crate::serve) stop_ids: Vec<u32>,
    pub(in crate::serve) default_breakers: DryBreakers,
    pub(in crate::serve) allow_prefix_reuse: bool,
    pub(in crate::serve) allow_spec_lookup: bool,
    pub(in crate::serve) is_recurrent_model: bool,
    pub(in crate::serve) mtp_draft_k: usize,
    pub(in crate::serve) spec: SpecCtx<'a>,
}

/// Mutable scheduler state carried across ticks.
pub(in crate::serve) struct EngineState {
    pub(in crate::serve) radix: RadixPrefixCache,
    pub(in crate::serve) clock: u64,
    pub(in crate::serve) slots: Vec<EngineSlot>,
    pub(in crate::serve) rerank_cache: KvCache,
    pub(in crate::serve) vocab_trie: Option<VocabByteTrie>,
    /// `--cache-disk` persistent prompt cache.
    pub(in crate::serve) disk: Option<crate::serve::disk_cache::DiskPromptCache>,
}

/// Jobs popped from the shared queue for one tick.
pub(in crate::serve) struct TickWork {
    pub(in crate::serve) admit: Vec<(GenerationJob, std::time::Instant)>,
    pub(in crate::serve) embed: Vec<EmbedJob>,
    pub(in crate::serve) rerank: Vec<RerankJob>,
    pub(in crate::serve) slot_ops: Vec<crate::serve::slot_store::SlotOp>,
}

/// Run the cooperative multi-slot GPU scheduler loop on the calling thread until shutdown.
#[allow(clippy::too_many_arguments)]
pub fn run_engine_loop(
    model: &LlamaModel, tok: &Tokenizer, sched: &Arc<SharedScheduler>, kv_cfg: KvCacheConfig,
    prefill_chunk: usize, profile: ServeProfile,
    coop_prefill_chunk: Option<usize>, mtp_draft_k: usize, draft: Option<&LlamaModel>, spec_cfg: SpecConfig,
) -> Result<()> {
    let mut ctx = EngineCtx::new(model, tok, sched, kv_cfg, prefill_chunk, profile, coop_prefill_chunk, mtp_draft_k)?;
    ctx.spec.draft = draft;
    ctx.spec.cfg = spec_cfg;
    ctx.spec.media_placeholder = crate::vision::media::draft_placeholder(model, draft);
    if draft.is_some() {
        eprintln!(
            "rustmlx serve speculative: draft model (draft_max={}, draft_min={}, p_min={})",
            spec_cfg.draft_max, spec_cfg.draft_min, spec_cfg.draft_p_min
        );
    }
    let mut st = EngineState::new(&ctx)?;
    loop {
        let Some(work) = pop_tick_work(ctx.sched, &st.slots)? else {
            return Ok(());
        };
        super::slot_ops::run_slot_ops(&ctx, &mut st, work.slot_ops);
        admit_jobs(&ctx, &mut st, work.admit);
        run_embed_jobs(ctx.model, work.embed);
        run_rerank_jobs(ctx.model, ctx.tok, &mut st.rerank_cache, work.rerank);
        crate::serve::ctx_shift::shift_full_slots(ctx.model, ctx.sched.ctx_size, ctx.sched.persist(), &mut st.slots);
        step_slots(&ctx, &mut st);
        if let Some(disk) = st.disk.as_mut() {
            disk.drain_spills(ctx.model, ctx.kv_cfg, st.radix.take_spills());
        }
    }
}

impl<'a> EngineCtx<'a> {
    /// Startup: resolve the chunk policy (logging it), stop ids, default DRY breakers and reuse/spec gates.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::serve) fn new(
        model: &'a LlamaModel, tok: &'a Tokenizer, sched: &'a Arc<SharedScheduler>, kv_cfg: KvCacheConfig,
        prefill_chunk: usize, profile: ServeProfile,
        coop_prefill_chunk: Option<usize>, mtp_draft_k: usize,
    ) -> Result<Self> {
        let prefill_chunk = prefill_chunk.max(1);
        let chunk_policy = CoopChunkPolicy::for_model(
            model, sched.num_slots, sched.ctx_size, kv_cfg, prefill_chunk, profile, coop_prefill_chunk,
        );
        eprintln!(
            "rustmlx serve policy: profile={}, coop_prefill_floor={}, coop_prefill_ceil={}{}",
            profile.as_str(), chunk_policy.arch_floor, chunk_policy.mem_ceiling,
            coop_prefill_chunk.map_or(String::new(), |n| format!(", override={n}")),
        );
        let mut kv_cfg = kv_cfg;
        kv_cfg.prefill_chunk = kv_cfg.prefill_chunk.or(Some(prefill_chunk));
        let stop_ids = default_stop_token_ids(tok);
        let default_breakers = dry_breakers_from_tokenizer(tok, &default_dry_breakers())?;
        let allow_prefix_reuse = kv_cfg.window.is_none()
            && !matches!(model.config.rope_scaling, crate::rope::Scaling::Dynamic { .. });
        let allow_spec_lookup = allow_prefix_reuse && model.nemotron_h.is_none();
        let is_recurrent_model =
            model.config.hybrid.is_some()
                || model.qwen4.is_some()
                || model.inkling2.is_some()
                || model.glm5.is_some()
                || model.nemotron_h.is_some();
        Ok(EngineCtx {
            model,
            tok,
            sched,
            kv_cfg,
            chunk_policy,
            stop_ids,
            default_breakers,
            allow_prefix_reuse,
            allow_spec_lookup,
            is_recurrent_model,
            mtp_draft_k,
            spec: SpecCtx {
                draft: None,
                cfg: SpecConfig::default(),
                counters: sched.spec_counters_ref(),
                target_vocab: model.config.vocab_size,
                media_placeholder: None,
            },
        })
    }
}

impl EngineState {
    /// Startup: allocate every slot's KV cache (+ Qwen4 MTP state), the rerank cache and the vocab trie.
    pub(in crate::serve) fn new(ctx: &EngineCtx<'_>) -> Result<Self> {
        let (model, kv_cfg) = (ctx.model, ctx.kv_cfg);
        let mtp_head = (ctx.allow_spec_lookup && ctx.mtp_draft_k > 0 && model.adapter.is_none())
            .then(|| model.mtp_head())
            .flatten();
        let use_mtp = mtp_head.is_some();
        let mut radix = RadixPrefixCache::new(ctx.sched.num_slots);
        let pc = ctx.sched.persist();
        let disk = match &pc.cache_disk {
            Some(dir) if ctx.allow_prefix_reuse => {
                let fp = crate::serve::slot_store::model_fingerprint(model, &kv_cfg, &pc.model_id)?;
                radix.enable_spill();
                Some(crate::serve::disk_cache::DiskPromptCache::open(dir, pc.cache_disk_max_size, pc.cache_disk_min_tokens.max(1), fp)?)
            }
            Some(_) => {
                eprintln!("--cache-disk ignored: prefix reuse is disabled for this model / KV mode");
                None
            }
            None => None,
        };
        let slots: Vec<EngineSlot> = (0..ctx.sched.num_slots)
            .map(|id| {
                let mut cache = model.new_cache_with(kv_cfg)?;
                cache.set_mtp_capture(use_mtp);
                Ok(EngineSlot {
                    id,
                    cache,
                    mtp_state: mtp_head.map(|h| h.new_state(kv_cfg)),
                    mtp_last_hc: None,
                    draft: ctx.spec.draft.map(|dm| SlotDraftState::new(dm, kv_cfg)).transpose()?,
                    cached_tokens: Vec::new(),
                    system_anchor: None,
                    shared_anchor: None,
                    body_anchor: None,
                    prompt_anchor: None,
                    last_used: 0,
                    active: None,
                    shifted_keep: None,
                    lora: Default::default(),
                })
            })
            .collect::<Result<_>>()?;
        let rerank_cache = model.new_cache_with(kv_cfg)?;
        let vocab_trie = VocabByteTrie::build(ctx.tok, &ctx.stop_ids, model.config.vocab_size).ok();
        Ok(EngineState { radix, clock: 0, slots, rerank_cache, vocab_trie, disk })
    }
}

/// Phase 1: wait for work (or active slots), then pop this tick's jobs under one brief mutex hold.
///
/// Admission/prep runs off-mutex afterwards so HTTP `enqueue()` and `GET /slots` never stall behind
/// vocab scans or radix lookups. Returns `None` on shutdown.
fn pop_tick_work(sched: &SharedScheduler, slots: &[EngineSlot]) -> Result<Option<TickWork>> {
    let idle_slots = slots.iter().filter(|s| s.active.is_none()).count();
    let has_active_slots = idle_slots < slots.len();
    let mut g = sched.inner.lock().map_err(|_| Error::Internal("scheduler mutex poisoned".into()))?;
    while !g.shutdown
        && g.pending.is_empty()
        && g.pending_embed.is_empty()
        && g.pending_rerank.is_empty()
        && g.pending_slot_ops.is_empty()
        && !has_active_slots
    {
        g = sched.cv.wait(g).map_err(|_| Error::Internal("scheduler condvar poisoned".into()))?;
    }
    if g.shutdown {
        return Ok(None);
    }
    let mut admit = Vec::with_capacity(idle_slots);
    while admit.len() < idle_slots {
        let Some((job, enq)) = g.pending.pop_front() else {
            break;
        };
        if job.cancelled.load(Ordering::Relaxed) {
            continue;
        }
        admit.push((job, enq));
    }
    // Interleave at most 1 embed + 1 rerank job per tick when generation slots are active
    // so bursty embed/rerank traffic never freezes active SSE decode streams.
    let any_gen = has_active_slots || !admit.is_empty();
    let embed: Vec<EmbedJob> = if any_gen {
        g.pending_embed.pop_front().into_iter().collect()
    } else {
        g.pending_embed.drain(..).collect()
    };
    let rerank: Vec<RerankJob> = if any_gen {
        g.pending_rerank.pop_front().into_iter().collect()
    } else {
        g.pending_rerank.drain(..).collect()
    };
    let slot_ops = g.pending_slot_ops.drain(..).collect();
    Ok(Some(TickWork { admit, embed, rerank, slot_ops }))
}

/// Phase 3: embed each popped embedding job and reply with the vectors or the first error.
fn run_embed_jobs(model: &LlamaModel, embed_jobs: Vec<EmbedJob>) {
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
}

/// Phase 4: score each popped rerank job on the dedicated rerank cache and reply.
fn run_rerank_jobs(model: &LlamaModel, tok: &Tokenizer, rerank_cache: &mut KvCache, rerank_jobs: Vec<RerankJob>) {
    for rj in rerank_jobs {
        let res = crate::embed::rerank_documents(
            model,
            tok,
            rerank_cache,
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
}

/// Phase 5: cooperative batched decode + shortest-remaining-prefill-first fallback stepping.
///
/// Pick at most ONE prefilling slot per tick (fewest remaining prompt tokens, then earliest
/// `started_at`, then lowest `slot.id`) so concurrent cold bursts finish sequentially
/// (`1x, 2x, 3x, 4x`) instead of stalling every slot to `Nx` TTFT.
fn step_slots(ctx: &EngineCtx<'_>, st: &mut EngineState) {
    let step_prefill_chunk = ctx.chunk_policy.chunk_for_slots(&st.slots, ctx.sched.pending_len());
    let (fallback_slots, prefill_stepped) = crate::serve::batch_step::step_ready_decode_batch(
        ctx.model,
        ctx.tok,
        &ctx.stop_ids,
        st.vocab_trie.as_ref(),
        ctx.kv_cfg,
        step_prefill_chunk,
        ctx.allow_prefix_reuse,
        ctx.allow_spec_lookup,
        true,
        ctx.mtp_draft_k,
        &ctx.spec,
        &mut st.radix,
        ctx.sched,
        &mut st.clock,
        &mut st.slots,
    );
    let chosen_prefill = if prefill_stepped {
        None
    } else {
        pick_next_prefill_slot(fallback_slots.iter().filter_map(|&idx| {
            let slot = &st.slots[idx];
            let act = slot.active.as_ref()?;
            let rem = act.job.prompt_tokens.len().saturating_sub(act.prefill_pos);
            Some((idx, rem, act.started_at, slot.id))
        }))
    };
    for slot_idx in fallback_slots {
        let is_prefilling = st.slots[slot_idx]
            .active
            .as_ref()
            .is_some_and(|a| a.prefill_pos < a.job.prompt_tokens.len());
        if is_prefilling && chosen_prefill != Some(slot_idx) {
            continue;
        }
        step_fallback_slot(ctx, st, slot_idx, step_prefill_chunk);
    }
}

/// Phase 5b: step one fallback slot (prefill chunk or decode token), then retire, keep or reset it.
fn step_fallback_slot(ctx: &EngineCtx<'_>, st: &mut EngineState, slot_idx: usize, step_prefill_chunk: usize) {
    let slot = &mut st.slots[slot_idx];
    let Some(mut act) = slot.active.take() else {
        return;
    };
    if act.job.cancelled.load(Ordering::Relaxed) {
        abort_cancelled_slot(ctx, &mut st.radix, &mut st.clock, slot, &act);
        return;
    }
    st.clock += 1;
    ctx.sched.metrics.inc_decode();
    let _lora = crate::lora::override_adapter(slot.lora.adapter.clone());
    let step_res = step_slot(
        ctx.model,
        ctx.tok,
        &ctx.stop_ids,
        st.vocab_trie.as_ref(),
        step_prefill_chunk,
        ctx.allow_prefix_reuse,
        ctx.allow_spec_lookup,
        ctx.mtp_draft_k,
        &ctx.spec,
        &mut st.radix,
        st.clock,
        slot,
        &mut act,
    );
    match step_res {
        Ok(true) => finish_completed_job(ctx, &mut st.radix, &mut st.clock, slot, &act),
        Ok(false) => {
            ctx.sched.update_slot(
                slot.id,
                true,
                Some(act.job.req_id),
                slot.cached_tokens.len(),
                act.completion_tokens,
            );
            slot.active = Some(act);
        }
        Err(e) => reset_slot_after_error(ctx, slot, &act, &e),
    }
}

/// Phase 5b (cancelled): flush pending MTP state, publish completed anchors and mark the slot idle.
fn abort_cancelled_slot(
    ctx: &EngineCtx<'_>, radix: &mut RadixPrefixCache, clock: &mut u64, slot: &mut EngineSlot, act: &ActiveJob,
) {
    eprintln!("[slot {}] req #{}: client disconnected, aborting slot", slot.id, act.job.req_id);
    if let Err(e) = crate::serve::radix::flush_pending_mtp(slot.mtp_state.as_ref(), slot.mtp_last_hc.as_ref()) {
        eprintln!("[slot {}] req #{}: mtp flush on cancel failed: {e}", slot.id, act.job.req_id);
        if let Some(ms) = slot.mtp_state.as_mut() {
            ms.clear();
        }
        slot.mtp_last_hc = None;
    }
    *clock += 1;
    publish_completed_anchors(
        slot,
        radix,
        act.job.prompt_tokens.len(),
        ctx.allow_prefix_reuse && act.job.cache_prompt,
        *clock,
    );
    ctx.sched.update_slot(slot.id, false, None, slot.cached_tokens.len(), 0);
}

/// Phase 5b (done): log request throughput, publish completed anchors and mark the slot idle.
fn finish_completed_job(
    ctx: &EngineCtx<'_>, radix: &mut RadixPrefixCache, clock: &mut u64, slot: &mut EngineSlot, act: &ActiveJob,
) {
    let elapsed = act.started_at.elapsed().as_secs_f64().max(1e-6);
    let dec_s = act.prefill_done_at.map_or(elapsed, |t| t.elapsed().as_secs_f64().max(1e-6));
    let n_gen = act.completion_tokens;
    eprintln!(
        "[slot {}] req #{}: done ({} prompt [{} cached] + {} gen tokens in {:.2}s, {:.1} tok/s decode{}{})",
        slot.id,
        act.job.req_id,
        act.job.prompt_tokens.len(),
        act.reused_tokens,
        n_gen,
        elapsed,
        n_gen.saturating_sub(1) as f64 / dec_s,
        act.mtp_stats.log_suffix(),
        act.spec_stats.log_suffix()
    );
    ctx.sched.metrics.record_completion(act);
    *clock += 1;
    slot.last_used = *clock;
    publish_completed_anchors(
        slot,
        radix,
        act.job.prompt_tokens.len(),
        ctx.allow_prefix_reuse && act.job.cache_prompt,
        *clock,
    );
    ctx.sched.update_slot(slot.id, false, None, slot.cached_tokens.len(), n_gen);
}

/// Phase 5b (error): report the error to the client and reset the slot to a fresh, anchor-free cache.
fn reset_slot_after_error(ctx: &EngineCtx<'_>, slot: &mut EngineSlot, act: &ActiveJob, e: &Error) {
    eprintln!("[slot {}] req #{}: error: {e}", slot.id, act.job.req_id);
    let _ = act.job.tx.send(JobEvent::Error { code: 500, message: e.to_string() });
    if let Ok(mut fresh) = ctx.model.new_cache_with(ctx.kv_cfg) {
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
    ctx.sched.update_slot(slot.id, false, None, 0, 0);
}

// ---------------------------------------------------------------------------
// Multi-model coordinator building blocks (Option A shared GPU loop)
// ---------------------------------------------------------------------------

impl EngineState {
    pub(in crate::serve) fn has_active_slots(&self) -> bool {
        self.slots.iter().any(|s| s.active.is_some())
    }

    pub(in crate::serve) fn has_decode_ready(&self) -> bool {
        self.slots.iter().any(|s| {
            s.active
                .as_ref()
                .is_some_and(|a| a.prefill_pos >= a.job.prompt_tokens.len())
        })
    }

    pub(in crate::serve) fn has_prefill_pending(&self) -> bool {
        self.slots.iter().any(|s| {
            s.active
                .as_ref()
                .is_some_and(|a| a.prefill_pos < a.job.prompt_tokens.len())
        })
    }
}

/// Generation jobs and slot ops popped by the multi-model coordinator's phase 0.
pub(in crate::serve) struct AdmitWork {
    pub(in crate::serve) admit: Vec<(GenerationJob, std::time::Instant)>,
    pub(in crate::serve) slot_ops: Vec<crate::serve::slot_store::SlotOp>,
}

/// Non-blocking pop for the multi-model coordinator (`allow_admit = false` while `Draining`).
///
/// Embed/rerank jobs are left queued: [`pop_aux_jobs`] takes them in the cycle that runs them, so
/// the queue limit and the reported queue depth keep counting them until then.
pub(in crate::serve) fn pop_work_nonblocking(
    sched: &SharedScheduler,
    slots: &[EngineSlot],
    allow_admit: bool,
) -> Result<AdmitWork> {
    let idle_slots = if allow_admit {
        slots.iter().filter(|s| s.active.is_none()).count()
    } else {
        0
    };
    let mut g = sched.inner.lock().map_err(|_| Error::Internal("scheduler mutex poisoned".into()))?;
    let mut admit = Vec::with_capacity(idle_slots);
    while admit.len() < idle_slots {
        let Some((job, enq)) = g.pending.pop_front() else {
            break;
        };
        if job.cancelled.load(Ordering::Relaxed) {
            continue;
        }
        admit.push((job, enq));
    }
    let slot_ops = g.pending_slot_ops.drain(..).collect();
    Ok(AdmitWork { admit, slot_ops })
}

/// Whether `sched` has a queued embed or rerank job.
pub(in crate::serve) fn has_queued_aux(sched: &SharedScheduler) -> bool {
    sched
        .inner
        .lock()
        .is_ok_and(|g| !g.pending_embed.is_empty() || !g.pending_rerank.is_empty())
}

/// Pop at most one embed and one rerank job to run now (the single-model loop's per-tick
/// interleave while generation is active).
pub(in crate::serve) fn pop_aux_jobs(sched: &SharedScheduler) -> (Vec<EmbedJob>, Vec<RerankJob>) {
    let Ok(mut g) = sched.inner.lock() else {
        return (Vec::new(), Vec::new());
    };
    let embed = g.pending_embed.pop_front().into_iter().collect();
    let rerank = g.pending_rerank.pop_front().into_iter().collect();
    (embed, rerank)
}

/// Run slot persistence ops and admission for one model (the caller context-shifts every cycle).
pub(in crate::serve) fn run_admit_phase(
    ctx: &EngineCtx<'_>,
    st: &mut EngineState,
    slot_ops: Vec<crate::serve::slot_store::SlotOp>,
    admit: Vec<(GenerationJob, std::time::Instant)>,
) {
    if !slot_ops.is_empty() {
        super::slot_ops::run_slot_ops(ctx, st, slot_ops);
    }
    if !admit.is_empty() {
        admit_jobs(ctx, st, admit);
    }
}

/// Phase 1 (decode-first pass): step all decode-ready slots for one model.
///
/// When `allow_piggyback` is `false` (another model also has decode work), no prefill slot is
/// piggybacked onto the decode batch so sibling decode latency is protected. Returns `true` if
/// a prefill was piggybacked.
pub(in crate::serve) fn step_decode_pass(
    ctx: &EngineCtx<'_>,
    st: &mut EngineState,
    allow_piggyback: bool,
) -> bool {
    let step_prefill_chunk = ctx.chunk_policy.chunk_for_slots(&st.slots, ctx.sched.pending_len());
    let (fallback_slots, prefill_stepped) = crate::serve::batch_step::step_ready_decode_batch(
        ctx.model,
        ctx.tok,
        &ctx.stop_ids,
        st.vocab_trie.as_ref(),
        ctx.kv_cfg,
        step_prefill_chunk,
        ctx.allow_prefix_reuse,
        ctx.allow_spec_lookup,
        allow_piggyback,
        ctx.mtp_draft_k,
        &ctx.spec,
        &mut st.radix,
        ctx.sched,
        &mut st.clock,
        &mut st.slots,
    );
    // Step only decode-ready fallback slots here; prefilling slots wait for Phase 2.
    for slot_idx in fallback_slots {
        let is_decode = st.slots[slot_idx]
            .active
            .as_ref()
            .is_some_and(|a| a.prefill_pos >= a.job.prompt_tokens.len());
        if is_decode {
            step_fallback_slot(ctx, st, slot_idx, step_prefill_chunk);
        }
    }
    prefill_stepped
}

/// Phase 2 (prefill pass): step at most ONE prefilling slot by this model's `prefill_chunk`.
pub(in crate::serve) fn step_one_prefill(ctx: &EngineCtx<'_>, st: &mut EngineState) -> bool {
    let chosen = pick_next_prefill_slot(st.slots.iter().enumerate().filter_map(|(idx, slot)| {
        let act = slot.active.as_ref()?;
        let rem = act.job.prompt_tokens.len().saturating_sub(act.prefill_pos);
        Some((idx, rem, act.started_at, slot.id))
    }));
    let Some(slot_idx) = chosen else {
        return false;
    };
    let step_prefill_chunk = ctx.chunk_policy.chunk_for_slots(&st.slots, ctx.sched.pending_len());
    step_fallback_slot(ctx, st, slot_idx, step_prefill_chunk);
    true
}

/// Phase 2 (aux): run the popped embedding / rerank jobs for this model.
pub(in crate::serve) fn run_aux_jobs(
    ctx: &EngineCtx<'_>,
    st: &mut EngineState,
    embed: Vec<EmbedJob>,
    rerank: Vec<RerankJob>,
) {
    if !embed.is_empty() {
        run_embed_jobs(ctx.model, embed);
    }
    if !rerank.is_empty() {
        run_rerank_jobs(ctx.model, ctx.tok, &mut st.rerank_cache, rerank);
    }
}

/// Flush pending `--cache-disk` radix spills for this model.
pub(in crate::serve) fn drain_disk_spills(ctx: &EngineCtx<'_>, st: &mut EngineState) {
    if let Some(disk) = st.disk.as_mut() {
        disk.drain_spills(ctx.model, ctx.kv_cfg, st.radix.take_spills());
    }
}

/// Fail every active slot on this model with `code`/`msg` (used on panic/fatal error isolation).
pub(in crate::serve) fn fail_active_slots(sched: &SharedScheduler, st: &mut EngineState, code: u16, msg: &str) {
    for slot in &mut st.slots {
        if let Some(act) = slot.active.take() {
            let _ = act.job.tx.send(JobEvent::Error { code, message: msg.into() });
        }
        sched.update_slot(slot.id, false, None, 0, 0);
    }
}
