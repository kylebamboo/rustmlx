//! Admission phase of the engine loop: bind popped [`GenerationJob`]s to idle slots, restoring
//! reusable prefix KV (slot / radix / peer), planning anchors and building per-request sampling state.

use super::tick::{EngineCtx, EngineState};
use super::{GenerationJob, JobEvent, SharedScheduler};
use crate::Result;
use crate::grammar::{GrammarActivation, GrammarSession, VocabByteTrie};
use crate::random::{DryBreakers, SamplerState, dry_breakers_from_tokenizer};
use crate::serve::chat::TokenStreamDecoder;
use crate::serve::radix::{
    ActiveJob, BODY_TAIL_SLACK, EngineSlot, MIN_LEARNED_PREFIX_TOKENS, RadixPrefixCache, apply_reuse_plan,
    common_prefix_len, plan_slot_reuse, select_idle_slot,
};
use crate::serve::tools::opener::CallOpener;
use crate::serve::tools::{ToolFamily, ToolStreamParser};
use std::sync::atomic::Ordering;
use std::time::Instant;

/// Prefix positions at which to snapshot reusable KV anchors once prefill reaches them.
struct AnchorPlan {
    sys: Option<usize>,
    shared: Option<usize>,
    body: Option<usize>,
    prompt: Option<usize>,
}

/// Per-request sampling/streaming state built at admission.
struct RequestState {
    sampler: SamplerState,
    decoder: TokenStreamDecoder,
    grammar_session: Option<GrammarSession>,
    tool_parser: ToolStreamParser,
    call_opener: Option<CallOpener>,
}

/// Tokens beyond the prompt a request's cache is sized for at admission ([`reserve_hint`]): at most one growth step.
const RESERVE_HEADROOM: usize = 512;

/// The KV reserve hint of a request: its prompt plus `min(max_new, RESERVE_HEADROOM)` tokens, never above the slot's
/// context. Not the whole `max_new`: that is `--ctx-size` for an unbounded request, tens of GB across slots.
pub(in crate::serve) fn reserve_hint(prompt: usize, max_new: usize, ctx_size: usize) -> usize {
    prompt.saturating_add(max_new.min(RESERVE_HEADROOM)).min(ctx_size)
}

/// Phase 2: admit popped jobs onto idle slots in order, requeueing the remainder once no slot fits.
pub(in crate::serve) fn admit_jobs(ctx: &EngineCtx<'_>, st: &mut EngineState, admit_jobs: Vec<(GenerationJob, Instant)>) {
    let admit_prompts: Vec<Vec<u32>> = admit_jobs.iter().map(|(j, _)| j.prompt_tokens.clone()).collect();
    let mut admit_iter = admit_jobs.into_iter().enumerate();
    while let Some((admit_i, (mut job, enqueued_at))) = admit_iter.next() {
        if job.cancelled.load(Ordering::Relaxed) {
            continue;
        }
        // images: run the vision projector for any not held yet (docs/VISION.md §5)
        if !job.media.is_empty() {
            let res = match ctx.model.media.as_deref() {
                Some(store) => job.media.iter_mut().try_for_each(|p| store.ensure(p)),
                None => Err(crate::Error::Unsupported(crate::vision::media::NO_PROJECTOR.into())),
            };
            if let Err(e) = res {
                let _ = job.tx.send(JobEvent::Error { code: 400, message: e.to_string() });
                continue;
            }
        }
        let max_reuse = job.prompt_tokens.len().saturating_sub(1);
        let radix_reuse = if ctx.allow_prefix_reuse && job.cache_prompt && max_reuse > 0 {
            st.radix.best_prefix_len(&job.prompt_tokens, max_reuse, &job.lora)
        } else {
            0
        };
        let Some(slot_idx) = select_idle_slot(&st.slots, &job, ctx.allow_prefix_reuse, radix_reuse) else {
            requeue_front(ctx.sched, (job, enqueued_at), admit_iter.map(|(_, j)| j));
            break;
        };
        admit_onto_slot(ctx, st, job, enqueued_at, slot_idx, max_reuse, admit_i, &admit_prompts);
    }
}

/// Phase 2 (no idle slot): push `job` and every not-yet-admitted job back onto the queue front, in order.
fn requeue_front(sched: &SharedScheduler, job: (GenerationJob, Instant), rest: impl Iterator<Item = (GenerationJob, Instant)>) {
    if let Ok(mut g) = sched.inner.lock() {
        let rest: Vec<(GenerationJob, Instant)> = rest.collect();
        for rem in rest.into_iter().rev() {
            g.pending.push_front(rem);
        }
        g.pending.push_front(job);
    }
}

/// Phase 2a: bind `job` to idle slot `slot_idx` (restore prefix KV, plan anchors, build sampling state, go active).
///
/// On any per-request failure the client gets a `JobEvent::Error` and the job is dropped.
#[allow(clippy::too_many_arguments)]
fn admit_onto_slot(
    ctx: &EngineCtx<'_>, st: &mut EngineState, job: GenerationJob, enqueued_at: Instant, slot_idx: usize, max_reuse: usize,
    admit_i: usize, admit_prompts: &[Vec<u32>],
) {
    let lora_adapter = match ctx.sched.lora.resolve(&job.lora) {
        Ok(a) => a,
        Err(e) => {
            let _ = job.tx.send(JobEvent::Error { code: 400, message: e.to_string() });
            return;
        }
    };
    let reuse_ok = ctx.allow_prefix_reuse && job.cache_prompt;
    st.clock += 1;
    crate::serve::ctx_shift::sanitize_slot(&mut st.slots[slot_idx]);
    // Disk entries are base-model KV: only adapter-free requests may promote them.
    if reuse_ok
        && max_reuse > 0
        && job.lora.is_empty()
        && let Some(disk) = st.disk.as_mut()
    {
        let beat = plan_slot_reuse(&st.slots[slot_idx], &job, true).tokens().max(st.radix.best_prefix_len(&job.prompt_tokens, max_reuse, &job.lora));
        let mtp_cfg = st.slots[slot_idx].mtp_state.is_some().then_some(ctx.kv_cfg);
        disk.promote(ctx.model, ctx.kv_cfg, mtp_cfg, &mut st.radix, &job.prompt_tokens, max_reuse, beat, st.clock);
    }
    let peer_lcp = if reuse_ok && max_reuse > 0 {
        crate::serve::radix::peer_prefix_lcp(&job.prompt_tokens, max_reuse, admit_prompts, admit_i, &st.slots)
    } else {
        0
    };
    let slot = &mut st.slots[slot_idx];
    slot.last_used = st.clock;
    let slot_lcp = if reuse_ok { common_prefix_len(&slot.cached_tokens, &job.prompt_tokens).min(max_reuse) } else { 0 };
    let radix_lcp = if reuse_ok {
        st.radix.best_lcp(&job.prompt_tokens, max_reuse, MIN_LEARNED_PREFIX_TOKENS)
    } else {
        0
    };
    let prev_lcp = slot_lcp.max(radix_lcp).max(peer_lcp);
    let reused = match restore_prefix_kv(ctx, &mut st.radix, st.clock, slot, &job, max_reuse, peer_lcp) {
        Ok(n) => n,
        Err(e) => {
            let _ = job.tx.send(JobEvent::Error { code: 500, message: e.to_string() });
            return;
        }
    };
    slot.lora = crate::serve::lora_set::SlotLora { key: job.lora.clone(), adapter: lora_adapter };
    let reused = match crate::serve::radix::resume_mtp(ctx.model, slot) {
        Ok(()) => slot.cached_tokens.len().min(reused),
        Err(e) => {
            let _ = job.tx.send(JobEvent::Error { code: 500, message: e.to_string() });
            return;
        }
    };
    // per request, bounded: the prompt plus a small headroom, so the first decode steps never reallocate the stores
    // (the stall of a prompt that lands on a capacity boundary), without sizing a one-line chat's stores for
    // --ctx-size (the slot's cache would zero-fill it and radix entries would share it)
    ctx.model.reserve_kv(&mut slot.cache, reserve_hint(job.prompt_tokens.len(), job.max_new, ctx.sched.ctx_size));
    let anchors = plan_anchors(ctx, &job, reused, max_reuse, prev_lcp);
    let req_id = job.req_id;
    let prompt_len = job.prompt_tokens.len();
    let state = match build_request_state(ctx, &mut st.vocab_trie, &job) {
        Ok(s) => s,
        Err((code, message)) => {
            let _ = job.tx.send(JobEvent::Error { code, message });
            return;
        }
    };
    eprintln!(
        "[slot {}] req #{req_id}: start (prompt={} tokens, reused_kv={}, max_new={})",
        slot.id, prompt_len, reused, job.max_new
    );
    ctx.sched.update_slot(slot.id, true, Some(req_id), reused, 0);
    slot.active = Some(ActiveJob {
        job,
        reused_tokens: reused,
        prefill_pos: reused,
        sys_anchor_at: anchors.sys,
        shared_anchor_at: anchors.shared,
        body_anchor_at: anchors.body,
        prompt_anchor_at: anchors.prompt,
        next_logits: None,
        pending_token: None,
        sampler: state.sampler,
        completion_tokens: 0,
        decoder: state.decoder,
        emitted_answer: String::new(),
        grammar_session: state.grammar_session,
        tool_parser: state.tool_parser,
        call_opener: state.call_opener,
        enqueued_at,
        started_at: Instant::now(),
        prefill_done_at: None,
        first_token_at: None,
        pld_miss: false,
        mtp_stats: crate::qwen4::MtpRequestStats::default(),
        spec_stats: crate::serve::spec::SpecRequestStats::default(),
    });
}

/// Phase 2b: load the best reusable prompt prefix into `slot` (radix hit if longer than the slot plan,
/// else the slot's own reuse plan) and return how many prompt tokens are already in KV.
#[allow(clippy::too_many_arguments)]
fn restore_prefix_kv(
    ctx: &EngineCtx<'_>, radix: &mut RadixPrefixCache, clock: u64, slot: &mut EngineSlot, job: &GenerationJob,
    max_reuse: usize, peer_lcp: usize,
) -> Result<usize> {
    let plan = plan_slot_reuse(slot, job, ctx.allow_prefix_reuse);
    let radix_hit = if ctx.allow_prefix_reuse && job.cache_prompt {
        radix.lookup(&job.prompt_tokens, max_reuse, clock, &job.lora)
    } else {
        None
    };
    match radix_hit.filter(|(rn, _, _)| *rn > plan.tokens()) {
        Some((rn, shared_pfx, shared_mtp)) => {
            match crate::serve::radix::import_radix_hit_into_slot(slot, &job.prompt_tokens, rn, &shared_pfx, shared_mtp) {
                Ok(n) => Ok(n),
                Err(_) => apply_reuse_plan(ctx.model, ctx.kv_cfg, slot, plan),
            }
        }
        None => {
            let n = apply_reuse_plan(ctx.model, ctx.kv_cfg, slot, plan)?;
            if n > 0 && n == max_reuse && peer_lcp == 0 && !slot.cache.has_recurrent_state() {
                radix.release_exclusive_stateless_entry(&job.prompt_tokens[..n], &slot.cache);
            }
            Ok(n)
        }
    }
}

/// Phase 2c: choose distinct system / shared (explicit or learned) / body / prompt anchor positions past `reused`.
fn plan_anchors(ctx: &EngineCtx<'_>, job: &GenerationJob, reused: usize, max_reuse: usize, prev_lcp: usize) -> AnchorPlan {
    let reuse_ok = ctx.allow_prefix_reuse && job.cache_prompt;
    let sys = (reuse_ok && job.system_prefix_len > reused && job.system_prefix_len <= max_reuse)
        .then_some(job.system_prefix_len);
    let explicit_at = job.explicit_prefix_len.filter(|&n| reuse_ok && n > reused && n <= max_reuse);
    let learned_at = (reuse_ok
        && prev_lcp >= reused.saturating_add(MIN_LEARNED_PREFIX_TOKENS)
        && Some(prev_lcp) != sys)
        .then_some(prev_lcp);
    let shared = explicit_at.or(learned_at);
    let body_cand = max_reuse.saturating_sub(BODY_TAIL_SLACK);
    let body = (reuse_ok
        && ctx.is_recurrent_model
        && body_cand > reused.saturating_add(MIN_LEARNED_PREFIX_TOKENS)
        && Some(body_cand) != sys
        && Some(body_cand) != shared)
        .then_some(body_cand);
    let prompt = (reuse_ok
        && ctx.is_recurrent_model
        && max_reuse > reused
        && Some(max_reuse) != sys
        && Some(max_reuse) != shared
        && Some(max_reuse) != body)
        .then_some(max_reuse);
    // a prefix snapshot never ends inside an image (its start id would be missing)
    let snap = |a: Option<usize>| a.map(|n| crate::vision::media::image_safe_boundary(&job.prompt_tokens, n)).filter(|&n| n > reused);
    AnchorPlan { sys: snap(sys), shared: snap(shared), body: snap(body), prompt: snap(prompt) }
}

/// Phase 2d: build the request's sampler (with DRY breakers), stream decoder, grammar session and tool parser.
///
/// Errors carry the HTTP status to report (`400` bad request params, `500` vocab trie build failure).
fn build_request_state(
    ctx: &EngineCtx<'_>, vocab_trie: &mut Option<VocabByteTrie>, job: &GenerationJob,
) -> std::result::Result<RequestState, (u16, String)> {
    let breakers = if job.params.dry_multiplier > 0.0 && job.params.dry_penalty_last_n != 0 {
        if job.custom_dry_breakers {
            dry_breakers_from_tokenizer(ctx.tok, &job.params.dry_sequence_breakers).map_err(|e| (400, e.to_string()))?
        } else {
            ctx.default_breakers.clone()
        }
    } else {
        DryBreakers::default()
    };
    let sampler = SamplerState::new(&job.params, breakers, &job.prompt_tokens);
    let mut decoder = TokenStreamDecoder::new(job.protocol, job.split_reasoning, job.stop_strings.clone());
    if let Some((family, _)) = &job.tools {
        // A grammar that matches one call per message restarts for the next, so the stream goes on.
        let multi_message = job.grammar.as_ref().is_none_or(|(g, _)| g.restarts());
        family.configure_decoder(&mut decoder, multi_message);
    }
    // The call-open detector arms the lazy `auto` tool grammar on the family's trigger (thoughts
    // included) and tells the parser which markers in the answer open a call. A forced grammar
    // claims the answer from its first token, so there every marker is a call.
    let forced = matches!(job.grammar, Some((_, GrammarActivation::OnAnswerStart)));
    let opener = job.tools.as_ref().map(|(family, _)| CallOpener::new(*family, ctx.tok, forced));
    let grammar_session = if let Some((g_spec, act_mode)) = job.grammar.as_ref() {
        if vocab_trie.is_none() {
            let vt = VocabByteTrie::build(ctx.tok, &ctx.stop_ids, ctx.model.config.vocab_size)
                .map_err(|e| (500, e.to_string()))?;
            *vocab_trie = Some(vt);
        }
        let v_sz = vocab_trie.as_ref().map_or(ctx.model.config.vocab_size, |t| t.vocab_size);
        let mut gs = GrammarSession::new(g_spec, act_mode.clone(), false, v_sz).map_err(|e| (400, e.to_string()))?;
        if opener.is_some() {
            gs.use_external_trigger();
        }
        gs.update_channel_gate(decoder.answer_preamble_allowlist(ctx.tok), "");
        Some(gs)
    } else {
        None
    };
    let tool_parser = match &job.tools {
        Some((fam, defs)) => {
            // Kimi's call ids count the calls of the whole conversation: those already in the history come
            // first (counted from the request, not the prompt, whose tokens may hold the marker as plain text)
            let base = if *fam == ToolFamily::Kimi { job.history_calls } else { 0 };
            ToolStreamParser::new(true, *fam, defs.clone(), job.req_id).with_id_base(base)
        }
        None => ToolStreamParser::new(false, ToolFamily::QwenJson, Vec::new(), job.req_id),
    };
    Ok(RequestState { sampler, decoder, grammar_session, tool_parser, call_opener: opener })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kvcache::KvCacheConfig;

    /// A one-line chat on a server with a huge `--ctx-size` and an unbounded `max_tokens` reserves a few hundred rows
    /// per layer (not `ctx_size` of them: 4 slots x 131072 rows would zero-fill tens of GB at once), and a prompt that
    /// lands exactly on a capacity boundary is sized past it, so its first decode steps do not reallocate the stores.
    #[test]
    fn serve_reserve_is_bounded_and_clears_the_boundary() {
        let cfg = KvCacheConfig::default();
        let (ctx, unbounded) = (131_072, usize::MAX);
        assert!(cfg.rows_at(reserve_hint(12, unbounded, ctx)) <= 1024);
        assert_eq!(reserve_hint(12, 4, ctx), 16);
        assert_eq!(reserve_hint(100_000, unbounded, 100_100), 100_100, "never above the slot's context");
        for k in [8, 12, 13, 15] {
            let prompt = 1usize << k;
            assert!(cfg.rows_at(reserve_hint(prompt, unbounded, ctx)) > prompt, "2^{k}");
            assert!(cfg.rows_at(reserve_hint(prompt, unbounded, ctx)) <= cfg.rows_at(prompt + 1) + crate::kvcache::KV_GROWTH_STEP, "2^{k}");
        }
    }
}
