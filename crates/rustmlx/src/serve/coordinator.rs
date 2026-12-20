//! Option A single shared GPU coordinator loop for the multi-model router.
//!
//! One GPU owner thread steps every loaded model in two phases:
//! 1. **Decode-first pass** (deficit WRR across models with decode-ready slots, suppressing
//!    piggybacked prefill whenever a sibling model also has decode work).
//! 2. **Prefill / embed / rerank pass** (deficit WRR across models with pending prefill or queued
//!    embed/rerank work; the selected model runs at most one embed + one rerank job and one
//!    `prefill_chunk`). A model that piggybacked a prefill chunk in phase 1 gets no second chunk
//!    here, but its siblings stay eligible, and its own embed/rerank jobs still run.
//!
//! Embed/rerank jobs stay in the model's scheduler queue (where the per-model queue limit and the
//! reported queue depth count them) until the cycle that runs them.
//!
//! Every per-model GPU step is wrapped in `catch_unwind` so a panic or fatal error isolates
//! only that model (`ModelState::Unhealthy`) while all other models keep serving.

use super::batch_prefill::CoopChunkPolicy;
use super::chat::default_stop_token_ids;
use super::engine::SharedScheduler;
use super::engine::tick::{
    EngineCtx, EngineState, drain_disk_spills, fail_active_slots, has_queued_aux, pop_aux_jobs,
    pop_work_nonblocking, run_admit_phase, run_aux_jobs, step_decode_pass, step_one_prefill,
};
use super::router::{ControlCmd, DrainReason, LoadedBundle, LoadedHandle, ModelHandle, Router};
use super::spec::{SpecConfig, SpecCtx};
use crate::kvcache::KvCacheConfig;
use crate::nn::LlamaModel;
use crate::random::{DryBreakers, default_dry_breakers, dry_breakers_from_tokenizer};
use crate::tokenizer::Tokenizer;
use crate::Result;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::time::Duration;

const IDLE_WAIT: Duration = Duration::from_millis(25);

/// Immutable per-model parameters computed once when a model attaches to the coordinator.
struct RuntimeStatic {
    kv_cfg: KvCacheConfig,
    chunk_policy: CoopChunkPolicy,
    stop_ids: Vec<u32>,
    default_breakers: DryBreakers,
    allow_prefix_reuse: bool,
    allow_spec_lookup: bool,
    is_recurrent_model: bool,
    mtp_draft_k: usize,
    spec_cfg: SpecConfig,
}

/// Owned GPU-thread runtime for one loaded model.
struct ModelRuntime {
    model: LlamaModel,
    draft: Option<LlamaModel>,
    tok: Arc<Tokenizer>,
    sched: Arc<SharedScheduler>,
    meta: RuntimeStatic,
    state: EngineState,
}

impl ModelRuntime {
    fn from_bundle(bundle: LoadedBundle, cfg: &super::router::ModelEntryConfig) -> Result<Self> {
        let mut kv_cfg = cfg.serve.kv_config;
        let prefill_chunk = cfg.serve.prefill_chunk.max(1);
        kv_cfg.prefill_chunk = kv_cfg.prefill_chunk.or(Some(prefill_chunk));
        let mtp_draft_k = if bundle.draft.is_some() {
            0
        } else {
            bundle.model.mtp_head().map_or(0, |h| cfg.serve.mtp_draft_k.unwrap_or(h.default_k()))
        };
        let chunk_policy = CoopChunkPolicy::for_model(
            &bundle.model,
            bundle.sched.num_slots,
            bundle.sched.ctx_size,
            kv_cfg,
            prefill_chunk,
            cfg.serve.profile,
            cfg.serve.coop_prefill_chunk,
        );
        let stop_ids = default_stop_token_ids(&bundle.tok);
        let default_breakers = dry_breakers_from_tokenizer(&bundle.tok, &default_dry_breakers())?;
        let allow_prefix_reuse = kv_cfg.window.is_none()
            && !matches!(bundle.model.config.rope_scaling, crate::rope::Scaling::Dynamic { .. });
        // Nemotron-H keeps no per-step recurrent snapshots: no rewinding speculative verify
        let allow_spec_lookup = allow_prefix_reuse && bundle.model.nemotron_h.is_none();
        let is_recurrent_model = bundle.model.config.hybrid.is_some()
            || bundle.model.qwen4.is_some()
            || bundle.model.inkling2.is_some()
            || bundle.model.glm5.is_some()
            || bundle.model.nemotron_h.is_some();
        let meta = RuntimeStatic {
            kv_cfg,
            chunk_policy,
            stop_ids,
            default_breakers,
            allow_prefix_reuse,
            allow_spec_lookup,
            is_recurrent_model,
            mtp_draft_k,
            spec_cfg: cfg.serve.spec,
        };
        let state = {
            let ctx = build_ctx(&bundle.model, bundle.draft.as_ref(), &bundle.tok, &bundle.sched, &meta);
            EngineState::new(&ctx)?
        };
        Ok(ModelRuntime {
            model: bundle.model,
            draft: bundle.draft,
            tok: bundle.tok,
            sched: bundle.sched,
            meta,
            state,
        })
    }
}

fn build_ctx<'a>(
    model: &'a LlamaModel,
    draft: Option<&'a LlamaModel>,
    tok: &'a Tokenizer,
    sched: &'a Arc<SharedScheduler>,
    meta: &'a RuntimeStatic,
) -> EngineCtx<'a> {
    EngineCtx {
        model,
        tok,
        sched,
        kv_cfg: meta.kv_cfg,
        chunk_policy: meta.chunk_policy,
        stop_ids: meta.stop_ids.clone(),
        default_breakers: meta.default_breakers.clone(),
        allow_prefix_reuse: meta.allow_prefix_reuse,
        allow_spec_lookup: meta.allow_spec_lookup,
        is_recurrent_model: meta.is_recurrent_model,
        mtp_draft_k: meta.mtp_draft_k,
        spec: SpecCtx {
            draft,
            cfg: meta.spec_cfg,
            counters: sched.spec_counters_ref(),
            target_vocab: model.config.vocab_size,
            media_placeholder: crate::vision::media::draft_placeholder(model, draft),
        },
    }
}

/// Per-model slot in the coordinator table.
struct CoordSlot {
    handle: Arc<ModelHandle>,
    runtime: Option<ModelRuntime>,
    draining: Option<DrainReason>,
    decode_deficit: i64,
    prefill_deficit: i64,
}

impl CoordSlot {
    fn weight(&self) -> i64 {
        i64::from(self.handle.cfg.weight.max(1))
    }

    fn is_live(&self) -> bool {
        self.runtime.is_some()
    }

    fn has_decode_work(&self) -> bool {
        self.runtime.as_ref().is_some_and(|rt| rt.state.has_decode_ready())
    }

    /// Phase 2 work: a pending prefill (unless this model already piggybacked one this cycle) or
    /// a queued embed/rerank job.
    fn has_phase2_work(&self, allow_prefill: bool) -> bool {
        self.runtime
            .as_ref()
            .is_some_and(|rt| (allow_prefill && rt.state.has_prefill_pending()) || has_queued_aux(&rt.sched))
    }

    fn has_any_work(&self) -> bool {
        let Some(rt) = self.runtime.as_ref() else {
            return false;
        };
        rt.state.has_active_slots() || (self.draining.is_none() && rt.sched.has_queued_work())
    }
}

fn panic_payload_msg(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "model panicked during GPU step".into()
    }
}

/// Execute `f` on `slot`'s runtime with panic/error isolation: any panic marks ONLY this model
/// `Unhealthy`, fails its active & queued requests with 503, drops its weights/KV, and returns `false`.
fn isolate_step(router: &Router, slot: &mut CoordSlot, f: impl FnOnce(&mut ModelRuntime)) -> bool {
    let alias = slot.handle.alias().to_string();
    let res = catch_unwind(AssertUnwindSafe(|| {
        router.run_step_hook(&alias);
        if let Some(rt) = slot.runtime.as_mut() {
            f(rt);
        }
    }));
    match res {
        Ok(()) => true,
        Err(payload) => {
            let reason = panic_payload_msg(payload);
            eprintln!("rustmlx router: isolating failure in model {alias:?}: {reason}");
            let msg = format!("model {alias:?} became unhealthy: {reason}");
            if let Some(mut rt) = slot.runtime.take() {
                fail_active_slots(&rt.sched, &mut rt.state, 503, &msg);
                rt.sched.fail_queued_jobs(503, &msg, true);
                drop(rt);
            }
            slot.draining = None;
            slot.decode_deficit = 0;
            slot.prefill_deficit = 0;
            slot.handle.set_unhealthy(reason);
            crate::alloc::clear_cache();
            false
        }
    }
}

/// Pick the next active index under deficit weighted round-robin (WRR).
fn pick_wrr(
    slots: &mut [CoordSlot],
    is_eligible: impl Fn(usize, &CoordSlot) -> bool,
    is_decode: bool,
) -> Option<usize> {
    let mut any = false;
    let mut best_pos: Option<(usize, i64)> = None;
    for (i, s) in slots.iter_mut().enumerate() {
        let eligible = is_eligible(i, s);
        let def = if is_decode { &mut s.decode_deficit } else { &mut s.prefill_deficit };
        if !eligible {
            *def = 0;
            continue;
        }
        any = true;
        if *def > 0 && best_pos.is_none_or(|(_, d)| *def > d) {
            best_pos = Some((i, *def));
        }
    }
    if !any {
        return None;
    }
    if best_pos.is_none() {
        for (i, s) in slots.iter_mut().enumerate() {
            if !is_eligible(i, s) {
                continue;
            }
            let w = s.weight();
            let def = if is_decode { &mut s.decode_deficit } else { &mut s.prefill_deficit };
            *def += w;
            if best_pos.is_none_or(|(_, d)| *def > d) {
                best_pos = Some((i, *def));
            }
        }
    }
    let (idx, _) = best_pos?;
    let def = if is_decode { &mut slots[idx].decode_deficit } else { &mut slots[idx].prefill_deficit };
    *def -= 1;
    Some(idx)
}

/// Run the single shared GPU coordinator loop on the calling thread until `router.is_shutdown()`.
/// `on_attached` runs once every startup-preloaded model is attached (`Ready`), before the first
/// step: the server reports itself ready from there, so a request sent at that moment finds its
/// model loaded instead of refused as "not loaded".
pub(super) fn run_router_loop(
    router: &Arc<Router>,
    initial_bundles: Vec<(String, LoadedBundle)>,
    on_attached: impl FnOnce(),
) -> Result<()> {
    let _stopped = StoppedGuard(router);
    let mut slots: Vec<CoordSlot> = router
        .handles()
        .into_iter()
        .map(|handle| CoordSlot {
            handle,
            runtime: None,
            draining: None,
            decode_deficit: 0,
            prefill_deficit: 0,
        })
        .collect();

    // Attach any startup-preloaded models.
    for (alias, bundle) in initial_bundles {
        if let Some(slot) = slots.iter_mut().find(|s| s.handle.alias() == alias) {
            attach_bundle(slot, bundle, None)?;
        }
    }
    on_attached();

    let mut wake_seq = 0u64;
    while !router.is_shutdown() {
        // 1. Drain lifecycle control commands (AttachLoaded / StartDrain).
        for cmd in router.drain_ctrl() {
            handle_ctrl(&mut slots, cmd);
        }

        // 2. Check if any Draining model has finished draining its active slots.
        finalize_drained(&mut slots);

        // 3. Wait if no model has queued or active work.
        let any_work = slots.iter().any(CoordSlot::has_any_work);
        if !any_work {
            router.wait_for_wake(&mut wake_seq, IDLE_WAIT);
            continue;
        }

        // 4. Phase 0: pop queued generation jobs / slot ops, admit idle slots, and context-shift
        //    full slots on every live model (every cycle, not only when something was admitted:
        //    a long generation outgrows ctx_size with no new requests arriving).
        for slot in &mut slots {
            if !slot.is_live() {
                continue;
            }
            let allow_admit = slot.draining.is_none();
            isolate_step(router, slot, |rt| {
                if let Ok(work) = pop_work_nonblocking(&rt.sched, &rt.state.slots, allow_admit)
                    && (!work.admit.is_empty() || !work.slot_ops.is_empty())
                {
                    let ctx = build_ctx(&rt.model, rt.draft.as_ref(), &rt.tok, &rt.sched, &rt.meta);
                    run_admit_phase(&ctx, &mut rt.state, work.slot_ops, work.admit);
                }
                super::ctx_shift::shift_full_slots(&rt.model, rt.sched.ctx_size, rt.sched.persist(), &mut rt.state.slots);
            });
        }

        // 5. Phase 1: DECODE-FIRST PASS (deficit WRR across models with decode-ready slots).
        let decode_models = slots.iter().filter(|s| s.has_decode_work()).count();
        let mut piggybacked: Option<usize> = None;
        if let Some(idx) = pick_wrr(&mut slots, |_, s| s.has_decode_work(), true) {
            let allow_piggyback = decode_models == 1;
            let slot = &mut slots[idx];
            slot.handle.touch_active();
            isolate_step(router, slot, |rt| {
                let ctx = build_ctx(&rt.model, rt.draft.as_ref(), &rt.tok, &rt.sched, &rt.meta);
                if step_decode_pass(&ctx, &mut rt.state, allow_piggyback) {
                    piggybacked = Some(idx);
                }
                drain_disk_spills(&ctx, &mut rt.state);
            });
        }

        // 6. Phase 2: PREFILL / EMBED / RERANK PASS. Only the model that piggybacked a prefill
        //    chunk in phase 1 is denied a second chunk; every model's embed/rerank jobs stay
        //    eligible so a steady prefill stream cannot starve them.
        if let Some(idx) = pick_wrr(&mut slots, |i, s| s.has_phase2_work(piggybacked != Some(i)), false) {
            let allow_prefill = piggybacked != Some(idx);
            let slot = &mut slots[idx];
            slot.handle.touch_active();
            isolate_step(router, slot, |rt| {
                let ctx = build_ctx(&rt.model, rt.draft.as_ref(), &rt.tok, &rt.sched, &rt.meta);
                let (embed, rerank) = pop_aux_jobs(&rt.sched);
                run_aux_jobs(&ctx, &mut rt.state, embed, rerank);
                if allow_prefill && rt.state.has_prefill_pending() {
                    let _ = step_one_prefill(&ctx, &mut rt.state);
                }
                drain_disk_spills(&ctx, &mut rt.state);
            });
        }

        // 7. Re-check draining models immediately after stepping.
        finalize_drained(&mut slots);
    }

    // Graceful shutdown: fail remaining active slots and drop all loaded runtimes.
    for slot in &mut slots {
        if let Some(mut rt) = slot.runtime.take() {
            fail_active_slots(&rt.sched, &mut rt.state, 503, "server is shutting down");
            rt.sched.signal_shutdown();
        }
        slot.handle.set_unloaded();
    }
    Ok(())
}

/// Marks the coordinator stopped when [`run_router_loop`] returns (normally, by error or by
/// panic) and answers every attach still queued, so no loader waits on a loop that is gone.
struct StoppedGuard<'a>(&'a Router);

impl Drop for StoppedGuard<'_> {
    fn drop(&mut self) {
        self.0.mark_coordinator_stopped();
        for cmd in self.0.drain_ctrl() {
            if let ControlCmd::AttachLoaded { reply, .. } = cmd {
                let _ = reply.send(Err("server is shutting down".into()));
            }
        }
    }
}

/// Attach a loaded bundle. `ticket` is the load's attach ticket ([`ModelHandle::try_set_ready`]):
/// a load whose wait already timed out (or was cancelled) is refused and its weights dropped here,
/// so a late attach can neither resurrect an `Unhealthy` model nor exceed its released memory.
/// `None` (startup preloads) attaches unconditionally.
fn attach_bundle(slot: &mut CoordSlot, bundle: LoadedBundle, ticket: Option<u64>) -> Result<()> {
    // Materialize any deferred GPU norm-init arrays on the coordinator thread.
    if !bundle.norm_fixes.is_empty() {
        let refs: Vec<&crate::Array> = bundle.norm_fixes.iter().map(|(_, a)| a).collect();
        crate::eval(&refs)?;
    }
    let mem = bundle.memory_bytes;
    let lh = LoadedHandle {
        sched: Arc::clone(&bundle.sched),
        tok: Arc::clone(&bundle.tok),
    };
    let rt = ModelRuntime::from_bundle(bundle, &slot.handle.cfg)?;
    let attached = match ticket {
        Some(t) => slot.handle.try_set_ready(t, lh, mem),
        None => {
            slot.handle.set_ready(lh, mem);
            true
        }
    };
    if !attached {
        drop(rt);
        crate::alloc::clear_cache();
        return Err(crate::Error::Internal(format!(
            "model {:?}: attach cancelled (the load timed out or the server is shutting down)",
            slot.handle.alias()
        )));
    }
    slot.runtime = Some(rt);
    slot.draining = None;
    slot.decode_deficit = 0;
    slot.prefill_deficit = 0;
    Ok(())
}

fn handle_ctrl(slots: &mut [CoordSlot], cmd: ControlCmd) {
    match cmd {
        ControlCmd::AttachLoaded { alias, bundle, ticket, reply } => {
            let Some(slot) = slots.iter_mut().find(|s| s.handle.alias() == alias) else {
                let _ = reply.send(Err(format!("unknown model {alias:?}")));
                return;
            };
            let res = catch_unwind(AssertUnwindSafe(|| attach_bundle(slot, *bundle, Some(ticket))));
            match res {
                Ok(Ok(())) => {
                    let _ = reply.send(Ok(()));
                }
                Ok(Err(e)) => {
                    let _ = reply.send(Err(e.to_string()));
                }
                Err(p) => {
                    let _ = reply.send(Err(panic_payload_msg(p)));
                }
            }
        }
        ControlCmd::StartDrain { alias, reason } => {
            if let Some(slot) = slots.iter_mut().find(|s| s.handle.alias() == alias) {
                slot.draining = Some(reason);
                if let Some(rt) = slot.runtime.as_mut() {
                    // Refuse new jobs from here on (a draining model never pops its queue, so an
                    // accepted job would wait forever); a reload builds a fresh scheduler.
                    rt.sched.fail_queued_jobs(503, &format!("model {alias:?} is unloading"), true);
                }
            }
        }
    }
}

fn finalize_drained(slots: &mut [CoordSlot]) {
    for slot in slots {
        if slot.draining.is_none() {
            continue;
        }
        let still_busy = slot.runtime.as_ref().is_some_and(|rt| rt.state.has_active_slots());
        if !still_busy {
            if let Some(rt) = slot.runtime.take() {
                // The queue refuses new jobs since the drain started; answer anything still in it.
                let msg = format!("model {:?} is unloading", slot.handle.alias());
                rt.sched.fail_queued_jobs(503, &msg, true);
                drop(rt);
                crate::alloc::clear_cache();
            }
            slot.draining = None;
            slot.decode_deficit = 0;
            slot.prefill_deficit = 0;
            slot.handle.set_unloaded();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serve::ServeConfig;
    use crate::serve::router::{ModelEntryConfig, RouterConfig};

    #[test]
    fn wrr_respects_configured_weights() {
        let mut a_cfg = ModelEntryConfig::from_serve("a", None, ServeConfig::default());
        a_cfg.weight = 3;
        let mut b_cfg = ModelEntryConfig::from_serve("b", None, ServeConfig::default());
        b_cfg.weight = 1;
        let router = Router::new(RouterConfig::default(), vec![a_cfg, b_cfg]);
        let mut slots: Vec<CoordSlot> = router
            .handles()
            .into_iter()
            .map(|handle| CoordSlot {
                handle,
                runtime: None,
                draining: None,
                decode_deficit: 0,
                prefill_deficit: 0,
            })
            .collect();
        let (mut ca, mut cb) = (0usize, 0usize);
        for _ in 0..40 {
            let idx = pick_wrr(&mut slots, |_, _| true, true).unwrap();
            if idx == 0 {
                ca += 1;
            } else {
                cb += 1;
            }
        }
        assert_eq!((ca, cb), (30, 10));
    }
}
