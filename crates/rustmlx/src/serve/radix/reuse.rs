//! Slot prefix-anchor planning, O(1) prefix rewind, and longest-prefix slot selection for
//! `rustmlx serve`.

use super::{
    ActiveJob, AnchorKind, EngineSlot, MIN_LEARNED_PREFIX_TOKENS, PrefixAnchor, RadixPrefixCache, ReusePlan,
    common_prefix_len,
};
use crate::kvcache::{KvCacheConfig, KvSharedPrefix};
use crate::nn::LlamaModel;
use super::cache::SharedMtpPrefix;
use crate::serve::engine::GenerationJob;
use crate::Result;

/// Import a `RadixPrefixCache` CoW prefix (and optional MTP state/hidden anchor) into `slot`.
/// Restores full hybrid/recurrent state (GDN, N-gram PLE history, QSA KV, MTP) atomically.
/// A partial (stateless) hit brings the entry's MTP state cut to the hit without the last hidden
/// state; [`resume_mtp`] re-derives it.
pub(in crate::serve) fn import_radix_hit_into_slot(
    slot: &mut EngineSlot,
    prompt_tokens: &[u32],
    rn: usize,
    shared_pfx: &KvSharedPrefix,
    shared_mtp: SharedMtpPrefix,
) -> Result<usize> {
    slot.cache.import_shared_prefix(shared_pfx)?;
    slot.cache.qwen4_capture_res_hc = slot.mtp_state.is_some();
    if slot.mtp_state.is_some() {
        match shared_mtp {
            Some((ms, lhc)) => {
                slot.mtp_state = Some(ms);
                slot.mtp_last_hc = lhc;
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
    slot.cached_tokens.extend_from_slice(&prompt_tokens[..rn]);
    slot.system_anchor = None;
    slot.shared_anchor = Some(PrefixAnchor {
        tokens: prompt_tokens[..rn].to_vec(),
        snap: shared_pfx.snapshot().clone(),
        mtp_last_hc: slot.mtp_last_hc.clone(),
    });
    slot.body_anchor = None;
    slot.prompt_anchor = None;
    Ok(rn)
}

/// Re-derive a slot's MTP drafting state after a prefix rewind left it without the hidden state
/// of the last cached position (a partial prefix reuse or partial radix hit on a stateless cache)
/// or dropped the deep MTP blocks' carried rows. The last `B` cached tokens (`B` = MTP blocks) are
/// cut from the KV cache and run through the main model again (base model only: the slot must
/// hold adapter-free KV), and the MTP state is re-populated from the recovered hidden states.
/// Where that is not possible (recurrent caches, adapters) a state without its hidden is cleared,
/// as before. On a forward error the slot is left consistent (cache, tokens, cleared MTP state).
pub(in crate::serve) fn resume_mtp(model: &LlamaModel, slot: &mut EngineSlot) -> Result<()> {
    let EngineSlot { cache, mtp_state, mtp_last_hc, cached_tokens, lora, shared_anchor, .. } = slot;
    let Some(ms) = mtp_state.as_mut() else { return Ok(()) };
    let n = cached_tokens.len();
    let have_hc = mtp_last_hc.is_some() && ms.len() + 1 == n;
    if n == 0 || (have_hc && !ms.needs_rebuild()) {
        return Ok(());
    }
    let head = model.mtp_head().filter(|_| model.adapter.is_none());
    let start = n.saturating_sub(ms.num_blocks());
    let rerun = head.filter(|_| lora.key.is_empty() && !cache.has_recurrent_state() && cache.len() == n);
    let Some(head) = rerun.filter(|_| ms.rewind_for_rebuild(start)) else {
        if !have_hc {
            ms.clear();
            *mtp_last_hc = None;
        }
        return Ok(());
    };
    *mtp_last_hc = None;
    let tail = cached_tokens[start..n].to_vec();
    let res = (|| -> Result<crate::Array> {
        cache.truncate_stateless(start)?;
        cache.set_mtp_capture(true);
        let _logits = model.forward(&tail, cache, true)?;
        let h = cache
            .take_mtp_hidden()
            .ok_or_else(|| crate::Error::Internal("MTP resume: forward captured no hidden state".into()))?;
        let last = head.advance_prefill_chunk(model, None, &h, &tail, ms)?;
        let mut roots = cache.arrays();
        roots.extend(ms.arrays());
        roots.push(&last);
        crate::eval(&roots)?;
        Ok(last)
    })();
    match res {
        Ok(last) => {
            if let Some(a) = shared_anchor.as_mut().filter(|a| a.tokens.len() == n) {
                a.mtp_last_hc = Some(last.clone());
            }
            *mtp_last_hc = Some(last);
            Ok(())
        }
        Err(e) => {
            cached_tokens.truncate(cache.len());
            ms.clear();
            Err(e)
        }
    }
}

/// Late-bind a shared prefix published into `radix` by an earlier sibling slot (e.g. slot 0 in a
/// concurrent cold `B > 1` wave) right before a cold slot runs its first prefill chunk.
pub(in crate::serve) fn late_bind_radix_prefix(
    model: &LlamaModel,
    radix: &mut RadixPrefixCache,
    clock: u64,
    slot: &mut EngineSlot,
    act: &mut ActiveJob,
    allow_prefix_reuse: bool,
) -> Option<usize> {
    let prompt_len = act.job.prompt_tokens.len();
    if act.prefill_pos != 0
        || act.reused_tokens != 0
        || !allow_prefix_reuse
        || !act.job.cache_prompt
        || prompt_len <= 1
    {
        return None;
    }
    let (rn, shared_pfx, shared_mtp) = radix.lookup(&act.job.prompt_tokens, prompt_len - 1, clock, &act.job.lora)?;
    if rn == 0 {
        return None;
    }
    import_radix_hit_into_slot(slot, &act.job.prompt_tokens, rn, &shared_pfx, shared_mtp).ok()?;
    if let Err(e) = resume_mtp(model, slot) {
        eprintln!("[slot {}] req #{}: MTP resume failed: {e}", slot.id, act.job.req_id);
        if let Some(ms) = slot.mtp_state.as_mut() {
            ms.clear();
        }
        slot.mtp_last_hc = None;
    }
    let rn = slot.cached_tokens.len();
    if rn == 0 {
        return None;
    }
    act.reused_tokens = rn;
    act.prefill_pos = rn;
    for anch in [
        &mut act.sys_anchor_at,
        &mut act.shared_anchor_at,
        &mut act.body_anchor_at,
        &mut act.prompt_anchor_at,
    ] {
        if anch.is_some_and(|n| n <= rn) {
            *anch = None;
        }
    }
    eprintln!(
        "[slot {}] req #{}: late-bound radix prefix ({rn} tokens)",
        slot.id, act.job.req_id
    );
    Some(rn)
}

/// Longest common prefix between `prompt` and any peer prompt (capped at `max_reuse`).
pub(in crate::serve) fn peer_prefix_lcp(
    prompt: &[u32],
    max_reuse: usize,
    peer_prompts: &[Vec<u32>],
    self_idx: usize,
    slots: &[EngineSlot],
) -> usize {
    let mut best = 0usize;
    for (i, other) in peer_prompts.iter().enumerate() {
        if i != self_idx {
            best = best.max(common_prefix_len(prompt, other).min(max_reuse));
        }
    }
    for s in slots {
        if let Some(a) = s.active.as_ref() {
            best = best.max(common_prefix_len(prompt, &a.job.prompt_tokens).min(max_reuse));
        }
    }
    if best >= MIN_LEARNED_PREFIX_TOKENS { best } else { 0 }
}

pub(in crate::serve) fn plan_slot_reuse(
    slot: &EngineSlot,
    job: &GenerationJob,
    allow_prefix_reuse: bool,
) -> ReusePlan {
    if !allow_prefix_reuse
        || !job.cache_prompt
        || job.prompt_tokens.len() <= 1
        || slot.cached_tokens.is_empty()
        || slot.lora.key != job.lora
    {
        return ReusePlan::Fresh;
    }
    let max_reuse = job.prompt_tokens.len() - 1;
    if slot.cached_tokens.len() <= max_reuse && job.prompt_tokens.starts_with(&slot.cached_tokens) {
        return ReusePlan::Continue(slot.cached_tokens.len());
    }
    if !slot.cache.has_recurrent_state() {
        let lcp = common_prefix_len(&slot.cached_tokens, &job.prompt_tokens).min(max_reuse);
        return if lcp > 0 {
            ReusePlan::TruncateStateless(lcp)
        } else {
            ReusePlan::Fresh
        };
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
        slot.prompt_anchor
            .as_ref()
            .and_then(valid_anchor)
            .map(|n| (n, AnchorKind::Prompt)),
        slot.body_anchor
            .as_ref()
            .and_then(valid_anchor)
            .map(|n| (n, AnchorKind::Body)),
        slot.shared_anchor
            .as_ref()
            .and_then(valid_anchor)
            .map(|n| (n, AnchorKind::Shared)),
        slot.system_anchor
            .as_ref()
            .and_then(valid_anchor)
            .map(|n| (n, AnchorKind::System)),
    ]
    .into_iter()
    .flatten()
    .max_by_key(|&(n, _)| n);
    match best {
        Some((n, kind)) => ReusePlan::RestoreAnchor(kind, n),
        None => ReusePlan::Fresh,
    }
}

pub(in crate::serve) fn apply_reuse_plan(
    model: &LlamaModel,
    kv_cfg: KvCacheConfig,
    slot: &mut EngineSlot,
    plan: ReusePlan,
) -> Result<usize> {
    let reused = match plan {
        ReusePlan::Continue(n) => {
            if let Some(ms) = slot.mtp_state.as_mut() {
                ms.truncate(n.saturating_sub(1));
            }
            n
        }
        ReusePlan::TruncateStateless(n) => {
            if slot.cache.truncate_stateless(n).is_ok() {
                slot.cached_tokens.truncate(n);
                if let Some(ms) = slot.mtp_state.as_mut() {
                    ms.truncate(n.saturating_sub(1));
                }
                slot.mtp_last_hc = None;
                n
            } else {
                slot.cache = model.new_cache_with(kv_cfg)?;
                slot.cache.qwen4_capture_res_hc = slot.mtp_state.is_some();
                if let Some(ms) = slot.mtp_state.as_mut() {
                    ms.clear();
                }
                slot.mtp_last_hc = None;
                slot.cached_tokens.clear();
                0
            }
        }
        ReusePlan::RestoreAnchor(kind, n) => {
            let anch = match kind {
                AnchorKind::System => slot.system_anchor.as_ref().cloned(),
                AnchorKind::Shared => slot.shared_anchor.as_ref().cloned(),
                AnchorKind::Body => slot.body_anchor.as_ref().cloned(),
                AnchorKind::Prompt => slot.prompt_anchor.as_ref().cloned(),
            };
            if let Some(an) = anch
                && slot.cache.restore_prefix(&an.snap).is_ok()
            {
                slot.cached_tokens.truncate(n);
                if let Some(ms) = slot.mtp_state.as_mut() {
                    ms.truncate(n.saturating_sub(1));
                }
                slot.mtp_last_hc = an.mtp_last_hc;
                n
            } else {
                slot.cache = model.new_cache_with(kv_cfg)?;
                slot.cache.qwen4_capture_res_hc = slot.mtp_state.is_some();
                if let Some(ms) = slot.mtp_state.as_mut() {
                    ms.clear();
                }
                slot.mtp_last_hc = None;
                slot.cached_tokens.clear();
                0
            }
        }
        ReusePlan::Fresh => {
            if !slot.cached_tokens.is_empty() || !slot.cache.is_empty() {
                slot.cache = model.new_cache_with(kv_cfg)?;
                slot.cache.qwen4_capture_res_hc = slot.mtp_state.is_some();
                if let Some(ms) = slot.mtp_state.as_mut() {
                    ms.clear();
                }
                slot.mtp_last_hc = None;
                slot.cached_tokens.clear();
            }
            0
        }
    };
    for anch in [
        &mut slot.system_anchor,
        &mut slot.shared_anchor,
        &mut slot.body_anchor,
        &mut slot.prompt_anchor,
    ] {
        if anch
            .as_ref()
            .is_some_and(|a| a.tokens.len() > reused || !slot.cached_tokens.starts_with(&a.tokens))
        {
            *anch = None;
        }
    }
    Ok(reused)
}

pub(in crate::serve) fn select_idle_slot(
    slots: &[EngineSlot],
    job: &GenerationJob,
    allow_prefix_reuse: bool,
    radix_reuse: usize,
) -> Option<usize> {
    if allow_prefix_reuse && job.cache_prompt && job.prompt_tokens.len() > 1 {
        let max_reuse = job.prompt_tokens.len() - 1;
        let best_prefix = slots
            .iter()
            .enumerate()
            .filter(|(_, s)| s.active.is_none())
            .filter_map(|(i, s)| {
                let slot_n = plan_slot_reuse(s, job, true).tokens();
                let eff_n = slot_n.max(radix_reuse);
                let lcp = common_prefix_len(&s.cached_tokens, &job.prompt_tokens).min(max_reuse);
                let tier = if eff_n > 0 {
                    (2u8, eff_n)
                } else if lcp >= MIN_LEARNED_PREFIX_TOKENS {
                    (1u8, lcp)
                } else {
                    return None;
                };
                // When multiple idle slots tie on effective reuse `eff_n`, prefer native in-place
                // reuse (`slot_n >= radix_reuse`) first so the slot rewinds in O(1) without any
                // cross-slot CoW buffer fork or evicting another idle slot's unrelated prompt,
                // then break remaining ties by discarding the FEWEST cached tokens (`wasted`).
                let native = u8::from(slot_n > 0 && slot_n >= radix_reuse);
                let wasted = if native != 0 {
                    s.cached_tokens.len().saturating_sub(slot_n)
                } else {
                    s.cached_tokens.len()
                };
                Some((
                    i,
                    tier,
                    native,
                    std::cmp::Reverse(wasted),
                    lcp,
                    s.last_used,
                ))
            })
            .max_by_key(|&(_, tier, native, keep_short, lcp, lu)| {
                (tier, native, keep_short, lcp, std::cmp::Reverse(lu))
            })
            .map(|(i, _, _, _, _, _)| i);
        if best_prefix.is_some() {
            return best_prefix;
        }
    }
    slots
        .iter()
        .enumerate()
        .filter(|(_, s)| s.active.is_none())
        .min_by_key(|(_, s)| (!s.cached_tokens.is_empty(), s.cached_tokens.len(), s.last_used))
        .map(|(i, _)| i)
}
