//! Slot prefix-anchor planning, O(1) prefix rewind, and longest-prefix slot selection for
//! `rustmlx serve`.

use super::{
    AnchorKind, EngineSlot, MIN_LEARNED_PREFIX_TOKENS, PrefixAnchor, ReusePlan, common_prefix_len,
};
use crate::kvcache::KvCacheConfig;
use crate::nn::LlamaModel;
use crate::Result;
use crate::serve::engine::GenerationJob;

pub(in crate::serve) fn plan_slot_reuse(
    slot: &EngineSlot,
    job: &GenerationJob,
    allow_prefix_reuse: bool,
) -> ReusePlan {
    if !allow_prefix_reuse
        || !job.cache_prompt
        || job.prompt_tokens.len() <= 1
        || slot.cached_tokens.is_empty()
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
                // When multiple idle slots tie on effective reuse `eff_n`, prefer the slot that
                // discards the FEWEST cached tokens (`wasted`: only trailing tokens beyond `slot_n`
                // when `slot` already holds `eff_n` natively in-place, else all of `cached_tokens`
                // if importing from `RadixPrefixCache` would overwrite `slot`), then prefer
                // native in-place reuse (`slot_n >= radix_reuse`) to avoid unnecessary CoW forks.
                let native = u8::from(slot_n > 0 && slot_n >= radix_reuse);
                let wasted = if native != 0 {
                    s.cached_tokens.len().saturating_sub(slot_n)
                } else {
                    s.cached_tokens.len()
                };
                Some((
                    i,
                    tier,
                    std::cmp::Reverse(wasted),
                    native,
                    lcp,
                    s.last_used,
                ))
            })
            .max_by_key(|&(_, tier, keep_short, native, lcp, lu)| {
                (tier, keep_short, native, lcp, std::cmp::Reverse(lu))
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
