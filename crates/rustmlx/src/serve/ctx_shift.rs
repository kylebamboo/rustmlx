//! `--context-shift` / `--keep N` for `rustmlx serve` (llama.cpp semantics, default off).
//!
//! - A prompt of `ctx_size` tokens or more is truncated to its first `n_keep` tokens plus a tail
//!   (whole blocks of `(ctx_size - n_keep) / 2` tokens are erased after the kept head) instead of
//!   being refused, and `max_tokens` is no longer capped at `ctx_size - prompt`.
//! - When a decoding slot's cache reaches `ctx_size` (less the speculative margin), half of the
//!   tokens after the first `n_keep` are discarded ([`crate::kvcache::KvCache::shift_context`]
//!   re-rotates the kept keys) and generation continues.
//! - A shifted slot's later rows no longer equal a fresh prefill of its tokens, so it publishes
//!   no prefix anchors and is cut back to `n_keep` rows before any later reuse or save.

use super::radix::EngineSlot;
use super::spec::MAX_SERVE_DRAFT;
use super::slot_store::PersistConfig;
use crate::nn::LlamaModel;

/// Positions kept free below `ctx_size` for one decode step plus its speculative drafts (draft
/// model / n-gram drafts are capped at `MAX_SERVE_DRAFT`; Qwen4 MTP drafts at most 3).
const SHIFT_MARGIN: usize = 1 + MAX_SERVE_DRAFT;

fn keep_for(cfg: &PersistConfig, prompt_len: usize) -> usize {
    usize::try_from(cfg.n_keep).unwrap_or(prompt_len)
}

/// Fit `tokens` into `ctx_size` (see the module docs). `Err` when it does not fit and context
/// shift is off (the caller's usual `context_length_exceeded`).
pub(crate) fn fit_prompt(tokens: Vec<u32>, ctx_size: usize, cfg: &PersistConfig) -> std::result::Result<Vec<u32>, Vec<u32>> {
    if tokens.len() < ctx_size {
        return Ok(tokens);
    }
    if !cfg.context_shift || ctx_size < 8 {
        return Err(tokens);
    }
    let n_keep = keep_for(cfg, tokens.len()).min(ctx_size / 2);
    let block = ((ctx_size - n_keep) / 2).max(1);
    let erased = (tokens.len() - n_keep - block) / block;
    let cut = n_keep + erased * block;
    let mut out = tokens[..n_keep].to_vec();
    out.extend_from_slice(&tokens[cut..]);
    eprintln!("context shift: prompt truncated from {} to {} tokens (n_keep={n_keep})", tokens.len(), out.len());
    Ok(out)
}

/// The completion budget for a prompt of `prompt_len` tokens.
pub(crate) fn max_new_budget(requested: usize, prompt_len: usize, ctx_size: usize, cfg: &PersistConfig) -> usize {
    if cfg.context_shift { requested } else { requested.min(ctx_size.saturating_sub(prompt_len)) }
}

/// Shift every decoding slot about to outgrow `ctx_size`.
pub(super) fn shift_full_slots(model: &LlamaModel, ctx_size: usize, cfg: &PersistConfig, slots: &mut [EngineSlot]) {
    if !cfg.context_shift {
        return;
    }
    for slot in slots.iter_mut() {
        let Some(act) = slot.active.as_ref() else { continue };
        let prompt_len = act.job.prompt_tokens.len();
        let len = slot.cache.len();
        if act.prefill_pos < prompt_len || len + SHIFT_MARGIN <= ctx_size {
            continue;
        }
        let n_keep = keep_for(cfg, prompt_len).min(ctx_size / 2).min(len);
        let n_discard = (len - n_keep) / 2;
        if n_discard == 0 {
            continue;
        }
        match slot.cache.shift_context(model, n_keep, n_discard) {
            Ok(()) => {
                slot.cached_tokens.drain(n_keep..n_keep + n_discard);
                slot.shifted_keep = Some(slot.shifted_keep.map_or(n_keep, |k| k.min(n_keep)));
                slot.system_anchor = None;
                slot.shared_anchor = None;
                slot.body_anchor = None;
                slot.prompt_anchor = None;
                eprintln!("[slot {}] context shift: kept {n_keep}, discarded {n_discard} of {len} tokens", slot.id);
            }
            Err(e) => eprintln!("[slot {}] context shift failed: {e}", slot.id),
        }
    }
}

/// Cut a shifted, idle slot back to the rows that still match a fresh prefill.
pub(super) fn sanitize_slot(slot: &mut EngineSlot) {
    let Some(k) = slot.shifted_keep.take() else { return };
    if slot.cache.truncate_stateless(k).is_ok() {
        slot.cached_tokens.truncate(k);
    } else {
        slot.cached_tokens.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn truncation_keeps_head_and_tail_within_ctx() {
        let cfg = PersistConfig { context_shift: true, n_keep: 4, ..PersistConfig::default() };
        let toks: Vec<u32> = (0..100).collect();
        let out = fit_prompt(toks.clone(), 32, &cfg).unwrap();
        assert!(out.len() < 32, "{}", out.len());
        assert_eq!(&out[..4], &[0, 1, 2, 3]);
        assert_eq!(out.last(), Some(&99));
        assert_eq!(fit_prompt(toks.clone(), 32, &PersistConfig::default()).unwrap_err().len(), 100);
        assert_eq!(fit_prompt(toks[..10].to_vec(), 32, &PersistConfig::default()).unwrap().len(), 10);
        assert_eq!(max_new_budget(500, 10, 32, &cfg), 500);
        assert_eq!(max_new_budget(500, 10, 32, &PersistConfig::default()), 22);
    }
}
