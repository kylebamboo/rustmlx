//! Schema- and grammar-aware Qwen4 NextN / Multi-Token Prediction (`blk.N`) draft proposal
//! (`docs/FP_CONTRACT_QWEN4.md` §5, `docs/FP_CONTRACT_GRAMMAR_MASK.md`).
//!
//! Verification always runs through the main decoder's `sample_chain` + committed
//! [`crate::grammar::GrammarSession`], so speculative drafting is strictly 0-ULP lossless
//! regardless of draft depth `K`. Constraining `blk.N`'s greedy argmax with [`GrammarDraftProbe`]
//! prevents proposing grammar-illegal JSON tokens and fast-forwards deterministic schema-forced
//! suffix runs (`": "`, `",\n  "`, required keys) without evaluating `blk.N`'s 248k-row `lm_head`.

use super::{Qwen4MtpHead, Qwen4MtpState};
use crate::grammar::{GrammarDraftProbe, VocabByteTrie};
pub use crate::mtp::{DraftPolicy, DraftSampling, MtpRequestStats};
use crate::mtp::{PickedDraft, note_forced_token, pick_draft_token_with_arrays};
use crate::nn::LlamaModel;
use crate::random::SamplerState;
use crate::{Array, Error, Result};

fn pick_draft_token(
    state: &Qwen4MtpState,
    cur_hc: &Array,
    logits: &Array,
    grammar: &mut Option<(&mut GrammarDraftProbe<'_>, &VocabByteTrie)>,
    sampling: Option<&DraftSampling<'_>>,
    local_state: &mut Option<SamplerState>,
    draft_offset: usize,
) -> Result<PickedDraft> {
    pick_draft_token_with_arrays(
        state.arrays(),
        cur_hc,
        logits,
        grammar,
        sampling,
        local_state,
        draft_offset,
    )
}

impl Qwen4MtpHead {
    /// Propose up to `max_draft` greedy draft tokens after `verified_tok` (`res_hc_last`: `[1, 1, H_c, D]`
    /// from main-decoder position `L - 1`, committing cell `L - 1` into `state` so `state.len()`
    /// advances to `L`, and restoring `state.truncate(L)` after any chained `k >= 2` step).
    pub fn propose_draft(
        &self,
        model: &LlamaModel,
        res_hc_last: &Array,
        verified_tok: u32,
        state: &mut Qwen4MtpState,
        stop_ids: &[u32],
        max_draft: usize,
    ) -> Result<Vec<u32>> {
        self.propose_draft_with_grammar(
            model,
            res_hc_last,
            verified_tok,
            state,
            stop_ids,
            max_draft,
            None,
        )
    }

    /// As [`Qwen4MtpHead::propose_draft`], constraining each MTP step against an optional
    /// ephemeral [`GrammarDraftProbe`] (`json_object`, `json_schema`, or GBNF) and auto-appending
    /// deterministic grammar-forced runs without evaluating `blk.N`'s `hc_head + lm_head`.
    #[allow(clippy::too_many_arguments)]
    pub fn propose_draft_with_grammar(
        &self,
        model: &LlamaModel,
        res_hc_last: &Array,
        verified_tok: u32,
        state: &mut Qwen4MtpState,
        stop_ids: &[u32],
        max_draft: usize,
        grammar: Option<(&mut GrammarDraftProbe<'_>, &VocabByteTrie)>,
    ) -> Result<Vec<u32>> {
        self.propose_draft_with_sampling(
            model,
            res_hc_last,
            verified_tok,
            state,
            stop_ids,
            max_draft,
            grammar,
            None,
        )
    }

    /// As [`Qwen4MtpHead::propose_draft_with_grammar`], optionally coupling stochastic draft
    /// sampling (`temperature > 0`) to the target verifier's exact Philox step key (`DraftSampling`).
    #[allow(clippy::too_many_arguments)]
    pub fn propose_draft_with_sampling(
        &self,
        model: &LlamaModel,
        res_hc_last: &Array,
        verified_tok: u32,
        state: &mut Qwen4MtpState,
        stop_ids: &[u32],
        max_draft: usize,
        mut grammar: Option<(&mut GrammarDraftProbe<'_>, &VocabByteTrie)>,
        sampling: Option<&DraftSampling<'_>>,
    ) -> Result<Vec<u32>> {
        if max_draft == 0 {
            self.populate_state_only(model, res_hc_last, &[verified_tok], state)?;
            crate::eval(&state.arrays())?;
            return Ok(Vec::new());
        }

        let mut local_state = sampling
            .filter(|ds| ds.params.temperature > 0.0)
            .map(|ds| {
                if ds.params.uses_history() || ds.params.mirostat == 2 {
                    ds.state.clone()
                } else {
                    SamplerState::new(ds.params, crate::random::DryBreakers::default(), &[])
                }
            });
        let mut draft = Vec::with_capacity(max_draft);
        let mut prefix_stopped = false;
        if let Some((probe, trie)) = grammar.as_mut()
            && let Ok(forced) = probe.peek_forced_run(trie, max_draft)
        {
            for ftok in forced {
                if stop_ids.contains(&ftok) {
                    prefix_stopped = true;
                    break;
                }
                if probe.accept_token(trie, ftok).is_err() {
                    prefix_stopped = true;
                    break;
                }
                note_forced_token(sampling, &mut local_state, ftok);
                draft.push(ftok);
            }
        }
        if draft.len() >= max_draft || prefix_stopped {
            self.populate_state_only(model, res_hc_last, &[verified_tok], state)?;
            crate::eval(&state.arrays())?;
            return Ok(draft);
        }

        let mut unfed_idx = 0usize;
        let (mut cur_hc, verified_mtp_len) = if draft.is_empty() {
            let (hc0, logits_opt) =
                self.forward_step(model, res_hc_last, &[verified_tok], Some(state), true)?;
            let vlen = state.len();
            let logits =
                logits_opt.ok_or_else(|| Error::Internal("MTP missing draft logits".into()))?;
            let PickedDraft::Token(d1) = pick_draft_token(
                state,
                &hc0,
                &logits,
                &mut grammar,
                sampling,
                &mut local_state,
                draft.len(),
            )?
            else {
                state.truncate(vlen);
                return Ok(draft);
            };
            if stop_ids.contains(&d1) {
                state.truncate(vlen);
                return Ok(draft);
            }
            if let Some((probe, trie)) = grammar.as_mut()
                && probe.accept_token(trie, d1).is_err()
            {
                state.truncate(vlen);
                return Ok(draft);
            }
            draft.push(d1);
            (hc0, vlen)
        } else {
            let (hc0, _) =
                self.forward_step(model, res_hc_last, &[verified_tok], Some(state), false)?;
            let vlen = state.len();
            let mut roots = state.arrays();
            roots.push(&hc0);
            crate::eval(&roots)?;
            (hc0, vlen)
        };

        while draft.len() < max_draft {
            if let Some((probe, trie)) = grammar.as_mut()
                && let Ok(forced) = probe.peek_forced_run(trie, max_draft - draft.len())
                && !forced.is_empty()
            {
                let mut hit_stop = false;
                for ftok in forced {
                    if stop_ids.contains(&ftok) || probe.accept_token(trie, ftok).is_err() {
                        hit_stop = true;
                        break;
                    }
                    note_forced_token(sampling, &mut local_state, ftok);
                    draft.push(ftok);
                }
                if hit_stop || draft.len() >= max_draft {
                    break;
                }
            }
            while unfed_idx + 1 < draft.len() {
                let (nhc, _) =
                    self.forward_step(model, &cur_hc, &[draft[unfed_idx]], Some(state), false)?;
                cur_hc = nhc;
                unfed_idx += 1;
            }
            let prev_d = draft[unfed_idx];
            let (next_hc, l_opt) =
                self.forward_step(model, &cur_hc, &[prev_d], Some(state), true)?;
            unfed_idx += 1;
            let l =
                l_opt.ok_or_else(|| Error::Internal("MTP missing chained draft logits".into()))?;
            let PickedDraft::Token(dk) = pick_draft_token(
                state,
                &next_hc,
                &l,
                &mut grammar,
                sampling,
                &mut local_state,
                draft.len(),
            )?
            else {
                break;
            };
            cur_hc = next_hc;
            if stop_ids.contains(&dk) {
                break;
            }
            if let Some((probe, trie)) = grammar.as_mut()
                && probe.accept_token(trie, dk).is_err()
            {
                break;
            }
            draft.push(dk);
        }

        // Keep `state.len` strictly at `verified_mtp_len` (`L`); any chained `d_1..` cells will be
        // overwritten with true main-decoder `res_hc` once verified.
        state.truncate(verified_mtp_len);
        Ok(draft)
    }
}

#[cfg(test)]
mod tests {
    use super::{DraftPolicy, MtpRequestStats};

    #[test]
    fn adaptive_draft_policy_keeps_temp03_and_strict_json_greedy() {
        let pol = DraftPolicy::default();
        // temp=0.3 (strict JSON or unconstrained) MUST stay greedy to avoid draft-head entropy tax.
        assert!(!pol.use_stochastic(0.0, false, None));
        assert!(!pol.use_stochastic(f32::NAN, false, None));
        assert!(!pol.use_stochastic(f32::INFINITY, false, None));
        assert!(!DraftPolicy::CoupledStochastic.use_stochastic(f32::NAN, false, None));
        assert!(!pol.use_stochastic(0.3, false, None));
        assert!(!pol.use_stochastic(0.3, true, Some(0.90)));
        // Active tight grammar stays greedy even at higher temperature.
        assert!(!pol.use_stochastic(0.8, true, Some(0.90)));
        // High temp + dormant grammar enables stochastic drafting while acceptance stays healthy,
        // and auto-reverts to greedy if acceptance drops below min_accept_rate.
        assert!(pol.use_stochastic(0.8, false, None));
        assert!(pol.use_stochastic(0.8, false, Some(0.65)));
        assert!(!pol.use_stochastic(0.8, false, Some(0.40)));
        assert!(!DraftPolicy::Greedy.use_stochastic(0.9, false, Some(0.99)));
        assert!(DraftPolicy::CoupledStochastic.use_stochastic(0.3, true, Some(0.1)));
    }

    #[test]
    fn mtp_request_stats_formats_acceptance_even_when_greedy() {
        let mut st = MtpRequestStats::default();
        assert_eq!(st.accept_rate(), None);
        assert!(st.log_suffix().is_empty());
        st.proposed = 12;
        st.accepted = 9;
        st.draft_steps = 4;
        st.forced_tokens = 15;
        assert_eq!(st.accept_rate(), Some(0.75));
        assert!(st.log_suffix().contains("mtp=9/12 (75.0%, steps=4, forced=15)"));
    }
}
