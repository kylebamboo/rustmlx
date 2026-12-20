//! Batched greedy / grammar-constrained draft proposal for `blk.N` (split from `mtp_batch.rs`).

use super::{Qwen4MtpHead, Qwen4MtpState};
use crate::grammar::{DraftMaskPlan, GrammarDraftProbe, VocabByteTrie};
use crate::nn::LlamaModel;
use crate::{Array, Error, Result};

impl Qwen4MtpHead {
    /// Propose up to `k_per_slot[s]` greedy (optionally grammar-constrained) draft tokens across `B`
    /// slots, sharing a single `blk.N` weight read per draft step, and rewinding every `states[s]`
    /// back to its pre-draft length before returning.
    #[allow(clippy::too_many_arguments)]
    pub fn propose_draft_batch(
        &self,
        model: &LlamaModel,
        prev_hcs: &[&Array],
        anchor_tokens: &[u32],
        states: &mut [&mut Qwen4MtpState],
        stop_ids: &[u32],
        k_per_slot: &[usize],
        mut probes: Vec<Option<(&mut GrammarDraftProbe, &VocabByteTrie)>>,
    ) -> Result<Vec<Vec<u32>>> {
        let b = prev_hcs.len();
        if b == 0 {
            return Ok(Vec::new());
        }
        if b == 1 {
            if k_per_slot[0] == 0 {
                return Ok(vec![Vec::new()]);
            }
            let d = self.propose_draft_with_grammar(
                model,
                prev_hcs[0],
                anchor_tokens[0],
                states[0],
                stop_ids,
                k_per_slot[0],
                probes.pop().flatten(),
            )?;
            return Ok(vec![d]);
        }
        let k_max = k_per_slot.iter().copied().max().unwrap_or(0);
        let mut drafts: Vec<Vec<u32>> = k_per_slot.iter().map(|&k| Vec::with_capacity(k)).collect();
        if k_max == 0 {
            return Ok(drafts);
        }
        let saved_lens: Vec<usize> = states.iter().map(|s| s.len()).collect();
        let mut cur_hcs: Vec<Array> = prev_hcs.iter().map(|a| (*a).clone()).collect();
        let mut cur_toks: Vec<u32> = anchor_tokens.to_vec();
        let mut active: Vec<bool> = k_per_slot.iter().map(|&k| k > 0).collect();

        let res: Result<()> = (|| {
            for step in 0..k_max {
                let mut step_slots = Vec::new();
                let mut plans = Vec::new();
                let mut dead_end_flags = Vec::new();
                let mut logit_rows = Vec::new();
                let mut commit_state = Vec::new();
                // Prepare per-slot draft masks in parallel when >= 2 active slots hold grammar probes.
                let mut prep_plans: Vec<Option<(DraftMaskPlan, bool)>> = (0..b).map(|_| None).collect();
                let vocab_size = model.config.vocab_size;
                let probe_count = (0..b)
                    .filter(|&s| active[s] && step < k_per_slot[s] && probes[s].is_some())
                    .count();
                if probe_count >= 2 {
                    std::thread::scope(|sc| {
                        for ((s, pr), out) in probes.iter_mut().enumerate().zip(prep_plans.iter_mut()) {
                            if !active[s] || step >= k_per_slot[s] {
                                continue;
                            }
                            if let Some((probe, trie)) = pr.as_mut() {
                                sc.spawn(move || {
                                    *out = Some(match probe.prepare_draft_mask(vocab_size, trie) {
                                        Ok(p) => (p, false),
                                        Err(_) => (DraftMaskPlan::Forced(0), true),
                                    });
                                });
                            }
                        }
                    });
                }

                for s in 0..b {
                    if !active[s] || step >= k_per_slot[s] {
                        continue;
                    }
                    let (plan, dead_end) = if let Some((p, de)) = prep_plans[s].take() {
                        if de && step > 0 {
                            active[s] = false;
                            continue;
                        }
                        (p, de)
                    } else {
                        match &mut probes[s] {
                            Some((probe, trie)) => match probe.prepare_draft_mask(vocab_size, trie) {
                                Ok(p) => (p, false),
                                Err(_) => {
                                    // Grammar dead-end: deactivate this slot without failing sibling slots.
                                    // On `step == 0`, still advance `state` by the verified anchor token (`saved + 1`).
                                    if step > 0 {
                                        active[s] = false;
                                        continue;
                                    }
                                    (DraftMaskPlan::Forced(0), true)
                                }
                            },
                            None => (DraftMaskPlan::Dormant, false),
                        }
                    };
                    let will_continue = !dead_end && step + 1 < k_per_slot[s];
                    // On the final draft step (`step > 0 && !will_continue`), a grammar-`Forced(t)`
                    // slot needs no logits, no `next_hc`, and no state update — emit `t` directly
                    // without running `blk.N` for it at all!
                    if step > 0 && !will_continue && let DraftMaskPlan::Forced(t) = plan {
                        if stop_ids.contains(&t) {
                            active[s] = false;
                        } else if let Some((probe, trie)) = probes[s].as_mut()
                            && probe.accept_token(trie, t).is_err()
                        {
                            active[s] = false;
                        } else {
                            drafts[s].push(t);
                        }
                        continue;
                    }
                    if matches!(plan, DraftMaskPlan::Dormant | DraftMaskPlan::Multiple) {
                        logit_rows.push(step_slots.len());
                    }
                    commit_state.push(step == 0 || will_continue);
                    step_slots.push(s);
                    plans.push(plan);
                    dead_end_flags.push(dead_end);
                }
                if step_slots.is_empty() {
                    break;
                }
                let hc_refs: Vec<&Array> = step_slots.iter().map(|&s| &cur_hcs[s]).collect();
                let step_toks: Vec<u32> = step_slots.iter().map(|&s| cur_toks[s]).collect();
                let mut step_states = collect_mut_mtp_states(states, &step_slots)?;
                let (next_hcs, logits_opt) = self.forward_step_batch_1tok(
                    model,
                    &hc_refs,
                    &step_toks,
                    &mut step_states,
                    &logit_rows,
                    &commit_state,
                )?;

                // Evaluate all needed argmax / logits rows + committed state arrays in ONE `crate::eval`.
                let mut gpu_argmax_rows: Vec<Option<Array>> = vec![None; step_slots.len()];
                let mut full_logit_rows: Vec<Option<Array>> = vec![None; step_slots.len()];
                if let Some(ref lg) = logits_opt {
                    for (lg_i, &j) in logit_rows.iter().enumerate() {
                        let row = lg.try_slice(0, lg_i, lg_i + 1)?;
                        match plans[j] {
                            DraftMaskPlan::Dormant => gpu_argmax_rows[j] = Some(row.try_argmax(-1)?),
                            DraftMaskPlan::Multiple => {
                                gpu_argmax_rows[j] = Some(row.try_argmax(-1)?);
                                full_logit_rows[j] = Some(row);
                            }
                            DraftMaskPlan::Forced(_) => {}
                        }
                    }
                }
                {
                    let mut roots: Vec<&Array> = Vec::new();
                    for (j, &s) in step_slots.iter().enumerate() {
                        if commit_state[j] {
                            roots.extend(states[s].arrays());
                        }
                        if !dead_end_flags[j] && step + 1 < k_per_slot[s] {
                            roots.push(&next_hcs[j]);
                        }
                        if let Some(ref a) = gpu_argmax_rows[j] {
                            roots.push(a);
                        }
                        if let Some(ref r) = full_logit_rows[j] {
                            roots.push(r);
                        }
                    }
                    if !roots.is_empty() {
                        crate::eval(&roots)?;
                    }
                }

                // Fast-path: accept GPU top-1 directly when grammar-legal (0 CPU logit scan);
                // only scan CPU logits (in parallel when >= 2 slots miss) if top-1 is illegal.
                let mut masked_toks: Vec<Option<Result<u32>>> = (0..b).map(|_| None).collect();
                let mut slot_row_map: Vec<Option<&Array>> = vec![None; b];
                let mut multi_count = 0usize;
                for (j, &s) in step_slots.iter().enumerate() {
                    if !dead_end_flags[j]
                        && matches!(plans[j], DraftMaskPlan::Multiple)
                        && let Some(ref row) = full_logit_rows[j]
                    {
                        if let Some(ref am) = gpu_argmax_rows[j]
                            && let Ok(bits) = am.to_bits()
                            && let Some(&top1) = bits.first()
                            && let Some((probe, _)) = probes[s].as_ref()
                            && probe.is_token_allowed(top1)
                        {
                            masked_toks[s] = Some(Ok(top1));
                            continue;
                        }
                        slot_row_map[s] = Some(row);
                        multi_count += 1;
                    }
                }
                if multi_count >= 2 {
                    std::thread::scope(|sc| {
                        for ((pr, row_opt), out) in
                            probes.iter_mut().zip(slot_row_map.iter()).zip(masked_toks.iter_mut())
                        {
                            if let (Some((probe, _)), Some(row)) = (pr.as_mut(), *row_opt) {
                                sc.spawn(move || {
                                    *out = Some(probe.masked_argmax_evaluated(row));
                                });
                            }
                        }
                    });
                }

                for ((j, &s), (plan, next_hc)) in step_slots.iter().enumerate().zip(plans.into_iter().zip(next_hcs)) {
                    if dead_end_flags[j] {
                        active[s] = false;
                        continue;
                    }
                    let next_tok = match plan {
                        DraftMaskPlan::Forced(t) => t,
                        DraftMaskPlan::Dormant => {
                            let am = gpu_argmax_rows[j]
                                .as_ref()
                                .ok_or_else(|| Error::Internal("missing draft argmax".into()))?;
                            am.to_bits()?.first().copied().ok_or_else(|| Error::Internal("empty draft argmax".into()))?
                        }
                        DraftMaskPlan::Multiple => {
                            if let Some(res_tok) = masked_toks[s].take() {
                                res_tok?
                            } else {
                                let row = full_logit_rows[j]
                                    .as_ref()
                                    .ok_or_else(|| Error::Internal("missing draft logits".into()))?;
                                let (probe, _) = probes[s]
                                    .as_mut()
                                    .ok_or_else(|| Error::Internal("missing grammar probe".into()))?;
                                probe.masked_argmax_evaluated(row)?
                            }
                        }
                    };
                    if stop_ids.contains(&next_tok) {
                        active[s] = false;
                        continue;
                    }
                    if let Some((probe, trie)) = probes[s].as_mut()
                        && probe.accept_token(trie, next_tok).is_err()
                    {
                        active[s] = false;
                        continue;
                    }
                    drafts[s].push(next_tok);
                    cur_hcs[s] = next_hc;
                    cur_toks[s] = next_tok;
                }
            }
            Ok(())
        })();

        match res {
            Ok(()) => {
                // Keep `state.len` strictly at `saved + 1` (anchor token committed), matching
                // `propose_draft_with_grammar`: any chained `d_1..` cells will be overwritten with
                // true main-decoder `res_hc` once verified.
                for ((st, saved), &k) in states.iter_mut().zip(saved_lens).zip(k_per_slot) {
                    if k > 0 {
                        st.truncate(saved + 1);
                    }
                }
                Ok(drafts)
            }
            Err(e) => {
                for (st, saved) in states.iter_mut().zip(saved_lens) {
                    st.truncate(saved);
                }
                Err(e)
            }
        }
    }
}

fn collect_mut_mtp_states<'a>(
    states: &'a mut [&mut Qwen4MtpState],
    indices: &[usize],
) -> Result<Vec<&'a mut Qwen4MtpState>> {
    let mut out = Vec::with_capacity(indices.len());
    let (mut rest, mut offset) = (states, 0usize);
    for &idx in indices {
        if idx < offset || idx - offset >= rest.len() {
            return Err(Error::Internal("mtp batch indices not strictly sorted".into()));
        }
        let (_, tail) = rest.split_at_mut(idx - offset);
        let (head, next_rest) = tail
            .split_first_mut()
            .ok_or_else(|| Error::Internal("mtp batch empty tail".into()))?;
        out.push(&mut **head);
        rest = next_rest;
        offset = idx + 1;
    }
    Ok(out)
}
