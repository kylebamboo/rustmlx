//! External draft-model proposer for `serve --draft-model`: syncs each slot's draft KV with the
//! target history, then drafts up to `k_max` tokens per slot, batching all slots' draft steps into
//! one ragged draft forward per step.

use super::{SlotDraftState, SpecCtx};
use crate::grammar::{DraftMaskPlan, GrammarDraftProbe, GrammarSession, VocabByteTrie};
use crate::nn::{KvCache, LlamaModel};
use crate::random::{Key, SamplerChainParams, SamplerState, sample_chain};
use crate::serve::radix::{ActiveJob, common_prefix_len};
use crate::{Array, BinaryOp, Dtype, Error, Result};

/// History longer than this is re-fed to the draft model in its own (chunked) forward before the
/// batched draft steps, so a cold prompt catch-up never inflates the ragged batch.
const CATCHUP_INLINE_MAX: usize = 32;

/// Coupled stochastic drafting context: the draft samples with the verifier's exact Philox key.
struct CoupledSampling<'s> {
    params: &'s SamplerChainParams,
    state: SamplerState,
    seed: u64,
    base_step: usize,
}

/// One slot's drafting request.
pub(in crate::serve) struct DraftLane<'s> {
    ds: &'s mut SlotDraftState,
    req_id: u64,
    history: std::borrow::Cow<'s, [u32]>,
    sampled: u32,
    k_max: usize,
    probe: Option<GrammarDraftProbe<'s>>,
    sampling: Option<CoupledSampling<'s>>,
    next_in: Vec<u32>,
    out: Vec<u32>,
    live: bool,
    /// Its catch-up succeeded this call (a drafted lane clears its strike).
    synced: bool,
}

impl<'s> DraftLane<'s> {
    /// `history` is the target KV token history (`slot.cached_tokens`), `sampled` the un-fed tip.
    /// Image rows (media ids) become `media_placeholder` in the draft's context.
    pub(in crate::serve) fn new(
        ds: &'s mut SlotDraftState, history: &'s [u32], act: &'s mut ActiveJob, sampled: u32, k_max: usize,
        media_placeholder: Option<u32>,
    ) -> Self {
        let history = crate::vision::media::with_placeholder(history, media_placeholder);
        let ActiveJob { job, grammar_session, sampler, completion_tokens, spec_stats, .. } = act;
        let grammar_on = grammar_session.as_ref().is_some_and(GrammarSession::is_active);
        let stochastic = crate::qwen4::DraftPolicy::default().use_stochastic(
            job.params.temperature,
            grammar_on,
            spec_stats.draft.accept_rate().map(|r| r as f32),
        );
        let sampling = (stochastic && job.params.validate().is_ok()).then(|| CoupledSampling {
            params: &job.params,
            state: sampler.clone(),
            seed: job.seed,
            base_step: *completion_tokens,
        });
        let probe = grammar_session.as_mut().map(|g| g.draft_probe());
        let req_id = job.req_id;
        DraftLane { ds, req_id, history, sampled, k_max, probe, sampling, next_in: Vec::new(), out: Vec::new(), live: true, synced: false }
    }
}

/// One draft per lane. A failed draft costs that step's drafts (all empty) and is never re-run in
/// the same step; a lane whose draft KV the failed step left half-fed is reset (re-prefilled on its
/// next draft). A failure one lane owns (its catch-up, its pick, or a forward it ran alone) is a
/// strike: a request whose own drafts fail twice in a row stops drafting (counted, logged once); a
/// lane that drafts without owning the failure clears its strike. A shared batched forward failing
/// opens the engine-wide solo window (every lane drafts alone for a while, so a lane that fails by
/// itself is found). Returns the drafts and whether a lane owned the failure.
pub(in crate::serve) fn propose_draft_model(
    dm: &LlamaModel, spec: &SpecCtx<'_>, stop_ids: &[u32], vocab_trie: Option<&VocabByteTrie>,
    mut lanes: Vec<DraftLane<'_>>,
) -> (Vec<Vec<u32>>, bool) {
    // The slot's adapter set belongs to the target model: the draft runs with its own adapter.
    let _no_lora = crate::lora::clear_adapter_override();
    let mut sync_err = None;
    // a lane whose catch-up fails sits this step out; the others still draft
    for lane in &mut lanes {
        if let Err(e) = sync_lane(dm, spec, lane) {
            lane.live = false;
            sync_err.get_or_insert(e);
        }
    }
    let live = lanes.iter().filter(|l| l.live).count();
    let step = draft_steps(dm, spec, stop_ids, vocab_trie, &mut lanes);
    let synced: Vec<bool> = lanes.iter().map(|l| l.synced).collect();
    let outcomes = lane_outcomes(&synced, step.as_ref().err().map(|(owner, _)| *owner));
    let mut owned = false;
    for (lane, outcome) in lanes.iter_mut().zip(&outcomes) {
        owned |= *outcome == LaneOutcome::Failed;
        // never evaluate a failed step's graph again: a half-fed draft KV starts over
        if lane.ds.cache.len() != lane.ds.tokens.len() && !lane.ds.reset(dm, lane.req_id) {
            spec.counters.record_draft_failure();
            eprintln!("speculative draft cache could not be rebuilt, request {} continues without drafts", lane.req_id);
        }
        if lane.ds.failed_req == Some(lane.req_id) {
            continue;
        }
        if apply_strike(&mut lane.ds.strike, lane.req_id, *outcome) {
            lane.ds.reset(dm, lane.req_id);
            lane.ds.failed_req = Some(lane.req_id);
            spec.counters.record_draft_failure();
            let e = match (&step, &sync_err) {
                (Err((_, e)), _) | (Ok(()), Some(e)) => e.to_string(),
                _ => String::new(),
            };
            eprintln!("speculative draft failed twice in a row, request {} continues without drafts: {e}", lane.req_id);
        }
    }
    match step {
        Ok(()) => {
            if live > 1 {
                spec.counters.record_draft_batched_call();
            }
            (lanes.into_iter().map(|l| l.out).collect(), owned)
        }
        Err((owner, e)) => {
            if owner.is_none() {
                spec.counters.record_draft_batch_failure();
                static NOTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                if !NOTED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                    eprintln!("batched speculative draft step failed, drafting one lane at a time for a while (logged once): {e}");
                }
            }
            (vec![Vec::new(); lanes.len()], owned)
        }
    }
}

/// How one lane fared in a draft call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum LaneOutcome {
    /// It drafted (or was ready to) without owning a failure.
    Drafted,
    /// It owned the failure: its catch-up, its pick, or a forward it ran alone.
    Failed,
    /// A shared batched forward failed: nothing is known about the lane.
    Unknown,
}

/// Each lane's outcome from whether its catch-up succeeded (`synced`) and the draft steps' error
/// (`None`: no error; `Some(Some(i))`: lane `i` owns it; `Some(None)`: a shared batched forward).
pub(super) fn lane_outcomes(synced: &[bool], step_err: Option<Option<usize>>) -> Vec<LaneOutcome> {
    (0..synced.len())
        .map(|i| match (synced[i], step_err) {
            (false, _) => LaneOutcome::Failed,
            (true, None) => LaneOutcome::Drafted,
            (true, Some(Some(o))) if o == i => LaneOutcome::Failed,
            (true, Some(Some(_))) => LaneOutcome::Drafted,
            (true, Some(None)) => LaneOutcome::Unknown,
        })
        .collect()
}

/// Update the lane's strike for `req`; `true` when it should stop drafting (its second failure in a
/// row). A draft clears the strike; an unknown outcome leaves it.
pub(super) fn apply_strike(strike: &mut Option<u64>, req: u64, outcome: LaneOutcome) -> bool {
    match outcome {
        LaneOutcome::Drafted => {
            *strike = None;
            false
        }
        LaneOutcome::Failed if *strike == Some(req) => true,
        LaneOutcome::Failed => {
            *strike = Some(req);
            false
        }
        LaneOutcome::Unknown => false,
    }
}

/// Make the lane's draft KV hold exactly a prefix of `history` (long tails are fed here directly)
/// and queue the rest plus the tip in `next_in`.
fn sync_lane(dm: &LlamaModel, spec: &SpecCtx<'_>, lane: &mut DraftLane<'_>) -> Result<()> {
    let ds = &mut *lane.ds;
    if ds.tokens.len() != ds.cache.len() && !ds.reset(dm, lane.req_id) {
        spec.counters.record_draft_failure();
        eprintln!("speculative draft cache could not be rebuilt, request {} continues without drafts", lane.req_id);
    }
    // the draft context must be exactly `tokens`: never feed on top of a stale cache
    if ds.tokens.len() != ds.cache.len() || ds.failed_req == Some(lane.req_id) {
        return Err(Error::Internal("draft cache out of step with its tokens".into()));
    }
    let lcp = common_prefix_len(&ds.tokens, &lane.history);
    if lcp < ds.tokens.len() {
        ds.cache.truncate_stateless(lcp)?;
        ds.tokens.truncate(lcp);
    }
    let tail = &lane.history[lcp..];
    if tail.len() > CATCHUP_INLINE_MAX {
        spec.counters.record_draft_catchup(tail.len());
        let l = dm.forward(tail, &mut ds.cache, true)?;
        let mut roots = ds.cache.arrays();
        roots.push(&l);
        crate::eval(&roots)?;
        ds.tokens.extend_from_slice(tail);
    }
    lane.next_in = lane.history[ds.tokens.len()..].to_vec();
    lane.next_in.push(lane.sampled);
    lane.synced = true;
    Ok(())
}

/// A failed lane-owned step names its lane; `None` is a shared batched forward.
type StepError = (Option<usize>, Error);

/// One draft forward for the live lanes: (argmax per lane, top probability per lane, logit rows, vocab).
type StepOut = (Vec<u32>, Option<Vec<f32>>, Vec<Array>, usize);

fn draft_forward(
    dm: &LlamaModel, spec: &SpecCtx<'_>, lanes: &mut [DraftLane<'_>], live: &[usize], ins: &[Vec<u32>],
) -> Result<StepOut> {
    let p_min = spec.cfg.draft_p_min;
    let n = live.len();
    let logits = {
        let mut caches: Vec<&mut KvCache> = lanes.iter_mut().filter(|l| l.live).map(|l| &mut l.ds.cache).collect();
        if n == 1 {
            if super::lone_draft_fault() {
                return Err(Error::Internal("injected draft step failure".into()));
            }
            dm.forward(&ins[0], caches[0], true)?
        } else {
            let spans: Vec<&[u32]> = ins.iter().map(Vec::as_slice).collect();
            let logits = dm.forward_batch_tokens_selected(&spans, &mut caches, false, &vec![false; n])?;
            // injected after the forward has grown the caches, as a failed evaluation would leave them
            if super::batched_draft_fault() {
                return Err(Error::Internal("injected batched draft step failure".into()));
            }
            logits
        }
    };
    let vocab = *logits.shape().last().ok_or_else(|| Error::Internal("draft logits rank 0".into()))?;
    let logits = logits.try_reshape(&[n, vocab])?;
    let arg = logits.try_argmax(-1)?.try_reshape(&[n])?;
    let p_top = if p_min > 0.0 {
        let lf = logits.try_astype(Dtype::F32)?;
        let mx = lf.try_max(-1)?.try_reshape(&[n])?;
        let lse = lf.try_logsumexp(-1)?.try_reshape(&[n])?;
        Some(mx.try_binary(&lse, BinaryOp::Sub)?.try_exp()?)
    } else {
        None
    };
    let need_rows = live.iter().any(|&i| lanes[i].probe.is_some() || lanes[i].sampling.is_some());
    let rows: Vec<Array> = if need_rows {
        (0..n).map(|j| logits.try_slice(0, j, j + 1)).collect::<Result<_>>()?
    } else {
        Vec::new()
    };
    let mut roots: Vec<&Array> = Vec::new();
    for &i in live {
        roots.extend(lanes[i].ds.cache.arrays());
    }
    roots.push(&arg);
    if let Some(p) = p_top.as_ref() {
        roots.push(p);
    }
    roots.extend(rows.iter());
    crate::eval(&roots)?;
    Ok((arg.to_bits()?, p_top.map(|p| p.to_vec()).transpose()?, rows, vocab))
}

fn draft_steps(
    dm: &LlamaModel, spec: &SpecCtx<'_>, stop_ids: &[u32], vocab_trie: Option<&VocabByteTrie>,
    lanes: &mut [DraftLane<'_>],
) -> std::result::Result<(), StepError> {
    let p_min = spec.cfg.draft_p_min;
    loop {
        let live: Vec<usize> = (0..lanes.len()).filter(|&i| lanes[i].live).collect();
        if live.is_empty() {
            return Ok(());
        }
        let ins: Vec<Vec<u32>> = live.iter().map(|&i| std::mem::take(&mut lanes[i].next_in)).collect();
        spec.counters.record_draft_fed(ins.iter().map(Vec::len).sum());
        // a forward with one live lane is that lane's own failure
        let (arg, p_top, rows, vocab) = draft_forward(dm, spec, lanes, &live, &ins)
            .map_err(|e| ((live.len() == 1).then_some(live[0]), e))?;
        // every live lane's KV now holds its inputs (so a pick failure below leaves none half-fed)
        for (j, &i) in live.iter().enumerate() {
            lanes[i].ds.tokens.extend_from_slice(&ins[j]);
        }
        for (j, &i) in live.iter().enumerate() {
            let lane = &mut lanes[i];
            if p_top.as_ref().is_some_and(|p| p[j] < p_min) {
                lane.live = false;
                continue;
            }
            let picked = pick_token(lane, rows.get(j), arg[j], vocab, vocab_trie).map_err(|e| (Some(i), e))?;
            match picked {
                Some(t) if (t as usize) < spec.target_vocab && !stop_ids.contains(&t) => {
                    lane.out.push(t);
                    if lane.out.len() >= lane.k_max {
                        lane.live = false;
                    } else {
                        lane.next_in.push(t);
                    }
                }
                _ => lane.live = false,
            }
        }
    }
}

/// Choose this step's draft token for `lane`: grammar-masked argmax, coupled sample, or argmax.
fn pick_token(
    lane: &mut DraftLane<'_>, row: Option<&Array>, argmax: u32, vocab: usize, vocab_trie: Option<&VocabByteTrie>,
) -> Result<Option<u32>> {
    if super::pick_draft_fault(lane.sampled) {
        return Err(Error::Internal("injected draft pick failure".into()));
    }
    let step = lane.out.len();
    if let (Some(probe), Some(trie), Some(row)) = (lane.probe.as_mut(), vocab_trie, row)
        && trie.vocab_size == vocab
    {
        let tok = match probe.prepare_draft_mask(vocab, trie) {
            Ok(DraftMaskPlan::Forced(t)) => t,
            Ok(DraftMaskPlan::Multiple) => probe.masked_argmax_evaluated(row)?,
            Ok(DraftMaskPlan::Dormant) => argmax,
            Err(_) => return Ok(None),
        };
        return Ok(probe.accept_token(trie, tok).ok().map(|()| tok));
    }
    if let (Some(cs), Some(row)) = (lane.sampling.as_mut(), row) {
        let s32 = u32::try_from(cs.base_step + step)
            .map_err(|_| Error::Unsupported("more than 2^32 sampled tokens".into()))?;
        let t = sample_chain(row, cs.params, &mut cs.state, Key::new(cs.seed).fold_in(s32))?;
        cs.state.accept(t);
        return Ok(Some(t));
    }
    Ok(Some(argmax))
}

#[cfg(test)]
mod tests {
    use super::{LaneOutcome, apply_strike, lane_outcomes};

    #[test]
    fn lane_outcomes_blame_only_the_owner() {
        use LaneOutcome::{Drafted, Failed, Unknown};
        assert_eq!(lane_outcomes(&[true, true], None), [Drafted, Drafted]);
        assert_eq!(lane_outcomes(&[true, false], None), [Drafted, Failed]);
        assert_eq!(lane_outcomes(&[true, true], Some(Some(1))), [Drafted, Failed]);
        assert_eq!(lane_outcomes(&[true, true], Some(None)), [Unknown, Unknown]);
        assert_eq!(lane_outcomes(&[false, true], Some(None)), [Failed, Unknown]);
    }

    /// Lane A fails once; next step A drafts while lane B owns the failure, which clears A's strike,
    /// so A's next single failure does not disable it. Only B, failing twice in a row, is disabled.
    #[test]
    fn only_consecutive_failures_of_the_same_lane_disable_it() {
        let (a, b) = (1u64, 2u64);
        let (mut sa, mut sb) = (None, None);
        assert!(!apply_strike(&mut sa, a, lane_outcomes(&[true], Some(Some(0)))[0]));
        assert_eq!(sa, Some(a));
        let o = lane_outcomes(&[true, true], Some(Some(1)));
        assert!(!apply_strike(&mut sa, a, o[0]));
        assert!(!apply_strike(&mut sb, b, o[1]));
        assert_eq!(sa, None, "A drafted while B failed: its strike is cleared");
        let o = lane_outcomes(&[true, true], Some(None));
        assert!(!apply_strike(&mut sa, a, o[0]) && !apply_strike(&mut sb, b, o[1]), "unknown outcomes keep strikes");
        assert_eq!(sb, Some(b));
        let o = lane_outcomes(&[false, false], None);
        assert!(!apply_strike(&mut sa, a, o[0]), "A's failure after a cleared strike is only a strike");
        assert!(apply_strike(&mut sb, b, o[1]), "B failed twice in a row");
        // a new request in the same slot starts clean
        assert!(!apply_strike(&mut sa, 3, LaneOutcome::Failed));
    }
}
