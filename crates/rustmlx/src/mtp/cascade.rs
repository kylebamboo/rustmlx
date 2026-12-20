//! Shared bookkeeping, verified-state population and draft chaining for sequential (DeepSeek-V3
//! style) MTP modules (`DeepSeek2` / GLM MLA and `Glm5Next` heads).
//!
//! Block `m` at position `i` reads `h^{m-1}_i` (the main model's hidden for `m = 0`, else block
//! `m - 1`'s output) and `embed(t_{i+m+1})`, and predicts `t_{i+m+2}`. With `L` verified MTP
//! positions on block 0, block `m` therefore holds exactly `max(L - m, 0)` rows, and its next row
//! needs block `m - 1`'s output at position `len_m`, which an earlier call produced: that row is
//! kept per block as the *carry*. A rewind that shortens a block drops its carry, after which only
//! block 0 is used (chained) until the deep blocks are rebuilt from verified hidden states
//! ([`CascadeMeta::rewind_for_rebuild`]) or the state is cleared.

use super::{DraftSampling, PickedDraft, note_forced_token, pick_draft_token_with_arrays};
use crate::grammar::{GrammarDraftProbe, VocabByteTrie};
use crate::random::SamplerState;
use crate::{Array, Error, Result};

/// Per-block lengths and carried hidden rows of a sequential MTP state.
#[derive(Clone)]
pub struct CascadeMeta {
    /// Rows held by each block (`lens[0]` is the state's `len()`).
    pub(crate) lens: Vec<usize>,
    /// `carry[m]` (`m >= 1`): block `m - 1`'s output `[1, 1, D]` at position `lens[m]`, present
    /// whenever block `m - 1` holds more rows than block `m`.
    pub(crate) carry: Vec<Option<Array>>,
    /// `false` after a rewind dropped a carry: blocks `>= 1` are skipped until rebuilt.
    pub(crate) deep_valid: bool,
}

impl CascadeMeta {
    pub(crate) fn new(num_blocks: usize) -> Self {
        let n = num_blocks.max(1);
        Self { lens: vec![0; n], carry: vec![None; n], deep_valid: true }
    }

    pub(crate) fn num_blocks(&self) -> usize {
        self.lens.len()
    }

    /// Blocks used for populating and drafting (`1` while the deep blocks await a rebuild).
    pub(crate) fn active_blocks(&self) -> usize {
        if self.deep_valid { self.lens.len() } else { 1 }
    }

    pub(crate) fn clear(&mut self) {
        self.lens.fill(0);
        self.carry.fill(None);
        self.deep_valid = true;
    }

    /// Target lengths for `truncate(keep)`; marks the deep blocks invalid when one of them shrinks
    /// (its carry can no longer be recovered).
    pub(crate) fn truncate_targets(&mut self, keep: usize) -> Vec<usize> {
        let target: Vec<usize> =
            self.lens.iter().enumerate().map(|(m, &l)| l.min(keep.saturating_sub(m))).collect();
        if target.iter().zip(&self.lens).skip(1).any(|(t, l)| t != l) {
            self.deep_valid = false;
            self.carry.fill(None);
        }
        target
    }

    /// Prepare a rebuild from verified main-model hidden states starting at position `start`:
    /// every block is cut to `start` rows (no carries needed) when all of them hold at least that
    /// many. Returns the target lengths, or `None` when block 0 is too short. Deep blocks that are
    /// too short stay invalid (only block 0 is rebuilt).
    pub(crate) fn rebuild_targets(&mut self, start: usize) -> Option<Vec<usize>> {
        if self.lens.first().is_none_or(|&l| l < start) {
            return None;
        }
        let deep_ok = self.lens.iter().all(|&l| l >= start);
        let target: Vec<usize> = if deep_ok {
            vec![start; self.lens.len()]
        } else {
            self.lens.iter().enumerate().map(|(m, &l)| if m == 0 { start } else { l }).collect()
        };
        self.carry.fill(None);
        self.deep_valid = deep_ok;
        Some(target)
    }

    pub(crate) fn carries(&self) -> impl Iterator<Item = &Array> {
        self.carry.iter().flatten()
    }

    pub(crate) fn write_state<W: std::io::Write>(&self, w: &mut crate::kvcache::persist::StateWriter<W>) -> Result<()> {
        w.usize(usize::from(self.deep_valid))?;
        for c in &self.carry {
            w.array(c.as_ref(), None)?;
        }
        Ok(())
    }

    pub(crate) fn read_state<R: std::io::Read>(
        lens: Vec<usize>,
        r: &mut crate::kvcache::persist::StateReader<R>,
        device: crate::Device,
    ) -> Result<Self> {
        let deep_valid = r.usize()? != 0;
        let mut carry = Vec::with_capacity(lens.len());
        for _ in 0..lens.len() {
            carry.push(r.array(device)?);
        }
        Ok(Self { lens, carry, deep_valid })
    }
}

/// A sequential MTP state: its [`CascadeMeta`] plus per-block KV that can be cut back to given lengths.
pub(crate) trait CascadeKv {
    fn meta(&self) -> &CascadeMeta;
    fn meta_mut(&mut self) -> &mut CascadeMeta;
    /// Cut block `m`'s KV (and `meta().lens[m]`) back to `lens[m]` rows where it holds more.
    fn rewind_kv(&mut self, lens: &[usize]);
    /// KV arrays and carries (evaluation roots).
    fn arrays(&self) -> Vec<&Array>;
}

/// Run block `m` on `h: [1, T, (H_c,) D]` and `T` next tokens at the block's current length,
/// appending `T` rows; returns the block's normed output `[1, T, D]` and, when asked, logits `[T, V]`.
pub(crate) type RunBlock<'r, S> = dyn FnMut(&mut S, usize, &Array, &[u32], bool) -> Result<(Array, Option<Array>)> + 'r;

/// Append verified positions: `h_seq` holds the main model's hidden states at positions
/// `p..p + T` (`p = lens[0]`), `next_tokens` the tokens `t_{p+1}..t_{p+T}`. Every active block
/// advances to `lens[0] - m` rows. Returns block 0's output and its logits (if `logits0`).
pub(crate) fn populate<S: CascadeKv>(
    run: &mut RunBlock<'_, S>,
    state: &mut S,
    h_seq: &Array,
    next_tokens: &[u32],
    logits0: bool,
) -> Result<(Array, Option<Array>)> {
    let t = next_tokens.len();
    let p = state.meta().lens[0];
    let first = run(state, 0, h_seq, next_tokens, logits0)?;
    let (mut prev_out, mut prev_start, mut prev_rows) = (first.0.clone(), p, t);
    for m in 1..state.meta().active_blocks() {
        let start = state.meta().lens[m];
        let rows = (p + t).saturating_sub(m).saturating_sub(start);
        let mut out_m = None;
        if rows > 0 {
            let h_in = if start < prev_start {
                let carry = state.meta().carry[m].clone().filter(|_| start + 1 == prev_start).ok_or_else(|| {
                    Error::Internal(format!("MTP block {m}: missing carried hidden at position {start}"))
                })?;
                if rows == 1 {
                    carry
                } else {
                    Array::try_concatenate(&[&carry, &prev_out.try_slice(1, 0, rows - 1)?], 1)?
                }
            } else {
                let off = start - prev_start;
                prev_out.try_slice(1, off, off + rows)?
            };
            let tok_lo = (start + m).checked_sub(p).ok_or_else(|| {
                Error::Internal(format!("MTP block {m} lags block 0 by more than {m} rows"))
            })?;
            let toks = next_tokens.get(tok_lo..tok_lo + rows).ok_or_else(|| {
                Error::Internal(format!("MTP block {m}: token window {tok_lo}+{rows} beyond {t}"))
            })?;
            out_m = Some(run(state, m, &h_in, toks, false)?.0);
        }
        let new_len = state.meta().lens[m];
        if new_len >= prev_start && new_len < prev_start + prev_rows {
            let off = new_len - prev_start;
            state.meta_mut().carry[m] = Some(prev_out.try_slice(1, off, off + 1)?.try_contiguous()?);
        } else if rows > 0 {
            state.meta_mut().carry[m] = None;
        }
        match out_m {
            Some(o) => (prev_out, prev_start, prev_rows) = (o, start, rows),
            None => break,
        }
    }
    Ok(first)
}

/// Common draft-proposal inputs for [`propose`].
pub(crate) struct ProposeArgs<'a, 'g> {
    pub(crate) h_last: &'a Array,
    pub(crate) verified_tok: u32,
    pub(crate) stop_ids: &'a [u32],
    pub(crate) max_draft: usize,
    pub(crate) grammar: Option<(&'a mut GrammarDraftProbe<'g>, &'a VocabByteTrie)>,
    pub(crate) sampling: Option<&'a DraftSampling<'a>>,
}

fn eval_state<S: CascadeKv>(state: &S, extra: &[&Array]) -> Result<()> {
    let mut roots = state.arrays();
    roots.extend_from_slice(extra);
    crate::eval(&roots)
}

/// Commit `verified_tok` at the anchor `h_last` (position `L - 1`) into every active block, then
/// propose up to `max_draft` tokens. Depth `d < active_blocks` runs block `d` over its pending
/// positions `len_d..L` (its carry plus block `d - 1`'s draft rows); deeper steps chain the last
/// active block on its own output. Temporary draft rows are rewound before returning.
pub(crate) fn propose<S: CascadeKv>(run: &mut RunBlock<'_, S>, state: &mut S, args: ProposeArgs<'_, '_>) -> Result<Vec<u32>> {
    let ProposeArgs { h_last, verified_tok, stop_ids, max_draft, mut grammar, sampling } = args;
    let mut local_state = sampling.filter(|ds| ds.params.temperature > 0.0).map(|ds| {
        if ds.params.uses_history() || ds.params.mirostat == 2 {
            ds.state.clone()
        } else {
            SamplerState::new(ds.params, crate::random::DryBreakers::default(), &[])
        }
    });
    let mut draft = Vec::with_capacity(max_draft);
    let mut prefix_stopped = false;
    if max_draft > 0
        && let Some((probe, trie)) = grammar.as_mut()
        && let Ok(forced) = probe.peek_forced_run(trie, max_draft)
    {
        for ftok in forced {
            if stop_ids.contains(&ftok) || probe.accept_token(trie, ftok).is_err() {
                prefix_stopped = true;
                break;
            }
            note_forced_token(sampling, &mut local_state, ftok);
            draft.push(ftok);
        }
    }
    if max_draft == 0 || draft.len() >= max_draft || prefix_stopped {
        let (h0, _) = populate(run, state, h_last, &[verified_tok], false)?;
        eval_state(state, &[&h0])?;
        return Ok(draft);
    }

    let want_first = draft.is_empty();
    let (h0, logits0) = populate(run, state, h_last, &[verified_tok], want_first)?;
    let verified = state.meta().clone();
    if let Some(logits) = logits0 {
        let picked = pick_draft_token_with_arrays(state.arrays(), &h0, &logits, &mut grammar, sampling, &mut local_state, 0)?;
        let PickedDraft::Token(d1) = picked else { return Ok(draft) };
        if stop_ids.contains(&d1) || grammar.as_mut().is_some_and(|(probe, trie)| probe.accept_token(trie, d1).is_err()) {
            return Ok(draft);
        }
        draft.push(d1);
    } else {
        eval_state(state, &[&h0])?;
    }

    let res = chain(run, state, &verified, h0, &mut draft, stop_ids, max_draft, &mut grammar, sampling, &mut local_state);
    let lens = verified.lens.clone();
    state.rewind_kv(&lens);
    *state.meta_mut() = verified;
    res.map(|()| draft)
}

#[allow(clippy::too_many_arguments)]
fn chain<S: CascadeKv>(
    run: &mut RunBlock<'_, S>,
    state: &mut S,
    verified: &CascadeMeta,
    h0: Array,
    draft: &mut Vec<u32>,
    stop_ids: &[u32],
    max_draft: usize,
    grammar: &mut Option<(&mut GrammarDraftProbe<'_>, &VocabByteTrie)>,
    sampling: Option<&DraftSampling<'_>>,
    local_state: &mut Option<SamplerState>,
) -> Result<()> {
    let n_active = verified.active_blocks();
    let anchor = verified.lens[0];
    // Output rows of the previous depth (`None` for block 0, whose only row is the commit `h0`).
    let mut prev_rows: Option<Array> = None;
    let mut prev_last = h0;
    let mut depth = 1usize;
    let mut run_depth = |state: &mut S, d: usize, draft: &[u32], want: bool, prev_rows: &mut Option<Array>, prev_last: &mut Array| -> Result<Option<Array>> {
        let (out, logits) = if d < n_active {
            let pending = anchor - verified.lens[d];
            let mut parts: Vec<&Array> = verified.carry[d].iter().collect();
            if let Some(r) = prev_rows.as_ref() {
                parts.push(r);
            }
            let h_in = Array::try_concatenate(&parts, 1)?;
            if h_in.shape().get(1) != Some(&pending) || pending > d {
                return Err(Error::Internal(format!("MTP depth {d}: {pending} pending rows, input {:?}", h_in.shape())));
            }
            run(state, d, &h_in, &draft[d - pending..d], want)?
        } else {
            run(state, n_active - 1, prev_last, &draft[d - 1..d], want)?
        };
        let rows = out.shape()[1];
        *prev_last = out.try_slice(1, rows - 1, rows)?;
        let last_logits = logits.map(|l| l.try_slice(0, rows - 1, rows)).transpose()?;
        *prev_rows = Some(out);
        Ok(last_logits)
    };
    while draft.len() < max_draft {
        if let Some((probe, trie)) = grammar.as_mut()
            && let Ok(forced) = probe.peek_forced_run(trie, max_draft - draft.len())
            && !forced.is_empty()
        {
            for ftok in forced {
                if stop_ids.contains(&ftok) || probe.accept_token(trie, ftok).is_err() {
                    return Ok(());
                }
                note_forced_token(sampling, local_state, ftok);
                draft.push(ftok);
            }
            if draft.len() >= max_draft {
                return Ok(());
            }
        }
        while depth < draft.len() {
            run_depth(state, depth, draft, false, &mut prev_rows, &mut prev_last)?;
            depth += 1;
        }
        let logits = run_depth(state, depth, draft, true, &mut prev_rows, &mut prev_last)?
            .ok_or_else(|| Error::Internal("MTP chained draft missing logits".into()))?;
        depth += 1;
        let picked = pick_draft_token_with_arrays(state.arrays(), &prev_last, &logits, grammar, sampling, local_state, draft.len())?;
        let PickedDraft::Token(dk) = picked else { return Ok(()) };
        if stop_ids.contains(&dk) || grammar.as_mut().is_some_and(|(probe, trie)| probe.accept_token(trie, dk).is_err()) {
            return Ok(());
        }
        draft.push(dk);
    }
    Ok(())
}
