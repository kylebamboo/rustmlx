//! Allowed-token walks of a [`GrammarPdaState`] over the [`VocabByteTrie`].
//!
//! Each walk first runs under the grammar cache's shared (read) lock, so slots that share one
//! compiled grammar mask in parallel. If that pass meets a DFA row (or run length) not yet built
//! it is discarded and the walk runs once more under the write lock, building what it needs
//! inline. Rows are permanent, so warm walks never take the write lock.
//!
//! A subtree is accepted whole ("bulk") when every byte string it holds is provably live from
//! the DFA state reached at its root: either all its bytes are config-superset self-loops, or the
//! state's `utf8_loop` covers it, or (bounded `maxLength` strings) its bytes stay in the state's
//! single-successor class `uni_bytes` (ASCII only plus valid UTF-8 when `utf8_uni`) and its
//! depth in bytes (characters when `utf8_uni`) is within that class's `run`.

use super::dfa::{CompiledGrammar, DEAD_STATE, PdaDfaCache, UNCOMPUTED};
use super::pda::GrammarPdaState;
use super::vocab_trie::{TrieNode, VocabByteTrie};
use crate::Result;
use std::sync::PoisonError;

/// Maximum allowed-token count kept in sparse sorted `Vec<u32>` form before spilling to `keep_u32`.
pub const SPARSE_ALLOWED_MAX: usize = 2048;

/// Outcome of a zero-allocation singleton-token probe ([`GrammarPdaState::probe_forced_token`]).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ForcedProbe {
    DeadEnd,
    Forced(u32),
    Multiple,
}

/// Outcome of [`GrammarPdaState::fill_allowed_sparse_or_mask`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AllowedOutcome {
    DeadEnd,
    Forced(u32),
    Sparse,
    Dense,
}

/// DFA work a read-locked walk could not do itself.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Miss {
    /// Build the full row (and UTF-8 loop check) of a state.
    Row(u32),
    /// Compute the `run` of a state.
    Run(u32),
    /// Compute one transition.
    Byte(u32, u8),
}

/// The DFA as one walk pass sees it.
pub(super) trait View {
    fn dfa(&self) -> &PdaDfaCache;
    /// Make `m` available: `Ok(true)` if it now is (write pass), `Ok(false)` if the caller must
    /// skip what needed it (read pass; the miss is recorded and the pass result discarded).
    fn fix(&mut self, m: Miss) -> Result<bool>;
}

/// Read-locked pass: records misses.
pub(super) struct ReadView<'a> {
    pub(super) dfa: &'a PdaDfaCache,
    pub(super) missed: bool,
}

impl View for ReadView<'_> {
    #[inline]
    fn dfa(&self) -> &PdaDfaCache {
        self.dfa
    }
    fn fix(&mut self, _: Miss) -> Result<bool> {
        self.missed = true;
        Ok(false)
    }
}

/// Write-locked pass: builds what is missing inline.
pub(super) struct WriteView<'a> {
    pub(super) cg: &'a CompiledGrammar,
    pub(super) dfa: &'a mut PdaDfaCache,
}

impl View for WriteView<'_> {
    #[inline]
    fn dfa(&self) -> &PdaDfaCache {
        self.dfa
    }
    fn fix(&mut self, m: Miss) -> Result<bool> {
        match m {
            Miss::Row(s) => self.dfa.ensure_full_row(self.cg, s)?,
            Miss::Run(s) => self.dfa.ensure_run(self.cg, s)?,
            Miss::Byte(s, b) => {
                self.dfa.step_single_byte(self.cg, s, b)?;
            }
        }
        Ok(true)
    }
}

/// Run `pass` read-locked; if it missed, run it again write-locked. `pass` must reset its outputs.
pub(super) fn two_pass<T>(cg: &CompiledGrammar, mut pass: impl FnMut(&mut dyn View) -> Result<T>) -> Result<T> {
    {
        let dfa = cg.cache.read().unwrap_or_else(PoisonError::into_inner);
        let mut v = ReadView { dfa: &dfa, missed: false };
        let r = pass(&mut v)?;
        if !v.missed {
            return Ok(r);
        }
    }
    let mut dfa = cg.cache.write().unwrap_or_else(PoisonError::into_inner);
    pass(&mut WriteView { cg, dfa: &mut dfa })
}

/// How a walk treats the trie subtree below `cn`, entered in DFA state `next`.
enum Sub {
    Bulk,
    Descend,
    Skip,
}

fn classify(v: &mut dyn View, cn: &TrieNode, next: u32) -> Result<Sub> {
    let st = &v.dfa().states[next as usize];
    if (!st.row_ready || !st.utf8_checked) && !v.fix(Miss::Row(next))? {
        return Ok(Sub::Skip);
    }
    let st = &v.dfa().states[next as usize];
    let loop_bulk = cn.subtree_bytes.is_subset_of(&st.self_loop_bytes)
        || st.utf8_loop.is_some_and(|(s, ref asc)| {
            (cn.utf8_ok_mask & (1u8 << s)) != 0 && cn.subtree_bytes.ascii_is_subset_of(asc)
        });
    if loop_bulk {
        return Ok(Sub::Bulk);
    }
    if !cn.subtree_bytes.ascii_is_subset_of(&st.uni_bytes) {
        return Ok(Sub::Descend);
    }
    if v.dfa().run_needs_work(next) && !v.fix(Miss::Run(next))? {
        return Ok(Sub::Skip);
    }
    let st = &v.dfa().states[next as usize];
    let bulk = if st.utf8_uni {
        (cn.utf8_ok_mask & 1) != 0 && cn.subtree_chars <= st.run
    } else {
        cn.subtree_bytes.is_subset_of(&st.uni_bytes) && cn.subtree_depth <= st.run
    };
    Ok(if bulk { Sub::Bulk } else { Sub::Descend })
}

/// Allowed-token sink: sparse id list that spills to a dense `keep_u32` mask.
struct Sink<'a> {
    vocab_limit: usize,
    all_in_bounds: bool,
    dense: bool,
    count: usize,
    single_tok: Option<u32>,
    sparse_ids: &'a mut Vec<u32>,
    keep_u32: &'a mut Vec<u32>,
}

impl Sink<'_> {
    #[inline]
    fn add(&mut self, toks: &[u32]) {
        if toks.is_empty() {
            return;
        }
        if !self.dense {
            if self.sparse_ids.len().saturating_add(toks.len()) <= SPARSE_ALLOWED_MAX {
                if self.all_in_bounds {
                    self.sparse_ids.extend_from_slice(toks);
                } else {
                    self.sparse_ids.extend(toks.iter().copied().filter(|&t| (t as usize) < self.vocab_limit));
                }
                return;
            }
            // Spill to dense `keep_u32`.
            if self.keep_u32.len() != self.vocab_limit {
                self.keep_u32.resize(self.vocab_limit, 0);
            }
            self.keep_u32[..self.vocab_limit].fill(0);
            self.dense = true;
            let ids = std::mem::take(self.sparse_ids);
            mark_slice(&ids, &mut self.keep_u32[..self.vocab_limit], self.all_in_bounds, &mut self.count, &mut self.single_tok);
            *self.sparse_ids = ids;
            self.sparse_ids.clear();
        }
        mark_slice(toks, &mut self.keep_u32[..self.vocab_limit], self.all_in_bounds, &mut self.count, &mut self.single_tok);
    }
}

/// One allowed-set walk pass from `root`, adding to `out`.
fn walk_allowed(
    v: &mut dyn View,
    trie: &VocabByteTrie,
    root: u32,
    dfs: &mut Vec<(u32, u32)>,
    mut out: impl FnMut(&[u32]),
) -> Result<()> {
    let rs = &v.dfa().states[root as usize];
    if (!rs.row_ready || !rs.utf8_checked) && !v.fix(Miss::Row(root))? {
        return Ok(());
    }
    dfs.clear();
    dfs.push((0, root));
    while let Some((node_idx, sid)) = dfs.pop() {
        for edge in trie.edges_of(node_idx) {
            let st = &v.dfa().states[sid as usize];
            if !st.union_bytes.contains(edge.byte) {
                continue;
            }
            let next_sid = st.trans[edge.byte as usize];
            if next_sid == DEAD_STATE {
                continue;
            }
            let cn = &trie.nodes[edge.child as usize];
            if cn.edge_len == 0 {
                out(trie.tokens_at(edge.child));
                continue;
            }
            match classify(v, cn, next_sid)? {
                Sub::Bulk => out(trie.subtree_tokens_of(edge.child)),
                Sub::Skip => {}
                Sub::Descend => {
                    out(trie.tokens_at(edge.child));
                    if v.dfa().states[next_sid as usize].has_terms {
                        dfs.push((edge.child, next_sid));
                    }
                }
            }
        }
    }
    Ok(())
}

impl GrammarPdaState {
    /// Fast zero-allocation check returning whether `0`, `1` (`Forced(tok)`), or `>= 2` (`Multiple`)
    /// vocabulary tokens `< vocab_limit` are allowed from `self`. Aborts immediately on the 2nd token.
    pub fn probe_forced_token(&self, trie: &VocabByteTrie, vocab_limit: usize) -> Result<ForcedProbe> {
        let cg = self.compiled();
        let mut dfs = Vec::new();
        {
            let dfa = cg.cache.read().unwrap_or_else(PoisonError::into_inner);
            let mut v = ReadView { dfa: &dfa, missed: false };
            let res = self.probe_pass(&mut v, trie, vocab_limit, &mut dfs)?;
            // `Multiple` found two genuinely allowed tokens; it holds whatever the misses hid.
            if res == ForcedProbe::Multiple || !v.missed {
                return Ok(res);
            }
        }
        let mut dfa = cg.cache.write().unwrap_or_else(PoisonError::into_inner);
        self.probe_pass(&mut WriteView { cg, dfa: &mut dfa }, trie, vocab_limit, &mut dfs)
    }

    fn probe_pass(
        &self,
        v: &mut dyn View,
        trie: &VocabByteTrie,
        vocab_limit: usize,
        dfs: &mut Vec<(u32, u32)>,
    ) -> Result<ForcedProbe> {
        let mut found: Option<u32> = None;
        // Records `tid`; true once a second allowed token is seen.
        let record = |found: &mut Option<u32>, tid: u32| -> bool {
            if (tid as usize) < vocab_limit {
                if found.is_some() {
                    return true;
                }
                *found = Some(tid);
            }
            false
        };
        if self.accepting && trie.stop_ids.iter().any(|&sid| record(&mut found, sid)) {
            return Ok(ForcedProbe::Multiple);
        }
        let all_in_bounds = (trie.max_token_id as usize) < vocab_limit;
        dfs.clear();
        if v.dfa().states[self.state_id as usize].has_terms {
            dfs.push((0, self.state_id));
        }
        while let Some((node_idx, sid)) = dfs.pop() {
            let edges = trie.edges_of(node_idx);
            if edges.len() > 1 && !v.dfa().states[sid as usize].row_ready && !v.fix(Miss::Row(sid))? {
                continue;
            }
            for edge in edges {
                let st = &v.dfa().states[sid as usize];
                if !st.union_bytes.contains(edge.byte) {
                    continue;
                }
                let mut next_sid = st.trans[edge.byte as usize];
                if next_sid == UNCOMPUTED {
                    if !v.fix(Miss::Byte(sid, edge.byte))? {
                        continue;
                    }
                    next_sid = v.dfa().states[sid as usize].trans[edge.byte as usize];
                }
                if next_sid == DEAD_STATE {
                    continue;
                }
                let cn = &trie.nodes[edge.child as usize];
                if cn.edge_len == 0 {
                    if trie.tokens_at(edge.child).iter().any(|&t| record(&mut found, t)) {
                        return Ok(ForcedProbe::Multiple);
                    }
                    continue;
                }
                match classify(v, cn, next_sid)? {
                    Sub::Skip => {}
                    Sub::Bulk => {
                        let sub = trie.subtree_tokens_of(edge.child);
                        if all_in_bounds && (sub.len() >= 2 || (found.is_some() && !sub.is_empty())) {
                            return Ok(ForcedProbe::Multiple);
                        }
                        if sub.iter().any(|&t| record(&mut found, t)) {
                            return Ok(ForcedProbe::Multiple);
                        }
                    }
                    Sub::Descend => {
                        if trie.tokens_at(edge.child).iter().any(|&t| record(&mut found, t)) {
                            return Ok(ForcedProbe::Multiple);
                        }
                        if v.dfa().states[next_sid as usize].has_terms {
                            dfs.push((edge.child, next_sid));
                        }
                    }
                }
            }
        }
        Ok(match found {
            None => ForcedProbe::DeadEnd,
            Some(t) => ForcedProbe::Forced(t),
        })
    }

    /// Populate `keep_u32` (`len <= trie.vocab_size`, `1` for allowed, `0` for rejected) and return
    /// `(allowed_count, unique_token_if_singleton)`.
    pub fn fill_allowed_mask(&self, trie: &VocabByteTrie, keep_u32: &mut [u32]) -> Result<(usize, Option<u32>)> {
        let vocab_limit = keep_u32.len();
        let all_in_bounds = (trie.max_token_id as usize) < vocab_limit;
        let mut dfs = Vec::new();
        two_pass(self.compiled(), |v| {
            keep_u32.fill(0);
            let (mut count, mut single_tok) = (0usize, None);
            if self.accepting {
                for &sid in &trie.stop_ids {
                    let idx = sid as usize;
                    if idx < vocab_limit && keep_u32[idx] == 0 {
                        keep_u32[idx] = 1;
                        count += 1;
                        single_tok = if count == 1 { Some(sid) } else { None };
                    }
                }
            }
            if v.dfa().states[self.state_id as usize].has_terms {
                walk_allowed(v, trie, self.state_id, &mut dfs, |toks| {
                    mark_slice(toks, keep_u32, all_in_bounds, &mut count, &mut single_tok);
                })?;
            }
            Ok((count, single_tok))
        })
    }

    /// Single-pass sparse-or-dense allowed-token collector.
    ///
    /// Collects allowed token IDs into `sparse_ids` without touching `keep_u32` (avoiding the
    /// `993 KiB` memset and double trie walk) as long as the count stays `<= SPARSE_ALLOWED_MAX`.
    /// Spills to `keep_u32` only when more than `SPARSE_ALLOWED_MAX` tokens are legal.
    pub fn fill_allowed_sparse_or_mask(
        &self,
        trie: &VocabByteTrie,
        vocab_limit: usize,
        sparse_ids: &mut Vec<u32>,
        keep_u32: &mut Vec<u32>,
    ) -> Result<AllowedOutcome> {
        let all_in_bounds = (trie.max_token_id as usize) < vocab_limit;
        let mut dfs = Vec::new();
        let (dense, count, single_tok) = two_pass(self.compiled(), |v| {
            sparse_ids.clear();
            if self.accepting {
                sparse_ids.extend(trie.stop_ids.iter().copied().filter(|&s| (s as usize) < vocab_limit));
            }
            let mut sink = Sink {
                vocab_limit,
                all_in_bounds,
                dense: false,
                count: 0,
                single_tok: None,
                sparse_ids: &mut *sparse_ids,
                keep_u32: &mut *keep_u32,
            };
            if v.dfa().states[self.state_id as usize].has_terms {
                walk_allowed(v, trie, self.state_id, &mut dfs, |toks| sink.add(toks))?;
            }
            Ok((sink.dense, sink.count, sink.single_tok))
        })?;
        if !dense {
            sparse_ids.sort_unstable();
            sparse_ids.dedup();
            return Ok(match sparse_ids.len() {
                0 => AllowedOutcome::DeadEnd,
                1 => AllowedOutcome::Forced(sparse_ids[0]),
                _ => AllowedOutcome::Sparse,
            });
        }
        Ok(if count == 0 {
            AllowedOutcome::DeadEnd
        } else if let Some(tok) = single_tok {
            AllowedOutcome::Forced(tok)
        } else {
            AllowedOutcome::Dense
        })
    }
}

#[inline]
fn mark_slice(toks: &[u32], keep_u32: &mut [u32], all_in_bounds: bool, count: &mut usize, single_tok: &mut Option<u32>) {
    if toks.is_empty() {
        return;
    }
    if all_in_bounds {
        let prev = *count;
        *count = prev + toks.len();
        if prev == 0 && toks.len() == 1 {
            *single_tok = Some(toks[0]);
        } else {
            *single_tok = None;
        }
        for &tid in toks {
            keep_u32[tid as usize] = 1;
        }
    } else {
        let limit = keep_u32.len();
        for &tid in toks {
            let idx = tid as usize;
            if idx < limit {
                keep_u32[idx] = 1;
                *count += 1;
                *single_tok = if *count == 1 { Some(tid) } else { None };
            }
        }
    }
}
