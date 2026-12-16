//! Byte-level Pushdown Automaton (PDA) engine for GBNF and JSON Schema structured output
//! decoding (`docs/FP_CONTRACT_GRAMMAR_MASK.md`).

use super::dfa::{ACCEPT_ONLY_STATE, CompiledGrammar, DEAD_STATE, UNCOMPUTED};
use super::vocab_trie::VocabByteTrie;
use crate::Result;
use std::sync::Arc;

/// Maximum nonterminal call-stack depth (`MAX_DEPTH = 64` per `docs/FP_CONTRACT_GRAMMAR_MASK.md` §4).
pub const MAX_STACK_DEPTH: usize = 64;

/// Maximum concurrent active `(term_id, stack_id)` configurations retained per step; exceeding
/// this fails closed rather than silently dropping legal grammar branches.
pub(super) const MAX_ACTIVE_STACKS: usize = 512;

/// Sentinel instruction pointer for an accepted root nonterminal.
pub const ACCEPTED_PC: u32 = u32::MAX;

/// 256-bit byte set supporting constant-time membership, union, and subset tests.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ByteSet(pub [u64; 4]);

impl ByteSet {
    pub const EMPTY: Self = Self([0; 4]);

    pub const fn singleton(b: u8) -> Self {
        let mut w = [0u64; 4];
        w[(b >> 6) as usize] = 1u64 << (b & 63);
        Self(w)
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        (self.0[0] | self.0[1] | self.0[2] | self.0[3]) == 0
    }

    #[inline]
    pub fn insert(&mut self, b: u8) {
        self.0[(b >> 6) as usize] |= 1u64 << (b & 63);
    }

    pub fn insert_range(&mut self, lo: u8, hi: u8) {
        if lo <= hi {
            for b in lo..=hi {
                self.insert(b);
            }
        }
    }

    #[inline]
    pub const fn invert(self) -> Self {
        Self([!self.0[0], !self.0[1], !self.0[2], !self.0[3]])
    }

    #[inline]
    pub const fn contains(&self, b: u8) -> bool {
        (self.0[(b >> 6) as usize] & (1u64 << (b & 63))) != 0
    }

    #[inline]
    pub fn union_with(&mut self, other: &Self) {
        self.0[0] |= other.0[0];
        self.0[1] |= other.0[1];
        self.0[2] |= other.0[2];
        self.0[3] |= other.0[3];
    }

    #[inline]
    pub const fn is_subset_of(&self, sup: &Self) -> bool {
        ((self.0[0] & !sup.0[0])
            | (self.0[1] & !sup.0[1])
            | (self.0[2] & !sup.0[2])
            | (self.0[3] & !sup.0[3]))
            == 0
    }

    #[inline]
    pub const fn ascii_is_subset_of(&self, sup: &Self) -> bool {
        ((self.0[0] & !sup.0[0]) | (self.0[1] & !sup.0[1])) == 0
    }
}

/// One instruction in a compiled [`Grammar`]'s flat element array.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PdaOp {
    /// Match one byte in `set`, then advance to `next` element.
    Bytes { set: ByteSet, next: u32 },
    /// Push `ret_next` onto stack (if not `End` tail-call optimization) and jump to `rule_entry`.
    RuleRef { rule_entry: u32, ret_next: u32 },
    /// Epsilon branch to both `a` and `b`.
    Fork { a: u32, b: u32 },
    /// Unconditional epsilon jump to `target`.
    Jump { target: u32 },
    /// End of the current rule: pop return address from stack, or accept if stack is empty.
    End,
}

/// Compiled byte-level grammar shared across requests/slots with a memoised subset-DFA cache.
#[derive(Clone)]
pub struct Grammar {
    pub(super) inner: Arc<CompiledGrammar>,
}

impl std::fmt::Debug for Grammar {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Grammar")
            .field("ops_len", &self.inner.ops.len())
            .field("root_entry", &self.inner.root_entry)
            .finish()
    }
}

impl PartialEq for Grammar {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
            || (self.inner.root_entry == other.inner.root_entry
                && self.inner.ops == other.inner.ops)
    }
}

impl Eq for Grammar {}

impl Grammar {
    /// Compile and validate `ops` starting at `root_entry`.
    pub fn new(ops: Vec<PdaOp>, root_entry: u32) -> Result<Self> {
        Ok(Self {
            inner: Arc::new(CompiledGrammar::new(ops, root_entry)?),
        })
    }

    #[inline]
    pub fn ops(&self) -> &[PdaOp] {
        &self.inner.ops
    }

    #[inline]
    pub fn root_entry(&self) -> u32 {
        self.inner.root_entry
    }

    /// Whether two [`Grammar`] handles share the exact same underlying `Arc<CompiledGrammar>`
    /// (and therefore share its memoised subset-DFA transition cache).
    #[inline]
    pub fn ptr_eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }

    /// Return the initial epsilon-closed [`GrammarPdaState`] positioned at `root_entry`.
    pub fn start_state(&self) -> Result<GrammarPdaState> {
        Ok(GrammarPdaState {
            grammar: self.clone(),
            state_id: self.inner.init_state_id,
            accepting: self.inner.init_accepting,
        })
    }
}

/// Outcome of a zero-allocation singleton-token probe ([`GrammarPdaState::probe_forced_token`]).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ForcedProbe {
    DeadEnd,
    Forced(u32),
    Multiple,
}

/// Active interned subset-DFA state of a [`Grammar`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GrammarPdaState {
    grammar: Grammar,
    state_id: u32,
    accepting: bool,
}

impl GrammarPdaState {
    /// Whether the root nonterminal can currently accept end-of-turn / EOS.
    #[inline]
    pub fn is_accepting(&self) -> bool {
        self.accepting
    }

    /// Advance the PDA by raw byte slice `bytes`, returning `None` if `bytes` is rejected.
    pub fn step_bytes(&self, bytes: &[u8]) -> Result<Option<Self>> {
        let cg = &*self.grammar.inner;
        let mut cache = cg.cache.lock().unwrap_or_else(|e| e.into_inner());
        let mut cur = self.state_id;
        for &b in bytes {
            cur = cache.step_single_byte(cg, cur, b)?;
            if cur == DEAD_STATE {
                return Ok(None);
            }
        }
        let accepting = cache.states[cur as usize].accepting;
        Ok(Some(Self {
            grammar: self.grammar.clone(),
            state_id: cur,
            accepting,
        }))
    }

    /// Advance the PDA by one token ID `tok_id` using `trie`.
    pub fn step_token(&self, trie: &VocabByteTrie, tok_id: u32) -> Result<Option<Self>> {
        if trie.stop_ids.contains(&tok_id) {
            return if self.accepting {
                Ok(Some(Self {
                    grammar: self.grammar.clone(),
                    state_id: ACCEPT_ONLY_STATE,
                    accepting: true,
                }))
            } else {
                Ok(None)
            };
        }
        let bytes = trie.bytes_of_token(tok_id);
        if bytes.is_empty() {
            return Ok(None);
        }
        self.step_bytes(bytes)
    }

    /// Fast zero-allocation check returning whether `0`, `1` (`Forced(tok)`), or `>= 2` (`Multiple`)
    /// vocabulary tokens `< vocab_limit` are allowed from `self`. Aborts immediately on the 2nd token.
    pub fn probe_forced_token(
        &self,
        trie: &VocabByteTrie,
        vocab_limit: usize,
    ) -> Result<ForcedProbe> {
        let mut found: Option<u32> = None;
        fn record(found: &mut Option<u32>, vocab_limit: usize, tid: u32) -> bool {
            if (tid as usize) < vocab_limit {
                if found.is_some() {
                    return true;
                }
                *found = Some(tid);
            }
            false
        }

        if self.accepting {
            for &sid in &trie.stop_ids {
                if record(&mut found, vocab_limit, sid) {
                    return Ok(ForcedProbe::Multiple);
                }
            }
        }

        let cg = &*self.grammar.inner;
        let mut cache = cg.cache.lock().unwrap_or_else(|e| e.into_inner());
        if !cache.states[self.state_id as usize].has_terms {
            return Ok(match found {
                None => ForcedProbe::DeadEnd,
                Some(t) => ForcedProbe::Forced(t),
            });
        }

        let all_in_bounds = (trie.max_token_id as usize) < vocab_limit;
        let mut local_dfs: Vec<(u32, u32)> = std::mem::take(&mut cache.dfs_stack);
        local_dfs.clear();
        local_dfs.push((0, self.state_id));

        let res = (|| -> Result<ForcedProbe> {
            while let Some((node_idx, sid)) = local_dfs.pop() {
                let union = cache.states[sid as usize].union_bytes;
                let edges = trie.edges_of(node_idx);
                if edges.len() > 1 && !cache.states[sid as usize].row_ready {
                    cache.ensure_full_row(cg, sid)?;
                }
                for edge in edges {
                    if !union.contains(edge.byte) {
                        continue;
                    }
                    let mut next_sid = cache.states[sid as usize].trans[edge.byte as usize];
                    if next_sid == UNCOMPUTED {
                        next_sid = cache.step_single_byte(cg, sid, edge.byte)?;
                    }
                    if next_sid == DEAD_STATE {
                        continue;
                    }
                    let cn = &trie.nodes[edge.child as usize];
                    if cn.edge_len == 0 {
                        for &tid in trie.tokens_at(edge.child) {
                            if record(&mut found, vocab_limit, tid) {
                                return Ok(ForcedProbe::Multiple);
                            }
                        }
                        continue;
                    }
                    if !cache.states[next_sid as usize].row_ready
                        || !cache.states[next_sid as usize].utf8_checked
                    {
                        cache.ensure_full_row(cg, next_sid)?;
                    }
                    let nst = &cache.states[next_sid as usize];
                    let bulk = cn.subtree_bytes.is_subset_of(&nst.self_loop_bytes)
                        || nst.utf8_loop.is_some_and(|(s, ref asc)| {
                            (cn.utf8_ok_mask & (1u8 << s)) != 0
                                && cn.subtree_bytes.ascii_is_subset_of(asc)
                        });
                    if bulk {
                        let sub = trie.subtree_tokens_of(edge.child);
                        if all_in_bounds && found.is_some() && !sub.is_empty() {
                            return Ok(ForcedProbe::Multiple);
                        }
                        if all_in_bounds && sub.len() >= 2 {
                            return Ok(ForcedProbe::Multiple);
                        }
                        for &tid in sub {
                            if record(&mut found, vocab_limit, tid) {
                                return Ok(ForcedProbe::Multiple);
                            }
                        }
                        continue;
                    }
                    for &tid in trie.tokens_at(edge.child) {
                        if record(&mut found, vocab_limit, tid) {
                            return Ok(ForcedProbe::Multiple);
                        }
                    }
                    if nst.has_terms {
                        local_dfs.push((edge.child, next_sid));
                    }
                }
            }
            Ok(match found {
                None => ForcedProbe::DeadEnd,
                Some(t) => ForcedProbe::Forced(t),
            })
        })();
        local_dfs.clear();
        cache.dfs_stack = local_dfs;
        res
    }

    /// Populate `keep_u32` (`len <= trie.vocab_size`, `1` for allowed, `0` for rejected) and return
    /// `(allowed_count, unique_token_if_singleton)`.
    pub fn fill_allowed_mask(
        &self,
        trie: &VocabByteTrie,
        keep_u32: &mut [u32],
    ) -> Result<(usize, Option<u32>)> {
        keep_u32.fill(0);
        let vocab_limit = keep_u32.len();
        let all_in_bounds = (trie.max_token_id as usize) < vocab_limit;
        let mut count = 0usize;
        let mut single_tok = None;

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

        let cg = &*self.grammar.inner;
        let mut cache = cg.cache.lock().unwrap_or_else(|e| e.into_inner());
        if !cache.states[self.state_id as usize].has_terms {
            return Ok((count, single_tok));
        }

        let mut local_dfs: Vec<(u32, u32)> = std::mem::take(&mut cache.dfs_stack);
        local_dfs.clear();
        local_dfs.push((0, self.state_id));

        let res = (|| -> Result<()> {
            while let Some((node_idx, sid)) = local_dfs.pop() {
                cache.ensure_full_row(cg, sid)?;
                let union = cache.states[sid as usize].union_bytes;
                let row = cache.states[sid as usize].trans;

                for edge in trie.edges_of(node_idx) {
                    if !union.contains(edge.byte) {
                        continue;
                    }
                    let next_sid = row[edge.byte as usize];
                    if next_sid == DEAD_STATE {
                        continue;
                    }
                    let cn = &trie.nodes[edge.child as usize];
                    if cn.edge_len == 0 {
                        mark_slice(
                            trie.tokens_at(edge.child),
                            keep_u32,
                            all_in_bounds,
                            &mut count,
                            &mut single_tok,
                        );
                        continue;
                    }
                    if !cache.states[next_sid as usize].row_ready
                        || !cache.states[next_sid as usize].utf8_checked
                    {
                        cache.ensure_full_row(cg, next_sid)?;
                    }
                    let nst = &cache.states[next_sid as usize];
                    let bulk = cn.subtree_bytes.is_subset_of(&nst.self_loop_bytes)
                        || nst.utf8_loop.is_some_and(|(s, ref asc)| {
                            (cn.utf8_ok_mask & (1u8 << s)) != 0
                                && cn.subtree_bytes.ascii_is_subset_of(asc)
                        });
                    if bulk {
                        mark_slice(
                            trie.subtree_tokens_of(edge.child),
                            keep_u32,
                            all_in_bounds,
                            &mut count,
                            &mut single_tok,
                        );
                        continue;
                    }
                    mark_slice(
                        trie.tokens_at(edge.child),
                        keep_u32,
                        all_in_bounds,
                        &mut count,
                        &mut single_tok,
                    );
                    if nst.has_terms {
                        local_dfs.push((edge.child, next_sid));
                    }
                }
            }
            Ok(())
        })();
        local_dfs.clear();
        cache.dfs_stack = local_dfs;
        res?;
        Ok((count, single_tok))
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
        sparse_ids.clear();
        let all_in_bounds = (trie.max_token_id as usize) < vocab_limit;
        let mut dense = false;
        let mut count = 0usize;
        let mut single_tok = None;

        if self.accepting {
            for &sid in &trie.stop_ids {
                if (sid as usize) < vocab_limit {
                    sparse_ids.push(sid);
                }
            }
        }

        let cg = &*self.grammar.inner;
        let mut cache = cg.cache.lock().unwrap_or_else(|e| e.into_inner());
        if !cache.states[self.state_id as usize].has_terms {
            sparse_ids.sort_unstable();
            sparse_ids.dedup();
            return Ok(match sparse_ids.len() {
                0 => AllowedOutcome::DeadEnd,
                1 => AllowedOutcome::Forced(sparse_ids[0]),
                _ => AllowedOutcome::Sparse,
            });
        }

        let mut local_dfs: Vec<(u32, u32)> = std::mem::take(&mut cache.dfs_stack);
        local_dfs.clear();
        local_dfs.push((0, self.state_id));

        let res = (|| -> Result<()> {
            while let Some((node_idx, sid)) = local_dfs.pop() {
                cache.ensure_full_row(cg, sid)?;
                let union = cache.states[sid as usize].union_bytes;
                let row = cache.states[sid as usize].trans;

                for edge in trie.edges_of(node_idx) {
                    if !union.contains(edge.byte) {
                        continue;
                    }
                    let next_sid = row[edge.byte as usize];
                    if next_sid == DEAD_STATE {
                        continue;
                    }
                    let cn = &trie.nodes[edge.child as usize];
                    if cn.edge_len == 0 {
                        collect_slice(
                            trie.tokens_at(edge.child),
                            vocab_limit,
                            all_in_bounds,
                            &mut dense,
                            sparse_ids,
                            keep_u32,
                            &mut count,
                            &mut single_tok,
                        );
                        continue;
                    }
                    if !cache.states[next_sid as usize].row_ready
                        || !cache.states[next_sid as usize].utf8_checked
                    {
                        cache.ensure_full_row(cg, next_sid)?;
                    }
                    let nst = &cache.states[next_sid as usize];
                    let bulk = cn.subtree_bytes.is_subset_of(&nst.self_loop_bytes)
                        || nst.utf8_loop.is_some_and(|(s, ref asc)| {
                            (cn.utf8_ok_mask & (1u8 << s)) != 0
                                && cn.subtree_bytes.ascii_is_subset_of(asc)
                        });
                    if bulk {
                        collect_slice(
                            trie.subtree_tokens_of(edge.child),
                            vocab_limit,
                            all_in_bounds,
                            &mut dense,
                            sparse_ids,
                            keep_u32,
                            &mut count,
                            &mut single_tok,
                        );
                        continue;
                    }
                    collect_slice(
                        trie.tokens_at(edge.child),
                        vocab_limit,
                        all_in_bounds,
                        &mut dense,
                        sparse_ids,
                        keep_u32,
                        &mut count,
                        &mut single_tok,
                    );
                    if nst.has_terms {
                        local_dfs.push((edge.child, next_sid));
                    }
                }
            }
            Ok(())
        })();
        local_dfs.clear();
        cache.dfs_stack = local_dfs;
        res?;

        if !dense {
            sparse_ids.sort_unstable();
            sparse_ids.dedup();
            return Ok(match sparse_ids.len() {
                0 => AllowedOutcome::DeadEnd,
                1 => AllowedOutcome::Forced(sparse_ids[0]),
                _ => AllowedOutcome::Sparse,
            });
        }
        if count == 0 {
            Ok(AllowedOutcome::DeadEnd)
        } else if let Some(tok) = single_tok {
            Ok(AllowedOutcome::Forced(tok))
        } else {
            Ok(AllowedOutcome::Dense)
        }
    }
}

/// Maximum allowed-token count kept in sparse sorted `Vec<u32>` form before spilling to `keep_u32`.
pub const SPARSE_ALLOWED_MAX: usize = 2048;

/// Outcome of [`GrammarPdaState::fill_allowed_sparse_or_mask`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AllowedOutcome {
    DeadEnd,
    Forced(u32),
    Sparse,
    Dense,
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn collect_slice(
    toks: &[u32],
    vocab_limit: usize,
    all_in_bounds: bool,
    dense: &mut bool,
    sparse_ids: &mut Vec<u32>,
    keep_u32: &mut Vec<u32>,
    count: &mut usize,
    single_tok: &mut Option<u32>,
) {
    if toks.is_empty() {
        return;
    }
    if !*dense {
        if sparse_ids.len().saturating_add(toks.len()) <= SPARSE_ALLOWED_MAX {
            if all_in_bounds {
                sparse_ids.extend_from_slice(toks);
            } else {
                for &tid in toks {
                    if (tid as usize) < vocab_limit {
                        sparse_ids.push(tid);
                    }
                }
            }
            return;
        }
        // Spill to dense `keep_u32`.
        if keep_u32.len() != vocab_limit {
            keep_u32.resize(vocab_limit, 0);
        }
        keep_u32[..vocab_limit].fill(0);
        *dense = true;
        mark_slice(sparse_ids, &mut keep_u32[..vocab_limit], all_in_bounds, count, single_tok);
        sparse_ids.clear();
    }
    mark_slice(toks, &mut keep_u32[..vocab_limit], all_in_bounds, count, single_tok);
}

#[inline]
fn mark_slice(
    toks: &[u32],
    keep_u32: &mut [u32],
    all_in_bounds: bool,
    count: &mut usize,
    single_tok: &mut Option<u32>,
) {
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
