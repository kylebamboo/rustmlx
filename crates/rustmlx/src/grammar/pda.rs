//! Byte-level Pushdown Automaton (PDA) engine for GBNF and JSON Schema structured output
//! decoding (`docs/FP_CONTRACT_GRAMMAR_MASK.md`).

use super::dfa::{ACCEPT_ONLY_STATE, CompiledGrammar, DEAD_STATE, UNCOMPUTED};
use super::vocab_trie::VocabByteTrie;
use super::walk::{Miss, two_pass};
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
    /// A [`super::GrammarSession`] on it starts over when a tool-call message ends
    /// ([`Grammar::with_restart`]).
    restart: bool,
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
        self.restart == other.restart
            && (Arc::ptr_eq(&self.inner, &other.inner)
                || (self.inner.root_entry == other.inner.root_entry
                    && self.inner.ops == other.inner.ops))
    }
}

impl Eq for Grammar {}

impl Grammar {
    /// Compile and validate `ops` starting at `root_entry`.
    pub fn new(ops: Vec<PdaOp>, root_entry: u32) -> Result<Self> {
        Ok(Self {
            inner: Arc::new(CompiledGrammar::new(ops, root_entry)?),
            restart: false,
        })
    }

    /// The same grammar for a format whose calls come one per message (Muse, Inkling): each call
    /// is matched on its own, and the session starts over when its message ends so that the next
    /// message can hold another call. The handle shares this grammar's compiled state.
    #[must_use]
    pub fn with_restart(mut self, restart: bool) -> Self {
        self.restart = restart;
        self
    }

    /// Whether sessions start over after each tool-call message ([`Grammar::with_restart`]).
    #[inline]
    pub fn restarts(&self) -> bool {
        self.restart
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

pub use super::walk::{AllowedOutcome, ForcedProbe, SPARSE_ALLOWED_MAX};

/// Active interned subset-DFA state of a [`Grammar`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GrammarPdaState {
    grammar: Grammar,
    pub(super) state_id: u32,
    pub(super) accepting: bool,
}

impl GrammarPdaState {
    /// Whether the root nonterminal can currently accept end-of-turn / EOS.
    #[inline]
    pub fn is_accepting(&self) -> bool {
        self.accepting
    }

    #[inline]
    pub(super) fn compiled(&self) -> &CompiledGrammar {
        &self.grammar.inner
    }

    /// Advance the PDA by raw byte slice `bytes`, returning `None` if `bytes` is rejected.
    pub fn step_bytes(&self, bytes: &[u8]) -> Result<Option<Self>> {
        let end = two_pass(self.compiled(), |v| {
            let mut cur = self.state_id;
            for &b in bytes {
                let st = &v.dfa().states[cur as usize];
                let mut next = if st.union_bytes.contains(b) { st.trans[b as usize] } else { DEAD_STATE };
                if next == UNCOMPUTED {
                    if !v.fix(Miss::Byte(cur, b))? {
                        return Ok(None);
                    }
                    next = v.dfa().states[cur as usize].trans[b as usize];
                }
                if next == DEAD_STATE {
                    return Ok(Some(None));
                }
                cur = next;
            }
            Ok(Some(Some((cur, v.dfa().states[cur as usize].accepting))))
        })?;
        Ok(end.flatten().map(|(state_id, accepting)| Self { grammar: self.grammar.clone(), state_id, accepting }))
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
}
