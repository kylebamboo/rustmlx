//! Byte-level Pushdown Automaton (PDA) engine for GBNF and JSON Schema structured output
//! decoding (`docs/FP_CONTRACT_GRAMMAR_MASK.md`).

use super::vocab_trie::VocabByteTrie;
use crate::{Error, Result};

/// Maximum nonterminal call-stack depth (`MAX_DEPTH = 64` per `docs/FP_CONTRACT_GRAMMAR_MASK.md` §4).
pub const MAX_STACK_DEPTH: usize = 64;

/// Maximum consecutive active `(rule, elem_idx, stack)` beams retained per step; exceeding this
/// fails closed rather than silently dropping legal grammar branches.
const MAX_ACTIVE_STACKS: usize = 512;

/// 256-bit byte set supporting constant-time `contains(byte)` and range construction.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct ByteSet(pub [u64; 4]);

impl ByteSet {
    pub const EMPTY: Self = Self([0; 4]);

    pub const fn singleton(b: u8) -> Self {
        let mut w = [0u64; 4];
        w[(b >> 6) as usize] = 1u64 << (b & 63);
        Self(w)
    }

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

    pub fn invert(self) -> Self {
        Self([!self.0[0], !self.0[1], !self.0[2], !self.0[3]])
    }

    #[inline]
    pub fn contains(&self, b: u8) -> bool {
        (self.0[(b >> 6) as usize] & (1u64 << (b & 63))) != 0
    }
}

/// One instruction in a compiled [`Grammar`]'s flat element array.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PdaOp {
    /// Match one byte in `set`, then advance to `next` element.
    Bytes { set: ByteSet, next: u32 },
    /// Push `ret_next` onto stack (if not `END_ELEM` tail-call optimization) and jump to `rule_entry`.
    RuleRef { rule_entry: u32, ret_next: u32 },
    /// Epsilon branch to both `a` and `b`.
    Fork { a: u32, b: u32 },
    /// Unconditional epsilon jump to `target`.
    Jump { target: u32 },
    /// End of the current rule: pop return address from stack, or accept if stack is empty.
    End,
}

/// Compiled byte-level grammar shared immutably across requests/slots.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Grammar {
    pub ops: Vec<PdaOp>,
    pub root_entry: u32,
}

/// One deterministic PDA configuration `(pc, call_stack)`.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PdaStack {
    /// Current instruction pointer (`u32::MAX` = completed root rule, awaiting EOS).
    pub pc: u32,
    /// Return instruction pointers (bottom to top, `len <= MAX_STACK_DEPTH`).
    pub stack: Vec<u32>,
}

pub const ACCEPTED_PC: u32 = u32::MAX;

/// Active beam of epsilon-closed PDA states (`Bytes`-parked or `ACCEPTED_PC`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GrammarPdaState {
    grammar: Grammar,
    beams: Vec<PdaStack>,
}

impl Grammar {
    /// Create an initial epsilon-closed [`GrammarPdaState`] positioned at `root_entry`.
    pub fn start_state(&self) -> Result<GrammarPdaState> {
        let mut st = GrammarPdaState {
            grammar: self.clone(),
            beams: Vec::new(),
        };
        let init = PdaStack {
            pc: self.root_entry,
            stack: Vec::new(),
        };
        st.beams = expand_epsilon(&self.ops, vec![init])?;
        if st.beams.is_empty() {
            return Err(Error::InvalidArgument(
                "compiled grammar has no reachable initial byte or accept state".into(),
            ));
        }
        Ok(st)
    }
}

fn expand_epsilon(ops: &[PdaOp], seeds: Vec<PdaStack>) -> Result<Vec<PdaStack>> {
    let mut parked = Vec::new();
    let mut work = seeds;
    let mut visited = Vec::<PdaStack>::new();
    let mut steps = 0usize;

    while let Some(cur) = work.pop() {
        steps += 1;
        if steps > 16_384 {
            return Err(Error::InvalidArgument(
                "grammar contains an unbounded left-recursive or epsilon cycle".into(),
            ));
        }
        if cur.pc == ACCEPTED_PC {
            if !parked.contains(&cur) {
                parked.push(cur);
            }
            continue;
        }
        if visited.contains(&cur) {
            continue;
        }
        visited.push(cur.clone());

        match ops[cur.pc as usize] {
            PdaOp::Bytes { .. } => {
                if !parked.contains(&cur) {
                    if parked.len() >= MAX_ACTIVE_STACKS {
                        return Err(Error::Unsupported(format!(
                            "grammar branching exceeds {MAX_ACTIVE_STACKS} concurrent PDA states"
                        )));
                    }
                    parked.push(cur);
                }
            }
            PdaOp::Jump { target } => {
                work.push(PdaStack {
                    pc: target,
                    stack: cur.stack,
                });
            }
            PdaOp::Fork { a, b } => {
                work.push(PdaStack {
                    pc: b,
                    stack: cur.stack.clone(),
                });
                work.push(PdaStack {
                    pc: a,
                    stack: cur.stack,
                });
            }
            PdaOp::RuleRef {
                rule_entry,
                ret_next,
            } => {
                // Tail-call optimization when `ret_next` immediately points to `PdaOp::End`.
                let mut next_stack = cur.stack;
                if !matches!(ops[ret_next as usize], PdaOp::End) {
                    if next_stack.len() >= MAX_STACK_DEPTH {
                        continue;
                    }
                    next_stack.push(ret_next);
                }
                work.push(PdaStack {
                    pc: rule_entry,
                    stack: next_stack,
                });
            }
            PdaOp::End => {
                let mut next_stack = cur.stack;
                match next_stack.pop() {
                    Some(ret) => work.push(PdaStack {
                        pc: ret,
                        stack: next_stack,
                    }),
                    None => work.push(PdaStack {
                        pc: ACCEPTED_PC,
                        stack: next_stack,
                    }),
                }
            }
        }
    }
    parked.sort();
    parked.dedup();
    Ok(parked)
}

fn step_beams_byte(ops: &[PdaOp], beams: &[PdaStack], byte: u8) -> Result<Vec<PdaStack>> {
    let mut seeds = Vec::new();
    for bm in beams {
        if bm.pc == ACCEPTED_PC {
            continue;
        }
        if let PdaOp::Bytes { set, next } = ops[bm.pc as usize]
            && set.contains(byte)
        {
            seeds.push(PdaStack {
                pc: next,
                stack: bm.stack.clone(),
            });
        }
    }
    if seeds.is_empty() {
        return Ok(Vec::new());
    }
    expand_epsilon(ops, seeds)
}

impl GrammarPdaState {
    /// Whether the root nonterminal can currently accept end-of-turn / EOS.
    pub fn is_accepting(&self) -> bool {
        self.beams.iter().any(|b| b.pc == ACCEPTED_PC)
    }

    /// Advance the PDA by raw byte slice `bytes`, returning `None` if `bytes` is rejected.
    pub fn step_bytes(&self, bytes: &[u8]) -> Result<Option<Self>> {
        let mut cur = self.beams.clone();
        for &b in bytes {
            cur = step_beams_byte(&self.grammar.ops, &cur, b)?;
            if cur.is_empty() {
                return Ok(None);
            }
        }
        Ok(Some(Self {
            grammar: self.grammar.clone(),
            beams: cur,
        }))
    }

    /// Advance the PDA by one token ID `tok_id` using `trie`.
    pub fn step_token(&self, trie: &VocabByteTrie, tok_id: u32) -> Result<Option<Self>> {
        if trie.stop_ids.contains(&tok_id) {
            return if self.is_accepting() {
                Ok(Some(Self {
                    grammar: self.grammar.clone(),
                    beams: vec![PdaStack {
                        pc: ACCEPTED_PC,
                        stack: Vec::new(),
                    }],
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

    /// Populate `keep_u32` (`len == trie.vocab_size`, `1` for allowed, `0` for rejected) and return
    /// `(allowed_count, unique_token_if_singleton)`.
    pub fn fill_allowed_mask(
        &self,
        trie: &VocabByteTrie,
        keep_u32: &mut [u32],
    ) -> Result<(usize, Option<u32>)> {
        keep_u32.fill(0);
        let mut count = 0usize;
        let mut single_tok = None;

        if self.is_accepting() {
            for &sid in &trie.stop_ids {
                if let Some(slot) = keep_u32.get_mut(sid as usize)
                    && *slot == 0
                {
                    *slot = 1;
                    count += 1;
                    single_tok = if count == 1 { Some(sid) } else { None };
                }
            }
        }

        // Simultaneous DFS traversal of `(trie_node, pda_beams)`: prunes every dead byte branch at depth 1!
        let mut stack: Vec<(u32, Vec<PdaStack>)> = Vec::new();
        if self.beams.iter().any(|b| b.pc != ACCEPTED_PC) {
            stack.push((0, self.beams.clone()));
        }

        while let Some((node_idx, beams)) = stack.pop() {
            // Union of all byte sets accepted at the current PDA beams so non-matching trie edges skip immediately.
            let mut union_bytes = ByteSet::EMPTY;
            for bm in &beams {
                if bm.pc != ACCEPTED_PC
                    && let PdaOp::Bytes { set, .. } = self.grammar.ops[bm.pc as usize]
                {
                    for w in 0..4 {
                        union_bytes.0[w] |= set.0[w];
                    }
                }
            }
            for edge in trie.edges_of(node_idx) {
                if !union_bytes.contains(edge.byte) {
                    continue;
                }
                let next_beams = step_beams_byte(&self.grammar.ops, &beams, edge.byte)?;
                if next_beams.is_empty() {
                    continue;
                }
                for &tid in trie.tokens_at(edge.child) {
                    if let Some(slot) = keep_u32.get_mut(tid as usize)
                        && *slot == 0
                    {
                        *slot = 1;
                        count += 1;
                        single_tok = if count == 1 { Some(tid) } else { None };
                    }
                }
                if !trie.edges_of(edge.child).is_empty()
                    && next_beams.iter().any(|b| b.pc != ACCEPTED_PC)
                {
                    stack.push((edge.child, next_beams));
                }
            }
        }

        Ok((count, single_tok))
    }
}
