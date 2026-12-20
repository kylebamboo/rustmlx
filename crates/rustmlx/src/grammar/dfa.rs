//! Compile-time local epsilon closures, bisimilar terminal deduplication, and memoised
//! subset-DFA transition cache for [`super::pda::Grammar`].

use super::dfa_arena::{StackArena, StampU64Set};
use super::pda::{ByteSet, MAX_ACTIVE_STACKS, PdaOp};
use super::vocab_trie::utf8_next_state;
use crate::{Error, Result};
use std::collections::HashMap;
use std::sync::RwLock;

pub(super) const DEAD_STATE: u32 = 0;
pub(super) const ACCEPT_ONLY_STATE: u32 = 1;
pub(super) const UNCOMPUTED: u32 = u32::MAX;
const ACCEPTED_TERM: u32 = u32::MAX;
/// Upper bound on a stored [`DfaState::run`]; longer vocab pieces simply descend the trie.
pub(super) const RUN_CAP: u16 = 256;
/// [`DfaState::run`] before [`PdaDfaCache::ensure_run`] has computed it.
pub(super) const RUN_UNKNOWN: u16 = u16::MAX;

#[inline]
const fn pack_config(term_id: u32, stack_id: u32) -> u64 {
    ((term_id as u64) << 32) | (stack_id as u64)
}

#[inline]
const fn unpack_config(cfg: u64) -> (u32, u32) {
    ((cfg >> 32) as u32, cfg as u32)
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) enum EpsAction {
    Park(u32),
    Call { rule_entry: u32, ret_pc: u32 },
}

#[derive(Copy, Clone, Debug)]
pub(super) struct TermOp {
    pub(super) set: ByteSet,
    pub(super) next_pc: u32,
}

pub(super) struct DfaState {
    pub(super) cfg_start: u32,
    pub(super) cfg_len: u16,
    pub(super) accepting: bool,
    pub(super) has_terms: bool,
    pub(super) row_ready: bool,
    pub(super) utf8_checked: bool,
    pub(super) union_bytes: ByteSet,
    pub(super) self_loop_bytes: ByteSet,
    pub(super) utf8_loop: Option<(u8, ByteSet)>,
    /// Largest byte class sharing one successor `uni_next` (set once `row_ready`).
    pub(super) uni_bytes: ByteSet,
    pub(super) uni_next: u32,
    /// Lower bound on how many bytes from `uni_bytes` are live from here: every string over
    /// `uni_bytes` of length `<= run` stays non-dead. Bounded strings (`maxLength`) count on the
    /// PDA stack, so each position is a distinct state with no self-loop; `run` lets the trie walk
    /// still bulk-accept whole subtrees there. `RUN_UNKNOWN` until [`PdaDfaCache::ensure_run`].
    pub(super) run: u16,
    /// `run` is final (the chain really ends or loops), not truncated at `RUN_CAP`.
    pub(super) run_exact: bool,
    /// Every valid multi-byte UTF-8 character read from here stays live and lands on a
    /// config-superset of `uni_next`, so `run` counts characters, not bytes (set by `ensure_run`).
    pub(super) utf8_uni: bool,
    pub(super) trans: [u32; 256],
}

pub(super) struct PdaDfaCache {
    stacks: StackArena,
    pub(super) states: Vec<DfaState>,
    all_configs: Vec<u64>,
    state_map: HashMap<u64, Vec<u32>>,
    work: Vec<(u32, u32)>,
    parked: Vec<u64>,
    visited: StampU64Set,
}

pub(super) struct CompiledGrammar {
    pub(super) ops: Vec<PdaOp>,
    pub(super) root_entry: u32,
    pub(super) terms: Vec<TermOp>,
    pub(super) eps_offsets: Vec<u32>,
    pub(super) eps_actions: Vec<EpsAction>,
    pub(super) eps_has_end: Vec<bool>,
    pub(super) init_state_id: u32,
    pub(super) init_accepting: bool,
    /// Lazily grown subset-DFA. Walks read it under a shared lock and take the write lock only to
    /// add missing rows, so slots sharing one grammar mask tokens in parallel.
    pub(super) cache: RwLock<PdaDfaCache>,
}

impl CompiledGrammar {
    pub(super) fn new(ops: Vec<PdaOp>, root_entry: u32) -> Result<Self> {
        let n = ops.len();
        if n == 0 || (root_entry as usize) >= n {
            return Err(Error::InvalidArgument(
                "compiled grammar has empty ops or out-of-bounds root_entry".into(),
            ));
        }
        let mut raw_terms: Vec<(ByteSet, u32)> = Vec::new();
        let mut pc_to_raw = vec![u32::MAX; n];
        for (pc, op) in ops.iter().enumerate() {
            let ok = match *op {
                PdaOp::Bytes { set, next } => {
                    pc_to_raw[pc] = raw_terms.len() as u32;
                    raw_terms.push((set, next));
                    (next as usize) < n
                }
                PdaOp::Jump { target } => (target as usize) < n,
                PdaOp::Fork { a, b } => (a as usize) < n && (b as usize) < n,
                PdaOp::RuleRef {
                    rule_entry,
                    ret_next,
                } => (rule_entry as usize) < n && (ret_next as usize) < n,
                PdaOp::End => true,
            };
            if !ok {
                return Err(Error::InvalidArgument(
                    "compiled grammar contains out-of-bounds jump target".into(),
                ));
            }
        }

        // 1. Precompute stack-invariant local epsilon closure (including tail-call RuleRefs).
        let mut per_pc_actions: Vec<Vec<EpsAction>> = Vec::with_capacity(n);
        let mut eps_has_end = vec![false; n];
        let mut seen = vec![0u32; n];
        let mut walk = Vec::new();
        for (start_pc, end_slot) in eps_has_end.iter_mut().enumerate() {
            let stamp = (start_pc as u32) + 1;
            walk.clear();
            walk.push(start_pc as u32);
            let mut acts = Vec::new();
            let mut has_end = false;
            while let Some(cur) = walk.pop() {
                let ci = cur as usize;
                if seen[ci] == stamp {
                    continue;
                }
                seen[ci] = stamp;
                match ops[ci] {
                    PdaOp::Bytes { .. } => acts.push(EpsAction::Park(pc_to_raw[ci])),
                    PdaOp::Jump { target } => walk.push(target),
                    PdaOp::Fork { a, b } => {
                        walk.push(b);
                        walk.push(a);
                    }
                    PdaOp::RuleRef {
                        rule_entry,
                        ret_next,
                    } => {
                        if matches!(ops[ret_next as usize], PdaOp::End) {
                            walk.push(rule_entry);
                        } else {
                            acts.push(EpsAction::Call {
                                rule_entry,
                                ret_pc: ret_next,
                            });
                        }
                    }
                    PdaOp::End => has_end = true,
                }
            }
            acts.sort_unstable();
            acts.dedup();
            per_pc_actions.push(acts);
            *end_slot = has_end;
        }

        // 2. Fixed-point bisimilar terminal merging (unifies identical UTF-8 continuation suffixes).
        let nr = raw_terms.len();
        let mut canon_of: Vec<u32> = (0..nr as u32).collect();
        let mut rep_raw: Vec<usize> = (0..nr).collect();
        if nr > 1 {
            type TermSig = (ByteSet, bool, Vec<EpsAction>);
            loop {
                let mut sig_map: HashMap<TermSig, u32> = HashMap::with_capacity(rep_raw.len());
                let mut next_canon = vec![0u32; nr];
                let mut next_rep = Vec::new();
                for r in 0..nr {
                    let (set, next_pc) = raw_terms[r];
                    let np = next_pc as usize;
                    let mut mapped: Vec<EpsAction> = per_pc_actions[np]
                        .iter()
                        .map(|&a| match a {
                            EpsAction::Park(t) => EpsAction::Park(canon_of[t as usize]),
                            other => other,
                        })
                        .collect();
                    mapped.sort_unstable();
                    mapped.dedup();
                    let key = (set, eps_has_end[np], mapped);
                    let cid = match sig_map.get(&key) {
                        Some(&id) => id,
                        None => {
                            let id = next_rep.len() as u32;
                            next_rep.push(r);
                            sig_map.insert(key, id);
                            id
                        }
                    };
                    next_canon[r] = cid;
                }
                let converged = next_rep.len() == rep_raw.len() && next_canon == canon_of;
                canon_of = next_canon;
                rep_raw = next_rep;
                if converged {
                    break;
                }
            }
        }

        let terms: Vec<TermOp> = rep_raw
            .iter()
            .map(|&r| {
                let (set, next_pc) = raw_terms[r];
                TermOp { set, next_pc }
            })
            .collect();

        let mut eps_offsets = Vec::with_capacity(n + 1);
        let mut eps_actions = Vec::new();
        for acts in &mut per_pc_actions {
            for a in acts.iter_mut() {
                if let EpsAction::Park(t) = a {
                    *t = canon_of[*t as usize];
                }
            }
            acts.sort_unstable();
            acts.dedup();
            eps_offsets.push(eps_actions.len() as u32);
            eps_actions.extend_from_slice(acts);
        }
        eps_offsets.push(eps_actions.len() as u32);

        let mut cg = Self {
            ops,
            root_entry,
            terms,
            eps_offsets,
            eps_actions,
            eps_has_end,
            init_state_id: DEAD_STATE,
            init_accepting: false,
            cache: RwLock::new(PdaDfaCache::new()),
        };
        let (init_id, init_acc) = {
            let mut c = cg.cache.write().unwrap_or_else(std::sync::PoisonError::into_inner);
            let sid = c.expand_seeds(&cg, &[(root_entry, 0)])?;
            if sid == DEAD_STATE {
                return Err(Error::InvalidArgument(
                    "compiled grammar has no reachable initial byte or accept state".into(),
                ));
            }
            let acc = c.states[sid as usize].accepting;
            (sid, acc)
        };
        cg.init_state_id = init_id;
        cg.init_accepting = init_acc;
        Ok(cg)
    }

    #[inline]
    fn actions_at(&self, pc: u32) -> &[EpsAction] {
        let s = self.eps_offsets[pc as usize] as usize;
        let e = self.eps_offsets[(pc as usize) + 1] as usize;
        &self.eps_actions[s..e]
    }
}

impl PdaDfaCache {
    fn new() -> Self {
        let dead = DfaState {
            cfg_start: 0,
            cfg_len: 0,
            accepting: false,
            has_terms: false,
            row_ready: true,
            utf8_checked: true,
            union_bytes: ByteSet::EMPTY,
            self_loop_bytes: ByteSet::EMPTY,
            utf8_loop: None,
            uni_bytes: ByteSet::EMPTY,
            uni_next: DEAD_STATE,
            run: 0,
            run_exact: true,
            utf8_uni: false,
            trans: [DEAD_STATE; 256],
        };
        let acc_cfg = pack_config(ACCEPTED_TERM, 0);
        let accept_only = DfaState {
            cfg_start: 0,
            cfg_len: 1,
            accepting: true,
            has_terms: false,
            row_ready: true,
            utf8_checked: true,
            union_bytes: ByteSet::EMPTY,
            self_loop_bytes: ByteSet::EMPTY,
            utf8_loop: None,
            uni_bytes: ByteSet::EMPTY,
            uni_next: DEAD_STATE,
            run: 0,
            run_exact: true,
            utf8_uni: false,
            trans: [DEAD_STATE; 256],
        };
        let mut state_map = HashMap::new();
        state_map.insert(hash_configs(&[acc_cfg]), vec![ACCEPT_ONLY_STATE]);
        Self {
            stacks: StackArena::new(),
            states: vec![dead, accept_only],
            all_configs: vec![acc_cfg],
            state_map,
            work: Vec::with_capacity(64),
            parked: Vec::with_capacity(64),
            visited: StampU64Set::new(1024),
        }
    }

    #[inline]
    fn configs_of(&self, sid: u32) -> &[u64] {
        let st = &self.states[sid as usize];
        let s = st.cfg_start as usize;
        &self.all_configs[s..s + (st.cfg_len as usize)]
    }

    pub(super) fn is_subset_state(&self, sub_sid: u32, sup_sid: u32) -> bool {
        if sub_sid == sup_sid {
            return true;
        }
        let a = self.configs_of(sub_sid);
        let b = self.configs_of(sup_sid);
        if a.len() > b.len() {
            return false;
        }
        let (mut i, mut j) = (0usize, 0usize);
        while i < a.len() && j < b.len() {
            if a[i] == b[j] {
                i += 1;
                j += 1;
            } else if a[i] > b[j] {
                j += 1;
            } else {
                return false;
            }
        }
        i == a.len()
    }

    fn expand_seeds(&mut self, cg: &CompiledGrammar, seeds: &[(u32, u32)]) -> Result<u32> {
        if seeds.is_empty() {
            return Ok(DEAD_STATE);
        }
        self.work.clear();
        self.work.extend_from_slice(seeds);
        self.parked.clear();
        self.visited.clear();
        let mut accepting = false;
        let mut steps = 0usize;

        while let Some((pc, stack_id)) = self.work.pop() {
            steps += 1;
            if steps > 16_384 {
                return Err(Error::InvalidArgument(
                    "grammar contains an unbounded left-recursive or epsilon cycle".into(),
                ));
            }
            let visit_key = ((pc as u64) << 32) | (stack_id as u64);
            if !self.visited.insert(visit_key) {
                continue;
            }
            for &act in cg.actions_at(pc) {
                match act {
                    EpsAction::Park(term_id) => {
                        self.parked.push(pack_config(term_id, stack_id));
                    }
                    EpsAction::Call { rule_entry, ret_pc } => {
                        if let Some(ns) = self.stacks.push(stack_id, ret_pc) {
                            self.work.push((rule_entry, ns));
                        }
                    }
                }
            }
            if cg.eps_has_end[pc as usize] {
                match self.stacks.pop(stack_id) {
                    Some((parent, ret_pc)) => self.work.push((ret_pc, parent)),
                    None => accepting = true,
                }
            }
        }

        if accepting {
            self.parked.push(pack_config(ACCEPTED_TERM, 0));
        }
        if self.parked.is_empty() {
            return Ok(DEAD_STATE);
        }
        self.parked.sort_unstable();
        self.parked.dedup();
        let non_acc_count = self.parked.len() - usize::from(accepting);
        if non_acc_count > MAX_ACTIVE_STACKS {
            return Err(Error::Unsupported(format!(
                "grammar branching exceeds {MAX_ACTIVE_STACKS} concurrent PDA states"
            )));
        }
        Ok(self.intern_parked(cg, accepting))
    }

    fn intern_parked(&mut self, cg: &CompiledGrammar, accepting: bool) -> u32 {
        let h = hash_configs(&self.parked);
        if let Some(bucket) = self.state_map.get(&h) {
            for &cand in bucket {
                if self.configs_of(cand) == self.parked.as_slice() {
                    return cand;
                }
            }
        }
        let cfg_start = self.all_configs.len() as u32;
        let cfg_len = self.parked.len() as u16;
        self.all_configs.extend_from_slice(&self.parked);
        let mut union_bytes = ByteSet::EMPTY;
        let mut has_terms = false;
        for &cfg in &self.parked {
            let (term_id, _) = unpack_config(cfg);
            if term_id != ACCEPTED_TERM {
                has_terms = true;
                union_bytes.union_with(&cg.terms[term_id as usize].set);
            }
        }
        let sid = self.states.len() as u32;
        self.states.push(DfaState {
            cfg_start,
            cfg_len,
            accepting,
            has_terms,
            row_ready: !has_terms,
            utf8_checked: !has_terms,
            union_bytes,
            self_loop_bytes: ByteSet::EMPTY,
            utf8_loop: None,
            uni_bytes: ByteSet::EMPTY,
            uni_next: DEAD_STATE,
            run: if has_terms { RUN_UNKNOWN } else { 0 },
            run_exact: !has_terms,
            utf8_uni: false,
            trans: if has_terms {
                [UNCOMPUTED; 256]
            } else {
                [DEAD_STATE; 256]
            },
        });
        self.state_map.entry(h).or_default().push(sid);
        sid
    }

    pub(super) fn step_single_byte(
        &mut self,
        cg: &CompiledGrammar,
        sid: u32,
        byte: u8,
    ) -> Result<u32> {
        let cached = self.states[sid as usize].trans[byte as usize];
        if cached != UNCOMPUTED {
            return Ok(cached);
        }
        if !self.states[sid as usize].union_bytes.contains(byte) {
            self.states[sid as usize].trans[byte as usize] = DEAD_STATE;
            return Ok(DEAD_STATE);
        }
        let mut seeds = Vec::new();
        let st = &self.states[sid as usize];
        let s = st.cfg_start as usize;
        let e = s + (st.cfg_len as usize);
        for &cfg_word in &self.all_configs[s..e] {
            let (term_id, stack_id) = unpack_config(cfg_word);
            if term_id != ACCEPTED_TERM {
                let term = cg.terms[term_id as usize];
                if term.set.contains(byte) {
                    seeds.push((term.next_pc, stack_id));
                }
            }
        }
        let next_sid = self.expand_seeds(cg, &seeds)?;
        self.states[sid as usize].trans[byte as usize] = next_sid;
        Ok(next_sid)
    }

    /// Populate all 256 byte transitions for `sid` (grouping bytes with identical active-terminal
    /// bitmasks) plus `self_loop_bytes` and machine-verified 8-state RFC-3629 `utf8_loop`.
    pub(super) fn ensure_full_row(&mut self, cg: &CompiledGrammar, sid: u32) -> Result<()> {
        if !self.states[sid as usize].row_ready {
            self.build_full_row_no_utf8(cg, sid)?;
        }
        if !self.states[sid as usize].utf8_checked {
            self.verify_utf8_loop(cg, sid)?;
        }
        Ok(())
    }

    pub(super) fn build_full_row_no_utf8(&mut self, cg: &CompiledGrammar, sid: u32) -> Result<()> {
        if self.states[sid as usize].row_ready {
            return Ok(());
        }
        let union = self.states[sid as usize].union_bytes;
        let cfg_start = self.states[sid as usize].cfg_start as usize;
        let cfg_len = self.states[sid as usize].cfg_len as usize;

        // Collect `(next_pc, stack_id, set)` for non-accepting configs (`<= MAX_ACTIVE_STACKS = 512`).
        let mut active_terms: Vec<(u32, u32, ByteSet)> = Vec::with_capacity(cfg_len);
        for &cfg_word in &self.all_configs[cfg_start..cfg_start + cfg_len] {
            let (term_id, stack_id) = unpack_config(cfg_word);
            if term_id != ACCEPTED_TERM {
                let t = cg.terms[term_id as usize];
                active_terms.push((t.next_pc, stack_id, t.set));
            }
        }

        let mut row = [DEAD_STATE; 256];
        let mut mask_cache: HashMap<[u64; 8], u32> = HashMap::new();
        let mut seeds: Vec<(u32, u32)> = Vec::with_capacity(active_terms.len());

        for (word_idx, &word) in union.0[..4].iter().enumerate() {
            let mut bits = word;
            while bits != 0 {
                let bit = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let byte = ((word_idx << 6) | bit) as u8;
                let existing = self.states[sid as usize].trans[byte as usize];
                if existing != UNCOMPUTED {
                    row[byte as usize] = existing;
                    continue;
                }
                let mut inc = [0u64; 8];
                for (ti, (_, _, set)) in active_terms.iter().enumerate() {
                    if set.contains(byte) {
                        inc[ti >> 6] |= 1u64 << (ti & 63);
                    }
                }
                let next_sid = if let Some(&ns) = mask_cache.get(&inc) {
                    ns
                } else {
                    seeds.clear();
                    for (w_i, &m_bits) in inc.iter().enumerate() {
                        let mut mb = m_bits;
                        while mb != 0 {
                            let tb = mb.trailing_zeros() as usize;
                            mb &= mb - 1;
                            let (npc, stk, _) = active_terms[(w_i << 6) | tb];
                            seeds.push((npc, stk));
                        }
                    }
                    let ns = self.expand_seeds(cg, &seeds)?;
                    mask_cache.insert(inc, ns);
                    ns
                };
                row[byte as usize] = next_sid;
            }
        }

        let mut self_loop = ByteSet::EMPTY;
        for b in 0..=255u8 {
            let ns = row[b as usize];
            if ns != DEAD_STATE && self.is_subset_state(sid, ns) {
                self_loop.insert(b);
            }
        }
        let (uni_next, uni_bytes) = super::run::largest_class(&row);
        let st = &mut self.states[sid as usize];
        st.trans = row;
        st.self_loop_bytes = self_loop;
        st.uni_next = uni_next;
        st.uni_bytes = uni_bytes;
        st.row_ready = true;
        Ok(())
    }

    fn verify_utf8_loop(&mut self, cg: &CompiledGrammar, sid: u32) -> Result<()> {
        self.states[sid as usize].utf8_checked = true;
        if self.states[sid as usize].utf8_loop.is_some() {
            return Ok(());
        }
        // Quick 2-word check: `union_bytes` at `u[0]` must cover all RFC-3629 starter bytes `0xC2..=0xF4`.
        let u0_union = self.states[sid as usize].union_bytes;
        const STARTERS_W3: u64 = !0x3u64; // 0xC2..=0xFF -> bits 2..=63 of word 3
        const STARTERS_W3_MASK: u64 = STARTERS_W3 & ((1u64 << (0xf4 - 0xc0 + 1)) - 1);
        if (u0_union.0[3] & STARTERS_W3_MASK) != STARTERS_W3_MASK {
            return Ok(());
        }
        let row0 = self.states[sid as usize].trans;
        let u = [
            sid,
            row0[0xc2],
            row0[0xe0],
            row0[0xe1],
            row0[0xed],
            row0[0xf0],
            row0[0xf1],
            row0[0xf4],
        ];
        if u.contains(&DEAD_STATE) {
            return Ok(());
        }
        for &us in &u[1..] {
            self.build_full_row_no_utf8(cg, us)?;
        }
        for s in 0..8u8 {
            let us = u[s as usize];
            for b in 0x80..=0xffu8 {
                if let Some(ns) = utf8_next_state(s, b) {
                    let target = self.states[us as usize].trans[b as usize];
                    if target == DEAD_STATE || !self.is_subset_state(u[ns as usize], target) {
                        return Ok(());
                    }
                }
            }
        }
        let asc = ByteSet([
            self.states[sid as usize].self_loop_bytes.0[0],
            self.states[sid as usize].self_loop_bytes.0[1],
            0,
            0,
        ]);
        for (s, &us) in u.iter().enumerate() {
            if self.states[us as usize].utf8_loop.is_none() {
                self.states[us as usize].utf8_loop = Some((s as u8, asc));
                self.states[us as usize].utf8_checked = true;
            }
        }
        Ok(())
    }
}

fn hash_configs(cfgs: &[u64]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64 ^ (cfgs.len() as u64);
    for &c in cfgs {
        h ^= c;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}
