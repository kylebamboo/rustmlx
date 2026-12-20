//! Run lengths over a DFA state's single-successor byte class: how far a bounded
//! (`maxLength` / `{m,n}`) repetition is guaranteed to stay live, so trie walks can bulk-accept
//! whole vocab subtrees in counted states that have no self-loop.

use super::dfa::{CompiledGrammar, DEAD_STATE, PdaDfaCache, RUN_CAP, RUN_UNKNOWN, UNCOMPUTED};
use super::pda::ByteSet;
use super::vocab_trie::utf8_next_state;
use crate::Result;

impl PdaDfaCache {
    /// Whether a walk must call [`Self::ensure_run`] on `sid` before trusting its `run`.
    #[inline]
    pub(super) fn run_needs_work(&self, sid: u32) -> bool {
        let st = &self.states[sid as usize];
        st.run == RUN_UNKNOWN || (!st.run_exact && st.run < RUN_CAP / 2)
    }

    /// Compute [`DfaState::run`] for `sid` (and every state on its `uni_next` chain up to
    /// `RUN_CAP` steps), building their rows as needed. Afterwards `!run_needs_work(sid)`.
    pub(super) fn ensure_run(&mut self, cg: &CompiledGrammar, sid: u32) -> Result<()> {
        if !self.run_needs_work(sid) {
            return Ok(());
        }
        let mut chain: Vec<u32> = Vec::new();
        let mut cur = sid;
        // (run, exact) of the last chain state; earlier states get `1 + next`.
        let tail = loop {
            // Only `sid`'s own row can fail here (the walk needs it anyway); later chain states
            // were built by the look-ahead below.
            self.build_full_row_no_utf8(cg, cur)?;
            // Speculative: a state the UTF-8 probe cannot expand just gets no character runs.
            let u8u = self.check_utf8_uni(cg, cur).unwrap_or(false);
            self.states[cur as usize].utf8_uni = u8u;
            chain.push(cur);
            let st = &self.states[cur as usize];
            let (uni, nx) = (st.uni_bytes, st.uni_next);
            if nx == DEAD_STATE || uni.is_empty() {
                break (0, true);
            }
            if uni.is_subset_of(&st.self_loop_bytes) && (!u8u || self.is_subset_state(cur, nx)) {
                // Every successor is a config-superset: any string over `uni` stays live.
                break (RUN_CAP, true);
            }
            if chain.len() >= RUN_CAP as usize {
                break (1, false);
            }
            // Look-ahead may reach states no vocab token ever needs; one that cannot be expanded
            // (e.g. PDA branching cap) ends the chain instead of failing the mask. `run = 1`
            // stays a valid lower bound because `nx` itself is live.
            if self.build_full_row_no_utf8(cg, nx).is_err() {
                break (1, true);
            }
            if self.states[nx as usize].uni_bytes != uni {
                break (1, true);
            }
            if !self.run_needs_work(nx) {
                let nst = &self.states[nx as usize];
                if nst.utf8_uni != u8u {
                    break (1, true);
                }
                break (nst.run.saturating_add(1).min(RUN_CAP), nst.run_exact);
            }
            cur = nx;
        };
        // A chain step also needs equal `utf8_uni`; the loop above only learns it for `nx` on the
        // next iteration, so cut the chain at the first change.
        if let Some(cut) = chain.windows(2).position(|w| self.states[w[0] as usize].utf8_uni != self.states[w[1] as usize].utf8_uni) {
            let head = &chain[..=cut];
            let mut run = 1u16;
            for &s in head.iter().rev() {
                let st = &mut self.states[s as usize];
                st.run = run;
                st.run_exact = true;
                run = run.saturating_add(1).min(RUN_CAP);
            }
            return Ok(());
        }
        let (mut run, exact) = tail;
        for &s in chain.iter().rev() {
            let st = &mut self.states[s as usize];
            st.run = run;
            st.run_exact = exact;
            run = run.saturating_add(1).min(RUN_CAP);
        }
        Ok(())
    }

    /// Whether every valid multi-byte UTF-8 character read from `sid` stays live and ends on a
    /// config-superset of `uni_next(sid)` (mirrors [`Self::verify_utf8_loop`], whose target is
    /// `sid` itself).
    fn check_utf8_uni(&mut self, cg: &CompiledGrammar, sid: u32) -> Result<bool> {
        let target = self.states[sid as usize].uni_next;
        if target == DEAD_STATE {
            return Ok(false);
        }
        let row0 = self.states[sid as usize].trans;
        let u = [sid, row0[0xc2], row0[0xe0], row0[0xe1], row0[0xed], row0[0xf0], row0[0xf1], row0[0xf4]];
        if u.contains(&DEAD_STATE) || u.contains(&UNCOMPUTED) {
            return Ok(false);
        }
        for &us in &u[1..] {
            self.build_full_row_no_utf8(cg, us)?;
        }
        for s in 0..8u8 {
            let us = u[s as usize];
            for b in 0x80..=0xffu8 {
                if let Some(ns) = utf8_next_state(s, b) {
                    let want = if ns == 0 { target } else { u[ns as usize] };
                    let got = self.states[us as usize].trans[b as usize];
                    if got == DEAD_STATE || !self.is_subset_state(want, got) {
                        return Ok(false);
                    }
                }
            }
        }
        Ok(true)
    }
}

/// The non-dead successor reached by the most bytes of `row`, and those bytes.
pub(super) fn largest_class(row: &[u32; 256]) -> (u32, ByteSet) {
    let mut best = (DEAD_STATE, 0u32);
    let mut seen: Vec<(u32, u32)> = Vec::with_capacity(8);
    for &ns in row {
        if ns == DEAD_STATE || ns == UNCOMPUTED {
            continue;
        }
        let n = match seen.iter_mut().find(|(s, _)| *s == ns) {
            Some(e) => {
                e.1 += 1;
                e.1
            }
            None => {
                seen.push((ns, 1));
                1
            }
        };
        if n > best.1 {
            best = (ns, n);
        }
    }
    let mut set = ByteSet::EMPTY;
    if best.0 != DEAD_STATE {
        for (b, &ns) in row.iter().enumerate() {
            if ns == best.0 {
                set.insert(b as u8);
            }
        }
    }
    (best.0, set)
}

