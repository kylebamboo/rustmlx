//! RoPE members of a fused region (docs/FP_CONTRACT_ROPE.md "Fusion").
//!
//! A rope member at index i needs its input at i and at its rotation partner. The partner's
//! input is recomputed by the region's "chain" for that rope: the in-region ancestors of the
//! rope's input, each computed at the partner index exactly as at i (stored bits, the same
//! ops). When the chain reaches an RMSNorm head, the head's stored output at the partner is the
//! norm body's `at(gi)`: the same expression over the same row's r, so the same bits. Pairs
//! never leave a rope row of d elements, and a rope row lies inside one norm row when the norm
//! row length is a multiple of d; that is checked here, as is everything else the generator
//! relies on (no rope in a chain, no rope with any other head or in a prologue).

use super::{HeadKind, head_kind};
use crate::Array;

/// What the generator needs for one rope member.
pub(super) struct RopeGen {
    pub member: usize,
    /// the class of the rope's shape (gives d and T) and of its tables (gives dims / 2)
    pub class: usize,
    pub table_class: usize,
    /// the externals holding the cos and sin tables (offsets in the layout)
    pub cos: usize,
    pub sin: usize,
}

/// The chain of member `j`'s input 0: in-region ancestors (positions in `members`), not
/// traversing past a head, and whether it contains the head.
pub(super) fn chain(members: &[Array], j: usize) -> (Vec<bool>, bool) {
    let pos = |a: &Array| members.iter().position(|m| m.ptr_id() == a.ptr_id());
    let mut set = vec![false; members.len()];
    let Some((_, ins)) = members[j].pending() else { return (set, false) };
    if let Some(k) = ins.first().and_then(pos) {
        set[k] = true;
    }
    let mut at = false;
    for k in (0..j).rev() {
        if !set[k] {
            continue;
        }
        if head_kind(&members[k]).is_some() {
            at = true; // the head's value comes from the body (`at`), not from its inputs
            continue;
        }
        for i in members[k].pending().map(|(_, i)| i).unwrap_or_default() {
            if let Some(p) = pos(&i) {
                set[p] = true;
            }
        }
    }
    (set, at)
}

/// Every rope member of a planned region can be generated. `members` are evaluation-order
/// indices (sorted), with the planner's per-node inputs, head and rope flags.
pub(super) fn ok(order: &[Array], inputs_of: &[Option<Vec<Array>>], kinds: &[Option<HeadKind>], ropes: &[bool], members: &[usize]) -> bool {
    let head = members.iter().copied().find(|&m| kinds[m].is_some());
    let local = |a: &Array| members.iter().position(|&m| order[m].ptr_id() == a.ptr_id());
    for (jl, &j) in members.iter().enumerate() {
        if !ropes[j] {
            continue;
        }
        if u32::try_from(order[j].size()).is_err() {
            return false;
        }
        if let Some(h) = head
            && (kinds[h] != Some(HeadKind::RmsNorm) || j < h)
        {
            return false;
        }
        // the chain, as `chain` computes it
        let mut set = vec![false; members.len()];
        if let Some(k) = inputs_of[j].as_ref().and_then(|ins| ins.first()).and_then(local) {
            set[k] = true;
        }
        let mut at = false;
        for kl in (0..jl).rev() {
            if !set[kl] {
                continue;
            }
            let k = members[kl];
            if ropes[k] {
                return false; // no rope in a rope's chain
            }
            if kinds[k].is_some() {
                at = true;
                continue;
            }
            for i in inputs_of[k].iter().flatten() {
                if let Some(p) = local(i) {
                    set[p] = true;
                }
            }
        }
        if at {
            let row = head.and_then(|h| inputs_of[h].as_ref()).and_then(|ins| ins.first().and_then(|x| x.shape().last().copied()));
            let d = order[j].shape().last().copied().unwrap_or(0);
            if !row.is_some_and(|r| d > 0 && r % d == 0) {
                return false;
            }
        }
    }
    true
}
