//! Region planning: which nodes of an evaluation order fuse into one region (schedule safety,
//! slot and member limits, prologue eligibility).

use crate::array::Prim;
use crate::{Array, BinaryOp, UnaryOp};
use std::collections::HashMap;
use super::{HeadKind, MAX_MEMBERS, MAX_SLOTS, Role, head_kind, rope};

/// A planned region (indices into the evaluation order).
pub(crate) struct Region {
    pub members: Vec<usize>,
}

/// Region membership for an evaluation order: `region_of[i]` for multi-member regions.
pub(crate) struct Plan {
    pub region_of: Vec<Option<usize>>,
    pub regions: Vec<Region>,
}

/// `users[i]`: in-eval consumers of node i; `keep[i]`: node i is materialised regardless;
/// `roles[i]`: what node i may be (`role`); `pos`: each node's position in `order`;
/// `no_prologue`: heads that take no prologue (their kernel with one could not run).
pub(crate) fn plan(order: &[Array], pos: &crate::eval::Positions, users: &[Vec<usize>], keep: &[bool], roles: &[Role], no_prologue: &[usize]) -> Plan {
    let mut region_of: Vec<Option<usize>> = vec![None; order.len()];
    // working regions: members (order indices); merged regions are emptied
    let mut regions: Vec<Vec<usize>> = vec![];
    let kinds: Vec<Option<HeadKind>> = roles.iter().map(|r| if let Role::Head(h) = r { Some(*h) } else { None }).collect();
    let heads: Vec<bool> = kinds.iter().map(Option::is_some).collect();
    let aliases: Vec<bool> = roles.iter().map(|r| *r == Role::Alias).collect();
    let mut ropes: Vec<bool> = vec![false; order.len()];
    let mut costly: Vec<bool> = vec![false; order.len()];
    let mut inputs_of: Vec<Option<Vec<Array>>> = Vec::with_capacity(order.len());
    for (i, a) in order.iter().enumerate() {
        inputs_of.push(if roles[i] == Role::Opaque {
            None
        } else {
            a.pending().map(|(p, ins)| {
                ropes[i] = roles[i] == Role::Elementwise && matches!(p, Prim::Rope { .. });
                costly[i] = roles[i] == Role::Elementwise && costly_prologue(p);
                ins
            })
        });
    }
    for (idx, node) in order.iter().enumerate() {
        let Some(inputs) = &inputs_of[idx] else { continue };
        if heads[idx] {
            // a head starts its own region, or (a row head) joins the region computing its row
            // input as that region's prologue
            if kinds[idx].is_some_and(HeadKind::takes_prologue)
                && !no_prologue.contains(&idx)
                && let Some(r) = pos.get(&inputs[0].ptr_id()).and_then(|&p| region_of[p])
            {
                let mut members = regions[r].clone();
                members.push(idx);
                if valid(order, &inputs_of, &kinds, &ropes, &costly, pos, users, keep, &members) {
                    regions[r] = members;
                    region_of[idx] = Some(r);
                    continue;
                }
            }
            regions.push(vec![idx]);
            region_of[idx] = Some(regions.len() - 1);
            continue;
        }
        if aliases[idx] {
            // an alias view joins only its source's region (it is a bit move of a member)
            let r = pos.get(&inputs[0].ptr_id()).and_then(|&p| region_of[p]);
            if let Some(r) = r {
                let mut members = regions[r].clone();
                members.push(idx);
                if valid(order, &inputs_of, &kinds, &ropes, &costly, pos, users, keep, &members) {
                    regions[r] = members;
                    region_of[idx] = Some(r);
                }
            }
            continue;
        }
        // candidate regions: those of same-shape fusible inputs
        let mut cands: Vec<usize> = vec![];
        for i in inputs {
            if let Some(&p) = pos.get(&i.ptr_id())
                && let Some(r) = region_of[p]
                && i.shape() == node.shape()
                && !cands.contains(&r)
            {
                cands.push(r);
            }
        }
        let with = |rs: &[usize]| {
            let mut m: Vec<usize> = rs.iter().flat_map(|&r| regions[r].iter().copied()).collect();
            m.push(idx);
            m.sort_unstable();
            m
        };
        let mut members = with(&cands);
        if cands.len() > 1 && !valid(order, &inputs_of, &kinds, &ropes, &costly, pos, users, keep, &members) {
            // all candidates together do not form a valid region (e.g. two heads): join the
            // one whose last member is latest that does, leaving the others as they are
            let mut by_last: Vec<usize> = cands.clone();
            by_last.sort_by_key(|&r| std::cmp::Reverse(regions[r].last().copied()));
            if let Some(r) = by_last.into_iter().find(|&r| valid(order, &inputs_of, &kinds, &ropes, &costly, pos, users, keep, &with(&[r]))) {
                cands = vec![r];
                members = with(&cands);
            }
        }
        if cands.is_empty() || !valid(order, &inputs_of, &kinds, &ropes, &costly, pos, users, keep, &members) {
            regions.push(vec![idx]);
            region_of[idx] = Some(regions.len() - 1);
            continue;
        }
        let target = cands[0];
        for &r in &cands {
            regions[r].clear();
        }
        for &m in &members {
            region_of[m] = Some(target);
        }
        regions[target] = members;
    }
    // keep multi-member regions only, renumbered
    let mut out = vec![];
    let mut renum: HashMap<usize, usize> = HashMap::new();
    let mut final_of = vec![None; order.len()];
    for (i, r) in region_of.iter().enumerate() {
        if let Some(r) = *r
            && regions[r].iter().filter(|&&m| !aliases[m]).count() > 1
        {
            let id = *renum.entry(r).or_insert_with(|| {
                out.push(Region { members: regions[r].clone() });
                out.len() - 1
            });
            final_of[i] = Some(id);
        }
    }
    Plan { region_of: final_of, regions: out }
}

/// An op too costly to recompute in every column group of a matvec prologue: measured, a
/// SwiGLU prologue on the down projection costs more than the dispatch it saves (MATMUL_TUNING.md,
/// "q/k-norm + RoPE and SwiGLU"); the transcendentals and the division are as costly.
fn costly_prologue(p: Prim) -> bool {
    matches!(p, Prim::SwiGlu | Prim::Rope { .. } | Prim::Binary(BinaryOp::Div) | Prim::Unary(UnaryOp::Exp | UnaryOp::Log | UnaryOp::Sqrt | UnaryOp::Rsqrt))
}

/// Size limits hold, at most one head, and every external input precedes the first member.
#[allow(clippy::too_many_arguments)]
fn valid(
    order: &[Array],
    inputs_of: &[Option<Vec<Array>>],
    kinds: &[Option<HeadKind>],
    ropes: &[bool],
    costly: &[bool],
    pos: &crate::eval::Positions,
    users: &[Vec<usize>],
    keep: &[bool],
    members: &[usize],
) -> bool {
    let head_slots: Vec<usize> = members.iter().filter_map(|&m| kinds[m].map(HeadKind::slots)).collect();
    if members.len() > MAX_MEMBERS || head_slots.len() > 1 {
        return false;
    }
    let first = members[0];
    let ids: std::collections::HashSet<*const crate::array::Node> = members.iter().map(|&m| order[m].ptr_id()).collect();
    // externals as codegen binds them: one buffer per (node, shape indexed in); a head's own
    // inputs are bound through its head slots instead
    let mut externals: Vec<(*const crate::array::Node, &[usize])> = vec![];
    for &m in members {
        for (n_in, i) in inputs_of[m].iter().flatten().enumerate() {
            if ids.contains(&i.ptr_id()) {
                if kinds[m].is_some() && !(n_in == 0 && kinds[m].is_some_and(HeadKind::takes_prologue)) {
                    return false; // a head cannot read a value computed in its own dispatch
                }
                continue;
            }
            if pos.get(&i.ptr_id()).is_some_and(|&p| p >= first) {
                return false; // computed after the region would run
            }
            // indexed in the consumer's shape, except a rope's tables: in their own (`codegen`)
            let shape = if ropes[m] && n_in > 0 { i.shape() } else { order[m].shape() };
            let e = (i.ptr_id(), shape);
            if kinds[m].is_none() && !externals.contains(&e) {
                externals.push(e);
            }
        }
    }
    // a matvec's prologue runs in every column group: only cheap ones (MATMUL_TUNING.md)
    if let Some(&h) = members.iter().find(|&&m| matches!(kinds[m], Some(HeadKind::Matvec1 | HeadKind::Matvec4 | HeadKind::SegMatvec1 | HeadKind::SegMatvec4)))
        && members.iter().any(|&m| m < h && costly[m])
    {
        return false;
    }
    let with_rope = members.iter().any(|&m| ropes[m]);
    if !prologue_ok(inputs_of, kinds, pos, members) || (with_rope && !rope::ok(order, inputs_of, kinds, ropes, members)) {
        return false;
    }
    // outputs: members kept or consumed outside this member set (exactly what will be written
    // if the region stays as is; growing it can only remove outputs of existing members)
    let outputs = members.iter().filter(|&&m| keep[m] || users[m].iter().any(|u| members.binary_search(u).is_err())).count();
    head_slots.iter().sum::<usize>() + externals.len() + outputs < MAX_SLOTS // + 1 layout
}

/// The members (positions in `members`) that compute a prologue head's row input: the head's
/// x and its ancestors within the region. Empty without a prologue.
pub(super) fn prologue_of(members: &[Array]) -> Vec<bool> {
    let mut pro = vec![false; members.len()];
    let Some((h, x)) = members.iter().enumerate().find_map(|(j, m)| {
        let (_, ins) = m.pending()?;
        head_kind(m)?;
        let x = ins.first()?.ptr_id();
        Some((j, members.iter().position(|o| o.ptr_id() == x)?))
    }) else {
        return pro;
    };
    pro[x] = true;
    for j in (0..h).rev() {
        if pro[j]
            && let Some((_, ins)) = members[j].pending()
        {
            for i in ins {
                if let Some(k) = members.iter().position(|o| o.ptr_id() == i.ptr_id()) {
                    pro[k] = true;
                }
            }
        }
    }
    pro
}

/// A region with a prologue is well formed: every member before the head computes its row
/// input (no unrelated member would have an index to run at), and only RMSNorm's epilogue
/// (per input element) may read prologue members.
fn prologue_ok(inputs_of: &[Option<Vec<Array>>], kinds: &[Option<HeadKind>], pos: &crate::eval::Positions, members: &[usize]) -> bool {
    // `prologue_of` on order indices (members are sorted): the head's x and its in-region
    // ancestors before the head
    let Some(hl) = members.iter().position(|&m| kinds[m].is_some()) else { return true };
    let h = members[hl];
    let local = |a: &Array| pos.get(&a.ptr_id()).and_then(|p| members.binary_search(p).ok());
    let mut pro = vec![false; members.len()];
    let Some(x) = inputs_of[h].as_ref().and_then(|ins| ins.first()).and_then(local) else { return true };
    pro[x] = true;
    for j in (0..hl).rev() {
        if pro[j] {
            for i in inputs_of[members[j]].iter().flatten() {
                if let Some(k) = local(i) {
                    pro[k] = true;
                }
            }
        }
    }
    let per_element = kinds[h] == Some(HeadKind::RmsNorm);
    members.iter().zip(&pro).all(|(&m, &p)| {
        if m < h {
            return p;
        }
        m == h || per_element || inputs_of[m].iter().flatten().all(|i| !local(i).is_some_and(|k| pro[k]))
    })
}
