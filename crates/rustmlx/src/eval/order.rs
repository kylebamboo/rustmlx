//! Evaluation order: the pending nodes reachable from the roots, depth-first, then grouped by
//! dependency level within windows (`ordered`), with each node's position, built once and
//! shared by liveness, the plan-cache key and fusion planning.

use crate::array::{Array, Node, Prim, State};
use std::collections::HashMap;

/// Nodes per window of the level sort: bounds how far a node moves from its depth-first
/// position (and so how many extra intermediates are live at once). Qwen3 0.6B decode
/// (docs/PERFORMANCE.md, "Performance analysis"): 500 barriers per token without the sort, 419 with
/// windows of 64, 417-418 with 256 or 4096 (same speed), so 64.
const LEVEL_WINDOW: usize = 64;

/// Position of each node of an evaluation order (only nodes in the order).
pub(crate) type Positions = HashMap<*const Node, usize, PtrHash>;

/// Hasher for node addresses (maps keyed by `*const Node`, built every eval): a multiplicative
/// hash of the address, much cheaper than the default SipHash. Lookups only: no decision
/// depends on a map's iteration order.
#[derive(Default, Clone, Copy)]
pub(crate) struct PtrHash(u64);

impl std::hash::Hasher for PtrHash {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(8) ^ u64::from(b)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        }
    }
    fn write_usize(&mut self, v: usize) {
        // nodes are 8-byte aligned at least: the low bits carry nothing; fold the high half in
        let h = (v as u64 ^ self.0).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        self.0 = h ^ (h >> 32);
    }
}

impl std::hash::BuildHasher for PtrHash {
    type Hasher = PtrHash;
    fn build_hasher(&self) -> PtrHash {
        PtrHash(0)
    }
}

/// Not (yet) in the depth-first order: on the stack, or already evaluated.
const NONE: usize = usize::MAX;

/// Post-order DFS over pending nodes (iterative; graphs can be deep), with each node's level
/// (1 + the largest level of its in-eval inputs, 0 without any) and the visited map (a node's
/// depth-first position, or NONE).
fn depth_first(roots: &[&Array]) -> (Vec<Array>, Vec<usize>, Positions) {
    let mut order = vec![];
    let mut level: Vec<usize> = vec![];
    let mut seen: Positions = HashMap::default();
    let mut stack: Vec<(Array, bool)> = roots.iter().rev().map(|a| ((*a).clone(), false)).collect();
    while let Some((a, expanded)) = stack.pop() {
        if expanded {
            // its inputs are all emitted (post-order); one that is not in the order (evaluated,
            // possibly concurrently) adds no level
            let l = match &*a.0.state() {
                State::Pending { inputs, .. } => inputs.iter().filter_map(|x| seen.get(&x.ptr_id())).filter(|&&j| j != NONE).map(|&j| level[j] + 1).max().unwrap_or(0),
                State::Ready(_) => 0,
            };
            if let Some(p) = seen.get_mut(&a.ptr_id()) {
                *p = order.len();
            }
            level.push(l);
            order.push(a);
            continue;
        }
        if seen.contains_key(&a.ptr_id()) {
            continue;
        }
        seen.insert(a.ptr_id(), NONE);
        // the inputs are pushed above the node's expanded marker (popped first), without
        // cloning the input list
        let node = a.clone();
        let state = node.0.state();
        let State::Pending { inputs, .. } = &*state else { continue };
        stack.push((a, true));
        for i in inputs.iter().rev() {
            if !seen.contains_key(&i.ptr_id()) {
                stack.push((i.clone(), false));
            }
        }
    }
    (order, level, seen)
}

/// Post-order DFS over pending nodes.
pub(super) fn topo_order(roots: &[&Array]) -> Vec<Array> {
    depth_first(roots).0
}

fn is_sinkable(a: &Array) -> bool {
    match &*a.0.state() {
        State::Pending { prim, .. } => matches!(
            prim,
            Prim::Binary(_) | Prim::Unary(_) | Prim::Cast | Prim::Compare(_) | Prim::Where
        ),
        State::Ready(_) => false,
    }
}

/// A topological order that lets independent nodes run concurrently while keeping fusible
/// elementwise/view side-branches adjacent to their first consumer: within each window of
/// `LEVEL_WINDOW` consecutive nodes of the depth-first order, heavy/head/opaque nodes keep their
/// scaled level `LEVEL_WINDOW * level[i]` so independent projections batch without barriers, while
/// fusible elementwise/view nodes sink toward `min_consumer_eff - 1` (`eff[u] < eff[v]` on every
/// edge since `LEVEL_WINDOW * (level[v] - level[u]) >= LEVEL_WINDOW > window_depth`).
pub(super) fn ordered(roots: &[&Array]) -> (Vec<Array>, Positions) {
    let (order, level, mut pos) = depth_first(roots);
    let mut idx: Vec<usize> = (0..order.len()).collect();
    for (ci, w) in idx.chunks_mut(LEVEL_WINDOW).enumerate() {
        let (w0, len) = (ci * LEVEL_WINDOW, w.len());
        let mut eff = [0usize; LEVEL_WINDOW];
        let mut min_c = [usize::MAX; LEVEL_WINDOW];
        for local in 0..len {
            eff[local] = level[w0 + local] * LEVEL_WINDOW;
        }
        for local in (0..len).rev() {
            if level[w0 + local] > 0 && min_c[local] != usize::MAX && is_sinkable(&order[w0 + local]) {
                eff[local] = eff[local].max(min_c[local] - 1);
            }
            let my_eff = eff[local];
            if let State::Pending { inputs, .. } = &*order[w0 + local].0.state() {
                for inp in inputs {
                    if let Some(&p) = pos.get(&inp.ptr_id())
                        && p >= w0
                        && p < w0 + len
                    {
                        min_c[p - w0] = min_c[p - w0].min(my_eff);
                    }
                }
            }
        }
        w.sort_by_key(|&i| eff[i - w0]); // stable
    }
    let mut slots: Vec<Option<Array>> = order.into_iter().map(Some).collect();
    let order: Vec<Array> = idx.into_iter().filter_map(|i| slots[i].take()).collect();
    // the visited map, reused: only this order's nodes, at their new positions
    pos.clear();
    pos.extend(order.iter().enumerate().map(|(i, a)| (a.ptr_id(), i)));
    (order, pos)
}
