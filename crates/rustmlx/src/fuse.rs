//! Eval-time fusion of elementwise regions into generated kernels (docs/FP_CONTRACT.md).
//!
//! A region is a set of elementwise nodes (binary, unary, cast, copy, compare, where) of one
//! output shape, connected through same-shape edges, on the GPU. It runs as one dispatch
//! that computes every member per element and writes the members needed outside the region
//! (consumed by a non-member in this eval, or an eval root). An unwritten member simply stays
//! unevaluated with its inputs intact: anything that evaluates it later recomputes it, with
//! the same bits. Each member is computed exactly as its own kernel would: its inputs are
//! the *stored bits* of their producers (external loads, or a member's bits kept in a
//! register), loaded with the producer's dtype, one op, stored with the member's dtype. The
//! result is bit-identical to the unfused graph by construction.
//!
//! Safety of the schedule: a region runs at the position of its first member and requires
//! every external input to come earlier in evaluation order than that member, so no region
//! can depend on a non-member that itself depends on the region.
//!
//! Epilogues: a region may contain one *head*, a matmul or a sum/mean/max row reduction. The
//! head's own kernel body runs unchanged (same accumulation order, same final rounding) and
//! hands each stored output (bits, row-major index) to an epilogue visitor that runs the
//! elementwise members at that index, exactly as the elementwise-only kernel would. The
//! head's output is written only if needed outside the region, like any member.
//!
//! Prologues: a row head (a sum, or RMSNorm) may also take its row input `x` from members
//! of its region: the head's body reads x element by element from a generated `pro`
//! function that computes those members (each from stored bits, exactly as above) instead of
//! from a buffer. The body's accumulation order and roundings are unchanged; it calls `pro`
//! for each element in its usual order, and the prologue's materialised members are written
//! in the first pass over the row. RMSNorm's epilogue runs per element (the same index as
//! its input), so its epilogue members may also read prologue members (recomputed, same bits).

use crate::array::Prim;
use crate::layout::broadcast_strides;
use crate::{Array, BinaryOp, CompareOp, Dtype, Result, UnaryOp};
use kernels::MAX_DIMS;
use std::collections::HashMap;

use msl::{ExtAddr, ext_addr};
mod msl;
mod rope;

/// Buffer slots: head inputs (<= 4) + externals + member outputs (at most one per member)
/// + 1 layout must stay within Metal's 31.
const MAX_SLOTS: usize = 31;
const MAX_MEMBERS: usize = 36;

/// A region head: a producer whose kernel hands each stored output to the region epilogue.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub(crate) enum HeadKind {
    Matmul,
    MatmulSmall,
    /// a matmul with M <= 16 rows: the matrix-vector schedule (same definition,
    /// same bits; `eval::matmul::kernel`)
    Matvec1,
    Matvec4,
    Matvec8,
    Matvec16,
    /// opt-in segmented split-K dense matmul (`docs/FP_CONTRACT_DENSE_SPLIT_K.md`)
    SegMatmul,
    SegMatvec1,
    SegMatvec4,
    Sum,
    Mean,
    Max,
    /// RMSNorm over the last axis (x, w): an elementwise epilogue per output element.
    RmsNorm,
}

impl HeadKind {
    /// Buffer slots taken by the head's inputs and parameters.
    pub(crate) fn slots(self) -> usize {
        match self {
            HeadKind::Matmul
            | HeadKind::MatmulSmall
            | HeadKind::Matvec1
            | HeadKind::Matvec4
            | HeadKind::Matvec8
            | HeadKind::Matvec16
            | HeadKind::SegMatmul
            | HeadKind::SegMatvec1
            | HeadKind::SegMatvec4 => 3,
            HeadKind::Mean => 4,
            HeadKind::Sum | HeadKind::Max => 3,
            HeadKind::RmsNorm => 7,
        }
    }

    /// Whether the head can read its row input `x` (a matvec: its `A`) from members of its
    /// own region (kept to `M <= 4` so multi-row `M = 5..16` inputs are not recomputed across column groups).
    pub(crate) fn takes_prologue(self) -> bool {
        matches!(self, HeadKind::Sum | HeadKind::RmsNorm | HeadKind::Matvec1 | HeadKind::Matvec4 | HeadKind::SegMatvec1 | HeadKind::SegMatvec4)
    }
}

/// Whether `a` can head a region (and how).
pub(crate) fn head_kind(a: &Array) -> Option<HeadKind> {
    let (prim, inputs) = a.pending()?;
    head_kind_of(a, prim, &inputs)
}

/// What planning may make of a node. Computed once per eval from the node, its primitive and
/// its inputs (`eval::plan::liveness`); it is part of the plan-cache key, so a node whose role
/// is `Opaque` contributes only its structure to the key (planning reads nothing else of it).
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub(crate) enum Role {
    /// never a region member
    Opaque,
    /// an elementwise member (binary, unary, cast, copy, compare, where, SwiGLU, RoPE)
    Elementwise,
    /// an alias view (a bit move of its source inside the source's region)
    Alias,
    Head(HeadKind),
}

impl Role {
    /// Compact code for the plan-cache key.
    pub(crate) fn code(self) -> u64 {
        match self {
            Role::Opaque => 0,
            Role::Elementwise => 1,
            Role::Alias => 2,
            Role::Head(h) => 3 + h as u64,
        }
    }
}

/// The role of pending node `a` with primitive `prim` and `inputs` (a head first, as `plan`
/// tests them; the three cases have disjoint primitives).
pub(crate) fn role(a: &Array, prim: Prim, inputs: &[Array]) -> Role {
    if let Some(h) = head_kind_of(a, prim, inputs) {
        Role::Head(h)
    } else if alias_view_of(a, prim, inputs) {
        Role::Alias
    } else if fusible_prim(a, prim) {
        Role::Elementwise
    } else {
        Role::Opaque
    }
}

fn head_kind_of(a: &Array, prim: Prim, inputs: &[Array]) -> Option<HeadKind> {
    if a.device() != crate::Device::Gpu || a.size() == 0 || a.ndim() > MAX_DIMS || matches!(a.dtype(), Dtype::U32) {
        return None;
    }
    match prim {
        Prim::Matmul | Prim::SegMatmul => {
            if inputs.len() != 2 || inputs[0].dtype() != inputs[1].dtype() || !(a.dtype() == inputs[0].dtype() || a.dtype() == Dtype::F32) {
                return None;
            }
            let seg = prim == Prim::SegMatmul;
            crate::eval::matmul_params(&inputs[0], &inputs[1]).ok().map(|p| {
                if seg {
                    match crate::eval::matmul::seg_kernel(&p, false) {
                        "seg_matvec1" => HeadKind::SegMatvec1,
                        "seg_matvec4" => HeadKind::SegMatvec4,
                        _ => HeadKind::SegMatmul,
                    }
                } else {
                    match crate::eval::matmul::kernel(&p) {
                        "matvec1" => HeadKind::Matvec1,
                        "matvec4" => HeadKind::Matvec4,
                        "matvec8" => HeadKind::Matvec8,
                        "matvec16" => HeadKind::Matvec16,
                        "matmul_small" => HeadKind::MatmulSmall,
                        _ => HeadKind::Matmul,
                    }
                }
            })
        }
        _ if inputs.iter().any(|i| i.dtype() != a.dtype()) => None,
        Prim::Reduce(op) => {
            let row = *inputs[0].shape().last()?;
            if kernels::row_len(row).is_err() || u32::try_from(inputs[0].offset()).is_err() || row == 0 {
                return None;
            }
            match op {
                crate::array::ReduceOp::Sum => Some(HeadKind::Sum),
                crate::array::ReduceOp::Mean => Some(HeadKind::Mean),
                crate::array::ReduceOp::Max => Some(HeadKind::Max),
                crate::array::ReduceOp::Argmax => None,
            }
        }
        Prim::RmsNorm { .. } => {
            let row = *inputs[0].shape().last()?;
            let fits = |v: usize| u32::try_from(v).is_ok();
            (row > 0 && kernels::row_len(row).is_ok() && fits(inputs[0].offset()) && fits(inputs[1].offset()) && inputs[1].size() == row).then_some(HeadKind::RmsNorm)
        }
        _ => None,
    }
}

/// A planned region (indices into the evaluation order).
pub(crate) struct Region {
    pub members: Vec<usize>,
}

/// Region membership for an evaluation order: `region_of[i]` for multi-member regions.
pub(crate) struct Plan {
    pub region_of: Vec<Option<usize>>,
    pub regions: Vec<Region>,
}

/// Row-major contiguous (size-1 dimensions may have any stride).
fn row_major(a: &Array) -> bool {
    let mut expect = 1isize;
    for (&d, &st) in a.shape().iter().zip(a.strides()).rev() {
        if d != 1 && st != expect {
            return false;
        }
        expect *= d as isize;
    }
    true
}

/// A view that addresses element `i` exactly where its input does (both row-major
/// contiguous at offset 0, same size, same device): inside a region it is a bit move.
fn alias_view_of(a: &Array, prim: Prim, inputs: &[Array]) -> bool {
    if a.device() != crate::Device::Gpu || a.size() == 0 || a.ndim() > MAX_DIMS || a.offset() != 0 {
        return false;
    }
    let Some(src) = inputs.first() else { return false };
    prim == Prim::View && src.device() == a.device() && src.size() == a.size() && src.offset() == 0 && row_major(a) && row_major(src) && src.ndim() <= MAX_DIMS
}

fn fusible_prim(a: &Array, prim: Prim) -> bool {
    a.device() == crate::Device::Gpu
        && a.size() != 0
        && a.ndim() <= MAX_DIMS
        && matches!(prim, Prim::Binary(_) | Prim::Unary(_) | Prim::Cast | Prim::Copy | Prim::Compare(_) | Prim::Where | Prim::SwiGlu | Prim::Rope { .. })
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
fn prologue_of(members: &[Array]) -> Vec<bool> {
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

/// One member: its primitive, output dtype and operands (with their dtypes).
type Member = (Prim, Dtype, Vec<(Src, Dtype)>);

/// Where a member's operand comes from (a head's inputs are bound by the head itself).
enum Src {
    Ext(usize),
    Member(usize),
}

/// The generated kernel for a region: (name, source, external inputs in buffer order).
/// Bumped whenever the generator's output changes, so old cache entries can never match.
const GENERATOR_VERSION: u8 = 12;

/// A generated region kernel: its name, full structural key (its identity: the name is a
/// hash of it), source if not cached yet, the externals in buffer order with the shape class
/// each is indexed in, the class shapes, and the head.
pub(crate) struct Generated {
    pub name: String,
    pub key: Vec<u8>,
    pub source: Option<String>,
    pub externals: Vec<Array>,
    /// Where each external comes from: (member, input index) of its first use.
    pub ext_refs: Vec<(usize, usize)>,
    pub ext_class: Vec<usize>,
    pub classes: Vec<Vec<usize>>,
    pub head: Option<(usize, HeadKind)>,
}

/// Generate (or find cached) the kernel for a region. `cached(name, key)` consults the
/// generated-kernel cache (and reports hash collisions as errors).
pub(crate) fn codegen(members: &[Array], write: &[bool], cached: impl Fn(&str, &[u8]) -> Result<bool>) -> Result<Generated> {
    let mut externals: Vec<Array> = vec![];
    let mut ext_refs: Vec<(usize, usize)> = vec![];
    let mut ext_class: Vec<usize> = vec![];
    // members share an element count; shapes may differ through alias views, so externals
    // are indexed in their consumer's shape ("class")
    let mut classes: Vec<Vec<usize>> = vec![];
    let ids: HashMap<*const crate::array::Node, usize> = members.iter().enumerate().map(|(j, m)| (m.ptr_id(), j)).collect();
    let mut body: Vec<Member> = vec![];
    let mut head: Option<(usize, HeadKind)> = None;
    let mut ropes: Vec<rope::RopeGen> = vec![];
    for (j, m) in members.iter().enumerate() {
        let (prim, inputs) = m.pending().ok_or_else(|| crate::Error::Internal("fused member already evaluated".into()))?;
        if let Some(h) = head_kind(m) {
            if head.is_some() {
                return Err(crate::Error::Internal("region with two heads".into()));
            }
            head = Some((j, h));
            body.push((prim, m.dtype(), vec![]));
            continue;
        }
        let view = prim == Prim::View;
        let is_rope = matches!(prim, Prim::Rope { .. });
        let mut srcs = vec![];
        // a rope's operand is its x; its tables are bound below, indexed by (position, pair)
        for (n_in, i) in inputs.iter().enumerate().take(if is_rope { 1 } else { inputs.len() }) {
            let s = match ids.get(&i.ptr_id()) {
                Some(&j) => Src::Member(j),
                None if view => return Err(crate::Error::Internal("alias view of a non-member".into())),
                None => {
                    let c = class_of(&mut classes, m.shape());
                    Src::Ext(ext_of(&mut externals, &mut ext_refs, &mut ext_class, i, c, (j, n_in)))
                }
            };
            srcs.push((s, i.dtype()));
        }
        if is_rope {
            let (cos, sin) = inputs.get(1).zip(inputs.get(2)).ok_or_else(|| crate::Error::Internal("rope without tables".into()))?;
            let class = class_of(&mut classes, m.shape());
            let table_class = class_of(&mut classes, cos.shape());
            let cos = ext_of(&mut externals, &mut ext_refs, &mut ext_class, cos, table_class, (j, 1));
            let sin = ext_of(&mut externals, &mut ext_refs, &mut ext_class, sin, table_class, (j, 2));
            ropes.push(rope::RopeGen { member: j, class, table_class, cos, sin });
        }
        body.push((prim, m.dtype(), srcs));
    }
    // structural key (dtypes, ops, operand wiring, write mask) -> stable kernel name; hashed
    // from compact codes so a cached pattern costs no string building
    let dcode = |dt: Dtype| match dt {
        Dtype::F32 => 0u8,
        Dtype::F16 => 1,
        Dtype::BF16 => 2,
        Dtype::U32 => 3,
    };
    let mut key: Vec<u8> = Vec::with_capacity(16 * (body.len() + externals.len()));
    key.extend([0xd0, GENERATOR_VERSION]);
    key.extend([0xe1, classes.len() as u8]);
    // externals laid out constantly (`offset`), contiguously (`offset + i`), or periodically
    // (`offset + i % period`) over their class shape avoid the mixed-radix division walk
    let addr: Vec<ExtAddr> = externals.iter().zip(&ext_class).map(|(e, &c)| ext_addr(e, &classes[c])).collect();
    for ((e, &c), &ad) in externals.iter().zip(&ext_class).zip(&addr) {
        key.extend([0xe0, dcode(e.dtype()), c as u8, ad.code()]);
    }
    for (prim, dt, srcs) in &body {
        key.extend(prim_code(*prim));
        key.push(dcode(*dt));
        for (src, sdt) in srcs {
            match src {
                Src::Ext(k) => key.extend([0xa0, *k as u8, dcode(*sdt)]),
                Src::Member(j) => key.extend([0xb0, *j as u8, dcode(*sdt)]),
            }
        }
        key.push(0xff);
    }
    key.extend(write.iter().map(|&w| w as u8));
    if let Some((j, h)) = head {
        let in_dt = members[j].pending().and_then(|(_, ins)| ins.first().map(Array::dtype)).unwrap_or_else(|| members[j].dtype());
        key.extend([0xc0, j as u8, h as u8, dcode(in_dt)]);
    }
    for g in &ropes {
        key.extend([0xc2, g.member as u8, g.class as u8, g.table_class as u8, g.cos as u8, g.sin as u8]);
    }
    // a prologue head's row input (the prologue itself follows from the wiring)
    let pro = prologue_of(members);
    let pro_x = head.and_then(|(j, _)| members[j].pending()).and_then(|(_, ins)| ins.first().and_then(|x| ids.get(&x.ptr_id()).copied()));
    if let Some(x) = pro_x {
        key.extend([0xc1, x as u8]);
    }
    let name = format!("rx_fused_{:016x}", fnv1a(&key));
    #[cfg(test)]
    let name = NAME_OVERRIDE.with(|o| o.borrow().clone()).unwrap_or(name);
    let hs = head.map_or(0, |(_, h)| h.slots());
    if hs + externals.len() + write.iter().filter(|w| **w).count() + 1 > MAX_SLOTS {
        return Err(crate::Error::Internal("fused region exceeds the buffer slots".into()));
    }
    if cached(&name, &key)? {
        return Ok(Generated { name, key, source: None, externals, ext_refs, ext_class, classes, head });
    }
    let region = msl::Region { name: &name, members, body: &body, write, externals: &externals, ext_class: &ext_class, classes: &classes, addr: &addr, head, pro: &pro, pro_x, ropes: &ropes };
    let s = msl::source(&region)?;
    Ok(Generated { name, key, source: Some(s), externals, ext_refs, ext_class, classes, head })
}

#[cfg(test)]
thread_local! {
    /// Test override of every generated kernel's name on this thread (forces name collisions).
    pub(crate) static NAME_OVERRIDE: std::cell::RefCell<Option<String>> = const { std::cell::RefCell::new(None) };
}

/// The class (index into `classes`) of `shape`, added if new.
fn class_of(classes: &mut Vec<Vec<usize>>, shape: &[usize]) -> usize {
    classes.iter().position(|c| c.as_slice() == shape).unwrap_or_else(|| {
        classes.push(shape.to_vec());
        classes.len() - 1
    })
}

/// The external slot of `a` indexed in class `c`, added (with its first use `at`) if new.
fn ext_of(externals: &mut Vec<Array>, ext_refs: &mut Vec<(usize, usize)>, ext_class: &mut Vec<usize>, a: &Array, c: usize, at: (usize, usize)) -> usize {
    externals.iter().zip(ext_class.iter()).position(|(e, &ec)| e.ptr_id() == a.ptr_id() && ec == c).unwrap_or_else(|| {
        externals.push(a.clone());
        ext_refs.push(at);
        ext_class.push(c);
        externals.len() - 1
    })
}

/// Compact structural code of a primitive: exact for every primitive fusion can use;
/// one shared code for the rest (planning treats them as opaque).
pub(crate) fn prim_code(p: Prim) -> [u8; 2] {
    match p {
        Prim::Binary(op) => [1, op as u8],
        Prim::Unary(op) => [2, op as u8],
        Prim::Cast => [3, 0],
        Prim::Copy => [4, 0],
        Prim::Compare(op) => [5, op as u8],
        Prim::Where => [6, 0],
        Prim::Matmul => [7, 0],
        Prim::Reduce(op) => [8, op as u8],
        Prim::View => [9, 0],
        Prim::Rope { traditional } => [10, traditional as u8],
        Prim::SwiGlu => [11, 0],
        Prim::SegMatmul => [12, 0],
        Prim::FastMatmul => [13, 0],
        Prim::FastGgufMatmul(fmt) => [14, fmt as u8],
        Prim::FastGatherMatmul => [15, 0],
        Prim::FastGatherGgufMatmul(fmt) => [16, fmt as u8],
        Prim::FastFlashAttention { .. } | Prim::FastFlashDecodeBatch { .. } => [17, 0],
        Prim::GatherGgufGeglu(fmt) => [18, fmt as u8],
        Prim::GdnPreT1 { .. } => [19, 0],
        Prim::GdnPostNormT1 { .. } => [20, 0],
        Prim::GdnConvShiftBatch { .. } => [27, 0],
        Prim::GdnPreBatch1 { .. } => [28, 0],
        Prim::GdnGdrBatch1 => [29, 0],
        Prim::HcReduce { .. } => [30, 0],
        Prim::HcCombine { .. } => [31, 0],
        Prim::FastQsaAttention { .. } => [21, 0],
        Prim::FastRelSinkAttention { .. } => [22, 0],
        Prim::FastGatherGgufAct { fmt, .. } => [23, fmt as u8],
        Prim::FastGgufAct { fmt, .. } => [24, fmt as u8],
        Prim::MlaAttention { .. } => [25, 0],
        Prim::FastMlaAttention { .. } => [26, 0],
        Prim::FastMhcPreMix => [32, 0],
        Prim::FastMhcSinkhornPost { .. } => [33, 0],
        Prim::FastKda => [34, 0],
        Prim::FastShortConv { .. } => [35, 0],
        _ => [0xfe, 0],
    }
}

/// The layout buffer: [n, then per class: ndim, shape[MAX_DIMS], then per external: offset,
/// strides[MAX_DIMS]] (strides broadcast to the external's class shape), then the bits of
/// -1.0f32.
pub(crate) fn layout(n: usize, classes: &[Vec<usize>], externals: &[Array], ext_class: &[usize]) -> Result<Vec<u8>> {
    let mut v: Vec<i64> = vec![n as i64];
    for shape in classes {
        let mut sh = [1i64; MAX_DIMS];
        for (d, &x) in shape.iter().enumerate() {
            sh[d] = x as i64;
        }
        v.push(shape.len() as i64);
        v.extend(sh);
    }
    for (e, &c) in externals.iter().zip(ext_class) {
        let st = broadcast_strides(e.shape(), e.strides(), &classes[c])?;
        let mut s8 = [0i64; MAX_DIMS];
        match ext_addr(e, &classes[c]) {
            ExtAddr::Periodic(period) => s8[0] = period as i64,
            ExtAddr::Block(div) => s8[0] = div as i64,
            ExtAddr::BlockPeriodic(div, period) => {
                s8[0] = div as i64;
                s8[1] = period as i64;
            }
            ExtAddr::Strided | ExtAddr::Contig | ExtAddr::Const => {
                for (d, &x) in st.iter().enumerate() {
                    s8[d] = x as i64;
                }
            }
        }
        v.push(e.offset() as i64);
        v.extend(s8);
    }
    // SwiGLU's -1 multiplier arrives at run time (as the plain kernel's), so the compiler
    // cannot turn the multiply into a sign flip
    v.push(i64::from((-1.0f32).to_bits()));
    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_ne_bytes()).collect();
    if bytes.len() > 4096 {
        return Err(crate::Error::Internal(format!("fused layout {}B exceeds Metal 4096B setBytes limit", bytes.len())));
    }
    Ok(bytes)
}

fn binary_struct(op: BinaryOp) -> &'static str {
    match op {
        BinaryOp::Add => "RxAdd",
        BinaryOp::Sub => "RxSub",
        BinaryOp::Mul => "RxMul",
        BinaryOp::Div => "RxDiv",
        BinaryOp::Maximum => "RxMaximum",
        BinaryOp::Minimum => "RxMinimum",
    }
}

fn unary_struct(op: UnaryOp) -> &'static str {
    match op {
        UnaryOp::Exp => "RxExp",
        UnaryOp::Neg => "RxNeg",
        UnaryOp::Abs => "RxAbs",
        UnaryOp::Relu => "RxRelu",
        UnaryOp::Log => "RxLog",
        UnaryOp::Sqrt => "RxSqrt",
        UnaryOp::Rsqrt => "RxRsqrt",
    }
}

fn compare_struct(op: CompareOp) -> &'static str {
    match op {
        CompareOp::Eq => "RxEq",
        CompareOp::Ne => "RxNe",
        CompareOp::Lt => "RxLt",
        CompareOp::Le => "RxLe",
        CompareOp::Gt => "RxGt",
        CompareOp::Ge => "RxGe",
    }
}

fn fnv1a(b: &[u8]) -> u64 {
    b.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &x| (h ^ u64::from(x)).wrapping_mul(0x0100_0000_01b3))
}
