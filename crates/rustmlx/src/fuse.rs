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

use crate::array::Prim;
use crate::layout::broadcast_strides;
use crate::{Array, BinaryOp, CompareOp, Dtype, Result, UnaryOp};
use kernels::MAX_DIMS;
use std::collections::HashMap;
use std::fmt::Write as _;

/// Buffer slots: head inputs (<= 4) + externals + member outputs (at most one per member)
/// + 1 layout must stay within Metal's 31.
const MAX_SLOTS: usize = 31;
const MAX_MEMBERS: usize = 24;

/// A region head: a producer whose kernel hands each stored output to the region epilogue.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub(crate) enum HeadKind {
    Matmul,
    /// a matmul with M = 1 / M = 2..4 rows: the matrix-vector schedule (same definition,
    /// same bits; `eval::matmul::kernel`)
    Matvec1,
    Matvec4,
    Sum,
    Mean,
    Max,
}

impl HeadKind {
    /// Buffer slots taken by the head's inputs and parameters.
    pub(crate) fn slots(self) -> usize {
        match self {
            HeadKind::Matmul | HeadKind::Matvec1 | HeadKind::Matvec4 => 3,
            HeadKind::Mean => 4,
            HeadKind::Sum | HeadKind::Max => 3,
        }
    }
}

/// Whether `a` can head a region (and how).
pub(crate) fn head_kind(a: &Array) -> Option<HeadKind> {
    if a.device() != crate::Device::Gpu || a.size() == 0 || a.ndim() > MAX_DIMS || matches!(a.dtype(), Dtype::U32) {
        return None;
    }
    let (prim, inputs) = a.pending()?;
    if inputs.iter().any(|i| i.dtype() != a.dtype()) {
        return None;
    }
    match prim {
        Prim::Matmul => crate::eval::matmul_params(&inputs[0], &inputs[1])
            .ok()
            .map(|p| match crate::eval::matmul::kernel(&p) {
                "matvec1" => HeadKind::Matvec1,
                "matvec4" => HeadKind::Matvec4,
                _ => HeadKind::Matmul,
            }),
        Prim::Reduce(op) => {
            let row = *inputs[0].shape().last()?;
            if u32::try_from(row).is_err() || u32::try_from(inputs[0].offset()).is_err() || row == 0 {
                return None;
            }
            match op {
                crate::array::ReduceOp::Sum => Some(HeadKind::Sum),
                crate::array::ReduceOp::Mean => Some(HeadKind::Mean),
                crate::array::ReduceOp::Max => Some(HeadKind::Max),
                crate::array::ReduceOp::Argmax => None,
            }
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
fn alias_view(a: &Array) -> Option<Array> {
    if a.device() != crate::Device::Gpu || a.size() == 0 || a.ndim() > MAX_DIMS || a.offset() != 0 {
        return None;
    }
    let (prim, inputs) = a.pending()?;
    let src = inputs.first()?;
    (prim == Prim::View && src.device() == a.device() && src.size() == a.size() && src.offset() == 0 && row_major(a) && row_major(src) && src.ndim() <= MAX_DIMS).then(|| src.clone())
}

fn fusible(a: &Array) -> Option<(Prim, Vec<Array>)> {
    if a.device() != crate::Device::Gpu || a.size() == 0 || a.ndim() > MAX_DIMS {
        return None;
    }
    let (prim, inputs) = a.pending()?;
    matches!(prim, Prim::Binary(_) | Prim::Unary(_) | Prim::Cast | Prim::Copy | Prim::Compare(_) | Prim::Where).then_some((prim, inputs))
}

/// `users[i]`: in-eval consumers of node i; `keep[i]`: node i is materialised regardless.
pub(crate) fn plan(order: &[Array], users: &[Vec<usize>], keep: &[bool]) -> Plan {
    let pos: HashMap<*const crate::array::Node, usize> = order.iter().enumerate().map(|(i, a)| (a.ptr_id(), i)).collect();
    let mut region_of: Vec<Option<usize>> = vec![None; order.len()];
    // working regions: members (order indices); merged regions are emptied
    let mut regions: Vec<Vec<usize>> = vec![];
    let heads: Vec<bool> = order.iter().map(|a| head_kind(a).is_some()).collect();
    let aliases: Vec<bool> = order.iter().map(|a| alias_view(a).is_some()).collect();
    let inputs_of: Vec<Option<Vec<Array>>> = order
        .iter()
        .zip(heads.iter().zip(&aliases))
        .map(|(a, (&h, &v))| if h || v { a.pending().map(|(_, i)| i) } else { fusible(a).map(|(_, i)| i) })
        .collect();
    for (idx, node) in order.iter().enumerate() {
        let Some(inputs) = &inputs_of[idx] else { continue };
        if heads[idx] {
            // a head starts its own region; it never joins its inputs' regions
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
                if valid(order, &inputs_of, &heads, &pos, users, keep, &members) {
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
        let mut members: Vec<usize> = cands.iter().flat_map(|&r| regions[r].iter().copied()).collect();
        members.push(idx);
        members.sort_unstable();
        if cands.is_empty() || !valid(order, &inputs_of, &heads, &pos, users, keep, &members) {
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
            && regions[r].len() > 1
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

/// Size limits hold, at most one head, and every external input precedes the first member.
#[allow(clippy::too_many_arguments)]
fn valid(
    order: &[Array],
    inputs_of: &[Option<Vec<Array>>],
    heads: &[bool],
    pos: &HashMap<*const crate::array::Node, usize>,
    users: &[Vec<usize>],
    keep: &[bool],
    members: &[usize],
) -> bool {
    let head_slots: Vec<usize> = members.iter().filter(|&&m| heads[m]).filter_map(|&m| head_kind(&order[m]).map(HeadKind::slots)).collect();
    if members.len() > MAX_MEMBERS || head_slots.len() > 1 {
        return false;
    }
    let first = members[0];
    let ids: std::collections::HashSet<*const crate::array::Node> = members.iter().map(|&m| order[m].ptr_id()).collect();
    // externals as codegen binds them: one buffer per (node, consumer shape); a head's own
    // inputs are bound through its head slots instead
    let mut externals: Vec<(*const crate::array::Node, &[usize])> = vec![];
    for &m in members {
        for i in inputs_of[m].iter().flatten() {
            if ids.contains(&i.ptr_id()) {
                if heads[m] {
                    return false; // a head cannot read a value computed in its own dispatch
                }
                continue;
            }
            if pos.get(&i.ptr_id()).is_some_and(|&p| p >= first) {
                return false; // computed after the region would run
            }
            let e = (i.ptr_id(), order[m].shape());
            if !heads[m] && !externals.contains(&e) {
                externals.push(e);
            }
        }
    }
    // outputs: members kept or consumed outside this member set (exactly what will be written
    // if the region stays as is; growing it can only remove outputs of existing members)
    let outputs = members.iter().filter(|&&m| keep[m] || users[m].iter().any(|u| members.binary_search(u).is_err())).count();
    head_slots.iter().sum::<usize>() + externals.len() + outputs < MAX_SLOTS // + 1 layout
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
const GENERATOR_VERSION: u8 = 3;

/// A generated region kernel: its name, `(key, source)` if not cached yet, the externals in
/// buffer order with the shape class each is indexed in, the class shapes, and the head.
pub(crate) struct Generated {
    pub name: String,
    pub source: Option<(Vec<u8>, String)>,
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
        let mut srcs = vec![];
        for (n_in, i) in inputs.iter().enumerate() {
            let s = match ids.get(&i.ptr_id()) {
                Some(&j) => Src::Member(j),
                None if view => return Err(crate::Error::Internal("alias view of a non-member".into())),
                None => {
                    let c = match classes.iter().position(|c| c.as_slice() == m.shape()) {
                        Some(c) => c,
                        None => {
                            classes.push(m.shape().to_vec());
                            classes.len() - 1
                        }
                    };
                    let k = match externals.iter().zip(&ext_class).position(|(e, &ec)| e.ptr_id() == i.ptr_id() && ec == c) {
                        Some(k) => k,
                        None => {
                            externals.push(i.clone());
                            ext_refs.push((j, n_in));
                            ext_class.push(c);
                            externals.len() - 1
                        }
                    };
                    Src::Ext(k)
                }
            };
            srcs.push((s, i.dtype()));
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
    for (e, &c) in externals.iter().zip(&ext_class) {
        key.extend([0xe0, dcode(e.dtype()), c as u8]);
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
        key.extend([0xc0, j as u8, h as u8]);
    }
    let name = format!("rx_fused_{:016x}", fnv1a(&key));
    let hs = head.map_or(0, |(_, h)| h.slots());
    if hs + externals.len() + write.iter().filter(|w| **w).count() + 1 > MAX_SLOTS {
        return Err(crate::Error::Internal("fused region exceeds the buffer slots".into()));
    }
    if cached(&name, &key)? {
        return Ok(Generated { name, source: None, externals, ext_refs, ext_class, classes, head });
    }
    let bits = |dt: Dtype| if dt.size() == 2 { "ushort" } else { "uint" };
    let rx = |dt: Dtype| match dt {
        Dtype::F32 => "RxF32",
        Dtype::F16 => "RxF16",
        Dtype::BF16 => "RxBF16",
        Dtype::U32 => "RxU32Unsupported",
    };
    let ne = externals.len();
    let hbits = head.map_or("uint", |(j, _)| bits(members[j].dtype()));
    let mut s = String::new();
    // the epilogue visitor: computes every member at row-major index `gi`, given the head's
    // stored bits `xh` (unused without a head), and writes the needed members
    let _ = writeln!(s, "struct {name}_epi {{");
    for (k, e) in externals.iter().enumerate() {
        let _ = writeln!(s, "    device const {}* e{k};", bits(e.dtype()));
    }
    for (j, m) in members.iter().enumerate() {
        if write[j] {
            let _ = writeln!(s, "    device {}* o{j};", bits(m.dtype()));
        }
    }
    let _ = writeln!(s, "    constant long* L;");
    let _ = writeln!(s, "    void operator()(ulong gi, {hbits} xh) const thread {{");
    let _ = writeln!(s, "    const uint i = uint(gi);");
    // layout: L[0] = n; per class: ndim, shape[MAX_DIMS]; per external: offset, strides
    let stride = 1 + MAX_DIMS;
    let ext_base = 1 + classes.len() * stride;
    for k in 0..ne {
        let _ = writeln!(s, "    long p{k} = L[{}];", ext_base + k * stride);
    }
    for c in 0..classes.len() {
        let cb = 1 + c * stride;
        let _ = writeln!(s, "    {{ uint idx = i;");
        let _ = writeln!(s, "    for (int d = int(L[{cb}]) - 1; d >= 0; --d) {{");
        let _ = writeln!(s, "        uint c = idx % uint(L[{} + d]); idx /= uint(L[{} + d]);", cb + 1, cb + 1);
        for k in (0..ne).filter(|&k| ext_class[k] == c) {
            let _ = writeln!(s, "        p{k} += long(c) * L[{} + d];", ext_base + k * stride + 1);
        }
        let _ = writeln!(s, "    }} }}");
    }
    for (k, e) in externals.iter().enumerate() {
        let _ = writeln!(s, "    const {} x{k} = e{k}[p{k}];", bits(e.dtype()));
    }
    for (j, (prim, dt, srcs)) in body.iter().enumerate() {
        let operand = |n: usize| match &srcs[n].0 {
            Src::Ext(k) => format!("x{k}"),
            Src::Member(m) => format!("v{m}"),
        };
        let load = |n: usize| format!("{}::load({})", rx(srcs[n].1), operand(n));
        let expr = match prim {
            _ if head.is_some_and(|(h, _)| h == j) => "xh".to_string(),
            Prim::Binary(op) => format!("{}::store({}::apply({}, {}))", rx(*dt), binary_struct(*op), load(0), load(1)),
            Prim::Unary(op) => format!("{}::store({}::apply({}))", rx(*dt), unary_struct(*op), load(0)),
            Prim::Cast => format!("{}::store({})", rx(*dt), load(0)),
            Prim::Copy | Prim::View => operand(0),
            Prim::Compare(op) => format!("({}::apply(rx_flush({}), rx_flush({})) ? 1u : 0u)", compare_struct(*op), load(0), load(1)),
            Prim::Where => format!("({} != 0u ? {} : {})", operand(0), operand(1), operand(2)),
            p => return Err(crate::Error::Internal(format!("{p:?} is not fusible"))),
        };
        let _ = writeln!(s, "    const {} v{j} = {expr};", bits(*dt));
        if write[j] {
            let _ = writeln!(s, "    o{j}[i] = v{j};");
        }
    }
    let _ = writeln!(s, "    }}\n}};");
    // the kernel: head inputs at slots 0.., then externals, outputs, layout
    let _ = write!(s, "kernel void {name}(");
    let hdt = head.map(|(j, _)| (rx(members[j].dtype()), bits(members[j].dtype())));
    match (head, hdt) {
        (Some((_, HeadKind::Matmul | HeadKind::Matvec1 | HeadKind::Matvec4)), Some((_, hb))) => {
            let _ = write!(s, "device const {hb}* A [[buffer(0)]], device const {hb}* B [[buffer(1)]], constant RxMatmulParams& P [[buffer(2)]], ");
        }
        (Some((_, h)), Some((_, hb))) => {
            let _ = write!(s, "device const {hb}* X [[buffer(0)]], constant uint& RN [[buffer(1)]], constant uint& XOFF [[buffer(2)]], ");
            if h == HeadKind::Mean {
                let _ = write!(s, "constant float& NF [[buffer(3)]], ");
            }
        }
        _ => {}
    }
    for (k, e) in externals.iter().enumerate() {
        let _ = write!(s, "device const {}* e{k} [[buffer({})]], ", bits(e.dtype()), hs + k);
    }
    let mut slot = hs + ne;
    let mut init: Vec<String> = (0..ne).map(|k| format!("e{k}")).collect();
    for (j, m) in members.iter().enumerate() {
        if write[j] {
            let _ = write!(s, "device {}* o{j} [[buffer({slot})]], ", bits(m.dtype()));
            init.push(format!("o{j}"));
            slot += 1;
        }
    }
    init.push("L".into());
    let init = init.join(", ");
    let _ = write!(s, "constant long* L [[buffer({slot})]], ");
    match (head, hdt) {
        (None, _) | (_, None) => {
            let _ = writeln!(s, "uint i [[thread_position_in_grid]]) {{");
            let _ = writeln!(s, "    if (i >= uint(L[0])) return;");
            let _ = writeln!(s, "    {name}_epi epi{{{init}}};\n    epi(i, 0u);\n}}");
        }
        (Some((_, h @ (HeadKind::Matmul | HeadKind::Matvec1 | HeadKind::Matvec4))), Some((t, _))) => {
            let (smem, body) = match h {
                HeadKind::Matvec1 => (format!("RxMatvecSmem<{t}, 1>"), format!("rx_matvec_body<{t}, 1>")),
                HeadKind::Matvec4 => (format!("RxMatvecSmem<{t}, 4>"), format!("rx_matvec_body<{t}, 4>")),
                _ => ("RxMatmulSmem".into(), format!("rx_matmul_body<{t}>")),
            };
            let _ = writeln!(s, "uint3 tg [[threadgroup_position_in_grid]], uint3 lt [[thread_position_in_threadgroup]]) {{");
            let _ = writeln!(s, "    threadgroup {smem} sm;");
            let _ = writeln!(s, "    {name}_epi epi{{{init}}};\n    {body}(A, B, P, tg, lt, sm, epi);\n}}");
        }
        (Some((_, h)), Some((t, _))) => {
            let _ = writeln!(s, "RX_ROW_ATTRS) {{");
            let _ = writeln!(s, "    threadgroup float partial[RX_TG / RX_SIMD];\n    {name}_epi epi{{{init}}};");
            let call = match h {
                HeadKind::Sum => format!("rx_sum_rows_body<{t}>(X, RN, XOFF, row, t, lane, sg, partial, epi)"),
                HeadKind::Max => format!("rx_max_rows_body<{t}>(X, RN, XOFF, row, t, lane, sg, partial, epi)"),
                HeadKind::Mean => format!("rx_mean_rows_body<{t}>(X, RN, XOFF, NF, row, t, lane, sg, partial, epi)"),
                HeadKind::Matmul | HeadKind::Matvec1 | HeadKind::Matvec4 => String::new(),
            };
            let _ = writeln!(s, "    {call};\n}}");
        }
    }
    Ok(Generated { name, source: Some((key, s)), externals, ext_refs, ext_class, classes, head })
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
        _ => [0xfe, 0],
    }
}

/// The layout buffer: [n, then per class: ndim, shape[MAX_DIMS], then per external: offset,
/// strides[MAX_DIMS]] (strides broadcast to the external's class shape).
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
        for (d, &x) in st.iter().enumerate() {
            s8[d] = x as i64;
        }
        v.push(e.offset() as i64);
        v.extend(s8);
    }
    Ok(v.iter().flat_map(|x| x.to_ne_bytes()).collect())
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
