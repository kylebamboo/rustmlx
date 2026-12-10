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

use crate::array::Prim;
use crate::layout::broadcast_strides;
use crate::{Array, BinaryOp, CompareOp, Dtype, Result, UnaryOp};
use kernels::MAX_DIMS;
use std::collections::HashMap;
use std::fmt::Write as _;

/// Buffer slots: externals + member outputs + 1 layout must stay within Metal's 31.
const MAX_EXTERNALS: usize = 12;
const MAX_MEMBERS: usize = 16;

/// A planned region (indices into the evaluation order).
pub(crate) struct Region {
    pub members: Vec<usize>,
}

/// Region membership for an evaluation order: `region_of[i]` for multi-member regions.
pub(crate) struct Plan {
    pub region_of: Vec<Option<usize>>,
    pub regions: Vec<Region>,
}

fn fusible(a: &Array) -> Option<(Prim, Vec<Array>)> {
    if a.device() != crate::Device::Gpu || a.size() == 0 || a.ndim() > MAX_DIMS {
        return None;
    }
    let (prim, inputs) = a.pending()?;
    matches!(prim, Prim::Binary(_) | Prim::Unary(_) | Prim::Cast | Prim::Copy | Prim::Compare(_) | Prim::Where).then_some((prim, inputs))
}

pub(crate) fn plan(order: &[Array]) -> Plan {
    let pos: HashMap<*const crate::array::Node, usize> = order.iter().enumerate().map(|(i, a)| (a.ptr_id(), i)).collect();
    let mut region_of: Vec<Option<usize>> = vec![None; order.len()];
    // working regions: members (order indices); merged regions are emptied
    let mut regions: Vec<Vec<usize>> = vec![];
    let inputs_of: Vec<Option<Vec<Array>>> = order.iter().map(|a| fusible(a).map(|(_, i)| i)).collect();
    for (idx, node) in order.iter().enumerate() {
        let Some(inputs) = &inputs_of[idx] else { continue };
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
        if cands.is_empty() || !valid(order, &inputs_of, &pos, &members) {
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

/// Size limits hold and every external input precedes the first member.
fn valid(order: &[Array], inputs_of: &[Option<Vec<Array>>], pos: &HashMap<*const crate::array::Node, usize>, members: &[usize]) -> bool {
    if members.len() > MAX_MEMBERS {
        return false;
    }
    let first = members[0];
    let ids: std::collections::HashSet<*const crate::array::Node> = members.iter().map(|&m| order[m].ptr_id()).collect();
    let mut externals: Vec<*const crate::array::Node> = vec![];
    for &m in members {
        for i in inputs_of[m].iter().flatten() {
            if ids.contains(&i.ptr_id()) {
                continue;
            }
            if pos.get(&i.ptr_id()).is_some_and(|&p| p >= first) {
                return false; // computed after the region would run
            }
            if !externals.contains(&i.ptr_id()) {
                externals.push(i.ptr_id());
            }
        }
    }
    externals.len() <= MAX_EXTERNALS
}

/// One member: its primitive, output dtype and operands (with their dtypes).
type Member = (Prim, Dtype, Vec<(Src, Dtype)>);

/// Where a member's operand comes from.
enum Src {
    Ext(usize),
    Member(usize),
}

/// The generated kernel for a region: (name, source, external inputs in buffer order).
/// Bumped whenever the generator's output changes, so old cache entries can never match.
const GENERATOR_VERSION: u8 = 1;

/// `(name, Some((key, source)) if not cached, externals)`. `cached(name, key)` consults the
/// generated-kernel cache (and reports hash collisions as errors).
#[allow(clippy::type_complexity)]
pub(crate) fn codegen(
    members: &[Array],
    write: &[bool],
    cached: impl Fn(&str, &[u8]) -> Result<bool>,
) -> Result<(String, Option<(Vec<u8>, String)>, Vec<Array>)> {
    let mut externals: Vec<Array> = vec![];
    let ids: HashMap<*const crate::array::Node, usize> = members.iter().enumerate().map(|(j, m)| (m.ptr_id(), j)).collect();
    let mut body: Vec<Member> = vec![];
    for m in members {
        let (prim, inputs) = m.pending().ok_or_else(|| crate::Error::Internal("fused member already evaluated".into()))?;
        let mut srcs = vec![];
        for i in inputs {
            let s = match ids.get(&i.ptr_id()) {
                Some(&j) => Src::Member(j),
                None => {
                    let k = match externals.iter().position(|e| e.ptr_id() == i.ptr_id()) {
                        Some(k) => k,
                        None => {
                            externals.push(i.clone());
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
    for e in &externals {
        key.extend([0xe0, dcode(e.dtype())]);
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
    let name = format!("rx_fused_{:016x}", fnv1a(&key));
    if cached(&name, &key)? {
        return Ok((name, None, externals));
    }
    let bits = |dt: Dtype| if dt.size() == 2 { "ushort" } else { "uint" };
    let rx = |dt: Dtype| match dt {
        Dtype::F32 => "RxF32",
        Dtype::F16 => "RxF16",
        Dtype::BF16 => "RxBF16",
        Dtype::U32 => "RxU32Unsupported",
    };
    let (ne, nm) = (externals.len(), members.len());
    let mut s = String::new();
    let _ = write!(s, "kernel void {name}(");
    for (k, e) in externals.iter().enumerate() {
        let _ = write!(s, "device const {}* e{k} [[buffer({k})]], ", bits(e.dtype()));
    }
    let mut slot = ne;
    for (j, m) in members.iter().enumerate() {
        if write[j] {
            let _ = write!(s, "device {}* o{j} [[buffer({slot})]], ", bits(m.dtype()));
            slot += 1;
        }
    }
    let _ = nm;
    let _ = writeln!(s, "constant long* L [[buffer({slot})]], uint i [[thread_position_in_grid]]) {{");
    let _ = writeln!(s, "    if (i >= uint(L[1])) return;");
    let stride = 1 + MAX_DIMS;
    for k in 0..ne {
        let _ = writeln!(s, "    long p{k} = L[{}];", 2 + MAX_DIMS + k * stride);
    }
    let _ = writeln!(s, "    uint idx = i;");
    let _ = writeln!(s, "    for (int d = int(L[0]) - 1; d >= 0; --d) {{");
    let _ = writeln!(s, "        uint c = idx % uint(L[2 + d]); idx /= uint(L[2 + d]);");
    for k in 0..ne {
        let _ = writeln!(s, "        p{k} += long(c) * L[{} + d];", 2 + MAX_DIMS + k * stride + 1);
    }
    let _ = writeln!(s, "    }}");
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
            Prim::Binary(op) => format!("{}::store({}::apply({}, {}))", rx(*dt), binary_struct(*op), load(0), load(1)),
            Prim::Unary(op) => format!("{}::store({}::apply({}))", rx(*dt), unary_struct(*op), load(0)),
            Prim::Cast => format!("{}::store({})", rx(*dt), load(0)),
            Prim::Copy => operand(0),
            Prim::Compare(op) => format!("({}::apply(rx_flush({}), rx_flush({})) ? 1u : 0u)", compare_struct(*op), load(0), load(1)),
            Prim::Where => format!("({} != 0u ? {} : {})", operand(0), operand(1), operand(2)),
            p => return Err(crate::Error::Internal(format!("{p:?} is not fusible"))),
        };
        let _ = writeln!(s, "    const {} v{j} = {expr};", bits(*dt));
        if write[j] {
            let _ = writeln!(s, "    o{j}[i] = v{j};");
        }
    }
    let _ = writeln!(s, "}}");
    Ok((name, Some((key, s)), externals))
}

/// Compact structural code of a fusible primitive (for the kernel key).
fn prim_code(p: Prim) -> [u8; 2] {
    match p {
        Prim::Binary(op) => [1, op as u8],
        Prim::Unary(op) => [2, op as u8],
        Prim::Cast => [3, 0],
        Prim::Copy => [4, 0],
        Prim::Compare(op) => [5, op as u8],
        Prim::Where => [6, 0],
        _ => [0xfe, 0],
    }
}

/// The layout buffer: [ndim, n, shape[MAX_DIMS], then per external: offset, strides[MAX_DIMS]]
/// (strides broadcast to the region shape).
pub(crate) fn layout(shape: &[usize], externals: &[Array]) -> Result<Vec<u8>> {
    let mut v: Vec<i64> = vec![shape.len() as i64, shape.iter().product::<usize>() as i64];
    let mut sh = [1i64; MAX_DIMS];
    for (d, &x) in shape.iter().enumerate() {
        sh[d] = x as i64;
    }
    v.extend(sh);
    for e in externals {
        let st = broadcast_strides(e.shape(), e.strides(), shape)?;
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
