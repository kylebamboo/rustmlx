//! Region code generation: members and operands, the structural key and kernel name, the
//! shape-class layout, and the MSL text (via `msl`).

use crate::array::Prim;
use crate::layout::broadcast_strides;
use crate::{Array, BinaryOp, CompareOp, Dtype, Result, UnaryOp};
use kernels::MAX_DIMS;
use std::collections::HashMap;
use super::plan::prologue_of;
use super::msl::{ExtAddr, ext_addr};
use super::{HeadKind, MAX_SLOTS, head_kind, msl, rope};

/// One member: its primitive, output dtype and operands (with their dtypes).
pub(super) type Member = (Prim, Dtype, Vec<(Src, Dtype)>);

/// Where a member's operand comes from (a head's inputs are bound by the head itself).
pub(super) enum Src {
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
        Prim::FastGatherGgufSwiGluOai { fmt, .. } => [38, fmt as u8],
        Prim::FastGatherGgufMatmulBias(fmt) => [39, fmt as u8],
        Prim::FastGgufAct { fmt, .. } => [24, fmt as u8],
        Prim::MlaAttention { .. } => [25, 0],
        Prim::FastMlaAttention { .. } => [26, 0],
        Prim::FastMhcPreMix => [32, 0],
        Prim::FastMhcSinkhornPost { .. } => [33, 0],
        Prim::FastKda => [34, 0],
        Prim::FastShortConv { .. } => [35, 0],
        Prim::FastNormAddNorm { .. } => [36, 0],
        Prim::FastFlashDecodeGated { .. } => [37, 0],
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

pub(super) fn binary_struct(op: BinaryOp) -> &'static str {
    match op {
        BinaryOp::Add => "RxAdd",
        BinaryOp::Sub => "RxSub",
        BinaryOp::Mul => "RxMul",
        BinaryOp::Div => "RxDiv",
        BinaryOp::Maximum => "RxMaximum",
        BinaryOp::Minimum => "RxMinimum",
    }
}

pub(super) fn unary_struct(op: UnaryOp) -> &'static str {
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

pub(super) fn compare_struct(op: CompareOp) -> &'static str {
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
