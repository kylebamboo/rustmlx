//! MSL text of a generated region kernel (`fuse::codegen` decides what it computes).
//!
//! The kernel's struct holds the externals, the written outputs and the layout. Its
//! `operator()(gi, xh)` is the epilogue visitor: it computes the epilogue members at
//! row-major index `gi` given the head's stored bits `xh` (unused without a head) and writes
//! the needed ones. With a prologue, `pro(gi, first)` computes the head's row input at `gi`
//! (writing the prologue's materialised members when `first`) and returns its bits. A rope
//! member j calls `rope{j}`, which reads its rotation partner's input from `ch{j}` (the
//! rope's chain recomputed at the partner index; `fuse::rope`). Under an RMSNorm head the
//! epilogue takes the body's `at` (the norm's stored output at any index of the row).

use super::codegen::{Member, Src, binary_struct, compare_struct, unary_struct};
use super::{HeadKind, MAX_DIMS, rope::RopeGen};
use crate::array::Prim;
use crate::layout::broadcast_strides;
use crate::{Array, Dtype, Result};
use std::fmt::Write as _;

/// Addressing mode of an external input over its consumer's shape class.
#[derive(Copy, Clone, PartialEq, Eq)]
pub(super) enum ExtAddr {
    Strided,
    Contig,
    Const,
    Periodic(usize),
    Block(usize),
    BlockPeriodic(usize, usize),
}

impl ExtAddr {
    pub(super) fn code(self) -> u8 {
        match self {
            ExtAddr::Strided => 0,
            ExtAddr::Contig => 1,
            ExtAddr::Const => 2,
            ExtAddr::Periodic(_) => 3,
            ExtAddr::Block(_) => 4,
            ExtAddr::BlockPeriodic(_, _) => 5,
        }
    }
}

pub(super) fn ext_addr(e: &Array, class_shape: &[usize]) -> ExtAddr {
    let Ok(st) = broadcast_strides(e.shape(), e.strides(), class_shape) else { return ExtAddr::Strided };
    let (mut div, mut expect, mut phase) = (1usize, 1isize, 0u8);
    for (&cd, &s) in class_shape.iter().zip(&st).rev() {
        if cd == 1 {
            continue;
        }
        if phase == 0 && s == 0 {
            let Some(d) = div.checked_mul(cd) else { return ExtAddr::Strided };
            div = d;
        } else if phase <= 1 && s == expect {
            phase = 1;
            let Some(next) = (cd as isize).checked_mul(expect) else { return ExtAddr::Strided };
            expect = next;
        } else if phase >= 1 && s == 0 {
            phase = 2;
        } else {
            return ExtAddr::Strided;
        }
    }
    if expect == 1 {
        return ExtAddr::Const;
    }
    let fits_u32 = class_shape.iter().try_fold(1usize, |a, &d| a.checked_mul(d)).is_some_and(|tot| u32::try_from(tot).is_ok());
    match (div > 1, phase == 2) {
        (false, false) => ExtAddr::Contig,
        (false, true) if fits_u32 => ExtAddr::Periodic(expect as usize),
        (true, false) if fits_u32 => ExtAddr::Block(div),
        (true, true) if fits_u32 => ExtAddr::BlockPeriodic(div, expect as usize),
        _ => ExtAddr::Strided,
    }
}

fn bits(dt: Dtype) -> &'static str {
    if dt.size() == 2 { "ushort" } else { "uint" }
}

fn rx(dt: Dtype) -> &'static str {
    match dt {
        Dtype::F32 => "RxF32",
        Dtype::F16 => "RxF16",
        Dtype::BF16 => "RxBF16",
        Dtype::U32 => "RxU32Unsupported",
    }
}

/// What a generated function computes: the members in `set` (in order), writing those with
/// `write[j] && writes[j]` (under `cond` if given).
struct Part<'a> {
    set: &'a [bool],
    writes: &'a [bool],
    cond: Option<&'a str>,
    /// an external loaded even if no member in `set` reads it (a rope chain's bare input)
    extra: Option<usize>,
}

/// The kernel's inputs, as `fuse::codegen` collected them.
pub(super) struct Region<'a> {
    pub name: &'a str,
    pub members: &'a [Array],
    pub body: &'a [Member],
    pub write: &'a [bool],
    pub externals: &'a [Array],
    pub ext_class: &'a [usize],
    pub classes: &'a [Vec<usize>],
    /// addressing mode of each external over its class shape
    pub addr: &'a [ExtAddr],
    pub head: Option<(usize, HeadKind)>,
    /// prologue members, and the member that is the head's row input
    pub pro: &'a [bool],
    pub pro_x: Option<usize>,
    pub ropes: &'a [RopeGen],
}

/// Index computation, external loads and member computations of one function body.
fn emit_part(s: &mut String, r: &Region, part: &Part) -> Result<()> {
    let (body, head) = (r.body, r.head);
    // externals read by the members computed here
    let mut used = vec![false; r.externals.len()];
    if let Some(k) = part.extra {
        used[k] = true;
    }
    for (j, (_, _, srcs)) in body.iter().enumerate() {
        if part.set[j] {
            for (src, _) in srcs {
                if let Src::Ext(k) = src {
                    used[*k] = true;
                }
            }
        }
    }
    let _ = writeln!(s, "    const uint i = uint(gi);");
    // layout: L[0] = n; per class: ndim, shape[MAX_DIMS]; per external: offset, strides
    let stride = 1 + MAX_DIMS;
    let ext_base = 1 + r.classes.len() * stride;
    for k in (0..used.len()).filter(|&k| used[k]) {
        let base = ext_base + k * stride;
        match r.addr[k] {
            ExtAddr::Contig => {
                let _ = writeln!(s, "    long p{k} = L[{base}] + long(i);");
            }
            ExtAddr::Periodic(_) => {
                let _ = writeln!(s, "    long p{k} = L[{base}] + long(i % uint(L[{}]));", base + 1);
            }
            ExtAddr::Block(_) => {
                let _ = writeln!(s, "    long p{k} = L[{base}] + long(i / uint(L[{}]));", base + 1);
            }
            ExtAddr::BlockPeriodic(_, _) => {
                let _ = writeln!(s, "    long p{k} = L[{base}] + long((i / uint(L[{}])) % uint(L[{}]));", base + 1, base + 2);
            }
            ExtAddr::Const | ExtAddr::Strided => {
                let _ = writeln!(s, "    long p{k} = L[{base}];");
            }
        }
    }
    for c in 0..r.classes.len() {
        let ks: Vec<usize> = (0..used.len()).filter(|&k| used[k] && r.addr[k] == ExtAddr::Strided && r.ext_class[k] == c).collect();
        if ks.is_empty() {
            continue;
        }
        let cb = 1 + c * stride;
        let _ = writeln!(s, "    {{ uint idx = i;");
        let _ = writeln!(s, "    for (int d = int(L[{cb}]) - 1; d >= 0; --d) {{");
        let _ = writeln!(s, "        uint c = idx % uint(L[{} + d]); idx /= uint(L[{} + d]);", cb + 1, cb + 1);
        for k in ks {
            let _ = writeln!(s, "        p{k} += long(c) * L[{} + d];", ext_base + k * stride + 1);
        }
        let _ = writeln!(s, "    }} }}");
    }
    for (k, e) in r.externals.iter().enumerate().filter(|(k, _)| used[*k]) {
        let _ = writeln!(s, "    const {} x{k} = e{k}[p{k}];", bits(e.dtype()));
    }
    for (j, (prim, dt, srcs)) in body.iter().enumerate() {
        if !part.set[j] {
            continue;
        }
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
            Prim::SwiGlu => {
                let neg = 1 + (r.classes.len() + r.externals.len()) * stride;
                format!("{}::store(rx_swiglu_f32({}, {}, as_type<float>(uint(L[{neg}]))))", rx(*dt), load(0), load(1))
            }
            Prim::Rope { .. } => {
                let at = if super::rope::chain(r.members, j).1 { ", at" } else { "" };
                format!("rope{j}(gi, {}{at})", operand(0))
            }
            p => return Err(crate::Error::Internal(format!("{p:?} is not fusible"))),
        };
        let _ = writeln!(s, "    const {} v{j} = {expr};", bits(*dt));
        if r.write[j] && part.writes[j] {
            match part.cond {
                Some(c) => {
                    let _ = writeln!(s, "    if ({c}) o{j}[i] = v{j};");
                }
                None => {
                    let _ = writeln!(s, "    o{j}[i] = v{j};");
                }
            }
        }
    }
    Ok(())
}

/// The generated kernel source.
pub(super) fn source(r: &Region) -> Result<String> {
    let (name, members, write, head) = (r.name, r.members, r.write, r.head);
    let n = members.len();
    let ne = r.externals.len();
    let hbits = head.map_or("uint", |(j, _)| bits(members[j].dtype()));
    let mut s = String::new();
    let _ = writeln!(s, "struct {name}_epi {{");
    for (k, e) in r.externals.iter().enumerate() {
        let _ = writeln!(s, "    device const {}* e{k};", bits(e.dtype()));
    }
    for (j, m) in members.iter().enumerate() {
        if write[j] {
            let _ = writeln!(s, "    device {}* o{j};", bits(m.dtype()));
        }
    }
    let _ = writeln!(s, "    constant long* L;");
    // the epilogue: every non-prologue member; RMSNorm's (same index as its input) also
    // recomputes the prologue members its epilogue reads, without writing them again
    let mut epi_set: Vec<bool> = r.pro.iter().map(|&p| !p).collect();
    if head.is_some_and(|(_, h)| h == HeadKind::RmsNorm) && r.pro_x.is_some() {
        for j in (0..n).rev() {
            if epi_set[j] {
                for (src, _) in &r.body[j].2 {
                    if let Src::Member(m) = src
                        && r.pro[*m]
                    {
                        epi_set[*m] = true;
                    }
                }
            }
        }
    }
    let epi_writes: Vec<bool> = r.pro.iter().map(|&p| !p).collect();
    for g in r.ropes {
        rope_fns(&mut s, r, g, hbits)?;
    }
    if head.is_some_and(|(_, h)| h == HeadKind::RmsNorm) {
        let _ = writeln!(s, "    template <typename At>\n    void operator()(ulong gi, {hbits} xh, thread const At& at) const thread {{");
    } else {
        let _ = writeln!(s, "    void operator()(ulong gi, {hbits} xh) const thread {{");
    }
    emit_part(&mut s, r, &Part { set: &epi_set, writes: &epi_writes, cond: None, extra: None })?;
    let _ = writeln!(s, "    }}");
    if let Some(x) = r.pro_x {
        let _ = writeln!(s, "    {} pro(ulong gi, bool first) const thread {{", bits(members[x].dtype()));
        emit_part(&mut s, r, &Part { set: r.pro, writes: r.pro, cond: Some("first"), extra: None })?;
        let _ = writeln!(s, "    return v{x};\n    }}");
    }
    let _ = writeln!(s, "}};");
    if let Some(x) = r.pro_x {
        let _ = writeln!(s, "struct {name}_src {{\n    thread const {name}_epi& e;");
        let _ = writeln!(s, "    {} operator()(ulong gi, bool first) const thread {{ return e.pro(gi, first); }}\n}}; ", bits(members[x].dtype()));
    }
    // the kernel: head inputs at slots 0.., then externals, outputs, layout
    let hs = head.map_or(0, |(_, h)| h.slots());
    let _ = write!(s, "kernel void {name}(");
    let hdt = head.map(|(j, _)| {
        let in_dt = members[j].pending().and_then(|(_, ins)| ins.first().map(Array::dtype)).unwrap_or_else(|| members[j].dtype());
        let out_dt = members[j].dtype();
        (rx(in_dt), bits(in_dt), rx(out_dt))
    });
    // a prologue head's x comes from the region, not from buffer 0
    let x_buf = |hb: &str| if r.pro_x.is_some() { String::new() } else { format!("device const {hb}* X [[buffer(0)]], ") };
    match (head, hdt) {
        (
            Some((
                _,
                HeadKind::Matmul
                | HeadKind::MatmulSmall
                | HeadKind::Matvec1
                | HeadKind::Matvec4
                | HeadKind::Matvec8
                | HeadKind::Matvec16
                | HeadKind::SegMatmul
                | HeadKind::SegMatvec1
                | HeadKind::SegMatvec4,
            )),
            Some((_, hb, _)),
        ) => {
            let a = if r.pro_x.is_some() { String::new() } else { format!("device const {hb}* A [[buffer(0)]], ") };
            let _ = write!(s, "{a}device const {hb}* B [[buffer(1)]], constant RxMatmulParams& P [[buffer(2)]], ");
        }
        (Some((_, HeadKind::RmsNorm)), Some((_, hb, _))) => {
            let _ = write!(s, "{}constant uint& RN [[buffer(1)]], constant uint& XOFF [[buffer(2)]], ", x_buf(hb));
            let _ = write!(s, "device const {hb}* W [[buffer(3)]], constant uint& WOFF [[buffer(4)]], constant float& NF [[buffer(5)]], constant float& EPS [[buffer(6)]], ");
        }
        (Some((_, h)), Some((_, hb, _))) => {
            let _ = write!(s, "{}constant uint& RN [[buffer(1)]], constant uint& XOFF [[buffer(2)]], ", x_buf(hb));
            if h == HeadKind::Mean {
                let _ = write!(s, "constant float& NF [[buffer(3)]], ");
            }
        }
        _ => {}
    }
    for (k, e) in r.externals.iter().enumerate() {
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
    let src = if r.pro_x.is_some() { format!("{name}_src src{{epi}};") } else { String::new() };
    match (head, hdt) {
        (None, _) | (_, None) => {
            let _ = writeln!(s, "uint i [[thread_position_in_grid]]) {{");
            let _ = writeln!(s, "    if (i >= uint(L[0])) return;");
            let _ = writeln!(s, "    {name}_epi epi{{{init}}};\n    epi(i, 0u);\n}}");
        }
        (
            Some((
                _,
                h @ (HeadKind::Matmul
                | HeadKind::MatmulSmall
                | HeadKind::Matvec1
                | HeadKind::Matvec4
                | HeadKind::Matvec8
                | HeadKind::Matvec16
                | HeadKind::SegMatmul
                | HeadKind::SegMatvec1
                | HeadKind::SegMatvec4),
            )),
            Some((t, _, ot)),
        ) => {
            let epi_t = format!("{name}_epi");
            let src_t = format!("{name}_src");
            let (smem, body) = match (h, r.pro_x.is_some()) {
                (HeadKind::Matvec1, false) => (format!("RxMatvecSmem<{t}, 1>"), format!("rx_matvec_body<{t}, 1, {epi_t}, {ot}>(A")),
                (HeadKind::Matvec4, false) => (format!("RxMatvecSmem<{t}, 4>"), format!("rx_matvec_body<{t}, 4, {epi_t}, {ot}>(A")),
                (HeadKind::Matvec8, false) => (format!("RxMatvecSmem<{t}, 8>"), format!("rx_matvec_body<{t}, 8, {epi_t}, {ot}>(A")),
                (HeadKind::Matvec16, false) => (format!("RxMatvecSmem<{t}, 16>"), format!("rx_matvec_body<{t}, 16, {epi_t}, {ot}>(A")),
                (HeadKind::Matvec1, true) => (format!("RxMatvecSmem<{t}, 1>"), format!("{src}\n    rx_matvec_src_body<{t}, 1, {src_t}, {epi_t}, {ot}>(src")),
                (HeadKind::Matvec4, true) => (format!("RxMatvecSmem<{t}, 4>"), format!("{src}\n    rx_matvec_src_body<{t}, 4, {src_t}, {epi_t}, {ot}>(src")),
                (HeadKind::SegMatvec1, false) => (format!("RxSegMatvecSmem<{t}, 1>"), format!("rx_seg_matvec_body<{t}, 1, {epi_t}, {ot}>(A")),
                (HeadKind::SegMatvec4, false) => (format!("RxSegMatvecSmem<{t}, 4>"), format!("rx_seg_matvec_body<{t}, 4, {epi_t}, {ot}>(A")),
                (HeadKind::SegMatvec1, true) => (format!("RxSegMatvecSmem<{t}, 1>"), format!("{src}\n    rx_seg_matvec_src_body<{t}, 1, {src_t}, {epi_t}, {ot}>(src")),
                (HeadKind::SegMatvec4, true) => (format!("RxSegMatvecSmem<{t}, 4>"), format!("{src}\n    rx_seg_matvec_src_body<{t}, 4, {src_t}, {epi_t}, {ot}>(src")),
                (HeadKind::MatmulSmall, false) => ("RxMatmulSmallSmem".into(), format!("rx_matmul_small_body<{t}, {epi_t}, {ot}>(A")),
                (HeadKind::SegMatmul, false) => ("RxSegMatmulSmem".into(), format!("rx_seg_matmul_body<{t}, {epi_t}, {ot}>(A")),
                (_, true) => return Err(crate::Error::Internal("a tiled matmul takes no prologue".into())),
                _ => ("RxMatmulSmem".into(), format!("rx_matmul_body<{t}, {epi_t}, {ot}>(A")),
            };
            let _ = writeln!(s, "uint3 tg [[threadgroup_position_in_grid]], uint3 lt [[thread_position_in_threadgroup]]) {{");
            let _ = writeln!(s, "    threadgroup {smem} sm;");
            let _ = writeln!(s, "    {name}_epi epi{{{init}}};\n    {body}, B, P, tg, lt, sm, epi);\n}}");
        }
        (Some((_, h)), Some((t, _, _))) => {
            let _ = writeln!(s, "RX_ROW_ATTRS) {{");
            let _ = writeln!(s, "    threadgroup float partial[RX_TG / RX_SIMD];\n    {name}_epi epi{{{init}}};");
            let call = match (h, r.pro_x.is_some()) {
                (HeadKind::Sum, true) => format!("{src}\n    rx_sum_rows_src_body<{t}>(src, RN, row, t, lane, sg, partial, epi)"),
                (HeadKind::Sum, false) => format!("rx_sum_rows_body<{t}>(X, RN, XOFF, row, t, lane, sg, partial, epi)"),
                (HeadKind::Max, _) => format!("rx_max_rows_body<{t}>(X, RN, XOFF, row, t, lane, sg, partial, epi)"),
                (HeadKind::Mean, _) => format!("rx_mean_rows_body<{t}>(X, RN, XOFF, NF, row, t, lane, sg, partial, epi)"),
                (HeadKind::RmsNorm, true) => format!("{src}\n    rx_rms_norm_rows_body<{t}>(src, RN, W, WOFF, NF, EPS, row, t, lane, sg, partial, epi)"),
                (HeadKind::RmsNorm, false) => {
                    format!("RxRowSrc<{t}> src{{X + XOFF}};\n    rx_rms_norm_rows_body<{t}>(src, RN, W, WOFF, NF, EPS, row, t, lane, sg, partial, epi)")
                }
                (
                    HeadKind::Matmul
                    | HeadKind::MatmulSmall
                    | HeadKind::Matvec1
                    | HeadKind::Matvec4
                    | HeadKind::Matvec8
                    | HeadKind::Matvec16
                    | HeadKind::SegMatmul
                    | HeadKind::SegMatvec1
                    | HeadKind::SegMatvec4,
                    _,
                ) => String::new(),
            };
            let _ = writeln!(s, "    {call};\n}}");
        }
    }
    Ok(s)
}

/// `ch{j}` (the rope's input at any index, from its chain) and `rope{j}` (rope.metal's
/// rotation of one element, op for op, reading the partner through `ch{j}`).
fn rope_fns(s: &mut String, r: &Region, g: &RopeGen, hbits: &str) -> Result<()> {
    let j = g.member;
    // the members computing the rope's input at any index, and whether that reads the head
    let (chain, at) = super::rope::chain(r.members, j);
    let (Prim::Rope { traditional }, dt, srcs) = &r.body[j] else { return Err(crate::Error::Internal("rope member expected".into())) };
    let (src, xdt) = srcs.first().ok_or_else(|| crate::Error::Internal("rope without input".into()))?;
    let (xb, t, xt) = (bits(*xdt), rx(*dt), rx(*xdt));
    let (tmpl, atp, ata) = if at { ("    template <typename At>\n", ", thread const At& at", ", at") } else { ("", "", "") };
    let _ = writeln!(s, "{tmpl}    {xb} ch{j}(ulong gi{atp}) const thread {{");
    if at {
        let _ = writeln!(s, "    const {hbits} xh = at(gi);");
    }
    let (x, extra) = match src {
        Src::Member(m) => (format!("v{m}"), None),
        Src::Ext(k) => (format!("x{k}"), Some(*k)),
    };
    let none = vec![false; r.body.len()];
    emit_part(s, r, &Part { set: &chain, writes: &none, cond: None, extra })?;
    let _ = writeln!(s, "    return {x};\n    }}");
    let stride = 1 + MAX_DIMS;
    let (cb, tcb) = (1 + g.class * stride, 1 + g.table_class * stride);
    let ext_base = 1 + r.classes.len() * stride;
    let (co, so) = (ext_base + g.cos * stride, ext_base + g.sin * stride);
    let pair = if *traditional {
        "jj = dd / 2; first = (dd % 2) == 0; partner = first ? dd + 1 : dd - 1;"
    } else {
        "first = dd < half_; jj = first ? dd : dd - half_; partner = first ? dd + half_ : dd - half_;"
    };
    let _ = writeln!(s, "{tmpl}    {xb} rope{j}(ulong gi, {xb} xb{atp}) const thread {{");
    let _ = writeln!(s, "    const uint i = uint(gi), nd = uint(L[{cb}]);");
    let _ = writeln!(s, "    const uint d = uint(L[{cb} + nd]), tn = uint(L[{cb} + nd - 1]), half_ = uint(L[{}]), dims = 2 * half_;", tcb + 2);
    let _ = writeln!(s, "    const float xv = {xt}::load(xb);\n    const uint dd = i % d;");
    let _ = writeln!(s, "    if (dd >= dims) return {t}::store(xv);");
    let _ = writeln!(s, "    const uint t = (i / d) % tn;\n    uint jj, partner;\n    bool first;\n    {pair}");
    let _ = writeln!(s, "    const float c = as_type<float>(e{}[uint(L[{co}]) + t * half_ + jj]);", g.cos);
    let _ = writeln!(s, "    const float sn = as_type<float>(e{}[uint(L[{so}]) + t * half_ + jj]);", g.sin);
    let _ = writeln!(s, "    const float xp = {xt}::load(ch{j}(gi - dd + partner{ata}));");
    let _ = writeln!(s, "    return {t}::store(first ? (xv * c - xp * sn) : (xv * c + xp * sn));\n    }}");
    Ok(())
}
