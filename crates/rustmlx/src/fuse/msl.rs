//! MSL text of a generated region kernel (`fuse::codegen` decides what it computes).
//!
//! The kernel's struct holds the externals, the written outputs and the layout. Its
//! `operator()(gi, xh)` is the epilogue visitor: it computes the epilogue members at
//! row-major index `gi` given the head's stored bits `xh` (unused without a head) and writes
//! the needed ones. With a prologue, `pro(gi, first)` computes the head's row input at `gi`
//! (writing the prologue's materialised members when `first`) and returns its bits.

use super::{HeadKind, MAX_DIMS, Member, Src, binary_struct, compare_struct, unary_struct};
use crate::array::Prim;
use crate::{Array, Dtype, Result};
use std::fmt::Write as _;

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
    /// externals row-major over their class shape (indexed as offset + i)
    pub contig: &'a [bool],
    pub head: Option<(usize, HeadKind)>,
    /// prologue members, and the member that is the head's row input
    pub pro: &'a [bool],
    pub pro_x: Option<usize>,
}

/// Index computation, external loads and member computations of one function body.
fn emit_part(s: &mut String, r: &Region, part: &Part) -> Result<()> {
    let (body, head) = (r.body, r.head);
    // externals read by the members computed here
    let mut used = vec![false; r.externals.len()];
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
        let direct = if r.contig[k] { " + long(i)" } else { "" };
        let _ = writeln!(s, "    long p{k} = L[{}]{direct};", ext_base + k * stride);
    }
    for c in 0..r.classes.len() {
        let ks: Vec<usize> = (0..used.len()).filter(|&k| used[k] && !r.contig[k] && r.ext_class[k] == c).collect();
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
    let _ = writeln!(s, "    void operator()(ulong gi, {hbits} xh) const thread {{");
    emit_part(&mut s, r, &Part { set: &epi_set, writes: &epi_writes, cond: None })?;
    let _ = writeln!(s, "    }}");
    if let Some(x) = r.pro_x {
        let _ = writeln!(s, "    {} pro(ulong gi, bool first) const thread {{", bits(members[x].dtype()));
        emit_part(&mut s, r, &Part { set: r.pro, writes: r.pro, cond: Some("first") })?;
        let _ = writeln!(s, "    return v{x};\n    }}");
    }
    let _ = writeln!(s, "}};");
    if r.pro_x.is_some() {
        let _ = writeln!(s, "struct {name}_src {{\n    thread const {name}_epi& e;");
        let _ = writeln!(s, "    {hbits} operator()(ulong gi, bool first) const thread {{ return e.pro(gi, first); }}\n}};");
    }
    // the kernel: head inputs at slots 0.., then externals, outputs, layout
    let hs = head.map_or(0, |(_, h)| h.slots());
    let _ = write!(s, "kernel void {name}(");
    let hdt = head.map(|(j, _)| (rx(members[j].dtype()), bits(members[j].dtype())));
    // a prologue head's x comes from the region, not from buffer 0
    let x_buf = |hb: &str| if r.pro_x.is_some() { String::new() } else { format!("device const {hb}* X [[buffer(0)]], ") };
    match (head, hdt) {
        (Some((_, HeadKind::Matmul | HeadKind::Matvec1 | HeadKind::Matvec4)), Some((_, hb))) => {
            let _ = write!(s, "device const {hb}* A [[buffer(0)]], device const {hb}* B [[buffer(1)]], constant RxMatmulParams& P [[buffer(2)]], ");
        }
        (Some((_, HeadKind::RmsNorm)), Some((_, hb))) => {
            let _ = write!(s, "{}constant uint& RN [[buffer(1)]], constant uint& XOFF [[buffer(2)]], ", x_buf(hb));
            let _ = write!(s, "device const {hb}* W [[buffer(3)]], constant uint& WOFF [[buffer(4)]], constant float& NF [[buffer(5)]], constant float& EPS [[buffer(6)]], ");
        }
        (Some((_, h)), Some((_, hb))) => {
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
            let call = match (h, r.pro_x.is_some()) {
                (HeadKind::Sum, true) => format!("{src}\n    rx_sum_rows_src_body<{t}>(src, RN, row, t, lane, sg, partial, epi)"),
                (HeadKind::Sum, false) => format!("rx_sum_rows_body<{t}>(X, RN, XOFF, row, t, lane, sg, partial, epi)"),
                (HeadKind::Max, _) => format!("rx_max_rows_body<{t}>(X, RN, XOFF, row, t, lane, sg, partial, epi)"),
                (HeadKind::Mean, _) => format!("rx_mean_rows_body<{t}>(X, RN, XOFF, NF, row, t, lane, sg, partial, epi)"),
                (HeadKind::RmsNorm, true) => format!("{src}\n    rx_rms_norm_rows_body<{t}>(src, RN, W, WOFF, NF, EPS, row, t, lane, sg, partial, epi)"),
                (HeadKind::RmsNorm, false) => {
                    format!("RxRowSrc<{t}> src{{X + XOFF}};\n    rx_rms_norm_rows_body<{t}>(src, RN, W, WOFF, NF, EPS, row, t, lane, sg, partial, epi)")
                }
                (HeadKind::Matmul | HeadKind::Matvec1 | HeadKind::Matvec4, _) => String::new(),
            };
            let _ = writeln!(s, "    {call};\n}}");
        }
    }
    Ok(s)
}
