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
use crate::{Array, Dtype};
use kernels::MAX_DIMS;

mod msl;
mod rope;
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

mod codegen;
mod plan;
pub(crate) use codegen::{Generated, codegen, layout, prim_code};
#[cfg(test)]
pub(crate) use codegen::NAME_OVERRIDE;
pub(crate) use plan::plan;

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
