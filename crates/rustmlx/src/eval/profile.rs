//! Per-dispatch GPU profiling (diagnostics). When on, every node or fused region runs in its
//! own command buffer (slower, same bits) and its GPU time is attributed to a kernel-class
//! label (`alloc::kernel_profile`) and recorded in dispatch order with a detailed label
//! (`alloc::kernel_trace`).

use super::{ATTN_DECODE_MAX_TQ, GPU_NANOS, GpuBatch, QMM_SMALL_MAX_M, QMV_MAX_ROWS, Resolved, flush};
use crate::array::{Array, Prim};
use kernels::metal::Result;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Mutex, PoisonError};

pub(crate) static PROFILE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Profile table: label -> (dispatching nodes, GPU seconds).
pub(crate) static PROFILE_TABLE: Mutex<Vec<(String, usize, f64)>> = Mutex::new(Vec::new());
/// Profile trace: (detailed label, GPU seconds) per node or region, in dispatch order.
pub(crate) static PROFILE_TRACE: Mutex<Vec<(String, f64)>> = Mutex::new(Vec::new());

pub(super) fn profile_on() -> bool {
    PROFILE.load(Relaxed)
}

/// Flush and attribute the batch's GPU time to `label` (and `detail` in the trace).
pub(super) fn profile_flush(label: &str, detail: String, batch: &mut GpuBatch, resolved: &mut Resolved) -> Result<()> {
    let t0 = GPU_NANOS.load(Relaxed);
    flush(batch, resolved)?;
    let dt = GPU_NANOS.load(Relaxed).saturating_sub(t0) as f64 * 1e-9;
    let mut tab = PROFILE_TABLE.lock().unwrap_or_else(PoisonError::into_inner);
    match tab.iter_mut().find(|e| e.0 == label) {
        Some(e) => {
            e.1 += 1;
            e.2 += dt;
        }
        None => tab.push((label.to_string(), 1, dt)),
    }
    drop(tab);
    PROFILE_TRACE.lock().unwrap_or_else(PoisonError::into_inner).push((detail, dt));
    Ok(())
}

/// Short name of a primitive (its variant name).
fn prim_name(p: Prim) -> String {
    let d = format!("{p:?}");
    match p {
        Prim::Binary(_) | Prim::Unary(_) | Prim::Compare(_) | Prim::Reduce(_) => d.replace(['(', ')'], ":"),
        _ => d.split([' ', '(', '{']).next().unwrap_or("?").to_string(),
    }
}

/// Detailed trace label of a node: class, primitive, shape and dtype.
pub(super) fn node_detail(label: &str, prim: Prim, node: &Array) -> String {
    format!("{label} {} {:?} {:?}", prim_name(prim), node.shape(), node.dtype())
}

/// Detailed trace label of a fused region: class, then each member's primitive.
pub(super) fn region_detail(label: &str, members: &[Array]) -> String {
    let names: Vec<String> = members.iter().map(|m| m.pending().map_or_else(|| "?".into(), |(p, _)| prim_name(p))).collect();
    format!("{label} {:?} [{}]", members.last().map(Array::shape).unwrap_or(&[]), names.join(" "))
}

/// Kernel-class label of a GPU node (profile mode).
pub(super) fn prim_label(prim: Prim, inputs: &[Array]) -> String {
    match prim {
        Prim::QMatmul { .. } => {
            let x = &inputs[0];
            let rows: usize = x.shape()[..x.ndim().saturating_sub(1)].iter().product();
            if rows <= QMV_MAX_ROWS {
                "qmatvec".into()
            } else if x.shape()[x.ndim() - 2] <= QMM_SMALL_MAX_M {
                "qmatmul(small)".into()
            } else {
                "qmatmul".into()
            }
        }
        Prim::Matmul => super::matmul::label(inputs),
        Prim::Attention { .. } => {
            if inputs[0].shape().get(2).is_some_and(|&t| t <= ATTN_DECODE_MAX_TQ) { "attention(decode)".into() } else { "attention(prefill)".into() }
        }
        Prim::Binary(_) | Prim::Unary(_) | Prim::Compare(_) | Prim::Where | Prim::Cast | Prim::Copy => "elementwise".into(),
        p => prim_name(p),
    }
}
