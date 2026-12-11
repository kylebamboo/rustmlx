//! Dense matmul dispatch: the tiled kernel, or the matrix-vector schedule for few rows. Both
//! compute the same definition (one FMA chain per output in k order from +0, one rounding;
//! docs/FP_CONTRACT.md, "Matmul"), so the choice changes speed, never bits.

use super::NodeEncoder;
use kernels::MatmulParams;
use kernels::metal::MTLSize;

/// Whether a dense matmul with these operands runs the matrix-vector schedule: M rows per
/// batch entry up to `MatmulParams::MV_MAX_M` (decode: one row per sequence).
pub(crate) fn is_matvec(p: &MatmulParams) -> bool {
    p.m as usize <= MatmulParams::MV_MAX_M
}

/// The kernel family of a dense matmul's schedule: `matmul` (tiled), `matvec1` (M = 1) or
/// `matvec4` (M = 2..4).
pub(crate) fn kernel(p: &MatmulParams) -> &'static str {
    match p.m {
        _ if !is_matvec(p) => "matmul",
        0 | 1 => "matvec1",
        _ => "matvec4",
    }
}

/// Grid of a dense matmul (plain or fused head) for its schedule; the pipeline and buffers
/// are bound by the caller.
pub(crate) fn dispatch(enc: &NodeEncoder, p: &MatmulParams) {
    if is_matvec(p) {
        let groups = MTLSize::new((p.n as usize).div_ceil(MatmulParams::MV_COLS), 1, p.batch as usize);
        enc.dispatch_threadgroups(groups, MTLSize::x(MatmulParams::MV_THREADS));
    } else {
        let groups = MTLSize::new((p.n as usize).div_ceil(MatmulParams::TILE_N), (p.m as usize).div_ceil(MatmulParams::TILE_M), p.batch as usize);
        enc.dispatch_threadgroups(groups, MTLSize::new(MatmulParams::THREADS_X, MatmulParams::THREADS_Y, 1));
    }
}

/// Kernel-class label of a dense matmul node (profile mode).
pub(crate) fn label(inputs: &[crate::Array]) -> String {
    super::matmul_params(&inputs[0], &inputs[1]).map_or_else(|_| "matmul".into(), |p| kernel(&p).into())
}
