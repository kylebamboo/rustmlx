//! Tier T1 fast dense GEMM dispatch (`ExecMode::Fast`, hardware `simdgroup_matrix`).

use crate::alloc::Storage;
use crate::array::Array;
use crate::eval::{NodeEncoder, matmul, matmul_params};
use kernels::metal::{MTLSize, Result};
use std::sync::Arc;

#[repr(C)]
#[derive(Copy, Clone)]
struct T1DenseParams {
    m: u32,
    n: u32,
    k: u32,
    batch: u32,
    a_bs: i64,
    a_rs: i64,
    a_cs: i64,
    a_off: i64,
    b_bs: i64,
    b_rs: i64,
    b_cs: i64,
    b_off: i64,
}

impl T1DenseParams {
    fn to_bytes(self) -> [u8; 80] {
        let mut out = [0u8; 80];
        out[0..4].copy_from_slice(&self.m.to_ne_bytes());
        out[4..8].copy_from_slice(&self.n.to_ne_bytes());
        out[8..12].copy_from_slice(&self.k.to_ne_bytes());
        out[12..16].copy_from_slice(&self.batch.to_ne_bytes());
        out[16..24].copy_from_slice(&self.a_bs.to_ne_bytes());
        out[24..32].copy_from_slice(&self.a_rs.to_ne_bytes());
        out[32..40].copy_from_slice(&self.a_cs.to_ne_bytes());
        out[40..48].copy_from_slice(&self.a_off.to_ne_bytes());
        out[48..56].copy_from_slice(&self.b_bs.to_ne_bytes());
        out[56..64].copy_from_slice(&self.b_rs.to_ne_bytes());
        out[64..72].copy_from_slice(&self.b_cs.to_ne_bytes());
        out[72..80].copy_from_slice(&self.b_off.to_ne_bytes());
        out
    }
}

/// Encode `Prim::FastMatmul` on GPU: uses `t1_dense_mm{64,32,16}_*` (`simdgroup_matrix` 8x8) when
/// hardware supports `Apple7+` and `M >= 8`, falling back to T2 `matvec` for tiny `M < 8` decode
/// rows (which are memory-bandwidth bound).
pub(crate) fn encode_gpu(
    ctx: &kernels::Context,
    enc: &NodeEncoder<'_>,
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
) -> Result<()> {
    let p = matmul_params(&inputs[0], &inputs[1])?;
    let tag = matmul::dtype_tag(inputs[0].dtype(), node.dtype());
    if !ctx.caps.simdgroup_f16_f32 || !super::params::use_t1_gemm(p.m) || p.k == 0 {
        let (pso, narrow) = matmul::plain_pipeline(ctx, &p, tag)?;
        enc.set_pipeline(&pso);
        enc.set_buffer(0, ins[0].buffer(), 0);
        enc.set_buffer(1, ins[1].buffer(), 0);
        enc.set_buffer(2, out.buffer(), 0);
        enc.set_bytes(3, &p.to_bytes());
        return matmul::dispatch_plain(enc, &p, narrow, pso.max_total_threads_per_threadgroup());
    }

    let (bm, bn, tg_threads, kname) = if p.m <= 16 {
        (16usize, 8usize, 64usize, format!("t1_dense_mm16_{tag}"))
    } else if !super::params::use_t1_gemm_mm64(p.m) {
        (32usize, 64usize, 128usize, format!("t1_dense_mm32_{tag}"))
    } else {
        (64usize, 64usize, 256usize, format!("t1_dense_mm64_{tag}"))
    };
    let dp = T1DenseParams {
        m: p.m,
        n: p.n,
        k: p.k,
        batch: p.batch,
        a_bs: p.a_bs,
        a_rs: p.a_rs,
        a_cs: p.a_cs,
        a_off: p.a_off,
        b_bs: p.b_bs,
        b_rs: p.b_rs,
        b_cs: p.b_cs,
        b_off: p.b_off,
    };
    let pso = ctx.pipeline(&kname)?;
    enc.set_pipeline(&pso);
    enc.set_buffer(0, ins[0].buffer(), 0);
    enc.set_buffer(1, ins[1].buffer(), 0);
    enc.set_buffer(2, out.buffer(), 0);
    enc.set_bytes(3, &dp.to_bytes());
    let grid = MTLSize::new(
        (p.n as usize).div_ceil(bn),
        (p.m as usize).div_ceil(bm),
        p.batch as usize,
    );
    enc.dispatch_threadgroups(grid, MTLSize::x(tg_threads));
    Ok(())
}
