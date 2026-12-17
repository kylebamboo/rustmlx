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
/// hardware supports `Apple7+` and `M >= 8`, with automatic Split-K for narrow-N / large-K `M <= 16`
/// projections, falling back to T2 `matvec` for tiny `M < 8` decode rows.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_gpu(
    ctx: &kernels::Context,
    enc: &NodeEncoder<'_>,
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
    scratch: &mut Vec<Arc<Storage>>,
) -> Result<usize> {
    let p = matmul_params(&inputs[0], &inputs[1])?;
    let tag = matmul::dtype_tag(inputs[0].dtype(), node.dtype());
    let allow_sk_m4 = p.m >= 4 && p.m <= 32 && p.k >= 512;
    if !ctx.caps.simdgroup_f16_f32 || (!super::params::use_t1_gemm(p.m) && !allow_sk_m4) || p.k == 0 {
        let (pso, narrow) = matmul::plain_pipeline(ctx, &p, tag)?;
        enc.set_pipeline(&pso);
        enc.set_buffer(0, ins[0].buffer(), 0);
        enc.set_buffer(1, ins[1].buffer(), 0);
        enc.set_buffer(2, out.buffer(), 0);
        enc.set_bytes(3, &p.to_bytes());
        matmul::dispatch_plain(enc, &p, narrow, pso.max_total_threads_per_threadgroup())?;
        return Ok(1);
    }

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

    if p.m <= 32 && p.k >= 512 {
        let m_tiles = (p.m as usize).div_ceil(16);
        let base_tgs = (p.n as usize).div_ceil(8) * m_tiles * (p.batch as usize);
        let n_k32 = (p.k as usize).div_ceil(32);
        let out_elems = (p.batch as usize) * (p.m as usize) * (p.n as usize);
        if base_tgs < 128 && out_elems > 0 && out_elems <= u32::MAX as usize {
            let want = 256usize.div_ceil(base_tgs.max(1));
            let mut split_shift = 0u32;
            while (1usize << (split_shift + 1)) <= want
                && (1usize << (split_shift + 1)) <= 16
                && (1usize << (split_shift + 1)) <= n_k32 / 2
                && (1usize << (split_shift + 1))
                    .saturating_mul(out_elems)
                    .saturating_mul(4)
                    <= 4 * 1024 * 1024
            {
                split_shift += 1;
            }
            if split_shift >= 1 {
                let splits = 1usize << split_shift;
                let partials = Arc::new(Storage::alloc(splits * out_elems * 4)?);
                let in_tag = inputs[0].dtype().name();
                let out_tag = node.dtype().name();
                let kname = format!("t1_dense_mm16_sk_{in_tag}");
                let pso = ctx.pipeline(&kname)?;
                enc.set_pipeline(&pso);
                enc.set_buffer(0, ins[0].buffer(), 0);
                enc.set_buffer(1, ins[1].buffer(), 0);
                enc.set_buffer(2, partials.buffer(), 0);
                enc.set_bytes(3, &dp.to_bytes());
                enc.set_value(4, split_shift);
                let grid = MTLSize::new(
                    (p.n as usize).div_ceil(8),
                    m_tiles,
                    (p.batch as usize) * splits,
                );
                enc.dispatch_threadgroups(grid, MTLSize::x(64));

                let rname = format!("t1_dense_sk_reduce_{out_tag}");
                let rpso = ctx.pipeline(&rname)?;
                enc.set_pipeline(&rpso);
                enc.set_buffer(0, partials.buffer(), 0);
                enc.set_buffer(1, out.buffer(), 0);
                enc.set_value(2, out_elems as u32);
                enc.set_value(3, splits as u32);
                enc.dispatch_threads(MTLSize::x(out_elems), MTLSize::x(256));
                scratch.push(partials);
                return Ok(2);
            }
        }
    }

    if !super::params::use_t1_gemm(p.m) {
        let (pso, narrow) = matmul::plain_pipeline(ctx, &p, tag)?;
        enc.set_pipeline(&pso);
        enc.set_buffer(0, ins[0].buffer(), 0);
        enc.set_buffer(1, ins[1].buffer(), 0);
        enc.set_buffer(2, out.buffer(), 0);
        enc.set_bytes(3, &p.to_bytes());
        matmul::dispatch_plain(enc, &p, narrow, pso.max_total_threads_per_threadgroup())?;
        return Ok(1);
    }

    let (bm, bn, tg_threads, kname) = if p.m <= 16 {
        (16usize, 8usize, 64usize, format!("t1_dense_mm16_{tag}"))
    } else if !super::params::use_t1_gemm_mm64(p.m) {
        (32usize, 64usize, 128usize, format!("t1_dense_mm32_{tag}"))
    } else {
        (64usize, 64usize, 256usize, format!("t1_dense_mm64_{tag}"))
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
    Ok(1)
}
