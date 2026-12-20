//! Tier T1 fused GGUF `simdgroup_matrix` GEMM dispatch (`ExecMode::Fast`).

use super::NodeEncoder;
use crate::alloc::Storage;
use crate::array::Array;
use crate::Result;
use kernels::MatmulParams;
use kernels::metal::MTLSize;
use reference::gguf::GgufFormat;
use std::sync::Arc;

/// Minimum collapsed row count (`M`) for fused T1 `simdgroup_matrix` GGUF GEMM.
/// Below `8` rows (single-token decode and small MTP drafts), the streaming `gguf_qmatvec`
/// kernels are memory-bandwidth bound and faster.
pub(crate) const T1_GGUF_MIN_M: u32 = super::params::T1_GEMM_MIN_M;

/// Formats backed by fused `t1_gguf_mm{32,64}_<fmt>_<dt>` shaders in `gguf_mm_t1.metal`.
pub(crate) const fn supports_t1_fused_gguf(fmt: GgufFormat) -> bool {
    matches!(
        fmt,
        GgufFormat::Q8_0
            | GgufFormat::Q4K
            | GgufFormat::Q6K
            | GgufFormat::Q4_0
            | GgufFormat::Q4_1
            | GgufFormat::Q5_0
            | GgufFormat::Q5_1
            | GgufFormat::Q2K
            | GgufFormat::Q3K
            | GgufFormat::Q5K
            | GgufFormat::IQ4NL
            | GgufFormat::IQ4XS
            | GgufFormat::IQ2XXS
            | GgufFormat::IQ2XS
            | GgufFormat::IQ2S
            | GgufFormat::IQ3XXS
            | GgufFormat::IQ3S
            | GgufFormat::MXFP4
            | GgufFormat::NVFP4
            | GgufFormat::Q1_0
            | GgufFormat::Q2_0
            | GgufFormat::PTQ1_0
    )
}

struct T1GgufParams {
    m: u32,
    n: u32,
    k: u32,
    batch: u32,
    a_bs: i64,
    a_rs: i64,
    a_cs: i64,
    a_off: i64,
}

impl T1GgufParams {
    fn to_bytes(&self) -> [u8; 48] {
        let mut out = [0u8; 48];
        out[0..4].copy_from_slice(&self.m.to_ne_bytes());
        out[4..8].copy_from_slice(&self.n.to_ne_bytes());
        out[8..12].copy_from_slice(&self.k.to_ne_bytes());
        out[12..16].copy_from_slice(&self.batch.to_ne_bytes());
        out[16..24].copy_from_slice(&self.a_bs.to_ne_bytes());
        out[24..32].copy_from_slice(&self.a_rs.to_ne_bytes());
        out[32..40].copy_from_slice(&self.a_cs.to_ne_bytes());
        out[40..48].copy_from_slice(&self.a_off.to_ne_bytes());
        out
    }
}

/// A format's single-token decode kernels over interleaved rows (`t1_gguf_<tag>_{qmv,act}`): the kernel-name
/// tag and the schedule (rows per simdgroup, simdgroups per threadgroup) for an `n x k` weight (`act`: the fused
/// gate/up kernel). The schedule lives with the tag so a format cannot name kernels it has no pipelines for.
struct IlKernel {
    tag: &'static str,
    /// K must be a multiple of this (the super-block / block the kernel's lanes walk)
    k_unit: usize,
    schedule: fn(n: usize, k: usize, act: bool) -> (usize, usize),
}

fn il_kernel(fmt: GgufFormat) -> Option<IlKernel> {
    match fmt {
        GgufFormat::Q4K => Some(IlKernel { tag: "q4k", k_unit: 256, schedule: q4k_schedule }),
        GgufFormat::Q5K => Some(IlKernel { tag: "q5k", k_unit: 256, schedule: q5k_schedule }),
        GgufFormat::Q6K => Some(IlKernel { tag: "q6k", k_unit: 256, schedule: q6k_schedule }),
        GgufFormat::Q4_0 => Some(IlKernel { tag: "q40", k_unit: 32, schedule: q40_schedule }),
        _ => None,
    }
}

/// Whether the activation rows of a single-token interleaved-format matvec are contiguous and 16-byte
/// aligned element-wise (the `t1_gguf_q4k_*` / `_q5k_*` / `_q6k_*` kernels read them as `vec<T, 4>`).
fn il_x_ok(gp: &T1GgufParams) -> bool {
    gp.a_cs == 1 && gp.a_off % 4 == 0 && (gp.batch <= 1 || gp.a_bs % 4 == 0)
}

/// Rows per simdgroup and simdgroups per threadgroup of the `t1_gguf_q4k_{qmv,act}` kernels for an
/// `n x k` weight (`act`: the fused gate/up kernel). Measured on an M3 Ultra over the Muse Glimmer 1.5 and
/// Qwen3-8B decode shapes: more rows per lane amortise the activation loads and sums, which the plain
/// matvec is bound by (its ALU, not the memory system, is the limit), until registers spill; the fused
/// kernel already shares them between gate and up; narrow outputs keep enough threadgroups for 80 cores.
fn q4k_schedule(n: usize, k: usize, act: bool) -> (usize, usize) {
    if act {
        (2, 2)
    } else if n >= 65536 {
        (3, 4)
    } else if n < 4096 {
        (2, 2)
    } else if k >= 16384 {
        (6, 1)
    } else {
        (6, 2)
    }
}

/// Schedule of the `t1_gguf_q5k_{qmv,act}` kernels: 2 x 2 measured best on the Muse and Qwen3 shapes
/// (4 rows per simdgroup: -10%).
fn q5k_schedule(_n: usize, _k: usize, _act: bool) -> (usize, usize) {
    (2, 2)
}

/// Schedule of the `t1_gguf_q6k_{qmv,act}` kernels (measured like [`q4k_schedule`]). On the Muse 1.5 and
/// Qwen3-8B shapes 3 or 4 rows per simdgroup lose 8 to 25% (the 8-lane super-block groups already hold many
/// live registers); 2 x 2 is best for the plain matvec and 2 x 4 for the fused gate/up.
fn q6k_schedule(_n: usize, _k: usize, act: bool) -> (usize, usize) {
    if act { (2, 4) } else { (2, 2) }
}

/// Schedule of the `t1_gguf_q40_{qmv,act}` kernels (lane per 32-element block; see docs/QUANT_LAYOUT.md for the sweep).
fn q40_schedule(_n: usize, _k: usize, act: bool) -> (usize, usize) {
    if act { (2, 4) } else { (2, 2) }
}

/// Try to encode `Prim::FastGgufMatmul(fmt)` with the fused T1 `simdgroup_matrix` kernel.
/// Returns `Ok(dispatches)` (`> 0`) if encoded, or `Ok(0)` to fall back to the T2 path.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_encode_gpu(
    ctx: &kernels::Context,
    enc: &NodeEncoder<'_>,
    fmt: GgufFormat,
    p: &MatmulParams,
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
    scratch: &mut Vec<Arc<Storage>>,
) -> Result<usize> {
    if !ctx.caps.simdgroup_f16_f32 || !supports_t1_fused_gguf(fmt) || p.m == 0 || p.k == 0 {
        return Ok(0);
    }
    let gp = T1GgufParams {
        m: p.m,
        n: p.n,
        k: p.k,
        batch: p.batch,
        a_bs: p.a_bs,
        a_rs: p.a_rs,
        a_cs: p.a_cs,
        a_off: p.a_off,
    };
    if p.m < T1_GGUF_MIN_M {
        if !p.k.is_multiple_of(32) {
            return Ok(0);
        }
        if let Some(il) = il_kernel(fmt).filter(|il| p.m == 1 && p.k.is_multiple_of(il.k_unit as u32) && il_x_ok(&gp)) {
            let (nr, nsg) = (il.schedule)(p.n as usize, p.k as usize, false);
            let kname = format!("t1_gguf_{}_qmv_nr{nr}_sg{nsg}_{}", il.tag, node.dtype().name());
            enc.set_pipeline(&*ctx.pipeline(&kname)?);
            enc.set_buffer(0, ins[0].buffer(), 0);
            for j in 1..3 {
                enc.set_buffer(j, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
            }
            enc.set_buffer(3, out.buffer(), 0);
            enc.set_bytes(4, &gp.to_bytes());
            enc.dispatch_threadgroups(MTLSize::new((p.n as usize).div_ceil(nr * nsg), 1, p.batch as usize), MTLSize::x(32 * nsg));
            return Ok(1);
        }
        let mtag = if p.m == 1 {
            "m1"
        } else if p.m <= 4 {
            "m4"
        } else {
            "m7"
        };
        let kname = format!("t1_gguf_qmv_{mtag}_{}_{}", fmt.name(), node.dtype().name());
        let pso = ctx.pipeline(&kname)?;
        enc.set_pipeline(&pso);
        enc.set_buffer(0, ins[0].buffer(), 0);
        for j in 1..3 {
            enc.set_buffer(j, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
        }
        enc.set_buffer(3, out.buffer(), 0);
        enc.set_bytes(4, &gp.to_bytes());
        let grid = MTLSize::new((p.n as usize).div_ceil(8), 1, p.batch as usize);
        enc.dispatch_threadgroups(grid, MTLSize::x(128));
        return Ok(1);
    }
    // Narrow-N / large-K GEMMs with few 64x64 tiles (Qwen4's hyper-connection `[512, 8192] @ [260, 8192]^T`
    // fills 40 of 80+ cores) take the split-K path too, with up to 16 splits (an `N = 1` gate; `N = 260`
    // gets 4): the split count aims at 1024 threadgroups of 16 x 32 tiles. That kernel re-reads the weights
    // once per 16 rows, which `bench_gguf_mm 64|128|256 mid` measured as harmless or better up to
    // N = 1920 (Q8_0, K = 4096 / 8192: M = 64 1.4x to 6x faster than the 64x64 GEMM, M = 128 1.35x to 4x, M = 256 equal).
    let few_tiles = p.m > 32 && p.m <= 1024 && p.k >= 4096 && (p.n as usize).div_ceil(64) * (p.m as usize).div_ceil(64) * (p.batch as usize) < 64;
    if (p.m <= 32 || few_tiles) && p.k >= 1024 && p.k.is_multiple_of(256) {
        let m_tiles = (p.m as usize).div_ceil(16);
        let base_tgs = (p.n as usize).div_ceil(32) * m_tiles * (p.batch as usize);
        let n_sb = (p.k as usize) / 256;
        let out_elems = (p.batch as usize) * (p.m as usize) * (p.n as usize);
        if (few_tiles || base_tgs < 128) && out_elems > 0 && out_elems <= u32::MAX as usize {
            let want = (if few_tiles { 1024usize } else { 256 }).div_ceil(base_tgs.max(1));
            let mut split_shift = 0u32;
            while (1usize << (split_shift + 1)) <= want
                && (1usize << (split_shift + 1)) <= 16
                && (1usize << (split_shift + 1)) <= n_sb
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
                let kname = format!("t1_gguf_mm16_sk_{}_{}", fmt.name(), node.dtype().name());
                let pso = ctx.pipeline(&kname)?;
                enc.set_pipeline(&pso);
                enc.set_buffer(0, ins[0].buffer(), 0);
                for j in 1..3 {
                    enc.set_buffer(j, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
                }
                enc.set_buffer(3, partials.buffer(), 0);
                enc.set_bytes(4, &gp.to_bytes());
                enc.set_value(5, split_shift);
                let grid = MTLSize::new(
                    (p.n as usize).div_ceil(32),
                    m_tiles,
                    (p.batch as usize) * splits,
                );
                enc.dispatch_threadgroups(grid, MTLSize::x(128));

                let rname = format!("t1_gguf_sk_reduce_{}", node.dtype().name());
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
    let (bm, bn, tg_threads, variant) = if p.m <= 16 {
        (16usize, 32usize, 128usize, "mm16")
    } else if !super::params::use_t1_gemm_mm64(p.m) {
        (32usize, 64usize, 128usize, "mm32")
    } else {
        (64usize, 64usize, 256usize, "mm64")
    };
    let kname = format!("t1_gguf_{variant}_{}_{}", fmt.name(), node.dtype().name());
    let pso = ctx.pipeline(&kname)?;
    enc.set_pipeline(&pso);
    enc.set_buffer(0, ins[0].buffer(), 0);
    for j in 1..3 {
        enc.set_buffer(j, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
    }
    enc.set_buffer(3, out.buffer(), 0);
    enc.set_bytes(4, &gp.to_bytes());
    let grid = MTLSize::new(
        (p.n as usize).div_ceil(bn),
        (p.m as usize).div_ceil(bm),
        p.batch as usize,
    );
    enc.dispatch_threadgroups(grid, MTLSize::x(tg_threads));
    Ok(1)
}

/// Encode `Prim::FastGgufAct { fmt, is_geglu }` (`[rows, K] @ [2*N, K]^T` + SwiGLU|GeGLU,
/// `rows in 1..=T1_GGUF_ACT_MAX_ROWS`, contiguous row-major `x`) via `t1_gguf_qmv_act` (`rows <= 4`)
/// or `simdgroup_matrix` `t1_gguf_mm16_act` (`rows in 5..=16`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_act_gpu(
    ctx: &kernels::Context,
    enc: &NodeEncoder<'_>,
    fmt: GgufFormat,
    is_geglu: bool,
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
) -> Result<usize> {
    let x = &inputs[0];
    let n = node.shape()[node.ndim() - 1];
    let k = x.shape()[x.ndim() - 1];
    let batch: usize = x.shape()[..x.ndim() - 1].iter().product();
    if batch > 4 && ctx.caps.simdgroup_f16_f32 {
        let gp = T1GgufParams {
            m: batch as u32,
            n: n as u32,
            k: k as u32,
            batch: u32::from(is_geglu),
            a_bs: 0,
            a_rs: k as i64,
            a_cs: 1,
            a_off: x.offset() as i64,
        };
        let kname = format!("t1_gguf_mm16_act_{}_{}", fmt.name(), node.dtype().name());
        let pso = ctx.pipeline(&kname)?;
        enc.set_pipeline(&pso);
        enc.set_buffer(0, ins[0].buffer(), 0);
        for j in 1..3 {
            enc.set_buffer(j, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
        }
        enc.set_buffer(3, out.buffer(), 0);
        enc.set_bytes(4, &gp.to_bytes());
        let grid = MTLSize::new(n.div_ceil(16), batch.div_ceil(16), 1);
        enc.dispatch_threadgroups(grid, MTLSize::x(128));
        return Ok(1);
    }
    // `try_fast_gguf_act` guarantees `x` is row-major (`try_contiguous()`), so rows are spaced
    // by `k` elements regardless of size-1 dimension strides (e.g., transposed `[2, 1, K]`).
    let a_bs = k as i64;
    let a_cs = 1i64;
    let gp = T1GgufParams {
        m: u32::from(is_geglu),
        n: n as u32,
        k: k as u32,
        batch: batch as u32,
        a_bs,
        a_rs: 0,
        a_cs,
        a_off: x.offset() as i64,
    };
    if let Some(il) = il_kernel(fmt).filter(|il| k.is_multiple_of(il.k_unit) && il_x_ok(&gp)) {
        let (nr, nsg) = (il.schedule)(n, k, true);
        let kname = format!("t1_gguf_{}_act_nr{nr}_sg{nsg}_{}", il.tag, node.dtype().name());
        enc.set_pipeline(&*ctx.pipeline(&kname)?);
        enc.set_buffer(0, ins[0].buffer(), 0);
        for j in 1..3 {
            enc.set_buffer(j, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
        }
        enc.set_buffer(3, out.buffer(), 0);
        enc.set_bytes(4, &gp.to_bytes());
        enc.dispatch_threadgroups(MTLSize::new(n.div_ceil(nr * nsg), 1, batch), MTLSize::x(32 * nsg));
        return Ok(1);
    }
    let kname = format!("t1_gguf_qmv_act_{}_{}", fmt.name(), node.dtype().name());
    let pso = ctx.pipeline(&kname)?;
    enc.set_pipeline(&pso);
    enc.set_buffer(0, ins[0].buffer(), 0);
    for j in 1..3 {
        enc.set_buffer(j, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
    }
    enc.set_buffer(3, out.buffer(), 0);
    enc.set_bytes(4, &gp.to_bytes());
    let grid = MTLSize::new(n.div_ceil(8), 1, batch);
    enc.dispatch_threadgroups(grid, MTLSize::x(128));
    Ok(1)
}
