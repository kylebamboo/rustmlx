//! Parameter builders and kernel-name helpers shared by GPU and CPU evaluation.

use crate::array::{Array, Prim};
use crate::layout::collapse_batch;
use kernels::metal::{Error, Result};
use kernels::{AttnParams, MAX_DIMS, MatmulParams};
use reference::dtype::Dtype;
use reference::elementwise::{BinaryOp, UnaryOp};

/// Query rows per head up to which attention uses the decode schedule (wide parallelism over keys)
/// instead of prefill tiling. Shared across T2 attention, T2 flash, and T1 split-K decode.
pub(crate) const ATTN_DECODE_MAX_TQ: usize = 4;

/// Minimum query sequence length (`Tq`) for T1 `simdgroup_matrix` prefill (Flash, QSA, RelSink, MLA).
pub(crate) const T1_FLASH_MIN_TQ: usize = 16;

/// Minimum `M` rows for T1 `simdgroup_matrix` GEMM (`mm32`/`mm64`); `M < 8` uses coalesced QMV/matvec.
pub(crate) const T1_GEMM_MIN_M: u32 = 8;

/// Minimum `M` rows for T1 `mm64` (256-thread 8-SG tile) vs `mm32` (128-thread 4-SG tile).
pub(crate) const T1_GEMM_MM64_MIN_M: u32 = 32;

/// Maximum `T` for the fused decode-oriented `GdnPreT1`/`GdnPostNormT1` kernels (`b == 1`).
///
/// Measured crossover on M3 Ultra (`Qwen4-35B-A3B`): keeps single-token decode (`T = 1`) and
/// `K = 3` MTP verify (`T = 4`, plus small forced runs up to `8`) fused while preventing `512..2048`
/// prefill chunks from re-reading `conv_w` `T` times across half-occupied threadgroups (`-13%` regression).
pub(crate) const GDN_FUSED_MAX_T: usize = 8;

/// Maximum rows for fused T1 `FastGgufAct` (`t1_gguf_qmv_act` for `1..=4`, `t1_gguf_mm16_act` for `5..=32`).
pub(crate) const T1_GGUF_ACT_MAX_ROWS: usize = 32;

/// Keys from which attention with more than ATTN_DECODE_MAX_TQ query rows uses the chunked
/// three-stage prefill schedule (tiled matmuls for scores and P @ V) instead of one
/// threadgroup per query row. Bit-identical; this only picks the faster schedule.
pub(super) const ATTN_PREFILL_MIN_TK: usize = 1;

#[inline]
pub(crate) const fn use_gdn_fused_decode(b: usize, t: usize) -> bool {
    b == 1 && t >= 1 && t <= GDN_FUSED_MAX_T
}

#[inline]
pub(crate) const fn use_t1_gemm(m: u32) -> bool {
    m >= T1_GEMM_MIN_M
}

#[inline]
pub(crate) const fn use_t1_gemm_mm64(m: u32) -> bool {
    m >= T1_GEMM_MM64_MIN_M
}

#[inline]
/// T1 split-K flash decode applies to any non-empty cache (at 64 keys it takes 17 us per call against
/// 46 us for the T2 flash decode) with at most `ATTN_DECODE_MAX_TQ` query rows.
pub(crate) const fn use_t1_flash_decode(tq: usize, tk: usize, is_q8: bool) -> bool {
    tq >= 1 && tq <= ATTN_DECODE_MAX_TQ && (is_q8 || tk > 0)
}

#[inline]
pub(crate) const fn use_t1_flash_prefill(tq: usize) -> bool {
    tq >= T1_FLASH_MIN_TQ
}

#[inline]
pub(crate) const fn use_t1_mla_prefill(tq: usize, dk: usize) -> bool {
    tq >= T1_FLASH_MIN_TQ && dk <= 576
}

/// Fused-attention parameters; `scale` is rounded to the dtype (as the unfused graph's
/// scalar array would be).
pub(crate) fn attn_params(q: &Array, k: &Array, dt: Dtype, scale_bits: u32, mask: reference::attention::Mask) -> Result<AttnParams> {
    let u = |v: usize| u32::try_from(v).map_err(|_| Error::Unsupported("attention dim beyond 2^32-1".into()));
    let (qs, ks) = (q.shape(), k.shape());
    let (masked, offset, window) = match mask {
        reference::attention::Mask::None => (0, 0, 0),
        reference::attention::Mask::Causal { offset, window } => (1, offset, window),
        reference::attention::Mask::BidirectionalWindow { half_window } => (2, 0, half_window),
    };
    Ok(AttnParams {
        b: u(qs[0])?,
        h: u(qs[1])?,
        hkv: u(ks[1])?,
        tq: u(qs[2])?,
        tk: u(ks[2])?,
        d: u(qs[3])?,
        offset,
        window,
        masked,
        scale: dt.load(dt.store(f32::from_bits(scale_bits))),
        kv_hs: u(crate::layout::kv_head_stride(k.shape(), k.strides()).ok_or_else(|| Error::Internal("attention k is not head-strided".into()))?)?,
    })
}

/// Matmul operand strides from the two input views (batch dims collapse to one stride).
pub(crate) fn matmul_params(a: &Array, b: &Array) -> Result<MatmulParams> {
    let (an, bn) = (a.ndim(), b.ndim());
    let nb = an - 2;
    let bad = || Error::Internal("matmul operand batch dims do not collapse".into());
    let to_u32 = |v: usize| u32::try_from(v).map_err(|_| Error::Unsupported("matmul dim beyond 2^32-1".into()));
    Ok(MatmulParams {
        a_rs: a.strides()[an - 2] as i64,
        a_cs: a.strides()[an - 1] as i64,
        a_bs: collapse_batch(&a.shape()[..nb], &a.strides()[..nb]).ok_or_else(bad)? as i64,
        a_off: a.offset() as i64,
        b_rs: b.strides()[bn - 2] as i64,
        b_cs: b.strides()[bn - 1] as i64,
        b_bs: collapse_batch(&b.shape()[..nb], &b.strides()[..nb]).ok_or_else(bad)? as i64,
        b_off: b.offset() as i64,
        m: to_u32(a.shape()[an - 2])?,
        n: to_u32(b.shape()[bn - 1])?,
        k: to_u32(a.shape()[an - 1])?,
        batch: to_u32(a.shape()[..nb].iter().product())?,
    })
}

pub(super) fn dims_u32(shape: &[usize]) -> [u32; MAX_DIMS] {
    let mut s = [1u32; MAX_DIMS];
    for (d, &x) in shape.iter().enumerate() {
        s[d] = x as u32; // numel <= u32::MAX is enforced at node construction
    }
    s
}

pub(super) fn strides_i64(strides: &[isize]) -> [i64; MAX_DIMS] {
    let mut s = [0i64; MAX_DIMS];
    for (d, &x) in strides.iter().enumerate() {
        s[d] = x as i64;
    }
    s
}

pub(super) fn binary_kernel(op: BinaryOp, dt: Dtype) -> String {
    let name = match op {
        BinaryOp::Add => "add",
        BinaryOp::Sub => "sub",
        BinaryOp::Mul => "mul",
        BinaryOp::Div => "div",
        BinaryOp::Maximum => "maximum",
        BinaryOp::Minimum => "minimum",
    };
    format!("{name}_strided_{}", dt.name())
}

/// Kernel for a one-input elementwise prim producing `node` from `input`.
pub(super) fn unary_kernel(prim: Prim, input: Dtype, out: Dtype) -> Result<String> {
    match prim {
        Prim::Unary(op) => {
            let name = match op {
                UnaryOp::Exp => "exp",
                UnaryOp::Neg => "neg",
                UnaryOp::Abs => "abs",
                UnaryOp::Relu => "relu",
                UnaryOp::Log => "log",
                UnaryOp::Sqrt => "sqrt",
                UnaryOp::Rsqrt => "rsqrt",
            };
            Ok(format!("{name}_strided_{}", out.name()))
        }
        Prim::Copy => Ok(format!("copy_strided_b{}", out.size() * 8)),
        Prim::Cast => Ok(format!("cast_strided_{}_{}", input.name(), out.name())),
        p => Err(Error::Internal(format!("{p:?} is not a one-input elementwise kernel"))),
    }
}
