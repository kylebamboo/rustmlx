//! Opt-in flash attention (docs/FP_CONTRACT.md, "Flash attention (opt-in)"): an online softmax
//! over fixed blocks of 32 keys and segments of 128 keys, merged in ascending order. It is a
//! different numerical definition from [`Array::try_attention`] (results differ by rounding;
//! a different model in the contract's sense), and it is T2 on its own: the GPU kernels
//! (`flash_attention.metal`) and the CPU stream (`reference::flash_attention`) give identical
//! bits. Default attention is unchanged; this mode is selected explicitly, per call
//! ([`Array::try_flash_attention`]) or per model ([`AttnImpl`], `LlamaModel::attn_impl`).
//! Autodiff through it is refused (`Error::Unsupported`): training uses default attention.

use crate::alloc::Storage;
use crate::array::{Array, AttnMask, Prim, invalid};
use crate::layout::{Win, extent, kv_head_stride, span, strided_offset};
use crate::kvcache::{KvLayout, KvQuant};
use crate::{Dtype, Error, Result};
use kernels::{AttnParams, FlashParams};
use kernels::metal::MTLSize;
use reference::flash_attention::SEGMENT;
use std::sync::Arc;

/// Which attention a model uses. `Exact` (the default) is the contract's fused attention;
/// `Flash` the opt-in online-softmax definition.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum AttnImpl {
    #[default]
    Exact,
    Flash,
}

impl AttnImpl {
    /// Attention of `q` over `k`, `v` with this implementation.
    pub fn attend(self, q: &Array, k: &Array, v: &Array, scale: f32, mask: AttnMask) -> Result<Array> {
        match self {
            AttnImpl::Exact => Array::try_attention(q, k, v, scale, mask),
            AttnImpl::Flash => Array::try_flash_attention(q, k, v, scale, mask),
        }
    }
}

impl std::str::FromStr for AttnImpl {
    type Err = Error;
    fn from_str(s: &str) -> Result<AttnImpl> {
        match s {
            "exact" => Ok(AttnImpl::Exact),
            "flash" => Ok(AttnImpl::Flash),
            _ => Err(Error::InvalidArgument(format!("attention implementation {s:?}: expected exact or flash"))),
        }
    }
}

/// Query rows per head up to which the decode schedule (one threadgroup per segment, then a
/// combine) runs; above, the prefill schedule (one threadgroup per row chunk). Same bits.
const DECODE_MAX_TQ: usize = 4;
/// Prefill threadgroup: 16 rows and 256 threads (`kernels::FLASH_PREFILL_THREADS`), or 128
/// (`kernels::FLASH_PREFILL_THREADS_F32`) for f32 queries over f32 K/V with D <= 128; both
/// checked against the MSL. `kv` is the dtype K/V rows are read in (a quantised cache's rows
/// count as the activation dtype). The measured best tiles (flash_attention.metal and PERFORMANCE.md,
/// "Flash attention (opt-in)": M3 Ultra, Tq 2048 at depth 0 to 64k); a 16-bit KV store under
/// f32 queries takes 256 (M3 Ultra, Qwen3-8B shapes, a 2048-row chunk, interleaved medians,
/// 128 vs 256 threads: bf16 K/V 79.8 vs 71.6 ms at 8k keys, 300.2 vs 271.8 at 32k; f16 71.1 vs
/// 65.4 and 264.4 vs 248.4; f32 K/V 83.5 vs 90.4 and 320.2 vs 348.3). Any tile gives the same bits.
const PREFILL_ROWS: usize = kernels::FLASH_PREFILL_ROWS;
/// Head dims 257..=512: 8-row tiles (`kernels::FLASH_PREFILL_ROWS_WIDE`, 256 threads, one 128-key
/// chunk per segment), the 16-row q tile not fitting threadgroup memory. Same bits.
fn prefill_rows(d: usize) -> usize {
    if d > 256 { kernels::FLASH_PREFILL_ROWS_WIDE } else { PREFILL_ROWS }
}
/// Largest head dim of the flash kernels (DC = 4 dims per thread).
pub(crate) const MAX_D: usize = 512;
/// Dims per thread of the instantiated kernels: 1 (D <= 128), 2 (D <= 256) or 4 (D <= 512).
fn dims_per_thread(d: usize) -> usize {
    match d.div_ceil(128) {
        0 | 1 => 1,
        2 => 2,
        _ => 4,
    }
}
fn prefill_threads(dt: Dtype, kv: Dtype, d: usize) -> usize {
    if dt == Dtype::F32 && kv == Dtype::F32 && d <= 128 { kernels::FLASH_PREFILL_THREADS_F32 } else { kernels::FLASH_PREFILL_THREADS }
}
/// `q`: "" (dtype K/V rows) or "_q8" (packed 8-bit rows of a quantised KV cache); `kv` as
/// [`prefill_threads`] (names `.._f32_kv{f16,bf16}` for a 16-bit store).
fn prefill_kernel(q: &str, dt: Dtype, kv: Dtype, d: usize) -> String {
    format!("flash_prefill{q}_r{}_t{}_d{}_{}", prefill_rows(d), prefill_threads(dt, kv, d), dims_per_thread(d), crate::kvcache::kernel_dt(dt, kv))
}

/// Kernel name for `rows` rows per threadgroup (an instantiated R) and head dim `d`
/// ([`dims_per_thread`]).
fn variant(kind: &str, rows: usize, d: usize, dt: &str) -> String {
    format!("flash_{kind}_r{rows}_d{}_{dt}", dims_per_thread(d))
}

impl Array {
    /// Opt-in flash attention (docs/FP_CONTRACT.md, "Flash attention (opt-in)"). Shapes,
    /// masks and GQA as [`Array::try_attention`]: `q` [B, H, Tq, D]; `k`, `v` [B, Hkv, Tk, D];
    /// H a multiple of Hkv; D <= 512. A row with no visible key (including Tk = 0) is NaN.
    pub fn try_flash_attention(q: &Array, k: &Array, v: &Array, scale: f32, mask: AttnMask) -> Result<Array> {
        q.require_float("flash attention")?;
        let same = |a: &Array| crate::kvcache::operand_ok(q, k, a);
        if q.ndim() != 4 || !same(k) || !same(v) {
            return Err(invalid(format!(
                "flash attention needs rank-4 q/k/v on one device, k/v of q's dtype (or 16-bit under f32 q), got {:?} {:?} {:?}",
                q.shape(),
                k.shape(),
                v.shape()
            )));
        }
        let (qs, ks) = (q.shape(), k.shape());
        let (b, h, tq, d, hkv) = (qs[0], qs[1], qs[2], qs[3], ks[1]);
        if ks[0] != b || ks[3] != d || v.shape() != ks || hkv == 0 || h % hkv != 0 || d > MAX_D || !scale.is_finite() {
            return Err(invalid(format!(
                "flash attention shapes q {qs:?}, k {ks:?}, v {:?}: need k == v == [B, Hkv, Tk, D], H % Hkv == 0, D <= {MAX_D}, finite scale",
                v.shape()
            )));
        }
        // keys are stepped in a 32-bit uint: refused on every device, as `try_attention`
        kernels::row_len(ks[2])?;
        refuse_bidirectional_window("flash attention", mask)?;
        if let AttnMask::Causal { offset, .. } = mask
            && u64::from(offset) + tq as u64 > u64::from(u32::MAX)
        {
            return Err(invalid(format!("flash attention mask offset {offset} + Tq {tq} exceeds 2^32-1")));
        }
        let hs = |a: &Array| kv_head_stride(a.shape(), a.strides());
        let (k, v) = match (hs(k), hs(v)) {
            (Some(a), Some(b)) if a == b && k.strides() == v.strides() => (k.clone(), v.clone()),
            _ => (k.try_contiguous()?, v.try_contiguous()?),
        };
        Array::op(Prim::FlashAttention { scale_bits: scale.to_bits(), mask }, q.dtype(), qs.to_vec(), q.device(), vec![q.try_contiguous()?, k, v])
    }

    /// Tier T1 fast `simdgroup_matrix` flash attention (`ExecMode::Fast`, prefill `Tq >= 16` for
    /// `D in {64, 128, 256, 512}` supporting full bidirectional, causal, and symmetric
    /// `AttnMask::BidirectionalWindow`, plus split-K decode P·V for `Tq <= 4`). Falls back to
    /// T2 exact/flash attention when `Tq < 16` or `D` is outside `{64, 128, 256, 512}`.
    pub fn try_fast_flash_attention(q: &Array, k: &Array, v: &Array, scale: f32, mask: AttnMask) -> Result<Array> {
        q.require_float("fast flash attention")?;
        let same = |a: &Array| crate::kvcache::operand_ok(q, k, a);
        if q.ndim() != 4 || !same(k) || !same(v) {
            return Err(invalid(format!(
                "fast flash attention needs rank-4 q/k/v on one device, k/v of q's dtype (or 16-bit under f32 q), got {:?} {:?} {:?}",
                q.shape(),
                k.shape(),
                v.shape()
            )));
        }
        let (qs, ks, vs) = (q.shape(), k.shape(), v.shape());
        let (b, h, tq, d, hkv) = (qs[0], qs[1], qs[2], qs[3], ks[1]);
        let dv = vs[3];
        let asym_ok = d == 192 && dv == 128 && vs[0] == b && vs[1] == hkv && vs[2] == ks[2];
        if ks[0] != b || ks[3] != d || (vs != ks && !asym_ok) || hkv == 0 || h % hkv != 0 || d == 0 || d > 512 || !scale.is_finite() {
            return Err(invalid(format!(
                "fast flash attention shapes q {qs:?}, k {ks:?}, v {vs:?}: need k == v == [B, Hkv, Tk, D] (or Dk=192, Dv=128), H % Hkv == 0, D <= 512, finite scale"
            )));
        }
        kernels::row_len(ks[2])?;
        if dv != d {
            refuse_bidirectional_window("asymmetric fast flash attention", mask)?;
        }
        if let AttnMask::Causal { offset, .. } = mask
            && u64::from(offset) + tq as u64 > u64::from(u32::MAX)
        {
            return Err(invalid(format!("fast flash attention mask offset {offset} + Tq {tq} exceeds 2^32-1")));
        }
        let hs = |a: &Array| kv_head_stride(a.shape(), a.strides());
        let align4 = |a: &Array| -> Result<Array> {
            let c = a.try_contiguous()?;
            if (c.offset() & 3) == 0 { Ok(c) } else { Array::try_concatenate(&[&c], 0) }
        };
        let (q_in, k, v) = if dv != d {
            (align4(q)?, align4(k)?, align4(v)?)
        } else {
            let (k, v) = match (hs(k), hs(v)) {
                (Some(a), Some(b)) if a == b && k.strides() == v.strides() => (k.clone(), v.clone()),
                _ => (k.try_contiguous()?, v.try_contiguous()?),
            };
            (q.try_contiguous()?, k, v)
        };
        Array::op(
            Prim::FastFlashAttention { scale_bits: scale.to_bits(), mask },
            q.dtype(),
            vec![b, h, tq, dv],
            q.device(),
            vec![q_in, k, v],
        )
    }

    /// Muse's gated decode attention, `[B, 1, H * D] = R(R(o) * R(sigmoid(gate)))` for `o = attention(q, k, v)` of one
    /// query row (`q [B, H, 1, D]`) transposed to `[B, 1, H * D]`. On the Fast tier's decode shapes (GPU, dense K/V,
    /// `D` in 64/128/256/512, `gate` of q's dtype) the sigmoid and the multiply fold into the split-K reduce
    /// (`Prim::FastFlashDecodeGated`, one dispatch fewer); every other input composes the unfused ops, which give
    /// the same values up to the reduce's own `exp` rounding. `gate` is `[B, Tq, H * D]` (the folded form takes `Tq = 1`).
    pub fn try_fast_flash_decode_gated(q: &Array, k: &Array, v: &Array, gate: &Array, scale: f32, mask: AttnMask) -> Result<Array> {
        let (b, h, tq, d) = if q.ndim() == 4 { (q.shape()[0], q.shape()[1], q.shape()[2], q.shape()[3]) } else { (0, 0, 0, 0) };
        if gate.shape() != [b, tq, h * d] || gate.dtype() != q.dtype() || gate.device() != q.device() {
            return Err(invalid(format!("gated decode attention: q {:?}, gate {:?} {:?}", q.shape(), gate.shape(), gate.dtype())));
        }
        let o = Self::try_fast_flash_attention(q, k, v, scale, mask)?;
        let foldable = tq == 1
            && q.device() == crate::Device::Gpu
            && matches!(d, 64 | 128 | 256 | 512)
            && k.dtype() != Dtype::U32
            && !matches!(mask, AttnMask::BidirectionalWindow { .. })
            && o.shape() == [b, h, 1, d];
        // everything the encoder needs, decided here: hardware simdgroup matrices and head-strided K/V
        let strided = |ins: &[Array]| matches!((kv_head_stride(ins[1].shape(), ins[1].strides()), kv_head_stride(ins[2].shape(), ins[2].strides())), (Some(a), Some(b)) if a == b);
        if let (true, Some((Prim::FastFlashAttention { scale_bits, mask }, ins))) = (foldable && crate::eval::fast_norm::fast_fusion_caps().0, o.pending())
            && strided(&ins)
        {
            let mut ins = ins;
            ins.push(gate.try_contiguous()?);
            return Array::op(Prim::FastFlashDecodeGated { scale_bits, mask }, q.dtype(), vec![b, 1, h * d], q.device(), ins);
        }
        let o = o.try_transpose(&[0, 2, 1, 3])?.try_reshape(&[b, tq, h * d])?;
        let g = crate::linear::sigmoid_f32(&gate.try_astype(Dtype::F32)?)?.try_astype(q.dtype())?;
        o.try_binary(&g, crate::BinaryOp::Mul)
    }

    /// Tier T1 register-resident Split-K FlashDecoding directly over packed `KvQuant::Q8` `U32`
    /// K/V stores (`ExecMode::Fast`, `Tq <= 4`, `D in {64, 128, 256, 512}`).
    pub fn try_fast_flash_attention_q8(q: &Array, k_q8: &Array, v_q8: &Array, scale: f32, mask: AttnMask) -> Result<Array> {
        if q.device() != crate::Device::Gpu || k_q8.device() != crate::Device::Gpu || v_q8.device() != crate::Device::Gpu {
            return Err(invalid("fast Q8 flash decode requires Device::Gpu inputs".into()));
        }
        let (qs, ks) = (q.shape(), k_q8.shape());
        if q.ndim() != 4 || k_q8.ndim() != 4 || v_q8.shape() != ks || k_q8.dtype() != Dtype::U32 || v_q8.dtype() != Dtype::U32 {
            return Err(invalid("fast Q8 flash decode expects 4-D Q and U32 Q8 K/V stores".into()));
        }
        let (b, h, tq, d, hkv) = (qs[0], qs[1], qs[2], qs[3], ks[1]);
        if ks[0] != b || hkv == 0 || h % hkv != 0 || !matches!(d, 64 | 128 | 256 | 512) || !scale.is_finite() {
            return Err(invalid("fast Q8 flash decode shape or head_dim unsupported".into()));
        }
        let expected_words = KvQuant::Q8.row_words(d, q.dtype());
        if ks[3] != expected_words {
            return Err(invalid(format!("fast Q8 flash decode row_words {} != expected {expected_words}", ks[3])));
        }
        if tq > 4 {
            return Err(invalid("fast Q8 flash decode requires Tq <= 4".into()));
        }
        refuse_bidirectional_window("fast Q8 flash decode", mask)?;
        let hs = |a: &Array| kv_head_stride(a.shape(), a.strides());
        let (k, v) = match (hs(k_q8), hs(v_q8)) {
            (Some(a), Some(b)) if a == b && k_q8.strides() == v_q8.strides() => (k_q8.clone(), v_q8.clone()),
            _ => (k_q8.try_contiguous()?, v_q8.try_contiguous()?),
        };
        Array::op(
            Prim::FastFlashAttention { scale_bits: scale.to_bits(), mask },
            q.dtype(),
            qs.to_vec(),
            q.device(),
            vec![q.try_contiguous()?, k, v],
        )
    }

    /// Pointer-array batched Split-K FlashDecoding across `B <= MAX_FLASH_DECODE_BATCH` slots.
    /// `q` is `[1, H, M_tot, D]` contiguous; `meta` is `[M_tot, 4]` U32 `(slot_idx, 0, k_start, k_end)`;
    /// `ks` and `vs` are per-slot head-strided `[1, Hkv, cap_s, D]` KV caches. Returns `[1, M_tot, H * D]`.
    pub(crate) fn try_fast_flash_decode_batch(
        q: &Array,
        meta: &Array,
        ks: &[Array],
        vs: &[Array],
        scale: f32,
        max_vis: u32,
    ) -> Result<Array> {
        let b = ks.len();
        if b == 0 || b > crate::eval::fast_attn_batch::MAX_FLASH_DECODE_BATCH || b != vs.len() {
            return Err(invalid(format!("fast flash decode batch invalid slot count {b}")));
        }
        let &[1, h, m_tot, d] = q.shape() else {
            return Err(invalid(format!("fast flash decode batch expects Q [1, H, M_tot, D], got {:?}", q.shape())));
        };
        if m_tot == 0 || h == 0 || !matches!(d, 64 | 128 | 256 | 512) || !q.dtype().is_float() || q.device() != crate::Device::Gpu {
            return Err(invalid("fast flash decode batch requires non-empty GPU float Q with D in {64, 128, 256, 512}".into()));
        }
        if meta.shape() != [m_tot, 4] || meta.dtype() != Dtype::U32 || meta.device() != crate::Device::Gpu {
            return Err(invalid(format!("fast flash decode batch expects GPU U32 meta [{m_tot}, 4], got {:?} {:?}", meta.dtype(), meta.shape())));
        }
        let kv_dt = ks[0].dtype();
        let hkv = ks[0].shape().get(1).copied().unwrap_or(0);
        if !kv_dt.is_float() || hkv == 0 || !h.is_multiple_of(hkv) {
            return Err(invalid("fast flash decode batch requires float KV with H % Hkv == 0".into()));
        }
        let meta_c = meta.try_contiguous()?;
        let meta_aligned = if (meta_c.offset() & 3) == 0 { meta_c } else { meta_c.try_copy()? };
        let mut inputs = Vec::with_capacity(2 + 2 * b);
        inputs.push(q.try_contiguous()?);
        inputs.push(meta_aligned);
        let mut k_arrs = Vec::with_capacity(b);
        let mut v_arrs = Vec::with_capacity(b);
        for (ka, va) in ks.iter().zip(vs) {
            if ka.device() != crate::Device::Gpu || va.device() != crate::Device::Gpu {
                return Err(invalid("fast flash decode batch requires GPU KV caches".into()));
            }
            if ka.dtype() != kv_dt || va.dtype() != kv_dt {
                return Err(invalid("fast flash decode batch requires uniform KV dtype across all slots".into()));
            }
            let (&[1, kh, _, kd], &[1, vh, _, vd]) = (ka.shape(), va.shape()) else {
                return Err(invalid("fast flash decode batch expects 4-D [1, Hkv, cap, D] KV caches".into()));
            };
            if kh != hkv || vh != hkv || kd != d || vd != d {
                return Err(invalid("fast flash decode batch KV shape mismatch across slots".into()));
            }
            let (k_hs, v_hs) = (kv_head_stride(ka.shape(), ka.strides()), kv_head_stride(va.shape(), va.strides()));
            if k_hs.is_some() && k_hs == v_hs {
                k_arrs.push(ka.clone());
                v_arrs.push(va.clone());
            } else {
                k_arrs.push(ka.try_contiguous()?);
                v_arrs.push(va.try_contiguous()?);
            }
        }
        inputs.extend(k_arrs);
        inputs.extend(v_arrs);
        Array::op(
            Prim::FastFlashDecodeBatch { scale_bits: scale.to_bits(), num_slots: b as u16, max_vis },
            q.dtype(),
            vec![1, m_tot, h * d],
            q.device(),
            inputs,
        )
    }

    /// # Panics
    /// As [`Array::try_flash_attention`].
    pub fn flash_attention(q: &Array, k: &Array, v: &Array, scale: f32, mask: AttnMask) -> Array {
        crate::array::or_panic(Array::try_flash_attention(q, k, v, scale, mask))
    }
}

/// The T2 opt-in flash kernels, asymmetric (`DK=192, DV=128`), and Q8 decode kernels implement
/// only full/causal masks: a symmetric bidirectional window would run as causal on the GPU while
/// the CPU stream honours it, so it is refused on every device. Encoders use [`Array::try_attention`]
/// (Exact) or [`Array::try_fast_flash_attention`] (Fast) for it.
fn refuse_bidirectional_window(what: &str, mask: AttnMask) -> Result<()> {
    match mask {
        AttnMask::BidirectionalWindow { .. } => Err(Error::Unsupported(format!(
            "{what} does not implement AttnMask::BidirectionalWindow (use the default attention)"
        ))),
        AttnMask::None | AttnMask::Causal { .. } => Ok(()),
    }
}

fn rows_u32(p: &AttnParams) -> Result<u32> {
    [p.b, p.h, p.tq].iter().try_fold(1u32, |a, &x| a.checked_mul(x)).ok_or_else(|| Error::Unsupported("attention rows beyond 2^32-1".into()))
}

/// GPU stream of `Prim::FlashAttention`. Returns the number of dispatches.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_gpu(
    ce: (&kernels::Context, &crate::eval::NodeEncoder),
    p: &AttnParams,
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
    scratch: &mut Vec<Arc<Storage>>,
) -> Result<usize> {
    if p.masked > 1 {
        return Err(Error::Internal("flash kernels got a non-causal mask (refused at op construction)".into()));
    }
    encode_with(ce, p, None, node, inputs, ins, out, scratch)
}

/// The flash + KV cache combinations implemented (docs/FP_CONTRACT_FLASH_KV.md): the full or
/// window (+ sinks) cache unquantised, the full cache 8-bit quantised.
pub(crate) fn kv_supported(windowed: bool, quant: Option<KvQuant>) -> Result<()> {
    match quant {
        Some(q) if q.bits != 8 => Err(Error::Unsupported(format!("flash attention needs an 8-bit KV cache; {}-bit is an experiment (docs/FP_CONTRACT_FLASH_KV.md)", q.bits))),
        Some(_) if windowed => Err(Error::Unsupported(
            "flash attention over a quantised window cache is not implemented (docs/FP_CONTRACT_FLASH_KV.md, \"The triple\"): use the default attention, or flash with an unquantised window or a full quantised cache".into(),
        )),
        _ => Ok(()),
    }
}

/// K/V of a KV-cache call: the stores' layout and quantisation.
type KvStores = (KvLayout, Option<KvQuant>);

/// Decode's dispatched segments of a KV-cache call over positions `offset .. offset + tq`
/// (docs/FP_CONTRACT_FLASH_KV.md): the sink segments, then from the first row's window start
/// to the last row's position. Every other segment has m = -inf for every row (step 3 skips
/// it). Returns (nsk, wseg, nseg): dispatched segment x is x (x < nsk) or wseg + x - nsk.
pub(crate) fn kv_segments(offset: usize, tq: usize, lay: KvLayout) -> (usize, usize, usize) {
    let (pmin, pmax) = (offset, offset + tq - 1);
    let hi = pmax / SEGMENT + 1;
    let w = lay.window as usize;
    let lo = if w != 0 && pmin + 1 > w { ((pmin + 1 - w) / SEGMENT).min(hi) } else { 0 };
    let nsk = lo.min((lay.sinks as usize).min(pmax + 1).div_ceil(SEGMENT));
    (nsk, lo, nsk + hi - lo)
}

/// The flash kernels over `p` (inputs q, k, v; `kv`: K/V are KV-cache stores with this layout
/// and quantisation, positions `0 .. p.tk`). Returns the number of dispatches.
#[allow(clippy::too_many_arguments)]
fn encode_with(
    (ctx, enc): (&kernels::Context, &crate::eval::NodeEncoder),
    p: &AttnParams,
    kv: Option<KvStores>,
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
    scratch: &mut Vec<Arc<Storage>>,
) -> Result<usize> {
    let dt = node.dtype();
    // a 16-bit KV store under f32: the mixed kernels, the f32 rules (FP_CONTRACT_KV_DTYPE.md)
    // (unquantised stores only: a quantised cache's K/V are packed U32 rows in the f32 kernels)
    let name = if kv.is_some_and(|(_, q)| q.is_some()) { dt.name().to_string() } else { crate::kvcache::kernel_dt(dt, inputs[1].dtype()) };
    let name = name.as_str();
    let (tq, tk, d) = (p.tq as usize, p.tk as usize, p.d as usize);
    let u = |x: usize| u32::try_from(x).map_err(|_| Error::Unsupported("attention keys beyond 2^32".into()));
    let (lay, quant) = kv.unwrap_or((KvLayout::FULL, None));
    let every = kv.is_some() && crate::kvcache::flash_every_segment();
    let (nsk, wseg, nseg) = match kv {
        Some((l, _)) if tq <= DECODE_MAX_TQ && !every => kv_segments(p.offset as usize, tq, l),
        _ => (0, 0, tk.div_ceil(SEGMENT)),
    };
    let (q8, row_len, group) = match quant {
        Some(qz) => ("_q8", qz.row_words(d, dt), qz.group),
        None => ("", d, 0),
    };
    let fparams = |nseg: usize, mode: u32| -> Result<Vec<u8>> {
        Ok(FlashParams { nseg: u(nseg)?, mode, sinks: lay.sinks, ring: lay.ring, nsk: u(nsk)?, wseg: u(wseg)?, row_len: u(row_len)?, group }.to_bytes())
    };
    let group_rows = (p.h / p.hkv) as usize * tq;
    let kv_groups = p.b as usize * p.hkv as usize;
    let bind = |enc: &crate::eval::NodeEncoder| {
        for k in 0..3 {
            enc.set_buffer(k, ins[k].buffer(), inputs[k].offset() * inputs[k].dtype().size());
        }
        enc.set_buffer(3, out.buffer(), 0);
        enc.set_bytes(4, &p.to_bytes());
    };
    let tg = MTLSize::x(128); // RX_FL_NT
    // decode: the smallest instantiated R covering the GQA group's rows (up to 8)
    let dr = [1usize, 2, 4, 8].into_iter().find(|&r| r >= group_rows).unwrap_or(8);
    if tq > DECODE_MAX_TQ {
        // the dtype K/V rows are read in (a quantised cache's: the activation dtype)
        let kv_dt = if quant.is_some() { dt } else { inputs[1].dtype() };
        let (pname, r, nt) = (prefill_kernel(q8, dt, kv_dt, d), prefill_rows(d), prefill_threads(dt, kv_dt, d));
        let pipe = ctx.pipeline(&pname)?;
        if nt > pipe.max_total_threads_per_threadgroup() {
            return Err(Error::Unsupported(format!("{pname}: {nt} threads per threadgroup, pipeline max {}", pipe.max_total_threads_per_threadgroup())));
        }
        enc.set_pipeline(&pipe);
        bind(enc);
        enc.set_bytes(5, &fparams(nseg, if every { 2 } else { 1 })?);
        enc.dispatch_threadgroups(MTLSize::new(group_rows.div_ceil(r), kv_groups, 1), MTLSize::x(nt));
        return Ok(1);
    }
    crate::alloc::clear_prefill_scratch();
    if nseg == 1 {
        enc.set_pipeline(&*ctx.pipeline(&variant(&format!("decode{q8}"), dr, d, name))?);
        bind(enc);
        enc.set_bytes(5, &fparams(1, 1)?);
        enc.set_buffer(6, out.buffer(), 0); // unused in mode 1
        enc.dispatch_threadgroups(MTLSize::new(1, group_rows.div_ceil(dr), kv_groups), tg);
        return Ok(1);
    }
    // segment partials (m, l, o[D]) as f32, then the ordered combine (nseg == 0: NaN rows)
    let rows = rows_u32(p)? as usize;
    let bytes = rows.checked_mul(nseg.max(1)).and_then(|x| x.checked_mul((d + 2) * 4)).ok_or_else(|| Error::Unsupported("flash attention scratch size".into()))?;
    let part = Arc::new(Storage::alloc(bytes)?);
    let fp = fparams(nseg, 0)?;
    let mut dispatches = 0;
    if nseg > 0 {
        enc.set_pipeline(&*ctx.pipeline(&variant(&format!("decode{q8}"), dr, d, name))?);
        bind(enc);
        enc.set_bytes(5, &fp);
        enc.set_buffer(6, part.buffer(), 0);
        enc.dispatch_threadgroups(MTLSize::new(nseg, group_rows.div_ceil(dr), kv_groups), tg);
        dispatches += 1;
    }
    let comb = ctx.pipeline(&format!("flash_combine_{}", dt.name()))?; // f32 partials only
    enc.set_pipeline(&comb);
    enc.set_buffer(0, part.buffer(), 0);
    enc.set_buffer(1, out.buffer(), 0);
    enc.set_bytes(2, &p.to_bytes());
    enc.set_bytes(3, &fp);
    let width = d.min(comb.max_total_threads_per_threadgroup()).max(1);
    enc.dispatch_threads(MTLSize::new(d, rows, 1), MTLSize::new(width, 1, 1));
    scratch.push(part);
    Ok(dispatches + 1)
}

/// GPU stream of a flash `Prim::KvAttention` (docs/FP_CONTRACT_FLASH_KV.md): inputs q and the
/// K, V stores, position j at row `layout.row(j)`. Returns the number of dispatches.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_kv_gpu(
    ce: (&kernels::Context, &crate::eval::NodeEncoder),
    (scale_bits, offset, layout, quant): (u32, u32, KvLayout, Option<KvQuant>),
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
    scratch: &mut Vec<Arc<Storage>>,
) -> Result<usize> {
    let (q, k, dt) = (&inputs[0], &inputs[1], node.dtype());
    let (qs, ks) = (q.shape(), k.shape());
    let u = |x: usize| u32::try_from(x).map_err(|_| Error::Unsupported("flash KV attention dims beyond 2^32-1".into()));
    let kv_hs = kv_head_stride(ks, k.strides()).ok_or_else(|| Error::Internal("KV store is not head-strided".into()))?;
    let p = AttnParams {
        b: u(qs[0])?,
        h: u(qs[1])?,
        hkv: u(ks[1])?,
        tq: u(qs[2])?,
        tk: u(offset as usize + qs[2])?,
        d: u(qs[3])?,
        offset,
        window: layout.window,
        masked: 1,
        scale: dt.load(dt.store(f32::from_bits(scale_bits))),
        kv_hs: u(kv_hs)?,
    };
    encode_with(ce, &p, Some((layout, quant)), node, inputs, ins, out, scratch)
}

fn bits_of(st: &Storage, a: &Array) -> Result<Win<u32>> {
    let (lo, hi) = span(a.shape(), a.strides(), a.offset());
    Ok(Win::new(st.read_bits_range(a.dtype(), lo, hi)?, lo))
}

/// CPU stream (the spec, executed directly): stored bits of the output.
pub(crate) fn run_cpu(p: &AttnParams, mask: AttnMask, node: &Array, inputs: &[Array], ins: &[Arc<Storage>]) -> Result<Vec<u32>> {
    let dt = node.dtype();
    let load = |k: usize| -> Result<Vec<f32>> {
        let a = &inputs[k];
        let bits = bits_of(&ins[k], a)?;
        let needed = extent(a.shape(), a.strides(), a.offset());
        if needed > bits.len() {
            return Err(Error::Internal(format!("input view needs {needed} elements, storage has {}", bits.len())));
        }
        // k/v may be head-strided views of a cache buffer: gather row-major
        Ok((0..a.size()).map(|e| a.dtype().load(bits[strided_offset(e, a.shape(), a.strides(), a.offset())])).collect())
    };
    let (q, k, v) = (load(0)?, load(1)?, load(2)?);
    let (h, hkv, tq, tk, d) = (p.h as usize, p.hkv as usize, p.tq as usize, p.tk as usize, p.d as usize);
    let dv = inputs[2].shape()[3];
    if dv != d {
        let mut y = Vec::with_capacity(node.size());
        for row in 0..(p.b as usize) * h * tq {
            let (i, hh, bb) = (row % tq, (row / tq) % h, row / (tq * h));
            let kvh = bb * hkv + hh / (h / hkv);
            let qr = &q[row * d..(row + 1) * d];
            let kb = &k[kvh * tk * d..(kvh + 1) * tk * d];
            let vb = &v[kvh * tk * dv..(kvh + 1) * tk * dv];
            let mut scores = vec![f32::NEG_INFINITY; tk];
            let mut m = f32::NEG_INFINITY;
            for j in 0..tk {
                let vis = match mask {
                    AttnMask::None => true,
                    AttnMask::Causal { offset, window } => {
                        let qa = offset as usize + i;
                        j <= qa && (window == 0 || j + window as usize > qa)
                    }
                    AttnMask::BidirectionalWindow { half_window } => {
                        i.abs_diff(j) <= half_window as usize
                    }
                };
                if vis {
                    let dot: f32 = qr.iter().zip(&kb[j * d..(j + 1) * d]).map(|(a, b)| a * b).sum();
                    let s = dot * p.scale;
                    scores[j] = s;
                    if s > m {
                        m = s;
                    }
                }
            }
            let mut l = 0.0f32;
            for s in &mut scores {
                if s.is_finite() {
                    *s = (*s - m).exp();
                    l += *s;
                } else {
                    *s = 0.0;
                }
            }
            let mut o = vec![0.0f32; dv];
            for j in 0..tk {
                let w = scores[j];
                if w > 0.0 {
                    for c in 0..dv {
                        o[c] += w * vb[j * dv + c];
                    }
                }
            }
            let inv = if l > 0.0 { 1.0 / l } else { f32::NAN };
            y.extend(o.into_iter().map(|x| dt.store(x * inv)));
        }
        return Ok(y);
    }
    let spec = reference::attention::AttnSpec { tk, d, scale_t: p.scale, mask, dt };
    let mut y = Vec::with_capacity(node.size());
    for row in 0..(p.b as usize) * h * tq {
        let (i, hh, bb) = (row % tq, (row / tq) % h, row / (tq * h));
        let kv = (bb * hkv + hh / (h / hkv)) * tk * d;
        let o = reference::flash_attention::flash_attention_row(&spec, &q[row * d..(row + 1) * d], &k[kv..kv + tk * d], &v[kv..kv + tk * d], i);
        y.extend(o.into_iter().map(|x| dt.store(x)));
    }
    Ok(y)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The decode segment rule of the KV cache modes: the dispatched segments are exactly the
    /// segments holding a key some row of the call sees (each once, ascending); the others are
    /// those step 3 skips for every row.
    #[test]
    fn kv_decode_segments_are_the_visible_ones() {
        for (s, w) in [(0u32, 0u32), (0, 1), (0, 37), (5, 37), (133, 129), (128, 128), (300, 40), (1, 1), (127, 300)] {
            let lay = KvLayout { sinks: s, window: w, ring: 0 };
            for offset in [0usize, 1, 40, 127, 128, 255, 300, 433, 1000, 4097] {
                for tq in 1..=DECODE_MAX_TQ {
                    let (nsk, wseg, nseg) = kv_segments(offset, tq, lay);
                    let got: Vec<usize> = (0..nseg).map(|x| if x < nsk { x } else { wseg + x - nsk }).collect();
                    let want: Vec<usize> = (0..(offset + tq).div_ceil(SEGMENT)).filter(|&g| (offset..offset + tq).any(|p| (g * SEGMENT..(g + 1) * SEGMENT).any(|j| lay.is_visible(p, j)))).collect();
                    assert_eq!(got, want, "S {s} W {w} offset {offset} tq {tq}");
                }
            }
        }
    }

    /// The prefill tile rule (16 rows; 128 threads for f32 over f32 K/V with D <= 128, else
    /// 256, a 16-bit KV store under f32 included; 8 rows for D > 256) and the kernel names it selects; any tile
    /// gives the same bits (tests/flash_attention.rs, tests/kv_dtype.rs).
    #[test]
    fn prefill_tile_rule() {
        let names = |dt: Dtype| -> Vec<String> { [1, 64, 128, 129, 256].iter().map(|&d| prefill_kernel("", dt, dt, d)).collect() };
        for kv in [Dtype::BF16, Dtype::F16] {
            let mixed: Vec<String> = [1, 128, 129].iter().map(|&d| prefill_kernel("", Dtype::F32, kv, d)).collect();
            let n = kv.name();
            assert_eq!(mixed, [format!("flash_prefill_r16_t256_d1_f32_kv{n}"), format!("flash_prefill_r16_t256_d1_f32_kv{n}"), format!("flash_prefill_r16_t256_d2_f32_kv{n}")]);
        }
        assert_eq!(prefill_kernel("_q8", Dtype::F32, Dtype::F32, 128), "flash_prefill_q8_r16_t128_d1_f32");
        assert_eq!(names(Dtype::F32), ["flash_prefill_r16_t128_d1_f32", "flash_prefill_r16_t128_d1_f32", "flash_prefill_r16_t128_d1_f32", "flash_prefill_r16_t256_d2_f32", "flash_prefill_r16_t256_d2_f32"]);
        for (dt, n) in [(Dtype::BF16, "bf16"), (Dtype::F16, "f16")] {
            let want: Vec<String> = ["d1", "d1", "d1", "d2", "d2"].iter().map(|dc| format!("flash_prefill_r16_t256_{dc}_{n}")).collect();
            assert_eq!(names(dt), want);
        }
        assert_eq!((PREFILL_ROWS, kernels::FLASH_PREFILL_THREADS, kernels::FLASH_PREFILL_THREADS_F32), (16, 256, 128));
        // head dims 257..=512: 8-row tiles of 256 threads, DC 4 (decode too)
        for d in [257, 384, 400, 512] {
            assert_eq!(prefill_kernel("", Dtype::F32, Dtype::F32, d), "flash_prefill_r8_t256_d4_f32");
            assert_eq!(prefill_kernel("_q8", Dtype::BF16, Dtype::BF16, d), "flash_prefill_q8_r8_t256_d4_bf16");
            assert_eq!(prefill_kernel("", Dtype::F32, Dtype::BF16, d), "flash_prefill_r8_t256_d4_f32_kvbf16");
            assert_eq!(variant("decode", 8, d, "f16"), "flash_decode_r8_d4_f16");
        }
        assert_eq!(variant("decode", 4, 256, "f16"), "flash_decode_r4_d2_f16");
        assert_eq!(kernels::FLASH_PREFILL_ROWS_WIDE, 8);
        assert_eq!(DECODE_MAX_TQ, 4);
    }
}
