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
/// (`kernels::FLASH_PREFILL_THREADS_F32`) for f32 with D <= 128; both checked against the MSL.
/// The measured best tiles per dtype (flash_attention.metal and ROADMAP, "Flash attention
/// (opt-in)": M3 Ultra, Tq 2048 at depth 0 to 64k); any tile gives the same bits.
const PREFILL_ROWS: usize = kernels::FLASH_PREFILL_ROWS;
fn prefill_threads(dt: Dtype, d: usize) -> usize {
    if dt == Dtype::F32 && d <= 128 { kernels::FLASH_PREFILL_THREADS_F32 } else { kernels::FLASH_PREFILL_THREADS }
}
fn prefill_kernel(dt: Dtype, d: usize) -> String {
    format!("flash_prefill_r{PREFILL_ROWS}_t{}_d{}_{}", prefill_threads(dt, d), d.div_ceil(128).max(1), dt.name())
}

/// Kernel name for `rows` rows per threadgroup (an instantiated R) and head dim `d`
/// (DC = ceil(D / 128) dims per thread).
fn variant(kind: &str, rows: usize, d: usize, dt: &str) -> String {
    format!("flash_{kind}_r{rows}_d{}_{dt}", d.div_ceil(128).max(1))
}

impl Array {
    /// Opt-in flash attention (docs/FP_CONTRACT.md, "Flash attention (opt-in)"). Shapes,
    /// masks and GQA as [`Array::try_attention`]: `q` [B, H, Tq, D]; `k`, `v` [B, Hkv, Tk, D];
    /// H a multiple of Hkv; D <= 256. A row with no visible key (including Tk = 0) is NaN.
    pub fn try_flash_attention(q: &Array, k: &Array, v: &Array, scale: f32, mask: AttnMask) -> Result<Array> {
        q.require_float("flash attention")?;
        let same = |a: &Array| a.dtype() == q.dtype() && a.device() == q.device() && a.ndim() == 4;
        if q.ndim() != 4 || !same(k) || !same(v) {
            return Err(invalid(format!("flash attention needs rank-4 q/k/v of one dtype and device, got {:?} {:?} {:?}", q.shape(), k.shape(), v.shape())));
        }
        let (qs, ks) = (q.shape(), k.shape());
        let (b, h, tq, d, hkv) = (qs[0], qs[1], qs[2], qs[3], ks[1]);
        if ks[0] != b || ks[3] != d || v.shape() != ks || hkv == 0 || h % hkv != 0 || d > 256 || !scale.is_finite() {
            return Err(invalid(format!(
                "flash attention shapes q {qs:?}, k {ks:?}, v {:?}: need k == v == [B, Hkv, Tk, D], H % Hkv == 0, D <= 256, finite scale",
                v.shape()
            )));
        }
        // keys are stepped in a 32-bit uint: refused on every device, as `try_attention`
        kernels::row_len(ks[2])?;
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

    /// # Panics
    /// As [`Array::try_flash_attention`].
    pub fn flash_attention(q: &Array, k: &Array, v: &Array, scale: f32, mask: AttnMask) -> Array {
        crate::array::or_panic(Array::try_flash_attention(q, k, v, scale, mask))
    }
}

fn rows_u32(p: &AttnParams) -> Result<u32> {
    [p.b, p.h, p.tq].iter().try_fold(1u32, |a, &x| a.checked_mul(x)).ok_or_else(|| Error::Unsupported("attention rows beyond 2^32-1".into()))
}

/// GPU stream of `Prim::FlashAttention`. Returns the number of dispatches.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_gpu(
    (ctx, enc): (&kernels::Context, &crate::eval::NodeEncoder),
    p: &AttnParams,
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
    scratch: &mut Vec<Arc<Storage>>,
) -> Result<usize> {
    let dt = node.dtype();
    let name = dt.name();
    let (tq, tk, d) = (p.tq as usize, p.tk as usize, p.d as usize);
    let nseg = tk.div_ceil(SEGMENT);
    let nseg32 = u32::try_from(nseg).map_err(|_| Error::Unsupported("attention keys beyond 2^32".into()))?;
    let group_rows = (p.h / p.hkv) as usize * tq;
    let kv_groups = p.b as usize * p.hkv as usize;
    let bind = |enc: &crate::eval::NodeEncoder| {
        for k in 0..3 {
            enc.set_buffer(k, ins[k].buffer(), inputs[k].offset() * dt.size());
        }
        enc.set_buffer(3, out.buffer(), 0);
        enc.set_bytes(4, &p.to_bytes());
    };
    let tg = MTLSize::x(128); // RX_FL_NT
    // decode: the smallest instantiated R covering the GQA group's rows (up to 8)
    let dr = [1usize, 2, 4, 8].into_iter().find(|&r| r >= group_rows).unwrap_or(8);
    if tq > DECODE_MAX_TQ {
        let (pname, r, nt) = (prefill_kernel(dt, d), PREFILL_ROWS, prefill_threads(dt, d));
        let pipe = ctx.pipeline(&pname)?;
        if nt > pipe.max_total_threads_per_threadgroup() {
            return Err(Error::Unsupported(format!("{pname}: {nt} threads per threadgroup, pipeline max {}", pipe.max_total_threads_per_threadgroup())));
        }
        enc.set_pipeline(&pipe);
        bind(enc);
        enc.set_bytes(5, &FlashParams { nseg: nseg32, mode: 1 }.to_bytes());
        enc.dispatch_threadgroups(MTLSize::new(group_rows.div_ceil(r), kv_groups, 1), MTLSize::x(nt));
        return Ok(1);
    }
    if nseg == 1 {
        enc.set_pipeline(&*ctx.pipeline(&variant("decode", dr, d, name))?);
        bind(enc);
        enc.set_bytes(5, &FlashParams { nseg: 1, mode: 1 }.to_bytes());
        enc.set_buffer(6, out.buffer(), 0); // unused in mode 1
        enc.dispatch_threadgroups(MTLSize::new(1, group_rows.div_ceil(dr), kv_groups), tg);
        return Ok(1);
    }
    // segment partials (m, l, o[D]) as f32, then the ordered combine (nseg == 0: NaN rows)
    let rows = rows_u32(p)? as usize;
    let bytes = rows.checked_mul(nseg.max(1)).and_then(|x| x.checked_mul((d + 2) * 4)).ok_or_else(|| Error::Unsupported("flash attention scratch size".into()))?;
    let part = Arc::new(Storage::alloc(bytes)?);
    let fp = FlashParams { nseg: nseg32, mode: 0 }.to_bytes();
    let mut dispatches = 0;
    if nseg > 0 {
        enc.set_pipeline(&*ctx.pipeline(&variant("decode", dr, d, name))?);
        bind(enc);
        enc.set_bytes(5, &fp);
        enc.set_buffer(6, part.buffer(), 0);
        enc.dispatch_threadgroups(MTLSize::new(nseg, group_rows.div_ceil(dr), kv_groups), tg);
        dispatches += 1;
    }
    let comb = ctx.pipeline(&format!("flash_combine_{name}"))?;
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
        Ok((0..a.size()).map(|e| dt.load(bits[strided_offset(e, a.shape(), a.strides(), a.offset())])).collect())
    };
    let (q, k, v) = (load(0)?, load(1)?, load(2)?);
    let (h, hkv, tq, tk, d) = (p.h as usize, p.hkv as usize, p.tq as usize, p.tk as usize, p.d as usize);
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

    /// The prefill tile rule (16 rows; 128 threads for f32 with D <= 128, else 256) and the
    /// kernel names it selects; any tile gives the same bits (tests/flash_attention.rs).
    #[test]
    fn prefill_tile_rule() {
        let names = |dt: Dtype| -> Vec<String> { [1, 64, 128, 129, 256].iter().map(|&d| prefill_kernel(dt, d)).collect() };
        assert_eq!(names(Dtype::F32), ["flash_prefill_r16_t128_d1_f32", "flash_prefill_r16_t128_d1_f32", "flash_prefill_r16_t128_d1_f32", "flash_prefill_r16_t256_d2_f32", "flash_prefill_r16_t256_d2_f32"]);
        for (dt, n) in [(Dtype::BF16, "bf16"), (Dtype::F16, "f16")] {
            let want: Vec<String> = ["d1", "d1", "d1", "d2", "d2"].iter().map(|dc| format!("flash_prefill_r16_t256_{dc}_{n}")).collect();
            assert_eq!(names(dt), want);
        }
        assert_eq!((PREFILL_ROWS, kernels::FLASH_PREFILL_THREADS, kernels::FLASH_PREFILL_THREADS_F32), (16, 256, 128));
        assert_eq!(DECODE_MAX_TQ, 4);
    }
}
