//! GGUF block-quantised weights (Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K,
//! IQ4_NL, IQ4_XS) as rustmlx primitives.
//!
//! The dequantisation is pinned in docs/FP_CONTRACT.md ("GGUF quantisation") and specified by
//! `reference::gguf`. A [`GgufWeight`] is built from the raw GGUF block bytes of one tensor;
//! [`GgufWeight::try_dequantize`] and [`Array::try_gguf_matmul`] are lazy graph ops on both
//! streams, bit-identical by contract.

use crate::alloc::Storage;
use crate::array::{Array, Device, Prim, invalid, or_panic};
use crate::layout::{collapse_batch, validate_shape};
use kernels::metal::{Error, HostMem, Result};
pub use reference::gguf::GgufFormat;
use reference::dtype::Dtype;
use std::sync::Arc;

/// A GGUF block-quantised weight, repacked exactly into aligned planes (see
/// `reference::gguf::repack`). Immutable; cheap to clone (the planes are `Array` handles).
#[derive(Clone)]
pub struct GgufWeight {
    format: GgufFormat,
    shape: Vec<usize>,
    qs: Array,
    meta: Array,
}

impl GgufWeight {
    /// Build a weight from one GGUF tensor's raw block bytes.
    ///
    /// `shape` is in rustmlx (row-major) order, i.e. the GGUF `ne` reversed: a GGUF tensor
    /// with `ne = [K, N]` has `shape = [N, K]`. The last axis (K) is the quantised one and
    /// must be a positive multiple of the block size; the leading axes are flattened to N rows.
    ///
    /// `raw` is exactly the tensor's data as stored in the file, starting at its data offset:
    /// N rows of K / QK blocks each, rows back to back, no padding, little-endian:
    /// - `Q8_0` (QK = 32, 34 bytes per block): `d: f16`, then `qs: [i8; 32]`; element i of
    ///   the block is `qs[i]`, and `w = d * qs[i]`.
    /// - `Q4K` (QK = 256, 144 bytes per super-block): `d: f16`, `dmin: f16`,
    ///   `scales: [u8; 12]` (6-bit scale/min of 8 sub-blocks of 32, llama.cpp
    ///   `get_scale_min_k4` packing), `qs: [u8; 128]`; byte `qs[32c + l]` holds element
    ///   `64c + l` (low nibble) and `64c + 32 + l` (high nibble); `w = d*sc*q - dmin*m`.
    /// - `Q6K` (QK = 256, 210 bytes per super-block): `ql: [u8; 128]`, `qh: [u8; 64]`,
    ///   `scales: [i8; 16]` (one per 16 weights), `d: f16`; element `128h + 32t + l` takes
    ///   its low 4 bits from `ql[64h + 32(t & 1) + l]` (low nibble for t < 2, high otherwise)
    ///   and its high 2 bits from `qh[32h + l] >> 2t`; `w = d * scales[e / 16] * (q - 32)`.
    /// - `Q5K` (176 bytes): Q4_K's `d`, `dmin`, `scales[12]`, then `qh: [u8; 32]`, `qs: [u8;
    ///   128]` (Q4_K nibble order); the fifth bit of element e is bit e/32 of `qh[e % 32]`.
    /// - `Q3K` (110 bytes): `hmask: [u8; 32]`, `qs: [u8; 64]` (2-bit), `scales: [u8; 12]` (16
    ///   6-bit scales), `d: f16`; `w = d * (s - 32) * (lo - (hmask bit ? 0 : 4))`.
    /// - `Q2K` (84 bytes): `scales: [u8; 16]` (scale | min << 4), `qs: [u8; 64]`, `d`, `dmin`;
    ///   `w = d*sc*q - dmin*min`.
    /// - `Q4_0` (QK = 32, 18 bytes: `d`, `qs[16]`), `Q4_1` (20: `d`, `m`, `qs`), `Q5_0` (22:
    ///   `d`, `qh[4]`, `qs`), `Q5_1` (24: `d`, `m`, `qh`, `qs`), `IQ4NL` (18, as Q4_0): element
    ///   j < 16 is the low nibble of `qs[j]`, j + 16 its high nibble, the fifth bit is bit e of
    ///   `qh`; `w = (q - 8) d`, `q d + m`, `(q - 16) d`, `q d + m`, `d * kvalues_iq4nl[q]`.
    /// - `IQ4XS` (136 bytes): `d`, `scales_h: u16`, `scales_l: [u8; 4]`, `qs: [u8; 128]`;
    ///   `w = d * (ls - 32) * kvalues_iq4nl[q]` with a 6-bit `ls` per 32 weights.
    ///
    /// The exact bit layouts and op orders are pinned in docs/FP_CONTRACT.md.
    ///
    /// `raw.len()` must equal `N * K / QK * block_bytes`. No alignment is required. The bytes
    /// are copied (repacked) into new device-visible storage; `raw` may be dropped afterwards.
    pub fn from_blocks(raw: &[u8], format: GgufFormat, shape: &[usize], device: Device) -> Result<GgufWeight> {
        Self::from_blocks_inner(raw, format, shape, device, true)
    }

    /// Single-threaded variant for callers already parallelizing across multiple tensors.
    pub(crate) fn from_blocks_serial(raw: &[u8], format: GgufFormat, shape: &[usize], device: Device) -> Result<GgufWeight> {
        Self::from_blocks_inner(raw, format, shape, device, false)
    }

    fn from_blocks_inner(raw: &[u8], format: GgufFormat, shape: &[usize], device: Device, parallel: bool) -> Result<GgufWeight> {
        let (&k, lead) = shape.split_last().ok_or_else(|| invalid("GGUF weight: empty shape".into()))?;
        let n = lead.iter().try_fold(1usize, |a, &x| a.checked_mul(x)).ok_or_else(|| invalid(format!("GGUF weight: shape {shape:?} overflows")))?;
        let len = format.raw_len(n, k).map_err(invalid)?;
        if raw.len() != len {
            return Err(invalid(format!("{}: {} bytes for [{n}, {k}], expected {len}", format.name(), raw.len())));
        }
        let q_row = k / format.per_word();
        let m_row = format.meta_per_row(k);
        let q_shape = [n, q_row];
        let m_shape = [n, m_row];
        let q_elems = validate_shape(&q_shape)?;
        let m_elems = validate_shape(&m_shape)?;
        let m_dt = format.meta_dtype();
        crate::alloc::check_buffer_bytes(crate::alloc::bucket(q_elems.saturating_mul(4)))?;
        crate::alloc::check_buffer_bytes(crate::alloc::bucket(m_elems.saturating_mul(m_dt.size())))?;
        let mut qs_mem = HostMem::zeroed(q_elems * 4)?;
        let mut meta_mem = HostMem::zeroed(m_elems * m_dt.size())?;
        repack_rows_into(
            format,
            raw,
            n,
            k,
            &mut qs_mem.as_mut_slice::<u32>()[..q_elems],
            &mut meta_mem,
            m_elems,
            parallel,
        )?;
        let qs = Array::from_storage(Arc::new(Storage::from_host_mem(qs_mem)?), Dtype::U32, &q_shape, 0, device)?;
        let meta = Array::from_storage(Arc::new(Storage::from_host_mem(meta_mem)?), m_dt, &m_shape, 0, device)?;
        Ok(GgufWeight { format, shape: shape.to_vec(), qs, meta })
    }

    pub fn format(&self) -> GgufFormat {
        self.format
    }

    /// Logical shape (last axis = K, the quantised one).
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Flattened rows N.
    pub fn rows(&self) -> usize {
        self.qs.shape()[0]
    }

    /// Row length K.
    pub fn cols(&self) -> usize {
        self.shape.last().copied().unwrap_or(0)
    }

    pub fn device(&self) -> Device {
        self.qs.device()
    }

    /// The aligned planes `(qs U32 [N, K/per_word], meta [N, meta_per_row(K)])`: meta is F16
    /// `d` for Q8_0, Q4_0 and IQ4_NL, U32 words otherwise (layouts: `reference::gguf::repack`;
    /// e.g. Q4_K: each super-block's first 16 bytes verbatim; Q6_K: `d`, 4 scale words, 16
    /// words of high 2-bit pairs).
    pub fn planes(&self) -> (&Array, &Array) {
        (&self.qs, &self.meta)
    }

    /// Construct a weight from pre-validated row-stacked `(qs, meta)` planes (`Linear::fuse`).
    pub(crate) fn from_planes(format: GgufFormat, shape: Vec<usize>, qs: Array, meta: Array) -> GgufWeight {
        GgufWeight { format, shape, qs, meta }
    }

    /// The same weight with subsequent ops on `device` (no copy).
    pub fn on(&self, device: Device) -> GgufWeight {
        GgufWeight { format: self.format, shape: self.shape.clone(), qs: self.qs.on(device), meta: self.meta.on(device) }
    }

    /// Dequantise to `dtype` (f32, f16 or bf16) with the pinned formula; shape [`Self::shape`].
    pub fn try_dequantize(&self, dtype: Dtype) -> Result<Array> {
        if !dtype.is_float() {
            return Err(invalid(format!("GGUF dequantize to {dtype:?}")));
        }
        let (n, k) = (self.rows(), self.cols());
        let ins = vec![self.qs.try_contiguous()?, self.meta.try_contiguous()?];
        let w = Array::op(Prim::GgufDequantize(self.format), dtype, vec![n, k], self.device(), ins)?;
        if self.shape.len() == 2 { Ok(w) } else { w.try_reshape(&self.shape) }
    }

    /// # Panics
    /// As [`GgufWeight::try_dequantize`].
    pub fn dequantize(&self, dtype: Dtype) -> Array {
        or_panic(self.try_dequantize(dtype))
    }
    /// Zero-copy row range `[start..end, K]` of a 2-D GGUF weight (realigning `meta` only if a
    /// 2-byte `F16` scale slice starts at an odd element offset not divisible by 4 bytes).
    pub fn try_slice_rows(&self, start: usize, end: usize) -> Result<GgufWeight> {
        if self.shape.len() != 2 || start >= end || end > self.rows() {
            return Err(invalid(format!("GGUF slice_rows {start}..{end} out of range for {:?}", self.shape)));
        }
        let qs = self.qs.try_slice(0, start, end)?;
        let meta_s = self.meta.try_slice(0, start, end)?;
        let meta = if (meta_s.offset() * meta_s.dtype().size()).is_multiple_of(4) {
            meta_s
        } else {
            Array::op(Prim::Copy, meta_s.dtype(), meta_s.shape().to_vec(), meta_s.device(), vec![meta_s])?
        };
        Ok(GgufWeight { format: self.format, shape: vec![end - start, self.cols()], qs, meta })
    }

    /// Rows `indices` (U32, 1-D) of a 2-D weight, still quantised: the planes are row-wise,
    /// so this gathers whole rows of blocks (a bit copy). Shape [indices.len(), K].
    pub fn try_take_rows(&self, indices: &Array) -> Result<GgufWeight> {
        if self.shape.len() != 2 || indices.ndim() != 1 {
            return Err(invalid(format!("GGUF take_rows: weight {:?}, indices {:?}", self.shape, indices.shape())));
        }
        let (qs, meta) = (self.qs.try_take_rows(indices)?, self.meta.try_take_rows(indices)?);
        Ok(GgufWeight { format: self.format, shape: vec![indices.size(), self.cols()], qs, meta })
    }
}

/// Parallel zero-copy repack of `n` GGUF rows directly into pre-allocated `HostMem` plane slices
/// (`qs_out` and `meta_mem`), avoiding per-block and per-chunk heap allocations and copies.
#[allow(clippy::too_many_arguments)]
fn repack_rows_into(
    format: GgufFormat,
    raw: &[u8],
    n: usize,
    k: usize,
    qs_out: &mut [u32],
    meta_mem: &mut HostMem,
    m_elems: usize,
    parallel: bool,
) -> Result<()> {
    const MIN_PARALLEL_BYTES: usize = 512 << 10;
    let is_u32 = format.meta_dtype() == Dtype::U32;
    if n == 0 {
        return Ok(());
    }
    if !parallel || n <= 1 || raw.len() <= MIN_PARALLEL_BYTES {
        let res = if is_u32 {
            reference::gguf::repack_into_slices(format, raw, n, k, qs_out, Some(&mut meta_mem.as_mut_slice::<u32>()[..m_elems]), None)
        } else {
            reference::gguf::repack_into_slices(format, raw, n, k, qs_out, None, Some(&mut meta_mem.as_mut_slice::<u16>()[..m_elems]))
        };
        return res.map_err(invalid);
    }
    let row_bytes = raw.len() / n;
    let q_row = k / format.per_word();
    let m_row = format.meta_per_row(k);
    let threads = std::thread::available_parallelism().map_or(1, |p| p.get()).clamp(1, 16);
    let rows_per_chunk = n.div_ceil(threads).max(1);
    if is_u32 {
        let meta_s = &mut meta_mem.as_mut_slice::<u32>()[..m_elems];
        std::thread::scope(|s| {
            let mut handles = Vec::new();
            let mut rem_raw = raw;
            let mut rem_q = qs_out;
            let mut rem_m = meta_s;
            let mut left = n;
            while left > 0 {
                let c = rows_per_chunk.min(left);
                let (c_raw, rest_raw) = rem_raw.split_at(c * row_bytes);
                let (c_q, rest_q) = rem_q.split_at_mut(c * q_row);
                let (c_m, rest_m) = rem_m.split_at_mut(c * m_row);
                rem_raw = rest_raw;
                rem_q = rest_q;
                rem_m = rest_m;
                left -= c;
                handles.push(s.spawn(move || reference::gguf::repack_into_slices(format, c_raw, c, k, c_q, Some(c_m), None)));
            }
            let joined: Vec<_> = handles.into_iter().map(|h| h.join()).collect();
            for j in joined {
                j.map_err(|_| Error::Internal("GGUF repack worker thread panicked".into()))?.map_err(invalid)?;
            }
            Ok(())
        })
    } else {
        let meta_s = &mut meta_mem.as_mut_slice::<u16>()[..m_elems];
        std::thread::scope(|s| {
            let mut handles = Vec::new();
            let mut rem_raw = raw;
            let mut rem_q = qs_out;
            let mut rem_m = meta_s;
            let mut left = n;
            while left > 0 {
                let c = rows_per_chunk.min(left);
                let (c_raw, rest_raw) = rem_raw.split_at(c * row_bytes);
                let (c_q, rest_q) = rem_q.split_at_mut(c * q_row);
                let (c_m, rest_m) = rem_m.split_at_mut(c * m_row);
                rem_raw = rest_raw;
                rem_q = rest_q;
                rem_m = rest_m;
                left -= c;
                handles.push(s.spawn(move || reference::gguf::repack_into_slices(format, c_raw, c, k, c_q, None, Some(c_m))));
            }
            let joined: Vec<_> = handles.into_iter().map(|h| h.join()).collect();
            for j in joined {
                j.map_err(|_| Error::Internal("GGUF repack worker thread panicked".into()))?.map_err(invalid)?;
            }
            Ok(())
        })
    }
}

impl Array {
    /// `self [..., M, K] @ W.T -> [..., M, N]` for a 2-D GGUF weight W [N, K], defined by
    /// docs/FP_CONTRACT.md "Quantised matmul family": the f32 dequantised weights in 256-element
    /// K-segment chains folded in order, rounded once to x's dtype (so not, in general,
    /// `self.matmul(&w.dequantize(self.dtype()).t())`). Rows <= 4 use the decode matrix-vector
    /// kernel, more rows the tiled kernel; same bits either way.
    /// Differentiable w.r.t. `self` only (the weight is frozen).
    pub fn try_gguf_matmul(&self, w: &GgufWeight) -> Result<Array> {
        self.gguf_matmul_prim(w, Prim::GgufMatmul(w.format))
    }

    /// Tier T1 fast GGUF matrix product (`ExecMode::Fast`, hardware `simdgroup_matrix` on GPU).
    pub fn try_fast_gguf_matmul(&self, w: &GgufWeight) -> Result<Array> {
        self.gguf_matmul_prim(w, Prim::FastGgufMatmul(w.format))
    }

    /// Tier T1 fused dense GGUF `[gate; up]` + SwiGLU (`is_geglu = false`) | GeGLU (`is_geglu = true`)
    /// for small-batch GPU decode (`ExecMode::Fast`, `1..=16` token rows). `w` must have shape `[2 * N, K]`.
    pub fn try_fast_gguf_act(&self, w: &GgufWeight, is_geglu: bool) -> Result<Array> {
        self.require_float("fast_gguf_act")?;
        let nd = self.ndim();
        if nd < 2 {
            return Err(Error::InvalidArgument("fast_gguf_act shape/device/format unsupported".into()));
        }
        let (two_n, k) = (w.rows(), w.cols());
        let rows: usize = self.shape()[..nd - 1].iter().product();
        if w.shape.len() != 2
            || !two_n.is_multiple_of(2)
            || two_n == 0
            || !(1..=crate::eval::params::T1_GGUF_ACT_MAX_ROWS).contains(&rows)
            || self.shape()[nd - 1] != k
            || self.device() != Device::Gpu
            || w.device() != Device::Gpu
            || !k.is_multiple_of(32)
            || !crate::eval::fast_quant::supports_t1_fused_gguf(w.format)
        {
            return Err(Error::InvalidArgument("fast_gguf_act shape/device/format unsupported".into()));
        }
        let mut out_shape = self.shape().to_vec();
        out_shape[nd - 1] = two_n / 2;
        Array::op(
            Prim::FastGgufAct { fmt: w.format, is_geglu },
            self.dtype(),
            out_shape,
            Device::Gpu,
            vec![self.try_contiguous()?, w.qs.try_contiguous()?, w.meta.try_contiguous()?],
        )
    }

    fn gguf_matmul_prim(&self, w: &GgufWeight, prim: Prim) -> Result<Array> {
        self.require_float("gguf_matmul")?;
        let nd = self.ndim();
        let (n, k) = (w.rows(), w.cols());
        if w.shape.len() != 2 || nd < 2 || self.shape()[nd - 1] != k || self.device() != w.device() {
            return Err(invalid(format!(
                "gguf_matmul: x {:?} on {:?} vs weight {:?} ({:?}) on {:?}",
                self.shape(),
                self.device(),
                w.shape,
                w.format,
                w.device()
            )));
        }
        let nb = nd - 2;
        let x = if collapse_batch(&self.shape()[..nb], &self.strides()[..nb]).is_some() { self.clone() } else { self.try_contiguous()? };
        let mut shape = self.shape().to_vec();
        shape[nd - 1] = n;
        let ins = vec![x, w.qs.try_contiguous()?, w.meta.try_contiguous()?];
        Array::op(prim, self.dtype(), shape, self.device(), ins)
    }

    /// # Panics
    /// As [`Array::try_gguf_matmul`].
    pub fn gguf_matmul(&self, w: &GgufWeight) -> Array {
        or_panic(self.try_gguf_matmul(w))
    }
}
