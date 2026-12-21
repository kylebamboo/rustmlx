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
use std::sync::{Arc, OnceLock};

/// A GGUF block-quantised weight, repacked exactly into aligned planes (see
/// `reference::gguf::repack`; Q4_K as the file's own bytes (which a mapped file serves in place), Q5_K, Q6_K
/// and pair-interleaved Q4_0 repacked, each into one interleaved array per row, docs/QUANT_LAYOUT.md).
/// Immutable; cheap to clone (the planes are `Array` handles).
#[derive(Clone)]
pub struct GgufWeight {
    format: GgufFormat,
    shape: Box<[usize]>,
    qs: Array,
    meta: Array,
    /// `Some` for a weight that views a mapped file in place and / or a row range of every expert of a larger stack.
    ext: Option<Box<Ext>>,
}

/// What a weight that is not plain owned planes carries (one box, so the enums holding weights stay small).
#[derive(Clone)]
struct Ext {
    /// The weight views a row range of every expert of a larger stack ([`GgufWeight::try_split_expert_rows`]).
    rows: Option<ExpertRows>,
    /// Counts the weight's bytes in [`crate::alloc::mapped_view_bytes`] while it, a clone or a split view is alive.
    _mapped: Option<Arc<crate::alloc::MappedViewGuard>>,
}

/// The gate (or up) half of a fused `[E, 2I, K]` expert stack, in place: `qs` / `meta` of the weight are the whole
/// stack's storage (`[E * 2I, qs_per_row]`), this is the part of every expert it uses. The gathered kernels read it
/// through `qs3`, a strided `[E, I, qs_per_row]` view (an expert stride in rows, no copy); every other consumer
/// asks [`GgufWeight::planes`], which copies the rows into contiguous planes once (and keeps them).
#[derive(Clone)]
struct ExpertRows {
    /// Rows from one expert to the next in the stack (the stack's `2I`).
    stride: usize,
    /// The strided `[E, I, qs_per_row]` view the gathered kernels bind.
    qs3: Array,
    /// The rows as contiguous `[E * I, qs_per_row]` planes, made the first time something needs them.
    flat: Arc<OnceLock<Array>>,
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
    ///   `scales: [u8; 12]` (6-bit scale/min of 8 sub-blocks of 32, GGUF reference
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
    /// - `MXFP4` (17 bytes / 32): E8M0 `e`, `qs[16]` (Q4_0 order); `w = 2^(e-128) * kvalues_mxfp4[q]`.
    /// - `NVFP4` (36 bytes / 64): `d[4]` (UE4M3, one per 16 weights), `qs[32]` (E2M1 nibbles, element j and
    ///   j + 8 of a 16-weight group in the low and high nibble of byte j); `w = kvalues_mxfp4[q] * ue4m3(d)`
    ///   (times the tensor scale, [`from_blocks_scaled`](Self::from_blocks_scaled)).
    /// - `Q1_0` (18 bytes / 128: `d`, one sign bit per weight, `w = +-d`), `Q2_0` (18 bytes / 64: `d`,
    ///   2-bit `q`, `w = (q - 1) d`) and `PTQ1_0` (28 bytes / 128: `qs[24]`, `qh[2]` base-3 digits, `d`;
    ///   `w = (t - 1) d`, the TQ1_0 digit order in 16- then 8-byte stages).
    ///
    /// The exact bit layouts and op orders are pinned in docs/FP_CONTRACT.md.
    ///
    /// `raw.len()` must equal `N * K / QK * block_bytes`. No alignment is required. The bytes
    /// are copied (repacked) into new device-visible storage; `raw` may be dropped afterwards.
    pub fn from_blocks(raw: &[u8], format: GgufFormat, shape: &[usize], device: Device) -> Result<GgufWeight> {
        Self::from_blocks_inner(raw, format, shape, device, true, None)
    }

    /// As [`from_blocks`](Self::from_blocks) for an `NVFP4` tensor with its F32 tensor scale (the file's
    /// `<name>.scale`): `scales` holds one value for the whole tensor, one per row, or one per leading-axis
    /// slice (expert), and is multiplied into the block scales exactly (docs/QUANT_LAYOUT.md). Any other
    /// format, or a length that is none of those, is an error.
    pub fn from_blocks_scaled(raw: &[u8], format: GgufFormat, shape: &[usize], device: Device, scales: &[f32]) -> Result<GgufWeight> {
        Self::from_blocks_inner(raw, format, shape, device, true, Some(scales))
    }

    /// Single-threaded variant for callers already parallelizing across multiple tensors.
    pub(crate) fn from_blocks_serial(raw: &[u8], format: GgufFormat, shape: &[usize], device: Device) -> Result<GgufWeight> {
        Self::from_blocks_inner(raw, format, shape, device, false, None)
    }

    /// [`from_blocks_scaled`](Self::from_blocks_scaled), single-threaded.
    pub(crate) fn from_blocks_scaled_serial(raw: &[u8], format: GgufFormat, shape: &[usize], device: Device, scales: &[f32]) -> Result<GgufWeight> {
        Self::from_blocks_inner(raw, format, shape, device, false, Some(scales))
    }

    fn from_blocks_inner(raw: &[u8], format: GgufFormat, shape: &[usize], device: Device, parallel: bool, scales: Option<&[f32]>) -> Result<GgufWeight> {
        let (&k, lead) = shape.split_last().ok_or_else(|| invalid("GGUF weight: empty shape".into()))?;
        let n = lead.iter().try_fold(1usize, |a, &x| a.checked_mul(x)).ok_or_else(|| invalid(format!("GGUF weight: shape {shape:?} overflows")))?;
        let len = format.raw_len(n, k).map_err(invalid)?;
        if raw.len() != len {
            return Err(invalid(format!("{}: {} bytes for [{n}, {k}], expected {len}", format.name(), raw.len())));
        }
        if let Some(scales) = scales {
            if format != GgufFormat::NVFP4 {
                return Err(invalid(format!("{}: a tensor scale applies to NVFP4 only", format.name())));
            }
            if !(scales.len() == 1 || scales.len() == n || (shape.len() >= 3 && scales.len() == shape[0])) {
                return Err(invalid(format!("NVFP4: {} tensor scales for shape {shape:?}", scales.len())));
            }
        }
        let q_row = format.qs_per_row(k);
        let m_row = format.meta_per_row(k);
        let q_shape = [n, q_row];
        let m_shape = [n, m_row];
        let q_elems = validate_shape(&q_shape)?;
        let m_elems = if m_row == 0 { 0 } else { validate_shape(&m_shape)? };
        let m_dt = format.meta_dtype();
        crate::alloc::check_buffer_bytes(crate::alloc::bucket(q_elems.saturating_mul(4)))?;
        crate::alloc::check_buffer_bytes(crate::alloc::bucket(m_elems.saturating_mul(m_dt.size())))?;
        let mut qs_mem = HostMem::zeroed(q_elems * 4)?;
        let mut meta_mem = if m_row == 0 { None } else { Some(HostMem::zeroed(m_elems * m_dt.size())?) };
        repack_rows_into(format, raw, n, k, &mut qs_mem.as_mut_slice::<u32>()[..q_elems], meta_mem.as_mut(), m_elems, parallel)?;
        if let Some(scales) = scales {
            let mm = meta_mem.as_mut().ok_or_else(|| invalid("NVFP4: no meta plane".into()))?;
            reference::gguf::apply_nvfp4_scales(&mut mm.as_mut_slice::<u32>()[..m_elems], n, k, scales).map_err(invalid)?;
        }
        let qs = Array::from_storage(Arc::new(Storage::from_host_mem(qs_mem)?), Dtype::U32, &q_shape, 0, device)?;
        // an interleaved weight has no meta plane: its header words are in `qs`, and kernels bind the same array twice
        let meta = match meta_mem {
            Some(mm) => Array::from_storage(Arc::new(Storage::from_host_mem(mm)?), m_dt, &m_shape, 0, device)?,
            None => qs.clone(),
        };
        Ok(GgufWeight::new(format, shape.to_vec(), qs, meta))
    }

    /// A weight whose `qs` array views the tensor's file bytes in place ([`GgufFormat::verbatim`]: the stored
    /// words are the file's, so a mapped file serves as the weight without a copy). `qs` is `[N, qs_per_row(K)]`.
    pub(crate) fn from_file_words(format: GgufFormat, shape: Vec<usize>, qs: Array) -> GgufWeight {
        debug_assert!(format.verbatim());
        let bytes = qs.size() * 4;
        let mut w = GgufWeight::new(format, shape, qs.clone(), qs);
        w.ext = Some(Box::new(Ext { rows: None, _mapped: Some(Arc::new(crate::alloc::MappedViewGuard::new(bytes))) }));
        w
    }

    fn rows_view(&self) -> Option<&ExpertRows> {
        self.ext.as_ref().and_then(|e| e.rows.as_ref())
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
        self.shape[..self.shape.len().saturating_sub(1)].iter().product()
    }

    /// Row length K.
    pub fn cols(&self) -> usize {
        self.shape.last().copied().unwrap_or(0)
    }

    pub fn device(&self) -> Device {
        self.qs.device()
    }

    /// The aligned planes `(qs U32 [N, qs_per_row(K)], meta [N, meta_per_row(K)])`. For a planar format
    /// `qs` is `[N, K/per_word]` and meta is F16 `d` for Q8_0 and IQ4_NL (plus 16-bit metadata for MXFP4,
    /// IQ1_*, TQ*, Q1_0, Q2_0 and PTQ1_0), U32 words otherwise (layouts: `reference::gguf::repack`).
    ///
    /// An interleaved format ([`GgufFormat::interleaved`]: Q4_K, Q5_K, Q6_K and Q4_0) has one array per row:
    /// `qs` is `[N, qs_per_row(K)]` (for Q4_K / Q5_K / Q6_K, per super-block the 4 / 12 / 21 header words then
    /// the 32 quant words; e.g. Q5_K: the file's 16 header bytes, 8 words of fifth bits; Q6_K: `d`, 4 scale words,
    /// 16 words of high 2-bit pairs; for Q4_0, pair-interleaved 9 words per two 32-element blocks: word 0 holds
    /// both f16 `d`, then 4 quant words per block, or 5 words for an odd last block) and the returned `meta` is
    /// the same array again (no second copy; kernels bind it as both planes).
    /// Code that transforms the planes row-wise must transform it once and use [`Self::distinct_planes`] for lists.
    ///
    /// A [`GgufWeight::try_split_expert_rows`] view has no planes of its own: the first call copies its rows into
    /// contiguous `[E * N, qs_per_row]` planes (kept for later calls). Only the gathered MoE kernels, which read the
    /// stack with an expert stride, avoid that copy.
    ///
    /// # Panics
    /// On a split expert view: copying a multi-GB stack behind a plain accessor is never what a caller wants (the
    /// `Linear` and fusion code only meets 2-D weights); use [`GgufWeight::try_planes`] where the copy is intended.
    pub fn planes(&self) -> (&Array, &Array) {
        assert!(self.rows_view().is_none(), "GgufWeight::planes of a split expert view: use try_planes (it copies the rows)");
        (&self.qs, &self.meta)
    }

    /// [`GgufWeight::planes`], with the copy of a split expert view reported as an error instead of a panic.
    pub fn try_planes(&self) -> Result<(&Array, &Array)> {
        match self.rows_view() {
            None => Ok((&self.qs, &self.meta)),
            Some(v) => {
                if v.flat.get().is_none() {
                    let flat = v.qs3.try_contiguous().and_then(|a| a.try_reshape(&[self.rows(), v.qs3.shape()[2]]))?;
                    let _ = v.flat.set(flat); // a concurrent caller's copy is equal
                }
                match v.flat.get() {
                    Some(f) => Ok((f, f)),
                    None => Err(Error::Internal("GGUF expert view: flat planes missing".into())),
                }
            }
        }
    }

    /// Construct a weight from pre-validated row-stacked `(qs, meta)` planes (`Linear::fuse`). For an
    /// interleaved format `meta` is ignored: it is `qs` again.
    pub(crate) fn from_planes(format: GgufFormat, shape: Vec<usize>, qs: Array, meta: Array) -> GgufWeight {
        GgufWeight::new(format, shape, qs, meta)
    }

    /// The only constructor: an interleaved format's `meta` is always `qs` itself (same node, offset
    /// and storage), so the two bindings of a kernel can never diverge.
    fn new(format: GgufFormat, shape: Vec<usize>, qs: Array, meta: Array) -> GgufWeight {
        let meta = if format.interleaved() { qs.clone() } else { meta };
        GgufWeight { format, shape: shape.into_boxed_slice(), qs, meta, ext: None }
    }

    /// The `parts` consecutive row ranges (`sizes[i]` rows of every expert, in order) of a `[E, sum(sizes), K]`
    /// expert stack of an [`GgufFormat::interleaved`] format as weights `[E, sizes[i], K]` that view the stack's
    /// storage in place: a fused `gate_up` tensor (`sizes = [I, I]`) becomes the gate and the up weight without a
    /// copy. The gathered matmuls read them with an expert stride; any other use of their planes copies the rows once.
    pub fn try_split_expert_rows(&self, sizes: &[usize]) -> Result<Vec<GgufWeight>> {
        let &[e, n, _] = &*self.shape else {
            return Err(invalid(format!("GGUF split_expert_rows: weight {:?} is not [E, N, K]", self.shape)));
        };
        if !self.format.interleaved() || self.rows_view().is_some() || sizes.iter().sum::<usize>() != n || sizes.contains(&0) {
            return Err(invalid(format!("GGUF split_expert_rows {sizes:?} of {:?} ({:?}, view: {})", self.shape, self.format, self.rows_view().is_some())));
        }
        let q3 = self.qs.try_reshape(&[e, n, self.qs.shape()[1]])?;
        let mut first = 0;
        let mut parts = Vec::with_capacity(sizes.len());
        for &rows in sizes {
            let qs3 = q3.try_slice(1, first, first + rows)?;
            first += rows;
            let view = ExpertRows { stride: n, qs3, flat: Arc::new(OnceLock::new()) };
            parts.push(GgufWeight { format: self.format, shape: vec![e, rows, self.cols()].into_boxed_slice(), qs: self.qs.clone(), meta: self.meta.clone(), ext: Some(Box::new(Ext { rows: Some(view), _mapped: self.ext.as_ref().and_then(|e| e._mapped.clone()) })) });
        }
        Ok(parts)
    }

    /// Rows between consecutive experts in the stored planes of a 3-D expert weight: its own `N`, or the fused
    /// stack's for a [`GgufWeight::try_split_expert_rows`] view.
    pub(crate) fn expert_stride_rows(&self) -> usize {
        self.rows_view().map_or_else(|| self.shape.get(1).copied().unwrap_or(0), |v| v.stride)
    }

    /// The `(qs, meta)` of a 3-D expert weight as `[E, N, qs_per_row]` arrays for the gathered kernels (strided for a
    /// [`GgufWeight::try_split_expert_rows`] view: no copy).
    pub(crate) fn expert_planes(&self) -> Result<(Array, Array)> {
        let &[e, n, _] = &*self.shape else {
            return Err(invalid(format!("GGUF expert planes of a weight of shape {:?}", self.shape)));
        };
        if let Some(v) = self.rows_view() {
            return Ok((v.qs3.clone(), v.qs3.clone()));
        }
        let r3 = |a: &Array| a.try_contiguous()?.try_reshape(&[e, n, a.shape()[1]]);
        Ok((r3(&self.qs)?, r3(&self.meta)?))
    }

    /// The distinct arrays of the weight: `qs` and `meta`, or just `qs` when interleaved (for
    /// evaluation lists and byte accounting, which must not count the shared array twice).
    ///
    /// A split expert view lists its stack's storage, and the contiguous copy of its rows once something has made it
    /// (so byte accounting sees what the copy holds).
    pub fn distinct_planes(&self) -> Vec<&Array> {
        let mut v = if self.format.interleaved() { vec![&self.qs] } else { vec![&self.qs, &self.meta] };
        v.extend(self.rows_view().and_then(|x| x.flat.get()));
        v
    }

    /// The same weight with subsequent ops on `device` (no copy).
    pub fn on(&self, device: Device) -> GgufWeight {
        let mut w = GgufWeight::new(self.format, self.shape.to_vec(), self.qs.on(device), self.meta.on(device));
        w.ext = self.ext.as_ref().map(|e| {
            let rows = e.rows.as_ref().map(|v| ExpertRows { stride: v.stride, qs3: v.qs3.on(device), flat: Arc::new(OnceLock::new()) });
            Box::new(Ext { rows, _mapped: e._mapped.clone() })
        });
        w
    }

    /// Dequantise to `dtype` (f32, f16 or bf16) with the pinned formula; shape [`Self::shape`].
    pub fn try_dequantize(&self, dtype: Dtype) -> Result<Array> {
        if !dtype.is_float() {
            return Err(invalid(format!("GGUF dequantize to {dtype:?}")));
        }
        let (n, k) = (self.rows(), self.cols());
        let (qs, meta) = self.try_planes()?;
        let ins = vec![qs.try_contiguous()?, meta.try_contiguous()?];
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
        let meta_s = if self.format.interleaved() { qs.clone() } else { self.meta.try_slice(0, start, end)? };
        let meta = if (meta_s.offset() * meta_s.dtype().size()).is_multiple_of(4) {
            meta_s
        } else {
            Array::op(Prim::Copy, meta_s.dtype(), meta_s.shape().to_vec(), meta_s.device(), vec![meta_s])?
        };
        Ok(GgufWeight::new(self.format, vec![end - start, self.cols()], qs, meta))
    }

    /// Rows `indices` (U32, 1-D) of a 2-D weight, still quantised: the planes are row-wise,
    /// so this gathers whole rows of blocks (a bit copy). Shape [indices.len(), K].
    pub fn try_take_rows(&self, indices: &Array) -> Result<GgufWeight> {
        if self.shape.len() != 2 || indices.ndim() != 1 {
            return Err(invalid(format!("GGUF take_rows: weight {:?}, indices {:?}", self.shape, indices.shape())));
        }
        let qs = self.qs.try_take_rows(indices)?;
        let meta = if self.format.interleaved() { qs.clone() } else { self.meta.try_take_rows(indices)? };
        Ok(GgufWeight::new(self.format, vec![indices.size(), self.cols()], qs, meta))
    }
}

/// `(first, rest)` of an optional slice split at `at`.
fn split_opt<T>(s: Option<&mut [T]>, at: usize) -> (Option<&mut [T]>, Option<&mut [T]>) {
    match s {
        Some(s) => {
            let (a, b) = s.split_at_mut(at);
            (Some(a), Some(b))
        }
        None => (None, None),
    }
}

/// Parallel zero-copy repack of `n` GGUF rows directly into pre-allocated `HostMem` plane slices
/// (`qs_out` and, unless the format is interleaved, `meta_mem`), avoiding per-block and per-chunk
/// heap allocations and copies.
#[allow(clippy::too_many_arguments)]
fn repack_rows_into(
    format: GgufFormat,
    raw: &[u8],
    n: usize,
    k: usize,
    qs_out: &mut [u32],
    meta_mem: Option<&mut HostMem>,
    m_elems: usize,
    parallel: bool,
) -> Result<()> {
    const MIN_PARALLEL_BYTES: usize = 512 << 10;
    if n == 0 {
        return Ok(());
    }
    let (mut m32, mut m16): (Option<&mut [u32]>, Option<&mut [u16]>) = (None, None);
    if let Some(mm) = meta_mem {
        if format.meta_dtype() == Dtype::U32 {
            m32 = Some(&mut mm.as_mut_slice::<u32>()[..m_elems]);
        } else {
            m16 = Some(&mut mm.as_mut_slice::<u16>()[..m_elems]);
        }
    }
    if !parallel || n <= 1 || raw.len() <= MIN_PARALLEL_BYTES {
        return reference::gguf::repack_into_slices(format, raw, n, k, qs_out, m32, m16).map_err(invalid);
    }
    let row_bytes = raw.len() / n;
    let q_row = format.qs_per_row(k);
    let m_row = format.meta_per_row(k);
    let threads = std::thread::available_parallelism().map_or(1, |p| p.get()).clamp(1, 16);
    let rows_per_chunk = n.div_ceil(threads).max(1);
    std::thread::scope(|s| {
        let mut handles = Vec::new();
        let (mut rem_raw, mut rem_q) = (raw, qs_out);
        let mut left = n;
        while left > 0 {
            let c = rows_per_chunk.min(left);
            let (c_raw, rest_raw) = rem_raw.split_at(c * row_bytes);
            let (c_q, rest_q) = rem_q.split_at_mut(c * q_row);
            let (c_m32, rest_m32) = split_opt(m32, c * m_row);
            let (c_m16, rest_m16) = split_opt(m16, c * m_row);
            (rem_raw, rem_q, m32, m16) = (rest_raw, rest_q, rest_m32, rest_m16);
            left -= c;
            handles.push(s.spawn(move || reference::gguf::repack_into_slices(format, c_raw, c, k, c_q, c_m32, c_m16)));
        }
        let joined: Vec<_> = handles.into_iter().map(|h| h.join()).collect();
        for j in joined {
            j.map_err(|_| Error::Internal("GGUF repack worker thread panicked".into()))?.map_err(invalid)?;
        }
        Ok(())
    })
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
