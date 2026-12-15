//! Qwen4 N-gram hashed Per-Layer Embeddings (`per_layer_token_embd`, `docs/FP_CONTRACT_QWEN4.md` §4):
//! - [`PleConfig`]: N-gram hash and head-slice hyper-parameters (`qwen4exp.ple.*`).
//! - [`PleTable`]: lock-free hardware read-only memory-mapped (`PROT_READ`) table with 16-thread
//!   parallel gather and direct raw `Q8_0` block dequantisation (zero intermediate `repack`).
//! - [`PleLayer`]: signed-sqrt gated multi-stream injection + dilated causal depthwise convolution.

use super::grouped_rms_norm_with;
use crate::gguf::GgmlType;
use crate::linear::{conv_of_rows, sigmoid_f32, silu_f32};
use crate::nn::Linear;
use crate::{Array, BinaryOp, CompareOp, Device, Dtype, Error, GgufFormat, Result};
use kernels::metal::ReadOnlyMap;
use std::path::Path;

/// Minimum gathered N-gram rows (`B * T * n_heads`) to fan out across host worker threads.
const PAR_PLE_MIN_ROWS: usize = 16;
/// Upper bound on concurrent host worker threads for `PleTable::gather` (QD=16 NVMe sweet spot).
const PAR_PLE_MAX_THREADS: usize = 16;
/// Minimum table size (`64 MiB`) and chunk size (`32 MiB`) for background clean page-cache warmup.
const PLE_WARMUP_MIN_BYTES: usize = 64 << 20;
const PLE_WARMUP_CHUNK_BYTES: usize = 32 << 20;

/// N-gram hashed Per-Layer Embedding (PLE) hyper-parameters (`qwen4exp.ple.*`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PleConfig {
    pub layer: usize,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub head_dim: usize,
    pub conv_kernel: usize,
    pub eos_token_id: u32,
    pub layer_multipliers: Vec<u64>,
    pub head_offsets: Vec<u64>,
    pub head_vocab_sizes: Vec<u64>,
}

impl PleConfig {
    /// Total PLE hash heads per token: `(ngram_size - 1) * heads_per_ngram`.
    pub fn n_heads(&self) -> usize {
        self.ngram_size.saturating_sub(1).saturating_mul(self.heads_per_ngram)
    }

    /// Cached dilated-conv history rows: `(conv_kernel - 1) * ngram_size`.
    pub fn hist_rows(&self) -> usize {
        self.conv_kernel.saturating_sub(1).saturating_mul(self.ngram_size)
    }

    /// Validate PLE dimensions and head slices fail-closed before hashing or gathering.
    pub fn validate(&self, table_rows: usize) -> Result<usize> {
        if self.ngram_size < 2 || self.heads_per_ngram == 0 || self.head_dim == 0 || self.conv_kernel == 0 {
            return Err(Error::InvalidArgument(
                "PleConfig requires ngram_size >= 2 and positive heads_per_ngram, head_dim, conv_kernel".into(),
            ));
        }
        let nh = (self.ngram_size - 1)
            .checked_mul(self.heads_per_ngram)
            .ok_or_else(|| Error::Format("PleConfig n_heads overflow".into()))?;
        if self.layer_multipliers.len() < self.ngram_size
            || self.head_offsets.len() != nh
            || self.head_vocab_sizes.len() != nh
        {
            return Err(Error::Format(format!(
                "PleConfig slice lengths (mults={}, offsets={}, vocabs={}) do not match ngram_size={} / n_heads={nh}",
                self.layer_multipliers.len(),
                self.head_offsets.len(),
                self.head_vocab_sizes.len(),
                self.ngram_size
            )));
        }
        for h in 0..nh {
            let (off, vs) = (self.head_offsets[h], self.head_vocab_sizes[h]);
            let end = off.checked_add(vs).and_then(|e| usize::try_from(e).ok());
            if vs == 0 || end.is_none_or(|e| e > table_rows) {
                return Err(Error::Format(format!(
                    "PleConfig head {h} range ({off}, +{vs}) invalid or exceeds table rows {table_rows}"
                )));
            }
        }
        Ok(nh)
    }
}

enum PleBytes {
    Mapped(std::sync::Arc<ReadOnlyMap>),
    Owned(Box<[u8]>),
}

impl PleBytes {
    fn as_bytes(&self) -> &[u8] {
        match self {
            PleBytes::Mapped(m) => m.as_bytes(),
            PleBytes::Owned(b) => b,
        }
    }

    fn advise_willneed(&self, byte_offset: usize, byte_len: usize) {
        if let PleBytes::Mapped(m) = self {
            m.advise_willneed(byte_offset, byte_len);
        }
    }
}

enum PleBacking {
    HostMap {
        data: PleBytes,
        offset: usize,
        ty: GgmlType,
        scale: Option<f32>,
        warm_done: std::sync::Arc<std::sync::atomic::AtomicBool>,
    },
    Dense(Vec<f32>),
}

/// Memory-mapped (or in-memory test) `per_layer_token_embd` table, sliced per call on the host
/// so a 160M-row (~20 GiB) table never exceeds `Array`'s 32-bit word bound or pins a GPU buffer.
pub struct PleTable {
    backing: PleBacking,
    rows: usize,
    cols: usize,
}

#[inline]
fn decode_mapped_row(
    dst: &mut [f32],
    src: &[u8],
    cols: usize,
    ty: GgmlType,
    fmt: Option<GgufFormat>,
    scale: Option<f32>,
) -> Result<()> {
    match ty.dtype() {
        Some(Dtype::F32) => {
            for (o, &c) in dst.iter_mut().zip(src.as_chunks::<4>().0) {
                *o = f32::from_le_bytes(c);
            }
        }
        Some(Dtype::F16) => {
            for (o, &c) in dst.iter_mut().zip(src.as_chunks::<2>().0) {
                *o = reference::fp::f16_to_f32(u16::from_le_bytes(c));
            }
        }
        Some(Dtype::BF16) => {
            for (o, &c) in dst.iter_mut().zip(src.as_chunks::<2>().0) {
                *o = f32::from_bits(u32::from(u16::from_le_bytes(c)) << 16);
            }
        }
        _ => match fmt {
            Some(GgufFormat::Q8_0) => {
                // Direct raw 34-byte Q8_0 block decode: exact 0-ULP identity with
                // `reference::gguf::dequant_f32(GgufFormat::Q8_0)` (`mul(f16_to_f32(d), q as i8 as f32)`).
                for (blk, out32) in src.as_chunks::<34>().0.iter().zip(dst.as_chunks_mut::<32>().0) {
                    let d = reference::fp::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                    for j in 0..32 {
                        out32[j] = reference::ops::mul(d, (blk[2 + j] as i8) as f32);
                    }
                }
            }
            Some(f) => {
                let planes = reference::gguf::repack(f, src, 1, cols).map_err(Error::Format)?;
                for (c, o) in dst.iter_mut().enumerate() {
                    *o = reference::gguf::dequant_f32(f, &planes, cols, 0, c);
                }
            }
            None => return Err(Error::Unsupported(format!("PLE type {}", ty.name()))),
        },
    }
    if let Some(sc) = scale {
        for v in dst.iter_mut() {
            *v = reference::ops::mul(*v, sc);
        }
    }
    Ok(())
}

impl PleTable {
    /// Open a demand-paged read-only host mapping of `path` pointing at `per_layer_token_embd.weight`.
    pub fn from_mapped_file(
        path: &Path,
        offset: usize,
        rows: usize,
        cols: usize,
        ty: GgmlType,
        scale: Option<f32>,
    ) -> Result<PleTable> {
        let bs = ty.block_size();
        if rows == 0 || cols == 0 || bs == 0 || !cols.is_multiple_of(bs) {
            return Err(Error::Format(format!(
                "per_layer_token_embd dimensions [{rows}, {cols}] invalid for {} (block size {bs})",
                ty.name()
            )));
        }
        if ty.dtype().is_none() && GgufFormat::from_ggml_type(ty.id()).is_none() {
            return Err(Error::Unsupported(format!("GGUF per_layer_token_embd type {}", ty.name())));
        }
        let io = |e: std::io::Error| Error::Io(format!("{}: {e}", path.display()));
        let file = std::fs::File::open(path).map_err(io)?;
        let data = match ReadOnlyMap::map_file(&file) {
            Ok(m) => PleBytes::Mapped(std::sync::Arc::new(m)),
            Err(Error::InvalidArgument(m)) => return Err(Error::Format(format!("{}: {m}", path.display()))),
            Err(Error::Unsupported(_)) => PleBytes::Owned(std::fs::read(path).map_err(io)?.into_boxed_slice()),
            Err(e) => return Err(e),
        };
        let file_len = data.as_bytes().len();
        let rb = (cols / bs)
            .checked_mul(ty.type_size())
            .ok_or_else(|| Error::Format("per_layer_token_embd row_bytes overflow".into()))?;
        let table_bytes = rows
            .checked_mul(rb)
            .ok_or_else(|| Error::Format("per_layer_token_embd byte range overflow".into()))?;
        let end = offset
            .checked_add(table_bytes)
            .ok_or_else(|| Error::Format("per_layer_token_embd byte range overflow".into()))?;
        if end > file_len {
            return Err(Error::Format(format!(
                "{}: per_layer_token_embd ends at {end} past file size {file_len}",
                path.display()
            )));
        }
        let is_owned = matches!(data, PleBytes::Owned(_));
        let warm_done = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(is_owned));
        // When system RAM comfortably holds the model + clean read-only PLE shard (`RAM >= 3x`
        // PLE bytes, e.g. 64-192 GiB Macs for a 21.76 GiB shard), stream the shard sequentially
        // into clean evictable OS page-cache pages in the background so decode never stalls on
        // random 16-KB NVMe page faults. Holds only `Weak<ReadOnlyMap>` so dropping `PleTable`
        // stops warmup and unmaps immediately.
        if let PleBytes::Mapped(ref map_arc) = data
            && table_bytes >= PLE_WARMUP_MIN_BYTES
            && kernels::metal::sys::physical_memory()
                .is_some_and(|ram| ram >= (table_bytes as u64).saturating_mul(3))
        {
            let weak = std::sync::Arc::downgrade(map_arc);
            let done_bg = std::sync::Arc::clone(&warm_done);
            let _ = std::thread::Builder::new()
                .name("rustmlx-ple-warm".into())
                .spawn(move || {
                    let mut pos = offset;
                    while pos < end {
                        let Some(map) = weak.upgrade() else {
                            return;
                        };
                        let chunk = (end - pos).min(PLE_WARMUP_CHUNK_BYTES);
                        map.advise_willneed(pos, chunk);
                        let slice = &map.as_bytes()[pos..pos + chunk];
                        let mut acc = 0u8;
                        let mut p = 0usize;
                        while p < slice.len() {
                            acc ^= slice[p];
                            p += kernels::metal::PAGE_SIZE;
                        }
                        std::hint::black_box(acc);
                        pos += chunk;
                    }
                    done_bg.store(true, std::sync::atomic::Ordering::Release);
                });
        }
        Ok(PleTable {
            backing: PleBacking::HostMap { data, offset, ty, scale, warm_done },
            rows,
            cols,
        })
    }

    /// Construct a host `f32` table `[rows, cols]` (for unit and synthetic parity tests).
    pub fn from_f32(data: Vec<f32>, rows: usize, cols: usize) -> Result<PleTable> {
        if rows.checked_mul(cols) != Some(data.len()) {
            return Err(Error::InvalidArgument(format!(
                "PleTable::from_f32: {} values != {rows}x{cols}",
                data.len()
            )));
        }
        Ok(PleTable { backing: PleBacking::Dense(data), rows, cols })
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Hash N-grams and gather/dequantise `[B, T, H_ple * D_ple]` in `dt` on `dev`
    /// (`docs/FP_CONTRACT_QWEN4.md` §4.1–4.2).
    pub fn gather(
        &self,
        prev: &[u32],
        tokens: &[u32],
        b: usize,
        cfg: &PleConfig,
        dt: Dtype,
        dev: Device,
    ) -> Result<Array> {
        if b == 0 || tokens.is_empty() || !tokens.len().is_multiple_of(b) {
            return Err(Error::InvalidArgument(format!(
                "PleTable::gather: tokens len {} must be positive and divisible by batch {b}",
                tokens.len()
            )));
        }
        if cfg.head_dim != self.cols {
            return Err(Error::Format(format!("PLE head_dim {} != table cols {}", cfg.head_dim, self.cols)));
        }
        cfg.validate(self.rows)?;
        let t = tokens.len() / b;
        let row_ids = reference::qwen4::ple_ngram_rows(
            prev,
            tokens,
            b,
            cfg.ngram_size,
            cfg.heads_per_ngram,
            cfg.eos_token_id,
            &cfg.layer_multipliers,
            &cfg.head_offsets,
            &cfg.head_vocab_sizes,
        );
        if let Some(&bad) = row_ids.iter().find(|&&r| r >= self.rows) {
            return Err(Error::Format(format!("PLE N-gram row {bad} >= table rows {}", self.rows)));
        }
        let total = row_ids.len();
        let cols = self.cols;
        let n_elems = total
            .checked_mul(cols)
            .ok_or_else(|| Error::InvalidArgument("PLE gather size overflow".into()))?;
        let mut vals = vec![0.0f32; n_elems];
        match &self.backing {
            PleBacking::Dense(data) => {
                for (ri, &r) in row_ids.iter().enumerate() {
                    vals[ri * cols..(ri + 1) * cols].copy_from_slice(&data[r * cols..(r + 1) * cols]);
                }
            }
            PleBacking::HostMap { data, offset, ty, scale, warm_done } => {
                let bytes = data.as_bytes();
                let rb = (cols / ty.block_size()) * ty.type_size();
                let fmt = if ty.dtype().is_none() {
                    Some(
                        GgufFormat::from_ggml_type(ty.id())
                            .ok_or_else(|| Error::Unsupported(format!("PLE type {}", ty.name())))?,
                    )
                } else {
                    None
                };
                let (off, ty_v, sc_v) = (*offset, *ty, *scale);
                // Issue asynchronous `MADV_WILLNEED` across all N-gram row pages up front while
                // cold; skip the syscall loop once `"rustmlx-ple-warm"` has faulted the shard.
                if !warm_done.load(std::sync::atomic::Ordering::Relaxed) {
                    for &r in &row_ids {
                        data.advise_willneed(off + r * rb, rb);
                    }
                }
                let threads = if total >= PAR_PLE_MIN_ROWS {
                    std::thread::available_parallelism()
                        .map_or(4, |p| p.get().clamp(1, PAR_PLE_MAX_THREADS))
                        .min(total)
                } else {
                    1
                };
                if threads <= 1 {
                    for (ri, &r) in row_ids.iter().enumerate() {
                        let s = &bytes[off + r * rb..off + (r + 1) * rb];
                        decode_mapped_row(&mut vals[ri * cols..(ri + 1) * cols], s, cols, ty_v, fmt, sc_v)?;
                    }
                } else {
                    let rows_per_chunk = total.div_ceil(threads).max(1);
                    std::thread::scope(|scope| -> Result<()> {
                        let mut handles = Vec::with_capacity(threads);
                        for (ci, out_chunk) in vals.chunks_mut(rows_per_chunk * cols).enumerate() {
                            let lo = ci * rows_per_chunk;
                            let ids = &row_ids[lo..(lo + rows_per_chunk).min(total)];
                            handles.push(scope.spawn(move || -> Result<()> {
                                for (local_i, &r) in ids.iter().enumerate() {
                                    let s = &bytes[off + r * rb..off + (r + 1) * rb];
                                    decode_mapped_row(
                                        &mut out_chunk[local_i * cols..(local_i + 1) * cols],
                                        s,
                                        cols,
                                        ty_v,
                                        fmt,
                                        sc_v,
                                    )?;
                                }
                                Ok(())
                            }));
                        }
                        let joined: Vec<_> = handles.into_iter().map(|h| h.join()).collect();
                        for j in joined {
                            j.map_err(|_| Error::Internal("PLE gather worker thread panicked".into()))??;
                        }
                        Ok(())
                    })?;
                }
            }
        }
        let shape = [b, t, cfg.n_heads() * cols];
        match dt {
            Dtype::F32 => Array::from_slice(&vals, &shape, dev),
            Dtype::F16 | Dtype::BF16 => {
                let rdt = if dt == Dtype::F16 {
                    reference::dtype::Dtype::F16
                } else {
                    reference::dtype::Dtype::BF16
                };
                let bits: Vec<u16> = vals.into_iter().map(|v| rdt.store(v) as u16).collect();
                Array::from_bits16(&bits, &shape, dt, dev)
            }
            _ => Err(Error::InvalidArgument(format!("PLE gather requires float dtype, got {dt:?}"))),
        }
    }
}

/// Per-layer PLE injection block on the designated recurrent layer (`docs/FP_CONTRACT_QWEN4.md` §4.3).
pub struct PleLayer {
    pub key: Linear,
    pub value: Linear,
    pub norm_key: Array,
    pub norm_query: Array,
    pub norm_conv: Array,
    pub conv_taps: Vec<Array>,
    pub ngram_size: usize,
    pub conv_kernel: usize,
    pub eps: f32,
}

impl PleLayer {
    /// Inject `ple_emb` (`[B, T, H_ple * D_ple]`) into `res_hc` (`[B, T, H_c, D]`), returning
    /// `(res_hc', next_conv_hist)`.
    pub fn forward(&self, res_hc: &Array, ple_emb: &Array, prev_conv: Option<&Array>) -> Result<(Array, Array)> {
        self.forward_with(res_hc, ple_emb, prev_conv, crate::MatmulImpl::Exact)
    }

    pub fn forward_with(
        &self,
        res_hc: &Array,
        ple_emb: &Array,
        prev_conv: Option<&Array>,
        mm: crate::MatmulImpl,
    ) -> Result<(Array, Array)> {
        self.forward_with_spec(res_hc, ple_emb, prev_conv, mm, false, None)
            .map(|(r, h, _)| (r, h))
    }

    pub(crate) fn forward_with_spec(
        &self,
        res_hc: &Array,
        ple_emb: &Array,
        prev_conv: Option<&Array>,
        mm: crate::MatmulImpl,
        capture_steps: bool,
        unit_d: Option<&Array>,
    ) -> Result<(Array, Array, Vec<Array>)> {
        let &[b, t, hc, d] = res_hc.shape() else {
            return Err(Error::InvalidArgument(format!(
                "PleLayer expects [B, T, Hc, D], got {:?}",
                res_hc.shape()
            )));
        };
        let (dt, dev) = (res_hc.dtype(), res_hc.device());
        let hc_dim = hc * d;
        let key = grouped_rms_norm_with(
            &self.key.forward_with(ple_emb, mm)?.try_reshape(&[b, t, hc, d])?,
            &self.norm_key,
            self.eps,
            unit_d,
        )?;
        let val = self.value.forward_with(ple_emb, mm)?;
        let query = grouped_rms_norm_with(res_hc, &self.norm_query, self.eps, unit_d)?;
        let scale = Array::scalar(reference::ops::rsqrt(d as f32), dev)?.try_astype(dt)?;
        let s = key
            .try_binary(&query, BinaryOp::Mul)?
            .try_sum_axes(&[-1], true)?
            .try_binary(&scale, BinaryOp::Mul)?;
        let zero = Array::scalar(0.0, dev)?.try_astype(dt)?;
        let one = Array::scalar(1.0, dev)?.try_astype(dt)?;
        let neg_one = Array::scalar(-1.0, dev)?.try_astype(dt)?;
        let floor = Array::scalar(1e-6, dev)?.try_astype(dt)?;
        let mag = s.try_abs()?.try_binary(&floor, BinaryOp::Maximum)?.try_sqrt()?;
        let neg_or_zero = Array::try_where(&s.try_compare(&zero, CompareOp::Lt)?, &neg_one, &zero)?;
        let sgn = Array::try_where(&s.try_compare(&zero, CompareOp::Gt)?, &one, &neg_or_zero)?;
        let gate = sigmoid_f32(&sgn.try_binary(&mag, BinaryOp::Mul)?.try_astype(Dtype::F32)?)?.try_astype(dt)?;
        let gated = val.try_reshape(&[b, t, 1, d])?.try_binary(&gate, BinaryOp::Mul)?;
        let normed = grouped_rms_norm_with(&gated, &self.norm_conv, self.eps, unit_d)?.try_reshape(&[b, t, hc_dim])?;

        let hist = self.conv_kernel.saturating_sub(1) * self.ngram_size;
        let padded = if hist == 0 {
            normed.clone()
        } else {
            let zero_h;
            let h0 = match prev_conv {
                Some(p) => p,
                None => {
                    zero_h = Array::scalar(0.0, dev)?
                        .try_astype(dt)?
                        .try_broadcast_to(&[b, hist, hc_dim])?
                        .try_contiguous()?;
                    &zero_h
                }
            };
            Array::try_concatenate(&[h0, &normed], 1)?
        };
        let rows: Vec<Array> = (0..self.conv_kernel)
            .map(|k| padded.try_slice(1, k * self.ngram_size, k * self.ngram_size + t))
            .collect::<Result<_>>()?;
        let conv_raw = conv_of_rows(&rows, &self.conv_taps, dt)?;
        let conv_out = silu_f32(&conv_raw.try_astype(Dtype::F32)?)?
            .try_astype(dt)?
            .try_reshape(&[b, t, hc, d])?;
        let next_hist = if hist == 0 {
            Array::scalar(0.0, dev)?.try_astype(dt)?.try_broadcast_to(&[b, 0, hc_dim])?
        } else {
            padded.try_slice(1, t, t + hist)?.try_copy()?
        };
        let mut step_hists = Vec::new();
        if capture_steps && t > 1 {
            step_hists.reserve(t - 1);
            for p in 1..t {
                let sh = if hist == 0 {
                    next_hist.clone()
                } else {
                    padded.try_slice(1, p, p + hist)?.try_copy()?
                };
                step_hists.push(sh);
            }
        }
        let delta = gated.try_binary(&conv_out, BinaryOp::Add)?;
        Ok((res_hc.try_binary(&delta, BinaryOp::Add)?, next_hist, step_hists))
    }
}
