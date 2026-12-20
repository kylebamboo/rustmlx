//! Native Multi-head Latent Attention (MLA) op (`Prim::MlaAttention`) over a compressed
//! single-head latent KV cache (`H_kv = 1`, `K_lat: [B, 1, T_kv, D_k]`, `V = K_lat[..., :D_v]`).
//!
//! Tier T2 exact (`0-ULP` GPU == CPU) twin of `crates/reference/src/mla.rs` and
//! `crates/kernels/src/msl/mla_attention.metal`.

use crate::alloc::Storage;
use crate::array::{Array, Prim};
use crate::{Dtype, Error, Result};
use kernels::metal::MTLSize;
use kernels::{MlaAttnParams, THREADGROUP};
use std::sync::Arc;

mod decode_mm;

/// Maximum score scratch buffer per chunk (32 MiB) so long-context prefill stays bounded.
const MLA_SCRATCH_CAP_BYTES: usize = 32 << 20;
/// Decode split-K: fewest keys per split, split-count ceiling, and threadgroups to aim for.
const MLA_MIN_KEYS_PER_SPLIT: usize = 64;
const MLA_MAX_SPLITS: usize = 128;
const MLA_TARGET_TGS: usize = 1024;

impl Array {
    /// Tier T2 exact Multi-head Latent Attention over a single-head compressed latent KV cache.
    ///
    /// - `self` (`q`): `[B, H, T_q, D_k]` in `F32`/`F16`/`BF16`, `1 <= D_k <= 640`.
    /// - `kv_lat`: `[B, 1, T_kv, D_k]` in `F32`/`F16`/`BF16` (matching `q.dtype()`, or `F16`/`BF16`
    ///   when `q.dtype() == F32`), where `kv_lat[..., :dv]` is the compressed value latent `C_kv`.
    /// - Returns `[B, H, T_q, dv]` in `q.dtype()`.
    pub fn try_mla_attention(
        &self,
        kv_lat: &Array,
        dv: usize,
        scale: f32,
        offset: usize,
        causal: bool,
    ) -> Result<Array> {
        self.build_mla_attention(kv_lat, dv, scale, offset, causal, false)
    }

    /// Tier T1 fast Split-K register-resident MLA (`ExecMode::Fast`, GPU only; falls back to T2 on CPU).
    pub fn try_fast_mla_attention(
        &self,
        kv_lat: &Array,
        dv: usize,
        scale: f32,
        offset: usize,
        causal: bool,
    ) -> Result<Array> {
        let fast = self.device() == crate::Device::Gpu && dv <= 512;
        self.build_mla_attention(kv_lat, dv, scale, offset, causal, fast)
    }

    fn build_mla_attention(
        &self,
        kv_lat: &Array,
        dv: usize,
        scale: f32,
        offset: usize,
        causal: bool,
        fast: bool,
    ) -> Result<Array> {
        if self.device() != kv_lat.device() {
            return Err(Error::InvalidArgument(format!(
                "mla_attention: device mismatch ({:?} vs {:?})",
                self.device(),
                kv_lat.device()
            )));
        }
        let q_dt = self.dtype();
        let kv_dt = kv_lat.dtype();
        if !matches!(q_dt, Dtype::F32 | Dtype::F16 | Dtype::BF16) {
            return Err(Error::Unsupported(format!("mla_attention: unsupported Q dtype {q_dt:?}")));
        }
        if !(kv_dt == q_dt || (q_dt == Dtype::F32 && matches!(kv_dt, Dtype::F16 | Dtype::BF16))) {
            return Err(Error::Unsupported(format!(
                "mla_attention: unsupported (Q={q_dt:?}, KV={kv_dt:?}) dtype pair"
            )));
        }
        let &[b, h, tq, dk] = self.shape() else {
            return Err(Error::InvalidArgument(format!(
                "mla_attention: Q must be 4-D [B, H, Tq, Dk], got {:?}",
                self.shape()
            )));
        };
        let &[b_kv, h_kv, tk, dk_kv] = kv_lat.shape() else {
            return Err(Error::InvalidArgument(format!(
                "mla_attention: kv_lat must be 4-D [B, 1, Tk, Dk], got {:?}",
                kv_lat.shape()
            )));
        };
        if b_kv != b || h_kv != 1 || dk_kv != dk {
            return Err(Error::InvalidArgument(format!(
                "mla_attention: kv_lat {:?} incompatible with Q {:?}",
                kv_lat.shape(),
                self.shape()
            )));
        }
        if dk == 0 || dk > reference::mla::MLA_MAX_DK || dv == 0 || dv > dk {
            return Err(Error::InvalidArgument(format!(
                "mla_attention: require 1 <= dv ({dv}) <= dk ({dk}) <= {}",
                reference::mla::MLA_MAX_DK
            )));
        }
        if tq == 0 || tk == 0 || b == 0 || h == 0 {
            return Err(Error::InvalidArgument("mla_attention: empty dimension".into()));
        }
        let q = self.try_contiguous()?;
        let kv = kv_lat.try_contiguous()?;
        let scale_r = q_dt.load(q_dt.store(scale));
        let dv32 = u32::try_from(dv).map_err(|_| Error::Unsupported("mla_attention dv overflow".into()))?;
        let off32 = u32::try_from(offset).map_err(|_| Error::Unsupported("mla_attention offset overflow".into()))?;
        let prim = if fast {
            Prim::FastMlaAttention { dv: dv32, scale_bits: scale_r.to_bits(), offset: off32, causal }
        } else {
            Prim::MlaAttention { dv: dv32, scale_bits: scale_r.to_bits(), offset: off32, causal }
        };
        Array::op(prim, q_dt, vec![b, h, tq, dv], q.device(), vec![q, kv])
    }
}

fn dt_tag(dt: Dtype) -> Result<&'static str> {
    match dt {
        Dtype::F32 => Ok("f32"),
        Dtype::F16 => Ok("f16"),
        Dtype::BF16 => Ok("bf16"),
        _ => Err(Error::Unsupported(format!("mla_attention: unsupported dtype {dt:?}"))),
    }
}

fn pair_tag(q_dt: Dtype, kv_dt: Dtype) -> Result<&'static str> {
    match (q_dt, kv_dt) {
        (Dtype::F32, Dtype::F32) => Ok("f32"),
        (Dtype::F16, Dtype::F16) => Ok("f16"),
        (Dtype::BF16, Dtype::BF16) => Ok("bf16"),
        (Dtype::F32, Dtype::F16) => Ok("f32_f16"),
        (Dtype::F32, Dtype::BF16) => Ok("f32_bf16"),
        _ => Err(Error::Unsupported(format!(
            "mla_attention: unsupported (Q={q_dt:?}, KV={kv_dt:?}) dtype pair"
        ))),
    }
}

/// GPU Metal encoder for [`Prim::MlaAttention`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_mla_gpu(
    (ctx, enc): (&kernels::Context, &crate::eval::NodeEncoder),
    (dv, scale_bits, offset, causal): (u32, u32, u32, bool),
    _node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
    scratch: &mut Vec<Arc<Storage>>,
) -> Result<usize> {
    let &[b, h, tq, dk] = inputs[0].shape() else {
        return Err(Error::Internal("MlaAttention Q is not 4-D".into()));
    };
    let &[_, _, tk, _] = inputs[1].shape() else {
        return Err(Error::Internal("MlaAttention kv_lat is not 4-D".into()));
    };
    let q_dt = inputs[0].dtype();
    let kv_dt = inputs[1].dtype();
    let ptag = pair_tag(q_dt, kv_dt)?;
    let qtag = dt_tag(q_dt)?;

    let scores_pso = ctx.pipeline(&format!("mla_scores_{ptag}"))?;
    let sm_pso = ctx.pipeline(&format!("mla_softmax_{qtag}"))?;
    let pv_pso = ctx.pipeline(&format!("mla_pv_{ptag}"))?;

    let row_bytes = b
        .checked_mul(h)
        .and_then(|v| v.checked_mul(tk))
        .and_then(|v| v.checked_mul(q_dt.size()))
        .ok_or_else(|| Error::Unsupported("MlaAttention scratch size overflow".into()))?;
    let q_chunk = (MLA_SCRATCH_CAP_BYTES / row_bytes.max(1)).clamp(1, tq);
    let scratch_bytes = q_chunk
        .checked_mul(row_bytes)
        .ok_or_else(|| Error::Unsupported("MlaAttention scratch alloc overflow".into()))?;
    let s_buf = Arc::new(Storage::alloc(scratch_bytes)?);
    let s_mtl = s_buf.buffer();
    let q_mtl = ins[0].buffer();
    let kv_mtl = ins[1].buffer();
    let o_mtl = out.buffer();

    let q_off_b = inputs[0].offset() * q_dt.size();
    let kv_off_b = inputs[1].offset() * kv_dt.size();
    let kv_bs = u32::try_from(tk * dk)
        .map_err(|_| Error::Unsupported("MlaAttention kv_bs overflow".into()))?;

    let b32 = u32::try_from(b).map_err(|_| Error::Unsupported("MlaAttention b overflow".into()))?;
    let h32 = u32::try_from(h).map_err(|_| Error::Unsupported("MlaAttention h overflow".into()))?;
    let tq32 = u32::try_from(tq).map_err(|_| Error::Unsupported("MlaAttention tq overflow".into()))?;
    let tk32 = u32::try_from(tk).map_err(|_| Error::Unsupported("MlaAttention tk overflow".into()))?;
    let dk32 = u32::try_from(dk).map_err(|_| Error::Unsupported("MlaAttention dk overflow".into()))?;
    let tg = MTLSize::new(THREADGROUP, 1, 1);
    let mut dispatches = 0usize;
    let mut i0 = 0usize;
    while i0 < tq {
        let qc = (tq - i0).min(q_chunk);
        let params = MlaAttnParams {
            b: b32,
            h: h32,
            tq: tq32,
            tk: tk32,
            dk: dk32,
            dv,
            offset,
            causal: u32::from(causal),
            q_i0: i0 as u32,
            q_c: qc as u32,
            kv_bs,
            scale_bits,
        };
        let pbytes = params.to_bytes();
        let n_rows = b * h * qc;

        // Stage 1: scores
        enc.set_pipeline(&scores_pso);
        enc.set_buffer(0, q_mtl, q_off_b);
        enc.set_buffer(1, kv_mtl, kv_off_b);
        enc.set_buffer(2, s_mtl, 0);
        enc.set_bytes(3, &pbytes);
        enc.dispatch_threadgroups(MTLSize::new(tk.div_ceil(THREADGROUP), n_rows, 1), tg);

        // Stage 2: exact 256-lane softmax
        enc.set_pipeline(&sm_pso);
        enc.set_buffer(0, s_mtl, 0);
        enc.set_bytes(1, &pbytes);
        enc.dispatch_threadgroups(MTLSize::new(n_rows, 1, 1), tg);

        // Stage 3: P @ C_kv
        enc.set_pipeline(&pv_pso);
        enc.set_buffer(0, s_mtl, 0);
        enc.set_buffer(1, kv_mtl, kv_off_b);
        enc.set_buffer(2, o_mtl, 0);
        enc.set_bytes(3, &pbytes);
        enc.dispatch_threadgroups(MTLSize::new((dv as usize).div_ceil(THREADGROUP), n_rows, 1), tg);

        dispatches += 3;
        i0 += qc;
    }
    scratch.push(s_buf);
    Ok(dispatches)
}

/// GPU Metal encoder for [`Prim::FastMlaAttention`] (2-dispatch Split-K register-resident MLA).
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_fast_mla_gpu(
    (ctx, enc): (&kernels::Context, &crate::eval::NodeEncoder),
    (dv, scale_bits, offset, causal): (u32, u32, u32, bool),
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
    scratch: &mut Vec<Arc<Storage>>,
) -> Result<usize> {
    if dv > 512 {
        return encode_mla_gpu((ctx, enc), (dv, scale_bits, offset, causal), node, inputs, ins, out, scratch);
    }
    let &[b, h, tq, dk] = inputs[0].shape() else {
        return Err(Error::Internal("FastMlaAttention Q is not 4-D".into()));
    };
    let &[_, _, tk, _] = inputs[1].shape() else {
        return Err(Error::Internal("FastMlaAttention kv_lat is not 4-D".into()));
    };
    let q_dt = inputs[0].dtype();
    let kv_dt = inputs[1].dtype();
    let ptag = pair_tag(q_dt, kv_dt)?;
    let qtag = dt_tag(q_dt)?;

    let kv_bs = (tk * dk) as u64;
    let base_q_off = inputs[0].offset() as u64;
    let base_kv_off = inputs[1].offset() as u64;
    let tq32 = u32::try_from(tq).map_err(|_| Error::Unsupported("FastMlaAttention tq overflow".into()))?;
    let tk32 = u32::try_from(tk).map_err(|_| Error::Unsupported("FastMlaAttention tk overflow".into()))?;
    let dk32 = u32::try_from(dk).map_err(|_| Error::Unsupported("FastMlaAttention dk overflow".into()))?;

    // Q-tiled `simdgroup_matrix` FlashMLA prefill (`tq >= T1_FLASH_MIN_TQ`, `dk <= 576`): zero P_scores DRAM scratch.
    if crate::eval::params::use_t1_mla_prefill(tq, dk) && ctx.caps.simdgroup_f16_f32 {
        let b32 = u32::try_from(b).map_err(|_| Error::Unsupported("FastMlaAttention b overflow".into()))?;
        let h32 = u32::try_from(h).map_err(|_| Error::Unsupported("FastMlaAttention h overflow".into()))?;
        let mut pb = [0u8; 64];
        pb[0..4].copy_from_slice(&b32.to_ne_bytes());
        pb[4..8].copy_from_slice(&h32.to_ne_bytes());
        pb[8..12].copy_from_slice(&tq32.to_ne_bytes());
        pb[12..16].copy_from_slice(&tk32.to_ne_bytes());
        pb[16..20].copy_from_slice(&dk32.to_ne_bytes());
        pb[20..24].copy_from_slice(&dv.to_ne_bytes());
        pb[24..28].copy_from_slice(&offset.to_ne_bytes());
        pb[28..32].copy_from_slice(&u32::from(causal).to_ne_bytes());
        pb[32..36].copy_from_slice(&1u32.to_ne_bytes());
        pb[36..40].copy_from_slice(&scale_bits.to_ne_bytes());
        pb[40..48].copy_from_slice(&kv_bs.to_ne_bytes());
        pb[48..56].copy_from_slice(&base_q_off.to_ne_bytes());
        pb[56..64].copy_from_slice(&base_kv_off.to_ne_bytes());
        let pso = ctx.pipeline(&format!("t1_attn_mla_prefill_{ptag}"))?;
        enc.set_pipeline(&pso);
        enc.set_buffer(0, ins[0].buffer(), 0);
        enc.set_buffer(1, ins[1].buffer(), 0);
        enc.set_buffer(2, out.buffer(), 0);
        enc.set_bytes(3, &pb);
        enc.dispatch_threadgroups(MTLSize::new(tq.div_ceil(16), h, b), MTLSize::x(128));
        return Ok(1);
    }

    // `simdgroup_matrix` decode (heads as the M dimension): one threadgroup per 8 heads and key split.
    let shape = decode_mm::Shape { b, h, tk, dk, dv: dv as usize };
    let words = decode_mm::Words { tq: tq32, tk: tk32, dk: dk32, dv, offset, causal, scale_bits, q_off: base_q_off, kv_off: base_kv_off };
    if let Some(n) = decode_mm::encode((ctx, enc), (shape, words), (q_dt, kv_dt), (ptag, qtag), (ins, out, scratch))? {
        return Ok(n);
    }

    let rows = b
        .checked_mul(h)
        .and_then(|v| v.checked_mul(tq))
        .ok_or_else(|| Error::Unsupported("FastMlaAttention row count overflow".into()))?;
    let splits = (tk / MLA_MIN_KEYS_PER_SPLIT).clamp(1, MLA_TARGET_TGS.div_ceil(rows.max(1)).clamp(1, MLA_MAX_SPLITS));
    let part_stride = (dv as usize) + 2;
    let bytes_per_row = splits
        .checked_mul(part_stride)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| Error::Unsupported("FastMlaAttention scratch size overflow".into()))?;
    let total_bytes = rows.saturating_mul(bytes_per_row);
    let q_elem_bytes = q_dt.size();

    let sp_pso = ctx.pipeline(&format!("t1_attn_mla_splitk_{ptag}"))?;
    let red_pso = ctx.pipeline(&format!("t1_attn_mla_reduce_{qtag}"))?;

    let run_chunk = |partials: &Storage,
                         cb: usize,
                         ch: usize,
                         q_off: u64,
                         kv_off: u64,
                         o_byte_off: usize|
     -> Result<()> {
        let cb32 = u32::try_from(cb).map_err(|_| Error::Unsupported("FastMlaAttention b overflow".into()))?;
        let ch32 = u32::try_from(ch).map_err(|_| Error::Unsupported("FastMlaAttention h overflow".into()))?;
        let chunk_rows = cb * ch * tq;
        let mut pb = [0u8; 64];
        pb[0..4].copy_from_slice(&cb32.to_ne_bytes());
        pb[4..8].copy_from_slice(&ch32.to_ne_bytes());
        pb[8..12].copy_from_slice(&tq32.to_ne_bytes());
        pb[12..16].copy_from_slice(&tk32.to_ne_bytes());
        pb[16..20].copy_from_slice(&dk32.to_ne_bytes());
        pb[20..24].copy_from_slice(&dv.to_ne_bytes());
        pb[24..28].copy_from_slice(&offset.to_ne_bytes());
        pb[28..32].copy_from_slice(&u32::from(causal).to_ne_bytes());
        pb[32..36].copy_from_slice(&(splits as u32).to_ne_bytes());
        pb[36..40].copy_from_slice(&scale_bits.to_ne_bytes());
        pb[40..48].copy_from_slice(&kv_bs.to_ne_bytes());
        pb[48..56].copy_from_slice(&q_off.to_ne_bytes());
        pb[56..64].copy_from_slice(&kv_off.to_ne_bytes());

        enc.set_pipeline(&sp_pso);
        enc.set_buffer(0, ins[0].buffer(), 0);
        enc.set_buffer(1, ins[1].buffer(), 0);
        enc.set_buffer(2, partials.buffer(), 0);
        enc.set_bytes(3, &pb);
        enc.dispatch_threadgroups(MTLSize::new(splits, chunk_rows, 1), MTLSize::x(128));

        enc.set_pipeline(&red_pso);
        enc.set_buffer(0, partials.buffer(), 0);
        enc.set_buffer(1, out.buffer(), o_byte_off);
        enc.set_bytes(2, &pb);
        enc.dispatch_threadgroups(MTLSize::new((dv as usize).div_ceil(32), chunk_rows, 1), MTLSize::x(256));
        Ok(())
    };

    if total_bytes <= MLA_SCRATCH_CAP_BYTES {
        let partials = Arc::new(Storage::alloc(total_bytes)?);
        run_chunk(&partials, b, h, base_q_off, base_kv_off, 0)?;
        scratch.push(partials);
        return Ok(2);
    }

    let bytes_per_head = tq
        .checked_mul(bytes_per_row)
        .ok_or_else(|| Error::Unsupported("FastMlaAttention head scratch overflow".into()))?;
    let h_chunk = (MLA_SCRATCH_CAP_BYTES / bytes_per_head.max(1)).clamp(1, h);
    let scratch_bytes = h_chunk
        .checked_mul(bytes_per_head)
        .ok_or_else(|| Error::Unsupported("FastMlaAttention chunk scratch overflow".into()))?;
    let partials = Arc::new(Storage::alloc(scratch_bytes)?);
    let mut dispatches = 0usize;
    for bi in 0..b {
        let mut h0 = 0usize;
        while h0 < h {
            let h_cur = (h - h0).min(h_chunk);
            let q_off = base_q_off + ((bi * h + h0) * tq * dk) as u64;
            let kv_off = base_kv_off + (bi * tk * dk) as u64;
            let o_byte_off = (bi * h + h0) * tq * (dv as usize) * q_elem_bytes;
            run_chunk(&partials, 1, h_cur, q_off, kv_off, o_byte_off)?;
            dispatches += 2;
            h0 += h_cur;
        }
    }
    scratch.push(partials);
    Ok(dispatches)
}

/// Pure-Rust `reference`-crate CPU twin of [`Prim::MlaAttention`].
pub(crate) fn run_mla_cpu(
    (dv, scale_bits, offset, causal): (u32, u32, u32, bool),
    inputs: &[Array],
    ins: &[Arc<Storage>],
) -> Result<Vec<u32>> {
    let &[b, h, tq, dk] = inputs[0].shape() else {
        return Err(Error::Internal("MlaAttention Q is not 4-D".into()));
    };
    let &[_, _, tk, _] = inputs[1].shape() else {
        return Err(Error::Internal("MlaAttention kv_lat is not 4-D".into()));
    };
    let q_dt = inputs[0].dtype();
    let kv_dt = inputs[1].dtype();
    let q_bits = ins[0].read_bits_range(q_dt, inputs[0].offset(), inputs[0].size())?;
    let kv_bits = ins[1].read_bits_range(kv_dt, inputs[1].offset(), inputs[1].size())?;
    let q_f32: Vec<f32> = q_bits.iter().map(|&w| q_dt.load(w)).collect();
    let kv_f32: Vec<f32> = kv_bits.iter().map(|&w| kv_dt.load(w)).collect();
    let out_f32 = reference::mla::mla_attention(
        &q_f32,
        &kv_f32,
        b,
        h,
        tq,
        tk,
        dk,
        dv as usize,
        f32::from_bits(scale_bits),
        offset as usize,
        causal,
        q_dt,
    );
    Ok(out_f32.into_iter().map(|v| q_dt.store(v)).collect())
}

// ---------------------------------------------------------------------------
// Compressed latent KV cache methods on `KvCache` (`mla_kv: Vec<Option<Array>>`)
// ---------------------------------------------------------------------------

const MLA_KV_MIN_CAP: usize = 256;

fn next_mla_cap(cur: usize, need: usize) -> usize {
    let mut cap = cur.max(MLA_KV_MIN_CAP);
    while cap < need {
        if cap < crate::kvcache::KV_GROWTH_STEP {
            cap *= 2;
        } else {
            cap += crate::kvcache::KV_GROWTH_STEP;
        }
    }
    cap
}

fn zeros_4d(shape: &[usize; 4], dt: Dtype, dev: crate::Device) -> Result<Array> {
    let z0 = Array::from_slice(&[0.0f32], &[1], dev)?.try_astype(dt)?;
    z0.try_broadcast_to(shape)?.try_contiguous()
}

impl crate::kvcache::KvCache {
    /// Create a standalone MLA latent `KvCache` with `layers` layers (for tests and direct MLA use).
    pub fn new_mla_cache(layers: usize, config: crate::kvcache::KvCacheConfig) -> Self {
        Self::new(layers, config)
    }

    /// Inspect layer `i`'s compressed latent KV store (`[B, 1, cap, d_c + d_r]`), if populated.
    pub fn mla_store(&self, layer: usize) -> Option<&Array> {
        self.mla_kv.get(layer)?.as_ref()
    }

    /// Commit updated per-layer compressed MLA latent KV stores without touching non-MLA layers.
    pub fn commit_mla(&mut self, new_mla: Vec<Option<Array>>, t: usize) -> Result<()> {
        if new_mla.len() != self.mla_kv.len() {
            return Err(Error::InvalidArgument(format!(
                "commit_mla: expected {} layers, got {}",
                self.mla_kv.len(),
                new_mla.len()
            )));
        }
        self.mla_kv = new_mla;
        self.spec_steps = None;
        self.len += t;
        Ok(())
    }

    /// Append `z_new` (`[B, 1, T, D_k]`) to layer `i`'s compressed latent KV store at `self.len()`,
    /// preserving Copy-on-Write safety when the store is shared with a `KvSharedPrefix`.
    /// Returns `(active_view [B, 1, self.len() + T, D_k], updated_store)`.
    pub fn mla_append(&self, layer: usize, z_new: &Array) -> Result<(Array, Array)> {
        if self.poisoned {
            return Err(Error::Unsupported("mla_append: KV cache is poisoned".into()));
        }
        if layer >= self.mla_kv.len() {
            return Err(Error::InvalidArgument(format!(
                "mla_append: layer {layer} out of bounds ({})",
                self.mla_kv.len()
            )));
        }
        if self.config().window.is_some() || self.config().quant.is_some() {
            return Err(Error::Unsupported(
                "mla_append: sliding-window and quantized MLA latent caches are not yet supported".into(),
            ));
        }
        let &[b, h_kv, t, dk] = z_new.shape() else {
            return Err(Error::InvalidArgument(format!(
                "mla_append: z_new must be 4-D [B, 1, T, Dk], got {:?}",
                z_new.shape()
            )));
        };
        if h_kv != 1 {
            return Err(Error::InvalidArgument(format!("mla_append: expected H_kv=1, got {h_kv}")));
        }
        let store_dt = self.config().store_dtype.unwrap_or_else(|| z_new.dtype());
        let z = if z_new.dtype() != store_dt {
            z_new.try_astype(store_dt)?
        } else {
            z_new.clone()
        };
        let off = self.len();
        let end = off + t;
        // the reserve hint ([`KvCache::reserve`]) sizes the latent store like the K/V stores
        let want = end.max(self.reserve_hint());
        let target = next_mla_cap(0, want);
        let existing = self.mla_kv[layer].as_ref();
        let updated = match existing {
            // `Prim::WriteSlice` is CoW-safe at eval time (`eval.rs` checks `donatable(2, 2)`
            // after `KvGraphUndo` drops). Matching `buf.shape()[2] == target` keeps normal decode
            // on `WriteSlice` while `KvGraphUndo` is live, and shrinks oversized shared prefixes
            // (`buf.shape()[2] > target && buf.is_shared_storage()`) down to `target` on fork.
            Some(buf) if buf.shape()[2] >= end && (buf.shape()[2] == target || !buf.is_shared_storage()) => {
                Array::try_write_slice(buf, &z, 2, off)?
            }
            Some(buf) => {
                let cap = next_mla_cap(buf.shape()[2], want);
                let mut parts: Vec<Array> = Vec::with_capacity(3);
                if off > 0 {
                    parts.push(buf.try_slice(2, 0, off)?);
                }
                parts.push(z);
                if cap > end {
                    parts.push(zeros_4d(&[b, 1, cap - end, dk], store_dt, buf.device())?);
                }
                let refs: Vec<&Array> = parts.iter().collect();
                Array::try_concatenate(&refs, 2)?
            }
            None => {
                let cap = next_mla_cap(0, want);
                let mut parts: Vec<Array> = Vec::with_capacity(3);
                if off > 0 {
                    parts.push(zeros_4d(&[b, 1, off, dk], store_dt, z.device())?);
                }
                parts.push(z.clone());
                if cap > end {
                    parts.push(zeros_4d(&[b, 1, cap - end, dk], store_dt, z.device())?);
                }
                let refs: Vec<&Array> = parts.iter().collect();
                Array::try_concatenate(&refs, 2)?
            }
        };
        let active = updated.try_slice(2, 0, end)?;
        Ok((active, updated))
    }

    /// Append `z_new` (`[B, 1, T, D_k]`) to layer `i`'s latent KV store and run causal T2 MLA
    /// attention for `q` (`[B, H, T, D_k]`). Returns `(out [B, H, T, dv], updated_store)`.
    pub fn mla_attend(
        &self,
        layer: usize,
        q: &Array,
        z_new: &Array,
        dv: usize,
        scale: f32,
    ) -> Result<(Array, Array)> {
        self.mla_attend_mode(layer, q, z_new, dv, scale, false)
    }

    /// Like [`KvCache::mla_attend`], dispatching Tier T1 Split-K MLA when `fast` is `true`.
    pub fn mla_attend_mode(
        &self,
        layer: usize,
        q: &Array,
        z_new: &Array,
        dv: usize,
        scale: f32,
        fast: bool,
    ) -> Result<(Array, Array)> {
        let (active, updated) = self.mla_append(layer, z_new)?;
        let out = if fast {
            q.try_fast_mla_attention(&active, dv, scale, self.len(), true)?
        } else {
            q.try_mla_attention(&active, dv, scale, self.len(), true)?
        };
        Ok((out, updated))
    }
}
