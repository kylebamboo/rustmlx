//! Indirect-indexed QSA sparse GQA attention (`Prim::QsaAttention`, `docs/FP_CONTRACT_QWEN4.md` §3.5):
//! Metal GPU dispatch (`qsa_attention.metal`) and bit-exact CPU reference twin.

use crate::alloc::Storage;
use crate::array::{Array, Prim};
use crate::layout::{Win, kv_head_stride, span};
use crate::{Dtype, Error, Result};
use kernels::metal::MTLSize;
use kernels::{QsaAttnParams, THREADGROUP};
use std::sync::Arc;

/// Maximum head dimension `D` accepted by `qsa_scores`'s `qs[8][256]` threadgroup cache.
pub(crate) const QSA_ATTN_MAX_D: usize = 256;
/// Maximum GQA query heads per KV head (`G = H / Hkv`) processed per `qsa_scores` / `qsa_pv` TG slice.
const QSA_GROUP_SLICE: usize = 8;
/// Threads per 32-lane single-simdgroup `qsa_pv` threadgroup (`RX_SIMD`).
const QSA_PV_SIMD: usize = 32;
/// Minimum total threadgroups targeted by `qsa_scores` (saturates an 80-core Apple M3 Ultra at `Tq = 1`).
const QSA_SCORES_MIN_TGS: usize = 64;
/// Minimum total 32-lane threadgroups targeted by `qsa_pv` before grouping `gc >= 2` GQA heads.
/// Measured on M3 Ultra (`Qwen4-35B-A3B` `[B=1, H=16, Hkv=2, D=256, max_keys=2051]`): `gc = 1`
/// (`128` 32-lane TGs) runs in `164.3 us` vs `508.2 us` for `gc = 2` (`64` TGs), so `Tq <= 4`
/// (single-token decode and `M <= 4` MTP verification) keeps `gc = 1` (`128..512` simdgroups across
/// 80 GPU cores) while `Tq >= 32` prefill switches to `gc = 8`.
const QSA_PV_MIN_TGS: usize = 512;

/// Static GQA head-slice width (`1..=8`) for 3-D `qsa_scores` / `qsa_pv` dispatches: chooses the
/// widest `gc` (maximising K/V cache-line reuse across query heads) whose 3-D grid launches at
/// least `min_tgs` threadgroups across the GPU.
pub(crate) fn choose_qsa_gc(xy_tgs: usize, g_total: usize, min_tgs: usize) -> usize {
    let cap = g_total.clamp(1, QSA_GROUP_SLICE);
    for gc in [8usize, 4, 2, 1] {
        if gc <= cap && xy_tgs.saturating_mul(g_total.div_ceil(gc)) >= min_tgs {
            return gc;
        }
    }
    1
}

fn u32_of(v: usize, what: &str) -> Result<u32> {
    u32::try_from(v).map_err(|_| Error::Unsupported(format!("{what} beyond 2^32-1")))
}

fn bits_of(s: &Storage, a: &Array) -> Result<Win<u32>> {
    let (lo, hi) = span(a.shape(), a.strides(), a.offset());
    let len = hi - lo;
    Ok(Win::new(
        match a.dtype().size() {
            4 => s.buffer().to_vec::<u32>(lo, len)?,
            2 => s.buffer().to_vec::<u16>(lo, len)?.into_iter().map(u32::from).collect(),
            1 => s.buffer().to_vec::<u8>(lo, len)?.into_iter().map(u32::from).collect(),
            n => return Err(Error::Internal(format!("unsupported element size {n}"))),
        },
        lo,
    ))
}

fn ensure_head_strided(a: &Array) -> Result<(Array, usize)> {
    if let Some(hs) = kv_head_stride(a.shape(), a.strides()) {
        Ok((a.clone(), hs))
    } else {
        let c = a.try_contiguous()?;
        let hs = kv_head_stride(c.shape(), c.strides())
            .ok_or_else(|| Error::Internal("contiguous KV store failed kv_head_stride".into()))?;
        Ok((c, hs))
    }
}

/// Construct an indirect-indexed [`Prim::QsaAttention`] node over `q` (`[B, H, Tq, D]`),
/// `k_store` / `v_store` (`[B, Hkv, cap, D]`), `key_idx` (`[B, Tq, max_keys]` `U32`), and
/// `counts` (`[B, Tq]` `U32`).
pub(crate) fn try_qsa_attention(
    q: &Array,
    k_store: &Array,
    v_store: &Array,
    scale: f32,
    key_idx: &Array,
    counts: &Array,
) -> Result<Array> {
    build_qsa_attention(q, k_store, v_store, scale, key_idx, counts, false)
}

/// Construct a Tier T1 `simdgroup_matrix` [`Prim::FastQsaAttention`] node (`ExecMode::Fast`).
pub fn try_fast_qsa_attention(
    q: &Array,
    k_store: &Array,
    v_store: &Array,
    scale: f32,
    key_idx: &Array,
    counts: &Array,
) -> Result<Array> {
    build_qsa_attention(q, k_store, v_store, scale, key_idx, counts, true)
}

fn build_qsa_attention(
    q: &Array,
    k_store: &Array,
    v_store: &Array,
    scale: f32,
    key_idx: &Array,
    counts: &Array,
    fast: bool,
) -> Result<Array> {
    let (&[b, h, tq, d], &[bk, hkv, cap, dk]) = (q.shape(), k_store.shape()) else {
        return Err(Error::InvalidArgument(format!(
            "qsa_attention expects 4-D Q/K/V, got Q {:?}, K {:?}",
            q.shape(),
            k_store.shape()
        )));
    };
    let &[bi, tqi, max_keys] = key_idx.shape() else {
        return Err(Error::InvalidArgument(format!(
            "qsa_attention expects 3-D key_idx, got {:?}",
            key_idx.shape()
        )));
    };
    if bk != b
        || dk != d
        || v_store.shape() != [b, hkv, cap, d]
        || bi != b
        || tqi != tq
        || counts.shape() != [b, tq]
        || h == 0
        || hkv == 0
        || !h.is_multiple_of(hkv)
        || d == 0
        || d > QSA_ATTN_MAX_D
        || max_keys == 0
    {
        return Err(Error::InvalidArgument(format!(
            "qsa_attention shape mismatch: Q {:?}, K {:?}, V {:?}, key_idx {:?}, counts {:?}",
            q.shape(),
            k_store.shape(),
            v_store.shape(),
            key_idx.shape(),
            counts.shape()
        )));
    }
    let dev = q.device();
    if k_store.device() != dev || v_store.device() != dev || key_idx.device() != dev || counts.device() != dev {
        return Err(Error::InvalidArgument("qsa_attention inputs must share one device".into()));
    }
    if key_idx.dtype() != Dtype::U32 || counts.dtype() != Dtype::U32 {
        return Err(Error::InvalidArgument("qsa_attention key_idx and counts must be U32".into()));
    }
    let dt = q.dtype();
    let kv_dt = k_store.dtype();
    if v_store.dtype() != kv_dt
        || !matches!(
            (dt, kv_dt),
            (Dtype::F32, Dtype::F32 | Dtype::F16 | Dtype::BF16)
                | (Dtype::F16, Dtype::F16)
                | (Dtype::BF16, Dtype::BF16)
        )
    {
        return Err(Error::InvalidArgument(format!(
            "qsa_attention unsupported dtype pair Q={dt:?}, K={kv_dt:?}, V={:?}",
            v_store.dtype()
        )));
    }
    let qc = q.try_contiguous()?;
    let (kc, _) = ensure_head_strided(k_store)?;
    let (vc, _) = ensure_head_strided(v_store)?;
    let ic = key_idx.try_contiguous()?;
    let cc = counts.try_contiguous()?;
    let prim = if fast {
        Prim::FastQsaAttention { scale_bits: scale.to_bits() }
    } else {
        Prim::QsaAttention { scale_bits: scale.to_bits() }
    };
    Array::op(prim, dt, vec![b, h, tq, d], dev, vec![qc, kc, vc, ic, cc])
}

/// GPU Metal encoder for [`Prim::QsaAttention`].
pub(crate) fn encode_gpu(
    (ctx, enc): (&kernels::Context, &crate::eval::NodeEncoder),
    scale_bits: u32,
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
    scratch: &mut Vec<Arc<Storage>>,
) -> Result<usize> {
    let dt = node.dtype();
    let (q, k, v, key_idx, counts) = (&inputs[0], &inputs[1], &inputs[2], &inputs[3], &inputs[4]);
    let &[b, h, tq, d] = q.shape() else {
        return Err(Error::Internal("QsaAttention Q is not 4-D".into()));
    };
    let &[_, hkv, cap, _] = k.shape() else {
        return Err(Error::Internal("QsaAttention K is not 4-D".into()));
    };
    let max_keys = key_idx.shape()[2];
    let khs = kv_head_stride(k.shape(), k.strides())
        .ok_or_else(|| Error::Internal("QsaAttention K is not head-strided".into()))?;
    let vhs = kv_head_stride(v.shape(), v.strides())
        .ok_or_else(|| Error::Internal("QsaAttention V is not head-strided".into()))?;
    let kbs = hkv
        .checked_mul(khs)
        .ok_or_else(|| Error::Unsupported("QsaAttention K batch stride overflow".into()))?;
    let vbs = hkv
        .checked_mul(vhs)
        .ok_or_else(|| Error::Unsupported("QsaAttention V batch stride overflow".into()))?;
    let (kbs32, khs32) = (u32_of(kbs, "QSA K batch stride")?, u32_of(khs, "QSA K head stride")?);
    let (vbs32, vhs32) = (u32_of(vbs, "QSA V batch stride")?, u32_of(vhs, "QSA V head stride")?);
    kernels::row_len(max_keys)?;

    // Bound score scratch `[B * H * q_c, max_keys]` under `attention_decode_cap`.
    let per_query_bytes = b
        .checked_mul(h)
        .and_then(|bh| bh.checked_mul(max_keys))
        .and_then(|e| e.checked_mul(dt.size()))
        .ok_or_else(|| Error::Unsupported("QsaAttention score scratch overflow".into()))?;
    let decode_cap = crate::eval::attention_decode_cap(ctx.max_buffer_length);
    let max_qc = (decode_cap / per_query_bytes.max(1)).clamp(1, tq.max(1));
    let sc_bytes = per_query_bytes
        .checked_mul(max_qc)
        .ok_or_else(|| Error::Unsupported("QsaAttention score scratch overflow".into()))?;
    let sc = Arc::new(Storage::alloc(sc_bytes)?);

    let kv_dt = k.dtype();
    let suffix = if kv_dt == dt {
        dt.name().to_string()
    } else {
        format!("{}_kv{}", dt.name(), kv_dt.name())
    };
    let g_total = h / hkv;
    let p_scores = ctx.pipeline(&format!("qsa_scores_{suffix}"))?;
    let p_scores_k32 = if g_total <= 8 && d <= 256 && max_keys >= 64 {
        Some(ctx.pipeline(&format!("qsa_scores_k32_{suffix}"))?)
    } else {
        None
    };
    let p_softmax = ctx.pipeline(&format!("qsa_softmax_{}", dt.name()))?;
    let p_pv = ctx.pipeline(&format!("qsa_pv_{suffix}"))?;
    let p_pv_g8 = if g_total == 8 && d > 0 && d.is_multiple_of(4) {
        Some(ctx.pipeline(&format!("qsa_pv_g8_{suffix}"))?)
    } else {
        None
    };
    let p_pv_wide = if g_total > 1 && d <= THREADGROUP {
        Some(ctx.pipeline(&format!("qsa_pv_wide_{suffix}"))?)
    } else {
        None
    };

    let mut params = QsaAttnParams {
        b: u32_of(b, "QSA batch")?,
        h: u32_of(h, "QSA heads")?,
        hkv: u32_of(hkv, "QSA kv heads")?,
        tq: u32_of(tq, "QSA query tokens")?,
        max_keys: u32_of(max_keys, "QSA max_keys")?,
        cap: u32_of(cap, "QSA KV cap")?,
        d: u32_of(d, "QSA head_dim")?,
        kv_bs: kbs32,
        kv_hs: khs32,
        q_i0: 0,
        q_c: 0,
        g0: 0,
        gc: 0,
        scale: dt.load(dt.store(f32::from_bits(scale_bits))),
    };

    let es_q = dt.size();
    let es_kv = kv_dt.size();
    let key_tiles = max_keys.div_ceil(THREADGROUP);
    let d_tiles = d.div_ceil(QSA_PV_SIMD);
    let mut dispatches = 0usize;

    let mut i0 = 0usize;
    while i0 < tq {
        let qc = max_qc.min(tq - i0);
        params.q_i0 = i0 as u32;
        params.q_c = qc as u32;
        let q_groups = b * hkv * qc;

        let use_scores_k32 = q_groups <= 8 && p_scores_k32.is_some();
        let (scores_gc, scores_tiles, scores_tpg) = if use_scores_k32 {
            (g_total, max_keys.div_ceil(QSA_PV_SIMD), QSA_PV_SIMD)
        } else {
            (
                choose_qsa_gc(key_tiles.saturating_mul(q_groups), g_total, QSA_SCORES_MIN_TGS),
                key_tiles,
                THREADGROUP,
            )
        };
        params.kv_bs = kbs32;
        params.kv_hs = khs32;
        params.g0 = 0;
        params.gc = scores_gc as u32;
        let pbytes = params.to_bytes();
        if let Some(pso) = p_scores_k32.as_ref().filter(|_| use_scores_k32) {
            enc.set_pipeline(pso);
        } else {
            enc.set_pipeline(&p_scores);
        }
        enc.set_buffer(0, ins[0].buffer(), q.offset() * es_q);
        enc.set_buffer(1, ins[1].buffer(), k.offset() * es_kv);
        enc.set_buffer(2, ins[3].buffer(), key_idx.offset() * 4);
        enc.set_buffer(3, ins[4].buffer(), counts.offset() * 4);
        enc.set_buffer(4, sc.buffer(), 0);
        enc.set_bytes(5, &pbytes);
        enc.dispatch_threadgroups(
            MTLSize::new(scores_tiles, q_groups, g_total.div_ceil(scores_gc)),
            MTLSize::new(scores_tpg, 1, 1),
        );
        dispatches += 1;

        params.g0 = 0;
        params.gc = 0;
        let pbytes_sm = params.to_bytes();
        enc.set_pipeline(&p_softmax);
        enc.set_buffer(0, sc.buffer(), 0);
        enc.set_buffer(1, ins[4].buffer(), counts.offset() * 4);
        enc.set_bytes(2, &pbytes_sm);
        enc.dispatch_threadgroups(MTLSize::x(b * h * qc), MTLSize::x(THREADGROUP));
        dispatches += 1;

        let use_pv_g8 = qc <= 8 && p_pv_g8.is_some();
        let pv_gc = if use_pv_g8 {
            8
        } else {
            choose_qsa_gc(d_tiles.saturating_mul(q_groups), g_total, QSA_PV_MIN_TGS)
        };
        let pv_z = g_total.div_ceil(pv_gc);
        params.kv_bs = vbs32;
        params.kv_hs = vhs32;
        params.g0 = 0;
        params.gc = pv_gc as u32;
        let pbytes_pv = params.to_bytes();
        let use_wide = !use_pv_g8 && pv_gc > 1 && p_pv_wide.is_some() && q_groups * pv_z >= QSA_PV_MIN_TGS;
        if let Some(pso) = p_pv_g8.as_ref().filter(|_| use_pv_g8) {
            enc.set_pipeline(pso);
        } else if let Some(pso) = p_pv_wide.as_ref().filter(|_| use_wide) {
            enc.set_pipeline(pso);
        } else {
            enc.set_pipeline(&p_pv);
        }
        enc.set_buffer(0, sc.buffer(), 0);
        enc.set_buffer(1, ins[2].buffer(), v.offset() * es_kv);
        enc.set_buffer(2, ins[3].buffer(), key_idx.offset() * 4);
        enc.set_buffer(3, ins[4].buffer(), counts.offset() * 4);
        enc.set_buffer(4, out.buffer(), 0);
        enc.set_bytes(5, &pbytes_pv);
        if use_pv_g8 {
            enc.dispatch_threadgroups(
                MTLSize::new(d / 4, q_groups, 1),
                MTLSize::new(THREADGROUP, 1, 1),
            );
        } else if use_wide {
            enc.dispatch_threadgroups(
                MTLSize::new(1, q_groups, pv_z),
                MTLSize::new(THREADGROUP, 1, 1),
            );
        } else {
            enc.dispatch_threadgroups(
                MTLSize::new(d_tiles, q_groups, pv_z),
                MTLSize::new(QSA_PV_SIMD, 1, 1),
            );
        }
        dispatches += 1;

        i0 += qc;
    }

    scratch.push(sc);
    Ok(dispatches)
}

/// Pure-Rust `reference`-crate CPU twin of [`Prim::QsaAttention`].
pub(crate) fn run_cpu(
    scale_bits: u32,
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
) -> Result<Vec<u32>> {
    let odt = node.dtype();
    let (q, k, v, key_idx, counts) = (&inputs[0], &inputs[1], &inputs[2], &inputs[3], &inputs[4]);
    let &[b, h, tq, d] = q.shape() else {
        return Err(Error::Internal("QsaAttention Q is not 4-D".into()));
    };
    let &[_, hkv, cap, _] = k.shape() else {
        return Err(Error::Internal("QsaAttention K is not 4-D".into()));
    };
    let max_keys = key_idx.shape()[2];
    kernels::row_len(max_keys)?;
    let khs = kv_head_stride(k.shape(), k.strides())
        .ok_or_else(|| Error::Internal("QsaAttention K is not head-strided".into()))?;
    let vhs = kv_head_stride(v.shape(), v.strides())
        .ok_or_else(|| Error::Internal("QsaAttention V is not head-strided".into()))?;
    let qb = bits_of(&ins[0], q)?;
    let kb = bits_of(&ins[1], k)?;
    let vb = bits_of(&ins[2], v)?;
    let ib = bits_of(&ins[3], key_idx)?;
    let cb = bits_of(&ins[4], counts)?;
    let kv_dt = k.dtype();
    let scale_t = odt.load(odt.store(f32::from_bits(scale_bits)));
    let round = |x: f32| odt.load(odt.store(x));
    let g_total = h / hkv;
    let nan_bits = odt.canonical_nan().unwrap_or(0);

    let rows = crate::moe::par_map(b * h * tq, |row| -> Vec<u32> {
        let i = row % tq;
        let hh = (row / tq) % h;
        let bb = row / (tq * h);
        let hk = hh / g_total;
        let cnt = (cb[counts.offset() + bb * tq + i] as usize).min(max_keys);
        if cnt == 0 {
            return vec![nan_bits; d];
        }
        let q_base = q.offset() + row * d;
        let k_head_base = k.offset() + (bb * hkv + hk) * khs;
        let v_head_base = v.offset() + (bb * hkv + hk) * vhs;
        let idx_base = key_idx.offset() + (bb * tq + i) * max_keys;

        let q_vec: Vec<f32> = (0..d).map(|dd| odt.load(qb[q_base + dd])).collect();
        let scores: Vec<f32> = (0..cnt)
            .map(|m| {
                let idx = ib[idx_base + m] as usize;
                if idx >= cap {
                    return f32::NAN;
                }
                let k_off = k_head_base + idx * d;
                let dot = round(reference::linalg::dot_chain(d, |dd| q_vec[dd], |dd| kv_dt.load(kb[k_off + dd])));
                round(reference::ops::mul(dot, scale_t))
            })
            .collect();
        let probs: Vec<f32> = reference::norm::softmax_row(&scores).into_iter().map(round).collect();
        (0..d)
            .map(|dd| {
                let acc = reference::linalg::dot_chain(
                    cnt,
                    |m| probs[m],
                    |m| {
                        let idx = ib[idx_base + m] as usize;
                        if idx < cap { kv_dt.load(vb[v_head_base + idx * d + dd]) } else { f32::NAN }
                    },
                );
                odt.store(acc)
            })
            .collect()
    })?;
    Ok(rows.into_iter().flatten().collect())
}

#[cfg(test)]
mod tests {
    use super::{QSA_PV_MIN_TGS, QSA_SCORES_MIN_TGS, choose_qsa_gc};

    #[test]
    fn choose_qsa_gc_expands_decode_occupancy_and_reuses_heads_in_mtp_and_prefill() {
        // Qwen4-35B-A3B (`H = 16, Hkv = 2 -> G = 8`, `D = 256 -> d_tiles = 8`, `max_keys = 2051 -> key_tiles = 9`):
        // - Single-token decode (`Tq = 1 -> q_groups = 2`):
        //   `qsa_scores` has `xy = 9 * 2 = 18` -> chooses `gc = 2` (`72` TGs >= 64).
        //   `qsa_pv` has `xy = 8 * 2 = 16` -> chooses `gc = 1` (`128` TGs >= 128).
        assert_eq!(choose_qsa_gc(9 * 2, 8, QSA_SCORES_MIN_TGS), 2);
        assert_eq!(choose_qsa_gc(8 * 2, 8, QSA_PV_MIN_TGS), 1);
        // - MTP verify (`Tq = 3..4 -> q_groups = 6..8`):
        //   `qsa_scores` has `xy = 9 * 8 = 72` -> chooses `gc = 8` (`72` 256-thread TGs >= 64).
        //   `qsa_pv` has `xy = 8 * 8 = 64` -> chooses `gc = 1` (`512` 32-lane TGs >= 512, keeping
        //   all `Tq <= 4` decode and MTP verify steps on the unrolled `gc == 1` fast path).
        assert_eq!(choose_qsa_gc(9 * 8, 8, QSA_SCORES_MIN_TGS), 8);
        assert_eq!(choose_qsa_gc(8 * 6, 8, QSA_PV_MIN_TGS), 1);
        assert_eq!(choose_qsa_gc(8 * 8, 8, QSA_PV_MIN_TGS), 1);
        // - Prefill (`Tq >= 32 -> q_groups >= 64`): full 8-head K/V reuse on both kernels.
        assert_eq!(choose_qsa_gc(9 * 64, 8, QSA_SCORES_MIN_TGS), 8);
        assert_eq!(choose_qsa_gc(8 * 64, 8, QSA_PV_MIN_TGS), 8);
        // - Non-power-of-two GQA (`G = 10`, `G = 1`): bounded to `1..=8`.
        assert_eq!(choose_qsa_gc(9 * 64, 10, QSA_SCORES_MIN_TGS), 8);
        assert_eq!(choose_qsa_gc(8 * 2, 1, QSA_PV_MIN_TGS), 1);
    }

    /// Multi-query prefill (`Tq = 40 -> pv_gc = 8`) dispatches `qsa_pv_wide` and matches CPU 0-ULP
    /// across F32, BF16, and mixed F32/KV-BF16, including `D < 256` (`D = 64`) and `D = 256`.
    #[test]
    fn qsa_pv_wide_prefill_matches_cpu_zero_ulp() {
        use super::try_qsa_attention;
        use crate::{Array, Device, Dtype};

        for (d, q_dt, kv_dt) in [
            (256usize, Dtype::F32, Dtype::F32),
            (256, Dtype::BF16, Dtype::BF16),
            (64, Dtype::F32, Dtype::BF16),
        ] {
            let (b, h, hkv, tq, cap, max_keys) = (1usize, 16usize, 2usize, 40usize, 96usize, 68usize);
            let qv: Vec<f32> = (0..b * h * tq * d).map(|i| ((i as f32) * 0.037).sin() * 0.7).collect();
            let kv: Vec<f32> = (0..b * hkv * cap * d).map(|i| ((i as f32) * 0.053).cos() * 0.6).collect();
            let vv: Vec<f32> = (0..b * hkv * cap * d).map(|i| ((i as f32) * 0.041).sin() * 0.8).collect();
            let idx: Vec<u32> = (0..tq * max_keys).map(|i| ((i * 7 + 3) % cap) as u32).collect();
            let cnt: Vec<u32> = (0..tq).map(|i| (33 + (i % 35)) as u32).collect();
            let scale = 1.0 / (d as f32).sqrt();

            let run = |dev: Device| {
                let q = Array::from_slice(&qv, &[b, h, tq, d], dev).unwrap().astype(q_dt);
                let k = Array::from_slice(&kv, &[b, hkv, cap, d], dev).unwrap().astype(kv_dt);
                let v = Array::from_slice(&vv, &[b, hkv, cap, d], dev).unwrap().astype(kv_dt);
                let ki = Array::from_indices(&idx, &[b, tq, max_keys], dev).unwrap();
                let cs = Array::from_indices(&cnt, &[b, tq], dev).unwrap();
                try_qsa_attention(&q, &k, &v, scale, &ki, &cs).unwrap().to_bits().unwrap()
            };
            assert_eq!(run(Device::Gpu), run(Device::Cpu), "qsa_pv_wide 0-ULP mismatch d={d} q={q_dt:?} kv={kv_dt:?}");
        }
    }
}
