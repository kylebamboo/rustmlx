//! Lightning-Indexer Sparse Attention (QSA) block pooling, incremental `k_pool` caching,
//! ascending key-index selection, and gathered sparse GQA attention (docs/FP_CONTRACT_QWEN4.md §3).

use super::append_kv_4d;
use crate::kvcache::KvCacheConfig;
use crate::nn::Linear;
use crate::{Array, BinaryOp, CompareOp, Dtype, Error, Result};

/// Maximum `N_pool` blocks representable as exact consecutive `f32` integers (`2^24`).
pub(super) const MAX_EXACT_F32_POOLS: usize = 1 << 24;

/// Compacted ascending key selection produced by [`QsaIndexer::select_keys_with`].
pub enum QsaSelection {
    /// `N_pool <= B_top`: every visible key `0..=offset + i` is selected in contiguous causal order.
    AllCausal,
    /// `N_pool > B_top`: `key_idx` (`[B, T_q, max_keys]` `U32`) holds query `i`'s `row_counts[i]`
    /// ascending selected key indices in slots `0..row_counts[i]` (`0` in trailing padded slots),
    /// and `counts` (`[B, T_q]` `U32`) holds `row_counts[i]` on device for [`Prim::QsaAttention`].
    Gathered {
        key_idx: Array,
        counts: Array,
        row_counts: Vec<usize>,
        max_keys: usize,
    },
}

/// Lightning-Indexer Sparse Attention (QSA) scorer and selector (docs/FP_CONTRACT_QWEN4.md §3).
pub struct QsaIndexer {
    pub q_proj: Linear,
    pub k_proj: Linear,
    /// Optional row-stacked `[q_proj; k_proj]` (`[num_heads * head_dim + head_dim, D]`) sharing
    /// the same underlying `Storage` as `q_proj` and `k_proj` (`0` extra RAM, 1 fused wave).
    pub qk_proj: Option<Linear>,
    pub q_norm: Array,
    pub k_norm: Array,
    pub num_heads: usize,
    pub head_dim: usize,
    pub top_k: usize,
    pub kpool: usize,
    pub eps: f32,
}

fn append_rows_3d(buf: Option<&Array>, new_rows: &Array, offset: usize, target: usize) -> Result<Array> {
    let (b_sz, t, d, dt, dev) = (
        new_rows.shape()[0],
        new_rows.shape()[1],
        new_rows.shape()[2],
        new_rows.dtype(),
        new_rows.device(),
    );
    let need = offset + t;
    match buf {
        Some(b) if b.shape()[1] >= target && (b.shape()[1] == target || !b.is_shared_storage()) => Array::try_write_slice(b, new_rows, 1, offset),
        _ => {
            let zero = Array::scalar(0.0, dev)?.try_astype(dt)?;
            let old = buf.map_or(0, |b| offset.min(b.shape()[1]));
            let mut parts = vec![];
            if let Some(b) = buf.filter(|_| old > 0) {
                parts.push(b.try_slice(1, 0, old)?);
            }
            parts.push(new_rows.clone());
            if target > need {
                parts.push(zero.try_broadcast_to(&[b_sz, target - need, d])?);
            }
            let refs: Vec<&Array> = parts.iter().collect();
            Array::try_concatenate(&refs, 1)
        }
    }
}

impl QsaIndexer {
    pub(super) fn check_params(&self) -> Result<()> {
        if self.kpool <= 1
            || self.top_k < self.kpool
            || !self.top_k.is_multiple_of(self.kpool)
            || self.num_heads == 0
            || self.head_dim == 0
        {
            return Err(Error::InvalidArgument(
                "QsaIndexer requires kpool > 1 dividing top_k and positive num_heads, head_dim".into(),
            ));
        }
        Ok(())
    }

    /// Pool, RMS-normalise, and RoPE-rotate newly completed blocks `b0..n_pool` (`b0 < n_pool`)
    /// from `k_raw` (`[B, >= n_pool * r, head_dim]`), returning `[B, 1, n_pool - b0, head_dim]`.
    #[allow(clippy::too_many_arguments)]
    fn pool_keys_range(
        &self,
        k_raw: &Array,
        k_base: usize,
        b0: usize,
        n_pool: usize,
        rotary_dim: usize,
        rope_theta: f64,
        rope_scaling: &crate::rope::Scaling,
        rope_end: u64,
    ) -> Result<Array> {
        let (b, r, dev) = (k_raw.shape()[0], self.kpool, k_raw.device());
        let (delta, start, stop) = (n_pool - b0, b0 * r - k_base, n_pool * r - k_base);
        // Keep `kc` at `offset == 0` so `k_sum` (`Role::Elementwise`) never hashes a varying
        // `b0 * r` offset into the structural plan cache (`eval/plan.rs`).
        let kc_flat = if start > 0 && b == 1 && delta <= 8 && stop <= k_raw.shape()[1] {
            let idx_u32: Vec<u32> = (start..stop).map(|i| i as u32).collect();
            let idx = Array::from_indices(&idx_u32, &[stop - start], dev)?;
            k_raw.try_reshape(&[k_raw.shape()[1], self.head_dim])?.try_take_rows(&idx)?
        } else {
            k_raw.try_slice(1, start, stop)?
        };
        let kc = kc_flat.try_reshape(&[b, delta, r, self.head_dim])?;
        let mut k_sum = kc.try_slice(2, 0, 1)?.try_reshape(&[b, delta, self.head_dim])?;
        for m in 1..r {
            let km = kc.try_slice(2, m, m + 1)?.try_reshape(&[b, delta, self.head_dim])?;
            k_sum = k_sum.try_binary(&km, BinaryOp::Add)?;
        }
        let k_mean = k_sum.try_binary(&Array::scalar(1.0 / (r as f32), dev)?, BinaryOp::Mul)?;
        let k_norm = k_mean
            .try_rms_norm(&self.k_norm, self.eps)?
            .try_reshape(&[b, 1, delta, self.head_dim])?;
        if let Some((cos_p, sin_p)) = super::mm::pool_tables(b0, n_pool, r, rotary_dim, rope_theta, rope_scaling, rope_end, dev)? {
            return k_norm.try_rope(&cos_p, &sin_p, false);
        }
        let b0_u32 = u32::try_from(b0).map_err(|_| Error::Unsupported("QSA pool block beyond 2^32".into()))?;
        let (cos_p, sin_p) = crate::rope::scaled_strided_tables(
            b0_u32,
            delta,
            r,
            rotary_dim,
            rope_theta,
            rope_scaling,
            rope_end,
            dev,
        )?;
        k_norm.try_rope(&cos_p, &sin_p, false)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn update_caches_and_pool(
        &self,
        cur: &Array,
        k_new_pre: Option<Array>,
        prev_k_buf: Option<&Array>,
        prev_pool_buf: Option<&Array>,
        cache_cfg: Option<&KvCacheConfig>,
        offset: usize,
        rotary_dim: usize,
        rope_theta: f64,
        rope_scaling: &crate::rope::Scaling,
        rope_end: u64,
        mm: crate::MatmulImpl,
    ) -> Result<(Option<Array>, Option<Array>, Option<Array>)> {
        let (b, t_q, r) = (cur.shape()[0], cur.shape()[1], self.kpool);
        let t_k = offset + t_q;
        let n_pool = t_k / r;
        let k_new = match k_new_pre {
            Some(kn) => kn,
            None => self.k_proj.forward_with(cur, mm)?.try_astype(Dtype::F32)?,
        };
        let (k_store, next_k_buf) = match cache_cfg {
            Some(cfg) => {
                let buf = append_rows_3d(prev_k_buf, &k_new, offset, cfg.rows_at(t_k))?;
                (buf.clone(), Some(buf))
            }
            None => (k_new.clone(), None),
        };
        let can_cache_pool =
            cache_cfg.is_some() && !matches!(rope_scaling, crate::rope::Scaling::Dynamic { .. });
        if n_pool == 0 {
            let keep_pool = if can_cache_pool { prev_pool_buf.cloned() } else { None };
            return Ok((None, next_k_buf, keep_pool));
        }
        let k_pool_slice = if let Some(cfg) = cache_cfg.filter(|_| can_cache_pool) {
            let prev_pool_n = prev_pool_buf
                .filter(|p| p.shape()[0] == b)
                .map_or(0, |p| (offset / r).min(p.shape()[2]));
            let pool_cap = cfg.rows_at(t_k).div_ceil(r);
            let pool_buf = if n_pool > prev_pool_n {
                let (k_src, k_base) = if prev_pool_n * r >= offset {
                    (&k_new, offset)
                } else {
                    (&k_store, 0)
                };
                let delta_blocks = self.pool_keys_range(
                    k_src,
                    k_base,
                    prev_pool_n,
                    n_pool,
                    rotary_dim,
                    rope_theta,
                    rope_scaling,
                    rope_end,
                )?;
                append_kv_4d(prev_pool_buf, &delta_blocks, prev_pool_n, pool_cap)?
            } else {
                prev_pool_buf
                    .cloned()
                    .ok_or_else(|| Error::Internal("missing cached QSA pool buffer".into()))?
            };
            let cur_cap = pool_buf.shape()[2];
            let view = if t_q <= 8 {
                let aligned = n_pool.next_multiple_of(64).min(cur_cap);
                if aligned < cur_cap { pool_buf.try_slice(2, 0, aligned)? } else { pool_buf.clone() }
            } else {
                pool_buf.try_slice(2, 0, n_pool)?
            };
            return Ok((Some(view), next_k_buf, Some(pool_buf)));
        } else {
            self.pool_keys_range(&k_store, 0, 0, n_pool, rotary_dim, rope_theta, rope_scaling, rope_end)?
        };
        Ok((Some(k_pool_slice), next_k_buf, None))
    }

    pub(super) fn head_scores(
        &self,
        cur: &Array,
        q_raw_pre: Option<Array>,
        k_pool: &Array,
        cos_q: &Array,
        sin_q: &Array,
        mm: crate::MatmulImpl,
    ) -> Result<Array> {
        let (b, t_q, n_pool, dev) = (cur.shape()[0], cur.shape()[1], k_pool.shape()[2], cur.device());
        let q_raw = match q_raw_pre {
            Some(qr) => qr.try_reshape(&[b, t_q, self.num_heads, self.head_dim])?,
            None => self
                .q_proj
                .forward_with(cur, mm)?
                .try_astype(Dtype::F32)?
                .try_reshape(&[b, t_q, self.num_heads, self.head_dim])?,
        };
        let q_idx = q_raw
            .try_transpose(&[0, 2, 1, 3])?
            .try_rms_norm(&self.q_norm, self.eps)?
            .try_rope(cos_q, sin_q, false)?;
        let qk = q_idx.try_matmul(&k_pool.try_transpose(&[0, 1, 3, 2])?)?;
        let scale_idx = Array::scalar(reference::ops::rsqrt(self.head_dim as f32), dev)?;
        let hs = qk.try_relu()?.try_binary(&scale_idx, BinaryOp::Mul)?;
        let mut s_vis = hs.try_slice(1, 0, 1)?.try_reshape(&[b, t_q, n_pool])?;
        for h in 1..self.num_heads {
            let sh = hs.try_slice(1, h, h + 1)?.try_reshape(&[b, t_q, n_pool])?;
            s_vis = s_vis.try_binary(&sh, BinaryOp::Add)?;
        }
        Ok(s_vis)
    }

    /// Append `cur`'s indexer keys to `qwen4_idx_k` and incrementally update finalized
    /// `qwen4_idx_pool` blocks without running `q_proj` or top-k block selection (`0-ULP`
    /// identical cache state to [`QsaIndexer::select_keys_with`]).
    #[allow(clippy::too_many_arguments)]
    pub fn record_keys_only(
        &self,
        cur: &Array,
        prev_k_buf: Option<&Array>,
        prev_pool_buf: Option<&Array>,
        cache_cfg: &KvCacheConfig,
        offset: usize,
        rotary_dim: usize,
        rope_theta: f64,
        rope_scaling: &crate::rope::Scaling,
        rope_end: u64,
        mm: crate::MatmulImpl,
    ) -> Result<(Option<Array>, Option<Array>)> {
        let &[b, t_q, _] = cur.shape() else {
            return Err(Error::InvalidArgument(format!(
                "QsaIndexer::record_keys_only expects [B, T, D], got {:?}",
                cur.shape()
            )));
        };
        if b == 0 || t_q == 0 {
            return Err(Error::InvalidArgument(
                "QsaIndexer::record_keys_only requires B, T > 0".into(),
            ));
        }
        self.check_params()?;
        let t_k = offset
            .checked_add(t_q)
            .ok_or_else(|| Error::Unsupported("QSA key length overflow".into()))?;
        if t_k / self.kpool > MAX_EXACT_F32_POOLS {
            return Err(Error::Unsupported("QSA pool count exceeds 2^24 exact f32 index limit".into()));
        }
        u32::try_from(t_k).map_err(|_| Error::Unsupported("QSA key length beyond 2^32-1".into()))?;
        let (_, next_k_buf, next_pool_buf) = self.update_caches_and_pool(
            cur,
            None,
            prev_k_buf,
            prev_pool_buf,
            Some(cache_cfg),
            offset,
            rotary_dim,
            rope_theta,
            rope_scaling,
            rope_end,
            mm,
        )?;
        Ok((next_k_buf, next_pool_buf))
    }

    /// Select compacted ascending key indices [`QsaSelection`] while incrementally updating both
    /// `qwen4_idx_k` and finalized `qwen4_idx_pool` caches (docs/FP_CONTRACT_QWEN4.md §3.2–3.4).
    #[allow(clippy::too_many_arguments)]
    pub fn select_keys_with(
        &self,
        cur: &Array,
        prev_k_buf: Option<&Array>,
        prev_pool_buf: Option<&Array>,
        cache_cfg: Option<&KvCacheConfig>,
        offset: usize,
        cos_q: &Array,
        sin_q: &Array,
        rotary_dim: usize,
        rope_theta: f64,
        rope_scaling: &crate::rope::Scaling,
        rope_end: u64,
        mm: crate::MatmulImpl,
    ) -> Result<(QsaSelection, Option<Array>, Option<Array>)> {
        let &[b, t_q, _] = cur.shape() else {
            return Err(Error::InvalidArgument(format!(
                "QsaIndexer::select_keys_with expects [B, T, D], got {:?}",
                cur.shape()
            )));
        };
        if b == 0 || t_q == 0 {
            return Err(Error::InvalidArgument("QsaIndexer requires positive B and T".into()));
        }
        self.check_params()?;
        let r = self.kpool;
        let (t_k, b_top) = (offset + t_q, self.top_k / r);
        let n_pool = t_k / r;
        if n_pool > MAX_EXACT_F32_POOLS {
            return Err(Error::Unsupported("QSA pool count exceeds 2^24 exact f32 index limit".into()));
        }
        u32::try_from(t_k).map_err(|_| Error::Unsupported("QSA key length beyond 2^32-1".into()))?;

        let q_out = self.num_heads * self.head_dim;
        let (q_pre, k_pre) = match self.qk_proj.as_ref().filter(|_| n_pool > b_top) {
            Some(qk) => {
                let qk_f32 = qk.forward_with(cur, mm)?.try_astype(Dtype::F32)?;
                (
                    Some(qk_f32.try_slice(-1, 0, q_out)?),
                    Some(qk_f32.try_slice(-1, q_out, q_out + self.head_dim)?),
                )
            }
            None => (None, None),
        };
        let (k_pool, next_k, next_pool) = self.update_caches_and_pool(
            cur,
            k_pre,
            prev_k_buf,
            prev_pool_buf,
            cache_cfg,
            offset,
            rotary_dim,
            rope_theta,
            rope_scaling,
            rope_end,
            mm,
        )?;
        let Some(k_pool) = k_pool.filter(|_| n_pool > b_top) else {
            return Ok((QsaSelection::AllCausal, next_k, next_pool));
        };

        let s_vis = self.head_scores(cur, q_pre, &k_pool, cos_q, sin_q, mm)?;
        let mut row_counts = Vec::with_capacity(t_q);
        let mut max_keys = b_top * r;
        for i in 0..t_q {
            let p1 = offset + i + 1;
            let nv = (p1 / r).min(n_pool);
            let kb = nv.min(b_top);
            let m_i = kb * r + (p1 - nv * r);
            row_counts.push(m_i);
            max_keys = max_keys.max(m_i);
        }
        let (key_idx, counts) =
            super::qsa_select::try_qsa_select(&s_vis, offset, n_pool, r, b_top, max_keys)?;
        Ok((QsaSelection::Gathered { key_idx, counts, row_counts, max_keys }, next_k, next_pool))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn selection_mask(
        &self,
        cur: &Array,
        prev_k_buf: Option<&Array>,
        cache_cfg: Option<&KvCacheConfig>,
        offset: usize,
        cos_q: &Array,
        sin_q: &Array,
        rotary_dim: usize,
        rope_theta: f64,
        rope_scaling: &crate::rope::Scaling,
        rope_end: u64,
    ) -> Result<(Array, Option<Array>)> {
        self.selection_mask_with(
            cur,
            prev_k_buf,
            cache_cfg,
            offset,
            cos_q,
            sin_q,
            rotary_dim,
            rope_theta,
            rope_scaling,
            rope_end,
            crate::MatmulImpl::Exact,
        )
    }

    /// Materialise the explicit `[B, T_q, T_k]` additive selection mask (`0.0` kept, `-inf` masked).
    #[allow(clippy::too_many_arguments)]
    pub fn selection_mask_with(
        &self,
        cur: &Array,
        prev_k_buf: Option<&Array>,
        cache_cfg: Option<&KvCacheConfig>,
        offset: usize,
        cos_q: &Array,
        sin_q: &Array,
        rotary_dim: usize,
        rope_theta: f64,
        rope_scaling: &crate::rope::Scaling,
        rope_end: u64,
        mm: crate::MatmulImpl,
    ) -> Result<(Array, Option<Array>)> {
        let &[b, t_q, _] = cur.shape() else {
            return Err(Error::InvalidArgument(format!(
                "QsaIndexer::selection_mask expects [B, T, D], got {:?}",
                cur.shape()
            )));
        };
        self.check_params()?;
        let (dt, dev, r) = (cur.dtype(), cur.device(), self.kpool);
        let t_k = offset + t_q;
        let (sel, next_k, _) = self.select_keys_with(
            cur,
            prev_k_buf,
            None,
            cache_cfg,
            offset,
            cos_q,
            sin_q,
            rotary_dim,
            rope_theta,
            rope_scaling,
            rope_end,
            mm,
        )?;
        match sel {
            QsaSelection::AllCausal => {
                let mut m = vec![f32::NEG_INFINITY; t_q * t_k];
                for i in 0..t_q {
                    let p = offset + i;
                    for j in 0..=p.min(t_k.saturating_sub(1)) {
                        m[i * t_k + j] = 0.0;
                    }
                }
                let mask = Array::from_slice(&m, &[1, t_q, t_k], dev)?
                    .try_astype(dt)?
                    .try_broadcast_to(&[b, t_q, t_k])?;
                Ok((mask, next_k))
            }
            QsaSelection::Gathered { key_idx, row_counts, max_keys, .. } => {
                let mut valid = vec![0.0f32; t_q * max_keys];
                for (i, &cnt) in row_counts.iter().enumerate() {
                    for v in valid[i * max_keys..i * max_keys + cnt].iter_mut() {
                        *v = 1.0;
                    }
                }
                let ones = Array::from_slice(&valid, &[1, t_q, max_keys], dev)?
                    .try_broadcast_to(&[b, t_q, max_keys])?;
                let placed = Array::try_scatter_along_last(
                    &ones.try_reshape(&[b * t_q * max_keys])?,
                    &key_idx.try_reshape(&[b * t_q * max_keys])?,
                    t_k,
                )?
                .try_reshape(&[b, t_q, max_keys, t_k])?
                .try_sum_axes(&[-2], false)?;
                let keep = placed.try_compare(&Array::scalar(0.0, dev)?, CompareOp::Gt)?;
                let zero_dt = Array::scalar(0.0, dev)?.try_astype(dt)?.try_broadcast_to(&[b, t_q, t_k])?;
                let ninf_dt = Array::scalar(f32::NEG_INFINITY, dev)?
                    .try_astype(dt)?
                    .try_broadcast_to(&[b, t_q, t_k])?;
                let _ = r;
                Ok((Array::try_where(&keep, &zero_dt, &ninf_dt)?, next_k))
            }
        }
    }
}
