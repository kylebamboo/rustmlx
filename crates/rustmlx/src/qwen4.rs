//! Qwen4 (`qwen4exp` / `qwen4_moe`) decoder subsystems (docs/FP_CONTRACT_QWEN4.md):
//! - multi-stream low-rank Hyper-Connections ([`HcMixer`], [`hc_combine`]),
//! - Lightning-Indexer Sparse Attention (QSA) ([`QsaIndexer`], [`sparse_gqa_attention`]),
//! - N-gram hashed Per-Layer Embeddings (PLE) with sliced memory-mapped lookup ([`PleTable`], [`PleLayer`]).

use crate::gguf::GgmlType;
use crate::kvcache::KvCacheConfig;
use crate::linear::{conv_of_rows, sigmoid_f32, silu_f32};
use crate::nn::{KvCache, Linear, LlamaModel, Mixer, RmsNorm};
use crate::{Array, AttnImpl, AttnMask, BinaryOp, CompareOp, Device, Dtype, Error, Result};
use kernels::metal::HostMem;
use std::path::Path;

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
            return Err(Error::InvalidArgument("PleConfig requires ngram_size >= 2 and positive heads_per_ngram, head_dim, conv_kernel".into()));
        }
        let nh = (self.ngram_size - 1)
            .checked_mul(self.heads_per_ngram)
            .ok_or_else(|| Error::Format("PleConfig n_heads overflow".into()))?;
        if self.layer_multipliers.len() < self.ngram_size || self.head_offsets.len() != nh || self.head_vocab_sizes.len() != nh {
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
                return Err(Error::Format(format!("PleConfig head {h} range ({off}, +{vs}) invalid or exceeds table rows {table_rows}")));
            }
        }
        Ok(nh)
    }
}

/// Qwen4 (`qwen4exp`) architecture hyper-parameters beyond `nn::Config`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen4Config {
    pub hc_count: usize,
    pub hc_low_rank: usize,
    pub indexer_head_count: usize,
    pub indexer_key_length: usize,
    pub indexer_top_k: usize,
    pub compress_ratios: Vec<usize>,
    pub ple: Option<PleConfig>,
}

/// Grouped per-stream RMSNorm over `[B, T, H_c, D]` with `w_norm` `[H_c, D]` in `f32`
/// (docs/FP_CONTRACT_QWEN4.md §1).
pub fn grouped_rms_norm(x: &Array, w_norm: &Array, eps: f32) -> Result<Array> {
    let dt = x.dtype();
    let d = x.shape().get(3).copied().ok_or_else(|| Error::InvalidArgument(format!("grouped_rms_norm expects [B, T, Hc, D], got {:?}", x.shape())))?;
    let ones = Array::scalar(1.0, x.device())?.try_astype(dt)?.try_broadcast_to(&[d])?;
    let u = x.try_rms_norm(&ones, eps)?;
    u.try_astype(Dtype::F32)?.try_binary(&w_norm.try_astype(Dtype::F32)?, BinaryOp::Mul)?.try_astype(dt)
}

/// Low-rank multi-stream Hyper-Connection mixer (`hc_attn`, `hc_ffn`, or final `output_hc`).
pub struct HcMixer {
    pub norm_w: Array,
    pub down_inject: Option<Linear>,
    pub down: Option<Linear>,
    pub inject: Option<Linear>,
    pub up: Linear,
    pub hc_count: usize,
    pub low_rank: usize,
    pub eps: f32,
}

impl HcMixer {
    /// Mix `[B, T, H_c, D]` into `([B, T, D], Option<[B, T, H_c]>)` (docs/FP_CONTRACT_QWEN4.md §1).
    pub fn forward(&self, res_hc: &Array) -> Result<(Array, Option<Array>)> {
        self.forward_with(res_hc, crate::MatmulImpl::Exact)
    }

    pub fn forward_with(&self, res_hc: &Array, mm: crate::MatmulImpl) -> Result<(Array, Option<Array>)> {
        let &[b, t, hc, d] = res_hc.shape() else {
            return Err(Error::InvalidArgument(format!("HcMixer expects [B, T, Hc, D], got {:?}", res_hc.shape())));
        };
        let (dt, dev) = (res_hc.dtype(), res_hc.device());
        let (hc_dim, lr) = (hc * d, self.low_rank);
        let xn = grouped_rms_norm(res_hc, &self.norm_w, self.eps)?.try_reshape(&[b, t, hc_dim])?;
        let inv_hc = Array::scalar(1.0 / (hc as f32), dev)?.try_astype(dt)?;
        let (lo, inj) = match &self.down_inject {
            Some(di) => {
                let p = di.forward_with(&xn, mm)?.try_binary(&inv_hc, BinaryOp::Mul)?;
                (p.try_slice(-1, 0, lr)?, Some(p.try_slice(-1, lr, lr + hc)?))
            }
            None => {
                let dw = self.down.as_ref().ok_or_else(|| Error::Internal("HcMixer missing down projection".into()))?;
                let lo = dw.forward_with(&xn, mm)?.try_binary(&inv_hc, BinaryOp::Mul)?;
                let inj = match &self.inject {
                    Some(iw) => Some(iw.forward_with(&xn, mm)?.try_binary(&inv_hc, BinaryOp::Mul)?),
                    None => None,
                };
                (lo, inj)
            }
        };
        let lo_act = silu_f32(&lo.try_astype(Dtype::F32)?)?.try_astype(dt)?;
        let gate = self.up.forward_with(&lo_act, mm)?;
        let sig = sigmoid_f32(&gate.try_astype(Dtype::F32)?)?.try_astype(dt)?;
        let gated = xn.try_binary(&sig, BinaryOp::Mul)?.try_reshape(&[b, t, hc, d])?;
        let mut acc = gated.try_slice(2, 0, 1)?.try_reshape(&[b, t, d])?;
        for s in 1..hc {
            let gs = gated.try_slice(2, s, s + 1)?.try_reshape(&[b, t, d])?;
            acc = acc.try_binary(&gs, BinaryOp::Add)?;
        }
        Ok((acc.try_binary(&inv_hc, BinaryOp::Mul)?, inj))
    }
}

/// Post-layer Hyper-Connection combine: `res_hc + block_out * (2 * sigmoid(inject))`
/// (docs/FP_CONTRACT_QWEN4.md §1).
pub fn hc_combine(res_hc: &Array, block_out: &Array, inject: &Array) -> Result<Array> {
    let &[b, t, hc, d] = res_hc.shape() else {
        return Err(Error::InvalidArgument(format!("hc_combine expects [B, T, Hc, D], got {:?}", res_hc.shape())));
    };
    let (dt, dev) = (res_hc.dtype(), res_hc.device());
    let two = Array::scalar(2.0, dev)?.try_astype(dt)?;
    let w = sigmoid_f32(&inject.try_astype(Dtype::F32)?)?.try_astype(dt)?.try_binary(&two, BinaryOp::Mul)?.try_reshape(&[b, t, hc, 1])?;
    let scaled = block_out.try_reshape(&[b, t, 1, d])?.try_binary(&w, BinaryOp::Mul)?;
    res_hc.try_binary(&scaled, BinaryOp::Add)
}

/// Lightning-Indexer Sparse Attention (QSA) scorer and mask builder (docs/FP_CONTRACT_QWEN4.md §3).
pub struct QsaIndexer {
    pub q_proj: Linear,
    pub k_proj: Linear,
    pub q_norm: Array,
    pub k_norm: Array,
    pub num_heads: usize,
    pub head_dim: usize,
    pub top_k: usize,
    pub kpool: usize,
    pub eps: f32,
}

fn append_rows_3d(buf: Option<&Array>, new_rows: &Array, offset: usize, target: usize) -> Result<Array> {
    let (b_sz, t, d, dt, dev) = (new_rows.shape()[0], new_rows.shape()[1], new_rows.shape()[2], new_rows.dtype(), new_rows.device());
    let need = offset + t;
    match buf {
        Some(b) if b.shape()[1] >= target => Array::try_write_slice(b, new_rows, 1, offset),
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
    fn pool_keys(
        &self,
        k_raw: &Array,
        n_pool: usize,
        rotary_dim: usize,
        rope_theta: f64,
        rope_scaling: &crate::rope::Scaling,
        rope_end: u64,
    ) -> Result<Array> {
        let (b, r, dev) = (k_raw.shape()[0], self.kpool, k_raw.device());
        let kc = k_raw.try_slice(1, 0, n_pool * r)?.try_reshape(&[b, n_pool, r, self.head_dim])?;
        let mut k_sum = kc.try_slice(2, 0, 1)?.try_reshape(&[b, n_pool, self.head_dim])?;
        for m in 1..r {
            let km = kc.try_slice(2, m, m + 1)?.try_reshape(&[b, n_pool, self.head_dim])?;
            k_sum = k_sum.try_binary(&km, BinaryOp::Add)?;
        }
        let k_mean = k_sum.try_binary(&Array::scalar(1.0 / (r as f32), dev)?, BinaryOp::Mul)?;
        let k_norm = k_mean.try_rms_norm(&self.k_norm, self.eps)?.try_reshape(&[b, 1, n_pool, self.head_dim])?;
        let (cos_all, sin_all) = crate::rope::scaled_tables(0, (n_pool - 1) * r + 1, rotary_dim, rope_theta, rope_scaling, rope_end, dev)?;
        let pool_pos: Vec<u32> = (0..n_pool).map(|p| u32::try_from(p * r).map_err(|_| Error::Unsupported("QSA pool position beyond 2^32".into()))).collect::<Result<_>>()?;
        let pool_ix = Array::from_indices(&pool_pos, &[n_pool], dev)?;
        k_norm.try_rope(&cos_all.try_take_rows(&pool_ix)?, &sin_all.try_take_rows(&pool_ix)?, false)
    }

    fn expand_topk_mask(&self, score: &Array, vis_cond: &Array, offset: usize, t_k: usize, dt: Dtype) -> Result<Array> {
        let (b, t_q, n_pool, r, dev) = (score.shape()[0], score.shape()[1], score.shape()[2], self.kpool, score.device());
        let k_sel = n_pool.min(self.top_k / r);
        let (_, ranks) = score.try_neg()?.try_argsort_ranks()?;
        let mut lut = vec![0.0f32; n_pool];
        for v in lut.iter_mut().take(k_sel) {
            *v = 1.0;
        }
        let lut_b = Array::from_slice(&lut, &[1, 1, n_pool], dev)?.try_broadcast_to(&[b, t_q, n_pool])?;
        let picked = lut_b.try_gather_last(&ranks)?.try_compare(&Array::scalar(0.0, dev)?, CompareOp::Gt)?;
        let z_pool = Array::from_indices(&[0], &[1, 1, 1], dev)?.try_broadcast_to(&[b, t_q, n_pool])?;
        let keep_pool = Array::try_where(vis_cond, &picked, &z_pool)?;
        let keep_exp = keep_pool.try_reshape(&[b, t_q, n_pool, 1])?.try_broadcast_to(&[b, t_q, n_pool, r])?.try_reshape(&[b, t_q, n_pool * r])?;
        let keep_from_pools = if t_k > n_pool * r {
            let pad = Array::from_indices(&[0], &[1, 1, 1], dev)?.try_broadcast_to(&[b, t_q, t_k - n_pool * r])?;
            Array::try_concatenate(&[&keep_exp, &pad], 2)?
        } else {
            keep_exp
        };
        let mut tail_u32 = vec![0u32; t_q * t_k];
        for i in 0..t_q {
            let p = offset + i;
            let nv = ((p + 1) / r).min(n_pool);
            for j in (nv * r)..=p.min(t_k.saturating_sub(1)) {
                tail_u32[i * t_k + j] = 1;
            }
        }
        let tail_cond = Array::from_indices(&tail_u32, &[1, t_q, t_k], dev)?.try_broadcast_to(&[b, t_q, t_k])?;
        let one_key = Array::from_indices(&[1], &[1, 1, 1], dev)?.try_broadcast_to(&[b, t_q, t_k])?;
        let keep_key = Array::try_where(&tail_cond, &one_key, &keep_from_pools)?;
        let zero_dt = Array::scalar(0.0, dev)?.try_astype(dt)?.try_broadcast_to(&[b, t_q, t_k])?;
        let ninf_dt = Array::scalar(f32::NEG_INFINITY, dev)?.try_astype(dt)?.try_broadcast_to(&[b, t_q, t_k])?;
        Array::try_where(&keep_key, &zero_dt, &ninf_dt)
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
        self.selection_mask_with(cur, prev_k_buf, cache_cfg, offset, cos_q, sin_q, rotary_dim, rope_theta, rope_scaling, rope_end, crate::MatmulImpl::Exact)
    }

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
            return Err(Error::InvalidArgument(format!("QsaIndexer::selection_mask expects [B, T, D], got {:?}", cur.shape())));
        };
        if self.kpool == 0 || self.top_k == 0 || self.num_heads == 0 || self.head_dim == 0 {
            return Err(Error::InvalidArgument("QsaIndexer requires positive kpool, top_k, num_heads, head_dim".into()));
        }
        let (dt, dev) = (cur.dtype(), cur.device());
        let (t_k, r) = (offset + t_q, self.kpool);
        let k_new = self.k_proj.forward_with(cur, mm)?.try_astype(Dtype::F32)?;
        let (k_raw, next_buf) = match cache_cfg {
            Some(cfg) => {
                let buf = append_rows_3d(prev_k_buf, &k_new, offset, cfg.rows_at(t_k))?;
                (buf.try_slice(1, 0, t_k)?, Some(buf))
            }
            None => (k_new, None),
        };
        let n_pool = t_k / r;
        if n_pool == 0 {
            let mut m = vec![f32::NEG_INFINITY; t_q * t_k];
            for i in 0..t_q {
                let p = offset + i;
                for j in 0..=p.min(t_k.saturating_sub(1)) {
                    m[i * t_k + j] = 0.0;
                }
            }
            let mask = Array::from_slice(&m, &[1, t_q, t_k], dev)?.try_astype(dt)?.try_broadcast_to(&[b, t_q, t_k])?;
            return Ok((mask, next_buf));
        }
        let k_pool = self.pool_keys(&k_raw, n_pool, rotary_dim, rope_theta, rope_scaling, rope_end)?;
        let q_raw = self.q_proj.forward_with(cur, mm)?.try_astype(Dtype::F32)?.try_reshape(&[b, t_q, self.num_heads, self.head_dim])?;
        let q_idx = q_raw.try_transpose(&[0, 2, 1, 3])?.try_rms_norm(&self.q_norm, self.eps)?.try_rope(cos_q, sin_q, false)?;

        let qk = q_idx.try_matmul(&k_pool.try_transpose(&[0, 1, 3, 2])?)?;
        let hs = qk.try_relu()?.try_binary(&Array::scalar(reference::ops::rsqrt(self.head_dim as f32), dev)?, BinaryOp::Mul)?;
        let mut s_vis = hs.try_slice(1, 0, 1)?.try_reshape(&[b, t_q, n_pool])?;
        for h in 1..self.num_heads {
            s_vis = s_vis.try_binary(&hs.try_slice(1, h, h + 1)?.try_reshape(&[b, t_q, n_pool])?, BinaryOp::Add)?;
        }
        let mut vis_u32 = vec![0u32; t_q * n_pool];
        for i in 0..t_q {
            for bl in 0..((offset + i + 1) / r).min(n_pool) {
                vis_u32[i * n_pool + bl] = 1;
            }
        }
        let vis_cond = Array::from_indices(&vis_u32, &[1, t_q, n_pool], dev)?.try_broadcast_to(&[b, t_q, n_pool])?;
        let ninf = Array::scalar(f32::NEG_INFINITY, dev)?.try_broadcast_to(&[b, t_q, n_pool])?;
        let score = Array::try_where(&vis_cond, &s_vis, &ninf)?;
        Ok((self.expand_topk_mask(&score, &vis_cond, offset, t_k, dt)?, next_buf))
    }
}

/// Query-row tile size for [`sparse_gqa_attention`]: rows are independent, so tiling changes
/// zero bits while keeping `[B, Hkv, Gq, tile, T_k]` score/softmax temporaries bounded and well
/// below `Array`'s `u32::MAX` element limit on long unchunked prefills.
pub const SPARSE_Q_TILE: usize = 256;

/// GQA softmax attention over an explicit `[B, T_q, T_k]` additive selection mask
/// (`0.0` kept, `-inf` masked; docs/FP_CONTRACT_QWEN4.md §3.5).
pub fn sparse_gqa_attention(q: &Array, k: &Array, v: &Array, scale: f32, sel_mask: &Array) -> Result<Array> {
    let (&[b, h, tq, d], &[bk, hkv, tk, dk]) = (q.shape(), k.shape()) else {
        return Err(Error::InvalidArgument(format!("sparse_gqa_attention expects 4-D Q/K/V, got Q {:?}, K {:?}", q.shape(), k.shape())));
    };
    if bk != b || dk != d || v.shape() != [b, hkv, tk, d] || h == 0 || hkv == 0 || !h.is_multiple_of(hkv) || sel_mask.shape() != [b, tq, tk] {
        return Err(Error::InvalidArgument(format!(
            "sparse_gqa_attention shape mismatch: Q {:?}, K {:?}, V {:?}, mask {:?}",
            q.shape(),
            k.shape(),
            v.shape(),
            sel_mask.shape()
        )));
    }
    let gq = h / hkv;
    let (dt, dev) = (q.dtype(), q.device());
    let k5t = k.try_reshape(&[b, hkv, 1, tk, d])?.try_transpose(&[0, 1, 2, 4, 3])?;
    let v5 = v.try_reshape(&[b, hkv, 1, tk, d])?;
    let sc = Array::scalar(scale, dev)?.try_astype(dt)?;
    let run_tile = |q_sub: &Array, m_sub: &Array, sub_q: usize| -> Result<Array> {
        let q5 = q_sub.try_reshape(&[b, hkv, gq, sub_q, d])?;
        let s = q5.try_matmul(&k5t)?.try_binary(&sc, BinaryOp::Mul)?;
        let s = s.try_binary(&m_sub.try_reshape(&[b, 1, 1, sub_q, tk])?, BinaryOp::Add)?;
        s.try_softmax(-1)?.try_matmul(&v5)?.try_reshape(&[b, h, sub_q, d])
    };
    if tq <= SPARSE_Q_TILE {
        return run_tile(q, sel_mask, tq);
    }
    let mut tiles = Vec::with_capacity(tq.div_ceil(SPARSE_Q_TILE));
    let mut start = 0usize;
    while start < tq {
        let end = (start + SPARSE_Q_TILE).min(tq);
        let qs = q.try_slice(2, start, end)?;
        let ms = sel_mask.try_slice(1, start, end)?;
        tiles.push(run_tile(&qs, &ms, end - start)?);
        start = end;
    }
    let refs: Vec<&Array> = tiles.iter().collect();
    Array::try_concatenate(&refs, 2)
}

enum PleBacking {
    HostMap {
        mem: std::sync::Mutex<HostMem>,
        file_len: usize,
        offset: usize,
        ty: GgmlType,
        scale: Option<f32>,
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

impl PleTable {
    /// Open a demand-paged host mapping of `path` pointing at `per_layer_token_embd.weight`.
    pub fn from_mapped_file(path: &Path, offset: usize, rows: usize, cols: usize, ty: GgmlType, scale: Option<f32>) -> Result<PleTable> {
        let bs = ty.block_size();
        if rows == 0 || cols == 0 || bs == 0 || !cols.is_multiple_of(bs) {
            return Err(Error::Format(format!(
                "per_layer_token_embd dimensions [{rows}, {cols}] invalid for {} (block size {bs})",
                ty.name()
            )));
        }
        if ty.dtype().is_none() && crate::GgufFormat::from_ggml_type(ty.id()).is_none() {
            return Err(Error::Unsupported(format!("GGUF per_layer_token_embd type {}", ty.name())));
        }
        let mut file = std::fs::File::open(path).map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
        let (mem, file_len) = match HostMem::map_file(&file) {
            Ok((m, len)) => (m, len),
            Err(Error::Unsupported(_)) => HostMem::read_file(&mut file, 0)?,
            Err(e) => return Err(e),
        };
        let rb = (cols / bs).checked_mul(ty.type_size()).ok_or_else(|| Error::Format("per_layer_token_embd row_bytes overflow".into()))?;
        let end = rows.checked_mul(rb).and_then(|n| offset.checked_add(n)).ok_or_else(|| Error::Format("per_layer_token_embd byte range overflow".into()))?;
        if end > file_len {
            return Err(Error::Format(format!("{}: per_layer_token_embd ends at {end} past file size {file_len}", path.display())));
        }
        Ok(PleTable { backing: PleBacking::HostMap { mem: std::sync::Mutex::new(mem), file_len, offset, ty, scale }, rows, cols })
    }

    /// Construct a host `f32` table `[rows, cols]` (for unit and synthetic parity tests).
    pub fn from_f32(data: Vec<f32>, rows: usize, cols: usize) -> Result<PleTable> {
        if rows.checked_mul(cols) != Some(data.len()) {
            return Err(Error::InvalidArgument(format!("PleTable::from_f32: {} values != {rows}x{cols}", data.len())));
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
    /// (docs/FP_CONTRACT_QWEN4.md §4.1–4.2).
    pub fn gather(&self, prev: &[u32], tokens: &[u32], b: usize, cfg: &PleConfig, dt: Dtype, dev: Device) -> Result<Array> {
        if b == 0 || tokens.is_empty() || !tokens.len().is_multiple_of(b) {
            return Err(Error::InvalidArgument(format!("PleTable::gather: tokens len {} must be positive and divisible by batch {b}", tokens.len())));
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
        let mut vals = Vec::with_capacity(total * self.cols);
        match &self.backing {
            PleBacking::Dense(data) => {
                for &r in &row_ids {
                    vals.extend_from_slice(&data[r * self.cols..(r + 1) * self.cols]);
                }
            }
            PleBacking::HostMap { mem, file_len, offset, ty, scale } => {
                let guard = mem.lock().map_err(|_| Error::Internal("PleTable HostMap lock poisoned".into()))?;
                let bytes = &guard.as_slice::<u8>()[..*file_len];
                let rb = self.cols / ty.block_size() * ty.type_size();
                match ty.dtype() {
                    Some(Dtype::F32) => {
                        for &r in &row_ids {
                            let s = &bytes[offset + r * rb..offset + (r + 1) * rb];
                            vals.extend(s.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)));
                        }
                    }
                    Some(Dtype::F16) => {
                        for &r in &row_ids {
                            let s = &bytes[offset + r * rb..offset + (r + 1) * rb];
                            vals.extend(s.as_chunks::<2>().0.iter().map(|&c| reference::fp::f16_to_f32(u16::from_le_bytes(c))));
                        }
                    }
                    Some(Dtype::BF16) => {
                        for &r in &row_ids {
                            let s = &bytes[offset + r * rb..offset + (r + 1) * rb];
                            vals.extend(s.as_chunks::<2>().0.iter().map(|&c| f32::from_bits(u32::from(u16::from_le_bytes(c)) << 16)));
                        }
                    }
                    _ => {
                        let fmt = crate::GgufFormat::from_ggml_type(ty.id()).ok_or_else(|| Error::Unsupported(format!("PLE type {}", ty.name())))?;
                        let mut raw = Vec::with_capacity(total * rb);
                        for &r in &row_ids {
                            raw.extend_from_slice(&bytes[offset + r * rb..offset + (r + 1) * rb]);
                        }
                        let planes = reference::gguf::repack(fmt, &raw, total, self.cols).map_err(Error::Format)?;
                        for ri in 0..total {
                            for c in 0..self.cols {
                                vals.push(reference::gguf::dequant_f32(fmt, &planes, self.cols, ri, c));
                            }
                        }
                    }
                }
                if let Some(sc) = *scale {
                    for v in &mut vals {
                        *v = reference::ops::mul(*v, sc);
                    }
                }
            }
        }
        let shape = [b, t, cfg.n_heads() * self.cols];
        match dt {
            Dtype::F32 => Array::from_slice(&vals, &shape, dev),
            Dtype::F16 | Dtype::BF16 => {
                let rdt = if dt == Dtype::F16 { reference::dtype::Dtype::F16 } else { reference::dtype::Dtype::BF16 };
                let bits: Vec<u16> = vals.into_iter().map(|v| rdt.store(v) as u16).collect();
                Array::from_bits16(&bits, &shape, dt, dev)
            }
            _ => Err(Error::InvalidArgument(format!("PLE gather requires float dtype, got {dt:?}"))),
        }
    }
}

/// Per-layer PLE injection block on the designated recurrent layer (docs/FP_CONTRACT_QWEN4.md §4.3).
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

    pub fn forward_with(&self, res_hc: &Array, ple_emb: &Array, prev_conv: Option<&Array>, mm: crate::MatmulImpl) -> Result<(Array, Array)> {
        let &[b, t, hc, d] = res_hc.shape() else {
            return Err(Error::InvalidArgument(format!("PleLayer expects [B, T, Hc, D], got {:?}", res_hc.shape())));
        };
        let (dt, dev) = (res_hc.dtype(), res_hc.device());
        let hc_dim = hc * d;
        let key = grouped_rms_norm(&self.key.forward_with(ple_emb, mm)?.try_reshape(&[b, t, hc, d])?, &self.norm_key, self.eps)?;
        let val = self.value.forward_with(ple_emb, mm)?;
        let query = grouped_rms_norm(res_hc, &self.norm_query, self.eps)?;
        let scale = Array::scalar(reference::ops::rsqrt(d as f32), dev)?.try_astype(dt)?;
        let s = key.try_binary(&query, BinaryOp::Mul)?.try_sum_axes(&[-1], true)?.try_binary(&scale, BinaryOp::Mul)?;
        let zero = Array::scalar(0.0, dev)?.try_astype(dt)?;
        let one = Array::scalar(1.0, dev)?.try_astype(dt)?;
        let neg_one = Array::scalar(-1.0, dev)?.try_astype(dt)?;
        let floor = Array::scalar(1e-6, dev)?.try_astype(dt)?;
        let mag = s.try_abs()?.try_binary(&floor, BinaryOp::Maximum)?.try_sqrt()?;
        let neg_or_zero = Array::try_where(&s.try_compare(&zero, CompareOp::Lt)?, &neg_one, &zero)?;
        let sgn = Array::try_where(&s.try_compare(&zero, CompareOp::Gt)?, &one, &neg_or_zero)?;
        let gate = sigmoid_f32(&sgn.try_binary(&mag, BinaryOp::Mul)?.try_astype(Dtype::F32)?)?.try_astype(dt)?;
        let gated = val.try_reshape(&[b, t, 1, d])?.try_binary(&gate, BinaryOp::Mul)?;
        let normed = grouped_rms_norm(&gated, &self.norm_conv, self.eps)?.try_reshape(&[b, t, hc_dim])?;

        let hist = self.conv_kernel.saturating_sub(1) * self.ngram_size;
        let padded = if hist == 0 {
            normed.clone()
        } else {
            let zero_h;
            let h0 = match prev_conv {
                Some(p) => p,
                None => {
                    zero_h = Array::scalar(0.0, dev)?.try_astype(dt)?.try_broadcast_to(&[b, hist, hc_dim])?.try_contiguous()?;
                    &zero_h
                }
            };
            Array::try_concatenate(&[h0, &normed], 1)?
        };
        let rows: Vec<Array> = (0..self.conv_kernel)
            .map(|k| padded.try_slice(1, k * self.ngram_size, k * self.ngram_size + t))
            .collect::<Result<_>>()?;
        let conv_raw = conv_of_rows(&rows, &self.conv_taps, dt)?;
        let conv_out = silu_f32(&conv_raw.try_astype(Dtype::F32)?)?.try_astype(dt)?.try_reshape(&[b, t, hc, d])?;
        let next_hist = if hist == 0 {
            Array::scalar(0.0, dev)?.try_astype(dt)?.try_broadcast_to(&[b, 0, hc_dim])?
        } else {
            padded.try_slice(1, t, t + hist)?.try_copy()?
        };
        let delta = gated.try_binary(&conv_out, BinaryOp::Add)?;
        Ok((res_hc.try_binary(&delta, BinaryOp::Add)?, next_hist))
    }
}

/// Per-block Qwen4 components paired with `LlamaModel::layers[i]`.
pub struct Qwen4Layer {
    pub hc_attn: HcMixer,
    pub hc_ffn: HcMixer,
    pub indexer: Option<QsaIndexer>,
    pub ple: Option<PleLayer>,
}

/// Extra Qwen4 modules attached to [`LlamaModel`].
pub struct Qwen4Extra {
    pub config: Qwen4Config,
    pub layers: Vec<Qwen4Layer>,
    pub head_hc: HcMixer,
    pub ple_table: Option<PleTable>,
}

pub(crate) fn append_kv_4d(buf: Option<&Array>, new_rows: &Array, offset: usize, target: usize) -> Result<Array> {
    let (b_sz, hkv, t, d, dt, dev) = (
        new_rows.shape()[0],
        new_rows.shape()[1],
        new_rows.shape()[2],
        new_rows.shape()[3],
        new_rows.dtype(),
        new_rows.device(),
    );
    let need = offset + t;
    match buf {
        Some(b) if b.shape()[2] >= target => Array::try_write_slice(b, new_rows, 2, offset),
        _ => {
            let zero = Array::scalar(0.0, dev)?.try_astype(dt)?;
            let old = buf.map_or(0, |b| offset.min(b.shape()[2]));
            let mut parts = vec![];
            if let Some(b) = buf.filter(|_| old > 0) {
                parts.push(b.try_slice(2, 0, old)?);
            }
            parts.push(new_rows.clone());
            if target > need {
                parts.push(zero.try_broadcast_to(&[b_sz, hkv, target - need, d])?);
            }
            let refs: Vec<&Array> = parts.iter().collect();
            Array::try_concatenate(&refs, 2)
        }
    }
}

/// Qwen4 multi-stream decoder forward returning post-`output_hc` `[b * T, hidden_size]`.
pub(crate) fn forward_hidden(
    model: &LlamaModel,
    q4: &Qwen4Extra,
    tokens: &[u32],
    b: usize,
    cache: Option<&mut KvCache>,
    rope_len: Option<u64>,
) -> Result<Array> {
    if model.steer.is_some() {
        return Err(Error::Unsupported("residual steering on Qwen4 multi-stream hyper-connection models is not supported".into()));
    }
    if model.attn_impl == AttnImpl::Flash {
        return Err(Error::Unsupported("Qwen4 lightning-indexer sparse attention (QSA) uses its own sparse block mask and does not support AttnImpl::Flash".into()));
    }
    if b == 0 || tokens.is_empty() || !tokens.len().is_multiple_of(b) {
        return Err(Error::InvalidArgument(format!("Qwen4 forward: tokens len {} must be positive and divisible by batch {b}", tokens.len())));
    }
    if let Some(c) = cache.as_deref() {
        if c.poisoned {
            return Err(Error::Unsupported("this KV cache was left inconsistent by a failed forward whose rollback also failed: start a new cache".into()));
        }
        if c.config().window.is_some() || c.config().quant.is_some() {
            return Err(Error::Unsupported("Qwen4 lightning-indexer sparse attention (QSA) does not support sliding-window or quantised KV cache modes".into()));
        }
    }
    let c = &model.config;
    let t = tokens.len() / b;
    let n = model.layers.len();
    let offset = cache.as_deref().map_or(0, KvCache::len);
    let dev = model.device;
    let off32 = u32::try_from(offset).map_err(|_| Error::Unsupported("context beyond 2^32 tokens".into()))?;
    let rotary = c.hybrid.as_ref().map_or(c.head_dim, |h| h.rotary_dim);
    let end = rope_len.unwrap_or((offset + t) as u64);
    let (cos, sin) = crate::rope::scaled_tables(off32, t, rotary, c.rope_theta, &c.rope_scaling, end, dev)?;
    let scale = 1.0 / (c.head_dim as f32).sqrt();
    let causal_mask = AttnMask::Causal { offset: off32, window: 0 };

    let emb = model.embed.forward(tokens, dev)?;
    let dt = emb.dtype();
    let hc = q4.config.hc_count;
    let mut res_hc = emb.try_reshape(&[b, t, 1, c.hidden_size])?.try_broadcast_to(&[b, t, hc, c.hidden_size])?.try_contiguous()?;

    let ple_emb = match (&q4.config.ple, &q4.ple_table) {
        (Some(pc), Some(tbl)) => {
            let prev = cache.as_deref().map_or(&[][..], |ca| ca.qwen4_prev_tokens.as_slice());
            Some(tbl.gather(prev, tokens, b, pc, dt, dev)?)
        }
        (Some(_), None) => return Err(Error::Format("Qwen4 PLE configured without per_layer_token_embd".into())),
        _ => None,
    };

    let mut new_kv = Vec::with_capacity(n);
    let mut new_lin = Vec::with_capacity(n);
    let mut new_idx_k = Vec::with_capacity(n);
    let mut new_ple_conv = Vec::with_capacity(n);

    for (i, (layer, ql)) in model.layers.iter().zip(&q4.layers).enumerate() {
        let lora = |m: crate::lora::Module| model.adapter.as_ref().and_then(|ad| ad.get(i, m));
        use crate::lora::Module as M;

        if let Some(ple) = &ql.ple {
            let pe = ple_emb.as_ref().ok_or_else(|| Error::Internal("PLE layer without gathered embeddings".into()))?;
            let prev_c = cache.as_deref().and_then(|ca| ca.qwen4_ple_conv.get(i).and_then(Option::as_ref));
            let (r1, next_c) = ple.forward_with(&res_hc, pe, prev_c, model.matmul_impl)?;
            res_hc = r1;
            new_ple_conv.push(Some(next_c));
        } else {
            new_ple_conv.push(None);
        }

        let (h_attn, inj_attn) = ql.hc_attn.forward_with(&res_hc, model.matmul_impl)?;
        let inj_attn = inj_attn.ok_or_else(|| Error::Internal("layer hc_attn missing inject".into()))?;

        let y_attn = match &layer.mixer {
            Mixer::Linear(la) => {
                let prev = cache.as_deref().and_then(|ca| ca.linear_state(i)).cloned();
                let ads = [M::InProjQkv, M::InProjZ, M::InProjB, M::InProjA, M::OutProj].map(lora);
                let (y, st) = la.forward_adapted_with(&h_attn, prev.as_ref(), &ads, model.matmul_impl)?;
                new_kv.push(None);
                new_lin.push(Some(st));
                new_idx_k.push(None);
                y
            }
            Mixer::Attention(a) => {
                let (sel_mask, idx_buf) = match &ql.indexer {
                    Some(idx) => {
                        let prev_ik = cache.as_deref().and_then(|ca| ca.qwen4_idx_k.get(i).and_then(Option::as_ref));
                        let ccfg = cache.as_deref().map(KvCache::config);
                        let (m, ib) = idx.selection_mask_with(&h_attn, prev_ik, ccfg, offset, &cos, &sin, rotary, c.rope_theta, &c.rope_scaling, end, model.matmul_impl)?;
                        (Some(m), ib)
                    }
                    None => (None, None),
                };
                let qkv = crate::lora::adapt_all(a.qkv.forward_with(&h_attn, model.matmul_impl)?, &h_attn, &[lora(M::Q), lora(M::K), lora(M::V)])?;
                let [yq, yk, yv] = qkv.as_slice() else { return Err(Error::Internal("qkv yields three outputs".into())) };
                let (yq, gate) = if a.output_gate {
                    let qg = yq.try_reshape(&[b, t, c.num_heads, 2 * c.head_dim])?;
                    let gate = qg.try_slice(-1, c.head_dim, 2 * c.head_dim)?.try_reshape(&[b, t, c.num_heads * c.head_dim])?;
                    (qg.try_slice(-1, 0, c.head_dim)?, Some(gate))
                } else {
                    (yq.clone(), None)
                };
                let heads = |y: &Array, nh: usize, norm: &Option<RmsNorm>| -> Result<Array> {
                    let y = y.try_reshape(&[b, t, nh, c.head_dim])?.try_transpose(&[0, 2, 1, 3])?;
                    match norm {
                        Some(nm) => nm.forward(&y),
                        None => Ok(y),
                    }
                };
                let q = heads(&yq, c.num_heads, &a.q_norm)?.try_rope(&cos, &sin, false)?;
                let k = heads(yk, c.num_kv_heads, &a.k_norm)?.try_rope(&cos, &sin, false)?;
                let v = heads(yv, c.num_kv_heads, &None)?;
                let o = match cache.as_deref() {
                    None => match &sel_mask {
                        Some(sm) => sparse_gqa_attention(&q, &k, &v, scale, sm)?,
                        None => AttnImpl::Exact.attend(&q, &k, &v, scale, causal_mask)?,
                    },
                    Some(ca) => {
                        let need = offset + t;
                        let target = ca.config().rows_at(need);
                        let (kn, vn) = (ca.store_rows(&k)?, ca.store_rows(&v)?);
                        let (pk, pv) = ca.stores(i).map_or((None, None), |(ak, av)| (Some(ak), Some(av)));
                        let (kb, vb) = (append_kv_4d(pk, &kn, offset, target)?, append_kv_4d(pv, &vn, offset, target)?);
                        let ku = crate::kvcache::store::widened(&kb.try_slice(2, 0, need)?, q.dtype())?;
                        let vu = crate::kvcache::store::widened(&vb.try_slice(2, 0, need)?, q.dtype())?;
                        new_kv.push(Some((kb, vb)));
                        new_lin.push(None);
                        match &sel_mask {
                            Some(sm) => sparse_gqa_attention(&q, &ku, &vu, scale, sm)?,
                            None => AttnImpl::Exact.attend(&q, &ku, &vu, scale, causal_mask)?,
                        }
                    }
                };
                new_idx_k.push(idx_buf);
                let o = o.try_transpose(&[0, 2, 1, 3])?.try_reshape(&[b, t, c.num_heads * c.head_dim])?;
                let o = match &gate {
                    Some(g) => o.try_binary(&sigmoid_f32(&g.try_astype(Dtype::F32)?)?.try_astype(o.dtype())?, BinaryOp::Mul)?,
                    None => o,
                };
                let [yo] = crate::lora::adapt_all(vec![a.o.forward_with(&o, model.matmul_impl)?], &o, &[lora(M::O)])?.try_into().map_err(|_| Error::Internal("o yields one output".into()))?;
                yo
            }
        };
        res_hc = hc_combine(&res_hc, &y_attn, &inj_attn)?;

        let (h_ffn, inj_ffn) = ql.hc_ffn.forward_with(&res_hc, model.matmul_impl)?;
        let inj_ffn = inj_ffn.ok_or_else(|| Error::Internal("layer hc_ffn missing inject".into()))?;
        let y_ffn = crate::lora::feed_forward(model, i, layer, &h_ffn)?;
        res_hc = hc_combine(&res_hc, &y_ffn, &inj_ffn)?;
    }

    let (head_out, _) = q4.head_hc.forward_with(&res_hc, model.matmul_impl)?;
    if let Some(ca) = cache {
        let hist_toks = q4.config.ple.as_ref().map_or(0, |p| p.ngram_size.saturating_sub(1));
        ca.commit_qwen4(new_kv, new_lin, new_idx_k, new_ple_conv, tokens, hist_toks);
    }
    head_out.try_reshape(&[b * t, c.hidden_size])
}

/// Adjust `KvEstimate` for Qwen4's cached QSA raw indexer keys, PLE dilated conv window,
/// checkpoint rollback clone, and tiled `sparse_gqa_attention` temporaries.
#[allow(clippy::too_many_arguments)]
pub(crate) fn adjust_kv_estimate(
    est: &mut crate::kvcache::KvEstimate,
    q4: &Qwen4Extra,
    c: &crate::nn::Config,
    dt: Dtype,
    prompt: usize,
    context: usize,
    config: &KvCacheConfig,
    usage: crate::kvcache::KvUse,
) {
    let bucket = crate::alloc::bucket;
    let rows = config.rows_at(context);
    let call = if usage == crate::kvcache::KvUse::MultiTurn { prompt.max(context.saturating_sub(prompt)) } else { prompt };
    let t_call = config.chunk().map_or(call, |ch| ch.min(call)).max(1);
    let tile_q = t_call.min(SPARSE_Q_TILE);
    let first_rows = config.rows_at(config.chunk().map_or(prompt, |ch| ch.min(prompt)).max(1));
    let grew = rows > first_rows;
    let prev_rows = if grew { (rows / 2).max(first_rows) } else { 0 };

    let mut has_qsa = false;
    for (i, ql) in q4.layers.iter().enumerate() {
        if let Some(idx) = &ql.indexer {
            has_qsa = true;
            let row_b = idx.head_dim.saturating_mul(4);
            est.bytes_per_token = est.bytes_per_token.saturating_add(row_b);
            est.bytes = est.bytes.saturating_add(bucket(rows.saturating_mul(row_b)));
            if grew {
                est.growth_bytes = est.growth_bytes.saturating_add(bucket(prev_rows.saturating_mul(row_b)));
            }
        }
        if ql.ple.is_some()
            && let Some(pc) = q4.config.ple.as_ref().filter(|p| p.layer == i)
        {
            let hc_dim = ql.hc_attn.norm_w.size();
            let ple_b = bucket(pc.hist_rows().saturating_mul(hc_dim).saturating_mul(dt.size()));
            est.bytes = est.bytes.saturating_add(ple_b);
            if usage == crate::kvcache::KvUse::MultiTurn {
                est.checkpoint_bytes = est.checkpoint_bytes.saturating_add(ple_b);
            }
        }
    }
    if has_qsa && context > 0 {
        let store_dt = config.store_dt(dt);
        let widen_kv = if store_dt != dt {
            2usize.saturating_mul(bucket(c.num_kv_heads.saturating_mul(context).saturating_mul(c.head_dim).saturating_mul(dt.size())))
        } else {
            0
        };
        let mask_b = bucket(tile_q.saturating_mul(context).saturating_mul(dt.size()));
        let scores_b = 2usize.saturating_mul(bucket(c.num_heads.saturating_mul(tile_q).saturating_mul(context).saturating_mul(dt.size())));
        let qsa_scratch = widen_kv.saturating_add(mask_b).saturating_add(scores_b);
        if qsa_scratch > est.attention_scratch_bytes {
            est.attention_scratch_bytes = qsa_scratch;
        }
    }
    est.peak_bytes = est
        .bytes
        .saturating_add(est.growth_bytes)
        .saturating_add(est.checkpoint_bytes)
        .saturating_add(est.transient_bytes)
        .saturating_add(est.attention_scratch_bytes);
}
