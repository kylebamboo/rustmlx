//! GLM-5 / GLM-5.3 (`Glm5Next`) Multi-Token Prediction (`blk.{L+m}.nextn`) head and stateless
//! DSA + compressed-latent MLA KV / KPool indexer cache.
//!
//! Supports both collapsed single-stream (`hnorm: [D]`) and 4-stream mHC (`hnorm: [H_c, D]`)
//! residual attachment, and wires [`DsaIndexShareCache::with_mtp_sharing`] so repeated runs of
//! the same block within one draft chain reuse its first run's DSA top-k indices when
//! `index_share_for_mtp_iteration` is set. Verified positions always run the block's own indexer.
//! With single-stream `hnorm`, block 0 reads the main model's hidden after the final
//! `output_norm`; deeper blocks and chained steps read the previous module's head-normed output.

use super::model::{Glm5Config, Glm5DsaBlock};
use super::{DsaIndexShareCache, dsa_sparse_mla};
use crate::grammar::{GrammarDraftProbe, VocabByteTrie};
use crate::kvcache::KvCacheConfig;
use crate::mtp::DraftSampling;
use crate::mtp::cascade::{self, CascadeKv, CascadeMeta, ProposeArgs};
use crate::nn::{FeedForward, Linear, LlamaModel, RmsNorm};
use crate::{Array, BinaryOp, Dtype, Error, Result};

/// Default MTP draft depth for `Glm5Next` checkpoints (`M = K + 1 <= 4`).
pub const GLM5_MTP_DEFAULT_K: usize = 3;

/// Residual normalization before `eh_proj`: either single-stream `[D]` or multi-stream mHC `[H_c, D]`.
pub enum Glm5MtpHnorm {
    Single(RmsNorm),
    MultiStream { weight: Array, eps: f32 },
}

impl Glm5MtpHnorm {
    pub fn forward(&self, h: &Array) -> Result<Array> {
        match self {
            Self::Single(norm) => norm.forward(h),
            Self::MultiStream { weight, eps } => {
                // h: [B, T, H_c, D] (or [B, T, D] on chained MTP steps -> broadcast across H_c),
                // weight: [H_c, D] -> per-stream RMSNorm then mean collapse [B, T, D].
                let hc = weight.shape()[0];
                let d = weight.shape()[1];
                let h4 = match h.shape() {
                    &[_b, _t, h_in, d_in] if h_in == hc && d_in == d => h.clone(),
                    &[b, t, d_in] if d_in == d => h
                        .try_reshape(&[b, t, 1, d])?
                        .try_broadcast_to(&[b, t, hc, d])?,
                    other => {
                        return Err(Error::InvalidArgument(format!(
                            "Glm5MtpHnorm::MultiStream expects [B, T, {hc}, {d}] or [B, T, {d}], got {other:?}"
                        )));
                    }
                };
                let dt = h4.dtype();
                let x32 = h4.try_astype(Dtype::F32)?;
                let ms = x32.try_binary(&x32, BinaryOp::Mul)?.try_mean_axes(&[-1], true)?;
                let inv = ms
                    .try_binary(&Array::scalar(*eps, h.device())?, BinaryOp::Add)?
                    .try_rsqrt()?;
                let w = weight.try_reshape(&[1, 1, hc, d])?.try_astype(Dtype::F32)?;
                let normed = x32
                    .try_binary(&inv, BinaryOp::Mul)?
                    .try_binary(&w, BinaryOp::Mul)?;
                normed.try_mean_axes(&[2], false)?.try_astype(dt)
            }
        }
    }

    pub fn is_multi_stream(&self) -> bool {
        matches!(self, Self::MultiStream { .. })
    }
}

/// One `Glm5Next` Multi-Token Prediction module (`blk.{L + m}`).
pub struct Glm5MtpBlock {
    pub enorm: RmsNorm,
    pub hnorm: Glm5MtpHnorm,
    pub eh_proj: Linear,
    pub input_norm: RmsNorm,
    pub dsa: Glm5DsaBlock,
    pub post_attn_norm: RmsNorm,
    pub mlp: FeedForward,
    pub head_norm: Option<RmsNorm>,
    pub head_proj: Option<Linear>,
}

/// One or more sequential `Glm5Next` MTP modules (`nextn_predict_layers >= 1`).
pub struct Glm5MtpHead {
    pub blocks: Vec<Glm5MtpBlock>,
}

impl Glm5MtpHead {
    pub fn uses_multi_stream_hnorm(&self) -> bool {
        self.blocks.first().is_some_and(|b| b.hnorm.is_multi_stream())
    }
}

/// Stateless compressed-latent MLA + DSA KPool indexer cache for [`Glm5MtpHead`].
#[derive(Clone)]
pub struct Glm5MtpState {
    pub(super) config: KvCacheConfig,
    pub(super) mla_kv: Vec<Option<Array>>,
    pub(super) idx_k: Vec<Option<Array>>,
    pub(super) idx_pool: Vec<Option<Array>>,
    /// Per-block lengths and carried hidden rows (`meta.lens[0]` is the primary `len()`).
    pub(super) meta: CascadeMeta,
}

impl Glm5MtpState {
    pub fn new(config: KvCacheConfig, num_blocks: usize) -> Self {
        let meta = CascadeMeta::new(num_blocks);
        let n = meta.num_blocks();
        Self { config, mla_kv: vec![None; n], idx_k: vec![None; n], idx_pool: vec![None; n], meta }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.meta.lens[0]
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Rows held by each MTP block (block `m` holds `len() - m` once its cascade is complete).
    pub fn block_lens(&self) -> &[usize] {
        &self.meta.lens
    }

    /// Block `m`'s active latent KV rows `[1, 1, len_m, d_c + d_r]` (`None` when empty).
    pub fn block_kv(&self, m: usize) -> Option<Array> {
        let l = *self.meta.lens.get(m)?;
        self.mla_kv.get(m)?.as_ref().filter(|_| l > 0).and_then(|kv| kv.try_slice(2, 0, l).ok())
    }

    pub fn clear(&mut self) {
        self.mla_kv.fill(None);
        self.idx_k.fill(None);
        self.idx_pool.fill(None);
        self.meta.clear();
    }

    pub fn truncate(&mut self, keep: usize) {
        if keep == 0 {
            self.clear();
            return;
        }
        let target = self.meta.truncate_targets(keep);
        self.rewind_kv(&target);
    }

    pub(crate) fn needs_rebuild(&self) -> bool {
        !self.meta.deep_valid
    }

    pub(crate) fn num_blocks(&self) -> usize {
        self.meta.num_blocks()
    }

    /// See [`CascadeMeta::rebuild_targets`].
    pub(crate) fn rewind_for_rebuild(&mut self, start: usize) -> bool {
        match self.meta.rebuild_targets(start) {
            Some(target) => {
                self.rewind_kv(&target);
                true
            }
            None => false,
        }
    }

    pub fn arrays(&self) -> Vec<&Array> {
        self.mla_kv
            .iter()
            .flatten()
            .chain(self.idx_k.iter().flatten())
            .chain(self.idx_pool.iter().flatten())
            .chain(self.meta.carries())
            .collect()
    }

    pub(crate) fn write_state<W: std::io::Write>(
        &self,
        w: &mut crate::kvcache::persist::StateWriter<W>,
    ) -> Result<()> {
        w.usize(self.mla_kv.len())?;
        for m in 0..self.mla_kv.len() {
            w.usize(self.meta.lens[m])?;
            w.array(self.mla_kv[m].as_ref(), None)?;
            w.array(self.idx_k[m].as_ref(), None)?;
            w.array(self.idx_pool[m].as_ref(), None)?;
        }
        self.meta.write_state(w)
    }

    pub(crate) fn read_state<R: std::io::Read>(
        config: KvCacheConfig,
        r: &mut crate::kvcache::persist::StateReader<R>,
        device: crate::Device,
    ) -> Result<Self> {
        let n = r.usize()?;
        if n == 0 {
            return Err(Error::Format("GLM-5 MTP state with zero blocks".into()));
        }
        let mut mla_kv = Vec::with_capacity(n);
        let mut idx_k = Vec::with_capacity(n);
        let mut idx_pool = Vec::with_capacity(n);
        let mut lens = Vec::with_capacity(n);
        for _ in 0..n {
            lens.push(r.usize()?);
            mla_kv.push(r.array(device)?);
            idx_k.push(r.array(device)?);
            idx_pool.push(r.array(device)?);
        }
        let meta = CascadeMeta::read_state(lens, r, device)?;
        Ok(Self { config, mla_kv, idx_k, idx_pool, meta })
    }
}

impl CascadeKv for Glm5MtpState {
    fn meta(&self) -> &CascadeMeta {
        &self.meta
    }

    fn meta_mut(&mut self) -> &mut CascadeMeta {
        &mut self.meta
    }

    fn rewind_kv(&mut self, lens: &[usize]) {
        for (m, &target) in lens.iter().enumerate().take(self.mla_kv.len()) {
            if target == 0 {
                self.mla_kv[m] = None;
                self.idx_k[m] = None;
                self.idx_pool[m] = None;
                self.meta.lens[m] = 0;
            } else if target < self.meta.lens[m] {
                if let Some(ref ik) = self.idx_k[m]
                    && let Ok(sliced) = ik.try_slice(1, 0, target)
                {
                    self.idx_k[m] = Some(sliced);
                }
                self.idx_pool[m] = None;
                self.meta.lens[m] = target;
            }
        }
    }

    fn arrays(&self) -> Vec<&Array> {
        Glm5MtpState::arrays(self)
    }
}

fn append_mla_kv(
    prev: Option<&Array>,
    z_new: &Array,
    offset: usize,
    store_dt: Dtype,
) -> Result<(Array, Array)> {
    let &[_b, _h, t, _dk] = z_new.shape() else {
        return Err(Error::Internal("Glm5Mtp: z_new not 4-D".into()));
    };
    let z_store = if z_new.dtype() != store_dt {
        z_new.try_astype(store_dt)?
    } else {
        z_new.clone()
    };
    let need = offset + t;
    let target = need.next_power_of_two().max(64);
    let buf = crate::qwen4::append_kv_4d(prev, &z_store, offset, target)?;
    let active = buf.try_slice(2, 0, need)?;
    Ok((active, buf))
}

impl Glm5MtpBlock {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_step(
        &self,
        model: &LlamaModel,
        cfg: &Glm5Config,
        h_prev: &Array,
        next_tokens: &[u32],
        state: Option<(&mut Glm5MtpState, usize)>,
        share_cache: Option<(&mut DsaIndexShareCache, usize)>,
        compute_logits: bool,
    ) -> Result<(Array, Option<Array>)> {
        let (b, t, d) = match h_prev.shape() {
            &[b, t, d] => (b, t, d),
            &[b, t, _hc, d] => (b, t, d),
            other => {
                return Err(Error::InvalidArgument(format!(
                    "Glm5MtpBlock expects h_prev [B, T, D] or [B, T, H_c, D], got {other:?}"
                )));
            }
        };
        if next_tokens.len() != b * t {
            return Err(Error::InvalidArgument(format!(
                "Glm5MtpBlock: next_tokens len {} != B * T ({})",
                next_tokens.len(),
                b * t
            )));
        }
        let dev = model.device;
        let c = &model.config;
        let dc = &cfg.mla;
        let mm = model.effective_matmul();
        let fast = model.exec_mode == crate::ExecMode::Fast;
        let offset = state.as_ref().map_or(0, |(st, idx)| st.meta.lens[*idx]);
        let off32 = u32::try_from(offset)
            .map_err(|_| Error::Unsupported("Glm5 MTP context beyond 2^32 tokens".into()))?;
        let end = (offset + t) as u64;
        let (cos, sin) = crate::rope::scaled_tables(
            off32,
            t,
            dc.qk_rope_head_dim,
            c.rope_theta,
            &c.rope_scaling,
            end,
            dev,
        )?;

        // 1. Fuse [enorm(embed(next_tok)) || hnorm(h_prev)] -> eh_proj -> [B, T, D].
        let emb = model.embed.forward(next_tokens, dev)?.try_reshape(&[b, t, d])?;
        let e_norm = self.enorm.forward(&emb)?;
        let h_norm = self.hnorm.forward(h_prev)?;
        let eh = Array::try_concatenate(&[&e_norm, &h_norm], 2)?;
        let mut x = self.eh_proj.forward_with(&eh, mm)?;

        // 2. DSA / MLA attention + dense/MoE FFN.
        let h_in = self.input_norm.forward(&x)?;
        let h = dc.num_heads;
        let (d_nope, d_r, d_c, d_v) = (
            dc.qk_nope_head_dim,
            dc.qk_rope_head_dim,
            dc.kv_lora_rank,
            dc.v_head_dim,
        );
        let q_raw = self
            .dsa
            .q_proj
            .forward_with(&h_in, mm)?
            .try_reshape(&[b, t, h, d_nope + d_r])?
            .try_transpose(&[0, 2, 1, 3])?;
        let q_nope = q_raw.try_slice(3, 0, d_nope)?;
        let q_pe = q_raw
            .try_slice(3, d_nope, d_nope + d_r)?
            .try_rope(&cos, &sin, dc.rope_traditional)?;
        let q_abs = mm.matmul(&q_nope, &self.dsa.w_uk.try_reshape(&[1, h, d_nope, d_c])?)?;
        let q_lat = Array::try_concatenate(&[&q_abs, &q_pe], 3)?;

        let kv_raw = self.dsa.kv_a.forward_with(&h_in, mm)?;
        let c_kv = self
            .dsa
            .kv_a_norm
            .forward(&kv_raw.try_slice(2, 0, d_c)?)?
            .try_reshape(&[b, 1, t, d_c])?;
        let k_pe = kv_raw
            .try_slice(2, d_c, d_c + d_r)?
            .try_reshape(&[b, 1, t, d_r])?
            .try_rope(&cos, &sin, dc.rope_traditional)?;
        let z_new = Array::try_concatenate(&[&c_kv, &k_pe], 3)?;

        let mut state_slot = state;
        let kv_active = match state_slot.as_mut() {
            Some((st, idx)) => {
                let store_dt = st.config.store_dt(z_new.dtype());
                let (active, buf) = append_mla_kv(st.mla_kv[*idx].as_ref(), &z_new, offset, store_dt)?;
                st.mla_kv[*idx] = Some(buf);
                st.meta.lens[*idx] = offset + t;
                if active.dtype() != q_lat.dtype() {
                    active.try_astype(q_lat.dtype())?
                } else {
                    active
                }
            }
            None => z_new,
        };

        let o_lat = if let Some(indexer) = &self.dsa.indexer {
            let mut sc = share_cache;
            let cached_idx = match (self.dsa.share_group, sc.as_ref()) {
                (Some(gid), Some((cache, mtp_iter))) => cache
                    .get_for_mtp(gid, *mtp_iter)
                    .and_then(|ti| match ti.shape() {
                        // Reuse the last `t` query rows of an earlier (possibly longer) run.
                        &[_, rows, _] if rows >= t => ti.try_slice(1, rows - t, rows).ok(),
                        _ => None,
                    }),
                _ => None,
            };
            let topk_idx = match cached_idx {
                Some(ti) => ti,
                None => {
                    let prev_k = state_slot
                        .as_ref()
                        .and_then(|(st, idx)| st.idx_k[*idx].as_ref());
                    let (ti, k_all, k_pool) = indexer.select_for_mtp(
                        &h_in,
                        prev_k,
                        offset,
                        c.rope_theta,
                        &c.rope_scaling,
                        end,
                        mm,
                    )?;
                    if let Some((st, idx)) = state_slot.as_mut() {
                        st.idx_k[*idx] = Some(k_all);
                        st.idx_pool[*idx] = k_pool;
                    }
                    if let (Some(gid), Some((cache, mtp_iter))) = (self.dsa.share_group, sc.as_mut())
                    {
                        cache.insert_for_mtp(gid, *mtp_iter, ti.clone());
                    }
                    ti
                }
            };
            dsa_sparse_mla(&q_lat, &kv_active, &topk_idx, d_c, dc.attn_scale, offset, true)?
        } else if fast {
            q_lat.try_fast_mla_attention(&kv_active, d_c, dc.attn_scale, offset, true)?
        } else {
            q_lat.try_mla_attention(&kv_active, d_c, dc.attn_scale, offset, true)?
        };

        let o_h = mm.matmul(&o_lat, &self.dsa.w_uv.try_reshape(&[1, h, d_c, d_v])?)?;
        let o_flat = o_h.try_transpose(&[0, 2, 1, 3])?.try_reshape(&[b, t, h * d_v])?;
        let yo = self.dsa.o_proj.forward_with(&o_flat, mm)?;
        x = x.try_binary(&yo, BinaryOp::Add)?;

        let yd = self.mlp.forward_with(&self.post_attn_norm.forward(&x)?, mm)?;
        x = x.try_binary(&yd, BinaryOp::Add)?;

        // 3. Head norm: the normed hidden feeds the next MTP depth and the shared LM head.
        let x_2d = x.try_reshape(&[b * t, d])?;
        let normed = self.head_norm.as_ref().unwrap_or(&model.norm).forward(&x_2d)?;
        let h_out = normed.try_reshape(&[b, t, d])?;
        if !compute_logits {
            return Ok((h_out, None));
        }
        let raw = self.head_proj.as_ref().unwrap_or(model.head_linear()).forward_with(&normed, mm)?;
        Ok((h_out, Some(model.head_post().apply(&raw)?)))
    }
}

impl Glm5MtpHead {
    fn glm5_config<'a>(&self, model: &'a LlamaModel) -> Result<&'a Glm5Config> {
        model
            .glm5
            .as_deref()
            .map(|g| &g.config)
            .ok_or_else(|| Error::Internal("Glm5MtpHead called on non-Glm5 model".into()))
    }

    pub fn new_state(&self, config: KvCacheConfig) -> Glm5MtpState {
        Glm5MtpState::new(config, self.blocks.len())
    }

    fn check_state(&self, state: &Glm5MtpState) -> Result<()> {
        if self.blocks.is_empty() || state.num_blocks() != self.blocks.len() {
            return Err(Error::Internal(format!(
                "GLM-5 MTP state has {} blocks, head {}",
                state.num_blocks(),
                self.blocks.len()
            )));
        }
        Ok(())
    }

    /// Append verified positions to every block's KV (see `mtp::cascade::populate`).
    pub fn populate_state_only(
        &self,
        model: &LlamaModel,
        h_seq: &Array,
        next_tokens: &[u32],
        state: &mut Glm5MtpState,
    ) -> Result<()> {
        if next_tokens.is_empty() {
            return Ok(());
        }
        self.check_state(state)?;
        let cfg = self.glm5_config(model)?;
        let mut run = |st: &mut Glm5MtpState, m: usize, h: &Array, toks: &[u32], logits: bool| {
            self.blocks[m].forward_step(model, cfg, h, toks, Some((st, m)), None, logits)
        };
        cascade::populate(&mut run, state, h_seq, next_tokens, false)?;
        Ok(())
    }

    pub fn advance_prefill_chunk(
        &self,
        model: &LlamaModel,
        prev_last_h: Option<&Array>,
        chunk_h: &Array,
        chunk_tokens: &[u32],
        state: &mut Glm5MtpState,
    ) -> Result<Array> {
        crate::mtp::advance_prefill_with(prev_last_h, chunk_h, chunk_tokens, |h, toks| {
            self.populate_state_only(model, h, toks, state)
        })
    }

    /// Propose up to `max_draft` tokens after `verified_tok` (see `mtp::cascade::propose`).
    #[allow(clippy::too_many_arguments)]
    pub fn propose_draft_with_sampling(
        &self,
        model: &LlamaModel,
        h_last: &Array,
        verified_tok: u32,
        state: &mut Glm5MtpState,
        stop_ids: &[u32],
        max_draft: usize,
        grammar: Option<(&mut GrammarDraftProbe<'_>, &VocabByteTrie)>,
        sampling: Option<&DraftSampling<'_>>,
    ) -> Result<Vec<u32>> {
        self.check_state(state)?;
        let cfg = self.glm5_config(model)?;
        let n = self.blocks.len();
        let mut share: Vec<DsaIndexShareCache> =
            (0..n).map(|_| DsaIndexShareCache::with_mtp_sharing(cfg.index_share_for_mtp_iteration)).collect();
        let mut runs = vec![0usize; n];
        let mut run = |st: &mut Glm5MtpState, m: usize, h: &Array, toks: &[u32], logits: bool| {
            let iter = runs[m];
            runs[m] += 1;
            self.blocks[m].forward_step(model, cfg, h, toks, Some((st, m)), Some((&mut share[m], iter)), logits)
        };
        let args = ProposeArgs { h_last, verified_tok, stop_ids, max_draft, grammar, sampling };
        cascade::propose(&mut run, state, args)
    }
}
