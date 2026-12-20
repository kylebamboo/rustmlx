//! DeepSeek-V3 / R1, Kimi K2, GLM-4.7 (`glm4_moe_lite`), and GLM-5 (`glm_moe_dsa`)
//! Multi-Token Prediction (`blk.{L+m}.nextn`) head and stateless compressed-latent MLA KV cache.
//!
//! Each MTP module fuses the next token's embedding with the previous hidden state:
//! `x_in = eh_proj([RMSNorm_enorm(embed(t_{i+1})) || RMSNorm_hnorm(h_i)])`,
//! runs one MLA + MoE/dense transformer block (`MlaBlock`), and projects logits through the
//! optional per-module `shared_head_norm` (defaulting to `model.norm`) and shared `lm_head`.
//! `h_i` is the main model's hidden after the final `output_norm` for block 0, and the previous
//! module's output after its head norm for deeper blocks and chained draft steps (the GGUF
//! reference's `h_nextn`). Multiple modules are run as a cascade (`crate::mtp::cascade`).
//!
//! Because `MlaBlock` is pure-attention (stateless compressed latent KV `[1, 1, cap, d_c + d_r]`),
//! rewinding rejected draft positions is an O(1) length update (`truncate`).

use super::{DeepSeek2Config, MlaBlock};
use crate::grammar::{GrammarDraftProbe, VocabByteTrie};
use crate::kvcache::KvCacheConfig;
use crate::mtp::DraftSampling;
use crate::mtp::cascade::{self, CascadeKv, CascadeMeta, ProposeArgs};
use crate::nn::{Linear, LlamaModel, RmsNorm};
use crate::{Array, BinaryOp, Dtype, Error, Result};

/// Default MTP draft depth for DeepSeek2 / GLM MLA checkpoints (`M = K + 1 <= 4`).
pub const DEEPSEEK2_MTP_DEFAULT_K: usize = 3;

/// One DeepSeek-V3 / GLM MLA Multi-Token Prediction module (`blk.{L + m}`).
pub struct DeepSeek2MtpBlock {
    /// `blk.{im}.nextn.enorm.weight` (`[D]`).
    pub enorm: RmsNorm,
    /// `blk.{im}.nextn.hnorm.weight` (`[D]`).
    pub hnorm: RmsNorm,
    /// `blk.{im}.nextn.eh_proj.weight` (`[D, 2 * D]`).
    pub eh_proj: Linear,
    /// MLA + dense/MoE transformer layer at `blk.{im}`.
    pub block: MlaBlock,
    /// Optional `blk.{im}.nextn.shared_head_norm.weight` (falls back to `model.norm`).
    pub head_norm: Option<RmsNorm>,
    /// Optional `blk.{im}.nextn.shared_head.weight` (falls back to `model.head_linear()`).
    pub head_proj: Option<Linear>,
}

/// One or more sequential DeepSeek2 MTP modules (`nextn_predict_layers >= 1`).
pub struct DeepSeek2MtpHead {
    pub blocks: Vec<DeepSeek2MtpBlock>,
}

/// Stateless compressed-latent MLA KV cache for [`DeepSeek2MtpHead`].
#[derive(Clone)]
pub struct DeepSeek2MtpState {
    pub(super) config: KvCacheConfig,
    /// Per-MTP-block compressed latent KV (`[1, 1, cap, d_c + d_r]`).
    pub(super) mla_kv: Vec<Option<Array>>,
    /// Per-block lengths and carried hidden rows (`meta.lens[0]` is the primary `len()`).
    pub(super) meta: CascadeMeta,
}

impl DeepSeek2MtpState {
    pub fn new(config: KvCacheConfig, num_blocks: usize) -> Self {
        let meta = CascadeMeta::new(num_blocks);
        Self { config, mla_kv: vec![None; meta.num_blocks()], meta }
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
        self.meta.clear();
    }

    /// Rewind all MTP blocks to at most `keep` verified positions in O(1).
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
        self.mla_kv.iter().flatten().chain(self.meta.carries()).collect()
    }

    pub(crate) fn write_state<W: std::io::Write>(
        &self,
        w: &mut crate::kvcache::persist::StateWriter<W>,
    ) -> Result<()> {
        w.usize(self.mla_kv.len())?;
        for (kv, &l) in self.mla_kv.iter().zip(&self.meta.lens) {
            w.usize(l)?;
            w.array(kv.as_ref(), None)?;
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
            return Err(Error::Format("DeepSeek2 MTP state with zero blocks".into()));
        }
        let mut mla_kv = Vec::with_capacity(n);
        let mut lens = Vec::with_capacity(n);
        for _ in 0..n {
            lens.push(r.usize()?);
            mla_kv.push(r.array(device)?);
        }
        let meta = CascadeMeta::read_state(lens, r, device)?;
        Ok(Self { config, mla_kv, meta })
    }
}

impl CascadeKv for DeepSeek2MtpState {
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
                self.meta.lens[m] = 0;
            } else if target < self.meta.lens[m] {
                self.meta.lens[m] = target;
            }
        }
    }

    fn arrays(&self) -> Vec<&Array> {
        DeepSeek2MtpState::arrays(self)
    }
}

/// Append `z_new: [1, 1, T, D_lat]` into a growing `[1, 1, cap, D_lat]` latent KV buffer at `offset`.
fn append_mla_kv(
    prev: Option<&Array>,
    z_new: &Array,
    offset: usize,
    store_dt: Dtype,
) -> Result<(Array, Array)> {
    let &[_b, _h, t, _dk] = z_new.shape() else {
        return Err(Error::Internal("DeepSeek2Mtp: z_new not 4-D".into()));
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

impl DeepSeek2MtpBlock {
    /// Run one MTP block at RoPE `offset` on `h_prev: [B, T, D]` and `next_tokens` (`B * T`);
    /// returns the head-normed output `[B, T, D]` and, if `compute_logits`, logits `[B * T, V]`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_step(
        &self,
        model: &LlamaModel,
        dc: &DeepSeek2Config,
        h_prev: &Array,
        next_tokens: &[u32],
        state: Option<(&mut DeepSeek2MtpState, usize)>,
        compute_logits: bool,
    ) -> Result<(Array, Option<Array>)> {
        let &[b, t, d] = h_prev.shape() else {
            return Err(Error::InvalidArgument(format!(
                "DeepSeek2MtpBlock expects h_prev [B, T, D], got {:?}",
                h_prev.shape()
            )));
        };
        if next_tokens.len() != b * t {
            return Err(Error::InvalidArgument(format!(
                "DeepSeek2MtpBlock: next_tokens len {} != B * T ({})",
                next_tokens.len(),
                b * t
            )));
        }
        let dev = model.device;
        let c = &model.config;
        let mm = model.effective_matmul();
        let fast = model.exec_mode == crate::ExecMode::Fast;
        let offset = state.as_ref().map_or(0, |(st, idx)| st.meta.lens[*idx]);
        let off32 = u32::try_from(offset)
            .map_err(|_| Error::Unsupported("DeepSeek2 MTP context beyond 2^32 tokens".into()))?;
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

        // 2. Absorbed MLA attention + dense/MoE FFN (identical numerics to main decoder).
        let h = dc.num_heads;
        let (d_nope, d_r, d_c, d_v) = (
            dc.qk_nope_head_dim,
            dc.qk_rope_head_dim,
            dc.kv_lora_rank,
            dc.v_head_dim,
        );
        let h_in = self.block.input_norm.forward(&x)?;
        let q_raw = self
            .block
            .q_proj
            .forward_with(&h_in, mm)?
            .try_reshape(&[b, t, h, d_nope + d_r])?
            .try_transpose(&[0, 2, 1, 3])?;
        let q_nope = q_raw.try_slice(3, 0, d_nope)?;
        let q_pe = q_raw
            .try_slice(3, d_nope, d_nope + d_r)?
            .try_rope(&cos, &sin, dc.rope_traditional)?;

        let kv_raw = self.block.kv_a.forward_with(&h_in, mm)?;
        let c_kv = self
            .block
            .kv_a_norm
            .forward(&kv_raw.try_slice(2, 0, d_c)?)?
            .try_reshape(&[b, 1, t, d_c])?;
        let k_pe = kv_raw
            .try_slice(2, d_c, d_c + d_r)?
            .try_reshape(&[b, 1, t, d_r])?
            .try_rope(&cos, &sin, dc.rope_traditional)?;
        let z_new = Array::try_concatenate(&[&c_kv, &k_pe], 3)?;

        let w_uk = self.block.w_uk.try_reshape(&[1, h, d_nope, d_c])?;
        let q_abs = mm.matmul(&q_nope, &w_uk)?;
        let q_lat = Array::try_concatenate(&[&q_abs, &q_pe], 3)?;

        let o_lat = match state {
            None => {
                if fast {
                    q_lat.try_fast_mla_attention(&z_new, d_c, dc.attn_scale, offset, true)?
                } else {
                    q_lat.try_mla_attention(&z_new, d_c, dc.attn_scale, offset, true)?
                }
            }
            Some((st, idx)) => {
                let store_dt = st.config.store_dt(z_new.dtype());
                let (active, buf) = append_mla_kv(st.mla_kv[idx].as_ref(), &z_new, offset, store_dt)?;
                st.mla_kv[idx] = Some(buf);
                st.meta.lens[idx] = offset + t;
                let active_in = if active.dtype() != q_lat.dtype() {
                    active.try_astype(q_lat.dtype())?
                } else {
                    active
                };
                if fast {
                    q_lat.try_fast_mla_attention(&active_in, d_c, dc.attn_scale, offset, true)?
                } else {
                    q_lat.try_mla_attention(&active_in, d_c, dc.attn_scale, offset, true)?
                }
            }
        };

        let w_uv = self.block.w_uv.try_reshape(&[1, h, d_c, d_v])?;
        let o_h = mm.matmul(&o_lat, &w_uv)?;
        let o_flat = o_h.try_transpose(&[0, 2, 1, 3])?.try_reshape(&[b, t, h * d_v])?;
        let yo = self.block.o_proj.forward_with(&o_flat, mm)?;
        x = x.try_binary(&yo, BinaryOp::Add)?;

        let yd = self
            .block
            .mlp
            .forward_with(&self.block.post_attn_norm.forward(&x)?, mm)?;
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

impl DeepSeek2MtpHead {
    fn ds_config<'a>(&self, model: &'a LlamaModel) -> Result<&'a DeepSeek2Config> {
        model
            .deepseek2
            .as_deref()
            .map(|ds| &ds.config)
            .ok_or_else(|| Error::Internal("DeepSeek2MtpHead called on non-DeepSeek2 model".into()))
    }

    pub fn new_state(&self, config: KvCacheConfig) -> DeepSeek2MtpState {
        DeepSeek2MtpState::new(config, self.blocks.len())
    }

    fn check_state(&self, state: &DeepSeek2MtpState) -> Result<()> {
        if self.blocks.is_empty() || state.num_blocks() != self.blocks.len() {
            return Err(Error::Internal(format!(
                "DeepSeek2 MTP state has {} blocks, head {}",
                state.num_blocks(),
                self.blocks.len()
            )));
        }
        Ok(())
    }

    /// Append verified positions to every block's KV (see `mtp::cascade::populate`): `h_seq` holds
    /// the main model's normed hidden states at positions `len()..len() + T`, `next_tokens` the
    /// tokens one position ahead.
    pub fn populate_state_only(
        &self,
        model: &LlamaModel,
        h_seq: &Array,
        next_tokens: &[u32],
        state: &mut DeepSeek2MtpState,
    ) -> Result<()> {
        if next_tokens.is_empty() {
            return Ok(());
        }
        self.check_state(state)?;
        let dc = self.ds_config(model)?;
        let mut run = |st: &mut DeepSeek2MtpState, m: usize, h: &Array, toks: &[u32], logits: bool| {
            self.blocks[m].forward_step(model, dc, h, toks, Some((st, m)), logits)
        };
        cascade::populate(&mut run, state, h_seq, next_tokens, false)?;
        Ok(())
    }

    /// Advance MTP KV state across a prefill chunk `chunk_tokens` (`[1, T, D]`), returning the last
    /// hidden state `[1, 1, D]` for the next chunk or first draft step.
    pub fn advance_prefill_chunk(
        &self,
        model: &LlamaModel,
        prev_last_h: Option<&Array>,
        chunk_h: &Array,
        chunk_tokens: &[u32],
        state: &mut DeepSeek2MtpState,
    ) -> Result<Array> {
        crate::mtp::advance_prefill_with(prev_last_h, chunk_h, chunk_tokens, |h, toks| {
            self.populate_state_only(model, h, toks, state)
        })
    }

    /// Propose up to `max_draft` tokens starting from `(h_last: [1, 1, D], verified_tok)`.
    ///
    /// Commits position `L - 1` into every block (so `state.len()` advances to `L`), drafts with
    /// the block cascade (see `mtp::cascade::propose`) and rewinds the temporary draft rows.
    #[allow(clippy::too_many_arguments)]
    pub fn propose_draft_with_sampling(
        &self,
        model: &LlamaModel,
        h_last: &Array,
        verified_tok: u32,
        state: &mut DeepSeek2MtpState,
        stop_ids: &[u32],
        max_draft: usize,
        grammar: Option<(&mut GrammarDraftProbe<'_>, &VocabByteTrie)>,
        sampling: Option<&DraftSampling<'_>>,
    ) -> Result<Vec<u32>> {
        self.check_state(state)?;
        let dc = self.ds_config(model)?;
        let mut run = |st: &mut DeepSeek2MtpState, m: usize, h: &Array, toks: &[u32], logits: bool| {
            self.blocks[m].forward_step(model, dc, h, toks, Some((st, m)), logits)
        };
        let args = ProposeArgs { h_last, verified_tok, stop_ids, max_draft, grammar, sampling };
        cascade::propose(&mut run, state, args)
    }
}
