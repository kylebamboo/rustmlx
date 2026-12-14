//! Qwen4 (`qwen4exp`) single-block Multi-Token Prediction (`blk.N.nextn`) draft head and
//! stateless 1-layer KV / QSA pool cache (`docs/FP_CONTRACT_QWEN4.md` §5).

use super::{
    HcMixer, QsaIndexer, append_kv_4d, grouped_rms_norm, hc_combine,
    sparse_gqa_attention_cached, sparse_gqa_attention_gathered,
};
use crate::kvcache::KvCacheConfig;
use crate::linear::sigmoid_f32;
use crate::nn::{Attention, FeedForward, Linear, LlamaModel, RmsNorm};
use crate::{Array, AttnImpl, AttnMask, BinaryOp, Dtype, Error, Result};

/// Default chained MTP draft depth (`K = 2`, verified in one `M = K + 1 = 3` target pass).
///
/// Static schedule rule measured on M3 Ultra (`Qwen4-35B-A3B` `UD-Q6_K_XL`, 128 greedy tokens,
/// 0-ULP bit-identical across all `K`):
/// - `K = 0` (no MTP): `29.5 tok/s`
/// - `K = 1` (`M = 2`): `34.7 tok/s` (`89.1%` acceptance)
/// - `K = 2` (`M = 3`): `43.3 tok/s` (`72.5%` acceptance, `+46.8%` peak throughput)
/// - `K = 3` (`M = 4`): `39.8 tok/s` (`64.8%` acceptance)
pub const QWEN4_MTP_DEFAULT_K: usize = 2;

/// Stateless 1-layer attention KV and QSA indexer cache for [`Qwen4MtpHead`].
///
/// Because `blk.N` is a pure QSA + `SparseMoe` block (no recurrent Gated DeltaNet or PLE conv
/// state), rewinding rejected draft positions is an O(1) length update (`truncate`).
#[derive(Clone)]
pub struct Qwen4MtpState {
    config: KvCacheConfig,
    kv: Option<(Array, Array)>,
    idx_k: Option<Array>,
    idx_pool: Option<Array>,
    len: usize,
}

impl Qwen4MtpState {
    pub fn new(config: KvCacheConfig) -> Self {
        Self {
            config,
            kv: None,
            idx_k: None,
            idx_pool: None,
            len: 0,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn clear(&mut self) {
        self.kv = None;
        self.idx_k = None;
        self.idx_pool = None;
        self.len = 0;
    }

    /// Rewind the MTP KV / QSA cache to `keep <= self.len` in O(1).
    pub fn truncate(&mut self, keep: usize) {
        if keep == 0 {
            self.clear();
        } else if keep < self.len {
            self.len = keep;
        }
    }

    /// Active GPU/CPU arrays requiring materialisation when flushing a step.
    pub fn arrays(&self) -> Vec<&Array> {
        let mut out = Vec::with_capacity(4);
        if let Some((k, v)) = &self.kv {
            out.push(k);
            out.push(v);
        }
        if let Some(ik) = &self.idx_k {
            out.push(ik);
        }
        if let Some(ip) = &self.idx_pool {
            out.push(ip);
        }
        out
    }

    /// Add every distinct evaluated `Storage` buffer held by `self` and `last_hc` into `seen`.
    pub(crate) fn add_unique_bytes(
        &self,
        last_hc: &Array,
        seen: &mut std::collections::HashSet<usize>,
    ) -> usize {
        let mut total = 0usize;
        for a in self.arrays().into_iter().chain(std::iter::once(last_hc)) {
            if let Some(s) = a.storage()
                && seen.insert(std::sync::Arc::as_ptr(&s) as usize)
            {
                total = total.saturating_add(s.buffer().len());
            }
        }
        total
    }

    fn store_rows(&self, x: &Array) -> Result<Array> {
        let target_dt = self.config.store_dt(x.dtype());
        if x.dtype() == target_dt {
            Ok(x.clone())
        } else {
            x.try_astype(target_dt)
        }
    }
}

/// Qwen4 `blk.N` (`N = num_layers`) NextN / Multi-Token Prediction draft head
/// (`docs/FP_CONTRACT_QWEN4.md` §5).
pub struct Qwen4MtpHead {
    pub enorm: RmsNorm,
    pub hnorm_w: Array,
    pub eh_proj: Linear,
    pub hc_attn: HcMixer,
    pub attn: Attention,
    pub indexer: Option<QsaIndexer>,
    pub hc_ffn: HcMixer,
    pub ffn: FeedForward,
    pub hc_head: HcMixer,
    pub eps: f32,
}

impl Qwen4MtpHead {
    /// Run `blk.N` over `(res_hc_prev, next_tokens)` (`res_hc_prev`: `[B, T, H_c, D]`,
    /// `next_tokens`: `B * T` shifted token IDs), returning `(res_mtp, Option<draft_logits>)`.
    ///
    /// During prompt prefill (`compute_logits == false`), `hc_head` and the 248k-row `lm_head`
    /// are skipped so prefill only pays for populating `state`'s 1-layer QSA KV cache.
    pub fn forward_step(
        &self,
        model: &LlamaModel,
        res_hc_prev: &Array,
        next_tokens: &[u32],
        state: Option<&mut Qwen4MtpState>,
        compute_logits: bool,
    ) -> Result<(Array, Option<Array>)> {
        let &[b, t, hc, d] = res_hc_prev.shape() else {
            return Err(Error::InvalidArgument(format!(
                "Qwen4MtpHead expects res_hc_prev [B, T, Hc, D], got {:?}",
                res_hc_prev.shape()
            )));
        };
        if b == 0 || t == 0 || next_tokens.len() != b * t {
            return Err(Error::InvalidArgument(format!(
                "Qwen4MtpHead: next_tokens len {} != B * T ({})",
                next_tokens.len(),
                b * t
            )));
        }
        let c = &model.config;
        let dev = model.device;
        let offset = state.as_deref().map_or(0, Qwen4MtpState::len);
        let off32 = u32::try_from(offset)
            .map_err(|_| Error::Unsupported("MTP context beyond 2^32 tokens".into()))?;
        let rotary = c.hybrid.as_ref().map_or(c.head_dim, |h| h.rotary_dim);
        let end = (offset + t) as u64;
        let (cos, sin) =
            crate::rope::scaled_tables(off32, t, rotary, c.rope_theta, &c.rope_scaling, end, dev)?;
        let scale = 1.0 / (c.head_dim as f32).sqrt();
        let causal_mask = AttnMask::Causal {
            offset: off32,
            window: 0,
        };

        // 1. `eh_proj(concat([broadcast(enorm(emb)), grouped_rms_norm(res_hc_prev, hnorm)], -1))`
        let h_norm = grouped_rms_norm(res_hc_prev, &self.hnorm_w, self.eps)?;
        let emb = model
            .embed
            .forward(next_tokens, dev)?
            .try_reshape(&[b, t, d])?;
        let e_norm = self
            .enorm
            .forward(&emb)?
            .try_reshape(&[b, t, 1, d])?
            .try_broadcast_to(&[b, t, hc, d])?;
        let eh_in = Array::try_concatenate(&[&e_norm, &h_norm], 3)?;
        let mut res_hc = self.eh_proj.forward_with(&eh_in, model.matmul_impl)?;

        // 2. Qwen4 QSA attention sub-block
        let (h_attn, inj_attn) = self.hc_attn.forward_with(&res_hc, model.matmul_impl)?;
        let inj_attn =
            inj_attn.ok_or_else(|| Error::Internal("MTP hc_attn missing inject".into()))?;
        let (sel, idx_buf, pool_buf) = match &self.indexer {
            Some(idx) => {
                let prev_ik = state.as_deref().and_then(|s| s.idx_k.as_ref());
                let prev_ip = state.as_deref().and_then(|s| s.idx_pool.as_ref());
                let ccfg = state.as_deref().map(|s| &s.config);
                let (s, ik, ip) = idx.select_keys_with(
                    &h_attn,
                    prev_ik,
                    prev_ip,
                    ccfg,
                    offset,
                    &cos,
                    &sin,
                    rotary,
                    c.rope_theta,
                    &c.rope_scaling,
                    end,
                    model.matmul_impl,
                )?;
                (Some(s), ik, ip)
            }
            None => (None, None, None),
        };

        let qkv = self.attn.qkv.forward_with(&h_attn, model.matmul_impl)?;
        let [yq, yk, yv] = qkv.as_slice() else {
            return Err(Error::Internal("MTP qkv yields three outputs".into()));
        };
        let (yq, gate) = if self.attn.output_gate {
            let qg = yq.try_reshape(&[b, t, c.num_heads, 2 * c.head_dim])?;
            let g = qg
                .try_slice(-1, c.head_dim, 2 * c.head_dim)?
                .try_reshape(&[b, t, c.num_heads * c.head_dim])?;
            (qg.try_slice(-1, 0, c.head_dim)?, Some(g))
        } else {
            (yq.clone(), None)
        };
        let heads = |y: &Array, nh: usize, norm: &Option<RmsNorm>| -> Result<Array> {
            let y = y
                .try_reshape(&[b, t, nh, c.head_dim])?
                .try_transpose(&[0, 2, 1, 3])?;
            match norm {
                Some(nm) => nm.forward(&y),
                None => Ok(y),
            }
        };
        let q = heads(&yq, c.num_heads, &self.attn.q_norm)?.try_rope(&cos, &sin, false)?;
        let k = heads(yk, c.num_kv_heads, &self.attn.k_norm)?.try_rope(&cos, &sin, false)?;
        let v = heads(yv, c.num_kv_heads, &None)?;

        let o = match state {
            None => match &sel {
                Some(sm) => sparse_gqa_attention_gathered(&q, &k, &v, t, scale, sm, off32)?,
                None => AttnImpl::Exact.attend(&q, &k, &v, scale, causal_mask)?,
            },
            Some(st) => {
                let need = offset + t;
                let target = st.config.rows_at(need);
                let (kn, vn) = (st.store_rows(&k)?, st.store_rows(&v)?);
                let (pk, pv) = st
                    .kv
                    .as_ref()
                    .map_or((None, None), |(ak, av)| (Some(ak), Some(av)));
                let (kb, vb) = (
                    append_kv_4d(pk, &kn, offset, target)?,
                    append_kv_4d(pv, &vn, offset, target)?,
                );
                let out = match &sel {
                    Some(sm) => sparse_gqa_attention_cached(&q, &kb, &vb, need, scale, sm, off32)?,
                    None => AttnImpl::Exact.attend(
                        &q,
                        &kb.try_slice(2, 0, need)?,
                        &vb.try_slice(2, 0, need)?,
                        scale,
                        causal_mask,
                    )?,
                };
                st.kv = Some((kb, vb));
                st.idx_k = idx_buf;
                st.idx_pool = pool_buf;
                st.len = need;
                out
            }
        };
        let o = o
            .try_transpose(&[0, 2, 1, 3])?
            .try_reshape(&[b, t, c.num_heads * c.head_dim])?;
        let o = match &gate {
            Some(g) => o.try_binary(
                &sigmoid_f32(&g.try_astype(Dtype::F32)?)?.try_astype(o.dtype())?,
                BinaryOp::Mul,
            )?,
            None => o,
        };
        let y_attn = self.attn.o.forward_with(&o, model.matmul_impl)?;
        res_hc = hc_combine(&res_hc, &y_attn, &inj_attn)?;

        // 3. Qwen4 MoE / FFN sub-block
        let (h_ffn, inj_ffn) = self.hc_ffn.forward_with(&res_hc, model.matmul_impl)?;
        let inj_ffn =
            inj_ffn.ok_or_else(|| Error::Internal("MTP hc_ffn missing inject".into()))?;
        let y_ffn = self.ffn.forward_with(&h_ffn, model.matmul_impl)?;
        res_hc = hc_combine(&res_hc, &y_ffn, &inj_ffn)?;

        if !compute_logits {
            return Ok((res_hc, None));
        }

        // 4. `hc_head` + shared `model.head` (`output.weight`)
        let (h_mtp, _) = self.hc_head.forward_with(&res_hc, model.matmul_impl)?;
        let logits = model.logits_from_hidden(&h_mtp.try_reshape(&[b * t, d])?)?;
        Ok((res_hc, Some(logits)))
    }

    /// Populate `state`'s 1-layer QSA KV, `idx_k`, and `idx_pool` caches across `(res_hc_prev, next_tokens)`
    /// (`0-ULP` identical cache state to `forward_step(..., Some(state), false)`), skipping `yq`/`gate`,
    /// `indexer.q_proj` + `QsaSelect`, `QsaAttention`, `o_proj`, `hc_ffn`, and `blk.N`'s `SparseMoe` FFN.
    pub fn populate_state_only(
        &self,
        model: &LlamaModel,
        res_hc_prev: &Array,
        next_tokens: &[u32],
        state: &mut Qwen4MtpState,
    ) -> Result<()> {
        let &[b, t, hc, d] = res_hc_prev.shape() else {
            return Err(Error::InvalidArgument(format!(
                "Qwen4MtpHead expects res_hc_prev [B, T, Hc, D], got {:?}",
                res_hc_prev.shape()
            )));
        };
        if b == 0 || t == 0 || next_tokens.len() != b * t {
            return Err(Error::InvalidArgument(format!(
                "Qwen4MtpHead: next_tokens len {} != B * T ({})",
                next_tokens.len(),
                b * t
            )));
        }
        let c = &model.config;
        let dev = model.device;
        let offset = state.len();
        let off32 = u32::try_from(offset)
            .map_err(|_| Error::Unsupported("MTP context beyond 2^32 tokens".into()))?;
        let rotary = c.hybrid.as_ref().map_or(c.head_dim, |h| h.rotary_dim);
        let end = (offset + t) as u64;
        let (cos, sin) =
            crate::rope::scaled_tables(off32, t, rotary, c.rope_theta, &c.rope_scaling, end, dev)?;

        let h_norm = grouped_rms_norm(res_hc_prev, &self.hnorm_w, self.eps)?;
        let emb = model.embed.forward(next_tokens, dev)?.try_reshape(&[b, t, d])?;
        let e_norm = self
            .enorm
            .forward(&emb)?
            .try_reshape(&[b, t, 1, d])?
            .try_broadcast_to(&[b, t, hc, d])?;
        let eh_in = Array::try_concatenate(&[&e_norm, &h_norm], 3)?;
        let res_hc = self.eh_proj.forward_with(&eh_in, model.matmul_impl)?;
        let (h_attn, _) = self.hc_attn.forward_with(&res_hc, model.matmul_impl)?;

        let (idx_buf, pool_buf) = match &self.indexer {
            Some(idx) => idx.record_keys_only(
                &h_attn,
                state.idx_k.as_ref(),
                state.idx_pool.as_ref(),
                &state.config,
                offset,
                rotary,
                c.rope_theta,
                &c.rope_scaling,
                end,
                model.matmul_impl,
            )?,
            None => (None, None),
        };
        let kv = self.attn.qkv.forward_from(1, &h_attn, model.matmul_impl)?;
        let [yk, yv] = kv.as_slice() else {
            return Err(Error::Internal("MTP qkv tail yields K and V outputs".into()));
        };
        let heads = |y: &Array, nh: usize, norm: &Option<RmsNorm>| -> Result<Array> {
            let y = y.try_reshape(&[b, t, nh, c.head_dim])?.try_transpose(&[0, 2, 1, 3])?;
            match norm {
                Some(nm) => nm.forward(&y),
                None => Ok(y),
            }
        };
        let k = heads(yk, c.num_kv_heads, &self.attn.k_norm)?.try_rope(&cos, &sin, false)?;
        let v = heads(yv, c.num_kv_heads, &None)?;
        let need = offset + t;
        let target = state.config.rows_at(need);
        let (kn, vn) = (state.store_rows(&k)?, state.store_rows(&v)?);
        let (pk, pv) = state.kv.as_ref().map_or((None, None), |(ak, av)| (Some(ak), Some(av)));
        let (kb, vb) = (
            append_kv_4d(pk, &kn, offset, target)?,
            append_kv_4d(pv, &vn, offset, target)?,
        );
        state.kv = Some((kb, vb));
        state.idx_k = idx_buf;
        state.idx_pool = pool_buf;
        state.len = need;
        Ok(())
    }

    /// Propose up to `max_draft` greedy draft tokens after `verified_tok` (`res_hc_last`: `[1, 1, H_c, D]`
    /// from main-decoder position `L - 1`, committing cell `L - 1` into `state` so `state.len()`
    /// advances to `L`, and restoring `state.truncate(L)` after any chained `k >= 2` step).
    pub fn propose_draft(
        &self,
        model: &LlamaModel,
        res_hc_last: &Array,
        verified_tok: u32,
        state: &mut Qwen4MtpState,
        stop_ids: &[u32],
        max_draft: usize,
    ) -> Result<Vec<u32>> {
        if max_draft == 0 {
            self.populate_state_only(model, res_hc_last, &[verified_tok], state)?;
            crate::eval(&state.arrays())?;
            return Ok(Vec::new());
        }
        let (mut cur_hc, logits_opt) =
            self.forward_step(model, res_hc_last, &[verified_tok], Some(state), true)?;
        let verified_mtp_len = state.len();
        let logits = logits_opt.ok_or_else(|| Error::Internal("MTP missing draft logits".into()))?;
        let mut arg = logits.try_argmax(-1)?;
        {
            let mut roots = state.arrays();
            roots.push(&cur_hc);
            roots.push(&arg);
            crate::eval(&roots)?;
        }
        let mut draft = Vec::with_capacity(max_draft);
        let d1 = arg.to_bits()?[0];
        if stop_ids.contains(&d1) {
            return Ok(draft);
        }
        draft.push(d1);

        for _ in 1..max_draft {
            let prev_d = *draft.last().unwrap_or(&d1);
            let (next_hc, l_opt) =
                self.forward_step(model, &cur_hc, &[prev_d], Some(state), true)?;
            let l = l_opt.ok_or_else(|| Error::Internal("MTP missing chained draft logits".into()))?;
            arg = l.try_argmax(-1)?;
            {
                let mut roots = state.arrays();
                roots.push(&next_hc);
                roots.push(&arg);
                crate::eval(&roots)?;
            }
            let dk = arg.to_bits()?[0];
            cur_hc = next_hc;
            if stop_ids.contains(&dk) {
                break;
            }
            draft.push(dk);
        }
        // Keep `state.len` strictly at `verified_mtp_len` (`L`); any chained `d_1..` cells will be
        // overwritten with true main-decoder `res_hc` once verified.
        state.truncate(verified_mtp_len);
        Ok(draft)
    }

    /// Update `state` across a newly prefilled main-decoder chunk `chunk_tokens` whose post-block
    /// multi-stream residual was `chunk_res_hc` (`[1, T_chunk, H_c, D]`), given `prev_last_hc`
    /// (`Some([1, 1, H_c, D])` from the token immediately preceding `chunk_tokens`, or `None` at
    /// position 0). Returns the single final row `[1, 1, H_c, D]` to retain for the next chunk or
    /// first MTP draft step.
    pub fn advance_prefill_chunk(
        &self,
        model: &LlamaModel,
        prev_last_hc: Option<&Array>,
        chunk_res_hc: &Array,
        chunk_tokens: &[u32],
        state: &mut Qwen4MtpState,
    ) -> Result<Array> {
        let t = chunk_tokens.len();
        if t == 0 || chunk_res_hc.shape().get(1).copied() != Some(t) {
            return Err(Error::InvalidArgument(format!(
                "advance_prefill_chunk: tokens len {t} mismatches res_hc {:?}",
                chunk_res_hc.shape()
            )));
        }
        match prev_last_hc {
            None => {
                if t > 1 {
                    let hc_in = chunk_res_hc.try_slice(1, 0, t - 1)?;
                    self.populate_state_only(model, &hc_in, &chunk_tokens[1..], state)?;
                }
            }
            Some(prev) => {
                let hc_in = if t == 1 {
                    prev.clone()
                } else {
                    let prefix = chunk_res_hc.try_slice(1, 0, t - 1)?;
                    Array::try_concatenate(&[prev, &prefix], 1)?
                };
                self.populate_state_only(model, &hc_in, chunk_tokens, state)?;
            }
        }
        chunk_res_hc.try_slice(1, t - 1, t)?.try_contiguous()
    }

    /// Lossless `0-ULP` speculative generation using `1 <= draft_k <= 3` chained MTP draft tokens
    /// verified against `model` with the full `SamplerChainParams` (`docs/FP_CONTRACT_QWEN4.md` §5).
    /// Returns `(generated_tokens, accepted_draft_tokens, proposed_draft_tokens)`.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_with_sampler_in(
        &self,
        model: &LlamaModel,
        cache: &mut crate::nn::KvCache,
        mtp_state: &mut Qwen4MtpState,
        prompt: &[u32],
        max_new: usize,
        stop: &[u32],
        params: &crate::random::SamplerChainParams,
        sampler: &mut crate::random::SamplerState,
        key: crate::random::Key,
        draft_k: usize,
        mut on_token: impl FnMut(u32),
    ) -> Result<(Vec<u32>, usize, usize)> {
        params.validate().map_err(Error::InvalidArgument)?;
        if prompt.is_empty() {
            return Err(Error::InvalidArgument("MTP generation requires non-empty prompt".into()));
        }
        if draft_k == 0
            || !cache.is_empty()
            || cache.config().window.is_some()
            || matches!(model.config.rope_scaling, crate::rope::Scaling::Dynamic { .. })
        {
            let toks = model.generate_with_sampler_in(
                cache, prompt, max_new, stop, params, sampler, key, on_token,
            )?;
            return Ok((toks, 0, 0));
        }
        mtp_state.clear();
        let prev_capture = cache.qwen4_capture_res_hc;
        cache.qwen4_capture_res_hc = true;
        cache.qwen4_last_res_hc = None;
        let run_res = (|| -> Result<(Vec<u32>, usize, usize)> {
            let chunk_sz = cache.config().chunk().unwrap_or(2048).max(4);
            let mut prev_last_hc: Option<Array> = None;
            let mut next_opt: Option<Array> = None;
            let mut pos = 0usize;
            while pos < prompt.len() {
                let end = (pos + chunk_sz).min(prompt.len());
                let ch = &prompt[pos..end];
                let logits = model.forward(ch, cache, true)?;
                let ch_hc = cache
                    .qwen4_last_res_hc
                    .take()
                    .ok_or_else(|| Error::Internal("Qwen4 forward missing captured res_hc".into()))?;
                let last_hc =
                    self.advance_prefill_chunk(model, prev_last_hc.as_ref(), &ch_hc, ch, mtp_state)?;
                {
                    let mut roots = cache.arrays();
                    roots.extend(mtp_state.arrays());
                    roots.push(&last_hc);
                    if end == prompt.len() && max_new > 0 {
                        roots.push(&logits);
                    }
                    crate::eval(&roots)?;
                }
                prev_last_hc = Some(last_hc);
                if end == prompt.len() {
                    next_opt = Some(logits);
                }
                pos = end;
            }
            if max_new == 0 {
                return Ok((Vec::new(), 0, 0));
            }
            let mut last_hc =
                prev_last_hc.ok_or_else(|| Error::Internal("missing post-prefill last_hc".into()))?;
            let mut next =
                next_opt.ok_or_else(|| Error::Internal("missing post-prefill logits".into()))?;

            let mut out = Vec::new();
            let mut accepted_total = 0usize;
            let mut proposed_total = 0usize;
            let draft_cap = draft_k.min(3);
            let mut pending_tok: Option<u32> = None;

            while out.len() < max_new || pending_tok.is_some() {
                let tok = if let Some(pt) = pending_tok.take() {
                    pt
                } else {
                    let step = u32::try_from(out.len())
                        .map_err(|_| Error::Unsupported("more than 2^32 sampled tokens".into()))?;
                    {
                        let mut roots = cache.arrays();
                        roots.push(&next);
                        crate::eval(&roots)?;
                    }
                    let t = crate::random::sample_chain(&next, params, sampler, key.fold_in(step))?;
                    sampler.accept(t);
                    out.push(t);
                    on_token(t);
                    if stop.contains(&t) {
                        break;
                    }
                    if out.len() >= max_new {
                        let y = model.forward(&[t], cache, true)?;
                        let mut roots = cache.arrays();
                        roots.push(&y);
                        crate::eval(&roots)?;
                        break;
                    }
                    t
                };

                let rem = max_new - out.len();
                let kd = draft_cap.min(rem);
                let draft = if kd > 0 && cache.config().chunk().is_none_or(|c| c > kd) {
                    self.propose_draft(model, &last_hc, tok, mtp_state, stop, kd)?
                } else {
                    let _ = self.propose_draft(model, &last_hc, tok, mtp_state, stop, 0)?;
                    Vec::new()
                };

                if draft.is_empty() {
                    next = model.forward(&[tok], cache, true)?;
                    let new_hc = cache
                        .qwen4_last_res_hc
                        .take()
                        .ok_or_else(|| Error::Internal("Qwen4 decode missing res_hc".into()))?;
                    {
                        let mut roots = cache.arrays();
                        roots.push(&next);
                        roots.push(&new_hc);
                        crate::eval(&roots)?;
                    }
                    last_hc = new_hc;
                    continue;
                }

                proposed_total += draft.len();
                let base_len = cache.len();
                let mut verify_in = Vec::with_capacity(1 + draft.len());
                verify_in.push(tok);
                verify_in.extend_from_slice(&draft);
                let all_logits = cache.forward_speculative(model, &verify_in)?;
                let batch_hc = cache
                    .qwen4_last_res_hc
                    .take()
                    .ok_or_else(|| Error::Internal("Qwen4 verify missing res_hc".into()))?;
                {
                    let mut roots = cache.arrays();
                    roots.push(&all_logits);
                    roots.push(&batch_hc);
                    crate::eval(&roots)?;
                }

                let mut mismatch = false;
                for (i, &d_tok) in draft.iter().enumerate() {
                    let row = all_logits.try_slice(0, i, i + 1)?;
                    let s_i = u32::try_from(out.len())
                        .map_err(|_| Error::Unsupported("more than 2^32 sampled tokens".into()))?;
                    let v_tok = crate::random::sample_chain(&row, params, sampler, key.fold_in(s_i))?;
                    sampler.accept(v_tok);
                    out.push(v_tok);
                    on_token(v_tok);
                    if v_tok == d_tok {
                        accepted_total += 1;
                        if stop.contains(&v_tok) {
                            cache.truncate_speculative(base_len + 1 + i)?;
                            return Ok((out, accepted_total, proposed_total));
                        }
                        if out.len() >= max_new {
                            cache.truncate_speculative(base_len + 2 + i)?;
                            return Ok((out, accepted_total, proposed_total));
                        }
                    } else {
                        mismatch = true;
                        cache.truncate_speculative(base_len + 1 + i)?;
                        if stop.contains(&v_tok) {
                            return Ok((out, accepted_total, proposed_total));
                        }
                        if out.len() >= max_new {
                            let y = model.forward(&[v_tok], cache, true)?;
                            let mut roots = cache.arrays();
                            roots.push(&y);
                            crate::eval(&roots)?;
                            return Ok((out, accepted_total, proposed_total));
                        }
                        if i > 0 {
                            let mtp_hc_in = batch_hc.try_slice(1, 0, i)?;
                            self.populate_state_only(model, &mtp_hc_in, &draft[..i], mtp_state)?;
                        }
                        last_hc = batch_hc.try_slice(1, i, i + 1)?.try_contiguous()?;
                        {
                            let mut roots = cache.arrays();
                            if i > 0 {
                                roots.extend(mtp_state.arrays());
                            }
                            roots.push(&last_hc);
                            crate::eval(&roots)?;
                        }
                        pending_tok = Some(v_tok);
                        break;
                    }
                }

                if !mismatch {
                    cache.clear_speculative();
                    let n_d = draft.len();
                    let mtp_hc_in = batch_hc.try_slice(1, 0, n_d)?;
                    self.populate_state_only(model, &mtp_hc_in, &draft, mtp_state)?;
                    last_hc = batch_hc.try_slice(1, n_d, n_d + 1)?.try_contiguous()?;
                    next = all_logits.try_slice(0, n_d, n_d + 1)?.try_contiguous()?;
                    {
                        let mut roots = mtp_state.arrays();
                        roots.push(&last_hc);
                        roots.push(&next);
                        crate::eval(&roots)?;
                    }
                }
            }
            Ok((out, accepted_total, proposed_total))
        })();
        cache.clear_speculative();
        cache.qwen4_capture_res_hc = prev_capture;
        cache.qwen4_last_res_hc = None;
        run_res
    }
}
