//! Ragged `B > 1` batched `blk.N` NextN/MTP draft & KV-sync for Qwen4 (`docs/FP_CONTRACT_QWEN4.md` §5).
//!
//! Shares a single pass over `blk.N` weights (`eh_proj`, `hc_attn`, QSA indexer, `attn.qkv`, `attn.o`,
//! `hc_ffn`, `SparseMoe` FFN, `hc_head`, `lm_head`) across all active slots in a batch, while maintaining
//! each slot's independent 1-layer [`Qwen4MtpState`] at its own context offset (`0-ULP` identical to
//! per-slot `forward_step` / `populate_state_only` under `ExecMode::Exact`).

use super::{
    QsaSelection, Qwen4MtpHead, Qwen4MtpState, append_kv_4d, grouped_rms_norm_with, hc_combine_fused,
    qsa::MAX_EXACT_F32_POOLS, sparse_gqa_attention_cached_with,
};
use crate::grammar::{DraftMaskPlan, GrammarDraftProbe, VocabByteTrie};
use crate::linear::sigmoid_f32;
use crate::nn::{LlamaModel, RmsNorm};
use crate::{Array, AttnImpl, AttnMask, BinaryOp, Dtype, Error, Result};

struct MtpSlotSpan {
    lo: usize,
    hi: usize,
    m: usize,
    off: usize,
    off32: u32,
    end: u64,
    cos: Array,
    sin: Array,
}

impl Qwen4MtpHead {
    /// Batched `populate_state_only` across `B` slots with ragged spans `(res_hc_slices[s], slot_tokens[s])`.
    ///
    /// Reads `eh_proj`, `hc_attn`, `indexer.k_proj`, and `attn.qkv[1..3]` **once** across all `B` slots.
    pub fn populate_state_only_batch(
        &self,
        model: &LlamaModel,
        res_hc_slices: &[&Array],
        slot_tokens: &[&[u32]],
        states: &mut [&mut Qwen4MtpState],
    ) -> Result<()> {
        let b = res_hc_slices.len();
        if b == 0 {
            return Ok(());
        }
        if b != slot_tokens.len() || b != states.len() {
            return Err(Error::InvalidArgument(format!(
                "populate_state_only_batch: mismatched lengths ({b}, {}, {})",
                slot_tokens.len(),
                states.len()
            )));
        }
        if b == 1 {
            return self.populate_state_only(model, res_hc_slices[0], slot_tokens[0], states[0]);
        }
        let c = &model.config;
        let dev = model.device;
        let mm = model.effective_matmul();
        let rotary = c.hybrid.as_ref().map_or(c.head_dim, |h| h.rotary_dim);

        let mut spans = Vec::with_capacity(b);
        let mut flat_tokens = Vec::new();
        let mut cursor = 0usize;
        let mut hc = 0usize;
        let mut d = 0usize;
        for ((&rh, &toks), st) in res_hc_slices.iter().zip(slot_tokens).zip(states.iter()) {
            let &[1, m, hci, di] = rh.shape() else {
                return Err(Error::InvalidArgument(format!(
                    "populate_state_only_batch expects [1, T, Hc, D], got {:?}",
                    rh.shape()
                )));
            };
            if m == 0 || toks.len() != m {
                return Err(Error::InvalidArgument(format!(
                    "populate_state_only_batch: tokens len {} != T ({m})",
                    toks.len()
                )));
            }
            hc = hci;
            d = di;
            let off = st.len();
            let off32 = u32::try_from(off)
                .map_err(|_| Error::Unsupported("MTP context beyond 2^32 tokens".into()))?;
            let end = (off + m) as u64;
            let (cos, sin) =
                crate::rope::scaled_tables(off32, m, rotary, c.rope_theta, &c.rope_scaling, end, dev)?;
            spans.push(MtpSlotSpan { lo: cursor, hi: cursor + m, m, off, off32, end, cos, sin });
            flat_tokens.extend_from_slice(toks);
            cursor += m;
        }
        let m_tot = cursor;

        let res_hc_all = Array::try_concatenate(res_hc_slices, 1)?;
        let unit_d = model.qwen4.as_deref().map(|q4| &q4.unit_d);
        let h_norm = grouped_rms_norm_with(&res_hc_all, &self.hnorm_w, self.eps, unit_d)?;
        let emb = model.embed.forward(&flat_tokens, dev)?.try_reshape(&[1, m_tot, d])?;
        let e_norm = self
            .enorm
            .forward(&emb)?
            .try_reshape(&[1, m_tot, 1, d])?
            .try_broadcast_to(&[1, m_tot, hc, d])?;
        let eh_in = Array::try_concatenate(&[&e_norm, &h_norm], 3)?;
        let res_hc = self.eh_proj.forward_with(&eh_in, mm)?;
        let (h_attn, _) = self.hc_attn.forward_with_unit(&res_hc, mm, unit_d)?;

        let k_idx_all = match &self.indexer {
            Some(idx) => {
                idx.check_params()?;
                let r = idx.kpool;
                for sl in &spans {
                    let t_k = sl.off + sl.m;
                    if t_k / r > MAX_EXACT_F32_POOLS {
                        return Err(Error::Unsupported("QSA pool count exceeds 2^24 exact f32 index limit".into()));
                    }
                    u32::try_from(t_k).map_err(|_| Error::Unsupported("QSA key length beyond 2^32-1".into()))?;
                }
                Some(idx.k_proj.forward_with(&h_attn, mm)?.try_astype(Dtype::F32)?)
            }
            None => None,
        };
        let kv = self.attn.qkv.forward_from(1, &h_attn, mm)?;
        let [yk, yv] = kv.as_slice() else {
            return Err(Error::Internal("MTP qkv tail yields K and V outputs".into()));
        };
        let k_normed = {
            let y = yk.try_reshape(&[1, m_tot, c.num_kv_heads, c.head_dim])?;
            match &self.attn.k_norm {
                Some(nm) => nm.forward(&y)?,
                None => y,
            }
        };
        let v_heads = yv.try_reshape(&[1, m_tot, c.num_kv_heads, c.head_dim])?;

        // Build all new state buffers before committing any state (atomic on error).
        let mut updates = Vec::with_capacity(b);
        for (st, sl) in states.iter().zip(&spans) {
            let (idx_buf, pool_buf) = match (&self.indexer, &k_idx_all) {
                (Some(idx), Some(ka)) => {
                    let cur_s = h_attn.try_slice(1, sl.lo, sl.hi)?;
                    let k_pre_s = ka.try_slice(1, sl.lo, sl.hi)?;
                    let (_, ik, ip) = idx.update_caches_and_pool(
                        &cur_s,
                        Some(k_pre_s),
                        st.idx_k.as_ref(),
                        st.idx_pool.as_ref(),
                        Some(&st.config),
                        sl.off,
                        rotary,
                        c.rope_theta,
                        &c.rope_scaling,
                        sl.end,
                        mm,
                    )?;
                    (ik, ip)
                }
                _ => (None, None),
            };
            let k_s = k_normed
                .try_slice(1, sl.lo, sl.hi)?
                .try_transpose(&[0, 2, 1, 3])?
                .try_rope(&sl.cos, &sl.sin, false)?;
            let v_s = v_heads.try_slice(1, sl.lo, sl.hi)?.try_transpose(&[0, 2, 1, 3])?;
            let need = sl.off + sl.m;
            let target = st.config.rows_at(need);
            let (kn, vn) = (st.store_rows(&k_s)?, st.store_rows(&v_s)?);
            let (pk, pv) = st.kv.as_ref().map_or((None, None), |(ak, av)| (Some(ak), Some(av)));
            let kb = append_kv_4d(pk, &kn, sl.off, target)?;
            let vb = append_kv_4d(pv, &vn, sl.off, target)?;
            updates.push((kb, vb, idx_buf, pool_buf, need));
        }
        for (st, (kb, vb, ik, ip, need)) in states.iter_mut().zip(updates) {
            st.kv = Some((kb, vb));
            st.idx_k = ik;
            st.idx_pool = ip;
            st.len = need;
        }
        Ok(())
    }

    /// Batched 1-token-per-slot `forward_step` across `B` slots for greedy chained drafting.
    ///
    /// Reads all `blk.N` weights **once** across all `B` slots; computes `hc_head` + `lm_head`
    /// only for the subset `logit_rows` (`0..B`) that need logits (skipping grammar-`Forced` rows),
    /// and only commits updated KV/QSA state to `states[j]` when `commit_state[j]` is true.
    #[allow(clippy::too_many_arguments)]
    fn forward_step_batch_1tok(
        &self,
        model: &LlamaModel,
        res_hc_slices: &[&Array],
        tokens: &[u32],
        states: &mut [&mut Qwen4MtpState],
        logit_rows: &[usize],
        commit_state: &[bool],
    ) -> Result<(Vec<Array>, Option<Array>)> {
        let b = res_hc_slices.len();
        if b == 1 {
            let mut st_opt = if commit_state[0] {
                Some(&mut *states[0])
            } else {
                None
            };
            let (rh, lg) = if st_opt.is_some() {
                self.forward_step(
                    model,
                    res_hc_slices[0],
                    tokens,
                    st_opt.take(),
                    !logit_rows.is_empty(),
                )?
            } else {
                // Read-only final draft step: run against existing `states[0]` without retaining
                // discarded KV/QSA WriteSlices on `states[0]`.
                let mut scratch_st = states[0].clone();
                self.forward_step(
                    model,
                    res_hc_slices[0],
                    tokens,
                    Some(&mut scratch_st),
                    !logit_rows.is_empty(),
                )?
            };
            return Ok((vec![rh], lg));
        }
        let c = &model.config;
        let dev = model.device;
        let mm = model.effective_matmul();
        let fast_attn = model.exec_mode == crate::ExecMode::Fast;
        let rotary = c.hybrid.as_ref().map_or(c.head_dim, |h| h.rotary_dim);
        let scale = 1.0 / (c.head_dim as f32).sqrt();

        let &[1, 1, hc, d] = res_hc_slices[0].shape() else {
            return Err(Error::InvalidArgument(format!(
                "forward_step_batch_1tok expects [1, 1, Hc, D], got {:?}",
                res_hc_slices[0].shape()
            )));
        };
        let mut spans = Vec::with_capacity(b);
        let (mut cos_v, mut sin_v) = (Vec::with_capacity(b), Vec::with_capacity(b));
        for (s, st) in states.iter().enumerate() {
            let off = st.len();
            let off32 = u32::try_from(off)
                .map_err(|_| Error::Unsupported("MTP context beyond 2^32 tokens".into()))?;
            let end = (off + 1) as u64;
            let (cos, sin) =
                crate::rope::scaled_tables(off32, 1, rotary, c.rope_theta, &c.rope_scaling, end, dev)?;
            cos_v.push(cos.clone());
            sin_v.push(sin.clone());
            spans.push(MtpSlotSpan { lo: s, hi: s + 1, m: 1, off, off32, end, cos, sin });
        }
        let cos_refs: Vec<&Array> = cos_v.iter().collect();
        let sin_refs: Vec<&Array> = sin_v.iter().collect();
        let cos_all = Array::try_concatenate(&cos_refs, 0)?;
        let sin_all = Array::try_concatenate(&sin_refs, 0)?;

        let res_hc_all = Array::try_concatenate(res_hc_slices, 1)?;
        let unit_d = model.qwen4.as_deref().map(|q4| &q4.unit_d);
        let h_norm = grouped_rms_norm_with(&res_hc_all, &self.hnorm_w, self.eps, unit_d)?;
        let emb = model.embed.forward(tokens, dev)?.try_reshape(&[1, b, d])?;
        let e_norm = self
            .enorm
            .forward(&emb)?
            .try_reshape(&[1, b, 1, d])?
            .try_broadcast_to(&[1, b, hc, d])?;
        let eh_in = Array::try_concatenate(&[&e_norm, &h_norm], 3)?;
        let mut res_hc = self.eh_proj.forward_with(&eh_in, mm)?;

        let (h_attn, inj_attn) = self.hc_attn.forward_with_unit(&res_hc, mm, unit_d)?;
        let inj_attn = inj_attn.ok_or_else(|| Error::Internal("MTP hc_attn missing inject".into()))?;

        // Batched QSA indexer projection across [1, B, D].
        let (sels, next_ks, next_pools) = match &self.indexer {
            Some(idx) => {
                idx.check_params()?;
                let r = idx.kpool;
                let b_top = idx.top_k / r;
                let mut any_sparse = false;
                for sl in &spans {
                    let n_pool = (sl.off + 1) / r;
                    if n_pool > MAX_EXACT_F32_POOLS {
                        return Err(Error::Unsupported("QSA pool count exceeds 2^24 exact f32 index limit".into()));
                    }
                    any_sparse |= n_pool > b_top;
                }
                let q_out = idx.num_heads * idx.head_dim;
                let (q_all, k_all) = if any_sparse {
                    if let Some(qk) = &idx.qk_proj {
                        let qk_f32 = qk.forward_with(&h_attn, mm)?.try_astype(Dtype::F32)?;
                        (Some(qk_f32.try_slice(-1, 0, q_out)?), qk_f32.try_slice(-1, q_out, q_out + idx.head_dim)?)
                    } else {
                        (
                            Some(idx.q_proj.forward_with(&h_attn, mm)?.try_astype(Dtype::F32)?),
                            idx.k_proj.forward_with(&h_attn, mm)?.try_astype(Dtype::F32)?,
                        )
                    }
                } else {
                    (None, idx.k_proj.forward_with(&h_attn, mm)?.try_astype(Dtype::F32)?)
                };
                let mut ss = Vec::with_capacity(b);
                let mut nks = Vec::with_capacity(b);
                let mut nps = Vec::with_capacity(b);
                for (st, sl) in states.iter().zip(&spans) {
                    let cur_s = h_attn.try_slice(1, sl.lo, sl.hi)?;
                    let k_pre_s = k_all.try_slice(1, sl.lo, sl.hi)?;
                    let (k_pool, nk, np) = idx.update_caches_and_pool(
                        &cur_s, Some(k_pre_s), st.idx_k.as_ref(), st.idx_pool.as_ref(),
                        Some(&st.config), sl.off, rotary, c.rope_theta, &c.rope_scaling, sl.end, mm,
                    )?;
                    nks.push(nk);
                    nps.push(np);
                    let n_pool = (sl.off + 1) / r;
                    let sel_s = match k_pool.filter(|_| n_pool > b_top) {
                        None => QsaSelection::AllCausal,
                        Some(kp) => {
                            let q_pre_s = q_all.as_ref().map(|qa| qa.try_slice(1, sl.lo, sl.hi)).transpose()?;
                            let s_vis = idx.head_scores(&cur_s, q_pre_s, &kp, &sl.cos, &sl.sin, mm)?;
                            let p1 = sl.off + 1;
                            let nv = (p1 / r).min(n_pool);
                            let m0 = nv.min(b_top) * r + (p1 - nv * r);
                            let max_keys = (b_top * r).max(m0);
                            let (key_idx, counts) =
                                super::qsa_select::try_qsa_select(&s_vis, sl.off, n_pool, r, b_top, max_keys)?;
                            QsaSelection::Gathered { key_idx, counts, row_counts: vec![m0], max_keys }
                        }
                    };
                    ss.push(sel_s);
                }
                (Some(ss), nks, nps)
            }
            None => (None, vec![None; b], vec![None; b]),
        };

        let qkv = self.attn.qkv.forward_with(&h_attn, mm)?;
        let [yq, yk, yv] = qkv.as_slice() else {
            return Err(Error::Internal("MTP qkv yields three outputs".into()));
        };
        let (yq, gate) = if self.attn.output_gate {
            let qg = yq.try_reshape(&[1, b, c.num_heads, 2 * c.head_dim])?;
            let g = qg.try_slice(-1, c.head_dim, 2 * c.head_dim)?.try_reshape(&[1, b, c.num_heads * c.head_dim])?;
            (qg.try_slice(-1, 0, c.head_dim)?, Some(g))
        } else {
            (yq.clone(), None)
        };
        let norm_h = |y: &Array, nh: usize, nm: &Option<RmsNorm>| -> Result<Array> {
            let y = y.try_reshape(&[1, b, nh, c.head_dim])?;
            match nm {
                Some(n) => n.forward(&y),
                None => Ok(y),
            }
        };
        let q_roped = norm_h(&yq, c.num_heads, &self.attn.q_norm)?
            .try_transpose(&[0, 2, 1, 3])?
            .try_rope(&cos_all, &sin_all, false)?;
        let k_roped = norm_h(yk, c.num_kv_heads, &self.attn.k_norm)?
            .try_transpose(&[0, 2, 1, 3])?
            .try_rope(&cos_all, &sin_all, false)?;
        let v_heads = yv.try_reshape(&[1, b, c.num_kv_heads, c.head_dim])?.try_transpose(&[0, 2, 1, 3])?;

        let mut slot_outs = Vec::with_capacity(b);
        let mut new_kvs = Vec::with_capacity(b);
        for (s, (st, sl)) in states.iter().zip(&spans).enumerate() {
            let q_s = q_roped.try_slice(2, sl.lo, sl.hi)?;
            let k_s = k_roped.try_slice(2, sl.lo, sl.hi)?;
            let v_s = v_heads.try_slice(2, sl.lo, sl.hi)?;
            let need = sl.off + 1;
            let target = st.config.rows_at(need);
            let (kn, vn) = (st.store_rows(&k_s)?, st.store_rows(&v_s)?);
            let (pk, pv) = st.kv.as_ref().map_or((None, None), |(ak, av)| (Some(ak), Some(av)));
            let (kb, vb) = (append_kv_4d(pk, &kn, sl.off, target)?, append_kv_4d(pv, &vn, sl.off, target)?);
            let causal_mask = AttnMask::Causal { offset: sl.off32, window: 0 };
            let o_s = match sels.as_ref().map(|v| &v[s]) {
                Some(sm) => sparse_gqa_attention_cached_with(&q_s, &kb, &vb, need, scale, sm, sl.off32, fast_attn)?,
                None if fast_attn => Array::try_fast_flash_attention(&q_s, &kb.try_slice(2, 0, need)?, &vb.try_slice(2, 0, need)?, scale, causal_mask)?,
                None => AttnImpl::Exact.attend(&q_s, &kb.try_slice(2, 0, need)?, &vb.try_slice(2, 0, need)?, scale, causal_mask)?,
            };
            new_kvs.push((kb, vb, need));
            slot_outs.push(o_s.try_transpose(&[0, 2, 1, 3])?.try_reshape(&[1, 1, c.num_heads * c.head_dim])?);
        }
        let o_refs: Vec<&Array> = slot_outs.iter().collect();
        let o = Array::try_concatenate(&o_refs, 1)?;
        let o = match &gate {
            Some(g) => o.try_binary(&sigmoid_f32(&g.try_astype(Dtype::F32)?)?.try_astype(o.dtype())?, BinaryOp::Mul)?,
            None => o,
        };
        let y_attn = self.attn.o.forward_with(&o, mm)?;
        res_hc = hc_combine_fused(&res_hc, &y_attn, &inj_attn)?;

        let (h_ffn, inj_ffn) = self.hc_ffn.forward_with_unit(&res_hc, mm, unit_d)?;
        let inj_ffn = inj_ffn.ok_or_else(|| Error::Internal("MTP hc_ffn missing inject".into()))?;
        let y_ffn = self.ffn.forward_with(&h_ffn, mm)?;
        res_hc = hc_combine_fused(&res_hc, &y_ffn, &inj_ffn)?;

        let logits = if logit_rows.is_empty() {
            None
        } else if logit_rows.len() == b {
            let (head_out, _) = self.hc_head.forward_with_unit(&res_hc, mm, unit_d)?;
            Some(model.logits_from_hidden(&head_out.try_reshape(&[b, d])?)?)
        } else {
            let mut need_hcs = Vec::with_capacity(logit_rows.len());
            for &r in logit_rows {
                need_hcs.push(res_hc.try_slice(1, r, r + 1)?);
            }
            let need_refs: Vec<&Array> = need_hcs.iter().collect();
            let sub_hc = if need_refs.len() == 1 {
                need_hcs.swap_remove(0)
            } else {
                Array::try_concatenate(&need_refs, 1)?
            };
            let (head_out, _) = self.hc_head.forward_with_unit(&sub_hc, mm, unit_d)?;
            Some(model.logits_from_hidden(&head_out.try_reshape(&[logit_rows.len(), d])?)?)
        };
        let mut out_hcs = Vec::with_capacity(b);
        for s in 0..b {
            out_hcs.push(res_hc.try_slice(1, s, s + 1)?);
        }
        for (((st, &commit), (kb, vb, need)), (nk, np)) in states
            .iter_mut()
            .zip(commit_state)
            .zip(new_kvs)
            .zip(next_ks.into_iter().zip(next_pools))
        {
            if commit {
                st.kv = Some((kb, vb));
                st.idx_k = nk;
                st.idx_pool = np;
                st.len = need;
            }
        }
        Ok((out_hcs, logits))
    }

    /// Propose up to `k_per_slot[s]` greedy (optionally grammar-constrained) draft tokens across `B`
    /// slots, sharing a single `blk.N` weight read per draft step, and rewinding every `states[s]`
    /// back to its pre-draft length before returning.
    #[allow(clippy::too_many_arguments)]
    pub fn propose_draft_batch(
        &self,
        model: &LlamaModel,
        prev_hcs: &[&Array],
        anchor_tokens: &[u32],
        states: &mut [&mut Qwen4MtpState],
        stop_ids: &[u32],
        k_per_slot: &[usize],
        mut probes: Vec<Option<(&mut GrammarDraftProbe, &VocabByteTrie)>>,
    ) -> Result<Vec<Vec<u32>>> {
        let b = prev_hcs.len();
        if b == 0 {
            return Ok(Vec::new());
        }
        if b == 1 {
            if k_per_slot[0] == 0 {
                return Ok(vec![Vec::new()]);
            }
            let d = self.propose_draft_with_grammar(
                model,
                prev_hcs[0],
                anchor_tokens[0],
                states[0],
                stop_ids,
                k_per_slot[0],
                probes.pop().flatten(),
            )?;
            return Ok(vec![d]);
        }
        let k_max = k_per_slot.iter().copied().max().unwrap_or(0);
        let mut drafts: Vec<Vec<u32>> = k_per_slot.iter().map(|&k| Vec::with_capacity(k)).collect();
        if k_max == 0 {
            return Ok(drafts);
        }
        let saved_lens: Vec<usize> = states.iter().map(|s| s.len()).collect();
        let mut cur_hcs: Vec<Array> = prev_hcs.iter().map(|a| (*a).clone()).collect();
        let mut cur_toks: Vec<u32> = anchor_tokens.to_vec();
        let mut active: Vec<bool> = k_per_slot.iter().map(|&k| k > 0).collect();

        let res: Result<()> = (|| {
            for step in 0..k_max {
                let mut step_slots = Vec::new();
                let mut plans = Vec::new();
                let mut dead_end_flags = Vec::new();
                let mut logit_rows = Vec::new();
                let mut commit_state = Vec::new();
                // Prepare per-slot draft masks in parallel when >= 2 active slots hold grammar probes.
                let mut prep_plans: Vec<Option<(DraftMaskPlan, bool)>> = (0..b).map(|_| None).collect();
                let vocab_size = model.config.vocab_size;
                let probe_count = (0..b)
                    .filter(|&s| active[s] && step < k_per_slot[s] && probes[s].is_some())
                    .count();
                if probe_count >= 2 {
                    std::thread::scope(|sc| {
                        for ((s, pr), out) in probes.iter_mut().enumerate().zip(prep_plans.iter_mut()) {
                            if !active[s] || step >= k_per_slot[s] {
                                continue;
                            }
                            if let Some((probe, trie)) = pr.as_mut() {
                                sc.spawn(move || {
                                    *out = Some(match probe.prepare_draft_mask(vocab_size, trie) {
                                        Ok(p) => (p, false),
                                        Err(_) => (DraftMaskPlan::Forced(0), true),
                                    });
                                });
                            }
                        }
                    });
                }

                for s in 0..b {
                    if !active[s] || step >= k_per_slot[s] {
                        continue;
                    }
                    let (plan, dead_end) = if let Some((p, de)) = prep_plans[s].take() {
                        if de && step > 0 {
                            active[s] = false;
                            continue;
                        }
                        (p, de)
                    } else {
                        match &mut probes[s] {
                            Some((probe, trie)) => match probe.prepare_draft_mask(vocab_size, trie) {
                                Ok(p) => (p, false),
                                Err(_) => {
                                    // Grammar dead-end: deactivate this slot without failing sibling slots.
                                    // On `step == 0`, still advance `state` by the verified anchor token (`saved + 1`).
                                    if step > 0 {
                                        active[s] = false;
                                        continue;
                                    }
                                    (DraftMaskPlan::Forced(0), true)
                                }
                            },
                            None => (DraftMaskPlan::Dormant, false),
                        }
                    };
                    let will_continue = !dead_end && step + 1 < k_per_slot[s];
                    // On the final draft step (`step > 0 && !will_continue`), a grammar-`Forced(t)`
                    // slot needs no logits, no `next_hc`, and no state update — emit `t` directly
                    // without running `blk.N` for it at all!
                    if step > 0 && !will_continue && let DraftMaskPlan::Forced(t) = plan {
                        if stop_ids.contains(&t) {
                            active[s] = false;
                        } else if let Some((probe, trie)) = probes[s].as_mut()
                            && probe.accept_token(trie, t).is_err()
                        {
                            active[s] = false;
                        } else {
                            drafts[s].push(t);
                        }
                        continue;
                    }
                    if matches!(plan, DraftMaskPlan::Dormant | DraftMaskPlan::Multiple) {
                        logit_rows.push(step_slots.len());
                    }
                    commit_state.push(step == 0 || will_continue);
                    step_slots.push(s);
                    plans.push(plan);
                    dead_end_flags.push(dead_end);
                }
                if step_slots.is_empty() {
                    break;
                }
                let hc_refs: Vec<&Array> = step_slots.iter().map(|&s| &cur_hcs[s]).collect();
                let step_toks: Vec<u32> = step_slots.iter().map(|&s| cur_toks[s]).collect();
                let mut step_states = collect_mut_mtp_states(states, &step_slots)?;
                let (next_hcs, logits_opt) = self.forward_step_batch_1tok(
                    model,
                    &hc_refs,
                    &step_toks,
                    &mut step_states,
                    &logit_rows,
                    &commit_state,
                )?;

                // Evaluate all needed argmax / logits rows + committed state arrays in ONE `crate::eval`.
                let mut gpu_argmax_rows: Vec<Option<Array>> = vec![None; step_slots.len()];
                let mut full_logit_rows: Vec<Option<Array>> = vec![None; step_slots.len()];
                if let Some(ref lg) = logits_opt {
                    for (lg_i, &j) in logit_rows.iter().enumerate() {
                        let row = lg.try_slice(0, lg_i, lg_i + 1)?;
                        match plans[j] {
                            DraftMaskPlan::Dormant => gpu_argmax_rows[j] = Some(row.try_argmax(-1)?),
                            DraftMaskPlan::Multiple => {
                                gpu_argmax_rows[j] = Some(row.try_argmax(-1)?);
                                full_logit_rows[j] = Some(row);
                            }
                            DraftMaskPlan::Forced(_) => {}
                        }
                    }
                }
                {
                    let mut roots: Vec<&Array> = Vec::new();
                    for (j, &s) in step_slots.iter().enumerate() {
                        if commit_state[j] {
                            roots.extend(states[s].arrays());
                        }
                        if !dead_end_flags[j] && step + 1 < k_per_slot[s] {
                            roots.push(&next_hcs[j]);
                        }
                        if let Some(ref a) = gpu_argmax_rows[j] {
                            roots.push(a);
                        }
                        if let Some(ref r) = full_logit_rows[j] {
                            roots.push(r);
                        }
                    }
                    if !roots.is_empty() {
                        crate::eval(&roots)?;
                    }
                }

                // Fast-path: accept GPU top-1 directly when grammar-legal (0 CPU logit scan);
                // only scan CPU logits (in parallel when >= 2 slots miss) if top-1 is illegal.
                let mut masked_toks: Vec<Option<Result<u32>>> = (0..b).map(|_| None).collect();
                let mut slot_row_map: Vec<Option<&Array>> = vec![None; b];
                let mut multi_count = 0usize;
                for (j, &s) in step_slots.iter().enumerate() {
                    if !dead_end_flags[j]
                        && matches!(plans[j], DraftMaskPlan::Multiple)
                        && let Some(ref row) = full_logit_rows[j]
                    {
                        if let Some(ref am) = gpu_argmax_rows[j]
                            && let Ok(bits) = am.to_bits()
                            && let Some(&top1) = bits.first()
                            && let Some((probe, _)) = probes[s].as_ref()
                            && probe.is_token_allowed(top1)
                        {
                            masked_toks[s] = Some(Ok(top1));
                            continue;
                        }
                        slot_row_map[s] = Some(row);
                        multi_count += 1;
                    }
                }
                if multi_count >= 2 {
                    std::thread::scope(|sc| {
                        for ((pr, row_opt), out) in
                            probes.iter_mut().zip(slot_row_map.iter()).zip(masked_toks.iter_mut())
                        {
                            if let (Some((probe, _)), Some(row)) = (pr.as_mut(), *row_opt) {
                                sc.spawn(move || {
                                    *out = Some(probe.masked_argmax_evaluated(row));
                                });
                            }
                        }
                    });
                }

                for ((j, &s), (plan, next_hc)) in step_slots.iter().enumerate().zip(plans.into_iter().zip(next_hcs)) {
                    if dead_end_flags[j] {
                        active[s] = false;
                        continue;
                    }
                    let next_tok = match plan {
                        DraftMaskPlan::Forced(t) => t,
                        DraftMaskPlan::Dormant => {
                            let am = gpu_argmax_rows[j]
                                .as_ref()
                                .ok_or_else(|| Error::Internal("missing draft argmax".into()))?;
                            am.to_bits()?.first().copied().ok_or_else(|| Error::Internal("empty draft argmax".into()))?
                        }
                        DraftMaskPlan::Multiple => {
                            if let Some(res_tok) = masked_toks[s].take() {
                                res_tok?
                            } else {
                                let row = full_logit_rows[j]
                                    .as_ref()
                                    .ok_or_else(|| Error::Internal("missing draft logits".into()))?;
                                let (probe, _) = probes[s]
                                    .as_mut()
                                    .ok_or_else(|| Error::Internal("missing grammar probe".into()))?;
                                probe.masked_argmax_evaluated(row)?
                            }
                        }
                    };
                    if stop_ids.contains(&next_tok) {
                        active[s] = false;
                        continue;
                    }
                    if let Some((probe, trie)) = probes[s].as_mut()
                        && probe.accept_token(trie, next_tok).is_err()
                    {
                        active[s] = false;
                        continue;
                    }
                    drafts[s].push(next_tok);
                    cur_hcs[s] = next_hc;
                    cur_toks[s] = next_tok;
                }
            }
            Ok(())
        })();

        match res {
            Ok(()) => {
                // Keep `state.len` strictly at `saved + 1` (anchor token committed), matching
                // `propose_draft_with_grammar`: any chained `d_1..` cells will be overwritten with
                // true main-decoder `res_hc` once verified.
                for ((st, saved), &k) in states.iter_mut().zip(saved_lens).zip(k_per_slot) {
                    if k > 0 {
                        st.truncate(saved + 1);
                    }
                }
                Ok(drafts)
            }
            Err(e) => {
                for (st, saved) in states.iter_mut().zip(saved_lens) {
                    st.truncate(saved);
                }
                Err(e)
            }
        }
    }
}

fn collect_mut_mtp_states<'a>(
    states: &'a mut [&mut Qwen4MtpState],
    indices: &[usize],
) -> Result<Vec<&'a mut Qwen4MtpState>> {
    let mut out = Vec::with_capacity(indices.len());
    let (mut rest, mut offset) = (states, 0usize);
    for &idx in indices {
        if idx < offset || idx - offset >= rest.len() {
            return Err(Error::Internal("mtp batch indices not strictly sorted".into()));
        }
        let (_, tail) = rest.split_at_mut(idx - offset);
        let (head, next_rest) = tail
            .split_first_mut()
            .ok_or_else(|| Error::Internal("mtp batch empty tail".into()))?;
        out.push(&mut **head);
        rest = next_rest;
        offset = idx + 1;
    }
    Ok(out)
}
