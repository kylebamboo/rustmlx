//! Ragged `B > 1` batched single-token decode (`LlamaModel::forward_batch_decode`).
//!
//! Runs `B` independent serving slots (each with its own [`KvCache`] at its own arbitrary context
//! length `offset_s = caches[s].len()`) in one graph:
//! - Embedding, RMSNorm, QKV, O, MLP/MoE, and LM head execute as `[1, B, D]` batched matmuls,
//!   reading model weights **once** across all `B` slots (`t1_gguf_qmv_m4` for `B in 2..=4`).
//! - Per-slot RoPE and KV attention operate independently on each slot's cache at `offset_s`.
//! - Under `ExecMode::Exact`, produces **`0-ULP` bit-identical** logits to `B` independent
//!   `LlamaModel::forward(&[tok_s], caches[s], true)` calls on both GPU and CPU.

use super::layers::{Mixer, RmsNorm};
use super::model::LlamaModel;
use crate::kvcache::KvCache;
use crate::{Array, BinaryOp, Error, Result};

impl LlamaModel {
    /// Whether `forward_batch_decode` executes a native `B > 1` batched forward (reading weights
    /// once across all slots) rather than falling back to sequential per-slot `forward()` calls.
    pub(crate) fn supports_batch_decode(&self) -> bool {
        if self.adapter.is_some() || self.steer.is_some() {
            return false;
        }
        if self.qwen4.is_some() {
            return self.attn_impl != crate::AttnImpl::Flash;
        }
        if self.gemma4.is_some() {
            return true;
        }
        self.llama4.is_none()
            && self.inkling2.is_none()
            && self.muse.is_none()
            && self.deepseek2.is_none()
            && self.glm5.is_none()
            && self.layers.iter().all(|l| matches!(l.mixer, Mixer::Attention(_)))
    }

    /// Advance `B = tokens.len()` independent decode slots by 1 token each, sharing a single pass
    /// over all projection and FFN weights. Returns logits of shape `[B, vocab_size]`.
    pub fn forward_batch_decode(&self, tokens: &[u32], caches: &mut [&mut KvCache]) -> Result<Array> {
        let slices: Vec<&[u32]> = tokens.iter().map(std::slice::from_ref).collect();
        self.forward_batch_tokens(&slices, caches, false)
    }

    /// Advance `B = slot_tokens.len()` independent slots by ragged token spans `[m_0, ..., m_{B-1}]`
    /// (`M_tot = sum(m_s)`), sharing a single pass over all projection and FFN/MoE weights.
    ///
    /// When `capture_spec_steps` is true, each slot with `m_s > 1` captures intermediate recurrent /
    /// PLE prefix states so [`KvCache::truncate_speculative`] can rewind rejected draft tokens in O(1).
    /// Returns flattened logits of shape `[M_tot, vocab_size]`.
    pub fn forward_batch_tokens(
        &self,
        slot_tokens: &[&[u32]],
        caches: &mut [&mut KvCache],
        capture_spec_steps: bool,
    ) -> Result<Array> {
        let b = slot_tokens.len();
        if b == 0 || b != caches.len() {
            return Err(Error::InvalidArgument(format!(
                "forward_batch_tokens: slot_tokens ({b}) must be non-empty and match caches ({})",
                caches.len()
            )));
        }
        if b == 1 {
            return if capture_spec_steps {
                caches[0].forward_speculative(self, slot_tokens[0])
            } else {
                self.forward(slot_tokens[0], caches[0], false)
            };
        }
        if let Some(q4) = &self.qwen4
            && self.adapter.is_none()
            && self.steer.is_none()
            && self.attn_impl != crate::AttnImpl::Flash
        {
            return crate::qwen4::forward_batch_tokens(self, q4, slot_tokens, caches, capture_spec_steps);
        }
        if let Some(g4) = &self.gemma4
            && self.adapter.is_none()
            && self.steer.is_none()
        {
            return crate::gemma4::forward_batch_tokens(self, g4, slot_tokens, caches);
        }
        // Specialized architectures or active adapters/steering fall back cleanly to per-slot forwards.
        let standard_gqa = self.qwen4.is_none()
            && self.llama4.is_none()
            && self.inkling2.is_none()
            && self.muse.is_none()
            && self.gemma4.is_none()
            && self.deepseek2.is_none()
            && self.glm5.is_none()
            && self.adapter.is_none()
            && self.steer.is_none()
            && self.layers.iter().all(|l| matches!(l.mixer, Mixer::Attention(_)));
        if !standard_gqa {
            let undos: Vec<_> = caches.iter().map(|ca| ca.graph_undo()).collect();
            let mut rows = Vec::with_capacity(b);
            for (s, &toks) in slot_tokens.iter().enumerate() {
                let res = if capture_spec_steps {
                    caches[s].forward_speculative(self, toks)
                } else {
                    self.forward(toks, caches[s], false)
                };
                match res {
                    Ok(r) => rows.push(r),
                    Err(e) => {
                        for (ca, u) in caches.iter_mut().zip(undos) {
                            ca.restore_graph_undo(u);
                        }
                        return Err(e);
                    }
                }
            }
            let refs: Vec<&Array> = rows.iter().collect();
            return match Array::try_concatenate(&refs, 0) {
                Ok(out) => Ok(out),
                Err(e) => {
                    for (ca, u) in caches.iter_mut().zip(undos) {
                        ca.restore_graph_undo(u);
                    }
                    Err(e)
                }
            };
        }

        let c = &self.config;
        let dev = self.device;
        let n_layers = self.layers.len();
        let mut m_tot = 0usize;
        for (s, (toks, ca)) in slot_tokens.iter().zip(caches.iter()).enumerate() {
            if toks.is_empty() {
                return Err(Error::InvalidArgument(format!(
                    "forward_batch_tokens: slot[{s}] has 0 tokens"
                )));
            }
            m_tot += toks.len();
            if ca.num_layers() != n_layers {
                return Err(Error::InvalidArgument(format!(
                    "forward_batch_tokens: cache[{s}] has {} layers, model has {n_layers}",
                    ca.num_layers()
                )));
            }
        }
        let rotary = c.hybrid.as_ref().map_or(c.head_dim, |h| h.rotary_dim);
        let scale = 1.0 / (c.head_dim as f32).sqrt();
        let mm = self.effective_matmul();
        let fast = self.exec_mode == crate::ExecMode::Fast;
        let add = |a: &Array, rhs: &Array| a.try_binary(rhs, BinaryOp::Add);

        // Precompute per-slot RoPE tables and flattened offsets.
        let mut rope_tables = Vec::with_capacity(b);
        let mut spans = Vec::with_capacity(b);
        let mut flat_tokens = Vec::with_capacity(m_tot);
        let mut cursor = 0usize;
        for (&toks, ca) in slot_tokens.iter().zip(caches.iter()) {
            let m = toks.len();
            let off = ca.len();
            let off32 = u32::try_from(off)
                .map_err(|_| Error::Unsupported("context beyond 2^32 tokens".into()))?;
            rope_tables.push(crate::rope::scaled_tables(
                off32,
                m,
                rotary,
                c.rope_theta,
                &c.rope_scaling,
                (off + m) as u64,
                dev,
            )?);
            spans.push((cursor, cursor + m, m));
            flat_tokens.extend_from_slice(toks);
            cursor += m;
        }

        // Shape `[1, M_tot, hidden_size]` so every linear projection shares one weight read.
        let mut x = self.embed.forward(&flat_tokens, dev)?.try_reshape(&[1, m_tot, c.hidden_size])?;
        let mut new_kv: Vec<Vec<Option<(Array, Array)>>> =
            (0..b).map(|_| Vec::with_capacity(n_layers)).collect();
        let new_lin: Vec<Vec<Option<crate::linear::LinearState>>> =
            (0..b).map(|_| vec![None; n_layers]).collect();

        let norm_heads = |y: &Array, nh: usize, norm: &Option<RmsNorm>| -> Result<Array> {
            let y = y.try_reshape(&[1, m_tot, nh, c.head_dim])?;
            match norm {
                Some(nm) => nm.forward(&y),
                None => Ok(y),
            }
        };

        for (i, layer) in self.layers.iter().enumerate() {
            let Mixer::Attention(a) = &layer.mixer else {
                return Err(Error::Internal("batch_decode expected Attention mixer".into()));
            };
            let h = layer.input_norm.forward(&x)?;
            let qkv = a.qkv.forward_with(&h, mm)?;
            let [yq, yk, yv] = qkv.as_slice() else {
                return Err(Error::Internal("qkv yields three outputs".into()));
            };
            let (yq, gate) = if a.output_gate {
                let qg = yq.try_reshape(&[1, m_tot, c.num_heads, 2 * c.head_dim])?;
                let gate = qg
                    .try_slice(-1, c.head_dim, 2 * c.head_dim)?
                    .try_reshape(&[1, m_tot, c.num_heads * c.head_dim])?;
                (qg.try_slice(-1, 0, c.head_dim)?, Some(gate))
            } else {
                (yq.clone(), None)
            };
            let q_normed = norm_heads(&yq, c.num_heads, &a.q_norm)?;
            let k_normed = norm_heads(yk, c.num_kv_heads, &a.k_norm)?;
            let v_heads = yv.try_reshape(&[1, m_tot, c.num_kv_heads, c.head_dim])?;

            let mut slot_outs = Vec::with_capacity(b);
            for (s, &(lo, hi, m)) in spans.iter().enumerate() {
                let (cos_s, sin_s) = &rope_tables[s];
                let q_s = q_normed
                    .try_slice(1, lo, hi)?
                    .try_transpose(&[0, 2, 1, 3])?
                    .try_rope(cos_s, sin_s, false)?;
                let k_s = k_normed
                    .try_slice(1, lo, hi)?
                    .try_transpose(&[0, 2, 1, 3])?
                    .try_rope(cos_s, sin_s, false)?;
                let v_s = v_heads.try_slice(1, lo, hi)?.try_transpose(&[0, 2, 1, 3])?;
                let (o_s, kv_s) = caches[s].attend_mode(i, &q_s, &k_s, &v_s, scale, self.attn_impl, fast)?;
                new_kv[s].push(Some(kv_s));
                slot_outs.push(
                    o_s.try_transpose(&[0, 2, 1, 3])?
                        .try_reshape(&[1, m, c.num_heads * c.head_dim])?,
                );
            }
            let o_refs: Vec<&Array> = slot_outs.iter().collect();
            let o = Array::try_concatenate(&o_refs, 1)?;
            let o = match &gate {
                Some(g) => o.try_binary(
                    &crate::linear::sigmoid_f32(&g.try_astype(crate::Dtype::F32)?)?.try_astype(o.dtype())?,
                    BinaryOp::Mul,
                )?,
                None => o,
            };
            let yo = a.o.forward_with(&o, mm)?;
            x = add(&x, &yo)?;
            let yd = layer.mlp.forward_with(&layer.post_attn_norm.forward(&x)?, mm)?;
            x = add(&x, &yd)?;
        }

        // Build final norm + lm_head before committing caches so any error leaves caches untouched.
        let h_flat = x.try_reshape(&[m_tot, c.hidden_size])?;
        let normed = self.norm.forward(&h_flat)?;
        let logits = match &self.lm_head {
            Some(head) => head.forward_with(&normed, mm)?,
            None => self.embed.linear().forward_with(&normed, mm)?,
        };
        for (((ca, kv), lin), &(_, _, m)) in caches.iter_mut().zip(new_kv).zip(new_lin).zip(&spans) {
            ca.commit(kv, lin, m);
        }
        Ok(logits)
    }

    /// Like [`Self::forward_batch_tokens`], but when `all_rows_per_slot[s]` is `false` only emits
    /// the last token's logits row for slot `s` (skipping unused `head_hc` + `lm_head` work on
    /// grammar forced-run tokens in Qwen4).
    pub(crate) fn forward_batch_tokens_selected(
        &self,
        slot_tokens: &[&[u32]],
        caches: &mut [&mut KvCache],
        capture_spec_steps: bool,
        all_rows_per_slot: &[bool],
    ) -> Result<Array> {
        let b = slot_tokens.len();
        if b == 0 || b != caches.len() || b != all_rows_per_slot.len() {
            return Err(Error::InvalidArgument(format!(
                "forward_batch_tokens_selected: mismatched lengths ({b}, {}, {})",
                caches.len(),
                all_rows_per_slot.len()
            )));
        }
        if b > 1
            && let Some(q4) = &self.qwen4
            && self.adapter.is_none()
            && self.steer.is_none()
            && self.attn_impl != crate::AttnImpl::Flash
        {
            return crate::qwen4::forward_batch_tokens_selected(
                self,
                q4,
                slot_tokens,
                caches,
                capture_spec_steps,
                Some(all_rows_per_slot),
            );
        }
        let all = self.forward_batch_tokens(slot_tokens, caches, capture_spec_steps)?;
        if all_rows_per_slot.iter().zip(slot_tokens).all(|(&keep_all, toks)| keep_all || toks.len() == 1) {
            return Ok(all);
        }
        let mut rows = Vec::with_capacity(b);
        let mut cur = 0usize;
        for (&keep_all, toks) in all_rows_per_slot.iter().zip(slot_tokens) {
            let m = toks.len();
            if keep_all || m == 1 {
                rows.push(all.try_slice(0, cur, cur + m)?);
            } else {
                rows.push(all.try_slice(0, cur + m - 1, cur + m)?);
            }
            cur += m;
        }
        let refs: Vec<&Array> = rows.iter().collect();
        Array::try_concatenate(&refs, 0)
    }
}
