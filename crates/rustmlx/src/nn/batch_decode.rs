//! Ragged `B > 1` batched single-token decode (`LlamaModel::forward_batch_decode`).
//!
//! Runs `B` independent serving slots (each with its own [`KvCache`] at its own arbitrary context
//! length `offset_s = caches[s].len()`) in one graph:
//! - Embedding, RMSNorm, QKV, O, MLP/MoE, and LM head execute as `[1, B, D]` batched matmuls,
//!   reading model weights **once** across all `B` slots (`t1_gguf_qmv_m4` for `B in 2..=4`).
//! - Per-slot RoPE and KV attention operate independently on each slot's cache at `offset_s`.
//! - Under `ExecMode::Exact`, produces **`0-ULP` bit-identical** logits to `B` independent
//!   `LlamaModel::forward(&[tok_s], caches[s], true)` calls on both GPU and CPU.
//! - The active LoRA adapter (`model.adapter` or a [`crate::lora::override_adapter`] override,
//!   shared by all `B` slots) is applied exactly as the single-slot forward applies it: its
//!   `f32` `x·Aᵀ·Bᵀ` deltas are per row, so batching the rows keeps every slot's bits.

use super::layers::{Mixer, RmsNorm};
use super::model::LlamaModel;
use crate::kvcache::KvCache;
use crate::{Array, BinaryOp, Error, Result};

impl LlamaModel {
    /// Whether `forward_batch_decode` executes a native `B > 1` batched forward (reading weights
    /// once across all slots) rather than falling back to sequential per-slot `forward()` calls.
    /// An active LoRA adapter (shared by all slots of the call) keeps the native path; residual
    /// steering does not.
    pub fn supports_batch_decode(&self) -> bool {
        if self.steer.is_some() {
            return false;
        }
        if self.qwen4.is_some() {
            return self.attn_impl != crate::AttnImpl::Flash;
        }
        if self.gemma4.is_some() {
            return true;
        }
        self.generic_gqa_batch()
    }

    /// Whether the generic batched GQA forward in [`Self::forward_batch_tokens`] computes this
    /// model's own forward: plain attention layers, no steering, and no architecture with its own
    /// forward (gpt-oss's sinks, windows and expert biases, DeepSeek2's MLA, ...). Everything
    /// else falls back to per-slot `forward()` calls.
    fn generic_gqa_batch(&self) -> bool {
        self.steer.is_none()
            && self.qwen4.is_none()
            && self.gemma4.is_none()
            && self.gpt_oss.is_none()
            && self.llama4.is_none()
            && self.inkling2.is_none()
            && self.muse.is_none()
            && self.deepseek2.is_none()
            && self.glm5.is_none()
            && self.nemotron_h.is_none()
            && self.nanbeige.is_none()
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
        self.forward_batch_tokens_inner(slot_tokens, caches, capture_spec_steps, None)
    }

    fn forward_batch_tokens_inner(
        &self,
        slot_tokens: &[&[u32]],
        caches: &mut [&mut KvCache],
        capture_spec_steps: bool,
        all_rows_per_slot: Option<&[bool]>,
    ) -> Result<Array> {
        let b = slot_tokens.len();
        if b == 0 || b != caches.len() {
            return Err(Error::InvalidArgument(format!(
                "forward_batch_tokens: slot_tokens ({b}) must be non-empty and match caches ({})",
                caches.len()
            )));
        }
        if b == 1 {
            let last_only = all_rows_per_slot.is_some_and(|f| !f[0]);
            return if capture_spec_steps {
                caches[0].forward_speculative(self, slot_tokens[0])
            } else {
                self.forward(slot_tokens[0], caches[0], last_only)
            };
        }
        self.check_active_adapter()?;
        if let Some(q4) = &self.qwen4
            && self.steer.is_none()
            && self.attn_impl != crate::AttnImpl::Flash
        {
            return crate::qwen4::forward_batch_tokens_selected(
                self, q4, slot_tokens, caches, capture_spec_steps, all_rows_per_slot,
            );
        }
        if let Some(g4) = &self.gemma4
            && self.steer.is_none()
        {
            return crate::gemma4::forward_batch_tokens_selected(
                self, g4, slot_tokens, caches, all_rows_per_slot,
            );
        }
        // Specialized architectures or steering fall back cleanly to per-slot forwards.
        if !self.generic_gqa_batch() {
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
        let mut q_temps = Vec::with_capacity(b);
        for (&(_, _, m), ca) in spans.iter().zip(caches.iter()) {
            q_temps.push(super::attn_temp_scale_array(c.attn_temp_scale, ca.len(), m, x.dtype(), dev)?);
        }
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
            let lora_ad = self.active_adapter();
            let lora = |m: crate::lora::Module| lora_ad.get(i, m);
            use crate::lora::Module as M;
            let h = layer.input_norm.forward(&x)?;
            let qkv = crate::lora::adapt_all(a.qkv.forward_with(&h, mm)?, &h, &[lora(M::Q), lora(M::K), lora(M::V)])?;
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
                let q_s = match &q_temps[s] {
                    Some(ts) => q_s.try_binary(ts, BinaryOp::Mul)?,
                    None => q_s,
                };
                let k_s = k_normed
                    .try_slice(1, lo, hi)?
                    .try_transpose(&[0, 2, 1, 3])?
                    .try_rope(cos_s, sin_s, false)?;
                let v_s = v_heads.try_slice(1, lo, hi)?.try_transpose(&[0, 2, 1, 3])?;
                let (o_s, kv_s) = self.attend_swa(caches[s], i, &q_s, &k_s, &v_s, scale, fast)?;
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
            let yo = crate::lora::linear_adapted(&a.o, &o, lora(M::O), mm)?;
            x = add(&x, &yo)?;
            let yd = crate::lora::feed_forward(self, i, layer, &layer.post_attn_norm.forward(&x)?)?;
            x = add(&x, &yd)?;
        }

        // Build final norm + lm_head before committing caches so any error leaves caches untouched.
        let (head_in, logits_rows) = match all_rows_per_slot {
            Some(flags) if flags.iter().zip(&spans).any(|(&all, &(_, _, m))| !all && m > 1) => {
                let mut parts = Vec::with_capacity(b);
                let mut n_rows = 0usize;
                for (&all, &(lo, hi, m)) in flags.iter().zip(&spans) {
                    if all || m == 1 {
                        parts.push(x.try_slice(1, lo, hi)?);
                        n_rows += m;
                    } else {
                        parts.push(x.try_slice(1, hi - 1, hi)?);
                        n_rows += 1;
                    }
                }
                let refs: Vec<&Array> = parts.iter().collect();
                (Array::try_concatenate(&refs, 1)?, n_rows)
            }
            _ => (x, m_tot),
        };
        let h_flat = head_in.try_reshape(&[logits_rows, c.hidden_size])?;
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
        // Standard GQA, Qwen4, and Gemma4 all slice hidden rows before `lm_head` inside
        // `forward_batch_tokens_inner`; only non-standard fallback architectures return `M_tot` rows.
        let has_native_slice = (b == 1 && !capture_spec_steps)
            || (self.steer.is_none()
                && ((self.qwen4.is_some() && self.attn_impl != crate::AttnImpl::Flash)
                    || self.gemma4.is_some()))
            || self.generic_gqa_batch();
        let all = self.forward_batch_tokens_inner(slot_tokens, caches, capture_spec_steps, Some(all_rows_per_slot))?;
        if has_native_slice
            || all_rows_per_slot.iter().zip(slot_tokens).all(|(&keep_all, toks)| keep_all || toks.len() == 1)
        {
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
