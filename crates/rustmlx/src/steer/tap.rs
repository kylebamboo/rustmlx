//! Residual-stream activation tapping (`LlamaModel::hidden_states_at`, `forward_tapped`).

use super::{check, hook, inv};
use crate::kvcache::KvCache;
use crate::linear::Call;
use crate::nn::{LlamaModel, Mixer, RmsNorm};
use crate::{Array, AttnMask, BinaryOp, Dtype, Error, Result};

impl LlamaModel {
    /// `Unsupported` (naming the architecture) on models whose decoder blocks cannot be tapped.
    pub(crate) fn check_tappable(&self) -> Result<()> {
        if self.deepseek2.is_some() || self.glm5.is_some() {
            let arch = if self.glm5.is_some() { self.hybrid_arch_label() } else { "DeepSeek2 / Kimi K2 / GLM-4.7" };
            return Err(Error::Unsupported(format!("residual-stream tapping is not supported on {arch} models (their decoder blocks are not in `model.layers`)")));
        }
        if self.nemotron_h.is_some() {
            return Err(Error::Unsupported(format!("residual-stream tapping and steering are not supported on {} models (their decoder blocks are not in `model.layers`)", self.nh_label())));
        }
        if self.qwen4.is_some() {
            return Err(Error::Unsupported("residual-stream tapping and steering are not supported on Qwen4 multi-stream hyper-connection models".into()));
        }
        if self.nanbeige.is_some() {
            return Err(Error::Unsupported("residual-stream tapping and steering are not supported on looped Nanbeige models (one weight set serves several logical layers)".into()));
        }
        if self.inkling2.is_some() {
            return Err(Error::Unsupported("residual-stream tapping and steering are not supported on Inkling 2 looped models".into()));
        }
        Ok(())
    }

    /// The number of decoder blocks [`super::ResidualSteer`] hooks can address (`0..n`): the
    /// blocks the forward actually runs (DeepSeek2's MLA blocks, never the MTP `nextn` blocks
    /// stored after them). `Unsupported` on architectures whose forward refuses steering, so a
    /// steering source (e.g. a control vector) is refused when it is loaded, not at the first
    /// forward.
    pub fn steerable_layers(&self) -> Result<usize> {
        let refused = if self.nemotron_h.is_some() {
            Some(self.nh_label())
        } else if self.glm5.is_some() {
            Some(self.hybrid_arch_label())
        } else if self.inkling2.is_some() {
            Some("Inkling 2")
        } else if self.nanbeige.is_some() {
            Some("looped Nanbeige")
        } else if self.qwen4.is_some() {
            Some("Qwen4 multi-stream hyper-connection")
        } else {
            None
        };
        if let Some(arch) = refused {
            return Err(Error::Unsupported(format!("residual steering is not supported on {arch} models")));
        }
        Ok(self.deepseek2.as_ref().map_or(self.layers.len(), |ds| ds.layers.len()))
    }

    /// Cacheless activation collection at `layers` (returned in `layers` order, each `[T, hidden]`),
    /// with early exit after `max(layers)` so remaining layers and `lm_head` are skipped.
    ///
    /// For each block `i`, the tapped tensor is the **post-block residual immediately after block `i`'s
    /// MLP add (and [`LlamaModel::steer`] hook), before block `i + 1`'s pre-norm and before the model's
    /// final RMSNorm** (even when `i == num_layers - 1`), matching [`super::ResidualSteer::apply_to_block`].
    pub fn hidden_states_at(&self, tokens: &[u32], layers: &[usize]) -> Result<Vec<Array>> {
        self.check_tappable()?;
        if tokens.is_empty() { return Err(inv("hidden_states_at needs at least one token")); }
        if layers.is_empty() { return Ok(vec![]); }
        let n = self.layers.len();
        let mut mask = vec![false; n];
        let mut stop_at = 0usize;
        for &l in layers {
            if l >= n { return Err(inv(format!("layer {l} out of range for model with {n} layers"))); }
            mask[l] = true;
            stop_at = stop_at.max(l);
        }
        let (_, cap) = self.hidden_tapped(tokens, None, None, stop_at, &mask, false)?;
        layers.iter().map(|&l| cap[l].clone().ok_or_else(|| Error::Internal(format!("missing tapped layer {l}")))).collect()
    }

    /// Cacheless collection of pre-MLP normed hidden states (`post_attn_norm(x_mid)`) at `layers`
    /// (each `[T, hidden]`), with early exit after `max(layers)`. Used by MoE routing probes.
    pub(crate) fn pre_mlp_states_at(&self, tokens: &[u32], layers: &[usize]) -> Result<Vec<Array>> {
        self.check_tappable()?;
        if tokens.is_empty() { return Err(inv("pre_mlp_states_at needs at least one token")); }
        if layers.is_empty() { return Ok(vec![]); }
        let n = self.layers.len();
        let mut mask = vec![false; n];
        let mut stop_at = 0usize;
        for &l in layers {
            if l >= n { return Err(inv(format!("layer {l} out of range for model with {n} layers"))); }
            mask[l] = true;
            stop_at = stop_at.max(l);
        }
        let (_, cap) = self.hidden_tapped(tokens, None, None, stop_at, &mask, true)?;
        layers.iter().map(|&l| cap[l].clone().ok_or_else(|| Error::Internal(format!("missing tapped layer {l}")))).collect()
    }

    /// Cached forward pass returning `(logits, tapped_residual)` at `tap_layer`.
    ///
    /// `logits` is `[T, vocab]` (`[1, vocab]` when `last_only`), bit-identical to [`LlamaModel::forward`].
    /// `tapped_residual` is the post-block (post-steering) residual at `tap_layer`, shape `[T, hidden]`
    /// (`[1, hidden]` when `last_only`), before block `tap_layer + 1`'s pre-norm and before `self.norm`.
    pub fn forward_tapped(&self, tokens: &[u32], cache: &mut KvCache, last_only: bool, tap_layer: usize) -> Result<(Array, Array)> {
        self.check_tappable()?;
        if tap_layer >= self.layers.len() {
            return Err(inv(format!("tap_layer {tap_layer} out of range for {} layers", self.layers.len())));
        }
        self.forward_tapped_in(tokens, cache, last_only, tap_layer, Call::Own)
    }

    fn forward_tapped_in(&self, tokens: &[u32], cache: &mut KvCache, last_only: bool, tap_layer: usize, call: Call) -> Result<(Array, Array)> {
        let t = tokens.len();
        if let Some(c) = cache.config().chunk() && t > c {
            let end = call.rope_len().unwrap_or((cache.len() + t) as u64);
            let mut ck = cache.checkpoint()?;
            let mut run_chunks = |cache: &mut KvCache| -> Result<(Array, Array)> {
                let (mut l_rows, mut t_rows) = (vec![], vec![]);
                for (n, part) in tokens.chunks(c).enumerate() {
                    cache.begin_chunk(&mut ck, part.len())?;
                    if (n + 1) * c >= t || !last_only {
                        let (y, tp) = self.forward_tapped_in(part, cache, last_only, tap_layer, Call::Chunk { rope_end: end })?;
                        let mut roots = cache.arrays();
                        roots.extend([&y, &tp]);
                        crate::eval(&roots)?;
                        l_rows.push(y);
                        t_rows.push(tp);
                    } else {
                        self.hidden_tapped(part, Some(cache), Some(end), self.layers.len() - 1, &vec![false; self.layers.len()], false)?;
                        crate::eval(&cache.arrays())?;
                    }
                }
                let cat = |mut xs: Vec<Array>| -> Result<Array> {
                    if xs.len() == 1 { Ok(xs.swap_remove(0)) } else { Array::try_concatenate(&xs.iter().collect::<Vec<_>>(), 0) }
                };
                Ok((cat(l_rows)?, cat(t_rows)?))
            };
            let out = run_chunks(cache);
            if out.is_err() { cache.rollback(ck); }
            return out;
        }
        let atomic = t > 1 && self.config.hybrid.is_some() && matches!(call, Call::Own);
        let run = |cache: &mut KvCache| -> Result<(Array, Array)> {
            let mut mask = vec![false; self.layers.len()];
            mask[tap_layer] = true;
            let (x, mut cap) = self.hidden_tapped(tokens, Some(cache), call.rope_len(), self.layers.len() - 1, &mask, false)?;
            let tap = cap[tap_layer].take().ok_or_else(|| Error::Internal("missing tapped residual".into()))?;
            let (xh, th) = if last_only { (x.try_slice(0, t - 1, t)?, tap.try_slice(0, t - 1, t)?) } else { (x, tap) };
            Ok((self.logits_from_hidden(&xh)?, th))
        };
        if !atomic {
            let undo = cache.graph_undo();
            let res = run(cache);
            if res.is_err() {
                cache.restore_graph_undo(undo);
            }
            return res;
        }
        let ck = cache.checkpoint_chunk(t)?;
        let out = run(cache).and_then(|(y, tp)| {
            let mut roots = cache.arrays();
            roots.extend([&y, &tp]);
            crate::eval(&roots)?;
            Ok((y, tp))
        });
        if out.is_err() { cache.rollback(ck); }
        out
    }

    fn hidden_tapped(&self, tokens: &[u32], cache: Option<&mut KvCache>, rope_len: Option<u64>, stop_at: usize, tap_mask: &[bool], pre_mlp: bool) -> Result<(Array, Vec<Option<Array>>)> {
        let (c, t) = (&self.config, tokens.len());
        if t == 0 { return Err(inv("forward needs at least one token")); }
        self.check_tappable()?;
        let offset = match &cache {
            Some(c) if c.num_layers() != self.layers.len() => return Err(inv(format!("cache has {} layers, model {}", c.num_layers(), self.layers.len()))),
            Some(c) => c.len(),
            None => 0,
        };
        if let Some(ad) = &self.adapter {
            ad.check_model(self)?;
        }
        if pre_mlp && (self.muse.is_some() || self.gemma4.is_some()) {
            // those forwards only capture the post-block residual
            return Err(Error::Unsupported("pre-MLP residual taps (MoE routing probes) are not supported on Muse or Gemma 4 models".into()));
        }
        if pre_mlp && self.gpt_oss.is_some() {
            // `SparseMoe::route_tokens` does not reproduce gpt-oss's softmax-over-selected routing
            return Err(Error::Unsupported("pre-MLP residual taps (MoE routing probes) are not supported on gpt-oss models".into()));
        }
        if let Some(l4) = &self.llama4 {
            return crate::llama4::forward_hidden_tapped(self, l4, tokens, 1, cache, rope_len, Some((stop_at, tap_mask, pre_mlp)));
        }
        if let Some(go) = &self.gpt_oss {
            return crate::gpt_oss::forward_hidden_tapped(self, go, tokens, 1, cache, rope_len, Some((stop_at, tap_mask)));
        }
        if let Some(mu) = &self.muse {
            return crate::muse::forward_hidden_tapped(self, mu, tokens, 1, cache, rope_len, Some((stop_at, tap_mask)));
        }
        if let Some(g4) = &self.gemma4 {
            return crate::gemma4::forward_hidden_tapped(self, g4, tokens, 1, cache, rope_len, Some((stop_at, tap_mask)));
        }
        let dev = self.device;
        let off32 = u32::try_from(offset).map_err(|_| Error::Unsupported("context beyond 2^32 tokens".into()))?;
        let rotary = c.hybrid.as_ref().map_or(c.head_dim, |h| h.rotary_dim);
        let end = rope_len.unwrap_or((offset + t) as u64);
        let (cos, sin) = crate::rope::scaled_tables(off32, t, rotary, c.rope_theta, &c.rope_scaling, end, dev)?;
        let (scale, mask) = (1.0 / (c.head_dim as f32).sqrt(), AttnMask::Causal { offset: off32, window: self.swa_window()? });
        let mut x = self.embed.forward(tokens, dev)?.try_reshape(&[1, t, c.hidden_size])?;
        let q_temp = crate::nn::attn_temp_scale_array(c.attn_temp_scale, offset, t, x.dtype(), dev)?;
        let (mut new_kv, mut new_lin) = (Vec::new(), Vec::new());
        let mut captured: Vec<Option<Array>> = vec![None; self.layers.len()];
        check(&self.steer, self.layers.len(), 1)?;
        let add = |a: &Array, b: &Array| a.try_binary(b, BinaryOp::Add);
        for (i, layer) in self.layers.iter().enumerate().take(stop_at + 1) {
            let lora = |m: crate::lora::Module| self.adapter.as_ref().and_then(|ad| ad.get(i, m));
            use crate::lora::Module as M;
            let h = layer.input_norm.forward(&x)?;
            x = match &layer.mixer {
                Mixer::Linear(la) => {
                    let prev = cache.as_deref().and_then(|c| c.linear_state(i)).cloned();
                    let ads = [M::InProjQkv, M::InProjZ, M::InProjB, M::InProjA, M::OutProj].map(lora);
                    let (y, st) = la.forward_adapted_with(&h, prev.as_ref(), &ads, self.effective_matmul())?;
                    if cache.is_some() { new_kv.push(None); new_lin.push(Some(st)); }
                    let x = add(&x, &y)?;
                    let hm = layer.post_attn_norm.forward(&x)?;
                    if pre_mlp && tap_mask[i] { captured[i] = Some(hm.try_reshape(&[t, c.hidden_size])?); }
                    if pre_mlp && i == stop_at { break; }
                    add(&x, &crate::lora::feed_forward(self, i, layer, &hm)?)?
                }
                Mixer::Attention(a) => {
                    let qkv = crate::lora::adapt_all(a.qkv.forward_with(&h, self.effective_matmul())?, &h, &[lora(M::Q), lora(M::K), lora(M::V)])?;
                    let [yq, yk, yv] = qkv.as_slice() else { return Err(Error::Internal("qkv yields three outputs".into())) };
                    let (yq, gate) = if a.output_gate {
                        let qg = yq.try_reshape(&[1, t, c.num_heads, 2 * c.head_dim])?;
                        (qg.try_slice(-1, 0, c.head_dim)?, Some(qg.try_slice(-1, c.head_dim, 2 * c.head_dim)?.try_reshape(&[1, t, c.num_heads * c.head_dim])?))
                    } else { (yq.clone(), None) };
                    let heads = |y: &Array, n: usize, nm: &Option<RmsNorm>| -> Result<Array> {
                        let y = y.try_reshape(&[1, t, n, c.head_dim])?;
                        match nm { Some(nm) => nm.forward(&y)?, None => y }.try_transpose(&[0, 2, 1, 3])
                    };
                    let q = heads(&yq, c.num_heads, &a.q_norm)?.try_rope(&cos, &sin, false)?;
                    let q = match &q_temp { Some(ts) => q.try_binary(ts, BinaryOp::Mul)?, None => q };
                    let k = heads(yk, c.num_kv_heads, &a.k_norm)?.try_rope(&cos, &sin, false)?;
                    let v = heads(yv, c.num_kv_heads, &None)?;
                    let o = match cache.as_deref() {
                        None => crate::AttnImpl::Exact.attend(&q, &k, &v, scale, mask)?,
                        Some(cache) => { let (o, kv) = self.attend_swa(cache, i, &q, &k, &v, scale, false)?; new_kv.push(Some(kv)); new_lin.push(None); o }
                    };
                    let o = o.try_transpose(&[0, 2, 1, 3])?.try_reshape(&[1, t, c.num_heads * c.head_dim])?;
                    let o = match &gate {
                        Some(g) => o.try_binary(&crate::linear::sigmoid_f32(&g.try_astype(Dtype::F32)?)?.try_astype(o.dtype())?, BinaryOp::Mul)?,
                        None => o,
                    };
                    let yo = crate::lora::linear_adapted(&a.o, &o, lora(M::O), self.effective_matmul())?;
                    let x = add(&x, &yo)?;
                    let hm = layer.post_attn_norm.forward(&x)?;
                    if pre_mlp && tap_mask[i] { captured[i] = Some(hm.try_reshape(&[t, c.hidden_size])?); }
                    if pre_mlp && i == stop_at { break; }
                    let yd = crate::lora::feed_forward(self, i, layer, &hm)?;
                    add(&x, &yd)?
                }
            };
            x = hook(&self.steer, i, x, offset, end as usize)?;
            if !pre_mlp && tap_mask[i] { captured[i] = Some(x.try_reshape(&[t, c.hidden_size])?); }
        }
        if let Some(cache) = cache { cache.commit(new_kv, new_lin, t); }
        Ok((x.try_reshape(&[t, c.hidden_size])?, captured))
    }
}
