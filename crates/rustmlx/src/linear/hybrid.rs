//! Glue between the hybrid decoder and the rest of the engine: KV estimates that include
//! linear states, chunked/atomic forward calls, and the activation dtype.

use crate::array::Array;
use crate::nn::Linear;
use crate::{Dtype, Result};

impl crate::kvcache::KvEstimate {
    /// Adds the linear-attention layers' recurrent states: `bytes` stored (constant in the
    /// context), `checkpoint` (the pre-call states a chunked call holds for its rollback) and
    /// `transient` (one multi-token call's state buffers), each to its field and to the peak.
    pub fn with_linear_states(mut self, bytes: usize, checkpoint: usize, transient: usize) -> crate::kvcache::KvEstimate {
        self.bytes = self.bytes.saturating_add(bytes);
        self.checkpoint_bytes = self.checkpoint_bytes.saturating_add(checkpoint);
        self.transient_bytes = self.transient_bytes.saturating_add(transient);
        self.peak_bytes = self.peak_bytes.saturating_add(bytes).saturating_add(checkpoint).saturating_add(transient);
        self
    }
}


/// How `LlamaModel::forward_in` runs: as a call of its own, or as one chunk of a chunked call,
/// which holds the call's checkpoint (the chunk is not atomic by itself) and passes the call's
/// end as dynamic NTK RoPE's L.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Call {
    Own,
    Chunk { rope_end: u64 },
}

impl Call {
    /// Dynamic NTK's L for `hidden` (`None`: offset + T).
    pub(crate) fn rope_len(self) -> Option<u64> {
        match self {
            Call::Own => None,
            Call::Chunk { rope_end } => Some(rope_end),
        }
    }
}

/// A hybrid's multi-token call of `t` tokens that runs as one chunk at the top level
/// (`atomic = Some(t)`) builds and evaluates its logits with the new linear states inside
/// `forward`, so it is atomic: a one-chunk checkpoint, rolled back on any error. Otherwise `run`
/// just builds the lazy logits (decode steps; a chunked call's chunks, under its checkpoint).
pub(crate) fn atomic_call(cache: &mut crate::kvcache::KvCache, atomic: Option<usize>, run: impl FnOnce(&mut crate::kvcache::KvCache) -> Result<Array>) -> Result<Array> {
    let Some(t) = atomic else { return run(cache) };
    let ck = cache.checkpoint_chunk(t)?;
    let out = run(cache).and_then(|y| eval_with_states(&y, cache).map(|()| y));
    if out.is_err() {
        cache.rollback(ck);
    }
    out
}

/// Evaluate `y` with every array `cache` holds (a multi-token call's new linear states are not
/// inputs of its logits; left pending they would pin each layer's conv input and `[S | y]`).
pub(crate) fn eval_with_states(y: &Array, cache: &crate::kvcache::KvCache) -> Result<()> {
    let mut roots = cache.arrays();
    if let Some(ref hc) = cache.qwen4_last_res_hc {
        roots.push(hc);
    }
    roots.push(y);
    crate::eval(&roots)
}

/// `LlamaModel::kv_estimate`: KV rows for the full-attention layers only (activations in the
/// embedding's dtype), plus the linear layers' states ([`state_estimate`]).
pub(crate) fn kv_estimate(m: &crate::nn::LlamaModel, prompt: usize, context: usize, reserve: usize, config: &crate::kvcache::KvCacheConfig, usage: crate::kvcache::KvUse) -> crate::kvcache::KvEstimate {
    // Qwen4's QSA indexer and MTP stores size themselves from the context, not from the hint
    let reserve = if m.qwen4.is_some() { 0 } else { reserve };
    let c = &m.config;
    let layers = match (&m.inkling2, &m.nemotron_h) {
        _ if m.nanbeige.is_some() => m.cache_layers(),
        (Some(ink), _) => ink.config.cache_slots(),
        (_, Some(nh)) => nh.config.kinds.iter().filter(|&&k| k == crate::nemotron_h::NhKind::Attention).count(),
        _ => m.layers.iter().filter(|l| l.attn().is_some()).count(),
    };
    let dt = m.activation_dtype();
    let dims = crate::kvcache::KvDims { layers, heads: c.num_heads, kv_heads: c.num_kv_heads, head_dim: c.head_dim, dt, device: m.device, attn: m.attn_impl };
    let mut est = crate::kvcache::estimate_reserved(&dims, prompt, context, reserve, config, usage);
    if let Some(q4) = &m.qwen4 {
        crate::qwen4::adjust_kv_estimate(&mut est, q4, c, dt, prompt, context, config, usage);
    }
    if let Some(ink) = &m.inkling2 {
        crate::inkling2::adjust_kv_estimate(&mut est, ink, c, dt, m.device, prompt, context, config, usage);
    }
    if let Some(g4) = &m.gemma4 {
        crate::gemma4::adjust_kv_estimate(&mut est, g4, c, dt, m.device, m.attn_impl, prompt, context, reserve, config, usage);
    }
    if let Some(ds) = &m.deepseek2 {
        crate::deepseek2::adjust_kv_estimate(&mut est, ds, dt, context, config);
    }
    if let Some(l4) = &m.llama4
        && l4.config.attn_chunk_size > 0
        && context > l4.config.attn_chunk_size
        && config.store_dt(dt) != dt
    {
        let span = l4.config.attn_chunk_size;
        let widen = 2usize.saturating_mul(crate::alloc::bucket(c.num_kv_heads.saturating_mul(span).saturating_mul(c.head_dim).saturating_mul(dt.size())));
        est.transient_bytes = est.transient_bytes.saturating_add(widen);
        est.peak_bytes = est.peak_bytes.saturating_add(widen);
    }
    let Some((b, ck, tr)) = super::state_estimate(m, dt, prompt, context, config, usage).or_else(|| crate::nemotron_h::state_estimate(m, prompt, context, config, usage)) else { return est };
    // a later unchunked multi-token call is atomic on a hybrid too: on the CPU stream in window
    // mode its checkpoint holds the whole KV stores (at most what they store), not only a
    // chunked call's
    if usage == crate::kvcache::KvUse::MultiTurn && config.window.is_some() && m.device == crate::Device::Cpu {
        let extra = est.bytes.saturating_sub(est.checkpoint_bytes);
        est.checkpoint_bytes = est.checkpoint_bytes.saturating_add(extra);
        est.peak_bytes = est.peak_bytes.saturating_add(extra);
    }
    est.with_linear_states(b, ck, tr)
}

/// The activation dtype of a model whose embedding is `l` (the weights' dtype; f32 for GGUF).
pub(crate) fn activation_dtype(l: &Linear) -> Dtype {
    match l {
        Linear::Dense { w, .. } => w.dtype(),
        Linear::Quantized { scales, .. } => scales.dtype(),
        Linear::Gguf { .. } => Dtype::F32,
    }
}
