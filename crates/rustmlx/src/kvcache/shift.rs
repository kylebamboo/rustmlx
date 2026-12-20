//! Context shift (`rustmlx serve --context-shift`, llama.cpp semantics): drop cached positions
//! `n_keep .. n_keep + n_discard` and move the later ones down by `n_discard`, re-rotating their
//! cached keys by `-n_discard` positions (`R(p - d) = R(-d) R(p)`, so no recompute is needed).
//!
//! Supported: stateless standard-RoPE attention models (plain, Linear, Llama-3 or YaRN scaling)
//! with a full-history unquantised cache. Refused: recurrent / hybrid state, per-layer, model-wide
//! (Mistral / Mixtral `sliding_window`) or external sliding windows, Qwen4 QSA, MLA, the other
//! special architectures, dynamic NTK and position-dependent attention temperature (their keys or
//! masks depend on absolute positions beyond the rotation), and quantised KV (re-quantisation
//! would change the stored rows).

use super::{KvCache, KvCacheConfig};
use crate::array::Array;
use crate::nn::LlamaModel;
use crate::rope::Scaling;
use crate::{Device, Error, Result};

/// Why `model` with cache mode `cfg` cannot context-shift, if it cannot.
pub(crate) fn context_shift_unsupported(model: &LlamaModel, cfg: &KvCacheConfig) -> Option<&'static str> {
    let c = &model.config;
    if model.qwen4.is_some()
        || model.llama4.is_some()
        || model.inkling2.is_some()
        || model.muse.is_some()
        || model.gemma4.is_some()
        || model.deepseek2.is_some()
        || model.glm5.is_some()
        || model.nemotron_h.is_some()
    {
        return Some("this architecture (QSA / iRoPE / MLA / per-layer windows / recurrent state) has no position-free key rotation");
    }
    if model.gpt_oss.is_some() {
        // its window lives in the gpt-oss extra, not `config.sliding_window`
        return Some("gpt-oss's sliding-window layers would see shifted keys inside their window that were outside it");
    }
    if c.hybrid.is_some() {
        return Some("hybrid models carry recurrent state that cannot be shifted");
    }
    if c.layer_attn.is_some() {
        return Some("per-layer attention layouts are not supported");
    }
    if c.sliding_window.is_some() {
        return Some("the model's sliding-window attention would see shifted keys inside its window that were outside it");
    }
    if c.attn_temp_scale.is_some() {
        return Some("position-dependent attention temperature is not supported");
    }
    if matches!(c.rope_scaling, Scaling::Dynamic { .. }) {
        return Some("dynamic NTK RoPE depends on the sequence length");
    }
    if cfg.window.is_some() {
        return Some("sliding-window KV caches are not supported");
    }
    if cfg.quant.is_some() {
        return Some("quantised KV caches are not supported (re-quantising would change the rows)");
    }
    None
}

/// The cos/sin tables `[n, dims/2]` rotating every row by `-delta` positions (no attention
/// factor: the cached keys already carry it).
pub(crate) fn delta_tables(dims: usize, base: f64, scaling: &Scaling, delta: usize, n: usize, device: Device) -> Result<(Array, Array)> {
    let d32 = u32::try_from(delta).map_err(|_| Error::Unsupported("context shift beyond 2^32 positions".into()))?;
    let inv = reference::rope::inv_freq(dims, base, scaling, 0);
    let (c, s) = reference::rope::tables_from_inv_freq(d32, 1, &inv, 1.0, 1.0);
    let half = inv.len();
    let cos: Vec<f32> = (0..n).flat_map(|_| c.iter().copied()).collect();
    let sin: Vec<f32> = (0..n).flat_map(|_| s.iter().map(|x| -x)).collect();
    Ok((Array::from_slice(&cos, &[n, half], device)?, Array::from_slice(&sin, &[n, half], device)?))
}

/// Keys `k` `[1, H, n, D]` cached at positions `p` re-rotated to positions `p - delta`.
pub(crate) fn rerotate_keys(k: &Array, dims: usize, base: f64, scaling: &Scaling, delta: usize) -> Result<Array> {
    let n = k.shape()[2];
    let (cos, sin) = delta_tables(dims, base, scaling, delta, n, k.device())?;
    k.try_rope(&cos, &sin, false)
}

impl KvCache {
    /// Discard positions `n_keep .. n_keep + n_discard` (llama.cpp's context shift) and move
    /// the rest down, re-rotating their keys. The cache must belong to `model`.
    pub(crate) fn shift_context(&mut self, model: &LlamaModel, n_keep: usize, n_discard: usize) -> Result<()> {
        if let Some(why) = context_shift_unsupported(model, &self.config) {
            return Err(Error::Unsupported(format!("context shift: {why}")));
        }
        if self.has_recurrent_state() || self.mla_kv.iter().any(Option::is_some) || self.poisoned {
            return Err(Error::Unsupported("context shift needs a pure-attention cache".into()));
        }
        if self.has_mm_positions() {
            return Err(Error::Unsupported("context shift: the cache holds image tokens (multi-axis positions)".into()));
        }
        let len = self.len;
        if n_discard == 0 || n_keep + n_discard > len {
            return Err(Error::InvalidArgument(format!("context shift: keep {n_keep} + discard {n_discard} outside {len} cached tokens")));
        }
        crate::eval(&self.arrays())?;
        let c = &model.config;
        let rotary = c.hybrid.as_ref().map_or(c.head_dim, |h| h.rotary_dim);
        let tail = (n_keep + n_discard, len);
        let mut layers = Vec::with_capacity(self.layers.len());
        for l in &self.layers {
            layers.push(match l {
                None => None,
                Some((k, v)) => {
                    let kt = rerotate_keys(&k.try_slice(2, tail.0, tail.1)?, rotary, c.rope_theta, &c.rope_scaling, n_discard)?;
                    let vt = v.try_slice(2, tail.0, tail.1)?;
                    let join = |store: &Array, t: Array| -> Result<Array> {
                        if n_keep == 0 {
                            return t.try_contiguous();
                        }
                        let head = store.try_slice(2, 0, n_keep)?;
                        if tail.0 == tail.1 {
                            return head.try_contiguous();
                        }
                        Array::try_concatenate(&[&head, &t], 2)
                    };
                    Some((join(k, kt)?, join(v, vt)?))
                }
            });
        }
        self.layers = layers;
        self.spec_steps = None;
        self.capture_spec_steps = false;
        self.len = len - n_discard;
        crate::eval(&self.arrays())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Re-rotating keys cached at `p` by `-d` equals rotating the raw keys at `p - d` (to f32
    /// rounding of the two-step rotation), for plain and YaRN-style tables, full and partial dims.
    #[test]
    fn rerotation_matches_recomputed_keys() {
        let dev = Device::Gpu;
        let (h, n, d) = (2usize, 7usize, 16usize);
        let raw: Vec<f32> = (0..h * n * d).map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.02).collect();
        let k = Array::from_slice(&raw, &[1, h, n, d], dev).unwrap();
        for (dims, scaling) in [(16, Scaling::None), (8, Scaling::Linear { factor: 2.0 })] {
            for (p0, delta) in [(40u32, 17usize), (3000, 1234)] {
                let (c1, s1) = crate::rope::scaled_tables(p0, n, dims, 10000.0, &scaling, 0, dev).unwrap();
                let cached = k.try_rope(&c1, &s1, false).unwrap();
                let shifted = rerotate_keys(&cached, dims, 10000.0, &scaling, delta).unwrap();
                let p1 = p0 - u32::try_from(delta).unwrap();
                let (c2, s2) = crate::rope::scaled_tables(p1, n, dims, 10000.0, &scaling, 0, dev).unwrap();
                let want = k.try_rope(&c2, &s2, false).unwrap();
                let (a, b) = (shifted.to_vec().unwrap(), want.to_vec().unwrap());
                let err = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
                assert!(err < 2e-5, "dims {dims} p0 {p0} delta {delta}: max |err| {err}");
                // the pass-through features beyond `dims` are untouched
                for (i, (x, y)) in a.iter().zip(&b).enumerate() {
                    if i % d >= dims {
                        assert_eq!(x.to_bits(), y.to_bits());
                    }
                }
            }
        }
    }
}
