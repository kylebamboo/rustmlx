//! Greedy and sampled generation loops over [`LlamaModel::forward`].

use super::{KvCache, LlamaModel};
use crate::{Error, Result};

impl LlamaModel {
    /// Whether the `--low-mem` preset picks flash attention for this model (when `--attn` is not
    /// given): not Qwen4 (QSA), Inkling 2, Llama 4 or Gemma 4, and a head dim flash serves
    /// (`D <= 512`, T2 and T1).
    pub fn low_mem_flash(&self) -> bool {
        self.qwen4.is_none() && self.inkling2.is_none() && self.llama4.is_none() && self.gemma4.is_none() && self.config.head_dim <= crate::flash::MAX_D
    }

    /// Greedy decoding: feed `prompt`, then append argmax tokens until one of `stop` or
    /// `max_new` tokens. Calls `on_token` with each new token as soon as it is known.
    pub fn generate_greedy(&self, prompt: &[u32], max_new: usize, stop: &[u32], mut on_token: impl FnMut(u32)) -> Result<Vec<u32>> {
        let mut cache = self.new_cache();
        let mut out = vec![];
        let mut next = self.forward(prompt, &mut cache, true)?;
        for _ in 0..max_new {
            let tok = next.try_argmax(-1)?.to_bits()?[0];
            out.push(tok);
            on_token(tok);
            if stop.contains(&tok) {
                break;
            }
            next = self.forward(&[tok], &mut cache, true)?;
        }
        Ok(out)
    }

    /// Sampled decoding: as [`LlamaModel::generate_greedy`], but the token at step s is
    /// `random::sample(logits_s, params, key.fold_in(s))`. With temperature 0 it equals
    /// greedy decoding token for token. The same key gives the same tokens on every run and
    /// on either device.
    pub fn generate_sampled(
        &self,
        prompt: &[u32],
        max_new: usize,
        stop: &[u32],
        params: &crate::random::SamplingParams,
        key: crate::random::Key,
        on_token: impl FnMut(u32),
    ) -> Result<Vec<u32>> {
        self.generate_sampled_in(&mut self.new_cache(), prompt, max_new, stop, params, key, on_token)
    }

    /// As [`LlamaModel::generate_sampled`], continuing `cache` (of any mode, see
    /// [`LlamaModel::new_cache_with`]): the prompt is appended after the cached tokens.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_sampled_in(
        &self,
        cache: &mut KvCache,
        prompt: &[u32],
        max_new: usize,
        stop: &[u32],
        params: &crate::random::SamplingParams,
        key: crate::random::Key,
        mut on_token: impl FnMut(u32),
    ) -> Result<Vec<u32>> {
        params.validate()?;
        let mut out = vec![];
        let mut next = self.forward(prompt, cache, true)?;
        for s in 0..max_new {
            let step = u32::try_from(s).map_err(|_| Error::Unsupported("more than 2^32 sampled tokens".into()))?;
            let tok = crate::random::sample(&next, params, key.fold_in(step))?.to_bits()?[0];
            out.push(tok);
            on_token(tok);
            if stop.contains(&tok) {
                break;
            }
            next = self.forward(&[tok], cache, true)?;
        }
        Ok(out)
    }

    /// Sampled decoding with the extended reference-order Philox sampler chain
    /// (`docs/FP_CONTRACT_SAMPLING_EXT.md`), starting from a fresh default [`KvCache`].
    #[allow(clippy::too_many_arguments)]
    pub fn generate_with_sampler(
        &self,
        prompt: &[u32],
        max_new: usize,
        stop: &[u32],
        params: &crate::random::SamplerChainParams,
        state: &mut crate::random::SamplerState,
        key: crate::random::Key,
        on_token: impl FnMut(u32),
    ) -> Result<Vec<u32>> {
        self.generate_with_sampler_in(&mut self.new_cache(), prompt, max_new, stop, params, state, key, on_token)
    }

    /// As [`LlamaModel::generate_with_sampler`], continuing `cache` and reading `[1, V]` logits
    /// directly from unified memory after evaluating `[cache..., &next]` in one command buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_with_sampler_in(
        &self,
        cache: &mut KvCache,
        prompt: &[u32],
        max_new: usize,
        stop: &[u32],
        params: &crate::random::SamplerChainParams,
        state: &mut crate::random::SamplerState,
        key: crate::random::Key,
        mut on_token: impl FnMut(u32),
    ) -> Result<Vec<u32>> {
        params.validate().map_err(Error::InvalidArgument)?;
        let mut out = Vec::new();
        let mut next = self.forward(prompt, cache, true)?;
        for s in 0..max_new {
            let step = u32::try_from(s).map_err(|_| Error::Unsupported("more than 2^32 sampled tokens".into()))?;
            {
                let mut roots = cache.arrays();
                roots.push(&next);
                crate::eval(&roots)?;
            }
            let tok = crate::random::sample_chain(&next, params, state, key.fold_in(step))?;
            state.accept(tok);
            out.push(tok);
            on_token(tok);
            if stop.contains(&tok) {
                break;
            }
            next = self.forward(&[tok], cache, true)?;
        }
        Ok(out)
    }
}
