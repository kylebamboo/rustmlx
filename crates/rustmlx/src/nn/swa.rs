//! Uniform sliding-window attention of the generic decoder ([`super::Config::sliding_window`]:
//! Mistral / Mixtral v0.1 and Phi-3 configs with `sliding_window < max_position_embeddings`, and
//! GGUF `{arch}.attention.sliding_window` on the generic architectures).
//!
//! Every attention layer masks keys with `p - j >= W` (`AttnMask::Causal { offset, window: W }`,
//! HF's sliding-window causal mask). The default (full) cache keeps every row, as Gemma 4's SWA
//! layers do, and each call attends over the window's rows only; `--kv-window N` with `N <= W` and
//! no sinks bounds memory instead (its ring already hides every key the model's window hides).

use super::{KvCache, KvCacheConfig, LlamaModel};
use crate::{Array, Error, Result};

impl LlamaModel {
    /// The model's own window `W` (`0`: full causal attention).
    pub(crate) fn swa_window(&self) -> Result<u32> {
        self.config.sliding_window.map_or(Ok(0), |w| u32::try_from(w).map_err(|_| Error::Unsupported(format!("sliding_window {w} is beyond 2^32"))))
    }

    /// Why a cache in mode `cfg` cannot honour the model's sliding window, if it cannot.
    pub(crate) fn swa_cache_unsupported(&self, cfg: &KvCacheConfig) -> Option<String> {
        let w = self.config.sliding_window?;
        match cfg.window {
            Some(n) if n <= w && cfg.sinks == 0 => None,
            Some(n) => Some(format!(
                "--kv-window {n} with {} sinks would show keys beyond the model's sliding_window {w}: use --kv-window <= {w} without sinks, or no --kv-window",
                cfg.sinks
            )),
            None if cfg.quant.is_some() => Some(format!("the model's sliding_window {w} needs a full unquantised KV cache or --kv-window <= {w}: --kv-quant is not supported")),
            None => None,
        }
    }

    /// Attention of layer `i` against `cache` with the model's window: the cache's per-layer window
    /// `W` on a full cache, none on a `--kv-window N <= W` ring (which hides every key `W` does).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attend_swa(&self, cache: &KvCache, i: usize, q: &Array, k: &Array, v: &Array, scale: f32, fast: bool) -> Result<(Array, (Array, Array))> {
        if let Some(why) = self.swa_cache_unsupported(cache.config()) {
            return Err(Error::Unsupported(why));
        }
        let w = if cache.config().window.is_some() { 0 } else { self.swa_window()? };
        cache.attend_window_mode(i, q, k, v, scale, w, self.attn_impl, fast)
    }
}
