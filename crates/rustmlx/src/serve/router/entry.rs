//! Per-model configuration of the multi-model router.

use crate::serve::ServeConfig;
use crate::{AttnImpl, Device, ExecMode, MatmulImpl};
use std::path::PathBuf;

/// Per-model configuration in a multi-model router.
#[derive(Clone, Debug)]
pub struct ModelEntryConfig {
    pub alias: String,
    /// Model directory or `.gguf` path (`None` only for pre-loaded in-memory Rust API models).
    pub path: Option<PathBuf>,
    pub draft_path: Option<PathBuf>,
    /// Vision projector GGUF (`--mmproj`): gives this model image input.
    pub mmproj: Option<PathBuf>,
    /// Per-image token budget overrides `(min, max)` for the projector (`None` = its default).
    pub image_tokens: (Option<usize>, Option<usize>),
    pub serve: ServeConfig,
    /// Deficit WRR scheduling weight (`>= 1`, default `1`).
    pub weight: u32,
    /// Per-model bounded queue depth (`0` = unbounded; default `64`).
    pub max_queue_depth: usize,
    /// Pinned models are never evicted by LRU memory pressure.
    pub pinned: bool,
    /// Whether to load this model at router startup.
    pub preload: bool,
    /// Per-model override for on-demand auto-loading (`None` inherits `RouterConfig::auto_load`).
    pub auto_load: Option<bool>,
    pub device: Device,
    pub exec_mode: ExecMode,
    pub attn_impl: AttnImpl,
    pub matmul_impl: MatmulImpl,
    pub f32_residual: bool,
    /// Optional explicit byte estimate override (mainly for tests / in-memory models).
    pub estimated_bytes_override: Option<u64>,
}

impl ModelEntryConfig {
    pub fn from_serve(alias: impl Into<String>, path: Option<PathBuf>, mut serve: ServeConfig) -> Self {
        let alias = alias.into();
        serve.alias = alias.clone();
        let max_queue_depth = serve.max_queue_depth;
        ModelEntryConfig {
            alias,
            path,
            draft_path: None,
            mmproj: None,
            image_tokens: (None, None),
            serve,
            weight: 1,
            max_queue_depth,
            pinned: false,
            preload: true,
            auto_load: None,
            device: Device::Gpu,
            exec_mode: ExecMode::Fast,
            attn_impl: AttnImpl::Exact,
            matmul_impl: MatmulImpl::Exact,
            f32_residual: false,
            estimated_bytes_override: None,
        }
    }
}
