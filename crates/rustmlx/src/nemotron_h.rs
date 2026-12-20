//! Nemotron-H (`general.architecture = "nemotron_h"` / `"nemotron_h_moe"`; NVIDIA Nemotron-3
//! Nano / Super): a stack of single-mixer blocks `x = x + mixer(norm(x))`, each block a Mamba2
//! mixer ([`crate::mamba2`]), a NoPE grouped-query attention, a squared-ReLU MLP, or a sparse MoE
//! (sigmoid routing with a selection bias, squared-ReLU experts without a gate projection, an
//! always-on shared expert, optional latent projections). Mirrors the GGUF reference's
//! `llama_model_nemotron_h*::graph`; the contract is docs/FP_CONTRACT_NEMOTRON_H.md.
//!
//! The Mamba2 layers keep a [`crate::linear::LinearState`] in the cache's linear slots, the
//! attention layers a K/V store; MoE and MLP layers keep nothing.

use crate::array::Array;
use crate::mamba2::{Mamba2Config, Mamba2Layer};
use crate::moe::{Experts, V3RoutingConfig, combine, route_v3};
use crate::nn::{Attention, LlamaModel, Linear, RmsNorm};
use crate::{BinaryOp, Result};

mod forward;
pub(crate) use forward::forward_hidden;

/// The token mixer of a block.
pub enum NhMixer {
    Mamba(Box<Mamba2Layer>),
    /// NoPE grouped-query attention (`q`, `k`, `v` stacked when possible, `o`).
    Attention(Attention),
    /// Dense feed-forward `down(relu(up(x))^2)`.
    Mlp { up: Linear, down: Linear },
    Moe(Box<NhMoe>),
}

/// One block: the pre-norm (`attn_norm`) and its mixer.
pub struct NhBlock {
    pub norm: RmsNorm,
    pub mixer: NhMixer,
}

/// Sparse MoE of a Nemotron-H block.
pub struct NhMoe {
    /// Router `[E, D]` (f32 in the files).
    pub router: Linear,
    /// Selection bias `[E]` (`exp_probs_b`), f32: added to the sigmoid scores to pick experts only.
    pub exp_probs_b: Array,
    pub up: Experts,
    pub down: Experts,
    /// Shared expert `down(relu(up(x))^2)` on the block's input.
    pub shared_up: Linear,
    pub shared_down: Linear,
    /// Latent projections around the routed experts (`D -> L`, `L -> D`; Nemotron-3 Super).
    pub latent: Option<(Linear, Linear)>,
    pub top_k: usize,
    pub norm_topk_prob: bool,
    pub scale: f32,
}

/// Architecture-level configuration beyond [`crate::nn::Config`].
#[derive(Clone, Debug, PartialEq)]
pub struct NemotronHConfig {
    pub mamba: Mamba2Config,
    /// The mixer kind of each block.
    pub kinds: Vec<NhKind>,
    /// Per block: the dense feed-forward size (`feed_forward_length`; the expert size on MoE blocks).
    pub ff: Vec<usize>,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    /// Routing: renormalise the selected scores, then scale (`expert_weights_norm` / `_scale`).
    pub norm_topk_prob: bool,
    pub routed_scale: f32,
}

/// The mixer kind of a block.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum NhKind {
    Mamba,
    Attention,
    Mlp,
    Moe,
}

/// Nemotron-H configuration and blocks on [`LlamaModel`] (whose own `layers` are empty).
pub struct NemotronHExtra {
    pub config: NemotronHConfig,
    pub layers: Vec<NhBlock>,
}

/// `relu(x)^2` of an f32 array (`max(x, 0) * max(x, 0)`, each op rounded).
pub fn relu_sq(x: &Array) -> Result<Array> {
    let r = x.try_binary(&Array::scalar(0.0, x.device())?.try_astype(x.dtype())?, BinaryOp::Maximum)?;
    r.try_binary(&r, BinaryOp::Mul)
}

impl NhMoe {
    /// The MoE block on `h` `[rows, D]`: `[rows, D]`.
    pub fn forward(&self, h: &Array, mm: crate::MatmulImpl) -> Result<Array> {
        let (rows, d) = (h.shape()[0], h.shape()[1]);
        let dt = h.dtype();
        let logits = self.router.forward_with(h, mm)?;
        let cfg = V3RoutingConfig { sigmoid_routing: true, routed_scaling_factor: self.scale, n_group: 1, topk_group: 1 };
        let (idx, w) = route_v3(&logits, self.top_k, self.norm_topk_prob, &cfg, Some(&self.exp_probs_b), dt)?;
        // the shared expert reads the block input; the routed experts the latent when there is one
        let inp = match &self.latent {
            Some((down, _)) => down.forward_with(h, mm)?,
            None => h.clone(),
        };
        let width = inp.shape()[1];
        let hb = inp.try_reshape(&[rows, 1, width])?.try_broadcast_to(&[rows, self.top_k, width])?;
        let a = relu_sq(&self.up.forward_with(&hb, &idx, mm)?)?;
        let y = self.down.forward_with(&a, &idx, mm)?;
        let mut routed = combine(&w, &y)?;
        if let Some((_, up)) = &self.latent {
            routed = up.forward_with(&routed, mm)?;
        }
        let shared = self.shared_down.forward_with(&relu_sq(&self.shared_up.forward_with(h, mm)?)?, mm)?;
        let out = routed.try_binary(&shared, BinaryOp::Add)?;
        debug_assert_eq!(out.shape(), [rows, d]);
        Ok(out)
    }

    /// Every array of the block (resident-weight accounting, tests).
    pub fn arrays(&self) -> Vec<Array> {
        let mut v = vec![self.exp_probs_b.clone()];
        for l in [&self.router, &self.shared_up, &self.shared_down].into_iter().chain(self.latent.iter().flat_map(|(a, b)| [a, b])) {
            crate::mtp::lin_arrays(l, &mut v);
        }
        v.extend(self.up.arrays());
        v.extend(self.down.arrays());
        v
    }
}

impl NhMixer {
    /// The kind of this mixer.
    pub fn kind(&self) -> NhKind {
        match self {
            NhMixer::Mamba(_) => NhKind::Mamba,
            NhMixer::Attention(_) => NhKind::Attention,
            NhMixer::Mlp { .. } => NhKind::Mlp,
            NhMixer::Moe(_) => NhKind::Moe,
        }
    }
}

/// Bytes of the f32 intermediates one block of a `t`-token call holds at once, the largest over the
/// blocks: a Mamba2 layer keeps the projection, the conv window, its tap products and sums (at most
/// six `[t, C]` arrays) and four `[t, inner]` arrays of the scan / gate / norm; an MoE block the
/// expert up / squared-ReLU / down rows (`[t, k, ff]`, `[t, k, D]`) and the shared expert's. The forward evaluates a
/// multi-token call block by block, so one block's worth is live (measured at Nano's shapes: 0.65x
/// of the estimate).
fn block_transient(nh: &NemotronHExtra, hidden: usize, heads: usize, t: usize, context: usize) -> usize {
    let m = &nh.config.mamba;
    let f = |words: usize| t.saturating_mul(words).saturating_mul(4);
    let blk = |b: &NhBlock, i: usize| match &b.mixer {
        NhMixer::Mamba(_) => f(m.in_proj_dim() + 6 * m.conv_dim() + 4 * m.inner()),
        // the `[heads, t, context]` f32 scores (the softmax reuses them)
        NhMixer::Attention(_) => f(4 * hidden + heads * context.max(t)),
        NhMixer::Mlp { .. } => f(3 * nh.config.ff[i] + hidden),
        NhMixer::Moe(e) => f(e.top_k * (3 * nh.config.ff[i] + 2 * hidden) + 2 * e.shared_up.out_features() + 2 * hidden),
    };
    nh.layers.iter().enumerate().map(|(i, b)| blk(b, i)).max().unwrap_or(0)
}

/// Bytes of one cache's recurrent states and the activations they need, for `kv_estimate`:
/// (stored, checkpoint, transient), `None` when the model is not Nemotron-H.
pub(crate) fn state_estimate(m: &LlamaModel, prompt: usize, context: usize, config: &crate::kvcache::KvCacheConfig, usage: crate::kvcache::KvUse) -> Option<(usize, usize, usize)> {
    let nh = m.nemotron_h.as_deref()?;
    let call = if usage == crate::kvcache::KvUse::MultiTurn { prompt.max(context.saturating_sub(prompt)) } else { prompt };
    let t = config.chunk().map_or(call, |c| c.min(call)).max(1);
    let c = &nh.config.mamba;
    let bucket = crate::alloc::bucket;
    let layers = nh.config.kinds.iter().filter(|&&k| k == NhKind::Mamba).count();
    let conv = bucket((c.conv_kernel - 1) * c.conv_dim() * 4);
    let s = c.heads * c.head_dim * c.state * 4;
    let stored = layers * (conv + bucket(s));
    // the scan's packed [state | y] and the state copy, plus the f32 buffers of the widest block of one call
    let transient = bucket(s + t * c.inner() * 4) + bucket(s) + bucket(block_transient(nh, m.config.hidden_size, m.config.num_heads, t, context));
    let later = usage == crate::kvcache::KvUse::MultiTurn;
    (stored > 0).then_some((stored, if later { stored } else { 0 }, if t > 1 { transient } else { 0 }))
}

