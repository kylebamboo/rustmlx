//! End-to-end GLM-5.3 / `Glm5Next` / `GlmMoeDsa` hybrid decoder model:
//! - 3:1 KDA (Kimi Delta Attention) + DSA (Dynamic Sparse MLA with `index_kpool=4`) layers
//! - 4-stream Manifold-Constrained Hyper-Connections (mHC, 20-iter Sinkhorn-Knopp)
//! - Hybrid `KvCache` reusing `linear` (KDA recurrent state), `mla_kv` (compressed latent KV),
//!   and `qwen4_idx_k` / `qwen4_idx_pool` (indexer key caches), with full atomic checkpointing.

use super::{
    DsaIndexShareCache, dsa_select_topk_kpool, dsa_sparse_mla, index_kpool_compress,
    kda_recurrence_mode, mhc_pre_mix_mode, mhc_sinkhorn_post_mix_mode,
};
use crate::deepseek2::{DeepSeek2Config, MlaQueryProj};
use crate::kvcache::{KvCache, NewLinear};
use crate::linear::LinearState;
use crate::nn::{FeedForward, Linear, LlamaModel, RmsNorm};
use crate::{Array, BinaryOp, Dtype, Error, Result};

/// Per-layer mixer type in a `Glm5Next` / `GlmMoeDsa` model.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Glm5LayerKind {
    /// Kimi Delta Attention (channel-wise diagonal decay linear attention).
    Kda,
    /// Dynamic Sparse Multi-head Latent Attention (MLA + optional KPool-DSA indexer).
    Dsa,
}

/// Hyper-parameters of a `Glm5Next` / `GlmMoeDsa` hybrid decoder.
#[derive(Clone, Debug, PartialEq)]
pub struct Glm5Config {
    /// Underlying MLA dimensions (`q_lora_rank`, `kv_lora_rank`, `d_nope`, `d_r`, `d_v`, `H`).
    pub mla: DeepSeek2Config,
    /// Per-layer mixer schedule (e.g. 3:1 KDA:DSA for GLM-5.3-Flash, or all-DSA for `glm_moe_dsa`).
    pub layer_types: Vec<Glm5LayerKind>,
    /// Number of mHC residual streams (`4` for GLM-5.3 4-stream mHC; `1` = standard single stream).
    pub hc_mult: usize,
    /// Sinkhorn-Knopp normalization iterations for mHC (`20` by default).
    pub mhc_sinkhorn_iters: usize,
    /// DSA Lightning Indexer head count (`0` disables indexer -> full MLA).
    pub index_num_heads: usize,
    /// DSA Lightning Indexer head dimension.
    pub index_head_dim: usize,
    /// DSA sparse attention top-k token budget.
    pub index_topk: usize,
    /// DSA KPool compression factor (default `4`).
    pub index_kpool: usize,
    /// Always append incomplete local tail tokens when `index_kpool > 1`.
    pub index_kpool_always_select_tail: bool,
    /// Reuse base step's DSA top-k indices across MTP draft/verify iterations.
    pub index_share_for_mtp_iteration: bool,
    /// Optional per-layer `IndexShare` group id (`Some(gid)` shares top-k across layers in group).
    pub index_share_groups: Vec<Option<usize>>,
    /// KDA linear-attention head counts, dimensions, and depthwise conv kernel width.
    pub kda_num_k_heads: usize,
    pub kda_num_v_heads: usize,
    pub kda_head_k_dim: usize,
    pub kda_head_v_dim: usize,
    pub kda_conv_kernel: usize,
    /// MLA layers apply no rotary embedding (Kimi-Linear: `mla_use_nope`); the rope slice of the
    /// query and the shared key passes through unrotated.
    pub mla_nope: bool,
}

impl Glm5Config {
    /// Default 3:1 KDA:DSA layer schedule (every 4th layer starting at index 3 is DSA).
    pub fn default_schedule(num_layers: usize, full_attn_interval: usize) -> Vec<Glm5LayerKind> {
        let interval = full_attn_interval.max(1);
        (0..num_layers)
            .map(|i| if (i + 1) % interval == 0 { Glm5LayerKind::Dsa } else { Glm5LayerKind::Kda })
            .collect()
    }
}

/// Per-sublayer 4-stream mHC mixing weights (`h_pre`, `h_post`, `h_res_logits`).
pub struct Glm5MhcWeights {
    /// Optional dynamic projection `[C -> 2 * n + n * n]` from mean-pooled stream hidden state.
    pub proj: Option<Linear>,
    /// Pre-mix bias `[n]` (`F32`; `sigmoid` produces `h_pre`).
    pub b_pre: Array,
    /// Post-mix bias `[n]` (`F32`; `2 * sigmoid` produces `h_post`).
    pub b_post: Array,
    /// Residual mixing logits bias `[n, n]` (`F32`; Sinkhorn-Knopp produces doubly-stochastic `H_res`).
    pub b_res: Array,
}

impl Glm5MhcWeights {
    /// Compute `(h_pre [B, T, n], h_post [B, T, n], h_res_logits [B, T, n, n])` in `F32`.
    fn coeffs(&self, x_streams: &Array, mm: crate::MatmulImpl) -> Result<(Array, Array, Array)> {
        let &[b, t, n, _c] = x_streams.shape() else {
            return Err(Error::Internal("Glm5MhcWeights: x_streams not 4-D".into()));
        };
        let dev = x_streams.device();
        let bp = self.b_pre.try_reshape(&[1, 1, n])?.try_astype(Dtype::F32)?;
        let bpost = self.b_post.try_reshape(&[1, 1, n])?.try_astype(Dtype::F32)?;
        let bres = self.b_res.try_reshape(&[1, 1, n, n])?.try_astype(Dtype::F32)?;

        let (pre_raw, post_raw, res_raw) = if let Some(proj) = &self.proj {
            let x_mean = x_streams.try_mean_axes(&[2], false)?; // [B, T, C]
            let dyn_p = proj.forward_with(&x_mean, mm)?.try_astype(Dtype::F32)?;
            let d_pre = dyn_p.try_slice(2, 0, n)?.try_binary(&bp, BinaryOp::Add)?;
            let d_post = dyn_p.try_slice(2, n, 2 * n)?.try_binary(&bpost, BinaryOp::Add)?;
            let d_res = dyn_p
                .try_slice(2, 2 * n, 2 * n + n * n)?
                .try_reshape(&[b, t, n, n])?
                .try_binary(&bres, BinaryOp::Add)?;
            (d_pre, d_post, d_res)
        } else {
            (
                bp.try_broadcast_to(&[b, t, n])?,
                bpost.try_broadcast_to(&[b, t, n])?,
                bres.try_broadcast_to(&[b, t, n, n])?,
            )
        };
        let h_pre = sigmoid_f32(&pre_raw, dev)?;
        let two = Array::scalar(2.0f32, dev)?;
        let h_post = sigmoid_f32(&post_raw, dev)?.try_binary(&two, BinaryOp::Mul)?;
        Ok((h_pre, h_post, res_raw))
    }
}

/// The q / k / v projections of a KDA block: one fused weight, or three (Kimi-Linear files mix
/// quantisation types between them, so they stay separate).
pub enum KdaQkv {
    Fused(Linear),
    Split { q: Linear, k: Linear, v: Linear },
}

impl KdaQkv {
    fn forward_with(&self, h: &Array, mm: crate::MatmulImpl) -> Result<Array> {
        match self {
            KdaQkv::Fused(l) => l.forward_with(h, mm),
            KdaQkv::Split { q, k, v } => {
                let (q, k, v) = (q.forward_with(h, mm)?, k.forward_with(h, mm)?, v.forward_with(h, mm)?);
                Array::try_concatenate(&[&q, &k, &v], 2)
            }
        }
    }

    /// The projection weights, in q, k, v order.
    pub fn linears(&self) -> Vec<&Linear> {
        match self {
            KdaQkv::Fused(l) => vec![l],
            KdaQkv::Split { q, k, v } => vec![q, k, v],
        }
    }
}

/// One Kimi Delta Attention (KDA) linear-attention sublayer.
pub struct Glm5KdaBlock {
    pub qkv: KdaQkv,
    pub conv_weight: Array,
    pub f_a: Linear,
    pub f_b: Linear,
    /// `A_log` (`exp` is the decay rate), or with [`Self::a_negated`] the stored `-exp(A_log)`.
    pub a_log: Array,
    /// `a_log` holds the already exponentiated, negated rate (Kimi-Linear GGUF `ssm_a`).
    pub a_negated: bool,
    pub dt_bias: Option<Array>,
    pub beta_proj: Linear,
    pub g_a: Linear,
    pub g_b: Option<Linear>,
    pub out_norm: RmsNorm,
    pub o_proj: Linear,
    pub hk: usize,
    pub hv: usize,
    pub dk: usize,
    pub dv: usize,
    pub conv_kernel: usize,
}

/// Lightning Indexer module attached to a DSA layer (`index_kpool=4`).
pub struct Glm5DsaIndexer {
    pub q_proj: Linear,
    pub k_proj: Linear,
    pub k_norm: Option<RmsNorm>,
    pub head_weights: Linear,
    pub num_heads: usize,
    pub head_dim: usize,
    pub topk: usize,
    pub kpool: usize,
    pub always_select_tail: bool,
}

/// One Dynamic Sparse MLA (DSA) attention sublayer.
pub struct Glm5DsaBlock {
    pub q_proj: MlaQueryProj,
    pub kv_a: Linear,
    pub kv_a_norm: RmsNorm,
    pub w_uk: Array,
    pub w_uv: Array,
    pub o_proj: Linear,
    pub indexer: Option<Glm5DsaIndexer>,
    pub share_group: Option<usize>,
}

/// Mixer of a single `Glm5Next` decoder layer.
pub enum Glm5Mixer {
    Kda(Box<Glm5KdaBlock>),
    Dsa(Box<Glm5DsaBlock>),
}

/// One decoder block in a `Glm5Next` / `GlmMoeDsa` model.
pub struct Glm5Layer {
    pub input_norm: RmsNorm,
    pub mixer: Glm5Mixer,
    pub attn_mhc: Option<Glm5MhcWeights>,
    pub post_attn_norm: RmsNorm,
    pub mlp: FeedForward,
    pub ffn_mhc: Option<Glm5MhcWeights>,
}

/// Extra state carried by [`LlamaModel::glm5`].
pub struct Glm5Extra {
    pub config: Glm5Config,
    pub layers: Vec<Glm5Layer>,
    /// Optional `Glm5Next` Multi-Token Prediction head (`blk.{L..L+N}.nextn`).
    pub mtp: Option<Box<super::mtp::Glm5MtpHead>>,
}

fn sigmoid_f32(x: &Array, dev: crate::Device) -> Result<Array> {
    let one = Array::scalar(1.0f32, dev)?;
    let denom = x.try_neg()?.try_exp()?.try_binary(&one, BinaryOp::Add)?;
    one.try_binary(&denom, BinaryOp::Div)
}

fn softplus_f32(x: &Array, dev: crate::Device) -> Result<Array> {
    let one = Array::scalar(1.0f32, dev)?;
    let pos = x.try_relu()?;
    let neg_abs = x.try_abs()?.try_neg()?;
    let log1p = neg_abs.try_exp()?.try_binary(&one, BinaryOp::Add)?.try_log()?;
    pos.try_binary(&log1p, BinaryOp::Add)
}

fn l2_norm_last_f32(x: &Array, eps: f32, dev: crate::Device) -> Result<Array> {
    let x32 = x.try_astype(Dtype::F32)?;
    let sq = x32.try_binary(&x32, BinaryOp::Mul)?.try_sum_axes(&[-1], true)?;
    let inv = sq.try_binary(&Array::scalar(eps, dev)?, BinaryOp::Add)?.try_rsqrt()?;
    x32.try_binary(&inv, BinaryOp::Mul)
}

fn zeros_f32(shape: &[usize], dev: crate::Device) -> Result<Array> {
    let n: usize = shape.iter().product();
    Array::from_slice(&vec![0.0f32; n], shape, dev)
}

fn causal_depthwise_conv1d_with_padded(
    x: &Array,
    w: &Array,
    prev_conv: Option<&Array>,
    kk: usize,
) -> Result<(Array, Array, Array)> {
    let &[b, t, c_tot] = x.shape() else {
        return Err(Error::Internal("KDA conv1d: input not 3-D".into()));
    };
    let dev = x.device();
    let x32 = x.try_astype(Dtype::F32)?;
    let hist_len = kk.saturating_sub(1);
    let hist = match prev_conv {
        Some(h) => h.try_astype(Dtype::F32)?,
        None => zeros_f32(&[b, hist_len, c_tot], dev)?,
    };
    let padded = if hist_len > 0 {
        Array::try_concatenate(&[&hist, &x32], 1)?
    } else {
        x32.clone()
    };
    let new_conv = if hist_len > 0 {
        let total = hist_len + t;
        padded.try_slice(1, total - hist_len, total)?.try_contiguous()?
    } else {
        zeros_f32(&[b, 0, c_tot], dev)?
    };
    let w32 = w.try_astype(Dtype::F32)?; // [C_tot, K]
    let mut acc: Option<Array> = None;
    for tap in 0..kk {
        let x_tap = padded.try_slice(1, tap, tap + t)?; // [B, T, C_tot]
        let w_tap = w32.try_slice(1, tap, tap + 1)?.try_reshape(&[1, 1, c_tot])?;
        let term = x_tap.try_binary(&w_tap, BinaryOp::Mul)?;
        acc = Some(match acc {
            None => term,
            Some(a) => a.try_binary(&term, BinaryOp::Add)?,
        });
    }
    let y = acc.ok_or_else(|| Error::InvalidArgument("KDA conv_kernel must be >= 1".into()))?;
    // SiLU activation: y * sigmoid(y)
    let y_silu = y.try_binary(&sigmoid_f32(&y, dev)?, BinaryOp::Mul)?;
    Ok((y_silu, new_conv, padded))
}

impl Glm5KdaBlock {
    fn forward_with_spec(
        &self,
        h_in: &Array,
        prev_state: Option<&LinearState>,
        mm: crate::MatmulImpl,
        fast: bool,
        capture_spec: bool,
    ) -> Result<(Array, LinearState, Option<Vec<LinearState>>)> {
        let &[b, t, _c] = h_in.shape() else {
            return Err(Error::Internal("Glm5KdaBlock: h_in not 3-D".into()));
        };
        let dt = h_in.dtype();
        let dev = h_in.device();
        let qkv_raw = self.qkv.forward_with(h_in, mm)?;
        let (qkv, new_conv, padded) = causal_depthwise_conv1d_with_padded(
            &qkv_raw,
            &self.conv_weight,
            prev_state.map(|s| &s.conv),
            self.conv_kernel,
        )?;
        let qk_dim = self.hk * self.dk;
        let v_dim = self.hv * self.dv;
        let q_raw = qkv.try_slice(2, 0, qk_dim)?.try_reshape(&[b, t, self.hk, self.dk])?;
        let k_raw = qkv.try_slice(2, qk_dim, 2 * qk_dim)?.try_reshape(&[b, t, self.hk, self.dk])?;
        let v = qkv.try_slice(2, 2 * qk_dim, 2 * qk_dim + v_dim)?.try_reshape(&[b, t, self.hv, self.dv])?;

        let q_scale = Array::scalar(reference::ops::rsqrt(self.dk as f32), dev)?;
        let q = l2_norm_last_f32(&q_raw, 1e-6, dev)?.try_binary(&q_scale, BinaryOp::Mul)?;
        let k = l2_norm_last_f32(&k_raw, 1e-6, dev)?;

        // Channel-wise diagonal decay alpha [B, T, Hv, Dk] in (0, 1).
        let f_mid = self.f_a.forward_with(h_in, mm)?;
        let mut f_raw = self.f_b.forward_with(&f_mid, mm)?.try_astype(Dtype::F32)?;
        if let Some(dtb) = &self.dt_bias {
            let db = dtb.try_reshape(&[1, 1, self.hv * self.dk])?.try_astype(Dtype::F32)?;
            f_raw = f_raw.try_binary(&db, BinaryOp::Add)?;
        }
        let f_sp = softplus_f32(&f_raw, dev)?.try_reshape(&[b, t, self.hv, self.dk])?;
        let a_f32 = self.a_log.try_astype(Dtype::F32)?;
        let a_rate = if self.a_negated { a_f32 } else { a_f32.try_exp()? };
        let a_bcast = if a_rate.size() == self.hv {
            a_rate.try_reshape(&[1, 1, self.hv, 1])?
        } else {
            a_rate.try_reshape(&[1, 1, self.hv, self.dk])?
        };
        let decay = f_sp.try_binary(&a_bcast, BinaryOp::Mul)?;
        let alpha = if self.a_negated { decay } else { decay.try_neg()? }.try_exp()?;
        let beta = sigmoid_f32(&self.beta_proj.forward_with(h_in, mm)?.try_astype(Dtype::F32)?, dev)?;

        let s_prev = match prev_state {
            Some(st) => st.s.clone(),
            None => zeros_f32(&[b, self.hv, self.dv, self.dk], dev)?,
        };
        let (s_new, y, spec_states) = if capture_spec && t > 1 {
            let hist_len = self.conv_kernel.saturating_sub(1);
            let c_tot = qkv_raw.shape()[2];
            let mut s_cur = s_prev;
            let mut y_steps = Vec::with_capacity(t);
            let mut states = Vec::with_capacity(t);
            for step in 0..t {
                let q_s = q.try_slice(1, step, step + 1)?;
                let k_s = k.try_slice(1, step, step + 1)?;
                let v_s = v.try_slice(1, step, step + 1)?;
                let a_s = alpha.try_slice(1, step, step + 1)?;
                let b_s = beta.try_slice(1, step, step + 1)?;
                let (s_next, y_s) = kda_recurrence_mode(&q_s, &k_s, &v_s, &a_s, &b_s, &s_cur, fast)?;
                let conv_s = if hist_len > 0 {
                    padded.try_slice(1, step + 1, step + 1 + hist_len)?.try_contiguous()?
                } else {
                    zeros_f32(&[b, 0, c_tot], dev)?
                };
                states.push(LinearState { conv: conv_s, s: s_next.clone() });
                s_cur = s_next;
                y_steps.push(y_s);
            }
            let y_refs: Vec<&Array> = y_steps.iter().collect();
            let y_all = Array::try_concatenate(&y_refs, 1)?;
            (s_cur, y_all, Some(states))
        } else {
            let (s_new, y) = kda_recurrence_mode(&q, &k, &v, &alpha, &beta, &s_prev, fast)?;
            (s_new, y, None)
        };

        let y_norm = self.out_norm.forward(&y.try_astype(dt)?)?;
        let g_mid = self.g_a.forward_with(h_in, mm)?;
        let g_raw = match &self.g_b {
            Some(gb) => gb.forward_with(&g_mid, mm)?,
            None => g_mid,
        };
        let g = sigmoid_f32(&g_raw.try_astype(Dtype::F32)?, dev)?
            .try_reshape(&[b, t, self.hv, self.dv])?
            .try_astype(dt)?;
        let gated = y_norm.try_binary(&g, BinaryOp::Mul)?.try_reshape(&[b, t, v_dim])?;
        let out = self.o_proj.forward_with(&gated, mm)?;
        Ok((out, LinearState { conv: new_conv, s: s_new }, spec_states))
    }
}

impl Glm5DsaIndexer {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn select_for_mtp(
        &self,
        h_in: &Array,
        prev_k: Option<&Array>,
        offset: usize,
        rope_theta: f64,
        rope_scaling: &crate::rope::Scaling,
        rope_end: u64,
        mm: crate::MatmulImpl,
    ) -> Result<(Array, Array, Option<Array>)> {
        self.select(h_in, prev_k, offset, rope_theta, rope_scaling, rope_end, mm)
    }

    #[allow(clippy::too_many_arguments)]
    fn select(
        &self,
        h_in: &Array,
        prev_k: Option<&Array>,
        offset: usize,
        rope_theta: f64,
        rope_scaling: &crate::rope::Scaling,
        rope_end: u64,
        mm: crate::MatmulImpl,
    ) -> Result<(Array, Array, Option<Array>)> {
        let &[b, tq, _c] = h_in.shape() else {
            return Err(Error::Internal("Glm5DsaIndexer: h_in not 3-D".into()));
        };
        let dev = h_in.device();
        let off32 = u32::try_from(offset).map_err(|_| Error::Unsupported("DSA offset beyond 2^32".into()))?;
        let (cos_q, sin_q) = crate::rope::scaled_tables(off32, tq, self.head_dim, rope_theta, rope_scaling, rope_end, dev)?;
        let q_idx = self
            .q_proj
            .forward_with(h_in, mm)?
            .try_reshape(&[b, tq, self.num_heads, self.head_dim])?
            .try_transpose(&[0, 2, 1, 3])?
            .try_astype(Dtype::F32)?
            .try_rope(&cos_q, &sin_q, false)?;
        let k_new = self.k_proj.forward_with(h_in, mm)?.try_astype(Dtype::F32)?;
        let k_all = match prev_k {
            Some(prev) => Array::try_concatenate(&[&prev.try_slice(1, 0, offset)?, &k_new], 1)?,
            None => k_new,
        };
        let t_kv = offset + tq;
        let n_pool = t_kv / self.kpool;
        let pool_rope = if n_pool > 0 {
            let (cp, sp) = crate::rope::scaled_strided_tables(
                0,
                n_pool,
                self.kpool,
                self.head_dim,
                rope_theta,
                rope_scaling,
                rope_end,
                dev,
            )?;
            Some((cp, sp))
        } else {
            None
        };
        let k_norm_ref = self.k_norm.as_ref().map(|rn| (&rn.weight, rn.eps));
        let rope_ref = pool_rope.as_ref().map(|(c, s)| (c, s, false));
        let k_pool = index_kpool_compress(&k_all, self.kpool, k_norm_ref, rope_ref)?;
        let hw = self
            .head_weights
            .forward_with(h_in, mm)?
            .try_astype(Dtype::F32)?
            .try_reshape(&[b, tq, self.num_heads, 1])?
            .try_transpose(&[0, 2, 1, 3])?;
        let topk_idx = dsa_select_topk_kpool(
            &q_idx,
            k_pool.as_ref(),
            &hw,
            t_kv,
            self.kpool,
            self.topk,
            self.always_select_tail,
            offset,
            true,
        )?;
        Ok((topk_idx, k_all, k_pool))
    }
}

impl LlamaModel {
    /// Name of the architecture running on the shared hybrid decoder, for refusal messages:
    /// `Kimi-Linear` (NoPE MLA) or `GLM-5`.
    pub(crate) fn hybrid_arch_label(&self) -> &'static str {
        if self.glm5.as_deref().is_some_and(|g| g.config.mla_nope) { "Kimi-Linear" } else { "GLM-5" }
    }
}

/// Commit updated hybrid `Glm5Next` cache stores (`linear` for KDA + `mla_kv`/`idx_*` for DSA).
impl KvCache {
    pub(crate) fn commit_glm5(
        &mut self,
        linear: NewLinear,
        mla_kv: Vec<Option<Array>>,
        idx_k: Vec<Option<Array>>,
        idx_pool: Vec<Option<Array>>,
        t: usize,
    ) {
        self.linear = linear;
        self.mla_kv = mla_kv;
        self.qwen4_idx_k = idx_k;
        self.qwen4_idx_pool = idx_pool;
        self.spec_steps = None;
        self.len += t;
    }
}

/// Forward pass of a `Glm5Next` / `GlmMoeDsa` hybrid decoder (`[b * T, hidden_size]`).
pub(crate) fn forward_hidden(
    model: &LlamaModel,
    g5: &Glm5Extra,
    tokens: &[u32],
    b: usize,
    cache: Option<&mut KvCache>,
    rope_len: Option<u64>,
) -> Result<Array> {
    if let Some(ca) = cache.as_deref()
        && ca.poisoned
    {
        return Err(Error::Unsupported("glm5 forward: KV cache is poisoned".into()));
    }
    let c = &model.config;
    let cfg = &g5.config;
    let dc = &cfg.mla;
    let t = tokens.len() / b;
    let dev = model.device;
    let offset = cache.as_deref().map_or(0, KvCache::len);
    let off32 = u32::try_from(offset).map_err(|_| Error::Unsupported("context beyond 2^32 tokens".into()))?;
    let end = rope_len.unwrap_or((offset + t) as u64);
    let (cos, sin) = crate::rope::scaled_tables(off32, t, dc.qk_rope_head_dim, c.rope_theta, &c.rope_scaling, end, dev)?;

    let emb = model.embed.forward(tokens, dev)?.try_reshape(&[b, t, c.hidden_size])?;
    let hc = cfg.hc_mult.max(1);
    let mut x_streams = emb
        .try_reshape(&[b, t, 1, c.hidden_size])?
        .try_broadcast_to(&[b, t, hc, c.hidden_size])?
        .try_contiguous()?;

    let mm = model.effective_matmul();
    let fast = model.exec_mode == crate::ExecMode::Fast;
    let n_layers = g5.layers.len();
    let capture_spec = cache.as_deref().is_some_and(|ca| ca.capture_spec_steps && t > 1);
    let mut spec_linear: Vec<NewLinear> = if capture_spec {
        vec![vec![None; n_layers]; t]
    } else {
        Vec::new()
    };
    let mut new_lin: NewLinear = vec![None; n_layers];
    let mut new_mla: Vec<Option<Array>> = vec![None; n_layers];
    let mut new_idx_k: Vec<Option<Array>> = vec![None; n_layers];
    let mut new_idx_pool: Vec<Option<Array>> = vec![None; n_layers];
    let mut share_cache = DsaIndexShareCache::with_mtp_sharing(cfg.index_share_for_mtp_iteration);

    for (i, layer) in g5.layers.iter().enumerate() {
        // 1. Pre-sublayer mHC stream aggregation + input norm
        let (attn_in, attn_post_c) = match &layer.attn_mhc {
            Some(mhc) => {
                let (h_pre, h_post, h_res) = mhc.coeffs(&x_streams, mm)?;
                (mhc_pre_mix_mode(&x_streams, &h_pre, fast)?, Some((h_post, h_res)))
            }
            None => (x_streams.try_slice(2, 0, 1)?.try_reshape(&[b, t, c.hidden_size])?, None),
        };
        let h_in = layer.input_norm.forward(&attn_in)?;

        // 2. Hybrid mixer: KDA (linear attention) or DSA (KPool sparse MLA / full MLA)
        let attn_out = match &layer.mixer {
            Glm5Mixer::Kda(kda) => {
                let prev = cache.as_deref().and_then(|ca| ca.linear_state(i));
                let (out, st, step_sts) = kda.forward_with_spec(&h_in, prev, mm, fast, capture_spec)?;
                new_lin[i] = Some(st);
                if let Some(sts) = step_sts {
                    for (step, s) in sts.into_iter().enumerate() {
                        spec_linear[step][i] = Some(s);
                    }
                }
                out
            }
            Glm5Mixer::Dsa(dsa) => {
                let h = dc.num_heads;
                let (d_nope, d_r, d_c, d_v) = (dc.qk_nope_head_dim, dc.qk_rope_head_dim, dc.kv_lora_rank, dc.v_head_dim);
                let q_raw = dsa
                    .q_proj
                    .forward_with(&h_in, mm)?
                    .try_reshape(&[b, t, h, d_nope + d_r])?
                    .try_transpose(&[0, 2, 1, 3])?;
                let q_nope = q_raw.try_slice(3, 0, d_nope)?;
                let q_pe = q_raw.try_slice(3, d_nope, d_nope + d_r)?;
                let q_pe = if cfg.mla_nope { q_pe } else { q_pe.try_rope(&cos, &sin, dc.rope_traditional)? };
                let q_abs = mm.matmul(&q_nope, &dsa.w_uk.try_reshape(&[1, h, d_nope, d_c])?)?;
                let q_lat = Array::try_concatenate(&[&q_abs, &q_pe], 3)?;

                let kv_raw = dsa.kv_a.forward_with(&h_in, mm)?;
                let c_kv = dsa.kv_a_norm.forward(&kv_raw.try_slice(2, 0, d_c)?)?.try_reshape(&[b, 1, t, d_c])?;
                let k_pe = kv_raw.try_slice(2, d_c, d_c + d_r)?.try_reshape(&[b, 1, t, d_r])?;
                let k_pe = if cfg.mla_nope { k_pe } else { k_pe.try_rope(&cos, &sin, dc.rope_traditional)? };
                let z_new = Array::try_concatenate(&[&c_kv, &k_pe], 3)?;

                let kv_active = match cache.as_deref() {
                    Some(ca) => {
                        let (active, store) = ca.mla_append(i, &z_new)?;
                        new_mla[i] = Some(store);
                        active
                    }
                    None => z_new,
                };

                let o_lat = if let Some(idx) = &dsa.indexer {
                    let cached_idx = dsa.share_group.and_then(|gid| share_cache.get(gid).cloned());
                    let topk_idx = match cached_idx {
                        Some(ti) => ti,
                        None => {
                            let prev_k = cache.as_deref().and_then(|ca| ca.qwen4_idx_k[i].as_ref());
                            let (ti, k_all, k_pool) = idx.select(&h_in, prev_k, offset, c.rope_theta, &c.rope_scaling, end, mm)?;
                            new_idx_k[i] = Some(k_all);
                            new_idx_pool[i] = k_pool;
                            if let Some(gid) = dsa.share_group {
                                share_cache.insert(gid, ti.clone());
                            }
                            ti
                        }
                    };
                    dsa_sparse_mla(&q_lat, &kv_active, &topk_idx, d_c, dc.attn_scale, offset, true)?
                } else if fast {
                    q_lat.try_fast_mla_attention(&kv_active, d_c, dc.attn_scale, offset, true)?
                } else {
                    q_lat.try_mla_attention(&kv_active, d_c, dc.attn_scale, offset, true)?
                };
                let o_h = mm.matmul(&o_lat, &dsa.w_uv.try_reshape(&[1, h, d_c, d_v])?)?;
                let o_flat = o_h.try_transpose(&[0, 2, 1, 3])?.try_reshape(&[b, t, h * d_v])?;
                dsa.o_proj.forward_with(&o_flat, mm)?
            }
        };

        // 3. Post-attention mHC doubly-stochastic stream update
        x_streams = match attn_post_c {
            Some((h_post, h_res)) => {
                mhc_sinkhorn_post_mix_mode(&x_streams, &attn_out, &h_res, &h_post, cfg.mhc_sinkhorn_iters, fast)?
            }
            None => x_streams.try_binary(&attn_out.try_reshape(&[b, t, 1, c.hidden_size])?, BinaryOp::Add)?,
        };

        // 4. Pre-FFN mHC + MLP/MoE + post-FFN mHC
        let (ffn_in, ffn_post_c) = match &layer.ffn_mhc {
            Some(mhc) => {
                let (h_pre, h_post, h_res) = mhc.coeffs(&x_streams, mm)?;
                (mhc_pre_mix_mode(&x_streams, &h_pre, fast)?, Some((h_post, h_res)))
            }
            None => (x_streams.try_slice(2, 0, 1)?.try_reshape(&[b, t, c.hidden_size])?, None),
        };
        let ffn_out = layer.mlp.forward_with(&layer.post_attn_norm.forward(&ffn_in)?, mm)?;
        x_streams = match ffn_post_c {
            Some((h_post, h_res)) => {
                mhc_sinkhorn_post_mix_mode(&x_streams, &ffn_out, &h_res, &h_post, cfg.mhc_sinkhorn_iters, fast)?
            }
            None => x_streams.try_binary(&ffn_out.try_reshape(&[b, t, 1, c.hidden_size])?, BinaryOp::Add)?,
        };
    }

    let collapsed = if hc > 1 {
        x_streams.try_mean_axes(&[2], false)?
    } else {
        x_streams.try_reshape(&[b, t, c.hidden_size])?
    };

    if let Some(ca) = cache {
        ca.commit_glm5(new_lin, new_mla, new_idx_k, new_idx_pool, t);
        if capture_spec {
            ca.spec_steps = Some(crate::kvcache::KvSpecSteps {
                base_len: offset,
                linear: spec_linear,
                lazy_keep: Vec::new(),
                qwen4_ple_conv: Vec::new(),
                qwen4_prev_tokens: Vec::new(),
            });
        }
        if ca.mtp_capture_enabled() {
            if g5.mtp.as_deref().is_some_and(super::mtp::Glm5MtpHead::uses_multi_stream_hnorm) {
                // A per-stream `[H_c, D]` hnorm normalises the raw residual streams itself.
                ca.set_mtp_hidden(x_streams);
            } else {
                // MTP reads the stream mean after the final `output_norm` (`h_nextn`).
                ca.set_mtp_hidden(model.norm.forward(&collapsed)?);
            }
        }
    }

    collapsed.try_reshape(&[b * t, c.hidden_size])
}
