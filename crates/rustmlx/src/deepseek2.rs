//! Native DeepSeek-V2 / V3 / R1 & Kimi K2 Multi-head Latent Attention (MLA) architecture
//! (`general.architecture = "deepseek2"` / `"kimi_k2"`).
//!
//! Uses weight absorption (`q_abs = q_nope @ W_uk`, `o = o_lat @ W_uv`) over a single-head
//! compressed latent KV cache (`KvCache::mla_kv`, `[B, 1, cap, d_c + d_r]`), preserving `0-ULP`
//! GPU == CPU under `ExecMode::Exact` (T2) and routing through `Prim::FastMlaAttention` under
//! `ExecMode::Fast` (T1).

use crate::kvcache::KvCache;
use crate::nn::{FeedForward, Linear, LlamaModel, RmsNorm};
use crate::{Array, BinaryOp, Error, Result};

/// Hyper-parameters of a DeepSeek-V2 / V3 / R1 or Kimi K2 MLA decoder.
#[derive(Clone, Debug, PartialEq)]
pub struct DeepSeek2Config {
    /// Query LoRA rank (`None` for DeepSeek-V2-Lite direct `q_proj`; `Some(1536)` for V3/R1/Kimi).
    pub q_lora_rank: Option<usize>,
    /// Compressed KV latent rank `d_c` (typically `512`).
    pub kv_lora_rank: usize,
    /// Per-head non-rotary query/key dimension `d_nope` (typically `128`).
    pub qk_nope_head_dim: usize,
    /// Per-head decoupled RoPE dimension `d_r` (typically `64`).
    pub qk_rope_head_dim: usize,
    /// Per-head value dimension `d_v` (typically `128`).
    pub v_head_dim: usize,
    /// Number of query heads `H` (`16` V2-Lite, `64` Kimi K2, `128` V3/R1).
    pub num_heads: usize,
    /// Effective softmax attention scale (includes YaRN `mscale_all_dim^2` factor when active).
    pub attn_scale: f32,
    /// Interleaved (`true`, DeepSeek/Kimi standard) vs NeoX split-half (`false`) RoPE.
    pub rope_traditional: bool,
}

impl DeepSeek2Config {
    /// Compressed latent vector width `d_c + d_r` stored per token in `KvCache::mla_kv`.
    pub fn latent_dim(&self) -> usize {
        self.kv_lora_rank + self.qk_rope_head_dim
    }
}

/// Query projection of an MLA layer: direct (`V2-Lite`) or low-rank (`V3`/`R1`/`Kimi K2`).
pub enum MlaQueryProj {
    Direct(Linear),
    LowRank {
        q_a: Linear,
        q_a_norm: RmsNorm,
        q_b: Linear,
    },
}

impl MlaQueryProj {
    fn forward_with(&self, x: &Array, mm: crate::MatmulImpl) -> Result<Array> {
        match self {
            MlaQueryProj::Direct(q) => q.forward_with(x, mm),
            MlaQueryProj::LowRank { q_a, q_a_norm, q_b } => {
                let cq = q_a_norm.forward(&q_a.forward_with(x, mm)?)?;
                q_b.forward_with(&cq, mm)
            }
        }
    }
}

/// One MLA decoder layer (absorbed `W_uk` / `W_uv` + dense or V3-routed MoE feed-forward).
pub struct MlaBlock {
    pub input_norm: RmsNorm,
    pub q_proj: MlaQueryProj,
    /// Down-projects hidden `x` to `[c_kv_raw (d_c) || k_pe_raw (d_r)]`.
    pub kv_a: Linear,
    pub kv_a_norm: RmsNorm,
    /// Absorbed key up-projection `[H, d_nope, d_c]` (right-multiplies `q_nope: [B, H, T, d_nope]`).
    pub w_uk: Array,
    /// Absorbed value up-projection `[H, d_c, d_v]` (right-multiplies `o_lat: [B, H, T, d_c]`).
    pub w_uv: Array,
    pub o_proj: Linear,
    pub post_attn_norm: RmsNorm,
    pub mlp: FeedForward,
}

/// Extra state carried by [`LlamaModel::deepseek2`].
pub struct DeepSeek2Extra {
    pub config: DeepSeek2Config,
    pub layers: Vec<MlaBlock>,
}

/// Forward pass of a DeepSeek-V2 / V3 / R1 / Kimi K2 MLA model (`[b * T, hidden_size]`).
pub(crate) fn forward_hidden(
    model: &LlamaModel,
    ds: &DeepSeek2Extra,
    tokens: &[u32],
    b: usize,
    cache: Option<&mut KvCache>,
    rope_len: Option<u64>,
) -> Result<Array> {
    let c = &model.config;
    let dc = &ds.config;
    let t = tokens.len() / b;
    let dev = model.device;
    let offset = cache.as_deref().map_or(0, KvCache::len);
    let off32 = u32::try_from(offset).map_err(|_| Error::Unsupported("context beyond 2^32 tokens".into()))?;
    let end = rope_len.unwrap_or((offset + t) as u64);
    let (cos, sin) = crate::rope::scaled_tables(off32, t, dc.qk_rope_head_dim, c.rope_theta, &c.rope_scaling, end, dev)?;

    let mut x = model.embed.forward(tokens, dev)?.try_reshape(&[b, t, c.hidden_size])?;
    let mm = model.effective_matmul();
    let add = |a: &Array, rhs: &Array| a.try_binary(rhs, BinaryOp::Add);
    let h = dc.num_heads;
    let d_nope = dc.qk_nope_head_dim;
    let d_r = dc.qk_rope_head_dim;
    let d_c = dc.kv_lora_rank;
    let d_v = dc.v_head_dim;
    let mut new_mla: Vec<Option<Array>> = Vec::with_capacity(ds.layers.len());

    for (i, layer) in ds.layers.iter().enumerate() {
        let h_in = layer.input_norm.forward(&x)?;

        // 1. Query: split into q_nope [B, H, T, d_nope] and RoPE'd q_pe [B, H, T, d_r],
        //    absorb W_uk into q_nope -> q_lat [B, H, T, d_c + d_r].
        let q_raw = layer
            .q_proj
            .forward_with(&h_in, mm)?
            .try_reshape(&[b, t, h, d_nope + d_r])?
            .try_transpose(&[0, 2, 1, 3])?;
        let q_nope = q_raw.try_slice(3, 0, d_nope)?;
        let q_pe = q_raw.try_slice(3, d_nope, d_nope + d_r)?.try_rope(&cos, &sin, dc.rope_traditional)?;
        let w_uk = layer.w_uk.try_reshape(&[1, h, d_nope, d_c])?;
        let q_abs = mm.matmul(&q_nope, &w_uk)?;
        let q_lat = Array::try_concatenate(&[&q_abs, &q_pe], 3)?;

        // 2. Latent KV: c_kv = RMSNorm(kv_raw[..., :d_c]), k_pe = RoPE(kv_raw[..., d_c:]),
        //    z_new = [c_kv || k_pe] [B, 1, T, d_c + d_r].
        let kv_raw = layer.kv_a.forward_with(&h_in, mm)?;
        let c_kv = layer
            .kv_a_norm
            .forward(&kv_raw.try_slice(2, 0, d_c)?)?
            .try_reshape(&[b, 1, t, d_c])?;
        let k_pe = kv_raw
            .try_slice(2, d_c, d_c + d_r)?
            .try_reshape(&[b, 1, t, d_r])?
            .try_rope(&cos, &sin, dc.rope_traditional)?;
        let z_new = Array::try_concatenate(&[&c_kv, &k_pe], 3)?;

        // 3. Latent attention over single-head compressed KV cache (`o_lat: [B, H, T, d_c]`).
        // Tier T1 `FastMlaAttention` is a Split-K decode kernel (1 query row/TG, no Q-tiling);
        // route `t > 16` prefill through tiled `Prim::MlaAttention` so long prefills stay fast.
        let fast = model.exec_mode == crate::ExecMode::Fast && t <= 16;
        let o_lat = match cache.as_deref() {
            None if fast => q_lat.try_fast_mla_attention(&z_new, d_c, dc.attn_scale, offset, true)?,
            None => q_lat.try_mla_attention(&z_new, d_c, dc.attn_scale, offset, true)?,
            Some(ca) => {
                let (o, st) = ca.mla_attend_mode(i, &q_lat, &z_new, d_c, dc.attn_scale, fast)?;
                new_mla.push(Some(st));
                o
            }
        };

        // 4. Value absorption (`o_lat @ W_uv` -> `[B, H, T, d_v]`) + output projection.
        let w_uv = layer.w_uv.try_reshape(&[1, h, d_c, d_v])?;
        let o_h = mm.matmul(&o_lat, &w_uv)?;
        let o_flat = o_h.try_transpose(&[0, 2, 1, 3])?.try_reshape(&[b, t, h * d_v])?;
        let yo = layer.o_proj.forward_with(&o_flat, mm)?;
        x = add(&x, &yo)?;

        // 5. Dense or V3-routed MoE feed-forward.
        let yd = layer.mlp.forward_with(&layer.post_attn_norm.forward(&x)?, mm)?;
        x = add(&x, &yd)?;
    }

    if let Some(ca) = cache {
        ca.commit_mla(new_mla, t)?;
    }
    x.try_reshape(&[b * t, c.hidden_size])
}

/// Account for compressed MLA latent KV cache (`[1, 1, cap, d_c + d_r]`) in `LlamaModel::kv_estimate`.
pub(crate) fn adjust_kv_estimate(
    est: &mut crate::kvcache::KvEstimate,
    ds: &DeepSeek2Extra,
    dt: crate::Dtype,
    context: usize,
    config: &crate::kvcache::KvCacheConfig,
) {
    let store_dt = config.store_dt(dt);
    let dk = ds.config.kv_lora_rank + ds.config.qk_rope_head_dim;
    let cap = context.max(1).next_power_of_two().max(64);
    let per_layer = crate::alloc::bucket(cap.saturating_mul(dk).saturating_mul(store_dt.size()));
    let kv_bytes = ds.layers.len().saturating_mul(per_layer);
    let scratch = 32usize * 1024 * 1024;
    let per_tok = ds.layers.len().saturating_mul(dk).saturating_mul(store_dt.size());
    est.bytes_per_token = est.bytes_per_token.saturating_add(per_tok);
    est.bytes = est.bytes.saturating_add(kv_bytes);
    est.transient_bytes = est.transient_bytes.saturating_add(scratch);
    est.peak_bytes = est.peak_bytes.saturating_add(kv_bytes).saturating_add(scratch);
}
