//! Native DeepSeek-V2 / V3 / R1 & Kimi K2 Multi-head Latent Attention (MLA) architecture
//! (`general.architecture = "deepseek2"` / `"kimi_k2"`).
//!
//! Uses weight absorption (`q_abs = q_nope @ W_uk`, `o = o_lat @ W_uv`) over a single-head
//! compressed latent KV cache (`KvCache::mla_kv`, `[B, 1, cap, d_c + d_r]`), preserving `0-ULP`
//! GPU == CPU under `ExecMode::Exact` (T2) and routing through `Prim::FastMlaAttention` under
//! `ExecMode::Fast` (T1).

mod mtp;
pub use mtp::{
    DEEPSEEK2_MTP_DEFAULT_K, DeepSeek2MtpBlock, DeepSeek2MtpHead, DeepSeek2MtpState,
};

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
    /// A Mistral Small 4 file (`general.architecture = "mistral4"`): the only MLA model a Pixtral
    /// projector (`--mmproj`) belongs to.
    pub mistral4: bool,
    /// Run the MoE down projection on the `Exact` f32 schedule even under `ExecMode::Fast`: Mistral
    /// Small 4's SwiGLU outputs pass 65504 on some tokens, which the T1 tile kernels (half SRAM)
    /// turn into inf / NaN (the reference stages that projection's input in bf16 for this reason).
    pub exact_moe_down: bool,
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
    pub(crate) fn forward_with(&self, x: &Array, mm: crate::MatmulImpl) -> Result<Array> {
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
    /// Optional DeepSeek-V3 / R1 / GLM MLA Multi-Token Prediction head (`blk.{L..L+N}.nextn`).
    pub mtp: Option<Box<DeepSeek2MtpHead>>,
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

    // image input (Mistral Small 4 `--mmproj`): media ids become the projector rows
    let emb = if model.media.is_some() { crate::qwen4::mm::embed(model, tokens, dev)? } else { model.embed.forward(tokens, dev)? };
    let mut x = emb.try_reshape(&[b, t, c.hidden_size])?;
    let mm = model.effective_matmul();
    let add = |a: &Array, rhs: &Array| a.try_binary(rhs, BinaryOp::Add);
    let h = dc.num_heads;
    let d_nope = dc.qk_nope_head_dim;
    let d_r = dc.qk_rope_head_dim;
    let d_c = dc.kv_lora_rank;
    let d_v = dc.v_head_dim;
    let mut new_mla: Vec<Option<Array>> = Vec::with_capacity(ds.layers.len());
    crate::steer::check(&model.steer, ds.layers.len(), b)?;

    let fast = model.exec_mode == crate::ExecMode::Fast;
    let d_k = d_nope + d_r;
    let t_kv = offset + t;
    let t_eff = offset + t / 2;
    let mha_supported = (d_k == d_v && matches!(d_k, 64 | 128 | 256)) || (d_k == 192 && d_v == 128);
    let attn_saving = (2 * d_c + d_r).saturating_sub(d_k + d_v);
    let crossover = if attn_saving > 0 {
        d_c.saturating_mul(d_nope + d_v).div_ceil(attn_saving)
    } else {
        usize::MAX
    };
    let use_non_absorbed_prefill = fast
        && dev == crate::Device::Gpu
        && mha_supported
        && attn_saving > 0
        && t >= 128
        && t.saturating_mul(t_eff) > crossover.saturating_mul(offset);

    // Mistral Small 4 / mistral-large: Llama-4 query temperature `1 + beta * ln(floor(pos / L) + 1)`
    // on the whole query (absorbed nope part and rope part alike); `None` below position `L`.
    let q_temp = crate::nn::attn_temp_scale_array(c.attn_temp_scale, offset, t, x.dtype(), dev)?;

    for (i, layer) in ds.layers.iter().enumerate() {
        let h_in = layer.input_norm.forward(&x)?;

        // 1. Query: split into q_nope [B, H, T, d_nope] and RoPE'd q_pe [B, H, T, d_r].
        let q_raw = layer
            .q_proj
            .forward_with(&h_in, mm)?
            .try_reshape(&[b, t, h, d_nope + d_r])?
            .try_transpose(&[0, 2, 1, 3])?;
        let q_nope = q_raw.try_slice(3, 0, d_nope)?;
        let q_pe = q_raw.try_slice(3, d_nope, d_nope + d_r)?.try_rope(&cos, &sin, dc.rope_traditional)?;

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

        // 3. Attention:
        //    - T1 prefill (`use_non_absorbed_prefill`): keep `KvCache::mla_kv` compressed,
        //      decompress `c_kv` via `W_uk`/`W_uv` into standard `DK=192, DV=128` MHA (~3x fewer
        //      FLOPs, BR=32, 23.5 KiB SRAM).
        //    - T1 decode / small chunks / T2 exact: weight-absorbed MLA (`DK=576, DV=512`).
        let o_h = if use_non_absorbed_prefill {
            let active = match cache.as_deref() {
                None => z_new,
                Some(ca) => {
                    let (a, st) = ca.mla_append(i, &z_new)?;
                    new_mla.push(Some(st));
                    a
                }
            };
            let act_dt = q_nope.dtype();
            let mut c_kv_all = active.try_slice(3, 0, d_c)?;
            let mut k_pe_all = active.try_slice(3, d_c, d_c + d_r)?;
            if c_kv_all.dtype() != act_dt {
                c_kv_all = c_kv_all.try_astype(act_dt)?;
                k_pe_all = k_pe_all.try_astype(act_dt)?;
            }
            let mut q_full = Array::try_concatenate(&[&q_nope, &q_pe], 3)?;
            if let Some(tm) = &q_temp {
                q_full = q_full.try_binary(tm, BinaryOp::Mul)?;
            }
            let mask = crate::array::AttnMask::Causal { offset: off32, window: 0 };
            let per_head_bytes = b.saturating_mul(t_kv).saturating_mul(d_nope + d_r + d_v).saturating_mul(act_dt.size());
            let h_chunk = (128 * 1024 * 1024 / per_head_bytes.max(1)).clamp(1, h);
            let c_kv_2d = c_kv_all.try_reshape(&[b * t_kv, d_c])?;
            let mut o_parts = Vec::with_capacity(h.div_ceil(h_chunk));
            let mut h0 = 0;
            while h0 < h {
                let hc = (h - h0).min(h_chunk);
                let q_sub = if hc == h { q_full.clone() } else { q_full.try_slice(1, h0, h0 + hc)? };
                let w_uk_sub = if hc == h { layer.w_uk.clone() } else { layer.w_uk.try_slice(0, h0, h0 + hc)? };
                let w_uv_sub = if hc == h { layer.w_uv.clone() } else { layer.w_uv.try_slice(0, h0, h0 + hc)? };
                let w_uk_2d_t = w_uk_sub.try_reshape(&[hc * d_nope, d_c])?.try_transpose(&[1, 0])?;
                let k_nope = mm
                    .matmul(&c_kv_2d, &w_uk_2d_t)?
                    .try_reshape(&[b, t_kv, hc, d_nope])?
                    .try_transpose(&[0, 2, 1, 3])?;
                let k_pe_bcast = k_pe_all.try_broadcast_to(&[b, hc, t_kv, d_r])?;
                let k_full = Array::try_concatenate(&[&k_nope, &k_pe_bcast], 3)?;
                let w_uv_4d = w_uv_sub.try_reshape(&[1, hc, d_c, d_v])?;
                let v_full = mm.matmul(&c_kv_all, &w_uv_4d)?;
                o_parts.push(Array::try_fast_flash_attention(&q_sub, &k_full, &v_full, dc.attn_scale, mask)?);
                h0 += hc;
            }
            if o_parts.len() == 1 {
                o_parts.swap_remove(0)
            } else {
                let refs: Vec<&Array> = o_parts.iter().collect();
                Array::try_concatenate(&refs, 1)?
            }
        } else {
            let w_uk = layer.w_uk.try_reshape(&[1, h, d_nope, d_c])?;
            let q_abs = mm.matmul(&q_nope, &w_uk)?;
            let mut q_lat = Array::try_concatenate(&[&q_abs, &q_pe], 3)?;
            if let Some(tm) = &q_temp {
                q_lat = q_lat.try_binary(tm, BinaryOp::Mul)?;
            }
            let o_lat = match cache.as_deref() {
                None if fast => q_lat.try_fast_mla_attention(&z_new, d_c, dc.attn_scale, offset, true)?,
                None => q_lat.try_mla_attention(&z_new, d_c, dc.attn_scale, offset, true)?,
                Some(ca) => {
                    let (o, st) = ca.mla_attend_mode(i, &q_lat, &z_new, d_c, dc.attn_scale, fast)?;
                    new_mla.push(Some(st));
                    o
                }
            };
            let w_uv = layer.w_uv.try_reshape(&[1, h, d_c, d_v])?;
            mm.matmul(&o_lat, &w_uv)?
        };

        // 4. Output projection.
        let o_flat = o_h.try_transpose(&[0, 2, 1, 3])?.try_reshape(&[b, t, h * d_v])?;
        let yo = layer.o_proj.forward_with(&o_flat, mm)?;
        x = add(&x, &yo)?;

        // 5. Dense or V3-routed MoE feed-forward.
        let hn = layer.post_attn_norm.forward(&x)?;
        let yd = layer.mlp.forward_down_with(&hn, mm, if dc.exact_moe_down { crate::MatmulImpl::Exact } else { mm })?;
        x = add(&x, &yd)?;
        x = crate::steer::hook(&model.steer, i, x, offset, end as usize)?;
    }

    if let Some(ca) = cache {
        ca.commit_mla(new_mla, t)?;
        if ca.mtp_capture_enabled() {
            // MTP reads the main model's hidden after the final `output_norm` (`h_nextn`).
            ca.set_mtp_hidden(model.norm.forward(&x)?);
        }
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
