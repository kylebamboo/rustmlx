//! Kimi-Linear (`general.architecture = "kimi-linear"`, Moonshot Kimi-Linear-48B-A3B) GGUF
//! metadata and loader: a hybrid of Kimi Delta Attention (KDA) layers and NoPE MLA layers with a
//! sigmoid-routed MoE (docs/FP_CONTRACT_KIMI_LINEAR.md).
//!
//! The decoder is [`crate::glm5::model`]'s (`hc_mult = 1`, no indexer, MLA without RoPE), so the
//! cache, checkpoint and serve machinery of that hybrid applies unchanged. Metadata: the
//! per-layer kind is `attention.head_count_kv[i]` (0 = KDA, else MLA), `kda.head_dim`,
//! `ssm.conv_kernel`, the MLA keys of `deepseek2` (`kv_lora_rank`, `key_length_mla`,
//! `value_length_mla`, `rope.dimension_count`) and the MoE keys. Tensors are refused unless
//! known; a KDA layer is `attn_{q,k,v}`, `ssm_conv1d_{q,k,v}` (`[1, d, K]`), `ssm_{f,g}_{a,b}`,
//! `ssm_beta`, `ssm_a` (stored as `-exp(A_log)`), `ssm_dt.bias`, `ssm_norm` and `attn_output`.

use super::config::{GgufLoadOptions, ModelConfig, md_err};
use super::Gguf;
use super::tensor_load::TensorLoader;
use crate::deepseek2::MlaQueryProj;
use crate::glm5::model::{
    Glm5Config, Glm5DsaBlock, Glm5Extra, Glm5KdaBlock, Glm5Layer, Glm5LayerKind, Glm5Mixer, KdaQkv,
};
use crate::moe::{SharedExpert, SparseMoe};
use crate::nn::{Embedding, FeedForward, LlamaModel, Mlp, Projections};
use crate::{Array, Dtype, Error, Result};

/// Whether `gguf` names a tensor a Kimi-Linear file may hold (`layers` decoder blocks).
fn is_known_tensor(gguf: &str, layers: usize) -> bool {
    if matches!(gguf, "token_embd.weight" | "output_norm.weight" | "output.weight") {
        return true;
    }
    let Some((l, rest)) = gguf.strip_prefix("blk.").and_then(|r| r.split_once('.')) else { return false };
    let Ok(i) = l.parse::<usize>() else { return false };
    l == i.to_string()
        && i < layers
        && matches!(
            rest,
            "attn_norm.weight" | "ffn_norm.weight" | "attn_q.weight" | "attn_k.weight" | "attn_v.weight"
                | "attn_output.weight" | "attn_q_a.weight" | "attn_q_b.weight" | "attn_q_a_norm.weight"
                | "attn_kv_a_mqa.weight" | "attn_kv_a_norm.weight" | "attn_kv_b.weight" | "attn_k_b.weight"
                | "attn_v_b.weight" | "ssm_conv1d_q.weight" | "ssm_conv1d_k.weight" | "ssm_conv1d_v.weight"
                | "ssm_f_a.weight" | "ssm_f_b.weight" | "ssm_beta.weight" | "ssm_a" | "ssm_dt.bias"
                | "ssm_g_a.weight" | "ssm_g_b.weight" | "ssm_norm.weight" | "ffn_gate.weight" | "ffn_up.weight"
                | "ffn_down.weight" | "ffn_gate_inp.weight" | "exp_probs_b.bias" | "ffn_gate_exps.weight"
                | "ffn_up_exps.weight" | "ffn_down_exps.weight" | "ffn_gate_shexp.weight" | "ffn_up_shexp.weight"
                | "ffn_down_shexp.weight"
        )
}

impl Gguf {
    /// The hybrid configuration of a `kimi-linear` file with `num_layers` blocks.
    pub(super) fn kimi_linear_config(
        &self,
        name: &str,
        num_layers: usize,
        num_heads: usize,
        head_dim: usize,
        rs: &super::config::RopeScaling,
    ) -> Result<Glm5Config> {
        let k = |s: &str| format!("{name}.{s}");
        let mla = self.deepseek2_config(name, num_heads, head_dim, rs)?;
        let kv_key = k("attention.head_count_kv");
        let kv = self
            .get(&kv_key)
            .and_then(|v| v.as_array())
            .and_then(|a| a.to_u64s())
            .ok_or_else(|| md_err(format!("{kv_key} must be a per-layer integer array (0 marks a KDA layer)")))?;
        if kv.len() != num_layers {
            return Err(md_err(format!("{kv_key} has {} entries, expected block_count {num_layers}", kv.len())));
        }
        let layer_types: Vec<Glm5LayerKind> =
            kv.iter().map(|&n| if n == 0 { Glm5LayerKind::Kda } else { Glm5LayerKind::Dsa }).collect();
        let need = |s: &str| self.usize_key(&k(s))?.filter(|&v| v > 0).ok_or_else(|| md_err(format!("missing {}", k(s))));
        let kda_head_dim = need("kda.head_dim")?;
        let kda_conv_kernel = need("ssm.conv_kernel")?;
        if kda_head_dim > reference::linear_attention::MAX_DK {
            return Err(md_err(format!("invalid KDA head dim {kda_head_dim}")));
        }
        Ok(Glm5Config {
            mla,
            layer_types,
            hc_mult: 1,
            mhc_sinkhorn_iters: 0,
            index_num_heads: 0,
            index_head_dim: 0,
            index_topk: 0,
            index_kpool: 1,
            index_kpool_always_select_tail: false,
            index_share_for_mtp_iteration: false,
            index_share_groups: vec![None; num_layers],
            kda_num_k_heads: num_heads,
            kda_num_v_heads: num_heads,
            kda_head_k_dim: kda_head_dim,
            kda_head_v_dim: kda_head_dim,
            kda_conv_kernel,
            mla_nope: true,
        })
    }

    pub(super) fn load_kimi_linear_model(&self, mc: &ModelConfig, opts: GgufLoadOptions) -> Result<LlamaModel> {
        let Some(cfg) = mc.glm5.clone() else {
            return Err(Error::Internal("load_kimi_linear_model without a hybrid config".into()));
        };
        let c = &mc.config;
        for t in self.tensors() {
            if !is_known_tensor(&t.name, c.num_layers) {
                return Err(Error::Unsupported(format!("unknown kimi-linear GGUF tensor {:?}", t.name)));
            }
        }
        let act = if opts.f32_residual { Dtype::F32 } else { self.need("token_embd.weight")?.ty.dtype().unwrap_or(Dtype::F32) };
        let tl = TensorLoader { gguf: self, act, eps: c.rms_norm_eps };
        let detach = TensorLoader::detach;
        let linear = |name: &str| tl.linear(name);
        let norm = |name: &str| tl.norm(name);
        let f32_of = |name: &str| tl.f32(name);
        let dense_3d = |name: &str| tl.dense_3d(name);
        let experts = |name: &str| tl.experts(name);
        let opt = |name: &str| self.info(name).is_some();
        let mlp_of = |p: &str, sparse: bool| -> Result<FeedForward> {
            if sparse && let Some(m) = &c.moe {
                let shared = if opt(&format!("{p}.ffn_gate_shexp.weight")) {
                    let (sg, su, sd) = (linear(&format!("{p}.ffn_gate_shexp.weight"))?, linear(&format!("{p}.ffn_up_shexp.weight"))?, linear(&format!("{p}.ffn_down_shexp.weight"))?);
                    Some(SharedExpert { mlp: Mlp { gate_up: Projections::new(vec![sg, su])?, down: sd }, gate: None })
                } else {
                    None
                };
                return Ok(FeedForward::Moe(Box::new(SparseMoe {
                    router: linear(&format!("{p}.ffn_gate_inp.weight"))?,
                    gate: experts(&format!("{p}.ffn_gate_exps.weight"))?,
                    up: experts(&format!("{p}.ffn_up_exps.weight"))?,
                    down: experts(&format!("{p}.ffn_down_exps.weight"))?,
                    top_k: m.num_experts_per_tok,
                    norm_topk_prob: m.norm_topk_prob,
                    sigmoid_pre_input: m.sigmoid_pre_input,
                    v3_routing: m.v3_routing.clone(),
                    exp_probs_b: if opt(&format!("{p}.exp_probs_b.bias")) { Some(f32_of(&format!("{p}.exp_probs_b.bias"))?) } else { None },
                    shared,
                })));
            }
            let (g, u, d) = (linear(&format!("{p}.ffn_gate.weight"))?, linear(&format!("{p}.ffn_up.weight"))?, linear(&format!("{p}.ffn_down.weight"))?);
            Ok(FeedForward::Dense(Mlp { gate_up: Projections::new(vec![g, u])?, down: d }))
        };

        let (dk, hv, kk) = (cfg.kda_head_k_dim, cfg.kda_num_v_heads, cfg.kda_conv_kernel);
        let dc = &cfg.mla;
        let mut layers = Vec::with_capacity(c.num_layers);
        for i in 0..c.num_layers {
            let p = format!("blk.{i}");
            let mixer = match cfg.layer_types[i] {
                Glm5LayerKind::Kda => {
                    // three `[1, d, 1, K]` conv weights -> one `[3 d, K]` (channel order q, k, v)
                    let conv = |s: &str| -> Result<Array> {
                        let w = f32_of(&format!("{p}.ssm_conv1d_{s}.weight"))?;
                        // `[1, d, K]` (a trailing 1 may be squeezed away): the taps are the last axis, so a
                        // `[K, d]` tensor of the same size would load scrambled
                        if w.size() != hv * dk * kk || w.shape().last() != Some(&kk) {
                            return Err(Error::InvalidArgument(format!("{p}.ssm_conv1d_{s}.weight has shape {:?}, expected [1, {}, {kk}]", w.shape(), hv * dk)));
                        }
                        w.try_reshape(&[hv * dk, kk])
                    };
                    let (cq, ck, cv) = (conv("q")?, conv("k")?, conv("v")?);
                    let a_log = f32_of(&format!("{p}.ssm_a"))?;
                    if a_log.size() != hv {
                        return Err(Error::InvalidArgument(format!("{p}.ssm_a has {} values, expected {hv}", a_log.size())));
                    }
                    let dt_bias = f32_of(&format!("{p}.ssm_dt.bias"))?;
                    if dt_bias.size() != hv * dk {
                        return Err(Error::InvalidArgument(format!("{p}.ssm_dt.bias has {} values, expected {}", dt_bias.size(), hv * dk)));
                    }
                    Glm5Mixer::Kda(Box::new(Glm5KdaBlock {
                        qkv: KdaQkv::Split { q: linear(&format!("{p}.attn_q.weight"))?, k: linear(&format!("{p}.attn_k.weight"))?, v: linear(&format!("{p}.attn_v.weight"))? },
                        conv_weight: detach(Array::try_concatenate(&[&cq, &ck, &cv], 0)?)?,
                        f_a: linear(&format!("{p}.ssm_f_a.weight"))?,
                        f_b: linear(&format!("{p}.ssm_f_b.weight"))?,
                        a_log,
                        a_negated: true,
                        dt_bias: Some(dt_bias),
                        beta_proj: linear(&format!("{p}.ssm_beta.weight"))?,
                        g_a: linear(&format!("{p}.ssm_g_a.weight"))?,
                        g_b: Some(linear(&format!("{p}.ssm_g_b.weight"))?),
                        out_norm: norm(&format!("{p}.ssm_norm.weight"))?,
                        o_proj: linear(&format!("{p}.attn_output.weight"))?,
                        hk: cfg.kda_num_k_heads,
                        hv,
                        dk,
                        dv: cfg.kda_head_v_dim,
                        conv_kernel: kk,
                    }))
                }
                Glm5LayerKind::Dsa => {
                    let q_proj = if dc.q_lora_rank.is_some() {
                        MlaQueryProj::LowRank {
                            q_a: linear(&format!("{p}.attn_q_a.weight"))?,
                            q_a_norm: norm(&format!("{p}.attn_q_a_norm.weight"))?,
                            q_b: linear(&format!("{p}.attn_q_b.weight"))?,
                        }
                    } else {
                        MlaQueryProj::Direct(linear(&format!("{p}.attn_q.weight"))?)
                    };
                    let (h, d_c, d_nope, d_v) = (dc.num_heads, dc.kv_lora_rank, dc.qk_nope_head_dim, dc.v_head_dim);
                    let (w_uk, w_uv) = if opt(&format!("{p}.attn_k_b.weight")) {
                        // pre-split: attn_k_b [H, d_c, d_nope], attn_v_b [H, d_v, d_c]
                        let (kb, vb) = (dense_3d(&format!("{p}.attn_k_b.weight"))?, dense_3d(&format!("{p}.attn_v_b.weight"))?);
                        if kb.shape() != [h, d_c, d_nope] || vb.shape() != [h, d_v, d_c] {
                            return Err(Error::InvalidArgument(format!("{p}.attn_k_b / attn_v_b shapes {:?} / {:?}, expected [{h}, {d_c}, {d_nope}] / [{h}, {d_v}, {d_c}]", kb.shape(), vb.shape())));
                        }
                        (kb.try_transpose(&[0, 2, 1])?.try_contiguous()?, vb.try_transpose(&[0, 2, 1])?.try_contiguous()?)
                    } else {
                        let raw = dense_3d(&format!("{p}.attn_kv_b.weight"))?;
                        if raw.shape() != [h * (d_nope + d_v), d_c] {
                            return Err(Error::InvalidArgument(format!("{p}.attn_kv_b.weight shape {:?}, expected [{}, {d_c}]", raw.shape(), h * (d_nope + d_v))));
                        }
                        let kvb = raw.try_reshape(&[h, d_nope + d_v, d_c])?;
                        (kvb.try_slice(1, 0, d_nope)?.try_contiguous()?, kvb.try_slice(1, d_nope, d_nope + d_v)?.try_transpose(&[0, 2, 1])?.try_contiguous()?)
                    };
                    crate::eval(&[&w_uk, &w_uv])?;
                    Glm5Mixer::Dsa(Box::new(Glm5DsaBlock {
                        q_proj,
                        kv_a: linear(&format!("{p}.attn_kv_a_mqa.weight"))?,
                        kv_a_norm: norm(&format!("{p}.attn_kv_a_norm.weight"))?,
                        w_uk,
                        w_uv,
                        o_proj: linear(&format!("{p}.attn_output.weight"))?,
                        indexer: None,
                        share_group: None,
                    }))
                }
            };
            let sparse = c.moe.as_ref().is_some_and(|m| m.is_sparse(i));
            layers.push(Glm5Layer {
                input_norm: norm(&format!("{p}.attn_norm.weight"))?,
                mixer,
                attn_mhc: None,
                post_attn_norm: norm(&format!("{p}.ffn_norm.weight"))?,
                mlp: mlp_of(&p, sparse)?,
                ffn_mhc: None,
            });
        }

        Ok(LlamaModel {
            config: c.clone(),
            embed: Embedding(linear("token_embd.weight")?, opts.f32_residual),
            layers: Vec::new(),
            norm: norm("output_norm.weight")?,
            lm_head: if opt("output.weight") { Some(linear("output.weight")?) } else { None },
            device: self.device(),
            adapter: None,
            attn_impl: crate::AttnImpl::Exact,
            matmul_impl: crate::MatmulImpl::Exact,
            exec_mode: crate::ExecMode::Exact,
            install_in_progress: false,
            steer: None,
            decoder_prefix: String::from("model."),
            lm_head_prefix: String::from("lm_head"),
            qwen4: None,
            llama4: None,
            inkling2: None,
            muse: None,
            gemma4: None,
            deepseek2: None,
            glm5: Some(Box::new(Glm5Extra { config: cfg, layers, mtp: None })),
            gpt_oss: None,
            nanbeige: None,
            nemotron_h: None,
            media: None,
            f32_residual: opts.f32_residual,
        })
    }
}
