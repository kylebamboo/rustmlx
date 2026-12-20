//! GLM-5.3 / `Glm5Next` (`general.architecture = "glm5next"` / `"glm5-next"`) GGUF metadata
//! parser and hybrid 3:1 KDA + DSA + 4-stream mHC model loader.

use super::config::{GgufLoadOptions, ModelConfig, md_err};
use super::tensor_load::TensorLoader;
use super::{ArrayValue, Gguf, Value};
use crate::deepseek2::MlaQueryProj;
use crate::glm5::model::{
    Glm5Config, Glm5DsaBlock, Glm5DsaIndexer, Glm5Extra, Glm5KdaBlock, Glm5Layer, Glm5LayerKind,
    Glm5MhcWeights, Glm5Mixer, KdaQkv,
};
use crate::glm5::{
    GLM5_DEFAULT_INDEX_KPOOL, Glm5MtpBlock, Glm5MtpHead, Glm5MtpHnorm, MHC_DEFAULT_SINKHORN_ITERS,
};
use crate::moe::{SharedExpert, SparseMoe};
use crate::nn::{Embedding, FeedForward, Linear, LlamaModel, Mlp, Projections, RmsNorm};
use crate::{Dtype, Error, Result};

fn is_known_glm5_tensor(gguf: &str, layers: usize, mtp_layers: usize) -> bool {
    if matches!(gguf, "token_embd.weight" | "output_norm.weight" | "output.weight") {
        return true;
    }
    let Some((l, rest)) = gguf.strip_prefix("blk.").and_then(|r| r.split_once('.')) else {
        return false;
    };
    let Ok(i) = l.parse::<usize>() else { return false };
    if l != i.to_string() {
        return false;
    }
    if i >= layers {
        return mtp_layers > 0 && i < layers + mtp_layers;
    }
    matches!(
        rest,
        "attn_norm.weight"
            | "ffn_norm.weight"
            | "attn_mhc_proj.weight"
            | "attn_mhc_pre.bias"
            | "attn_mhc_post.bias"
            | "attn_mhc_res.bias"
            | "ffn_mhc_proj.weight"
            | "ffn_mhc_pre.bias"
            | "ffn_mhc_post.bias"
            | "ffn_mhc_res.bias"
            | "attn_q.weight"
            | "attn_q_a.weight"
            | "attn_q_a_norm.weight"
            | "attn_q_b.weight"
            | "attn_kv_a_mqa.weight"
            | "attn_kv_a_norm.weight"
            | "attn_k_b.weight"
            | "attn_v_b.weight"
            | "attn_kv_b.weight"
            | "attn_output.weight"
            | "indexer_q.weight"
            | "indexer_k.weight"
            | "indexer_k_norm.weight"
            | "indexer_weights.weight"
            | "kda_qkv.weight"
            | "ssm_in.weight"
            | "kda_conv1d.weight"
            | "ssm_conv1d.weight"
            | "kda_f_a.weight"
            | "kda_f_b.weight"
            | "kda_a_log"
            | "ssm_a"
            | "kda_dt_bias"
            | "ssm_dt.bias"
            | "kda_beta.weight"
            | "ssm_beta.weight"
            | "kda_g_a.weight"
            | "kda_g_b.weight"
            | "kda_norm.weight"
            | "ssm_norm.weight"
            | "kda_out.weight"
            | "ssm_out.weight"
            | "ffn_gate.weight"
            | "ffn_up.weight"
            | "ffn_down.weight"
            | "ffn_gate_inp.weight"
            | "exp_probs_b.bias"
            | "ffn_gate_exps.weight"
            | "ffn_up_exps.weight"
            | "ffn_down_exps.weight"
            | "ffn_gate_shexp.weight"
            | "ffn_up_shexp.weight"
            | "ffn_down_shexp.weight"
    )
}

impl Gguf {
    fn bool_key(&self, key: &str) -> Result<Option<bool>> {
        match self.get(key) {
            None => Ok(None),
            Some(Value::Bool(b)) => Ok(Some(*b)),
            Some(v) => v
                .as_u64()
                .map(|x| Some(x != 0))
                .ok_or_else(|| md_err(format!("{key} must be a bool or integer, got {}", v.type_name()))),
        }
    }

    fn parse_glm5_layer_types(&self, name: &str, num_layers: usize) -> Result<Vec<Glm5LayerKind>> {
        let key = format!("{name}.layer_types");
        if let Some(v) = self.get(&key) {
            let Some(arr) = v.as_array() else {
                return Err(md_err(format!("{key} must be an array")));
            };
            let kinds = match arr {
                ArrayValue::String(ss) => ss
                    .iter()
                    .map(|s| match s.as_str() {
                        "linear_attention" | "kda" => Ok(Glm5LayerKind::Kda),
                        "indexed_attention" | "dsa" | "full_attention" | "deepseek_sparse_attention" => {
                            Ok(Glm5LayerKind::Dsa)
                        }
                        other => Err(md_err(format!("unknown glm5 layer_type {other:?}"))),
                    })
                    .collect::<Result<Vec<_>>>()?,
                ArrayValue::U32(us) => us
                    .iter()
                    .map(|&u| if u == 0 { Glm5LayerKind::Kda } else { Glm5LayerKind::Dsa })
                    .collect(),
                _ => return Err(md_err(format!("{key} must be a string or u32 array"))),
            };
            if kinds.len() != num_layers {
                return Err(md_err(format!(
                    "{key} length {} != block_count {num_layers}",
                    kinds.len()
                )));
            }
            return Ok(kinds);
        }
        let interval = self.usize_key(&format!("{name}.full_attention_interval"))?.unwrap_or(4);
        Ok(Glm5Config::default_schedule(num_layers, interval))
    }

    fn parse_glm5_share_groups(&self, name: &str, num_layers: usize) -> Result<Vec<Option<usize>>> {
        let key = format!("{name}.attention.index_share_groups");
        let Some(v) = self.get(&key) else {
            return Ok(vec![None; num_layers]);
        };
        let Some(arr) = v.as_array() else {
            return Err(md_err(format!("{key} must be an array")));
        };
        let groups: Vec<Option<usize>> = match arr {
            ArrayValue::I32(is) => is.iter().map(|&g| usize::try_from(g).ok()).collect(),
            ArrayValue::U32(us) => us.iter().map(|&g| (g != u32::MAX).then_some(g as usize)).collect(),
            _ => return Err(md_err(format!("{key} must be an i32 or u32 array"))),
        };
        if groups.len() != num_layers {
            return Err(md_err(format!(
                "{key} length {} != block_count {num_layers}",
                groups.len()
            )));
        }
        Ok(groups)
    }

    pub(super) fn glm5_config(
        &self,
        name: &str,
        num_layers: usize,
        num_heads: usize,
        head_dim: usize,
        rs: &super::config::RopeScaling,
    ) -> Result<Glm5Config> {
        let mla = self.deepseek2_config(name, num_heads, head_dim, rs)?;
        let k = |s: &str| format!("{name}.{s}");
        let layer_types = self.parse_glm5_layer_types(name, num_layers)?;
        let hc_mult = self
            .usize_key(&k("hc_mult"))?
            .or(self.usize_key(&k("mhc.stream_count"))?)
            .unwrap_or(4)
            .max(1);
        let mhc_sinkhorn_iters = self
            .usize_key(&k("mhc.sinkhorn_iters"))?
            .unwrap_or(MHC_DEFAULT_SINKHORN_ITERS);
        let index_num_heads = self
            .usize_key(&k("attention.index_head_count"))?
            .or(self.usize_key(&k("index_head_count"))?)
            .unwrap_or(0);
        let index_head_dim = self
            .usize_key(&k("attention.index_head_dim"))?
            .or(self.usize_key(&k("index_head_dim"))?)
            .unwrap_or(64);
        let index_topk = self
            .usize_key(&k("attention.index_topk"))?
            .or(self.usize_key(&k("index_topk"))?)
            .unwrap_or(2048);
        let index_kpool = self
            .usize_key(&k("attention.index_kpool"))?
            .or(self.usize_key(&k("index_kpool"))?)
            .unwrap_or(GLM5_DEFAULT_INDEX_KPOOL)
            .max(1);
        let index_kpool_always_select_tail = self
            .bool_key(&k("attention.index_kpool_always_select_tail"))?
            .or(self.bool_key(&k("index_kpool_always_select_tail"))?)
            .unwrap_or(true);
        let index_share_for_mtp_iteration = self
            .bool_key(&k("attention.index_share_for_mtp_iteration"))?
            .or(self.bool_key(&k("index_share_for_mtp_iteration"))?)
            .unwrap_or(false);
        let index_share_groups = self.parse_glm5_share_groups(name, num_layers)?;

        let kda_num_v_heads = self
            .usize_key(&k("kda.num_v_heads"))?
            .or(self.usize_key(&k("ssm.time_step_rank"))?)
            .unwrap_or(num_heads);
        let kda_num_k_heads = self
            .usize_key(&k("kda.num_k_heads"))?
            .or(self.usize_key(&k("ssm.group_count"))?)
            .unwrap_or(kda_num_v_heads);
        let kda_head_k_dim = self
            .usize_key(&k("kda.head_k_dim"))?
            .or(self.usize_key(&k("ssm.state_size"))?)
            .unwrap_or(128);
        let kda_head_v_dim = match self.usize_key(&k("kda.head_v_dim"))? {
            Some(v) => v,
            None => match self.usize_key(&k("ssm.inner_size"))? {
                Some(inner) => inner / kda_num_v_heads.max(1),
                None => kda_head_k_dim,
            },
        };
        let kda_conv_kernel = self
            .usize_key(&k("kda.conv_kernel"))?
            .or(self.usize_key(&k("ssm.conv_kernel"))?)
            .unwrap_or(4);

        if kda_num_k_heads == 0 || kda_num_v_heads == 0 || !kda_num_v_heads.is_multiple_of(kda_num_k_heads) {
            return Err(md_err(format!("invalid KDA head counts hk={kda_num_k_heads}, hv={kda_num_v_heads}")));
        }
        if kda_head_k_dim == 0 || kda_head_k_dim > reference::linear_attention::MAX_DK || kda_head_v_dim == 0 {
            return Err(md_err(format!("invalid KDA head dims dk={kda_head_k_dim}, dv={kda_head_v_dim}")));
        }
        if kda_conv_kernel == 0 {
            return Err(md_err("KDA conv_kernel must be >= 1"));
        }
        if index_num_heads > 0 && (index_head_dim == 0 || !index_head_dim.is_multiple_of(2) || index_topk == 0) {
            return Err(md_err(format!(
                "invalid DSA indexer dims head_dim={index_head_dim}, topk={index_topk}"
            )));
        }

        Ok(Glm5Config {
            mla,
            layer_types,
            hc_mult,
            mhc_sinkhorn_iters,
            index_num_heads,
            index_head_dim,
            index_topk,
            index_kpool,
            index_kpool_always_select_tail,
            index_share_for_mtp_iteration,
            index_share_groups,
            kda_num_k_heads,
            kda_num_v_heads,
            kda_head_k_dim,
            kda_head_v_dim,
            kda_conv_kernel,
            mla_nope: false,
        })
    }

    pub(super) fn load_glm5_model(&self, mc: &ModelConfig, opts: GgufLoadOptions) -> Result<LlamaModel> {
        let Some(g5_cfg) = mc.glm5.clone() else {
            return Err(Error::Internal("load_glm5_model without Glm5Config".into()));
        };
        let c = &mc.config;
        for t in self.tensors() {
            if !is_known_glm5_tensor(&t.name, c.num_layers, mc.mtp_layers) {
                return Err(Error::Unsupported(format!("unknown glm5next GGUF tensor {:?}", t.name)));
            }
        }
        let embd_info = self.need("token_embd.weight")?;
        let act = if opts.f32_residual {
            Dtype::F32
        } else {
            embd_info.ty.dtype().unwrap_or(Dtype::F32)
        };
        let dev = self.device();
        let tl = TensorLoader { gguf: self, act, eps: c.rms_norm_eps };
        let detach = TensorLoader::detach;
        let load_linear = |name: &str| tl.linear(name);
        let load_linear_any = |a: &str, b: &str| -> Result<Linear> {
            if self.info(a).is_some() { load_linear(a) } else { load_linear(b) }
        };
        let load_norm = |name: &str| tl.norm(name);
        let load_f32 = |name: &str| tl.f32(name);
        let load_dense_3d = |name: &str| tl.dense_3d(name);
        let load_experts = |name: &str| tl.experts(name);
        let load_mhc = |prefix: &str| -> Result<Option<Glm5MhcWeights>> {
            if g5_cfg.hc_mult <= 1 {
                return Ok(None);
            }
            let pre_n = format!("{prefix}_pre.bias");
            if self.info(&pre_n).is_none() {
                return Ok(None);
            }
            let proj_n = format!("{prefix}_proj.weight");
            let proj = if self.info(&proj_n).is_some() { Some(load_linear(&proj_n)?) } else { None };
            Ok(Some(Glm5MhcWeights {
                proj,
                b_pre: load_f32(&pre_n)?,
                b_post: load_f32(&format!("{prefix}_post.bias"))?,
                b_res: load_f32(&format!("{prefix}_res.bias"))?,
            }))
        };

        let embed = Embedding(load_linear("token_embd.weight")?, opts.f32_residual);
        let norm = load_norm("output_norm.weight")?;
        let head = if self.info("output.weight").is_some() { Some(load_linear("output.weight")?) } else { None };

        let dc = &g5_cfg.mla;
        let mut layers = Vec::with_capacity(c.num_layers);
        for i in 0..c.num_layers {
            let p = format!("blk.{i}");
            let input_norm = load_norm(&format!("{p}.attn_norm.weight"))?;
            let post_attn_norm = load_norm(&format!("{p}.ffn_norm.weight"))?;
            let attn_mhc = load_mhc(&format!("{p}.attn_mhc"))?;
            let ffn_mhc = load_mhc(&format!("{p}.ffn_mhc"))?;

            let mixer = match g5_cfg.layer_types[i] {
                Glm5LayerKind::Kda => {
                    let conv_n = if self.info(&format!("{p}.kda_conv1d.weight")).is_some() {
                        format!("{p}.kda_conv1d.weight")
                    } else {
                        format!("{p}.ssm_conv1d.weight")
                    };
                    let a_n = if self.info(&format!("{p}.kda_a_log")).is_some() {
                        format!("{p}.kda_a_log")
                    } else {
                        format!("{p}.ssm_a")
                    };
                    let dt_bias = if self.info(&format!("{p}.kda_dt_bias")).is_some() {
                        Some(load_f32(&format!("{p}.kda_dt_bias"))?)
                    } else if self.info(&format!("{p}.ssm_dt.bias")).is_some() {
                        Some(load_f32(&format!("{p}.ssm_dt.bias"))?)
                    } else {
                        None
                    };
                    let g_b = if self.info(&format!("{p}.kda_g_b.weight")).is_some() {
                        Some(load_linear(&format!("{p}.kda_g_b.weight"))?)
                    } else {
                        None
                    };
                    let norm_n = if self.info(&format!("{p}.kda_norm.weight")).is_some() {
                        format!("{p}.kda_norm.weight")
                    } else {
                        format!("{p}.ssm_norm.weight")
                    };
                    Glm5Mixer::Kda(Box::new(Glm5KdaBlock {
                        qkv: KdaQkv::Fused(load_linear_any(&format!("{p}.kda_qkv.weight"), &format!("{p}.ssm_in.weight"))?),
                        conv_weight: load_f32(&conv_n)?,
                        f_a: load_linear(&format!("{p}.kda_f_a.weight"))?,
                        f_b: load_linear(&format!("{p}.kda_f_b.weight"))?,
                        a_log: load_f32(&a_n)?,
                        a_negated: false,
                        dt_bias,
                        beta_proj: load_linear_any(&format!("{p}.kda_beta.weight"), &format!("{p}.ssm_beta.weight"))?,
                        g_a: load_linear(&format!("{p}.kda_g_a.weight"))?,
                        g_b,
                        out_norm: load_norm(&norm_n)?,
                        o_proj: load_linear_any(&format!("{p}.kda_out.weight"), &format!("{p}.ssm_out.weight"))?,
                        hk: g5_cfg.kda_num_k_heads,
                        hv: g5_cfg.kda_num_v_heads,
                        dk: g5_cfg.kda_head_k_dim,
                        dv: g5_cfg.kda_head_v_dim,
                        conv_kernel: g5_cfg.kda_conv_kernel,
                    }))
                }
                Glm5LayerKind::Dsa => {
                    let q_proj = if dc.q_lora_rank.is_some() {
                        MlaQueryProj::LowRank {
                            q_a: load_linear(&format!("{p}.attn_q_a.weight"))?,
                            q_a_norm: load_norm(&format!("{p}.attn_q_a_norm.weight"))?,
                            q_b: load_linear(&format!("{p}.attn_q_b.weight"))?,
                        }
                    } else {
                        MlaQueryProj::Direct(load_linear(&format!("{p}.attn_q.weight"))?)
                    };
                    let kv_a = load_linear(&format!("{p}.attn_kv_a_mqa.weight"))?;
                    let kv_a_norm = load_norm(&format!("{p}.attn_kv_a_norm.weight"))?;
                    let (h, d_c, d_nope, d_v) = (dc.num_heads, dc.kv_lora_rank, dc.qk_nope_head_dim, dc.v_head_dim);
                    let (w_uk, w_uv) = if self.info(&format!("{p}.attn_k_b.weight")).is_some() {
                        // Pre-split 3D GGUF: attn_k_b is [H, d_c, d_nope] -> transpose to [H, d_nope, d_c];
                        // attn_v_b is [H, d_v, d_c] -> transpose to [H, d_c, d_v].
                        let kb = load_dense_3d(&format!("{p}.attn_k_b.weight"))?;
                        let vb = load_dense_3d(&format!("{p}.attn_v_b.weight"))?;
                        if kb.shape() != [h, d_c, d_nope] {
                            return Err(Error::InvalidArgument(format!(
                                "{p}.attn_k_b.weight shape {:?}, expected [{h}, {d_c}, {d_nope}]",
                                kb.shape()
                            )));
                        }
                        if vb.shape() != [h, d_v, d_c] {
                            return Err(Error::InvalidArgument(format!(
                                "{p}.attn_v_b.weight shape {:?}, expected [{h}, {d_v}, {d_c}]",
                                vb.shape()
                            )));
                        }
                        let uk = kb.try_transpose(&[0, 2, 1])?.try_contiguous()?;
                        let uv = vb.try_transpose(&[0, 2, 1])?.try_contiguous()?;
                        crate::eval(&[&uk, &uv])?;
                        (uk, uv)
                    } else {
                        let kvb_raw = load_dense_3d(&format!("{p}.attn_kv_b.weight"))?;
                        if kvb_raw.shape() != [h * (d_nope + d_v), d_c] {
                            return Err(Error::InvalidArgument(format!(
                                "{p}.attn_kv_b.weight shape {:?}, expected [{}, {d_c}]",
                                kvb_raw.shape(),
                                h * (d_nope + d_v)
                            )));
                        }
                        let kvb = kvb_raw.try_reshape(&[h, d_nope + d_v, d_c])?;
                        let uk = kvb.try_slice(1, 0, d_nope)?.try_contiguous()?;
                        let uv = kvb.try_slice(1, d_nope, d_nope + d_v)?.try_transpose(&[0, 2, 1])?.try_contiguous()?;
                        crate::eval(&[&uk, &uv])?;
                        (uk, uv)
                    };
                    let o_proj = load_linear(&format!("{p}.attn_output.weight"))?;
                    let indexer = if g5_cfg.index_num_heads > 0 && self.info(&format!("{p}.indexer_q.weight")).is_some() {
                        let k_norm = if self.info(&format!("{p}.indexer_k_norm.weight")).is_some() {
                            Some(load_norm(&format!("{p}.indexer_k_norm.weight"))?)
                        } else {
                            None
                        };
                        Some(Glm5DsaIndexer {
                            q_proj: load_linear(&format!("{p}.indexer_q.weight"))?,
                            k_proj: load_linear(&format!("{p}.indexer_k.weight"))?,
                            k_norm,
                            head_weights: load_linear(&format!("{p}.indexer_weights.weight"))?,
                            num_heads: g5_cfg.index_num_heads,
                            head_dim: g5_cfg.index_head_dim,
                            topk: g5_cfg.index_topk,
                            kpool: g5_cfg.index_kpool,
                            always_select_tail: g5_cfg.index_kpool_always_select_tail,
                        })
                    } else {
                        None
                    };
                    Glm5Mixer::Dsa(Box::new(Glm5DsaBlock {
                        q_proj,
                        kv_a,
                        kv_a_norm,
                        w_uk,
                        w_uv,
                        o_proj,
                        indexer,
                        share_group: g5_cfg.index_share_groups[i],
                    }))
                }
            };

            let mlp = if let Some(moe_cfg) = &c.moe
                && moe_cfg.is_sparse(i)
            {
                let router = load_linear(&format!("{p}.ffn_gate_inp.weight"))?;
                let gate = load_experts(&format!("{p}.ffn_gate_exps.weight"))?;
                let up = load_experts(&format!("{p}.ffn_up_exps.weight"))?;
                let down = load_experts(&format!("{p}.ffn_down_exps.weight"))?;
                let exp_probs_b = if self.info(&format!("{p}.exp_probs_b.bias")).is_some() {
                    Some(load_f32(&format!("{p}.exp_probs_b.bias"))?)
                } else {
                    None
                };
                let shared = if self.info(&format!("{p}.ffn_gate_shexp.weight")).is_some() {
                    let sg = load_linear(&format!("{p}.ffn_gate_shexp.weight"))?;
                    let su = load_linear(&format!("{p}.ffn_up_shexp.weight"))?;
                    let sd = load_linear(&format!("{p}.ffn_down_shexp.weight"))?;
                    Some(SharedExpert {
                        mlp: Mlp { gate_up: Projections::new(vec![sg, su])?, down: sd },
                        gate: None,
                    })
                } else {
                    None
                };
                FeedForward::Moe(Box::new(SparseMoe {
                    router,
                    gate,
                    up,
                    down,
                    top_k: moe_cfg.num_experts_per_tok,
                    norm_topk_prob: moe_cfg.norm_topk_prob,
                    sigmoid_pre_input: moe_cfg.sigmoid_pre_input,
                    v3_routing: moe_cfg.v3_routing.clone(),
                    exp_probs_b,
                    shared,
                }))
            } else {
                let g = load_linear(&format!("{p}.ffn_gate.weight"))?;
                let u = load_linear(&format!("{p}.ffn_up.weight"))?;
                let d = load_linear(&format!("{p}.ffn_down.weight"))?;
                FeedForward::Dense(Mlp { gate_up: Projections::new(vec![g, u])?, down: d })
            };

            layers.push(Glm5Layer { input_norm, mixer, attn_mhc, post_attn_norm, mlp, ffn_mhc });
        }

        // Load optional `Glm5Next` MTP blocks (`blk.{L + m}.nextn.*` + DSA/MLA + FFN).
        let mut mtp_blocks = Vec::new();
        let mtp_layers = if opts.skip_mtp { 0 } else { mc.mtp_layers };
        for m in 0..mtp_layers {
            let im = c.num_layers + m;
            let eh_name = format!("blk.{im}.nextn.eh_proj.weight");
            if self.info(&eh_name).is_none() {
                break;
            }
            let p = format!("blk.{im}");
            let enorm = load_norm(&format!("{p}.nextn.enorm.weight"))?;
            let hnorm_name = format!("{p}.nextn.hnorm.weight");
            let hnorm_arr = load_f32(&hnorm_name)?;
            let hnorm = if hnorm_arr.ndim() == 2 {
                Glm5MtpHnorm::MultiStream { weight: hnorm_arr, eps: c.rms_norm_eps }
            } else {
                let w = if hnorm_arr.dtype() != act && hnorm_arr.dtype() != Dtype::F32 {
                    hnorm_arr.try_astype(act)?
                } else {
                    hnorm_arr
                };
                Glm5MtpHnorm::Single(RmsNorm { weight: detach(w)?, eps: c.rms_norm_eps, zc_raw: None })
            };
            let eh_proj = load_linear(&eh_name)?;
            let input_norm = load_norm(&format!("{p}.attn_norm.weight"))?;
            let post_attn_norm = load_norm(&format!("{p}.ffn_norm.weight"))?;

            let q_proj = if dc.q_lora_rank.is_some() {
                MlaQueryProj::LowRank {
                    q_a: load_linear(&format!("{p}.attn_q_a.weight"))?,
                    q_a_norm: load_norm(&format!("{p}.attn_q_a_norm.weight"))?,
                    q_b: load_linear(&format!("{p}.attn_q_b.weight"))?,
                }
            } else {
                MlaQueryProj::Direct(load_linear(&format!("{p}.attn_q.weight"))?)
            };
            let kv_a = load_linear(&format!("{p}.attn_kv_a_mqa.weight"))?;
            let kv_a_norm = load_norm(&format!("{p}.attn_kv_a_norm.weight"))?;
            let (h, d_c, d_nope, d_v) = (dc.num_heads, dc.kv_lora_rank, dc.qk_nope_head_dim, dc.v_head_dim);
            let (w_uk, w_uv) = if self.info(&format!("{p}.attn_k_b.weight")).is_some() {
                let kb = load_dense_3d(&format!("{p}.attn_k_b.weight"))?;
                let vb = load_dense_3d(&format!("{p}.attn_v_b.weight"))?;
                let uk = kb.try_transpose(&[0, 2, 1])?.try_contiguous()?;
                let uv = vb.try_transpose(&[0, 2, 1])?.try_contiguous()?;
                crate::eval(&[&uk, &uv])?;
                (uk, uv)
            } else {
                let kvb_raw = load_dense_3d(&format!("{p}.attn_kv_b.weight"))?;
                let kvb = kvb_raw.try_reshape(&[h, d_nope + d_v, d_c])?;
                let uk = kvb.try_slice(1, 0, d_nope)?.try_contiguous()?;
                let uv = kvb.try_slice(1, d_nope, d_nope + d_v)?.try_transpose(&[0, 2, 1])?.try_contiguous()?;
                crate::eval(&[&uk, &uv])?;
                (uk, uv)
            };
            let o_proj = load_linear(&format!("{p}.attn_output.weight"))?;
            let indexer = if g5_cfg.index_num_heads > 0 && self.info(&format!("{p}.indexer_q.weight")).is_some() {
                let k_norm = if self.info(&format!("{p}.indexer_k_norm.weight")).is_some() {
                    Some(load_norm(&format!("{p}.indexer_k_norm.weight"))?)
                } else {
                    None
                };
                Some(Glm5DsaIndexer {
                    q_proj: load_linear(&format!("{p}.indexer_q.weight"))?,
                    k_proj: load_linear(&format!("{p}.indexer_k.weight"))?,
                    k_norm,
                    head_weights: load_linear(&format!("{p}.indexer_weights.weight"))?,
                    num_heads: g5_cfg.index_num_heads,
                    head_dim: g5_cfg.index_head_dim,
                    topk: g5_cfg.index_topk,
                    kpool: g5_cfg.index_kpool,
                    always_select_tail: g5_cfg.index_kpool_always_select_tail,
                })
            } else {
                None
            };
            let dsa = Glm5DsaBlock {
                q_proj,
                kv_a,
                kv_a_norm,
                w_uk,
                w_uv,
                o_proj,
                indexer,
                share_group: Some(0),
            };
            let mlp = if self.info(&format!("{p}.ffn_gate_inp.weight")).is_some()
                && let Some(moe_cfg) = &c.moe
            {
                let router = load_linear(&format!("{p}.ffn_gate_inp.weight"))?;
                let gate = load_experts(&format!("{p}.ffn_gate_exps.weight"))?;
                let up = load_experts(&format!("{p}.ffn_up_exps.weight"))?;
                let down = load_experts(&format!("{p}.ffn_down_exps.weight"))?;
                let exp_probs_b = if self.info(&format!("{p}.exp_probs_b.bias")).is_some() {
                    Some(load_f32(&format!("{p}.exp_probs_b.bias"))?)
                } else {
                    None
                };
                let shared = if self.info(&format!("{p}.ffn_gate_shexp.weight")).is_some() {
                    let sg = load_linear(&format!("{p}.ffn_gate_shexp.weight"))?;
                    let su = load_linear(&format!("{p}.ffn_up_shexp.weight"))?;
                    let sd = load_linear(&format!("{p}.ffn_down_shexp.weight"))?;
                    Some(SharedExpert {
                        mlp: Mlp { gate_up: Projections::new(vec![sg, su])?, down: sd },
                        gate: None,
                    })
                } else {
                    None
                };
                FeedForward::Moe(Box::new(SparseMoe {
                    router,
                    gate,
                    up,
                    down,
                    top_k: moe_cfg.num_experts_per_tok,
                    norm_topk_prob: moe_cfg.norm_topk_prob,
                    sigmoid_pre_input: moe_cfg.sigmoid_pre_input,
                    v3_routing: moe_cfg.v3_routing.clone(),
                    exp_probs_b,
                    shared,
                }))
            } else {
                let g = load_linear(&format!("{p}.ffn_gate.weight"))?;
                let u = load_linear(&format!("{p}.ffn_up.weight"))?;
                let d = load_linear(&format!("{p}.ffn_down.weight"))?;
                FeedForward::Dense(Mlp { gate_up: Projections::new(vec![g, u])?, down: d })
            };
            let head_norm = if self.info(&format!("{p}.nextn.shared_head_norm.weight")).is_some() {
                Some(load_norm(&format!("{p}.nextn.shared_head_norm.weight"))?)
            } else if self.info(&format!("{p}.nextn.shared_head.norm.weight")).is_some() {
                Some(load_norm(&format!("{p}.nextn.shared_head.norm.weight"))?)
            } else {
                None
            };
            let head_proj = if self.info(&format!("{p}.nextn.shared_head.weight")).is_some() {
                Some(load_linear(&format!("{p}.nextn.shared_head.weight"))?)
            } else {
                None
            };
            mtp_blocks.push(Glm5MtpBlock {
                enorm,
                hnorm,
                eh_proj,
                input_norm,
                dsa,
                post_attn_norm,
                mlp,
                head_norm,
                head_proj,
            });
        }
        let mtp = (!mtp_blocks.is_empty()).then(|| Box::new(Glm5MtpHead { blocks: mtp_blocks }));

        Ok(LlamaModel {
            config: c.clone(),
            embed,
            layers: Vec::new(),
            norm,
            lm_head: head,
            device: dev,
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
            glm5: Some(Box::new(Glm5Extra { config: g5_cfg, layers, mtp })),
            gpt_oss: None,
            nanbeige: None,
            nemotron_h: None,
            media: None,
            f32_residual: opts.f32_residual,
        })
    }
}
