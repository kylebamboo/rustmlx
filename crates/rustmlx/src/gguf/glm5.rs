//! GLM-5.3 / `Glm5Next` (`general.architecture = "glm5next"` / `"glm5-next"`) GGUF metadata
//! parser and hybrid 3:1 KDA + DSA + 4-stream mHC model loader.

use super::model::{GgufLoadOptions, ModelConfig, md_err};
use super::{ArrayValue, Gguf, SUPPORTED_QUANT, Value};
use crate::deepseek2::MlaQueryProj;
use crate::glm5::model::{
    Glm5Config, Glm5DsaBlock, Glm5DsaIndexer, Glm5Extra, Glm5KdaBlock, Glm5Layer, Glm5LayerKind,
    Glm5MhcWeights, Glm5Mixer,
};
use crate::glm5::{GLM5_DEFAULT_INDEX_KPOOL, MHC_DEFAULT_SINKHORN_ITERS};
use crate::moe::{Experts, SharedExpert, SparseMoe};
use crate::nn::{Embedding, FeedForward, Linear, LlamaModel, Mlp, Projections, RmsNorm};
use crate::{Array, Dtype, Error, GgufFormat, GgufWeight, Result};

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
        rs: &super::model::RopeScaling,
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
        let detach = |a: Array| -> Result<Array> {
            let cp = a.try_copy()?;
            crate::eval(&[&cp])?;
            Ok(cp)
        };
        let load_linear = |name: &str| -> Result<Linear> {
            let info = self.need(name)?;
            if info.ty.dtype().is_none() {
                let fmt = GgufFormat::from_ggml_type(info.ty.id()).ok_or_else(|| {
                    Error::Unsupported(format!(
                        "GGUF tensor {name:?} is {}: supported quantised types are {SUPPORTED_QUANT}",
                        info.ty.name()
                    ))
                })?;
                let raw = self.tensor_slice(name, info.offset, info.offset + info.nbytes)?;
                let w = GgufWeight::from_blocks(raw, fmt, &info.shape(), dev)?;
                return Ok(Linear::Gguf { w, bias: None });
            }
            let w = self.array(name)?;
            let w = if w.dtype() != act { w.try_astype(act)? } else { w };
            Ok(Linear::Dense { w: detach(w)?, bias: None })
        };
        let load_linear_any = |a: &str, b: &str| -> Result<Linear> {
            if self.info(a).is_some() { load_linear(a) } else { load_linear(b) }
        };
        let load_norm = |name: &str| -> Result<RmsNorm> {
            let w = self.array(name)?;
            let w = if w.dtype() != act && w.dtype() != Dtype::F32 { w.try_astype(act)? } else { w };
            Ok(RmsNorm { weight: detach(w)?, eps: c.rms_norm_eps, zc_raw: None })
        };
        let load_f32 = |name: &str| -> Result<Array> {
            let a = self.array(name)?;
            let a = if a.dtype() != Dtype::F32 { a.try_astype(Dtype::F32)? } else { a };
            detach(a)
        };
        let load_dense_3d = |name: &str| -> Result<Array> {
            let info = self.need(name)?;
            if info.ty.dtype().is_none() {
                let fmt = GgufFormat::from_ggml_type(info.ty.id()).ok_or_else(|| {
                    Error::Unsupported(format!("GGUF tensor {name:?} is {}", info.ty.name()))
                })?;
                let raw = self.tensor_slice(name, info.offset, info.offset + info.nbytes)?;
                let w = GgufWeight::from_blocks(raw, fmt, &info.shape(), dev)?;
                return w.try_dequantize(act);
            }
            let a = self.array(name)?;
            let a = if a.dtype() != act { a.try_astype(act)? } else { a };
            detach(a)
        };
        let load_experts = |name: &str| -> Result<Experts> {
            let info = self.need(name)?;
            if info.ty.dtype().is_none() {
                let fmt = GgufFormat::from_ggml_type(info.ty.id()).ok_or_else(|| {
                    Error::Unsupported(format!("GGUF tensor {name:?} is {}", info.ty.name()))
                })?;
                let raw = self.tensor_slice(name, info.offset, info.offset + info.nbytes)?;
                let w = GgufWeight::from_blocks(raw, fmt, &info.shape(), dev)?;
                return Ok(Experts::Gguf { w });
            }
            let w = self.array(name)?;
            let w = if w.dtype() != act { w.try_astype(act)? } else { w };
            Ok(Experts::Dense { w: detach(w)? })
        };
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
                        qkv: load_linear_any(&format!("{p}.kda_qkv.weight"), &format!("{p}.ssm_in.weight"))?,
                        conv_weight: load_f32(&conv_n)?,
                        f_a: load_linear(&format!("{p}.kda_f_a.weight"))?,
                        f_b: load_linear(&format!("{p}.kda_f_b.weight"))?,
                        a_log: load_f32(&a_n)?,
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
            steer: None,
            decoder_prefix: String::from("model."),
            lm_head_prefix: String::from("lm_head"),
            qwen4: None,
            llama4: None,
            inkling2: None,
            muse: None,
            gemma4: None,
            deepseek2: None,
            glm5: Some(Box::new(Glm5Extra { config: g5_cfg, layers })),
            f32_residual: opts.f32_residual,
        })
    }
}
