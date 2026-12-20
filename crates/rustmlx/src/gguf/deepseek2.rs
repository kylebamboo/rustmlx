//! DeepSeek-V2 / V3 / R1 & Kimi K2 (`general.architecture = "deepseek2"` / `"kimi_k2"`) GGUF
//! metadata parser and model loader.
//!
//! Supports both modern pre-split 3D `attn_k_b` / `attn_v_b` GGUFs and legacy `attn_kv_b` GGUFs,
//! direct `attn_q` (V2-Lite) or low-rank `attn_q_a`/`attn_q_b` (V3/R1/Kimi K2), dense leading
//! layers, and V3-routed MoE (`sigmoid` + `exp_probs_b` + grouped top-k + `routed_scaling_factor`).
//! Also Mistral Small 4 (`mistral4`): the same graph with softmax routing, a shared expert, a
//! fused `ffn_gate_up_exps` tensor (gate rows, then up rows, per expert) and the Llama-4 query
//! temperature (`attention.temperature_scale`, [`crate::nn::Config::attn_temp_scale`]).

use super::config::{GgufLoadOptions, ModelConfig, md_err};
use super::{Gguf, SUPPORTED_QUANT};
use crate::deepseek2::{
    DeepSeek2Config, DeepSeek2Extra, DeepSeek2MtpBlock, DeepSeek2MtpHead, MlaBlock, MlaQueryProj,
};
use crate::moe::{Experts, SharedExpert, SparseMoe};
use crate::nn::{Embedding, FeedForward, Linear, LlamaModel, Mlp, Projections, RmsNorm};
use crate::{Array, Dtype, Error, GgufFormat, GgufWeight, Result};

fn is_known_deepseek2_tensor(gguf: &str, layers: usize, mtp_layers: usize) -> bool {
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
            | "ffn_norm.weight"
            | "ffn_gate.weight"
            | "ffn_up.weight"
            | "ffn_down.weight"
            | "ffn_gate_inp.weight"
            | "exp_probs_b.bias"
            | "ffn_gate_exps.weight"
            | "ffn_gate_up_exps.weight"
            | "ffn_up_exps.weight"
            | "ffn_down_exps.weight"
            | "ffn_gate_shexp.weight"
            | "ffn_up_shexp.weight"
            | "ffn_down_shexp.weight"
    )
}

impl Gguf {
    pub(super) fn deepseek2_config(
        &self,
        name: &str,
        num_heads: usize,
        head_dim: usize,
        rs: &super::config::RopeScaling,
    ) -> Result<DeepSeek2Config> {
        let k = |s: &str| format!("{name}.{s}");
        let kv_lora_rank = self
            .usize_key(&k("attention.kv_lora_rank"))?
            .filter(|&v| v > 0)
            .ok_or_else(|| md_err(format!("missing {}", k("attention.kv_lora_rank"))))?;
        let q_lora_rank = self.usize_key(&k("attention.q_lora_rank"))?.filter(|&v| v > 0);
        let qk_rope_head_dim = self
            .usize_key(&k("rope.dimension_count"))?
            .filter(|&v| v > 0)
            .ok_or_else(|| md_err(format!("missing {}", k("rope.dimension_count"))))?;
        let key_len = self
            .usize_key(&k("attention.key_length_mla"))?
            .or(self.usize_key(&k("attention.key_length"))?)
            .unwrap_or(head_dim);
        if key_len <= qk_rope_head_dim {
            return Err(md_err(format!(
                "deepseek2 key_length ({key_len}) <= rope.dimension_count ({qk_rope_head_dim})"
            )));
        }
        let qk_nope_head_dim = key_len - qk_rope_head_dim;
        let v_head_dim = self
            .usize_key(&k("attention.value_length_mla"))?
            .or(self.usize_key(&k("attention.value_length"))?)
            .unwrap_or(qk_nope_head_dim);
        let latent = kv_lora_rank + qk_rope_head_dim;
        if latent > reference::mla::MLA_MAX_DK {
            return Err(Error::Unsupported(format!(
                "deepseek2 latent dim {latent} exceeds MLA_MAX_DK ({})",
                reference::mla::MLA_MAX_DK
            )));
        }
        // YaRN mscale attention adjustment, as the GGUF reference computes it: 1/sqrt(d_k) is multiplied by
        // mscale^2 with mscale = attn_factor * (1 + yarn_log_multiplier * ln(factor)) when YaRN scaling is
        // active. The converter writes `yarn_log_multiplier` as 0.1 * mscale_all_dim (0.1 for V3 / Kimi /
        // Mistral Small 4, whose mscale_all_dim is 1; 0.0707 for V2-Lite's 0.707); absent means 0.1.
        let base_scale = 1.0f32 / (key_len as f32).sqrt();
        let attn_scale = if rs.kind.as_deref() == Some("yarn")
            && let Some(factor) = rs.factor.filter(|&f| f > 1.0)
        {
            let af = rs.attn_factor.unwrap_or(1.0);
            let log_mul = rs.yarn_log_mul.filter(|m| m.is_finite()).unwrap_or(0.1);
            let m = af * (log_mul * factor.ln() + 1.0);
            (base_scale as f64 * m * m) as f32
        } else {
            base_scale
        };
        Ok(DeepSeek2Config {
            q_lora_rank,
            kv_lora_rank,
            qk_nope_head_dim,
            qk_rope_head_dim,
            v_head_dim,
            num_heads,
            attn_scale,
            rope_traditional: true,
            mistral4: name == "mistral4",
            exact_moe_down: name == "mistral4",
        })
    }

    pub(super) fn load_deepseek2_model(&self, mc: &ModelConfig, opts: GgufLoadOptions) -> Result<LlamaModel> {
        let Some(ds_cfg) = mc.deepseek2.clone() else {
            return Err(Error::Internal("load_deepseek2_model without DeepSeek2Config".into()));
        };
        let c = &mc.config;
        for t in self.tensors() {
            if !is_known_deepseek2_tensor(&t.name, c.num_layers, mc.mtp_layers) {
                return Err(Error::Unsupported(format!("unknown deepseek2 GGUF tensor {:?}", t.name)));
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
            let c = a.try_copy()?;
            crate::eval(&[&c])?;
            Ok(c)
        };
        let load_linear = |name: &str| -> Result<Linear> {
            let info = self.need(name)?;
            if info.ty.dtype().is_none() {
                let fmt = GgufFormat::from_ggml_type(info.ty.id()).ok_or_else(|| {
                    Error::Unsupported(format!("GGUF tensor {name:?} is {}: supported quantised types are {SUPPORTED_QUANT}", info.ty.name()))
                })?;
                let w = self.gguf_weight(name, fmt, &info.shape())?;
                return Ok(Linear::Gguf { w, bias: None });
            }
            let w = self.array(name)?;
            let w = if w.dtype() != act { w.try_astype(act)? } else { w };
            Ok(Linear::Dense { w: detach(w)?, bias: None })
        };

        let load_norm = |name: &str| -> Result<RmsNorm> {
            let w = self.array(name)?;
            let w = if w.dtype() != act && w.dtype() != Dtype::F32 {
                w.try_astype(act)?
            } else {
                w
            };
            Ok(RmsNorm { weight: detach(w)?, eps: c.rms_norm_eps, zc_raw: None })
        };

        let load_dense_3d = |name: &str| -> Result<Array> {
            let info = self.need(name)?;
            if info.ty.dtype().is_none() {
                let fmt = GgufFormat::from_ggml_type(info.ty.id()).ok_or_else(|| {
                    Error::Unsupported(format!("GGUF tensor {name:?} is {}: supported quantised types are {SUPPORTED_QUANT}", info.ty.name()))
                })?;
                let w = self.gguf_weight(name, fmt, &info.shape())?;
                return w.try_dequantize(act);
            }
            let a = self.array(name)?;
            let a = if a.dtype() != act { a.try_astype(act)? } else { a };
            detach(a)
        };

        // `ffn_gate_up_exps` `[E, 2I, D]`: gate rows then up rows of each expert. Quantised rows are
        // whole blocks, so the split is a byte copy and exact for every supported type (Q4_K: row ranges
        // of the stack, used in place).
        let load_gate_up = |name: &str, e: usize, im: usize, d: usize| -> Result<(Experts, Experts)> {
            let t = self.need(name)?;
            if t.shape() != [e, 2 * im, d] {
                return Err(Error::Format(format!("{name}: expected [{e}, {}, {d}], got {:?}", 2 * im, t.shape())));
            }
            if t.ty.dtype().is_none() {
                let fmt = GgufFormat::from_ggml_type(t.ty.id()).ok_or_else(|| {
                    Error::Unsupported(format!("GGUF tensor {name:?} is {}: supported quantised types are {SUPPORTED_QUANT}", t.ty.name()))
                })?;
                // the file's own words, mapped: gate and up are row ranges of every expert of the one stack, used in place
                // (any other case, a copy or a repacked format, keeps the byte split into two independent weights below)
                if fmt.verbatim()
                    && let Some(stack) = self.mapped_weight(name, t.offset, t.offset + t.nbytes, fmt, &[e, 2 * im, d])?
                {
                    let mut halves = stack.try_split_expert_rows(&[im, im])?.into_iter();
                    let (Some(gw), Some(uw)) = (halves.next(), halves.next()) else {
                        return Err(Error::Internal(format!("{name}: split into fewer than two halves")));
                    };
                    return Ok((Experts::Gguf { w: gw }, Experts::Gguf { w: uw }));
                }
                let rows = e * 2 * im;
                if rows == 0 || !t.nbytes.is_multiple_of(rows) {
                    return Err(Error::Format(format!("{name}: {} bytes not divisible by {rows} rows", t.nbytes)));
                }
                self.refuse_tensor_scale(name)?;
                let half = im * (t.nbytes / rows);
                let raw = self.tensor_slice(name, t.offset, t.offset + t.nbytes)?;
                let (mut g, mut u) = (Vec::with_capacity(e * half), Vec::with_capacity(e * half));
                for ex in raw.chunks_exact(2 * half) {
                    g.extend_from_slice(&ex[..half]);
                    u.extend_from_slice(&ex[half..]);
                }
                let gw = GgufWeight::from_blocks(&g, fmt, &[e, im, d], dev)?;
                let uw = GgufWeight::from_blocks(&u, fmt, &[e, im, d], dev)?;
                self.release_tensor_bytes(name, t.offset, t.offset + t.nbytes)?;
                return Ok((Experts::Gguf { w: gw }, Experts::Gguf { w: uw }));
            }
            let a = self.array(name)?;
            let a = if a.dtype() != act { a.try_astype(act)? } else { a };
            let g = detach(a.try_slice(1, 0, im)?.try_contiguous()?)?;
            let u = detach(a.try_slice(1, im, 2 * im)?.try_contiguous()?)?;
            Ok((Experts::Dense { w: g }, Experts::Dense { w: u }))
        };

        let load_experts = |name: &str| -> Result<Experts> {
            let info = self.need(name)?;
            if info.ty.dtype().is_none() {
                let fmt = GgufFormat::from_ggml_type(info.ty.id()).ok_or_else(|| {
                    Error::Unsupported(format!("GGUF tensor {name:?} is {}: supported quantised types are {SUPPORTED_QUANT}", info.ty.name()))
                })?;
                let w = self.gguf_weight(name, fmt, &info.shape())?;
                return Ok(Experts::Gguf { w });
            }
            let w = self.array(name)?;
            let w = if w.dtype() != act { w.try_astype(act)? } else { w };
            Ok(Experts::Dense { w: detach(w)? })
        };

        let embed = Embedding(load_linear("token_embd.weight")?, opts.f32_residual);
        let norm = load_norm("output_norm.weight")?;
        let head = if self.info("output.weight").is_some() {
            Some(load_linear("output.weight")?)
        } else {
            None
        };

        let h = ds_cfg.num_heads;
        let d_nope = ds_cfg.qk_nope_head_dim;
        let d_c = ds_cfg.kv_lora_rank;
        let d_v = ds_cfg.v_head_dim;
        let mut layers = Vec::with_capacity(c.num_layers);

        let load_mla_block = |i: usize, use_moe: bool| -> Result<MlaBlock> {
            let p = format!("blk.{i}");
            let input_norm = load_norm(&format!("{p}.attn_norm.weight"))?;
            let q_proj = if ds_cfg.q_lora_rank.is_some() {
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
                // Legacy unified attn_kv_b: [H * (d_nope + d_v), d_c] -> [H, d_nope + d_v, d_c]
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
            let post_attn_norm = load_norm(&format!("{p}.ffn_norm.weight"))?;

            let mlp = if use_moe
                && let Some(mc_moe) = c.moe.as_ref()
            {
                let router = load_linear(&format!("{p}.ffn_gate_inp.weight"))?;
                let (gate, up) = if self.info(&format!("{p}.ffn_gate_up_exps.weight")).is_some() {
                    load_gate_up(&format!("{p}.ffn_gate_up_exps.weight"), mc_moe.num_experts, mc_moe.moe_intermediate_size, c.hidden_size)?
                } else {
                    (load_experts(&format!("{p}.ffn_gate_exps.weight"))?, load_experts(&format!("{p}.ffn_up_exps.weight"))?)
                };
                let down = load_experts(&format!("{p}.ffn_down_exps.weight"))?;
                let exp_probs_b = if self.info(&format!("{p}.exp_probs_b.bias")).is_some() {
                    Some(detach(self.array(&format!("{p}.exp_probs_b.bias"))?)?)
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
                    top_k: mc_moe.num_experts_per_tok,
                    norm_topk_prob: mc_moe.norm_topk_prob,
                    sigmoid_pre_input: mc_moe.sigmoid_pre_input,
                    v3_routing: mc_moe.v3_routing.clone(),
                    exp_probs_b,
                    shared,
                }))
            } else {
                let g = load_linear(&format!("{p}.ffn_gate.weight"))?;
                let u = load_linear(&format!("{p}.ffn_up.weight"))?;
                let d = load_linear(&format!("{p}.ffn_down.weight"))?;
                FeedForward::Dense(Mlp { gate_up: Projections::new(vec![g, u])?, down: d })
            };

            Ok(MlaBlock {
                input_norm,
                q_proj,
                kv_a,
                kv_a_norm,
                w_uk,
                w_uv,
                o_proj,
                post_attn_norm,
                mlp,
            })
        };

        for i in 0..c.num_layers {
            let is_sparse = c.moe.as_ref().is_some_and(|m| m.is_sparse(i));
            layers.push(load_mla_block(i, is_sparse)?);
        }

        // Load optional DeepSeek-V3 / R1 / GLM MLA MTP blocks (`blk.{L + m}.nextn.*`).
        // Gracefully skip if a community quant stripped the `nextn` tensors while keeping metadata.
        let mut mtp_blocks = Vec::new();
        let mtp_layers = if opts.skip_mtp { 0 } else { mc.mtp_layers };
        for m in 0..mtp_layers {
            let im = c.num_layers + m;
            let eh_name = format!("blk.{im}.nextn.eh_proj.weight");
            if self.info(&eh_name).is_none() {
                break;
            }
            let enorm = load_norm(&format!("blk.{im}.nextn.enorm.weight"))?;
            let hnorm = load_norm(&format!("blk.{im}.nextn.hnorm.weight"))?;
            let eh_proj = load_linear(&eh_name)?;
            let use_moe = self.info(&format!("blk.{im}.ffn_gate_inp.weight")).is_some();
            let block = load_mla_block(im, use_moe)?;
            let head_norm = if self.info(&format!("blk.{im}.nextn.shared_head_norm.weight")).is_some() {
                Some(load_norm(&format!("blk.{im}.nextn.shared_head_norm.weight"))?)
            } else if self.info(&format!("blk.{im}.nextn.shared_head.norm.weight")).is_some() {
                Some(load_norm(&format!("blk.{im}.nextn.shared_head.norm.weight"))?)
            } else {
                None
            };
            let head_proj = if self.info(&format!("blk.{im}.nextn.shared_head.weight")).is_some() {
                Some(load_linear(&format!("blk.{im}.nextn.shared_head.weight"))?)
            } else {
                None
            };
            mtp_blocks.push(DeepSeek2MtpBlock {
                enorm,
                hnorm,
                eh_proj,
                block,
                head_norm,
                head_proj,
            });
        }
        let mtp = (!mtp_blocks.is_empty()).then(|| Box::new(DeepSeek2MtpHead { blocks: mtp_blocks }));

        let cfg = c.clone();

        Ok(LlamaModel {
            config: cfg,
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
            decoder_prefix: "model".into(),
            lm_head_prefix: "lm_head".into(),
            qwen4: None,
            llama4: None,
            inkling2: None,
            muse: None,
            gemma4: None,
            deepseek2: Some(Box::new(DeepSeek2Extra { config: ds_cfg, layers, mtp })),
            glm5: None,
            gpt_oss: None,
            nanbeige: None,
            nemotron_h: None,
            media: None,
            f32_residual: opts.f32_residual,
        })
    }
}
