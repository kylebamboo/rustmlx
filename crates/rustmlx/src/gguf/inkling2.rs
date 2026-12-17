//! Inkling 2 (`general.architecture = "inkling2"` or `"inkling2_loop"`) GGUF metadata parser
//! and fail-closed model loader (`docs/FP_CONTRACT_INKLING2.md`).

use super::model::{Arch, GgufLoadOptions, ModelConfig, md_err};
use super::{Gguf, SUPPORTED_QUANT, Value};
use crate::inkling2::{
    Inkling2AttnKind, Inkling2Config, Inkling2Controller, Inkling2Extra, Inkling2Layer,
    Inkling2LoopConfig, Inkling2LoopLayer, Inkling2Moe, ShortConvWeight,
};
use crate::moe::Experts;
use crate::nn::{Embedding, LlamaModel, Linear, Projections, RmsNorm};
use crate::{Array, Dtype, Error, GgufFormat, GgufWeight, Result};
use std::collections::HashSet;

const LLAMA_MAX_LAYERS_SLOTS: usize = 512;

impl Gguf {
    /// Read a positive integer key that llama.cpp stores either as a scalar or as a uniform
    /// per-layer array (e.g. `inkling2_loop.attention.head_count = [24, 24, ...]`).
    pub(super) fn uniform_usize_key(&self, key: &str, layers: Option<usize>) -> Result<Option<usize>> {
        let Some(v) = self.get(key) else { return Ok(None) };
        if let Some(x) = v.as_u64() {
            return usize::try_from(x).map(Some).map_err(|_| md_err(format!("{key} overflows usize")));
        }
        let Some(arr) = v.as_array().and_then(|a| a.to_u64s()) else {
            return Err(md_err(format!("{key} must be a non-negative integer or integer array, got {}", v.type_name())));
        };
        if arr.is_empty() {
            return Err(md_err(format!("{key} array is empty")));
        }
        if let Some(nl) = layers
            && arr.len() != nl
        {
            return Err(md_err(format!("{key} has {} entries, expected block_count {nl}", arr.len())));
        }
        let first = arr[0];
        if arr.iter().any(|&x| x != first) {
            return Err(Error::Unsupported(format!("GGUF metadata: {key} varies across layers (heterogeneous per-layer dims are not supported)")));
        }
        usize::try_from(first).map(Some).map_err(|_| md_err(format!("{key} overflows usize")))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn inkling2_config(&self, arch: Arch, name: &str, hidden_size: usize, layers: usize, num_heads: usize, num_kv_heads: usize, head_dim: usize, vocab_size: usize) -> Result<Inkling2Config> {
        let k = |s: &str| format!("{name}.{s}");
        let need_usize = |s: &str| self.usize_key(&k(s))?.ok_or_else(|| md_err(format!("missing {}", k(s))));
        let need_f32 = |s: &str| -> Result<f32> {
            self.f64_key(&k(s))?.map(|x| x as f32).ok_or_else(|| md_err(format!("missing {}", k(s))))
        };

        if let Some(rd) = self.usize_key(&k("rope.dimension_count"))?
            && rd != 0
        {
            return Err(Error::Unsupported(format!("{} is {rd} (Inkling 2 requires NoPE rope.dimension_count = 0)", k("rope.dimension_count"))));
        }
        if let Some(ks) = self.usize_key(&k("attention.key_length_swa"))?
            && ks != head_dim
        {
            return Err(Error::Unsupported(format!("{} ({ks}) != key_length ({head_dim})", k("attention.key_length_swa"))));
        }
        if let Some(vs) = self.usize_key(&k("attention.value_length_swa"))?
            && vs != head_dim
        {
            return Err(Error::Unsupported(format!("{} ({vs}) != key_length ({head_dim})", k("attention.value_length_swa"))));
        }

        let vocab_size_unpadded = need_usize("vocab_size_unpadded")?;
        if vocab_size_unpadded == 0 || vocab_size_unpadded > vocab_size {
            return Err(md_err(format!("vocab_size_unpadded ({vocab_size_unpadded}) must be in 1..=vocab_size ({vocab_size})")));
        }
        if let Some(toks) = self.get("tokenizer.ggml.tokens").and_then(Value::as_array)
            && toks.len() != vocab_size_unpadded
        {
            return Err(md_err(format!(
                "inkling2: tokenizer size ({}) must equal vocab_size_unpadded ({vocab_size_unpadded})",
                toks.len()
            )));
        }

        let sliding_window = need_usize("attention.sliding_window")?;
        let relative_length = need_usize("attention.relative_length")?;
        let relative_extent = need_usize("attention.relative_extent")?;
        let attn_res_block_size = need_usize("attn_res.block_size")?;
        let shortconv_l_cache = need_usize("shortconv.l_cache")?;
        let log_scale_floor_u = need_usize("attention.log_scale_floor")?;
        let log_scale_floor = u32::try_from(log_scale_floor_u).map_err(|_| md_err("attention.log_scale_floor exceeds u32"))?;

        let pat_key = k("attention.sliding_window_pattern");
        let is_swa = self
            .get(&pat_key)
            .and_then(Value::as_array)
            .and_then(|a| a.as_bools())
            .ok_or_else(|| md_err(format!("missing or non-bool array {pat_key}")))?
            .to_vec();

        if is_swa.len() != layers
            || head_dim == 0
            || head_dim > crate::inkling2::REL_SINK_ATTN_MAX_D
            || relative_length == 0
            || relative_extent == 0
            || sliding_window == 0
            || attn_res_block_size == 0
            || log_scale_floor == 0
            || !(2..=64).contains(&shortconv_l_cache)
            || i32::try_from(relative_extent).is_err()
            || i32::try_from(sliding_window).is_err()
            || num_kv_heads == 0
            || !num_heads.is_multiple_of(num_kv_heads)
        {
            return Err(md_err("inkling2: invalid dimensions, vocabulary, or layer pattern"));
        }

        let qk_clip = need_f32("attention.qk_clip")?;
        let relative_clip = need_f32("attention.relative_clip")?;
        let situ_beta = need_f32("activation.situ_beta")?;
        let situ_linear_beta = need_f32("activation.situ_linear_beta")?;
        let eps = need_f32("attention.layer_norm_rms_epsilon")?;
        for (nm, val) in [("layer_norm_rms_epsilon", eps), ("qk_clip", qk_clip), ("relative_clip", relative_clip), ("situ_beta", situ_beta), ("situ_linear_beta", situ_linear_beta)] {
            if !val.is_finite() || val <= 0.0 {
                return Err(md_err(format!("inkling2: {nm} ({val}) must be finite and positive")));
            }
        }
        let log_scale_alpha = need_f32("attention.log_scale_alpha")?;
        if !log_scale_alpha.is_finite() || log_scale_alpha < 0.0 {
            return Err(md_err(format!("inkling2: invalid logarithmic scale alpha ({log_scale_alpha})")));
        }
        let route_scale = self.f64_key(&k("expert_weights_scale"))?.unwrap_or(1.0) as f32;
        if !route_scale.is_finite() || route_scale <= 0.0 {
            return Err(md_err(format!("inkling2: expert_weights_scale ({route_scale}) must be finite and positive")));
        }
        let final_logit_softcapping = self.f64_key(&k("final_logit_softcapping"))?.unwrap_or(0.0) as f32;
        if !final_logit_softcapping.is_finite() || final_logit_softcapping < 0.0 {
            return Err(md_err(format!("inkling2: final_logit_softcapping ({final_logit_softcapping}) must be finite and non-negative")));
        }

        let n_channels = (2usize)
            .checked_mul(num_kv_heads * head_dim)
            .and_then(|a| a.checked_add(2 * hidden_size))
            .ok_or_else(|| md_err("inkling2: sconv channel overflow"))?;
        if n_channels
            .checked_mul(shortconv_l_cache - 1)
            .is_none_or(|st| u32::try_from(st).is_err())
        {
            return Err(md_err("inkling2: convolution state is too large"));
        }

        let loop_cfg = if arch == Arch::Inkling2Loop {
            let varying = match self.get(&k("loop.varying")) {
                None => false,
                Some(v) => v.as_bool().ok_or_else(|| md_err("loop.varying must be a bool"))?,
            };
            if varying {
                return Err(Error::Unsupported("inkling2_loop: variable-pass loop (loop.varying = true) is not supported".into()));
            }
            let core_start = need_usize("loop.start")?;
            let core_end = need_usize("loop.end")?;
            let num_passes = need_usize("loop.count")?;
            let gate_rank = need_usize("loop.gate_rank")?;
            if num_passes < 2
                || gate_rank == 0
                || core_start == 0
                || core_start >= core_end
                || core_end > layers
                || !core_start.is_multiple_of(attn_res_block_size)
                || !core_end.is_multiple_of(attn_res_block_size)
            {
                return Err(md_err(format!(
                    "inkling2_loop: invalid loop core [{core_start}, {core_end}) with block size {attn_res_block_size}, {num_passes} passes or gate rank {gate_rank} for {layers} layers"
                )));
            }
            let n_slot = layers + (num_passes - 1) * (core_end - core_start);
            if n_slot > LLAMA_MAX_LAYERS_SLOTS {
                return Err(Error::Unsupported(format!("inkling2_loop: {n_slot} cache slots exceed maximum {LLAMA_MAX_LAYERS_SLOTS}")));
            }
            Some(Inkling2LoopConfig { core_start, core_end, num_passes, gate_rank })
        } else {
            None
        };

        Ok(Inkling2Config {
            vocab_size_unpadded,
            is_swa,
            sliding_window,
            relative_length,
            relative_extent,
            qk_clip,
            relative_clip,
            log_scale_floor,
            log_scale_alpha,
            shortconv_l_cache,
            attn_res_block_size,
            situ_beta,
            situ_linear_beta,
            route_scale,
            final_logit_softcapping,
            loop_cfg,
        })
    }

    pub(super) fn load_inkling2_model(&self, mc: &ModelConfig, opts: GgufLoadOptions) -> Result<LlamaModel> {
        let c = &mc.config;
        let ic = mc.inkling2.as_ref().ok_or_else(|| Error::Internal("missing Inkling2Config".into()))?.clone();
        let moe_cfg = c.moe.as_ref().ok_or_else(|| md_err("inkling2 requires MoE expert parameters"))?;
        if mc.mtp_layers > 0 {
            return Err(Error::Unsupported("inkling2_loop: MTP blocks (nextn_predict_layers > 0) are not supported".into()));
        }

        let embd_info = self.need("token_embd.weight")?;
        let act = if opts.f32_residual { Dtype::F32 } else { embd_info.ty.dtype().unwrap_or(Dtype::F32) };
        let has_quant = self.tensors().iter().any(|t| t.ty.dtype().is_none());
        let mut seen = HashSet::with_capacity(self.tensors().len());
        let detach = |a: Array| -> Result<Array> {
            let mut root = a.clone();
            while let Some((crate::array::Prim::View, mut ins)) = root.pending() {
                let Some(src) = ins.pop() else { break };
                root = src;
            }
            if has_quant && root.storage().is_some() {
                a.try_copy()
            } else {
                Ok(a)
            }
        };

        let load_f32_raw = |seen: &mut HashSet<String>, name: &str, want: &[usize]| -> Result<Array> {
            let t = self.need(name)?;
            if t.ty.dtype().is_none() {
                return Err(Error::Unsupported(format!("GGUF tensor {name:?} is {}: expected float tensor", t.ty.name())));
            }
            seen.insert(name.to_string());
            let a = self.array(name)?.try_astype(Dtype::F32)?;
            if a.shape() != want {
                return Err(Error::Format(format!("GGUF tensor {name:?} has shape {:?}, expected {want:?}", a.shape())));
            }
            Ok(a)
        };
        let load_f32 = |seen: &mut HashSet<String>, name: &str, want: &[usize]| -> Result<Array> {
            detach(load_f32_raw(seen, name, want)?.try_contiguous()?)
        };
        let load_norm = |seen: &mut HashSet<String>, name: &str| -> Result<RmsNorm> {
            Ok(RmsNorm { weight: load_f32(seen, name, &[c.hidden_size])?, eps: c.rms_norm_eps, zc_raw: None })
        };
        let load_query = |seen: &mut HashSet<String>, name: &str, q_cnt: usize| -> Result<Array> {
            let t = self.need(name)?;
            if t.ty.dtype().is_none() {
                return Err(Error::Unsupported(format!("GGUF tensor {name:?} is {}: expected float query", t.ty.name())));
            }
            seen.insert(name.to_string());
            let a = self.array(name)?.try_astype(Dtype::F32)?;
            let ok = (q_cnt == 1 && (a.shape() == [c.hidden_size] || a.shape() == [1, c.hidden_size]))
                || a.shape() == [q_cnt, c.hidden_size];
            if !ok {
                return Err(Error::Format(format!("GGUF tensor {name:?} has shape {:?}, expected [{q_cnt}, {}]", a.shape(), c.hidden_size)));
            }
            detach(a.try_reshape(&[q_cnt, c.hidden_size])?.try_contiguous()?)
        };
        let load_lin = |seen: &mut HashSet<String>, name: &str, out_f: usize, in_f: usize, keep_f32: bool| -> Result<Linear> {
            let t = self.need(name)?;
            let shape = t.shape();
            if shape != [out_f, in_f] {
                return Err(Error::Format(format!("GGUF tensor {name:?} has shape {shape:?}, expected [{out_f}, {in_f}]")));
            }
            seen.insert(name.to_string());
            if t.ty.dtype().is_none() {
                let fmt = GgufFormat::from_ggml_type(t.ty.id()).ok_or_else(|| {
                    Error::Unsupported(format!("GGUF tensor {name:?} is {}: supported quantised types are {SUPPORTED_QUANT}", t.ty.name()))
                })?;
                let raw = self.tensor_slice(name, t.offset, t.offset + t.nbytes)?;
                return Ok(Linear::Gguf { w: GgufWeight::from_blocks(raw, fmt, &shape, self.device)?, bias: None });
            }
            let mut a = self.array(name)?;
            if keep_f32 {
                a = a.try_astype(Dtype::F32)?;
            } else if !opts.f32_residual {
                a = a.try_astype(act)?;
            }
            Ok(Linear::Dense { w: detach(a)?, bias: None })
        };
        let load_exps = |seen: &mut HashSet<String>, name: &str, e: usize, out_f: usize, in_f: usize| -> Result<Experts> {
            let t = self.need(name)?;
            let shape = t.shape();
            if shape != [e, out_f, in_f] {
                return Err(Error::Format(format!("GGUF tensor {name:?} has shape {shape:?}, expected [{e}, {out_f}, {in_f}]")));
            }
            seen.insert(name.to_string());
            if t.ty.dtype().is_none() {
                let fmt = GgufFormat::from_ggml_type(t.ty.id()).ok_or_else(|| {
                    Error::Unsupported(format!("GGUF tensor {name:?} is {}: supported quantised types are {SUPPORTED_QUANT}", t.ty.name()))
                })?;
                let raw = self.tensor_slice(name, t.offset, t.offset + t.nbytes)?;
                return Ok(Experts::Gguf { w: GgufWeight::from_blocks(raw, fmt, &shape, self.device)? });
            }
            let mut a = self.array(name)?;
            if !opts.f32_residual {
                a = a.try_astype(act)?;
            }
            Ok(Experts::Dense { w: detach(a)? })
        };
        let load_conv = |seen: &mut HashSet<String>, name: &str, ch: usize| -> Result<ShortConvWeight> {
            let mut sw = ShortConvWeight::from_weight(&load_f32_raw(seen, name, &[ch, ic.shortconv_l_cache])?)?;
            for tap in &mut sw.taps {
                *tap = detach(tap.clone())?;
            }
            sw.w_kc = detach(sw.w_kc)?;
            Ok(sw)
        };

        let embed_lin = load_lin(&mut seen, "token_embd.weight", c.vocab_size, c.hidden_size, false)?;
        let tok_norm = load_norm(&mut seen, "token_embd_norm.weight")?;
        let output_norm = load_norm(&mut seen, "output_norm.weight")?;
        let output_res_query = load_query(&mut seen, "output_res_query.weight", 1)?;
        let lm_head = if self.info("output.weight").is_some() {
            Some(load_lin(&mut seen, "output.weight", c.vocab_size, c.hidden_size, false)?)
        } else {
            None
        };

        let (d, h, hkv, hd) = (c.hidden_size, c.num_heads, c.num_kv_heads, c.head_dim);
        let (q_dim, kv_dim, rel_dim, k_conv) = (h * hd, hkv * hd, h * ic.relative_length, ic.shortconv_l_cache);
        let (n_exp, im) = (moe_cfg.num_experts, moe_cfg.moe_intermediate_size);

        let mut phys_layers = Vec::with_capacity(c.num_layers);
        for i in 0..c.num_layers {
            let p = |s: &str| format!("blk.{i}.{s}");
            let is_swa = ic.is_swa[i];
            let e_layer = if is_swa { ic.sliding_window } else { ic.relative_extent };

            let wq = load_lin(&mut seen, &p("attn_q.weight"), q_dim, d, false)?;
            let wk = load_lin(&mut seen, &p("attn_k.weight"), kv_dim, d, false)?;
            let wv = load_lin(&mut seen, &p("attn_v.weight"), kv_dim, d, false)?;
            let wo = load_lin(&mut seen, &p("attn_output.weight"), d, q_dim, false)?;
            let wgate = load_lin(&mut seen, &p("attn_gate.weight"), q_dim, d, false)?;
            let wrel = load_lin(&mut seen, &p("attn_rel.weight"), rel_dim, d, false)?;
            let wsink = load_lin(&mut seen, &p("attn_sink_proj.weight"), h, d, false)?;

            let q_clip = load_f32(&mut seen, &p("attn_q_clip.weight"), &[h, hd])?;
            let rel_clip = load_f32(&mut seen, &p("attn_rel_clip.weight"), &[h, ic.relative_length])?;
            let rel_bias = load_f32_raw(&mut seen, &p("attn_rel_bias.weight"), &[e_layer, ic.relative_length])?;
            let zero_row = Array::scalar(0.0, self.device)?.try_broadcast_to(&[1, ic.relative_length])?;
            let rel_bias_padded = Array::try_concatenate(&[&rel_bias, &zero_row], 0)?.try_contiguous()?;

            let k_conv_w = load_conv(&mut seen, &p("attn_k_conv.weight"), kv_dim)?;
            let v_conv_w = load_conv(&mut seen, &p("attn_v_conv.weight"), kv_dim)?;
            let ap_conv_w = load_conv(&mut seen, &p("attn_post_conv.weight"), d)?;
            let fp_conv_w = load_conv(&mut seen, &p("ffn_post_conv.weight"), d)?;

            let kind = if is_swa {
                Inkling2AttnKind::Swa { norm: load_norm(&mut seen, &p("attn_norm.weight"))? }
            } else {
                Inkling2AttnKind::Global {
                    q_norm: load_norm(&mut seen, &p("attn_q_inp_norm.weight"))?,
                    k_norm: load_norm(&mut seen, &p("attn_k_inp_norm.weight"))?,
                    v_norm: load_norm(&mut seen, &p("attn_v_inp_norm.weight"))?,
                    k_conv_proj: load_lin(&mut seen, &p("attn_k_conv_proj.weight"), k_conv * hkv, d, false)?,
                    v_conv_proj: load_lin(&mut seen, &p("attn_v_conv_proj.weight"), k_conv * hkv, d, false)?,
                }
            };

            let attn_res_query = if i > 0 {
                Some(load_query(&mut seen, &p("attn_res_query.weight"), if is_swa { 1 } else { 3 })?)
            } else {
                None
            };
            let ffn_res_query = load_query(&mut seen, &p("ffn_res_query.weight"), 1)?;
            let ffn_norm = load_norm(&mut seen, &p("ffn_norm.weight"))?;
            let router = load_lin(&mut seen, &p("ffn_gate_inp.weight"), n_exp, d, true)?;
            let exp_probs_b = if self.info(&p("exp_probs_b.bias")).is_some() {
                Some(load_f32(&mut seen, &p("exp_probs_b.bias"), &[n_exp])?)
            } else {
                None
            };
            let gate_up = load_exps(&mut seen, &p("ffn_gate_up_exps.weight"), n_exp, 2 * im, d)?;
            let down = load_exps(&mut seen, &p("ffn_down_exps.weight"), n_exp, d, im)?;

            phys_layers.push(Inkling2Layer {
                kind,
                q_rel_sink_gate: Projections::new(vec![wq, wrel, wsink, wgate])?,
                k_proj: wk,
                v_proj: wv,
                o_proj: wo,
                q_clip,
                rel_clip,
                rel_bias_padded,
                k_conv: k_conv_w,
                v_conv: v_conv_w,
                attn_post_conv: ap_conv_w,
                ffn_post_conv: fp_conv_w,
                attn_res_query,
                ffn_res_query,
                ffn_norm,
                moe: Inkling2Moe {
                    router,
                    exp_probs_b,
                    gate_up,
                    down,
                    top_k: moe_cfg.num_experts_per_tok,
                    intermediate_size: im,
                    situ_beta: ic.situ_beta,
                    situ_linear_beta: ic.situ_linear_beta,
                    route_scale: ic.route_scale,
                },
            });
        }

        let mut loop_layers = Vec::new();
        if let Some(lp) = &ic.loop_cfg {
            loop_layers.reserve(lp.core_end - lp.core_start);
            let names = ["q", "k", "v", "ffn"];
            for ip in lp.core_start..lp.core_end {
                let p = |s: &str| format!("blk.{ip}.{s}");
                let msg_query = load_query(&mut seen, &p("loop_msg_query.weight"), 4)?;
                let mut ctrls_vec = Vec::with_capacity(4);
                for nm in names {
                    let down = load_lin(&mut seen, &p(&format!("loop_{nm}_ctrl_down.weight")), lp.gate_rank, 2 * d, false)?;
                    let gain = load_lin(&mut seen, &p(&format!("loop_{nm}_ctrl_gain.weight")), d, lp.gate_rank, false)?;
                    let forget = load_lin(&mut seen, &p(&format!("loop_{nm}_ctrl_forget.weight")), d, lp.gate_rank, false)?;
                    ctrls_vec.push(Inkling2Controller { down, gain_forget: Projections::new(vec![gain, forget])? });
                }
                let [cq, ck, cv, cf] = ctrls_vec.try_into().map_err(|_| Error::Internal("4 loop controllers".into()))?;
                loop_layers.push(Inkling2LoopLayer { msg_query, ctrls: [cq, ck, cv, cf] });
            }
        }

        // Fail closed on any unaccounted tensor (e.g. NVFP4 `.scale`, vision, or unknown variant).
        for t in self.tensors() {
            if !seen.contains(&t.name) {
                return Err(Error::Unsupported(format!(
                    "GGUF tensor {:?} ({}) is not supported by the Inkling 2 decoder loader",
                    t.name,
                    t.ty.name()
                )));
            }
        }

        let unit_d = Array::from_slice(&vec![1.0f32; d], &[d], self.device)?;
        let unit_hd = Array::from_slice(&vec![1.0f32; hd], &[hd], self.device)?;

        let model = LlamaModel {
            config: c.clone(),
            embed: Embedding(embed_lin, opts.f32_residual),
            layers: Vec::new(),
            norm: output_norm,
            lm_head,
            device: self.device,
            adapter: None,
            attn_impl: crate::AttnImpl::Exact,
            matmul_impl: crate::MatmulImpl::Exact,
            exec_mode: crate::ExecMode::Exact,
            steer: None,
            decoder_prefix: String::from("model.language_model."),
            lm_head_prefix: String::from("language_model.lm_head"),
            qwen4: None,
            llama4: None,
            inkling2: Some(Box::new(Inkling2Extra {
                config: ic,
                tok_norm,
                unit_d,
                unit_hd,
                output_res_query,
                layers: phys_layers,
                loop_layers,
            })),
            muse: None,
            gemma4: None,
            deepseek2: None,
            glm5: None,
            f32_residual: opts.f32_residual,
        };
        let mut held = crate::lora::base_arrays(&model);
        if let Some(ik) = &model.inkling2 {
            held.push(ik.unit_d.clone());
            held.push(ik.unit_hd.clone());
        }
        let refs: Vec<&Array> = held.iter().collect();
        crate::eval(&refs)?;
        Ok(model)
    }
}
