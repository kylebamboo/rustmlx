//! gpt-oss (`general.architecture = "gpt-oss"`) GGUF loader: the GGUF reference's
//! `LLM_ARCH_OPENAI_MOE` tensors (`attn_{q,k,v,output}` with biases, `attn_sinks`,
//! `post_attention_norm`, a biased router and biased `ffn_{gate,up,down}_exps`).

use super::config::{GgufLoadOptions, ModelConfig, md_err};
use super::{Gguf, SUPPORTED_QUANT};
use crate::gpt_oss::{GptOssConfig, GptOssExtra, GptOssLayerExtra};
use crate::moe::{Experts, SparseMoe, V3RoutingConfig};
use crate::nn::{Attention, Block, Embedding, FeedForward, Linear, LlamaModel, Mixer, Projections, RmsNorm};
use crate::{Array, Dtype, Error, GgufFormat, Result};

/// Loads a float tensor of a given shape in a dtype (detached from the mapped file).
type FloatLoader<'a> = &'a mut dyn FnMut(&str, &[usize], Dtype) -> Result<Array>;

const LAYER_TENSORS: [&str; 20] = [
    "attn_norm.weight",
    "attn_q.weight",
    "attn_q.bias",
    "attn_k.weight",
    "attn_k.bias",
    "attn_v.weight",
    "attn_v.bias",
    "attn_output.weight",
    "attn_output.bias",
    "attn_sinks.weight",
    "post_attention_norm.weight",
    "ffn_gate_inp.weight",
    "ffn_gate_inp.bias",
    "ffn_gate_exps.weight",
    "ffn_gate_exps.bias",
    "ffn_up_exps.weight",
    "ffn_up_exps.bias",
    "ffn_down_exps.weight",
    "ffn_down_exps.bias",
    "rope_freqs.weight",
];

fn is_known_tensor(name: &str, layers: usize) -> bool {
    if matches!(name, "token_embd.weight" | "output_norm.weight" | "output.weight") {
        return true;
    }
    let Some((l, rest)) = name.strip_prefix("blk.").and_then(|r| r.split_once('.')) else {
        return false;
    };
    l.parse::<usize>().is_ok_and(|i| i < layers && l == i.to_string()) && rest != "rope_freqs.weight" && LAYER_TENSORS.contains(&rest)
}

impl Gguf {
    /// gpt-oss hyper-parameters: sliding window (required) on the layers of the GGUF reference's
    /// `set_swa_pattern(period)` (default period 2: even layers), experts from the MoE config.
    pub(super) fn gpt_oss_config(&self, name: &str, num_layers: usize, moe: Option<&crate::moe::MoeConfig>) -> Result<GptOssConfig> {
        let k = |s: &str| format!("{name}.{s}");
        let sliding_window = self
            .usize_key(&k("attention.sliding_window"))?
            .filter(|&w| w > 0)
            .ok_or_else(|| md_err(format!("missing or zero {}", k("attention.sliding_window"))))?;
        // `attention.sliding_window_pattern` (default 2): layer i is SWA iff i % p < p - 1, all for p = 0
        let is_swa = match self.usize_key(&k("attention.sliding_window_pattern"))?.unwrap_or(2) {
            0 => vec![true; num_layers],
            p => reference::muse::swa_pattern_from_period(num_layers, p),
        };
        let m = moe.ok_or_else(|| md_err(format!("gpt-oss needs {}", k("expert_count"))))?;
        if m.shared_intermediate_size.is_some() || m.norm_topk_prob || !m.mlp_only_layers.is_empty() || m.decoder_sparse_step != 1 {
            return Err(Error::Unsupported("gpt-oss: shared experts, normalised top-k or dense layers".into()));
        }
        Ok(GptOssConfig {
            sliding_window,
            is_swa,
            num_experts: m.num_experts,
            num_experts_per_tok: m.num_experts_per_tok,
            expert_intermediate_size: m.moe_intermediate_size,
        })
    }

    pub(super) fn load_gpt_oss_model(&self, mc: &ModelConfig, opts: GgufLoadOptions) -> Result<LlamaModel> {
        let go = mc.gpt_oss.as_ref().ok_or_else(|| Error::Internal("missing GptOssConfig".into()))?.clone();
        let c = mc.config.clone();
        for t in self.tensors() {
            if !is_known_tensor(&t.name, c.num_layers) {
                return Err(Error::Unsupported(format!("GGUF tensor {:?} has no counterpart in gpt-oss", t.name)));
            }
        }
        let act = if opts.f32_residual { Dtype::F32 } else { self.need("token_embd.weight")?.ty.dtype().unwrap_or(Dtype::F32) };
        let quant = |name: &str| -> Result<Option<GgufFormat>> {
            let t = self.need(name)?;
            if t.ty.dtype().is_some() {
                return Ok(None);
            }
            GgufFormat::from_ggml_type(t.ty.id()).map(Some).ok_or_else(|| {
                Error::Unsupported(format!("GGUF tensor {name:?} is {}: supported quantised types are {SUPPORTED_QUANT}", t.ty.name()))
            })
        };
        // float tensors are copied (detached from the mapped file) and evaluated together below
        let mut owned: Vec<Array> = Vec::new();
        let mut float = |name: &str, shape: &[usize], dt: Dtype| -> Result<Array> {
            let t = self.need(name)?;
            if t.shape() != shape || t.ty.dtype().is_none() {
                return Err(Error::Format(format!("{name}: expected float {shape:?}, got {:?} {}", t.shape(), t.ty.name())));
            }
            let a = self.array(name)?.try_astype(dt)?.try_copy()?;
            owned.push(a.clone());
            Ok(a)
        };
        let linear = |name: &str, out_dim: usize, in_dim: usize, bias: Option<&str>, float: FloatLoader<'_>| -> Result<Linear> {
            let bias = bias.map(|b| float(b, &[out_dim], act)).transpose()?;
            match quant(name)? {
                Some(fmt) => {
                    let t = self.need(name)?;
                    if t.shape() != [out_dim, in_dim] {
                        return Err(Error::Format(format!("{name}: expected [{out_dim}, {in_dim}], got {:?}", t.shape())));
                    }
                    Ok(Linear::Gguf { w: self.gguf_weight(name, fmt, &[out_dim, in_dim])?, bias })
                }
                None => Ok(Linear::Dense { w: float(name, &[out_dim, in_dim], act)?, bias }),
            }
        };
        let experts = |name: &str, shape: [usize; 3], float: FloatLoader<'_>| -> Result<Experts> {
            match quant(name)? {
                Some(fmt) => {
                    let t = self.need(name)?;
                    if t.shape() != shape {
                        return Err(Error::Format(format!("{name}: expected {shape:?}, got {:?}", t.shape())));
                    }
                    Ok(Experts::Gguf { w: self.gguf_weight(name, fmt, &shape)? })
                }
                None => Ok(Experts::Dense { w: float(name, &shape, act)? }),
            }
        };
        let (d, h, hkv, hd) = (c.hidden_size, c.num_heads, c.num_kv_heads, c.head_dim);
        let (e, f) = (go.num_experts, go.expert_intermediate_size);
        let norm = |w: Array| RmsNorm { weight: w, eps: c.rms_norm_eps, zc_raw: None };
        let norm_dt = if opts.f32_residual { Dtype::F32 } else { act };

        let embed = linear("token_embd.weight", c.vocab_size, d, None, &mut float)?;
        let output_norm = norm(float("output_norm.weight", &[d], norm_dt)?);
        let lm_head = if self.info("output.weight").is_some() { Some(linear("output.weight", c.vocab_size, d, None, &mut float)?) } else { None };
        let mut blocks = Vec::with_capacity(c.num_layers);
        let mut extra = Vec::with_capacity(c.num_layers);
        for i in 0..c.num_layers {
            let p = |s: &str| format!("blk.{i}.{s}");
            let input_norm = norm(float(&p("attn_norm.weight"), &[d], norm_dt)?);
            let q = linear(&p("attn_q.weight"), h * hd, d, Some(&p("attn_q.bias")), &mut float)?;
            let kk = linear(&p("attn_k.weight"), hkv * hd, d, Some(&p("attn_k.bias")), &mut float)?;
            let v = linear(&p("attn_v.weight"), hkv * hd, d, Some(&p("attn_v.bias")), &mut float)?;
            let o = linear(&p("attn_output.weight"), d, h * hd, Some(&p("attn_output.bias")), &mut float)?;
            let sinks = float(&p("attn_sinks.weight"), &[h], Dtype::F32)?;
            let post_attn_norm = norm(float(&p("post_attention_norm.weight"), &[d], norm_dt)?);
            let router = linear(&p("ffn_gate_inp.weight"), e, d, Some(&p("ffn_gate_inp.bias")), &mut float)?;
            let gate = experts(&p("ffn_gate_exps.weight"), [e, f, d], &mut float)?;
            let up = experts(&p("ffn_up_exps.weight"), [e, f, d], &mut float)?;
            let down = experts(&p("ffn_down_exps.weight"), [e, d, f], &mut float)?;
            let gate_bias = float(&p("ffn_gate_exps.bias"), &[e, f], act)?;
            let up_bias = float(&p("ffn_up_exps.bias"), &[e, f], act)?;
            let down_bias = float(&p("ffn_down_exps.bias"), &[e, d], act)?;
            blocks.push(Block {
                input_norm,
                mixer: Mixer::Attention(Attention { qkv: Projections::new(vec![q, kk, v])?, o, q_norm: None, k_norm: None, output_gate: false }),
                post_attn_norm,
                mlp: FeedForward::Moe(Box::new(SparseMoe {
                    router,
                    gate,
                    up,
                    down,
                    top_k: go.num_experts_per_tok,
                    norm_topk_prob: false,
                    sigmoid_pre_input: false,
                    v3_routing: V3RoutingConfig::default(),
                    exp_probs_b: None,
                    shared: None,
                })),
            });
            extra.push(GptOssLayerExtra { sinks, gate_bias, up_bias, down_bias });
        }
        if !owned.is_empty() {
            let refs: Vec<&Array> = owned.iter().collect();
            crate::eval(&refs)?;
        }
        Ok(LlamaModel {
            config: c,
            embed: Embedding(embed, opts.f32_residual),
            layers: blocks,
            norm: output_norm,
            lm_head,
            device: self.device,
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
            glm5: None,
            gpt_oss: Some(Box::new(GptOssExtra { config: go, layers: extra })),
            nanbeige: None,
            nemotron_h: None,
            f32_residual: opts.f32_residual,
            media: None,
        })
    }
}
