//! LFM2 (`lfm2` / `lfm2moe`) GGUF loader: gated short-convolution and attention layers, each followed by
//! a SwiGLU MLP or a sparse MoE, as the GGUF reference's converter writes them (`blk.N.shortconv.*`,
//! `attn_*`, `attn_q_norm` / `attn_k_norm`, `ffn_*`, `ffn_*_exps`, `exp_probs_b`; the final norm is
//! `token_embd_norm`). A layer's operator is the short conv iff its `head_count_kv` is 0; layers before
//! `leading_dense_block_count` (all of them on `lfm2`) have the dense MLP. Each layer becomes two
//! blocks on the Nemotron-H machinery ([`crate::lfm2`]).

use super::config::{Arch, GgufLoadOptions, ModelConfig, RopeScaling, md_err};
use super::nemotron_h::TensorReader;
use super::Gguf;
use crate::lfm2::{Lfm2Config, ShortConv};
use crate::moe::{SparseMoe, V3RoutingConfig};
use crate::nemotron_h::{NemotronHConfig, NemotronHExtra, NhBlock, NhKind, NhMixer};
use crate::nn::{Attention, Config, Embedding, FeedForward, LlamaModel, Mlp, Projections, RmsNorm};
use crate::{Array, Error, Result};

/// `expert_gating_func` value for sigmoid routing (the only one LFM2-MoE uses).
const GATING_SIGMOID: usize = 2;

const LAYER_TENSORS: [&str; 19] = [
    "attn_norm.weight",
    "ffn_norm.weight",
    "shortconv.conv.weight",
    "shortconv.in_proj.weight",
    "shortconv.out_proj.weight",
    "attn_q.weight",
    "attn_k.weight",
    "attn_v.weight",
    "attn_output.weight",
    "attn_q_norm.weight",
    "attn_k_norm.weight",
    "ffn_gate.weight",
    "ffn_up.weight",
    "ffn_down.weight",
    "ffn_gate_inp.weight",
    "exp_probs_b.bias",
    "ffn_gate_exps.weight",
    "ffn_up_exps.weight",
    "ffn_down_exps.weight",
];

/// A tensor this loader reads.
fn is_known_tensor(name: &str, layers: usize) -> bool {
    if matches!(name, "token_embd.weight" | "token_embd_norm.weight" | "output.weight") {
        return true;
    }
    let Some((l, rest)) = name.strip_prefix("blk.").and_then(|r| r.split_once('.')) else { return false };
    l.parse::<usize>().is_ok_and(|i| l == i.to_string() && i < layers && LAYER_TENSORS.contains(&rest))
}

impl Gguf {
    /// The hyper-parameters of an LFM2 file. `Config::num_layers` counts blocks (two per layer).
    pub(super) fn lfm2_config(&self, arch: Arch, name: &str) -> Result<ModelConfig> {
        let k = |s: &str| format!("{name}.{s}");
        let need = |s: &str| self.usize_key(&k(s))?.ok_or_else(|| md_err(format!("missing {}", k(s))));
        let layers = need("block_count")?;
        let hidden_size = need("embedding_length")?;
        if layers == 0 || self.get(&k("attention.sliding_window")).is_some() || self.get(&k("decision_block_count")).is_some() {
            return Err(Error::Unsupported(format!("{name}: sliding-window attention and decision heads are not supported")));
        }
        let per = |s: &str| self.per_layer(&k(s), layers)?.ok_or_else(|| md_err(format!("missing {}", k(s))));
        let (heads, kv) = (per("attention.head_count")?, per("attention.head_count_kv")?);
        let first = (0..layers).find(|&i| kv[i] > 0).ok_or_else(|| Error::Unsupported(format!("{name}: no attention layer")))?;
        let (h0, a0) = (heads[first], kv[first]);
        if let Some(i) = (0..layers).find(|&i| kv[i] > 0 && (heads[i] != h0 || kv[i] != a0)) {
            return Err(Error::Unsupported(format!("{name}: layer {i} has {} heads / {} KV heads, others {h0} / {a0}", heads[i], kv[i])));
        }
        let head_dim = self.usize_key(&k("attention.key_length"))?.unwrap_or(hidden_size / h0.max(1));
        if head_dim == 0 || head_dim % 2 != 0 || self.usize_key(&k("rope.dimension_count"))?.is_some_and(|d| d != head_dim) || self.usize_key(&k("attention.value_length"))?.is_some_and(|v| v != head_dim) {
            return Err(Error::Unsupported(format!("{name}: need an even head size with full-head RoPE and value size = key size")));
        }
        let ff = need("feed_forward_length")?;
        let experts = self.usize_key(&k("expert_count"))?.unwrap_or(0);
        if (arch == Arch::Lfm2Moe) != (experts > 0) {
            return Err(md_err(format!("{name}: expert_count {experts} does not match the architecture")));
        }
        let (top_k, fe, dense_lead) = if experts > 0 {
            let top_k = need("expert_used_count")?;
            if top_k == 0 || top_k > experts {
                return Err(md_err(format!("expert_used_count {top_k} for {experts} experts")));
            }
            if self.usize_key(&k("expert_gating_func"))? != Some(GATING_SIGMOID) {
                return Err(Error::Unsupported(format!("{name}: only sigmoid expert gating is supported")));
            }
            (top_k, need("expert_feed_forward_length")?, self.usize_key(&k("leading_dense_block_count"))?.unwrap_or(0).min(layers))
        } else {
            (0, 0, layers)
        };
        let mut kinds = Vec::with_capacity(2 * layers);
        let mut ffs = Vec::with_capacity(2 * layers);
        for (i, &heads_kv) in kv.iter().enumerate() {
            kinds.push(if heads_kv == 0 { NhKind::Conv } else { NhKind::Attention });
            kinds.push(NhKind::Ffn);
            ffs.extend([0, if i < dense_lead { ff } else { fe }]);
        }
        let eps = self.f64_key(&k("attention.layer_norm_rms_epsilon"))?.ok_or_else(|| md_err(format!("missing {}", k("attention.layer_norm_rms_epsilon"))))? as f32;
        let conv_kernel = need("shortconv.l_cache")?;
        if conv_kernel < 2 {
            return Err(md_err(format!("{} must be at least 2", k("shortconv.l_cache"))));
        }
        let rope_scaling = RopeScaling {
            kind: self.get(&k("rope.scaling.type")).map(|v| v.as_str().map(str::to_string).ok_or_else(|| md_err("rope.scaling.type must be a string"))).transpose()?,
            factor: self.f64_key(&k("rope.scaling.factor"))?,
            scale_linear: self.f64_key(&k("rope.scale_linear"))?,
            freq_factors: self.info("rope_freqs.weight").is_some() || (0..layers).any(|i| self.info(&format!("blk.{i}.rope_freqs.weight")).is_some()),
            ..RopeScaling::default()
        };
        if !rope_scaling.is_identity() {
            return Err(Error::Unsupported(format!("{name}: RoPE scaling {rope_scaling:?} (plain RoPE only)")));
        }
        let rope_theta = self.f64_key(&k("rope.freq_base"))?.unwrap_or(10000.0);
        let vocab_size = match self.usize_key(&k("vocab_size"))? {
            Some(v) => v,
            None => self.info("token_embd.weight").and_then(|t| t.dims.get(1).copied()).ok_or_else(|| md_err("cannot tell the vocabulary size"))?,
        };
        let config = Config {
            hidden_size,
            num_layers: 2 * layers,
            num_heads: h0,
            num_kv_heads: a0,
            head_dim,
            intermediate_size: ff,
            vocab_size,
            rms_norm_eps: eps,
            rope_theta,
            rope_scaling: crate::rope::Scaling::None,
            tie_word_embeddings: Some(self.info("output.weight").is_none()),
            quantization: None,
            moe: None,
            hybrid: None,
            language_model_prefix: false,
            layer_attn: None,
            attn_temp_scale: None,
            sliding_window: None,
        };
        let routed_scale = self.f64_key(&k("expert_weights_scale"))?.filter(|&x| x != 0.0).map_or(1.0, |x| x as f32);
        let nh = NemotronHConfig { mamba: None, lfm2: Some(Lfm2Config { conv_kernel }), kinds, ff: ffs, num_experts: experts, num_experts_per_tok: top_k, norm_topk_prob: true, routed_scale };
        Ok(ModelConfig {
            arch,
            config,
            context_length: self.usize_key(&k("context_length"))?.map(|x| x as u64),
            rope_scaling: RopeScaling::default(),
            mtp_layers: 0,
            qwen4: None,
            llama4: None,
            inkling2: None,
            muse: None,
            gemma4: None,
            deepseek2: None,
            glm5: None,
            gpt_oss: None,
            nemotron_h: Some(nh),
            nanbeige: None,
        })
    }

    pub(super) fn load_lfm2_model(&self, mc: &ModelConfig, opts: GgufLoadOptions) -> Result<LlamaModel> {
        let nh = mc.nemotron_h.as_ref().ok_or_else(|| Error::Internal("missing NemotronHConfig".into()))?.clone();
        let lf = nh.lfm2.clone().ok_or_else(|| Error::Internal("missing Lfm2Config".into()))?;
        let c = mc.config.clone();
        let (d, layers) = (c.hidden_size, c.num_layers / 2);
        for t in self.tensors() {
            if !is_known_tensor(&t.name, layers) {
                return Err(Error::Unsupported(format!("GGUF tensor {:?} has no counterpart in {}", t.name, mc.arch.name())));
            }
        }
        let rd = TensorReader::new(self);
        let norm = |w: Array| RmsNorm { weight: w, eps: c.rms_norm_eps, zc_raw: None };
        let embed = rd.linear("token_embd.weight", c.vocab_size, d)?;
        let output_norm = norm(rd.float("token_embd_norm.weight", &[d])?);
        let lm_head = if self.info("output.weight").is_some() { Some(rd.linear("output.weight", c.vocab_size, d)?) } else { None };
        let (h, hkv, hd) = (c.num_heads, c.num_kv_heads, c.head_dim);
        let mut blocks = Vec::with_capacity(2 * layers);
        for i in 0..layers {
            let p = |s: &str| format!("blk.{i}.{s}");
            let op = match nh.kinds[2 * i] {
                NhKind::Conv => NhMixer::Conv(Box::new(ShortConv::new(
                    rd.linear(&p("shortconv.in_proj.weight"), 3 * d, d)?,
                    rd.linear(&p("shortconv.out_proj.weight"), d, d)?,
                    &rd.float(&p("shortconv.conv.weight"), &[d, lf.conv_kernel])?,
                )?)),
                _ => {
                    let (q, kk, v) = (rd.linear(&p("attn_q.weight"), h * hd, d)?, rd.linear(&p("attn_k.weight"), hkv * hd, d)?, rd.linear(&p("attn_v.weight"), hkv * hd, d)?);
                    NhMixer::Attention(Attention {
                        qkv: Projections::new(vec![q, kk, v])?,
                        o: rd.linear(&p("attn_output.weight"), d, h * hd)?,
                        q_norm: Some(norm(rd.float(&p("attn_q_norm.weight"), &[hd])?)),
                        k_norm: Some(norm(rd.float(&p("attn_k_norm.weight"), &[hd])?)),
                        output_gate: false,
                    })
                }
            };
            blocks.push(NhBlock { norm: norm(rd.float(&p("attn_norm.weight"), &[d])?), mixer: op });
            let f = nh.ff[2 * i + 1];
            let ffn = if self.info(&p("ffn_gate_exps.weight")).is_some() {
                let e = nh.num_experts;
                let router = rd.linear(&p("ffn_gate_inp.weight"), e, d)?;
                let bias = rd.float(&p("exp_probs_b.bias"), &[e])?;
                FeedForward::Moe(Box::new(SparseMoe {
                    router,
                    gate: rd.experts(&p("ffn_gate_exps.weight"), [e, f, d])?,
                    up: rd.experts(&p("ffn_up_exps.weight"), [e, f, d])?,
                    down: rd.experts(&p("ffn_down_exps.weight"), [e, d, f])?,
                    top_k: nh.num_experts_per_tok,
                    norm_topk_prob: nh.norm_topk_prob,
                    sigmoid_pre_input: false,
                    v3_routing: V3RoutingConfig { sigmoid_routing: true, routed_scaling_factor: nh.routed_scale, n_group: 1, topk_group: 1 },
                    exp_probs_b: Some(bias),
                    shared: None,
                }))
            } else {
                let (g, u) = (rd.linear(&p("ffn_gate.weight"), f, d)?, rd.linear(&p("ffn_up.weight"), f, d)?);
                FeedForward::Dense(Mlp { gate_up: Projections::new(vec![g, u])?, down: rd.linear(&p("ffn_down.weight"), d, f)? })
            };
            blocks.push(NhBlock { norm: norm(rd.float(&p("ffn_norm.weight"), &[d])?), mixer: NhMixer::Ffn(ffn) });
        }
        rd.finish()?;
        Ok(LlamaModel {
            config: c,
            embed: Embedding(embed, true),
            layers: Vec::new(),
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
            gpt_oss: None,
            nanbeige: None,
            nemotron_h: Some(Box::new(NemotronHExtra { config: nh, layers: blocks })),
            f32_residual: opts.f32_residual,
            media: None,
        })
    }
}
