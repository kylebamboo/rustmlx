//! Nemotron-H (`nemotron_h` / `nemotron_h_moe`) GGUF loader: hybrid Mamba2 / attention / MLP / MoE
//! blocks as the GGUF reference's converter writes them (`blk.N.ssm_*`, `attn_*`, `ffn_*`,
//! `ffn_*_exps`, `exp_probs_b`). A block's kind follows the reference's rule: recurrent iff the
//! per-layer `head_count_kv` and `feed_forward_length` are both 0, attention iff only
//! `feed_forward_length` is 0, else a feed-forward block (an MoE one when `expert_count > 0`).

use super::config::{Arch, GgufLoadOptions, ModelConfig, RopeScaling, md_err};
use super::{Gguf, SUPPORTED_QUANT};
use crate::mamba2::{Mamba2Config, Mamba2Layer};
use crate::moe::Experts;
use crate::nemotron_h::{NemotronHConfig, NemotronHExtra, NhBlock, NhKind, NhMixer, NhMoe};
use crate::nn::{Attention, Config, Embedding, Linear, LlamaModel, Projections, RmsNorm};
use crate::{Array, Dtype, Error, GgufFormat, Result};

const LAYER_TENSORS: [&str; 30] = [
    "attn_norm.weight",
    "ssm_in.weight",
    "ssm_conv1d.weight",
    "ssm_conv1d.bias",
    "ssm_dt.bias",
    "ssm_a",
    "ssm_d",
    "ssm_norm.weight",
    "ssm_out.weight",
    "attn_q.weight",
    "attn_q.bias",
    "attn_k.weight",
    "attn_k.bias",
    "attn_v.weight",
    "attn_v.bias",
    "attn_output.weight",
    "attn_output.bias",
    "ffn_up.weight",
    "ffn_up.bias",
    "ffn_down.weight",
    "ffn_down.bias",
    "ffn_gate_inp.weight",
    "exp_probs_b.bias",
    "ffn_up_exps.weight",
    "ffn_down_exps.weight",
    "ffn_up_shexp.weight",
    "ffn_down_shexp.weight",
    "ffn_latent_down.weight",
    "ffn_latent_up.weight",
    "rope_freqs.weight",
];

/// A tensor this loader reads (the `mtp` blocks past `layers` are the MTP head: accepted, not loaded).
fn is_known_tensor(name: &str, layers: usize, mtp: usize) -> bool {
    if matches!(name, "token_embd.weight" | "output_norm.weight" | "output.weight") {
        return true;
    }
    let Some((l, rest)) = name.strip_prefix("blk.").and_then(|r| r.split_once('.')) else { return false };
    l.parse::<usize>().is_ok_and(|i| l == i.to_string() && (i < layers && LAYER_TENSORS.contains(&rest) || (layers..layers + mtp).contains(&i)))
}

/// Reads the float and block-quantised tensors a hybrid loader needs, checking shapes. Float tensors are copied (detached
/// from the mapped file), widened to f32 when small, and evaluated together by [`TensorReader::finish`].
pub(super) struct TensorReader<'a> {
    g: &'a Gguf,
    owned: std::cell::RefCell<Vec<Array>>,
}

impl<'a> TensorReader<'a> {
    pub(super) fn new(g: &'a Gguf) -> Self {
        TensorReader { g, owned: std::cell::RefCell::new(Vec::new()) }
    }

    /// The block format of a quantised tensor, `None` for a float one.
    fn quant(&self, name: &str) -> Result<Option<GgufFormat>> {
        let t = self.g.need(name)?;
        if t.ty.dtype().is_some() {
            return Ok(None);
        }
        GgufFormat::from_ggml_type(t.ty.id()).map(Some).ok_or_else(|| Error::Unsupported(format!("GGUF tensor {name:?} is {}: supported quantised types are {SUPPORTED_QUANT}", t.ty.name())))
    }

    fn check_float(&self, name: &str, shape: &[usize]) -> Result<()> {
        let t = self.g.need(name)?;
        if t.shape() != shape || t.ty.dtype().is_none() {
            return Err(Error::Format(format!("{name}: expected float {shape:?}, got {:?} {}", t.shape(), t.ty.name())));
        }
        Ok(())
    }

    /// A small float tensor as f32 (a copy).
    pub(super) fn float(&self, name: &str, shape: &[usize]) -> Result<Array> {
        self.check_float(name, shape)?;
        let a = self.g.array(name)?.try_astype(Dtype::F32)?.try_copy()?;
        self.owned.borrow_mut().push(a.clone());
        Ok(a)
    }

    /// A large dense matrix keeps the file's dtype (the matmul widens the activations, not the weights).
    pub(super) fn native(&self, name: &str, shape: &[usize]) -> Result<Array> {
        self.check_float(name, shape)?;
        let a = self.g.array(name)?.try_copy()?;
        self.owned.borrow_mut().push(a.clone());
        Ok(a)
    }

    /// A projection `[out_dim, in_dim]` with its optional `.bias`.
    pub(super) fn linear(&self, name: &str, out_dim: usize, in_dim: usize) -> Result<Linear> {
        let bias = name.strip_suffix(".weight").map(|b| format!("{b}.bias")).filter(|b| self.g.info(b).is_some()).map(|b| self.float(&b, &[out_dim])).transpose()?;
        match self.quant(name)? {
            Some(fmt) => {
                let t = self.g.need(name)?;
                if t.shape() != [out_dim, in_dim] {
                    return Err(Error::Format(format!("{name}: expected [{out_dim}, {in_dim}], got {:?}", t.shape())));
                }
                Ok(Linear::Gguf { w: self.g.gguf_weight(name, fmt, &[out_dim, in_dim])?, bias })
            }
            None => Ok(Linear::Dense { w: self.native(name, &[out_dim, in_dim])?, bias }),
        }
    }

    /// Packed experts `[E, N, K]`.
    pub(super) fn experts(&self, name: &str, shape: [usize; 3]) -> Result<Experts> {
        match self.quant(name)? {
            Some(fmt) => {
                let t = self.g.need(name)?;
                if t.shape() != shape {
                    return Err(Error::Format(format!("{name}: expected {shape:?}, got {:?}", t.shape())));
                }
                Ok(Experts::Gguf { w: self.g.gguf_weight(name, fmt, &shape)? })
            }
            None => Ok(Experts::Dense { w: self.native(name, &shape)? }),
        }
    }

    /// Evaluate every float tensor read.
    pub(super) fn finish(&self) -> Result<()> {
        let owned = self.owned.borrow();
        crate::eval(&owned.iter().collect::<Vec<_>>())
    }
}

impl Gguf {
    /// Per-layer integers: a scalar repeated, or an array of `layers` entries.
    pub(super) fn per_layer(&self, key: &str, layers: usize) -> Result<Option<Vec<usize>>> {
        let Some(v) = self.get(key) else { return Ok(None) };
        if let Some(x) = v.as_u64() {
            return Ok(Some(vec![usize::try_from(x).map_err(|_| md_err(format!("{key} overflows")))?; layers]));
        }
        let arr = v.as_array().and_then(|a| a.to_u64s()).ok_or_else(|| md_err(format!("{key} must be an integer or an integer array")))?;
        if arr.len() < layers {
            return Err(md_err(format!("{key} has {} entries for {layers} layers", arr.len())));
        }
        arr[..layers].iter().map(|&x| usize::try_from(x).map_err(|_| md_err(format!("{key} overflows")))).collect::<Result<Vec<_>>>().map(Some)
    }

    /// The hyper-parameters of a Nemotron-H file.
    pub(super) fn nemotron_h_config(&self, arch: Arch, name: &str) -> Result<ModelConfig> {
        let k = |s: &str| format!("{name}.{s}");
        let need = |s: &str| self.usize_key(&k(s))?.ok_or_else(|| md_err(format!("missing {}", k(s))));
        let mtp_layers = self.usize_key(&k("nextn_predict_layers"))?.unwrap_or(0);
        let layers = need("block_count")?.checked_sub(mtp_layers).filter(|&l| l > 0).ok_or_else(|| md_err("block_count must exceed nextn_predict_layers"))?;
        let hidden_size = need("embedding_length")?;
        let heads = self.per_layer(&k("attention.head_count"), layers)?.ok_or_else(|| md_err(format!("missing {}", k("attention.head_count"))))?;
        let kv = self.per_layer(&k("attention.head_count_kv"), layers)?.ok_or_else(|| md_err(format!("missing {}", k("attention.head_count_kv"))))?;
        let ff = self.per_layer(&k("feed_forward_length"), layers)?.ok_or_else(|| md_err(format!("missing {}", k("feed_forward_length"))))?;
        let experts = self.usize_key(&k("expert_count"))?.unwrap_or(0);
        if (arch == Arch::NemotronHMoe) != (experts > 0) {
            return Err(md_err(format!("{name}: expert_count {experts} does not match the architecture")));
        }
        let kinds: Vec<NhKind> = (0..layers)
            .map(|i| match (kv[i], ff[i]) {
                (0, 0) => NhKind::Mamba,
                (_, 0) => NhKind::Attention,
                (0, _) if experts > 0 => NhKind::Moe,
                (0, _) => NhKind::Mlp,
                _ => NhKind::Attention, // refused below: a block is one mixer
            })
            .collect();
        if (0..layers).any(|i| kv[i] > 0 && ff[i] > 0) {
            return Err(Error::Unsupported(format!("{name}: a block with both attention heads and a feed-forward size")));
        }
        let (a0, h0) = kinds.iter().position(|&x| x == NhKind::Attention).map_or((0, heads[0]), |i| (kv[i], heads[i]));
        if let Some(i) = (0..layers).find(|&i| kinds[i] == NhKind::Attention && (heads[i] != h0 || kv[i] != a0)) {
            return Err(Error::Unsupported(format!("{name}: layer {i} has {} heads / {} KV heads, others {h0} / {a0}", heads[i], kv[i])));
        }
        let head_dim = self.usize_key(&k("attention.key_length"))?.or_else(|| (h0 > 0).then(|| hidden_size / h0)).filter(|&d| d > 0).ok_or_else(|| md_err("cannot tell the attention head size"))?;
        if self.usize_key(&k("attention.value_length"))?.is_some_and(|v| v != head_dim) {
            return Err(Error::Unsupported("Nemotron-H value head size != key head size".into()));
        }
        let inner = need("ssm.inner_size")?;
        let mamba_heads = need("ssm.time_step_rank")?;
        if mamba_heads == 0 || !inner.is_multiple_of(mamba_heads) {
            return Err(md_err(format!("{} {inner} is not a multiple of ssm.time_step_rank {mamba_heads}", k("ssm.inner_size"))));
        }
        let eps = self.f64_key(&k("attention.layer_norm_rms_epsilon"))?.or(self.f64_key(&k("attention.layer_norm_epsilon"))?).ok_or_else(|| md_err(format!("missing {}", k("attention.layer_norm_rms_epsilon"))))? as f32;
        let mamba = Mamba2Config { heads: mamba_heads, head_dim: inner / mamba_heads, state: need("ssm.state_size")?, groups: need("ssm.group_count")?, conv_kernel: need("ssm.conv_kernel")?, eps };
        mamba.validate()?;
        let top_k = if experts > 0 { self.per_layer(&k("expert_used_count"), layers)?.map(|v| v[0]).ok_or_else(|| md_err(format!("missing {}", k("expert_used_count"))))? } else { 0 };
        if experts > 0 && (top_k == 0 || top_k > experts) {
            return Err(md_err(format!("expert_used_count {top_k} for {experts} experts")));
        }
        let vocab_size = match self.usize_key(&k("vocab_size"))? {
            Some(v) => v,
            None => self.info("token_embd.weight").and_then(|t| t.dims.get(1).copied()).ok_or_else(|| md_err("cannot tell the vocabulary size"))?,
        };
        let config = Config {
            hidden_size,
            num_layers: layers,
            num_heads: h0.max(1),
            num_kv_heads: a0.max(1),
            head_dim,
            intermediate_size: ff.iter().copied().find(|&f| f > 0).unwrap_or(0),
            vocab_size,
            rms_norm_eps: eps,
            rope_theta: 10000.0,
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
        let norm_topk_prob = self.get(&k("expert_weights_norm")).and_then(super::Value::as_bool).unwrap_or(false);
        let routed_scale = self.f64_key(&k("expert_weights_scale"))?.map_or(1.0, |x| x as f32);
        let nh = NemotronHConfig { mamba: Some(mamba), lfm2: None, kinds, ff, num_experts: experts, num_experts_per_tok: top_k, norm_topk_prob, routed_scale };
        Ok(ModelConfig {
            arch,
            config,
            context_length: self.usize_key(&k("context_length"))?.map(|x| x as u64),
            rope_scaling: RopeScaling::default(),
            mtp_layers,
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

    pub(super) fn load_nemotron_h_model(&self, mc: &ModelConfig, opts: GgufLoadOptions) -> Result<LlamaModel> {
        let nh = mc.nemotron_h.as_ref().ok_or_else(|| Error::Internal("missing NemotronHConfig".into()))?.clone();
        let c = mc.config.clone();
        let (d, layers) = (c.hidden_size, c.num_layers);
        for t in self.tensors() {
            if !is_known_tensor(&t.name, layers, mc.mtp_layers) {
                return Err(Error::Unsupported(format!("GGUF tensor {:?} has no counterpart in {}", t.name, mc.arch.name())));
            }
        }
        // activations are f32 (the Mamba2 and routing arithmetic is f32 whatever the file's dtype)
        let rd = TensorReader::new(self);
        let (float, linear, experts) = (|n: &str, s: &[usize]| rd.float(n, s), |n: &str, o: usize, i: usize| rd.linear(n, o, i), |n: &str, s: [usize; 3]| rd.experts(n, s));
        let norm = |w: Array| RmsNorm { weight: w, eps: c.rms_norm_eps, zc_raw: None };
        let embed = linear("token_embd.weight", c.vocab_size, d)?;
        let output_norm = norm(float("output_norm.weight", &[d])?);
        let lm_head = if self.info("output.weight").is_some() { Some(linear("output.weight", c.vocab_size, d)?) } else { None };
        let m = nh.mamba.as_ref().ok_or_else(|| Error::Internal("missing Mamba2Config".into()))?;
        let (h, hkv, hd) = (c.num_heads, c.num_kv_heads, c.head_dim);
        let mut blocks = Vec::with_capacity(layers);
        for (i, kind) in nh.kinds.iter().enumerate() {
            let p = |s: &str| format!("blk.{i}.{s}");
            let block_norm = norm(float(&p("attn_norm.weight"), &[d])?);
            let mixer = match kind {
                NhKind::Conv | NhKind::Ffn => return Err(Error::Internal("an LFM2 block kind in a Nemotron-H file".into())),
                NhKind::Mamba => NhMixer::Mamba(Box::new(Mamba2Layer::new(
                    m,
                    linear(&p("ssm_in.weight"), m.in_proj_dim(), d)?,
                    linear(&p("ssm_out.weight"), d, m.inner())?,
                    &float(&p("ssm_conv1d.weight"), &[m.conv_dim(), m.conv_kernel])?,
                    &float(&p("ssm_conv1d.bias"), &[m.conv_dim()])?,
                    &float(&p("ssm_dt.bias"), &[m.heads])?,
                    &float(&p("ssm_a"), &[m.heads, 1])?,
                    &float(&p("ssm_d"), &[m.heads, 1])?,
                    &float(&p("ssm_norm.weight"), &[m.groups, m.inner() / m.groups])?,
                )?)),
                NhKind::Attention => {
                    let q = linear(&p("attn_q.weight"), h * hd, d)?;
                    let kk = linear(&p("attn_k.weight"), hkv * hd, d)?;
                    let v = linear(&p("attn_v.weight"), hkv * hd, d)?;
                    NhMixer::Attention(Attention { qkv: Projections::new(vec![q, kk, v])?, o: linear(&p("attn_output.weight"), d, h * hd)?, q_norm: None, k_norm: None, output_gate: false })
                }
                NhKind::Mlp => {
                    let f = nh.ff[i];
                    NhMixer::Mlp { up: linear(&p("ffn_up.weight"), f, d)?, down: linear(&p("ffn_down.weight"), d, f)? }
                }
                NhKind::Moe => {
                    let e = nh.num_experts;
                    let fe = self.need(&p("ffn_up_exps.weight"))?.shape().get(1).copied().ok_or_else(|| Error::Format(p("ffn_up_exps.weight")))?;
                    let fs = self.need(&p("ffn_up_shexp.weight"))?.shape().first().copied().ok_or_else(|| Error::Format(p("ffn_up_shexp.weight")))?;
                    let latent = if self.info(&p("ffn_latent_down.weight")).is_some() {
                        let l = self.need(&p("ffn_latent_down.weight"))?.shape().first().copied().ok_or_else(|| Error::Format(p("ffn_latent_down.weight")))?;
                        Some((linear(&p("ffn_latent_down.weight"), l, d)?, linear(&p("ffn_latent_up.weight"), d, l)?, l))
                    } else {
                        None
                    };
                    let l = latent.as_ref().map_or(d, |x| x.2);
                    NhMixer::Moe(Box::new(NhMoe {
                        router: linear(&p("ffn_gate_inp.weight"), e, d)?,
                        exp_probs_b: float(&p("exp_probs_b.bias"), &[e])?,
                        up: experts(&p("ffn_up_exps.weight"), [e, fe, l])?,
                        down: experts(&p("ffn_down_exps.weight"), [e, l, fe])?,
                        shared_up: linear(&p("ffn_up_shexp.weight"), fs, d)?,
                        shared_down: linear(&p("ffn_down_shexp.weight"), d, fs)?,
                        latent: latent.map(|x| (x.0, x.1)),
                        top_k: nh.num_experts_per_tok,
                        norm_topk_prob: nh.norm_topk_prob,
                        scale: nh.routed_scale,
                    }))
                }
            };
            blocks.push(NhBlock { norm: block_norm, mixer });
        }
        rd.finish()?;
        let model = LlamaModel {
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
            // `--f32-residual` changes nothing here (the activations are f32 already) but is honoured as the
            // user's flag, so the adapter / excise refusals name Nemotron-H, not a flag nobody passed
            f32_residual: opts.f32_residual,
            media: None,
        };
        Ok(model)
    }
}
