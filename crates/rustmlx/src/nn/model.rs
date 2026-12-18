use super::{
    Attention, Block, Config, Embedding, FeedForward, KvCache, KvCacheConfig, LayerKind, Linear,
    Mixer, RmsNorm, Weights,
};
use crate::json;
use crate::linear::Call;
use crate::steer;
use crate::{Array, AttnMask, Device, Error, Result};
use std::path::Path;

/// Llama-family decoder: Llama, Qwen2 (q/k/v biases), Qwen3 (q/k norms); tied or separate
/// output projection.
pub struct LlamaModel {
    pub config: Config,
    pub embed: Embedding,
    pub layers: Vec<Block>,
    pub norm: RmsNorm,
    /// `None`: tied to the embedding.
    pub lm_head: Option<Linear>,
    pub device: Device,
    /// A LoRA adapter applied by every forward (`None`: the base model).
    pub adapter: Option<crate::lora::LoraAdapter>,
    /// Attention implementation: `Exact` (default) or the opt-in `Flash` (a different
    /// numerical definition; docs/FP_CONTRACT.md, "Flash attention (opt-in)").
    pub attn_impl: crate::AttnImpl,
    /// Dense matmul implementation: `Exact` (default) or opt-in `SplitK`
    /// (`docs/FP_CONTRACT_DENSE_SPLIT_K.md`).
    pub matmul_impl: crate::MatmulImpl,
    /// Execution precision tier: `Exact` (T2, default for library/training/tests) or `Fast`
    /// (T1 hardware `simdgroup_matrix`, default for production inference CLIs).
    pub exec_mode: crate::ExecMode,
    pub steer: Option<steer::ResidualSteer>,
    /// Loaded decoder tensor prefix (e.g. `"model."` or `"model.language_model."`).
    pub(crate) decoder_prefix: String,
    /// Loaded untied `lm_head` tensor prefix (e.g. `"lm_head"` or `"language_model.lm_head"`).
    pub(crate) lm_head_prefix: String,
    /// Qwen4 (`qwen4exp`) 4-stream hyper-connections, QSA indexer, and N-gram PLE modules.
    pub qwen4: Option<Box<crate::qwen4::Qwen4Extra>>,
    /// Llama 4 (`llama4` Scout / Maverick) iRoPE schedule and optional `rope_freqs`.
    pub llama4: Option<Box<crate::llama4::Llama4Extra>>,
    /// Inkling 2 (`inkling2` / `inkling2_loop`) looped relative-attention + shortconv decoder.
    pub inkling2: Option<Box<crate::inkling2::Inkling2Extra>>,
    /// Muse-Glimmer (`muse-glimmer`) 4-norm sandwich, 3:1 SWA + RoPE/NoPE, and `attn_gate` decoder.
    pub muse: Option<Box<crate::muse::MuseExtra>>,
    /// Gemma 4 (`gemma4`) heterogeneous 5:1 SWA / global `k_eq_v` GeGLU (dense or parallel MoE) decoder.
    pub gemma4: Option<Box<crate::gemma4::Gemma4Extra>>,
    /// DeepSeek-V2 / V3 / R1 & Kimi K2 (`deepseek2` / `kimi_k2`) native MLA decoder.
    pub deepseek2: Option<Box<crate::deepseek2::DeepSeek2Extra>>,
    /// GLM-5.3 / `Glm5Next` (`glm5next` / `glm5-next`) hybrid 3:1 KDA + DSA + 4-stream mHC decoder.
    pub glm5: Option<Box<crate::glm5::Glm5Extra>>,
    /// Opt-in `--f32-residual` GGUF inference mode (`docs/FP_CONTRACT_GGUF_F32_RESIDUAL.md`).
    pub(crate) f32_residual: bool,
}

impl LlamaModel {
    /// Effective matmul schedule: `MatmulImpl::Fast` when `self.exec_mode == ExecMode::Fast`,
    /// otherwise `self.matmul_impl`.
    pub fn effective_matmul(&self) -> crate::MatmulImpl {
        if self.exec_mode == crate::ExecMode::Fast {
            crate::MatmulImpl::Fast
        } else {
            self.matmul_impl
        }
    }

    /// Load `config.json` and the safetensors weights of `dir`.
    pub fn load(dir: impl AsRef<Path>, device: Device) -> Result<LlamaModel> {
        let dir = dir.as_ref();
        let cfg_path = dir.join("config.json");
        let text = std::fs::read(&cfg_path).map_err(|e| Error::Io(format!("{}: {e}", cfg_path.display())))?;
        let config = Config::from_json(&json::parse_bytes(&text)?)?;
        let w = Weights::open_dir(dir, device)?;
        LlamaModel::from_weights(config, &w, device)
    }

    pub fn from_weights(mut config: Config, w: &Weights, device: Device) -> Result<LlamaModel> {
        // locate the decoder: "<prefix>embed_tokens.weight" (e.g. "model." or "language_model.model.")
        let embed_name = w
            .names()
            .filter(|n| n.ends_with("embed_tokens.weight"))
            .min_by_key(|n| n.len())
            .ok_or_else(|| Error::Format("no embed_tokens.weight tensor".into()))?
            .to_string();
        let p = embed_name.trim_end_matches("embed_tokens.weight").to_string();
        let g = config.quantization.as_ref();
        // mlx-lm's conversion (`sanitize`) stores conv weights as [C, K, 1] and has already
        // added 1 to the zero-centred norms: such a checkpoint's norms are applied as stored
        let mlx_layout = config.hybrid.as_ref().is_some_and(|h| {
            let first = h.layer_types.iter().position(|&k| k == LayerKind::Linear);
            first.is_some_and(|i| {
                let cw = w.get(&format!("{p}layers.{i}.linear_attn.conv1d.weight"));
                cw.is_ok_and(|a| a.ndim() == 3 && a.shape()[2] == 1 && h.linear.conv_kernel > 1)
            })
        });
        let zc = !mlx_layout && config.hybrid.as_ref().is_some_and(|h| h.zero_centred_norms);
        let norm = |name: &str| -> Result<RmsNorm> {
            let raw = w.get(&format!("{name}.weight"))?;
            // zero-centred (Qwen3.5): 1 + w in f32, once
            let (weight, zc_raw) = if zc {
                let w1 = raw.try_astype(crate::Dtype::F32)?.try_binary(&Array::scalar(1.0, device)?, crate::BinaryOp::Add)?;
                crate::eval(&[&w1])?;
                (w1, Some(raw))
            } else {
                (raw, None)
            };
            Ok(RmsNorm { weight, eps: config.rms_norm_eps, zc_raw })
        };
        let lin = |name: &str| Linear::load(w, name, g);
        let opt_norm = |name: &str| if w.contains(&format!("{name}.weight")) { norm(name).map(Some) } else { Ok(None) };
        let mut layers = vec![];
        for i in 0..config.num_layers {
            let l = format!("{p}layers.{i}");
            let kind = crate::linear::layer_kind(&config, i)?;
            let mixer = match kind {
                LayerKind::Linear => {
                    let hy = config.hybrid.as_ref().ok_or_else(|| Error::Internal("linear layer without a hybrid config".into()))?;
                    let mut gdn = crate::linear::GatedDeltaNet::load(w, &format!("{l}.linear_attn"), &hy.linear, config.rms_norm_eps, g)?;
                    gdn.sigmoid_gate = hy.sigmoid_gate;
                    Mixer::Linear(Box::new(gdn))
                }
                LayerKind::Full => {
                    let output_gate = config.hybrid.as_ref().is_some_and(|h| h.attn_output_gate);
                    Mixer::Attention(Attention {
                        qkv: super::mixtral_phi::load_attention_qkv(w, &l, &config, output_gate, g)?,
                        o: lin(&format!("{l}.self_attn.o_proj"))?,
                        q_norm: opt_norm(&format!("{l}.self_attn.q_norm"))?,
                        k_norm: opt_norm(&format!("{l}.self_attn.k_norm"))?,
                        output_gate,
                    })
                }
            };
            layers.push(Block {
                mixer,
                mlp: match &config.moe {
                    Some(mc) if mc.is_sparse(i) => FeedForward::Moe(Box::new(super::mixtral_phi::load_layer_moe(w, &l, &config, mc, g)?)),
                    _ => FeedForward::Dense(super::mixtral_phi::load_dense_mlp(w, &l, &config, g)?),
                },
                input_norm: norm(&format!("{l}.input_layernorm"))?,
                post_attn_norm: norm(&format!("{l}.post_attention_layernorm"))?,
            });
        }
        if let Some(mc) = &mut config.moe {
            let widths: Vec<Option<usize>> = layers
                .iter()
                .filter_map(|b| match &b.mlp {
                    FeedForward::Moe(m) => Some(m.shared.as_ref().map(|s| s.mlp.down.in_features())),
                    FeedForward::Dense(_) => None,
                })
                .collect();
            if let Some(&first) = widths.first() {
                if widths.iter().any(|&w| w != first) {
                    return Err(Error::Format("inconsistent MoE shared_expert presence or intermediate size across sparse layers".into()));
                }
                mc.shared_intermediate_size = first;
            }
        }
        // output projection: "<root>lm_head" next to "<root>model." (a whole dotted
        // component), else a top-level "lm_head"
        let root = if p == "model." { Some("") } else { p.strip_suffix(".model.").map(|r| &p[..r.len() + 1]) };
        let head = root.map(|r| format!("{r}lm_head")).into_iter().chain([String::from("lm_head")]).find(|h| w.contains(&format!("{h}.weight")));
        let (lm_head, lm_head_prefix) = match (config.tie_word_embeddings, head) {
            (Some(true), _) | (None, None) => (None, String::from("lm_head")),
            (_, Some(h)) => (Some(lin(&h)?), h),
            (Some(false), None) => return Err(Error::Format("tie_word_embeddings is false but there is no lm_head.weight".into())),
        };
        let embed = Embedding(lin(embed_name.trim_end_matches(".weight"))?, false);
        if embed.0.out_features() != config.vocab_size || embed.0.in_features() != config.hidden_size {
            return Err(Error::Format(format!(
                "embedding is [{}, {}], config has vocab_size {} and hidden_size {}",
                embed.0.out_features(),
                embed.0.in_features(),
                config.vocab_size,
                config.hidden_size
            )));
        }
        let final_norm = norm(&format!("{p}norm"))?;
        Ok(LlamaModel {
            config,
            embed,
            layers,
            norm: final_norm,
            lm_head,
            device,
            adapter: None,
            attn_impl: crate::AttnImpl::Exact,
            matmul_impl: crate::MatmulImpl::Exact,
            exec_mode: crate::ExecMode::Exact,
            steer: None,
            decoder_prefix: p,
            lm_head_prefix,
            qwen4: None,
            llama4: None,
            inkling2: None,
            muse: None,
            gemma4: None,
            deepseek2: None,
            glm5: None,
            f32_residual: false,
        })
    }

    /// Whether this model was loaded in opt-in `--f32-residual` inference mode.
    pub fn is_f32_residual(&self) -> bool {
        self.f32_residual
    }

    /// Resident GPU/unified-memory weight bytes held by `self`'s base model (excluding any
    /// attached [`LlamaModel::adapter`]), deduplicated by underlying buffer allocation.
    pub fn base_weight_bytes(&self) -> usize {
        self.count_weight_bytes(false)
    }

    /// Resident GPU/unified-memory weight bytes held by `self` (including any attached
    /// [`LlamaModel::adapter`]), deduplicated by underlying buffer allocation so multiple views
    /// into one mapped `.safetensors` shard or looped weight sharing are counted once.
    pub fn weight_bytes(&self) -> usize {
        self.count_weight_bytes(true)
    }

    fn count_weight_bytes(&self, include_adapter: bool) -> usize {
        let mut seen_bufs = std::collections::HashSet::new();
        let mut total = 0usize;
        let orig_map = if !include_adapter {
            self.adapter.as_ref().map_or_else(Vec::new, |ad| ad.saved_installed_originals())
        } else {
            Vec::new()
        };
        let mut add = |mut a: Array| {
            if let Some((_, orig)) = orig_map.iter().find(|(id, _)| *id == a.ptr_id() as usize) {
                a = orig.clone();
            }
            while let Some((crate::array::Prim::View, mut ins)) = a.pending() {
                let Some(src) = ins.pop() else { break };
                a = src;
            }
            if let Some(s) = a.storage() {
                if seen_bufs.insert(std::sync::Arc::as_ptr(&s) as usize) {
                    total = total.saturating_add(s.buffer().len());
                }
            } else {
                total = total.saturating_add(crate::alloc::bucket(a.size().saturating_mul(a.dtype().size())));
            }
        };
        for a in crate::lora::base_arrays(self) {
            add(a);
        }
        if let Some(q4) = &self.qwen4 {
            add(q4.unit_d.clone());
        }
        if let Some(ik) = &self.inkling2 {
            add(ik.unit_d.clone());
            add(ik.unit_hd.clone());
        }
        if include_adapter && let Some(ad) = &self.adapter {
            for a in ad.resident_arrays() {
                add(a);
            }
        }
        total
    }

    /// Logical KV cache slots (`config.num_layers`, or `cache_slots()` on `inkling2_loop`).
    pub(crate) fn cache_layers(&self) -> usize {
        if let Some(ink) = &self.inkling2 {
            ink.config.cache_slots()
        } else if let Some(ds) = &self.deepseek2 {
            ds.layers.len()
        } else if let Some(g5) = &self.glm5 {
            g5.layers.len()
        } else {
            self.layers.len()
        }
    }

    /// An empty cache in the default (full) mode.
    pub fn new_cache(&self) -> KvCache {
        KvCache::new(self.cache_layers(), KvCacheConfig::default())
    }

    /// An empty cache in mode `config` (docs/FP_CONTRACT.md "KV cache modes": every mode other
    /// than the default is a different model).
    pub fn new_cache_with(&self, config: KvCacheConfig) -> Result<KvCache> {
        KvCache::for_model(self, config)
    }

    /// KV memory of this model for a cache in mode `config` whose first call has `prompt`
    /// tokens and which reaches `context` tokens, used as `usage` says ([`crate::kvcache::estimate`];
    /// hybrids: the attention layers' rows plus the linear layers' constant-size states).
    pub fn kv_estimate(&self, prompt: usize, context: usize, config: &KvCacheConfig, usage: crate::kvcache::KvUse) -> crate::kvcache::KvEstimate {
        crate::linear::kv_estimate(self, prompt, context, config, usage)
    }

    /// MoE routing geometry `(num_experts, top_k)` across this model's layers, or `(1, 1)` for
    /// dense models.
    pub fn moe_geometry(&self) -> (usize, usize) {
        if let Some(mc) = &self.config.moe
            && mc.num_experts > 0
            && mc.num_experts_per_tok > 0
        {
            return (mc.num_experts, mc.num_experts_per_tok);
        }
        if let Some(g4) = &self.gemma4
            && g4.config.num_experts > 0
            && g4.config.num_experts_per_tok > 0
        {
            return (g4.config.num_experts, g4.config.num_experts_per_tok);
        }
        for layer in &self.layers {
            if let super::layers::FeedForward::Moe(m) = &layer.mlp {
                return (m.down.num_experts().max(1), m.top_k.max(1));
            }
        }
        (1, 1)
    }

    /// Logits for `tokens` appended after the cached ones: [T, vocab], or [1, vocab] for
    /// the last position only. Builds a lazy graph and extends `cache` with it (the cache's
    /// arrays are evaluated together with the logits). An attached [`LlamaModel::adapter`]
    /// is applied (docs/FP_CONTRACT.md "LoRA").
    ///
    /// When the cache's mode bounds the tokens per call ([`KvCacheConfig::chunk`]), longer
    /// inputs run as consecutive chunks, each evaluated before the next (bounded activation
    /// memory); the rows equal one call's rows (docs/FP_CONTRACT.md "KV cache modes", chunked
    /// prefill). Such a chunked call is atomic: if any chunk fails, the cache is rolled back
    /// to its state before the call (docs/inference.md; `KvEstimate::checkpoint_bytes`).
    ///
    /// A call that runs as one chunk (decode steps, and every call when the mode has no
    /// chunk) is not atomic: it extends `cache` as it builds the lazy graph and the caller's
    /// evaluation computes the new rows. If that evaluation fails, the cache holds the call's
    /// pending rows: evaluate them again or discard the cache. (A hybrid's multi-token call
    /// evaluates here, with its linear states, and is atomic.)
    pub fn forward(&self, tokens: &[u32], cache: &mut KvCache, last_only: bool) -> Result<Array> {
        self.forward_in(tokens, cache, last_only, Call::Own)
    }

    /// `forward`, as a call of its own or as one chunk of a chunked call ([`Call`]).
    fn forward_in(&self, tokens: &[u32], cache: &mut KvCache, last_only: bool, call: Call) -> Result<Array> {
        let t = tokens.len();
        if let Some(c) = cache.config().chunk()
            && t > c
        {
            let end = call.rope_len().unwrap_or((cache.len() + t) as u64);
            let mut ck = cache.checkpoint()?;
            let mut chunks = |cache: &mut KvCache| -> Result<Array> {
                let mut rows = vec![];
                for (n, part) in tokens.chunks(c).enumerate() {
                    cache.begin_chunk(&mut ck, part.len())?;
                    let last = (n + 1) * c >= t;
                    if last || !last_only {
                        let y = self.forward_in(part, cache, last_only, Call::Chunk { rope_end: end })?;
                        let mut roots = cache.arrays();
                        roots.push(&y);
                        crate::eval(&roots)?;
                        rows.push(y);
                    } else {
                        // only the cache is needed from this chunk
                        self.hidden(part, 1, Some(cache), Some(end))?;
                        crate::eval(&cache.arrays())?;
                    }
                }
                let refs: Vec<&Array> = rows.iter().collect();
                if refs.len() == 1 { Ok(rows.swap_remove(0)) } else { Array::try_concatenate(&refs, 0) }
            };
            let out = chunks(cache);
            if out.is_err() {
                cache.rollback(ck);
            }
            return out;
        }
        let atomic = t > 1 && (self.config.hybrid.is_some() || self.qwen4.is_some() || self.inkling2.is_some() || self.glm5.is_some()) && matches!(call, Call::Own);
        if atomic {
            return crate::linear::atomic_call(cache, Some(t), |cache| {
                let x = self.hidden(tokens, 1, Some(cache), call.rope_len())?;
                self.logits_from_hidden(&if last_only { x.try_slice(0, t - 1, t)? } else { x })
            });
        }
        let undo = cache.graph_undo();
        let res = (|| {
            let x = self.hidden(tokens, 1, Some(cache), call.rope_len())?;
            self.logits_from_hidden(&if last_only { x.try_slice(0, t - 1, t)? } else { x })
        })();
        if res.is_err() {
            cache.restore_graph_undo(undo);
        }
        res
    }

    /// Hidden states [T, hidden] (before the final norm) of `tokens` from position 0,
    /// without a KV cache: the training path. Always uses the default exact attention
    /// (differentiable), whatever [`LlamaModel::attn_impl`] is, over unrounded K/V. So it is
    /// bit-identical to a cached prefill's rows with `AttnImpl::Exact` and the activation dtype's
    /// store (f32 activations: `store_dtype: Some(F32)`, not the bf16 default), not with Flash.
    pub fn hidden_states(&self, tokens: &[u32]) -> Result<Array> {
        self.hidden(tokens, 1, None, None)
    }

    /// Hidden states [B, T, hidden] of `batch` sequences of T tokens each (`tokens` row-major,
    /// [B·T]), all from position 0, without a KV cache: the batched training path. The causal
    /// mask is the single-sequence one, so with RIGHT padding (each row's real tokens first, then
    /// pad ids) every real row equals the single-sequence forward of that row's real tokens, bit
    /// for bit, except for an FTZ zero-sign corner (docs/FP_CONTRACT.md "LoRA", padded batch).
    pub fn hidden_states_batch(&self, tokens: &[u32], batch: usize) -> Result<Array> {
        if batch == 0 || !tokens.len().is_multiple_of(batch) {
            return Err(Error::InvalidArgument(format!("{} tokens do not form {batch} equal rows", tokens.len())));
        }
        let t = tokens.len() / batch;
        self.hidden(tokens, batch, None, None)?.try_reshape(&[batch, t, self.config.hidden_size])
    }

    /// Final post-stack normalisation applied before the output head (identity on Qwen4).
    pub(crate) fn norm_hidden_for_logits(&self, x: &Array) -> Result<Array> {
        if self.qwen4.is_some() { Ok(x.clone()) } else { self.norm.forward(x) }
    }

    /// Output vocabulary projection (`lm_head`, or tied `embed_tokens`).
    pub(crate) fn head_linear(&self) -> &Linear {
        self.lm_head.as_ref().unwrap_or(&self.embed.0)
    }

    /// Differentiable post-`lm_head` logit transform (`logit_scale`, `final_logit_softcapping`,
    /// and unpadded vocabulary slice) shared by inference and training loss.
    pub(crate) fn head_post(&self) -> crate::muse::HeadPost {
        if let Some(ink) = &self.inkling2 {
            let v_unpad = ink.config.vocab_size_unpadded;
            return crate::muse::HeadPost {
                logit_scale: None,
                final_logit_softcap: ink.config.final_logit_softcapping,
                vocab_slice: (v_unpad < self.config.vocab_size).then_some(v_unpad),
            };
        }
        if let Some(mu) = &self.muse {
            return crate::muse::HeadPost {
                logit_scale: mu.config.logit_scale,
                final_logit_softcap: mu.config.final_logit_softcapping,
                vocab_slice: None,
            };
        }
        if let Some(g4) = &self.gemma4 {
            return crate::muse::HeadPost {
                logit_scale: None,
                final_logit_softcap: g4.config.final_logit_softcapping,
                vocab_slice: None,
            };
        }
        crate::muse::HeadPost::default()
    }

    /// Final norm and output projection of hidden rows [N, hidden]: logits [N, vocab]. Every
    /// op is per row, so any subset of rows gives the bits of the full forward's rows.
    pub fn logits_from_hidden(&self, x: &Array) -> Result<Array> {
        let raw = self.head_linear().forward_with(&self.norm_hidden_for_logits(x)?, self.effective_matmul())?;
        self.head_post().apply(&raw)
    }

    /// `b` rows of `tokens.len() / b` tokens (row-major); a cache only with `b == 1`. Returns
    /// [b·T, hidden]. `rope_len`: dynamic NTK's L (default: offset + T).
    fn hidden(&self, tokens: &[u32], b: usize, cache: Option<&mut KvCache>, rope_len: Option<u64>) -> Result<Array> {
        let c = &self.config;
        if b == 0 || !tokens.len().is_multiple_of(b) || (b > 1 && cache.is_some()) {
            return Err(Error::InvalidArgument(format!("forward of {} tokens as {b} rows (a KV cache needs one row)", tokens.len())));
        }
        let t = tokens.len() / b;
        if t == 0 {
            return Err(Error::InvalidArgument("forward needs at least one token".into()));
        }
        let n = self.cache_layers();
        let offset = match &cache {
            Some(cache) if cache.num_layers() != n => {
                return Err(Error::InvalidArgument(format!("cache has {} layers, model {n}", cache.num_layers())));
            }
            Some(cache) => cache.len(),
            None => 0,
        };
        if let Some(ad) = &self.adapter {
            ad.check_model(self)?;
        }
        if let Some(q4) = &self.qwen4 {
            return crate::qwen4::forward_hidden(self, q4, tokens, b, cache, rope_len);
        }
        if let Some(l4) = &self.llama4 {
            return crate::llama4::forward_hidden(self, l4, tokens, b, cache, rope_len);
        }
        if let Some(ink) = &self.inkling2 {
            if self.steer.is_some() {
                return Err(Error::Unsupported("residual steering is not yet supported on Inkling 2 models".into()));
            }
            return crate::inkling2::forward_hidden(self, ink, tokens, b, cache);
        }
        if let Some(mu) = &self.muse {
            return crate::muse::forward_hidden(self, mu, tokens, b, cache, rope_len);
        }
        if let Some(g4) = &self.gemma4 {
            return crate::gemma4::forward_hidden(self, g4, tokens, b, cache, rope_len);
        }
        if let Some(ds) = &self.deepseek2 {
            if self.steer.is_some() {
                return Err(Error::Unsupported("residual steering is not yet supported on DeepSeek2/GLM-4.7 models".into()));
            }
            return crate::deepseek2::forward_hidden(self, ds, tokens, b, cache, rope_len);
        }
        if let Some(g5) = &self.glm5 {
            if self.steer.is_some() {
                return Err(Error::Unsupported("residual steering is not yet supported on GLM-5 models".into()));
            }
            return crate::glm5::model::forward_hidden(self, g5, tokens, b, cache, rope_len);
        }
        let dev = self.device;
        let off32 = u32::try_from(offset).map_err(|_| Error::Unsupported("context beyond 2^32 tokens".into()))?;
        let rotary = c.hybrid.as_ref().map_or(c.head_dim, |h| h.rotary_dim);
        let end = rope_len.unwrap_or((offset + t) as u64);
        let (cos, sin) = crate::rope::scaled_tables(off32, t, rotary, c.rope_theta, &c.rope_scaling, end, dev)?;
        let scale = 1.0 / (c.head_dim as f32).sqrt();
        let mask = AttnMask::Causal { offset: off32, window: 0 };
        let mut x = self.embed.forward(tokens, dev)?.try_reshape(&[b, t, c.hidden_size])?;
        // new per-layer keys/values, committed to `cache` only if this whole graph is built (a
        // chunked `forward` rolls back its earlier chunks if a later one fails)
        let cap_steps = cache.as_deref().is_some_and(|c| c.capture_spec_steps && t > 1);
        let mut new_kv = Vec::with_capacity(n);
        let mut new_lin = Vec::with_capacity(n);
        let mut spec_lin: Vec<Vec<Option<crate::linear::LinearState>>> = if cap_steps {
            (0..t - 1).map(|_| Vec::with_capacity(n)).collect()
        } else {
            Vec::new()
        };
        let mut spec_lazy: Vec<Array> = Vec::new();
        let mut all_lin_lazy = true;
        steer::check(&self.steer, n, b)?;
        let add = |a: &Array, b: &Array| a.try_binary(b, crate::BinaryOp::Add);
        for (i, layer) in self.layers.iter().enumerate() {
            let lora = |m: crate::lora::Module| self.adapter.as_ref().and_then(|ad| ad.get(i, m));
            use crate::lora::Module as M;
            let h = layer.input_norm.forward(&x)?;
            let a = match &layer.mixer {
                Mixer::Attention(a) => a,
                Mixer::Linear(la) => {
                    let prev = cache.as_deref().and_then(|c| c.linear_state(i)).cloned();
                    let ads = [M::InProjQkv, M::InProjZ, M::InProjB, M::InProjA, M::OutProj].map(lora);
                    let (y, st, step_sts, lazy_keep) = la.forward_adapted_spec(&h, prev.as_ref(), &ads, self.effective_matmul(), cap_steps)?;
                    new_kv.push(None);
                    new_lin.push(Some(st));
                    for (dst, sl) in spec_lin.iter_mut().zip(step_sts) {
                        dst.push(Some(sl));
                    }
                    if cap_steps {
                        if !lazy_keep.is_empty() {
                            spec_lazy.extend(lazy_keep);
                        } else {
                            all_lin_lazy = false;
                        }
                    }
                    x = add(&x, &y)?;
                    x = add(&x, &crate::lora::feed_forward(self, i, layer, &layer.post_attn_norm.forward(&x)?)?)?;
                    x = steer::hook(&self.steer, i, x, offset, end as usize)?;
                    continue;
                }
            };
            let qkv = crate::lora::adapt_all(a.qkv.forward_with(&h, self.effective_matmul())?, &h, &[lora(M::Q), lora(M::K), lora(M::V)])?;
            let [yq, yk, yv] = qkv.as_slice() else { return Err(Error::Internal("qkv yields three outputs".into())) };
            // gated attention: per head [query | gate]
            let (yq, gate) = if a.output_gate {
                let qg = yq.try_reshape(&[b, t, c.num_heads, 2 * c.head_dim])?;
                let gate = qg.try_slice(-1, c.head_dim, 2 * c.head_dim)?.try_reshape(&[b, t, c.num_heads * c.head_dim])?;
                (qg.try_slice(-1, 0, c.head_dim)?, Some(gate))
            } else {
                (yq.clone(), None)
            };
            let yq = &yq;
            let heads = |y: &Array, n: usize, norm: &Option<RmsNorm>| -> Result<Array> {
                let y = y.try_reshape(&[b, t, n, c.head_dim])?.try_transpose(&[0, 2, 1, 3])?; // [1, n, T, hd]
                match norm {
                    Some(nm) => nm.forward(&y),
                    None => Ok(y),
                }
            };
            let q = heads(yq, c.num_heads, &a.q_norm)?.try_rope(&cos, &sin, false)?;
            let k = heads(yk, c.num_kv_heads, &a.k_norm)?.try_rope(&cos, &sin, false)?;
            let v = heads(yv, c.num_kv_heads, &None)?;
            let o = match cache.as_deref() {
                // without a cache: the training/loss path, always the default (exact, differentiable)
                // attention whatever `attn_impl` says; flash is for cached generation
                None => crate::AttnImpl::Exact.attend(&q, &k, &v, scale, mask)?,
                Some(cache) => {
                    let (o, kv) = cache.attend_mode(i, &q, &k, &v, scale, self.attn_impl, self.exec_mode == crate::ExecMode::Fast)?;
                    new_kv.push(Some(kv));
                    new_lin.push(None);
                    for dst in &mut spec_lin {
                        dst.push(None);
                    }
                    o
                }
            };
            let o = o.try_transpose(&[0, 2, 1, 3])?.try_reshape(&[b, t, c.num_heads * c.head_dim])?;
            let o = match &gate {
                Some(g) => o.try_binary(&crate::linear::sigmoid_f32(&g.try_astype(crate::Dtype::F32)?)?.try_astype(o.dtype())?, crate::BinaryOp::Mul)?,
                None => o,
            };
            let yo = crate::lora::linear_adapted(&a.o, &o, lora(M::O), self.effective_matmul())?;
            x = add(&x, &yo)?;
            let yd = crate::lora::feed_forward(self, i, layer, &layer.post_attn_norm.forward(&x)?)?;
            x = add(&x, &yd)?;
            x = steer::hook(&self.steer, i, x, offset, end as usize)?;
        }
        if let Some(cache) = cache {
            cache.commit_spec(new_kv, new_lin, t, spec_lin);
            if all_lin_lazy && !spec_lazy.is_empty() {
                cache.set_spec_lazy_keep(spec_lazy);
            }
        }
        x.try_reshape(&[b * t, c.hidden_size])
    }

    /// Greedy decoding: feed `prompt`, then append argmax tokens until one of `stop` or
    /// `max_new` tokens. Calls `on_token` with each new token as soon as it is known.
    pub fn generate_greedy(&self, prompt: &[u32], max_new: usize, stop: &[u32], mut on_token: impl FnMut(u32)) -> Result<Vec<u32>> {
        let mut cache = self.new_cache();
        let mut out = vec![];
        let mut next = self.forward(prompt, &mut cache, true)?;
        for _ in 0..max_new {
            let tok = next.try_argmax(-1)?.to_bits()?[0];
            out.push(tok);
            on_token(tok);
            if stop.contains(&tok) {
                break;
            }
            next = self.forward(&[tok], &mut cache, true)?;
        }
        Ok(out)
    }

    /// Sampled decoding: as [`LlamaModel::generate_greedy`], but the token at step s is
    /// `random::sample(logits_s, params, key.fold_in(s))`. With temperature 0 it equals
    /// greedy decoding token for token. The same key gives the same tokens on every run and
    /// on either device.
    pub fn generate_sampled(
        &self,
        prompt: &[u32],
        max_new: usize,
        stop: &[u32],
        params: &crate::random::SamplingParams,
        key: crate::random::Key,
        on_token: impl FnMut(u32),
    ) -> Result<Vec<u32>> {
        self.generate_sampled_in(&mut self.new_cache(), prompt, max_new, stop, params, key, on_token)
    }

    /// As [`LlamaModel::generate_sampled`], continuing `cache` (of any mode, see
    /// [`LlamaModel::new_cache_with`]): the prompt is appended after the cached tokens.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_sampled_in(
        &self,
        cache: &mut KvCache,
        prompt: &[u32],
        max_new: usize,
        stop: &[u32],
        params: &crate::random::SamplingParams,
        key: crate::random::Key,
        mut on_token: impl FnMut(u32),
    ) -> Result<Vec<u32>> {
        params.validate()?;
        let mut out = vec![];
        let mut next = self.forward(prompt, cache, true)?;
        for s in 0..max_new {
            let step = u32::try_from(s).map_err(|_| Error::Unsupported("more than 2^32 sampled tokens".into()))?;
            let tok = crate::random::sample(&next, params, key.fold_in(step))?.to_bits()?[0];
            out.push(tok);
            on_token(tok);
            if stop.contains(&tok) {
                break;
            }
            next = self.forward(&[tok], cache, true)?;
        }
        Ok(out)
    }

    /// Sampled decoding with the extended `llama.cpp`-order Philox sampler chain
    /// (`docs/FP_CONTRACT_SAMPLING_EXT.md`), starting from a fresh default [`KvCache`].
    #[allow(clippy::too_many_arguments)]
    pub fn generate_with_sampler(
        &self,
        prompt: &[u32],
        max_new: usize,
        stop: &[u32],
        params: &crate::random::SamplerChainParams,
        state: &mut crate::random::SamplerState,
        key: crate::random::Key,
        on_token: impl FnMut(u32),
    ) -> Result<Vec<u32>> {
        self.generate_with_sampler_in(&mut self.new_cache(), prompt, max_new, stop, params, state, key, on_token)
    }

    /// As [`LlamaModel::generate_with_sampler`], continuing `cache` and reading `[1, V]` logits
    /// directly from unified memory after evaluating `[cache..., &next]` in one command buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_with_sampler_in(
        &self,
        cache: &mut KvCache,
        prompt: &[u32],
        max_new: usize,
        stop: &[u32],
        params: &crate::random::SamplerChainParams,
        state: &mut crate::random::SamplerState,
        key: crate::random::Key,
        mut on_token: impl FnMut(u32),
    ) -> Result<Vec<u32>> {
        params.validate().map_err(Error::InvalidArgument)?;
        let mut out = Vec::new();
        let mut next = self.forward(prompt, cache, true)?;
        for s in 0..max_new {
            let step = u32::try_from(s).map_err(|_| Error::Unsupported("more than 2^32 sampled tokens".into()))?;
            {
                let mut roots = cache.arrays();
                roots.push(&next);
                crate::eval(&roots)?;
            }
            let tok = crate::random::sample_chain(&next, params, state, key.fold_in(step))?;
            state.accept(tok);
            out.push(tok);
            on_token(tok);
            if stop.contains(&tok) {
                break;
            }
            next = self.forward(&[tok], cache, true)?;
        }
        Ok(out)
    }
}
