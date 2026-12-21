//! Bidirectional EmbeddingGemma (`gemma-embedding` GGUF / bidirectional `gemma3_text` SafeTensors)
//! encoder: scaled embeddings, 4-norm sandwich per layer, QK-Norm, 5:1 alternating bidirectional
//! sliding-window / global attention with dual RoPE bases, GeGLU FFN, and SentenceTransformers
//! `2_Dense` + `3_Dense` projection head (`docs/FP_CONTRACT_ENCODERS.md`).

use crate::bert::{
    Pooling, bidirectional_attention_with, discover_sentence_transformers, parse_quantization,
    pool_and_project, pool_and_project_batch,
};
use crate::gguf::{Gguf, SUPPORTED_QUANT, Value};
use crate::json::{self, Json};
use crate::nn::{Embedding, Linear, Projections, Quantization, Weights};
use crate::{Array, AttnMask, BinaryOp, Device, Dtype, Error, ExecMode, GgufFormat, GgufWeight, MatmulImpl, Result};
use std::collections::HashMap;
use std::path::Path;

/// Hyper-parameters of a [`GemmaEncoderModel`].
#[derive(Clone, Debug, PartialEq)]
pub struct GemmaEncoderConfig {
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub pad_token_id: u32,
    pub rms_norm_eps: f32,
    pub sliding_window: usize,
    /// Global attention stride (`(i + 1) % n == 0` is global; default `6` for Gemma 3 5:1).
    pub sliding_window_pattern: usize,
    pub rope_theta_global: f64,
    pub rope_theta_swa: f64,
    pub query_pre_attn_scalar: f32,
    pub default_pooling: Pooling,
    pub normalize_by_default: bool,
    pub quantization: Option<Quantization>,
}

pub struct GemmaEncoderLayer {
    pub attn_norm: Array,
    pub qkv: Projections,
    pub q_norm: Array,
    pub k_norm: Array,
    pub o: Linear,
    pub post_attention_norm: Array,
    pub ffn_norm: Array,
    pub gate: Linear,
    pub up: Linear,
    pub down: Linear,
    pub post_ffw_norm: Array,
    pub is_global: bool,
}

/// Bidirectional EmbeddingGemma (`gemma-embedding` / `gemma3_text`) encoder model.
pub struct GemmaEncoderModel {
    pub config: GemmaEncoderConfig,
    pub word_embeddings: Embedding,
    pub layers: Vec<GemmaEncoderLayer>,
    pub output_norm: Array,
    pub dense_head: Vec<Linear>,
    pub device: Device,
    pub matmul_impl: MatmulImpl,
    pub exec_mode: ExecMode,
}

impl GemmaEncoderModel {
    pub fn effective_matmul(&self) -> MatmulImpl {
        if self.exec_mode == ExecMode::Fast {
            MatmulImpl::Fast
        } else {
            self.matmul_impl
        }
    }

    pub fn embedding_dim(&self) -> usize {
        self.dense_head.last().map_or(self.config.hidden_size, Linear::out_features)
    }

    /// Load an EmbeddingGemma SafeTensors directory (`model_type = "gemma3_text"`).
    pub fn load(dir: impl AsRef<Path>, device: Device) -> Result<GemmaEncoderModel> {
        let dir = dir.as_ref();
        let cfg_path = dir.join("config.json");
        let bytes = std::fs::read(&cfg_path)
            .map_err(|e| Error::Io(format!("{}: {e}", cfg_path.display())))?;
        let root = json::parse_bytes(&bytes)?;
        let int = |k: &str| root.get(k).and_then(Json::as_u64).and_then(|v| usize::try_from(v).ok());
        let hidden_size = int("hidden_size").ok_or_else(|| Error::Format("gemma3_text: missing hidden_size".into()))?;
        let num_layers = int("num_hidden_layers").ok_or_else(|| Error::Format("gemma3_text: missing num_hidden_layers".into()))?;
        let num_heads = int("num_attention_heads").ok_or_else(|| Error::Format("gemma3_text: missing num_attention_heads".into()))?;
        let num_kv_heads = int("num_key_value_heads").unwrap_or(num_heads);
        let head_dim = int("head_dim").unwrap_or(hidden_size / num_heads);
        let intermediate_size = int("intermediate_size").ok_or_else(|| Error::Format("gemma3_text: missing intermediate_size".into()))?;
        let vocab_size = int("vocab_size").ok_or_else(|| Error::Format("gemma3_text: missing vocab_size".into()))?;
        let max_position_embeddings = int("max_position_embeddings").unwrap_or(2048);
        let pad_token_id = root.get("pad_token_id").and_then(Json::as_u64).and_then(|v| u32::try_from(v).ok()).unwrap_or(0);
        let rms_norm_eps = root.get("rms_norm_eps").and_then(Json::as_f64).unwrap_or(1e-6) as f32;
        let sliding_window = int("sliding_window").unwrap_or(512);
        let sliding_window_pattern = int("sliding_window_pattern").unwrap_or(6);
        let rope_theta_global = root.get("rope_theta").and_then(Json::as_f64).unwrap_or(1_000_000.0);
        let rope_theta_swa = root.get("rope_local_base_freq").and_then(Json::as_f64).unwrap_or(10_000.0);
        let query_pre_attn_scalar = root
            .get("query_pre_attn_scalar")
            .and_then(Json::as_f64)
            .unwrap_or(head_dim as f64) as f32;
        let quantization = parse_quantization(&root)?;
        let mut default_pooling = Pooling::Mean;
        let mut normalize_by_default = true;
        let dense_head = discover_sentence_transformers(dir, &mut default_pooling, &mut normalize_by_default, device)?;

        let config = GemmaEncoderConfig {
            hidden_size,
            num_layers,
            num_heads,
            num_kv_heads,
            head_dim,
            intermediate_size,
            vocab_size,
            max_position_embeddings,
            pad_token_id,
            rms_norm_eps,
            sliding_window,
            sliding_window_pattern,
            rope_theta_global,
            rope_theta_swa,
            query_pre_attn_scalar,
            default_pooling,
            normalize_by_default,
            quantization,
        };
        let w = Weights::open_dir(dir, device)?;
        let mut model = Self::from_weights(config, &w, device, true)?;
        if model.dense_head.is_empty() {
            model.dense_head = dense_head;
        }
        Ok(model)
    }

    /// Load an EmbeddingGemma (`general.architecture = "gemma-embedding"`) from GGUF.
    pub fn from_gguf(g: &Gguf) -> Result<GemmaEncoderModel> {
        let arch = g
            .get("general.architecture")
            .and_then(Value::as_str)
            .ok_or_else(|| Error::Format("GGUF gemma-embedding: missing general.architecture".into()))?;
        if arch != "gemma-embedding" {
            return Err(Error::Unsupported(format!(
                "GemmaEncoderModel::from_gguf expected \"gemma-embedding\", got {arch:?}"
            )));
        }
        let usize_k = |s: &str| -> Result<Option<usize>> {
            let key = format!("{arch}.{s}");
            match g.get(&key) {
                None => Ok(None),
                Some(v) => v
                    .as_u64()
                    .and_then(|x| usize::try_from(x).ok())
                    .map(Some)
                    .ok_or_else(|| Error::Format(format!("GGUF {key} must be an integer"))),
            }
        };
        let need_k = |s: &str| {
            usize_k(s)?
                .filter(|&x| x > 0)
                .ok_or_else(|| Error::Format(format!("GGUF missing {arch}.{s}")))
        };
        let hidden_size = need_k("embedding_length")?;
        let num_layers = need_k("block_count")?;
        let num_heads = need_k("attention.head_count")?;
        let num_kv_heads = usize_k("attention.head_count_kv")?.unwrap_or(num_heads);
        let head_dim = usize_k("attention.key_length")?.unwrap_or(hidden_size / num_heads);
        let intermediate_size = need_k("feed_forward_length")?;
        let max_position_embeddings = need_k("context_length")?;
        let sliding_window = usize_k("attention.sliding_window")?.unwrap_or(512);
        let rms_norm_eps = g
            .get(&format!("{arch}.attention.layer_norm_rms_epsilon"))
            .and_then(Value::as_f64)
            .unwrap_or(1e-6) as f32;
        let rope_theta_global = g
            .get(&format!("{arch}.rope.freq_base"))
            .and_then(Value::as_f64)
            .unwrap_or(1_000_000.0);
        let rope_theta_swa = g
            .get(&format!("{arch}.rope.freq_base_swa"))
            .and_then(Value::as_f64)
            .unwrap_or(10_000.0);
        let pad_token_id = g
            .get("tokenizer.ggml.padding_token_id")
            .and_then(Value::as_u64)
            .and_then(|x| u32::try_from(x).ok())
            .unwrap_or(0);
        let default_pooling = match g.get(&format!("{arch}.pooling_type")).and_then(Value::as_u64) {
            Some(0) => Pooling::None,
            Some(1) | None => Pooling::Mean,
            Some(2) => Pooling::Cls,
            Some(3) => Pooling::Last,
            Some(other) => return Err(Error::Unsupported(format!("{arch}.pooling_type = {other}"))),
        };
        let emb_info = g
            .info("token_embd.weight")
            .ok_or_else(|| Error::Format("GGUF gemma-embedding: missing token_embd.weight".into()))?;
        let vocab_size = usize_k("vocab_size")?
            .or_else(|| emb_info.dims.get(1).copied())
            .ok_or_else(|| Error::Format("GGUF gemma-embedding: cannot determine vocab_size".into()))?;

        // EmbeddingGemma requires F32 or BF16 activations (FP16 overflows).
        let act = match emb_info.ty.dtype() {
            Some(Dtype::BF16) => Dtype::BF16,
            _ => Dtype::F32,
        };
        let mut arrays: HashMap<String, Array> = HashMap::new();
        let mut quantised: HashMap<String, GgufWeight> = HashMap::new();
        for t in g.tensors() {
            let Some(hf) = gguf_gemma_embed_name(&t.name, num_layers) else {
                return Err(Error::Unsupported(format!(
                    "GGUF gemma-embedding tensor {:?} has no counterpart in GemmaEncoderModel",
                    t.name
                )));
            };
            if t.ty.dtype().is_none() {
                let fmt = GgufFormat::from_ggml_type(t.ty.id()).ok_or_else(|| {
                    Error::Unsupported(format!(
                        "GGUF tensor {:?} is {}: supported quantised types are {SUPPORTED_QUANT}",
                        t.name,
                        t.ty.name()
                    ))
                })?;
                let shape = t.shape();
                if shape.len() != 2 {
                    return Err(Error::Unsupported(format!(
                        "GGUF quantised tensor {:?} of shape {shape:?}",
                        t.name
                    )));
                }
                quantised.insert(hf, g.gguf_weight(&t.name, fmt, &shape)?);
            } else {
                arrays.insert(hf, g.array(&t.name)?.try_astype(act)?);
            }
        }
        if !quantised.is_empty() && !arrays.is_empty() {
            for a in arrays.values_mut() {
                *a = a.try_copy()?;
            }
            let refs: Vec<&Array> = arrays.values().collect();
            crate::eval(&refs)?;
        }

        let config = GemmaEncoderConfig {
            hidden_size,
            num_layers,
            num_heads,
            num_kv_heads,
            head_dim,
            intermediate_size,
            vocab_size,
            max_position_embeddings,
            pad_token_id,
            rms_norm_eps,
            sliding_window,
            sliding_window_pattern: 6,
            rope_theta_global,
            rope_theta_swa,
            query_pre_attn_scalar: head_dim as f32,
            default_pooling,
            normalize_by_default: true,
            quantization: None,
        };
        Self::from_weights(config, &Weights::from_parts(arrays, quantised), g.device(), false)
    }

    fn from_weights(
        config: GemmaEncoderConfig,
        w: &Weights,
        device: Device,
        add_one_to_norms: bool,
    ) -> Result<GemmaEncoderModel> {
        let g = config.quantization.as_ref();
        let p = if w.contains("model.embed_tokens.weight") { "model." } else { "" };
        let lin = |name: &str| Linear::load(w, name, g);
        let load_norm = |name: &str| -> Result<Array> {
            let arr = w.get(name)?;
            if add_one_to_norms {
                let one = Array::scalar(1.0_f32, device)?.try_astype(arr.dtype())?;
                arr.try_binary(&one, BinaryOp::Add)
            } else {
                Ok(arr)
            }
        };

        let word_embeddings = Embedding(lin(&format!("{p}embed_tokens"))?, false);
        let mut layers = Vec::with_capacity(config.num_layers);
        for i in 0..config.num_layers {
            let lp = format!("{p}layers.{i}");
            let is_global = config.sliding_window_pattern == 0
                || (i + 1).is_multiple_of(config.sliding_window_pattern);
            let qkv = Projections::new(vec![
                lin(&format!("{lp}.self_attn.q_proj"))?,
                lin(&format!("{lp}.self_attn.k_proj"))?,
                lin(&format!("{lp}.self_attn.v_proj"))?,
            ])?;
            layers.push(GemmaEncoderLayer {
                attn_norm: load_norm(&format!("{lp}.input_layernorm.weight"))?,
                qkv,
                q_norm: load_norm(&format!("{lp}.self_attn.q_norm.weight"))?,
                k_norm: load_norm(&format!("{lp}.self_attn.k_norm.weight"))?,
                o: lin(&format!("{lp}.self_attn.o_proj"))?,
                post_attention_norm: load_norm(&format!("{lp}.post_attention_layernorm.weight"))?,
                ffn_norm: load_norm(&format!("{lp}.pre_feedforward_layernorm.weight"))?,
                gate: lin(&format!("{lp}.mlp.gate_proj"))?,
                up: lin(&format!("{lp}.mlp.up_proj"))?,
                down: lin(&format!("{lp}.mlp.down_proj"))?,
                post_ffw_norm: load_norm(&format!("{lp}.post_feedforward_layernorm.weight"))?,
                is_global,
            });
        }
        let output_norm = load_norm(&format!("{p}norm.weight"))?;
        let mut dense_head = Vec::new();
        for k in 2..=4 {
            let name = format!("dense_{k}");
            if w.contains(&format!("{name}.weight")) {
                dense_head.push(lin(&name)?);
            }
        }
        Ok(GemmaEncoderModel {
            config,
            word_embeddings,
            layers,
            output_norm,
            dense_head,
            device,
            matmul_impl: MatmulImpl::Exact,
            exec_mode: ExecMode::Exact,
        })
    }

    pub fn forward(&self, tokens: &[u32]) -> Result<Array> {
        if tokens.is_empty() {
            return Err(Error::InvalidArgument("GemmaEncoderModel::forward needs at least one token".into()));
        }
        let y = self.encode_hidden(tokens, 1, None)?;
        y.try_reshape(&[tokens.len(), self.config.hidden_size])
    }

    pub fn forward_batch(&self, sequences: &[&[u32]], pad_id: u32) -> Result<(Array, Vec<usize>)> {
        if sequences.is_empty() || sequences.iter().any(|s| s.is_empty()) {
            return Err(Error::InvalidArgument("GemmaEncoderModel::forward_batch needs non-empty sequences".into()));
        }
        let b = sequences.len();
        let lengths: Vec<usize> = sequences.iter().map(|s| s.len()).collect();
        let t_max = lengths.iter().copied().max().unwrap_or(0);
        let all_equal = lengths.iter().all(|&l| l == t_max);
        let mut flat = Vec::with_capacity(b * t_max);
        for s in sequences {
            flat.extend_from_slice(s);
            flat.resize(flat.len() + (t_max - s.len()), pad_id);
        }
        let key_mask = if all_equal {
            None
        } else {
            let mut m = Vec::with_capacity(b * t_max);
            for &len in &lengths {
                m.extend(std::iter::repeat_n(0.0_f32, len));
                m.extend(std::iter::repeat_n(f32::NEG_INFINITY, t_max - len));
            }
            Some(Array::from_slice(&m, &[b, 1, 1, t_max], self.device)?)
        };
        let h = self.encode_hidden(&flat, b, key_mask.as_ref())?;
        Ok((h, lengths))
    }

    pub fn embed(
        &self,
        tokens: &[u32],
        pooling: Option<Pooling>,
        dim: Option<usize>,
        normalize: bool,
    ) -> Result<Array> {
        let h = self.forward(tokens)?;
        pool_and_project(
            &h,
            tokens.len(),
            self.config.hidden_size,
            pooling.unwrap_or(self.config.default_pooling),
            &self.dense_head,
            self.effective_matmul(),
            dim,
            normalize,
        )
    }

    pub fn embed_batch(
        &self,
        sequences: &[&[u32]],
        pad_id: u32,
        pooling: Option<Pooling>,
        dim: Option<usize>,
        normalize: bool,
    ) -> Result<Array> {
        let mode = pooling.unwrap_or(self.config.default_pooling);
        let (h, lengths) = self.forward_batch(sequences, pad_id)?;
        pool_and_project_batch(
            &h,
            &lengths,
            self.config.hidden_size,
            mode,
            &self.dense_head,
            self.effective_matmul(),
            dim,
            normalize,
        )
    }

    fn encode_hidden(&self, tokens: &[u32], b: usize, key_mask: Option<&Array>) -> Result<Array> {
        let c = &self.config;
        let t = tokens.len() / b;
        let dev = self.device;
        let mm = self.effective_matmul();

        let mut x = self.word_embeddings.forward(tokens, dev)?.try_reshape(&[b, t, c.hidden_size])?;
        let emb_scale = Array::scalar((c.hidden_size as f32).sqrt(), dev)?.try_astype(x.dtype())?;
        x = x.try_binary(&emb_scale, BinaryOp::Mul)?;

        let rope_global = crate::rope::scaled_tables(
            0,
            t,
            c.head_dim,
            c.rope_theta_global,
            &crate::rope::Scaling::None,
            t as u64,
            dev,
        )?;
        let rope_swa = crate::rope::scaled_tables(
            0,
            t,
            c.head_dim,
            c.rope_theta_swa,
            &crate::rope::Scaling::None,
            t as u64,
            dev,
        )?;
        let attn_scale = 1.0 / c.query_pre_attn_scalar.sqrt();
        // HF bidirectional Gemma 3 masks |i - j| < sliding_window / 2 + 1 (its config rewrites the
        // window to `sw // 2 + 1`, exclusive); the GGUF reference's symmetric window is the same.
        let swa_half = u32::try_from(c.sliding_window / 2)
            .map_err(|_| Error::InvalidArgument(format!("sliding_window {} too large", c.sliding_window)))?;

        for layer in &self.layers {
            let h = x.try_rms_norm(&layer.attn_norm, c.rms_norm_eps)?;
            let qkv = layer.qkv.forward_with(&h, mm)?;
            let [yq, yk, yv] = qkv.as_slice() else {
                return Err(Error::Internal("GemmaEncoderLayer qkv must yield 3 projections".into()));
            };
            let q = yq
                .try_reshape(&[b, t, c.num_heads, c.head_dim])?
                .try_rms_norm(&layer.q_norm, c.rms_norm_eps)?
                .try_transpose(&[0, 2, 1, 3])?;
            let k = yk
                .try_reshape(&[b, t, c.num_kv_heads, c.head_dim])?
                .try_rms_norm(&layer.k_norm, c.rms_norm_eps)?
                .try_transpose(&[0, 2, 1, 3])?;
            let v = yv
                .try_reshape(&[b, t, c.num_kv_heads, c.head_dim])?
                .try_transpose(&[0, 2, 1, 3])?;

            let (cos, sin) = if layer.is_global { &rope_global } else { &rope_swa };
            let q = q.try_rope(cos, sin, false)?;
            let k = k.try_rope(cos, sin, false)?;

            let mask = if layer.is_global || c.sliding_window == 0 {
                AttnMask::None
            } else {
                AttnMask::BidirectionalWindow { half_window: swa_half }
            };
            let attn_out = bidirectional_attention_with(&q, &k, &v, attn_scale, mask, None, key_mask, self.exec_mode)?;
            let merged = attn_out
                .try_transpose(&[0, 2, 1, 3])?
                .try_reshape(&[b, t, c.num_heads * c.head_dim])?;
            let o = layer.o.forward_with(&merged, mm)?;
            let o_norm = o.try_rms_norm(&layer.post_attention_norm, c.rms_norm_eps)?;
            let u = x.try_binary(&o_norm, BinaryOp::Add)?;

            let fh = u.try_rms_norm(&layer.ffn_norm, c.rms_norm_eps)?;
            let gate = layer.gate.forward_with(&fh, mm)?;
            let up = layer.up.forward_with(&fh, mm)?;
            let act = crate::gemma4::geglu(&gate, &up)?;
            let down = layer.down.forward_with(&act, mm)?;
            let down_norm = down.try_rms_norm(&layer.post_ffw_norm, c.rms_norm_eps)?;
            x = u.try_binary(&down_norm, BinaryOp::Add)?;
        }

        x.try_rms_norm(&self.output_norm, c.rms_norm_eps)
    }
}

fn gguf_gemma_embed_name(gguf: &str, layers: usize) -> Option<String> {
    let (base, suffix) = gguf.rsplit_once('.')?;
    if suffix != "weight" && suffix != "bias" {
        return None;
    }
    match base {
        "token_embd" => return Some(format!("embed_tokens.{suffix}")),
        "output_norm" => return Some(format!("norm.{suffix}")),
        "dense_2" | "dense_3" | "dense_4" => return Some(format!("{base}.{suffix}")),
        _ => {}
    }
    let rest = base.strip_prefix("blk.")?;
    let (l_str, part) = rest.split_once('.')?;
    let i = l_str.parse::<usize>().ok().filter(|&i| i < layers && l_str == i.to_string())?;
    let m = match part {
        "attn_norm" => "input_layernorm",
        "attn_q" => "self_attn.q_proj",
        "attn_k" => "self_attn.k_proj",
        "attn_v" => "self_attn.v_proj",
        "attn_q_norm" => "self_attn.q_norm",
        "attn_k_norm" => "self_attn.k_norm",
        "attn_output" => "self_attn.o_proj",
        "post_attention_norm" => "post_attention_layernorm",
        "ffn_norm" => "pre_feedforward_layernorm",
        "ffn_gate" => "mlp.gate_proj",
        "ffn_up" => "mlp.up_proj",
        "ffn_down" => "mlp.down_proj",
        "post_ffw_norm" => "post_feedforward_layernorm",
        _ => return None,
    };
    Some(format!("layers.{i}.{m}.{suffix}"))
}
