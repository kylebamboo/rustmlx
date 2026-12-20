//! SafeTensors loader for [`BertModel`] (`config.json` + weights, any supported family).

use super::config::discover_sentence_transformers;
use super::{BertArch, BertConfig, BertFfn, BertLayer, BertModel, EncoderNorm, LayerNorm};
use crate::json;
use crate::nn::{Embedding, Linear, Projections, Weights};
use crate::{Array, Device, Error, MatmulImpl, Result};
use std::path::Path;

impl BertModel {
    /// Load a Hugging Face / SentenceTransformers / MLX encoder directory.
    pub fn load(dir: impl AsRef<Path>, device: Device) -> Result<BertModel> {
        let dir = dir.as_ref();
        let cfg_path = dir.join("config.json");
        let text = std::fs::read(&cfg_path).map_err(|e| Error::Io(format!("{}: {e}", cfg_path.display())))?;
        let mut config = BertConfig::from_json(&json::parse_bytes(&text)?)?;
        let dense_head = discover_sentence_transformers(
            dir,
            &mut config.default_pooling,
            &mut config.normalize_by_default,
            device,
        )?;
        let w = Weights::open_dir(dir, device)?;
        let mut model = Self::from_weights(config, &w, device)?;
        if model.dense_head.is_empty() {
            model.dense_head = dense_head;
        }
        Ok(model)
    }

    /// Build a [`BertModel`] from pre-opened [`Weights`] (SafeTensors or GGUF-mapped names).
    pub fn from_weights(config: BertConfig, w: &Weights, device: Device) -> Result<BertModel> {
        let g = config.quantization.as_ref();
        let p = if w.contains("bert.embeddings.word_embeddings.weight") {
            "bert."
        } else if w.contains("roberta.embeddings.word_embeddings.weight") {
            "roberta."
        } else if w.contains("model.embeddings.tok_embeddings.weight")
            || w.contains("model.embed_tokens.weight")
            || w.contains("model.encoder.weight")
        {
            "model."
        } else {
            ""
        };
        let load_ln = |base: &str, allow_no_bias: bool| -> Result<EncoderNorm> {
            let wn = format!("{base}.weight");
            let bn = format!("{base}.bias");
            let (weight, bias) = if w.contains(&wn) {
                let wt = w.get(&wn)?;
                let bs = if w.contains(&bn) {
                    w.get(&bn)?
                } else if allow_no_bias {
                    Array::from_slice(&vec![0.0_f32; config.hidden_size], &[config.hidden_size], device)?
                        .try_astype(wt.dtype())?
                } else {
                    return Err(Error::Format(format!("missing LayerNorm bias {bn:?}")));
                };
                (wt, bs)
            } else {
                (w.get(&format!("{base}.gamma"))?, w.get(&format!("{base}.beta"))?)
            };
            if weight.shape() != [config.hidden_size] || bias.shape() != [config.hidden_size] {
                return Err(Error::Format(format!(
                    "{base} has shapes {:?}/{:?}, expected [{}]",
                    weight.shape(),
                    bias.shape(),
                    config.hidden_size
                )));
            }
            Ok(EncoderNorm::LayerNorm(LayerNorm { weight, bias, eps: config.layer_norm_eps }))
        };
        let load_rms = |base: &str| -> Result<EncoderNorm> {
            let weight = w.get(&format!("{base}.weight"))?;
            if weight.shape() != [config.hidden_size] {
                return Err(Error::Format(format!(
                    "{base}.weight has shape {:?}, expected [{}]",
                    weight.shape(),
                    config.hidden_size
                )));
            }
            Ok(EncoderNorm::RmsNorm { weight, eps: config.layer_norm_eps })
        };
        let lin = |name: &str| Linear::load(w, name, g);

        let emb_name = match config.arch {
            BertArch::ModernBert => format!("{p}embeddings.tok_embeddings"),
            BertArch::NeoBert => {
                if w.contains(&format!("{p}encoder.weight")) {
                    format!("{p}encoder")
                } else {
                    format!("{p}embeddings.word_embeddings")
                }
            }
            BertArch::EuroBert => format!("{p}embed_tokens"),
            _ => format!("{p}embeddings.word_embeddings"),
        };
        let word_embeddings = Embedding(lin(&emb_name)?, false);
        if word_embeddings.linear().out_features() != config.vocab_size
            || word_embeddings.linear().in_features() != config.hidden_size
        {
            return Err(Error::Format(format!(
                "word_embeddings is [{}, {}], expected [{}, {}]",
                word_embeddings.linear().out_features(),
                word_embeddings.linear().in_features(),
                config.vocab_size,
                config.hidden_size
            )));
        }

        let position_embeddings = match config.arch {
            BertArch::Bert | BertArch::Roberta => {
                let pe = w.get(&format!("{p}embeddings.position_embeddings.weight"))?;
                if pe.shape() != [config.max_position_embeddings, config.hidden_size] {
                    return Err(Error::Format(format!(
                        "position_embeddings is {:?}, expected [{}, {}]",
                        pe.shape(),
                        config.max_position_embeddings,
                        config.hidden_size
                    )));
                }
                Some(pe)
            }
            _ => None,
        };

        let tt_name = format!("{p}embeddings.token_type_embeddings.weight");
        let token_type_embeddings = if config.type_vocab_size > 0 && w.contains(&tt_name) {
            let mut tt = w.get(&tt_name)?;
            if config.type_vocab_size == 1 && tt.shape() == [config.hidden_size] {
                // one token type in a padded (llama.cpp 1.2.0) GGUF: [hidden, 1, 1, 1] reads as [hidden]
                tt = tt.try_reshape(&[1, config.hidden_size])?;
            }
            if tt.shape() != [config.type_vocab_size, config.hidden_size] {
                return Err(Error::Format(format!(
                    "token_type_embeddings is {:?}, expected [{}, {}]",
                    tt.shape(),
                    config.type_vocab_size,
                    config.hidden_size
                )));
            }
            Some(tt)
        } else {
            None
        };

        let embed_norm = match config.arch {
            BertArch::Bert | BertArch::Roberta | BertArch::JinaBertV2 => {
                Some(load_ln(&format!("{p}embeddings.LayerNorm"), false)?)
            }
            BertArch::NomicBert => {
                if w.contains(&format!("{p}emb_ln.weight")) || w.contains(&format!("{p}emb_ln.gamma")) {
                    Some(load_ln(&format!("{p}emb_ln"), false)?)
                } else {
                    Some(load_ln(&format!("{p}embeddings.LayerNorm"), false)?)
                }
            }
            BertArch::ModernBert => Some(load_ln(&format!("{p}embeddings.norm"), true)?),
            BertArch::NeoBert | BertArch::EuroBert => None,
        };

        let q_dim = config.num_heads * config.head_dim;
        let kv_dim = config.num_kv_heads * config.head_dim;
        let mut layers = Vec::with_capacity(config.num_layers);
        for i in 0..config.num_layers {
            let layer = match config.arch {
                BertArch::Bert | BertArch::Roberta => {
                    let lp = format!("{p}encoder.layer.{i}");
                    let qkv_fused = format!("{lp}.attention.self.qkv");
                    let qkv = if w.contains(&format!("{qkv_fused}.weight")) {
                        let l_qkv = lin(&qkv_fused)?;
                        if l_qkv.in_features() != config.hidden_size || l_qkv.out_features() != q_dim + 2 * kv_dim {
                            return Err(Error::Format(format!("{qkv_fused} has invalid shape")));
                        }
                        Projections::Fused { layer: l_qkv, sizes: vec![q_dim, kv_dim, kv_dim] }
                    } else {
                        Projections::new(vec![
                            lin(&format!("{lp}.attention.self.query"))?,
                            lin(&format!("{lp}.attention.self.key"))?,
                            lin(&format!("{lp}.attention.self.value"))?,
                        ])?
                    };
                    BertLayer {
                        qkv,
                        qkv_per_head: false,
                        o: lin(&format!("{lp}.attention.output.dense"))?,
                        attn_norm: Some(load_ln(&format!("{lp}.attention.output.LayerNorm"), false)?),
                        ffn: BertFfn::Gelu {
                            up: lin(&format!("{lp}.intermediate.dense"))?,
                            down: lin(&format!("{lp}.output.dense"))?,
                            kind: config.gelu,
                        },
                        ffn_norm: load_ln(&format!("{lp}.output.LayerNorm"), false)?,
                    }
                }
                BertArch::JinaBertV2 => {
                    let lp = format!("{p}encoder.layer.{i}");
                    let qkv = Projections::new(vec![
                        lin(&format!("{lp}.attention.self.query"))?,
                        lin(&format!("{lp}.attention.self.key"))?,
                        lin(&format!("{lp}.attention.self.value"))?,
                    ])?;
                    BertLayer {
                        qkv,
                        qkv_per_head: false,
                        o: lin(&format!("{lp}.attention.output.dense"))?,
                        attn_norm: Some(load_ln(&format!("{lp}.attention.output.LayerNorm"), false)?),
                        ffn: BertFfn::GeGlu {
                            gate_up: jina_gated_layers(w, &lp, g)?,
                            down: lin(&format!("{lp}.mlp.wo"))?,
                            kind: config.gelu,
                            // JinaBertGLUMLP: act(h[..., :I]) * h[..., I:] (first half activated)
                            gate_first: true,
                        },
                        ffn_norm: load_ln(&format!("{lp}.mlp.layernorm"), false)?,
                    }
                }
                BertArch::NomicBert => {
                    let lp = format!("{p}encoder.layers.{i}");
                    let wqkv_name = format!("{lp}.attn.Wqkv");
                    let qkv = if w.contains(&format!("{wqkv_name}.weight")) {
                        let l_qkv = lin(&wqkv_name)?;
                        if l_qkv.in_features() != config.hidden_size || l_qkv.out_features() != q_dim + 2 * kv_dim {
                            return Err(Error::Format(format!("{wqkv_name} has invalid shape")));
                        }
                        Projections::Fused { layer: l_qkv, sizes: vec![q_dim, kv_dim, kv_dim] }
                    } else {
                        Projections::new(vec![
                            lin(&format!("{lp}.attn.q_proj"))?,
                            lin(&format!("{lp}.attn.k_proj"))?,
                            lin(&format!("{lp}.attn.v_proj"))?,
                        ])?
                    };
                    BertLayer {
                        qkv,
                        qkv_per_head: false,
                        o: lin(&format!("{lp}.attn.out_proj"))?,
                        attn_norm: Some(load_ln(&format!("{lp}.norm1"), false)?),
                        ffn: BertFfn::SwiGlu {
                            gate: lin(&format!("{lp}.mlp.fc12"))?,
                            up: lin(&format!("{lp}.mlp.fc11"))?,
                            down: lin(&format!("{lp}.mlp.fc2"))?,
                        },
                        ffn_norm: load_ln(&format!("{lp}.norm2"), false)?,
                    }
                }
                BertArch::ModernBert => {
                    let lp = format!("{p}layers.{i}");
                    let wqkv = lin(&format!("{lp}.attn.Wqkv"))?;
                    if wqkv.in_features() != config.hidden_size || wqkv.out_features() != q_dim + 2 * kv_dim {
                        return Err(Error::Format(format!("{lp}.attn.Wqkv has invalid shape")));
                    }
                    let attn_norm = if w.contains(&format!("{lp}.attn_norm.weight")) {
                        Some(load_ln(&format!("{lp}.attn_norm"), true)?)
                    } else {
                        None
                    };
                    BertLayer {
                        qkv: Projections::Fused { layer: wqkv, sizes: vec![q_dim, kv_dim, kv_dim] },
                        qkv_per_head: false,
                        o: lin(&format!("{lp}.attn.Wo"))?,
                        attn_norm,
                        ffn: BertFfn::GeGlu {
                            gate_up: lin(&format!("{lp}.mlp.Wi"))?,
                            down: lin(&format!("{lp}.mlp.Wo"))?,
                            kind: config.gelu,
                            gate_first: true, // ModernBertMLP: input, gate = chunk(2); gelu(input) * gate
                        },
                        ffn_norm: load_ln(&format!("{lp}.mlp_norm"), true)?,
                    }
                }
                BertArch::NeoBert => {
                    let lp = format!("{p}transformer_encoder.{i}");
                    let wqkv = lin(&format!("{lp}.qkv"))?;
                    if config.num_kv_heads != config.num_heads
                        || wqkv.in_features() != config.hidden_size
                        || wqkv.out_features() != 3 * q_dim
                    {
                        return Err(Error::Format(format!("{lp}.qkv has invalid shape")));
                    }
                    // xformers SwiGLU: w12 = [w1; w2] fused (or w1 / w2 apart), silu(w1 x) * w2 x, w3 out
                    let ffn = if w.contains(&format!("{lp}.ffn.w12.weight")) {
                        BertFfn::SwiGluFused {
                            gate_up: lin(&format!("{lp}.ffn.w12"))?,
                            down: lin(&format!("{lp}.ffn.w3"))?,
                        }
                    } else {
                        BertFfn::SwiGlu {
                            gate: lin(&format!("{lp}.ffn.w1"))?,
                            up: lin(&format!("{lp}.ffn.w2"))?,
                            down: lin(&format!("{lp}.ffn.w3"))?,
                        }
                    };
                    BertLayer {
                        qkv: Projections::Fused { layer: wqkv, sizes: vec![3 * q_dim] },
                        qkv_per_head: true,
                        o: lin(&format!("{lp}.wo"))?,
                        attn_norm: Some(load_rms(&format!("{lp}.attention_norm"))?),
                        ffn,
                        ffn_norm: load_rms(&format!("{lp}.ffn_norm"))?,
                    }
                }
                BertArch::EuroBert => {
                    let lp = format!("{p}layers.{i}");
                    let qkv = Projections::new(vec![
                        lin(&format!("{lp}.self_attn.q_proj"))?,
                        lin(&format!("{lp}.self_attn.k_proj"))?,
                        lin(&format!("{lp}.self_attn.v_proj"))?,
                    ])?;
                    BertLayer {
                        qkv,
                        qkv_per_head: false,
                        o: lin(&format!("{lp}.self_attn.o_proj"))?,
                        attn_norm: Some(load_rms(&format!("{lp}.input_layernorm"))?),
                        ffn: BertFfn::SwiGlu {
                            gate: lin(&format!("{lp}.mlp.gate_proj"))?,
                            up: lin(&format!("{lp}.mlp.up_proj"))?,
                            down: lin(&format!("{lp}.mlp.down_proj"))?,
                        },
                        ffn_norm: load_rms(&format!("{lp}.post_attention_layernorm"))?,
                    }
                }
            };
            layers.push(layer);
        }

        let final_norm = match config.arch {
            BertArch::ModernBert => Some(load_ln(&format!("{p}final_norm"), true)?),
            BertArch::NeoBert => Some(load_rms(&format!("{p}layer_norm"))?),
            BertArch::EuroBert => Some(load_rms(&format!("{p}norm"))?),
            _ => None,
        };

        let mut dense_head = Vec::new();
        for k in 2..=4 {
            let name = format!("dense_{k}");
            if w.contains(&format!("{name}.weight")) {
                dense_head.push(lin(&name)?);
            }
        }
        Ok(BertModel {
            config,
            word_embeddings,
            position_embeddings,
            token_type_embeddings,
            embed_norm,
            layers,
            final_norm,
            dense_head,
            device,
            matmul_impl: MatmulImpl::Exact,
            exec_mode: crate::ExecMode::Exact,
        })
    }

}

/// Jina-v2's fused `[2 * I, D]` `mlp.gated_layers`, or its two halves from a split GGUF
/// (`ffn_gate` = activated first half, `ffn_up` = second half) concatenated in that order.
fn jina_gated_layers(w: &Weights, lp: &str, g: Option<&crate::nn::Quantization>) -> Result<Linear> {
    let fused = format!("{lp}.mlp.gated_layers");
    if w.contains(&format!("{fused}.weight")) {
        return Linear::load(w, &fused, g);
    }
    let gate = Linear::load(w, &format!("{lp}.mlp.gated_layers_gate"), g)?;
    let up = Linear::load(w, &format!("{lp}.mlp.gated_layers_up"), g)?;
    Linear::fuse(&[&gate, &up])?
        .ok_or_else(|| Error::Unsupported(format!("{lp}: ffn_gate and ffn_up have different formats and cannot be fused")))
}
