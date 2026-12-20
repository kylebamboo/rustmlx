//! GGUF loader for [`BertModel`] (`bert`, `roberta` / `xlm-roberta`, `nomic-bert`, `jina-bert-v2`).

use super::{BertArch, BertConfig, BertModel, GeluKind, Pooling};
use crate::gguf::{Gguf, SUPPORTED_QUANT, Value};
use crate::nn::Weights;
use crate::{Array, Dtype, Error, GgufFormat, GgufWeight, Result};
use std::collections::HashMap;

fn md_err(m: impl std::fmt::Display) -> Error {
    Error::Format(format!("GGUF encoder metadata: {m}"))
}

impl BertModel {
    /// Load a `bert`, `roberta`, `xlm-roberta`, `nomic-bert`, or `jina-bert-v2` encoder from GGUF.
    pub fn from_gguf(g: &Gguf) -> Result<BertModel> {
        let arch_name = g
            .get("general.architecture")
            .and_then(Value::as_str)
            .ok_or_else(|| md_err("missing general.architecture"))?;
        let arch = match arch_name {
            "bert" => BertArch::Bert,
            "roberta" | "xlm-roberta" => BertArch::Roberta,
            "nomic-bert" => BertArch::NomicBert,
            "jina-bert-v2" => BertArch::JinaBertV2,
            other => {
                return Err(Error::Unsupported(format!(
                    "BertModel::from_gguf does not support architecture {other:?}"
                )));
            }
        };
        let usize_k = |s: &str| -> Result<Option<usize>> {
            let key = format!("{arch_name}.{s}");
            match g.get(&key) {
                None => Ok(None),
                Some(v) => v
                    .as_u64()
                    .and_then(|x| usize::try_from(x).ok())
                    .map(Some)
                    .ok_or_else(|| md_err(format!("{key} must be a non-negative integer"))),
            }
        };
        let need_k = |s: &str| {
            usize_k(s)?
                .filter(|&x| x > 0)
                .ok_or_else(|| md_err(format!("missing {arch_name}.{s}")))
        };
        let hidden_size = need_k("embedding_length")?;
        let num_layers = need_k("block_count")?;
        let num_heads = need_k("attention.head_count")?;
        let num_kv_heads = usize_k("attention.head_count_kv")?.unwrap_or(num_heads);
        if !hidden_size.is_multiple_of(num_heads)
            || num_kv_heads == 0
            || !num_heads.is_multiple_of(num_kv_heads)
        {
            return Err(md_err("invalid head_count / head_count_kv / embedding_length"));
        }
        let head_dim = usize_k("attention.key_length")?.unwrap_or(hidden_size / num_heads);
        let intermediate_size = need_k("feed_forward_length")?;
        let max_position_embeddings = need_k("context_length")?;
        let eps_key = format!("{arch_name}.attention.layer_norm_epsilon");
        let layer_norm_eps = g
            .get(&eps_key)
            .and_then(Value::as_f64)
            .ok_or_else(|| md_err(format!("missing {eps_key}")))? as f32;
        if g.get(&format!("{arch_name}.attention.causal")).and_then(Value::as_bool) == Some(true) {
            return Err(Error::Unsupported(format!("{arch_name}.attention.causal = true")));
        }

        let emb_info = g
            .info("token_embd.weight")
            .ok_or_else(|| Error::Format("GGUF encoder: missing token_embd.weight".into()))?;
        let vocab_size = usize_k("vocab_size")?
            .or_else(|| emb_info.dims.get(1).copied())
            .ok_or_else(|| md_err("cannot determine vocab_size"))?;
        let type_vocab_size = g
            .get("tokenizer.ggml.token_type_count")
            .and_then(Value::as_u64)
            .and_then(|x| usize::try_from(x).ok())
            .or_else(|| g.info("token_types.weight").and_then(|t| t.shape().first().copied()))
            .unwrap_or(0);
        let pad_token_id = g
            .get("tokenizer.ggml.padding_token_id")
            .and_then(Value::as_u64)
            .and_then(|x| u32::try_from(x).ok())
            .unwrap_or(if arch == BertArch::Roberta { 1 } else { 0 });
        let pos_id_offset = if arch == BertArch::Roberta {
            pad_token_id as usize + 1
        } else {
            0
        };

        let default_pooling = match g.get(&format!("{arch_name}.pooling_type")).and_then(Value::as_u64) {
            Some(0) => Pooling::None,
            Some(1) => Pooling::Mean,
            Some(2) => Pooling::Cls,
            Some(3) => Pooling::Last,
            Some(other) => return Err(Error::Unsupported(format!("{arch_name}.pooling_type = {other}"))),
            None => match arch {
                BertArch::Bert | BertArch::Roberta => Pooling::Cls,
                _ => Pooling::Mean,
            },
        };

        let (rotary_dim, rope_theta) = if arch == BertArch::NomicBert {
            let rd = usize_k("rope.dimension_count")?.unwrap_or(head_dim);
            if rd == 0 || !rd.is_multiple_of(2) || rd > head_dim {
                return Err(md_err(format!("invalid rope.dimension_count {rd} for head_dim {head_dim}")));
            }
            let theta = g
                .get(&format!("{arch_name}.rope.freq_base"))
                .and_then(Value::as_f64)
                .unwrap_or(10_000.0);
            if let Some(st) = g.get(&format!("{arch_name}.rope.scaling.type")).and_then(Value::as_str)
                && st != "none"
            {
                return Err(Error::Unsupported(format!("GGUF {arch_name} rope.scaling.type = {st:?}")));
            }
            (rd, theta)
        } else {
            (0, 10_000.0)
        };

        let act = emb_info.ty.dtype().unwrap_or(Dtype::F32);
        let mut arrays: HashMap<String, Array> = HashMap::new();
        let mut quantised: HashMap<String, GgufWeight> = HashMap::new();
        // Jina-v2: the converter writes the fused `gated_layers` as `ffn_up`; older files split it
        // into `ffn_gate` (first, activated half) and `ffn_up` (second half)
        let split_gate = g.tensors().iter().any(|t| t.name.starts_with("blk.") && t.name.ends_with(".ffn_gate.weight"));
        for t in g.tensors() {
            if t.name.starts_with("cls.") {
                continue;
            }
            let Some(hf) = gguf_bert_hf_name(arch, &t.name, num_layers, split_gate) else {
                return Err(Error::Unsupported(format!(
                    "GGUF {arch_name} tensor {:?} has no counterpart in BertModel",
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
        let max_pos = if let Some(pe) = arrays.get("embeddings.position_embeddings.weight") {
            pe.shape()[0]
        } else {
            max_position_embeddings
        };
        let config = BertConfig {
            arch,
            hidden_size,
            num_layers,
            num_heads,
            num_kv_heads,
            head_dim,
            intermediate_size,
            vocab_size,
            max_position_embeddings: max_pos,
            type_vocab_size,
            pad_token_id,
            pos_id_offset,
            layer_norm_eps,
            pre_norm: false,
            gelu: GeluKind::Tanh,
            rotary_dim,
            rope_theta,
            local_rope_theta: None,
            global_attn_every_n_layers: 0,
            local_attention: 0,
            rope_scaling: crate::rope::Scaling::None,
            rope_interleaved: false,
            default_pooling,
            normalize_by_default: true,
            quantization: None,
        };
        Self::from_weights(config, &Weights::from_parts(arrays, quantised), g.device())
    }
}

fn gguf_bert_hf_name(arch: BertArch, gguf: &str, layers: usize, split_gate: bool) -> Option<String> {
    let (base, suffix) = gguf.rsplit_once('.')?;
    if suffix != "weight" && suffix != "bias" {
        return None;
    }
    match base {
        "token_embd" => return Some(format!("embeddings.word_embeddings.{suffix}")),
        "position_embd" if matches!(arch, BertArch::Bert | BertArch::Roberta) => {
            return Some(format!("embeddings.position_embeddings.{suffix}"));
        }
        "token_types" => return Some(format!("embeddings.token_type_embeddings.{suffix}")),
        "token_embd_norm" => {
            return Some(match arch {
                BertArch::NomicBert => format!("emb_ln.{suffix}"),
                _ => format!("embeddings.LayerNorm.{suffix}"),
            });
        }
        "dense_2" | "dense_3" | "dense_4" => return Some(format!("{base}.{suffix}")),
        _ => {}
    }
    let rest = base.strip_prefix("blk.")?;
    let (l_str, part) = rest.split_once('.')?;
    let i = l_str.parse::<usize>().ok().filter(|&i| i < layers && l_str == i.to_string())?;
    match arch {
        BertArch::Bert | BertArch::Roberta => {
            let m = match part {
                "attn_qkv" => "attention.self.qkv",
                "attn_q" => "attention.self.query",
                "attn_k" => "attention.self.key",
                "attn_v" => "attention.self.value",
                "attn_output" => "attention.output.dense",
                "attn_output_norm" => "attention.output.LayerNorm",
                "ffn_up" => "intermediate.dense",
                "ffn_down" => "output.dense",
                "layer_output_norm" => "output.LayerNorm",
                _ => return None,
            };
            Some(format!("encoder.layer.{i}.{m}.{suffix}"))
        }
        BertArch::NomicBert => {
            let m = match part {
                "attn_qkv" => "attn.Wqkv",
                "attn_q" => "attn.q_proj",
                "attn_k" => "attn.k_proj",
                "attn_v" => "attn.v_proj",
                "attn_output" => "attn.out_proj",
                "attn_output_norm" => "norm1",
                "ffn_up" => "mlp.fc11",
                "ffn_gate" => "mlp.fc12",
                "ffn_down" => "mlp.fc2",
                "layer_output_norm" => "norm2",
                _ => return None,
            };
            Some(format!("encoder.layers.{i}.{m}.{suffix}"))
        }
        BertArch::JinaBertV2 => {
            let m = match part {
                "attn_q" => "attention.self.query",
                "attn_k" => "attention.self.key",
                "attn_v" => "attention.self.value",
                "attn_output" => "attention.output.dense",
                "attn_output_norm" => "attention.output.LayerNorm",
                "ffn_gate" if split_gate => "mlp.gated_layers_gate",
                "ffn_up" if split_gate => "mlp.gated_layers_up",
                "ffn_up" => "mlp.gated_layers",
                "ffn_down" => "mlp.wo",
                "layer_output_norm" => "mlp.layernorm",
                _ => return None,
            };
            Some(format!("encoder.layer.{i}.{m}.{suffix}"))
        }
        _ => None,
    }
}
