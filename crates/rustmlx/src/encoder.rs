//! Unified bidirectional encoder router (`EncoderModel`) supporting:
//! - BERT family (`bert`, `roberta`, `xlm-roberta`, `camembert`, `nomic-bert`, `jina-bert-v2`,
//!   `modernbert`, `neobert`, `eurobert`) via [`crate::bert::BertModel`],
//! - EmbeddingGemma (`gemma-embedding` / bidirectional `gemma3_text`),
//! - T5 encoder (`t5` / `t5encoder`).
//!
//! Provides a single auto-detecting loader (`EncoderModel::load`), tokenizer loader
//! (`EncoderModel::load_with_tokenizer`), and uniform embedding/hidden-state APIs for both the
//! `rustmlx embed` CLI and `rustmlx serve` (`/v1/embeddings`).

use crate::bert::{BertModel, Pooling};
use crate::gemma_embed::GemmaEncoderModel;
use crate::gguf::{Gguf, Value};
use crate::json::{self, Json};
use crate::t5::T5EncoderModel;
use crate::tokenizer::Tokenizer;
use crate::{Array, Device, Error, ExecMode, Result};
use std::path::Path;

/// Architecture-agnostic bidirectional encoder model.
pub enum EncoderModel {
    Bert(BertModel),
    Gemma(GemmaEncoderModel),
    T5(T5EncoderModel),
}

/// Detect whether `path` (a SafeTensors directory or `.gguf` file) is a supported bidirectional
/// encoder checkpoint (as opposed to a causal decoder).
pub fn is_encoder_path(path: impl AsRef<Path>) -> bool {
    let path = path.as_ref();
    if path.is_dir() {
        let cfg = path.join("config.json");
        let Ok(bytes) = std::fs::read(&cfg) else {
            return false;
        };
        let Ok(root) = json::parse_bytes(&bytes) else {
            return false;
        };
        let mt = root.get("model_type").and_then(Json::as_str).unwrap_or("");
        matches!(
            mt,
            "bert"
                | "roberta"
                | "xlm-roberta"
                | "camembert"
                | "nomic_bert"
                | "nomic-bert"
                | "jina_bert"
                | "jina-bert-v2"
                | "modernbert"
                | "neobert"
                | "eurobert"
                | "t5"
        ) || (mt == "gemma3_text"
            && root.get("use_bidirectional_attention").and_then(Json::as_bool) == Some(true))
    } else if path.extension().and_then(|s| s.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("gguf")) {
        let Ok(g) = Gguf::open_header_only(path, Device::Cpu) else {
            return false;
        };
        let arch = g
            .get("general.architecture")
            .and_then(Value::as_str)
            .unwrap_or("");
        matches!(
            arch,
            "bert"
                | "roberta"
                | "xlm-roberta"
                | "nomic-bert"
                | "jina-bert-v2"
                | "t5encoder"
                | "gemma-embedding"
        )
    } else {
        false
    }
}

impl EncoderModel {
    /// Load any supported encoder from a Hugging Face SafeTensors directory or a `.gguf` file.
    pub fn load(path: impl AsRef<Path>, device: Device) -> Result<EncoderModel> {
        let path = path.as_ref();
        if path.is_dir() {
            let cfg_path = path.join("config.json");
            let bytes = std::fs::read(&cfg_path)
                .map_err(|e| Error::Io(format!("{}: {e}", cfg_path.display())))?;
            let root = json::parse_bytes(&bytes)?;
            let mt = root
                .get("model_type")
                .and_then(Json::as_str)
                .ok_or_else(|| Error::Format("encoder config.json: missing string model_type".into()))?;
            match mt {
                "bert"
                | "roberta"
                | "xlm-roberta"
                | "camembert"
                | "nomic_bert"
                | "nomic-bert"
                | "jina_bert"
                | "jina-bert-v2"
                | "modernbert"
                | "neobert"
                | "eurobert" => Ok(EncoderModel::Bert(BertModel::load(path, device)?)),
                "t5" => Ok(EncoderModel::T5(T5EncoderModel::load(path, device)?)),
                "gemma3_text" => Ok(EncoderModel::Gemma(GemmaEncoderModel::load(path, device)?)),
                other => Err(Error::Unsupported(format!(
                    "EncoderModel::load does not support model_type {other:?}"
                ))),
            }
        } else {
            let g = Gguf::open(path, device)?;
            Self::from_gguf(&g)
        }
    }

    /// Load any supported encoder from an opened [`Gguf`] file.
    pub fn from_gguf(g: &Gguf) -> Result<EncoderModel> {
        let arch = g
            .get("general.architecture")
            .and_then(Value::as_str)
            .ok_or_else(|| Error::Format("GGUF encoder: missing general.architecture".into()))?;
        match arch {
            "bert" | "roberta" | "xlm-roberta" | "nomic-bert" | "jina-bert-v2" => {
                Ok(EncoderModel::Bert(BertModel::from_gguf(g)?))
            }
            "gemma-embedding" => Ok(EncoderModel::Gemma(GemmaEncoderModel::from_gguf(g)?)),
            "t5encoder" | "t5" => Ok(EncoderModel::T5(T5EncoderModel::from_gguf(g)?)),
            other => Err(Error::Unsupported(format!(
                "EncoderModel::from_gguf does not support architecture {other:?}"
            ))),
        }
    }

    /// Load both the encoder model and its paired [`Tokenizer`] from a SafeTensors dir or `.gguf`.
    pub fn load_with_tokenizer(path: impl AsRef<Path>, device: Device) -> Result<(EncoderModel, Tokenizer)> {
        let path = path.as_ref();
        if path.is_dir() {
            let model = Self::load(path, device)?;
            let tok = Tokenizer::from_file(path.join("tokenizer.json"))?;
            Ok((model, tok))
        } else {
            let g = Gguf::open(path, device)?;
            let tok = Tokenizer::from_gguf(&g)?;
            let model = Self::from_gguf(&g)?;
            Ok((model, tok))
        }
    }

    pub fn set_exec_mode(&mut self, mode: ExecMode) {
        match self {
            EncoderModel::Bert(m) => m.exec_mode = mode,
            EncoderModel::Gemma(m) => m.exec_mode = mode,
            EncoderModel::T5(m) => m.exec_mode = mode,
        }
    }

    pub fn device(&self) -> Device {
        match self {
            EncoderModel::Bert(m) => m.device,
            EncoderModel::Gemma(m) => m.device,
            EncoderModel::T5(m) => m.device,
        }
    }

    pub fn hidden_size(&self) -> usize {
        match self {
            EncoderModel::Bert(m) => m.config.hidden_size,
            EncoderModel::Gemma(m) => m.config.hidden_size,
            EncoderModel::T5(m) => m.config.d_model,
        }
    }

    pub fn embedding_dim(&self) -> usize {
        match self {
            EncoderModel::Bert(m) => m.embedding_dim(),
            EncoderModel::Gemma(m) => m.embedding_dim(),
            EncoderModel::T5(m) => m.embedding_dim(),
        }
    }

    pub fn max_seq_len(&self) -> usize {
        match self {
            EncoderModel::Bert(m) => {
                m.config.max_position_embeddings.saturating_sub(m.config.pos_id_offset)
            }
            EncoderModel::Gemma(m) => m.config.max_position_embeddings,
            EncoderModel::T5(m) => m.config.max_position_embeddings,
        }
    }

    /// Attention heads per layer.
    pub fn num_heads(&self) -> usize {
        match self {
            EncoderModel::Bert(m) => m.config.num_heads,
            EncoderModel::Gemma(m) => m.config.num_heads,
            EncoderModel::T5(m) => m.config.num_heads,
        }
    }

    /// Whether every forward materialises `F32` `[B, H, T, T]` attention scores (an additive
    /// bias: Jina-v2 ALiBi, T5 relative positions); other models do only for ragged batches.
    pub fn attention_always_unfused(&self) -> bool {
        match self {
            EncoderModel::Bert(m) => m.config.arch == crate::bert::BertArch::JinaBertV2,
            EncoderModel::Gemma(_) => false,
            EncoderModel::T5(_) => true,
        }
    }

    pub fn pad_token_id(&self) -> u32 {
        match self {
            EncoderModel::Bert(m) => m.config.pad_token_id,
            EncoderModel::Gemma(m) => m.config.pad_token_id,
            EncoderModel::T5(m) => m.config.pad_token_id,
        }
    }

    pub fn default_pooling(&self) -> Pooling {
        match self {
            EncoderModel::Bert(m) => m.config.default_pooling,
            EncoderModel::Gemma(m) => m.config.default_pooling,
            EncoderModel::T5(m) => m.config.default_pooling,
        }
    }

    pub fn normalize_by_default(&self) -> bool {
        match self {
            EncoderModel::Bert(m) => m.config.normalize_by_default,
            EncoderModel::Gemma(m) => m.config.normalize_by_default,
            EncoderModel::T5(m) => m.config.normalize_by_default,
        }
    }

    pub fn arch_name(&self) -> &'static str {
        match self {
            EncoderModel::Bert(m) => match m.config.arch {
                crate::bert::BertArch::Bert => "bert",
                crate::bert::BertArch::NomicBert => "nomic-bert",
                crate::bert::BertArch::Roberta => "roberta",
                crate::bert::BertArch::ModernBert => "modernbert",
                crate::bert::BertArch::JinaBertV2 => "jina-bert-v2",
                crate::bert::BertArch::NeoBert => "neobert",
                crate::bert::BertArch::EuroBert => "eurobert",
            },
            EncoderModel::Gemma(_) => "gemma-embedding",
            EncoderModel::T5(_) => "t5-encoder",
        }
    }

    /// Unpooled hidden states `[T, hidden_size]` for a single sequence.
    pub fn forward(&self, tokens: &[u32]) -> Result<Array> {
        match self {
            EncoderModel::Bert(m) => m.forward(tokens),
            EncoderModel::Gemma(m) => m.forward(tokens),
            EncoderModel::T5(m) => m.forward(tokens),
        }
    }

    /// Batched unpooled hidden states `[B, T_max, hidden_size]` with right padding.
    pub fn forward_batch(&self, sequences: &[&[u32]], pad_id: u32) -> Result<(Array, Vec<usize>)> {
        match self {
            EncoderModel::Bert(m) => m.forward_batch(sequences, pad_id),
            EncoderModel::Gemma(m) => m.forward_batch(sequences, pad_id),
            EncoderModel::T5(m) => m.forward_batch(sequences, pad_id),
        }
    }

    /// Pooled (and optionally truncated & L2-normalised) embedding `[D]` (or `[T, D]` for `Pooling::None`).
    pub fn embed(
        &self,
        tokens: &[u32],
        pooling: Option<Pooling>,
        dim: Option<usize>,
        normalize: Option<bool>,
    ) -> Result<Array> {
        let norm = normalize.unwrap_or_else(|| self.normalize_by_default());
        match self {
            EncoderModel::Bert(m) => m.embed_truncated(tokens, pooling, dim, norm),
            EncoderModel::Gemma(m) => m.embed(tokens, pooling, dim, norm),
            EncoderModel::T5(m) => m.embed(tokens, pooling, dim, norm),
        }
    }

    /// Batched sentence embeddings `[B, D_out]` over variable-length sequences.
    pub fn embed_batch(
        &self,
        sequences: &[&[u32]],
        pooling: Option<Pooling>,
        dim: Option<usize>,
        normalize: Option<bool>,
    ) -> Result<Array> {
        let norm = normalize.unwrap_or_else(|| self.normalize_by_default());
        let pad_id = self.pad_token_id();
        match self {
            EncoderModel::Bert(m) => m.embed_batch_truncated(sequences, pad_id, pooling, dim, norm),
            EncoderModel::Gemma(m) => m.embed_batch(sequences, pad_id, pooling, dim, norm),
            EncoderModel::T5(m) => m.embed_batch(sequences, pad_id, pooling, dim, norm),
        }
    }
}
