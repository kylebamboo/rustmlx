//! Bidirectional encoder models (`bert`, `roberta`, `xlm-roberta`, `nomic-bert`, `jina-bert-v2`,
//! `modernbert`, `neobert`, `eurobert`), pooling (`Cls`, `Mean`, `Last`, `None`), multi-stage
//! SentenceTransformers Dense projections, Matryoshka truncation, and L2 normalisation.
//!
//! See `docs/FP_CONTRACT_BERT.md` and `docs/FP_CONTRACT_ENCODERS.md`. Every forward pass is built
//! exclusively from Tier-2 primitives (`LayerNorm`, `RmsNorm`, `Linear`, `Projections`, `Rope`,
//! `Attention`, `SwiGlu`, and owned `erf`/`tanh` GELU graphs), so `GPU == CPU` is `0`-ULP
//! bit-identical on dense, MLX-quantised, and GGUF block-quantised checkpoints.

mod config;
mod forward;
mod gguf;
mod load;
pub(crate) mod ops;
pub(crate) use config::{discover_sentence_transformers, parse_quantization};
pub use ops::{erf_f32, gelu_erf_f32, l2_normalize_f32};
pub(crate) use ops::{bidirectional_attention, bidirectional_attention_with, pool_and_project, pool_and_project_batch};

use crate::nn::{Embedding, Linear, Projections};
use crate::{Array, Device, Error, MatmulImpl, Result};

/// Encoder architecture variant handled by [`BertModel`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum BertArch {
    /// Post-LayerNorm encoder with learned absolute position embeddings and GELU FFN
    /// (BERT, BGE, MiniLM, GTE-base).
    Bert,
    /// Post-LayerNorm encoder with Rotary Position Embeddings (RoPE) and SwiGLU FFN
    /// (`nomic-embed-text-v1`, `nomic-embed-text-v1.5`).
    NomicBert,
    /// RoBERTa / XLM-RoBERTa / BGE-M3 / CamemBERT: post-LayerNorm with learned absolute
    /// position embeddings offset by `pad_token_id + 1` (typically `+2`).
    Roberta,
    /// ModernBERT (`modernbert`): pre-LayerNorm (no bias), layer-0 identity attn norm, final norm,
    /// GeGLU FFN, alternating local bidirectional sliding-window attention + dual-theta RoPE.
    ModernBert,
    /// Jina-BERT v2 (`jina-bert-v2` / `position_embedding_type = "alibi"`): post-LayerNorm,
    /// bidirectional ALiBi additive attention bias, and GeGLU FFN.
    JinaBertV2,
    /// NeoBERT (`neobert`): pre-RMSNorm, per-head fused `qkv`, interleaved (adjacent-pair) RoPE,
    /// xformers SwiGLU FFN (`w12` / `w3`), bidirectional full attention.
    NeoBert,
    /// EuroBERT (`eurobert`): pre-RMSNorm, NeoX RoPE (GQA), SwiGLU FFN, bidirectional full attention.
    EuroBert,
}

/// GELU variant for GELU / GeGLU feed-forward blocks.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum GeluKind {
    /// Exact Gaussian error-function GELU (`0.5 * x * (1 + erf(x / sqrt(2)))`), PyTorch / HF
    /// `"hidden_act": "gelu"` default.
    Erf,
    /// `tanh`-approximated GELU (`0.5 * x * (1 + tanh(sqrt(2/pi) * x * (1 + 0.044715 * x^2)))`),
    /// HF `"gelu_new"` / `"gelu_pytorch_tanh"` and the GGUF reference's GELU feed-forward type.
    Tanh,
}

/// Sequence pooling mode producing fixed-size sentence embeddings from `[T, D]` token states.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Pooling {
    /// Unpooled per-token representations `[T, D]` (GGUF `pooling_type = 0`).
    None,
    /// Mean across valid (non-padding) tokens (GGUF `pooling_type = 1`; MiniLM, `nomic-bert`, ModernBERT).
    Mean,
    /// First token (`[CLS]`, index `0`; GGUF `pooling_type = 2`; BGE, standard BERT, BGE-M3).
    Cls,
    /// Last valid (non-padding) token (GGUF `pooling_type = 3`).
    Last,
}

impl Pooling {
    pub fn parse(s: &str) -> Result<Self> {
        if s.eq_ignore_ascii_case("mean") {
            Ok(Self::Mean)
        } else if s.eq_ignore_ascii_case("cls") {
            Ok(Self::Cls)
        } else if s.eq_ignore_ascii_case("last") || s.eq_ignore_ascii_case("eos") {
            Ok(Self::Last)
        } else if s.eq_ignore_ascii_case("none") {
            Ok(Self::None)
        } else {
            Err(Error::InvalidArgument(format!(
                "unsupported pooling {s:?} (expected \"mean\", \"cls\", \"last\", or \"none\")"
            )))
        }
    }
}

/// Hyper-parameters of a [`BertModel`].
#[derive(Clone, Debug, PartialEq)]
pub struct BertConfig {
    pub arch: BertArch,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub type_vocab_size: usize,
    pub pad_token_id: u32,
    /// Position index offset for absolute position embeddings (`pad_token_id + 1` for RoBERTa, `0` otherwise).
    pub pos_id_offset: usize,
    pub layer_norm_eps: f32,
    pub pre_norm: bool,
    pub gelu: GeluKind,
    pub rotary_dim: usize,
    pub rope_theta: f64,
    /// Local RoPE base frequency for alternating local/global models (ModernBERT).
    pub local_rope_theta: Option<f64>,
    /// Global attention stride (`i % n == 0` is global; `0` = all layers global).
    pub global_attn_every_n_layers: usize,
    /// Symmetric bidirectional sliding window size for local layers (`half_window = local_attention / 2`).
    pub local_attention: usize,
    pub rope_scaling: crate::rope::Scaling,
    pub rope_interleaved: bool,
    pub default_pooling: Pooling,
    pub normalize_by_default: bool,
    pub quantization: Option<crate::nn::Quantization>,
}

/// Affine LayerNorm (`((x - mu) * rsqrt(var + eps)) * weight + bias` via `Prim::LayerNorm`).
pub struct LayerNorm {
    pub weight: Array,
    pub bias: Array,
    pub eps: f32,
}

impl LayerNorm {
    pub fn forward(&self, x: &Array) -> Result<Array> {
        x.try_layer_norm(&self.weight, &self.bias, self.eps)
    }
}

/// Normalisation layer used by encoder blocks (LayerNorm or RMSNorm).
pub enum EncoderNorm {
    LayerNorm(LayerNorm),
    RmsNorm { weight: Array, eps: f32 },
}

impl EncoderNorm {
    pub fn forward(&self, x: &Array) -> Result<Array> {
        match self {
            EncoderNorm::LayerNorm(ln) => ln.forward(x),
            EncoderNorm::RmsNorm { weight, eps } => x.try_rms_norm(weight, *eps),
        }
    }
}

/// Per-layer feed-forward sub-block.
pub enum BertFfn {
    Gelu { up: Linear, down: Linear, kind: GeluKind },
    SwiGlu { gate: Linear, up: Linear, down: Linear },
    /// Fused `[2 * I, D]` gated GELU FFN: `gate_first` activates the first half
    /// (ModernBERT `Wi`, Jina-v2 `gated_layers`), otherwise the second.
    GeGlu { gate_up: Linear, down: Linear, kind: GeluKind, gate_first: bool },
    /// Fused `[2 * I, D]` SwiGLU (xformers `SwiGLU.w12` = `[w1; w2]`): `silu(first) * second`.
    SwiGluFused { gate_up: Linear, down: Linear },
}

/// One bidirectional transformer encoder block (post-norm or pre-norm).
pub struct BertLayer {
    pub qkv: Projections,
    /// `qkv` yields one `[.., 3 * H * hd]` output laid out per head as `[H, 3, hd]` (NeoBERT's
    /// `qkv(x).view(B, T, H, 3 * hd).chunk(3, -1)`) instead of three `[Q | K | V]` blocks.
    pub qkv_per_head: bool,
    pub o: Linear,
    /// Attention norm (`None` on ModernBERT layer 0 where `embeddings.norm` directly precedes attention).
    pub attn_norm: Option<EncoderNorm>,
    pub ffn: BertFfn,
    pub ffn_norm: EncoderNorm,
}

/// Bidirectional encoder model supporting BERT, RoBERTa / XLM-RoBERTa, `nomic-bert`,
/// ModernBERT, Jina-BERT v2, NeoBERT, and EuroBERT.
pub struct BertModel {
    pub config: BertConfig,
    pub word_embeddings: Embedding,
    pub position_embeddings: Option<Array>,
    pub token_type_embeddings: Option<Array>,
    pub embed_norm: Option<EncoderNorm>,
    pub layers: Vec<BertLayer>,
    /// Optional post-stack norm (ModernBERT, NeoBERT, EuroBERT).
    pub final_norm: Option<EncoderNorm>,
    /// Optional SentenceTransformers post-pooling Dense projection chain (`2_Dense`, `3_Dense`, ...).
    pub dense_head: Vec<Linear>,
    pub device: Device,
    pub matmul_impl: MatmulImpl,
    pub exec_mode: crate::ExecMode,
}

impl BertModel {
    pub fn effective_matmul(&self) -> MatmulImpl {
        if self.exec_mode == crate::ExecMode::Fast {
            MatmulImpl::Fast
        } else {
            self.matmul_impl
        }
    }
}

impl BertModel {
    /// Override the GELU implementation (`GeluKind::Erf` vs `GeluKind::Tanh`) on BERT/GeGLU layers.
    pub fn with_gelu(mut self, kind: GeluKind) -> Self {
        self.config.gelu = kind;
        for layer in &mut self.layers {
            match &mut layer.ffn {
                BertFfn::Gelu { kind: k, .. } | BertFfn::GeGlu { kind: k, .. } => *k = kind,
                BertFfn::SwiGlu { .. } | BertFfn::SwiGluFused { .. } => {}
            }
        }
        self
    }

    /// Output embedding dimension (after optional SentenceTransformers `dense_head` projections).
    pub fn embedding_dim(&self) -> usize {
        self.dense_head.last().map_or(self.config.hidden_size, Linear::out_features)
    }

    /// Unpooled hidden states `[T, hidden_size]` for a single token sequence (`token_type_ids = 0`).
    pub fn forward(&self, tokens: &[u32]) -> Result<Array> {
        self.forward_with_types(tokens, None)
    }

    /// Unpooled hidden states `[T, hidden_size]` with optional `token_type_ids` (segment A/B ids).
    pub fn forward_with_types(&self, tokens: &[u32], token_type_ids: Option<&[u32]>) -> Result<Array> {
        if tokens.is_empty() {
            return Err(Error::InvalidArgument("BertModel::forward needs at least one token".into()));
        }
        if let Some(tt) = token_type_ids
            && tt.len() != tokens.len()
        {
            return Err(Error::InvalidArgument(format!(
                "token_type_ids length {} != tokens length {}",
                tt.len(),
                tokens.len()
            )));
        }
        let y = self.encode_hidden(tokens, 1, token_type_ids, None)?;
        y.try_reshape(&[tokens.len(), self.config.hidden_size])
    }

    /// Batched unpooled hidden states `[B, T_max, hidden_size]` with right-padding `pad_id` and an
    /// exact `-inf` key-padding attention mask so padded positions receive zero attention weight.
    pub fn forward_batch(&self, sequences: &[&[u32]], pad_id: u32) -> Result<(Array, Vec<usize>)> {
        if sequences.is_empty() {
            return Err(Error::InvalidArgument("BertModel::forward_batch needs at least one sequence".into()));
        }
        if sequences.iter().any(|s| s.is_empty()) {
            return Err(Error::InvalidArgument("BertModel::forward_batch cannot encode an empty sequence".into()));
        }
        if pad_id as usize >= self.config.vocab_size {
            return Err(Error::InvalidArgument(format!(
                "pad_id {pad_id} >= vocab_size {}",
                self.config.vocab_size
            )));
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
        let h = self.encode_hidden(&flat, b, None, key_mask.as_ref())?;
        Ok((h, lengths))
    }

    /// Pooled (and optionally L2-normalised) embedding `[D]` (or `[T, D]` for [`Pooling::None`]).
    pub fn embed(&self, tokens: &[u32], pooling: Option<Pooling>, normalize: bool) -> Result<Array> {
        self.embed_truncated(tokens, pooling, None, normalize)
    }

    /// Pooled embedding with optional Matryoshka dimension truncation `dim` (`1 <= dim <= D_out`)
    /// applied before L2 normalisation.
    pub fn embed_truncated(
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

    /// Batched sentence embeddings `[B, D_out]` over variable-length sequences with mask-aware
    /// pooling (`Mean`, `Cls`, `Last`; `Pooling::None` is rejected for ragged batches).
    pub fn embed_batch(
        &self,
        sequences: &[&[u32]],
        pad_id: u32,
        pooling: Option<Pooling>,
        normalize: bool,
    ) -> Result<Array> {
        self.embed_batch_truncated(sequences, pad_id, pooling, None, normalize)
    }

    /// Batched sentence embeddings `[B, D_out]` with optional Matryoshka dimension truncation.
    pub fn embed_batch_truncated(
        &self,
        sequences: &[&[u32]],
        pad_id: u32,
        pooling: Option<Pooling>,
        dim: Option<usize>,
        normalize: bool,
    ) -> Result<Array> {
        let mode = pooling.unwrap_or(self.config.default_pooling);
        if mode == Pooling::None {
            return Err(Error::InvalidArgument("BertModel::embed_batch requires Cls, Mean, or Last pooling".into()));
        }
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

}
