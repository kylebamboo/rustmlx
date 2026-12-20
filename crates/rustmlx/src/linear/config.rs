//! Hybrid-model configuration: which decoder layers are linear attention and the Gated
//! DeltaNet hyper-parameters (`linear_*` keys of a Qwen3.5 text config).

use crate::json::Json;
use crate::{Error, Result};

/// The token mixer of one decoder layer.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum LayerKind {
    /// Softmax attention with the KV cache.
    Full,
    /// Gated DeltaNet (gated delta rule) with a recurrent state.
    Linear,
}

/// Qwen3.5 hybrid decoder (docs/LINEAR_ATTENTION.md): which layers are linear, their
/// hyper-parameters, and the full-attention layers' differences from Qwen3.
#[derive(Clone, Debug, PartialEq)]
pub struct HybridConfig {
    pub layer_types: Vec<LayerKind>,
    pub linear: crate::linear::LinearAttnConfig,
    /// Features rotated by RoPE: `head_dim * partial_rotary_factor` (the rest pass through).
    pub rotary_dim: usize,
    /// `q_proj` also yields a per-head output gate (`attn_output_gate`).
    pub attn_output_gate: bool,
    /// Decoder RMSNorm weights are stored zero-centred (applied as `1 + w`, in f32).
    pub zero_centred_norms: bool,
    /// Post-recurrence `ssm_norm` output gate is `sigmoid(z)` (`qwen4exp`) rather than `silu(z)` (`qwen35`).
    pub sigmoid_gate: bool,
}

/// The hybrid part of a text config: `None` for a config without linear layers; errors for
/// hybrids we do not support.
pub(crate) fn hybrid_from_json(t: &Json, head_dim: usize, num_layers: usize, has_moe: bool) -> Result<Option<HybridConfig>> {
    let mt = t.get("model_type").and_then(Json::as_str).unwrap_or("");
    if mt == "qwen3_next" {
        return Err(Error::Unsupported(format!("model_type {mt:?}: qwen3_next hybrid linear attention is not supported (docs/LINEAR_ATTENTION.md)")));
    }
    let Some(lt) = t.get("layer_types").filter(|l| !l.is_null()) else {
        if mt.starts_with("qwen3_5") {
            return Err(crate::nn::cfg_err(format!("model_type {mt:?} without layer_types")));
        }
        return Ok(None);
    };
    if !mt.starts_with("qwen3_5") {
        // transformers v5 writes layer_types for every model (e.g. all "full_attention"
        // for Qwen3): only a linear layer makes a hybrid, which we support for Qwen3.5 only
        if matches!(lt, Json::Array(a) if a.iter().any(|x| x.as_str() == Some("linear_attention"))) {
            return Err(Error::Unsupported(format!("linear_attention layers in a {mt:?} config: only Qwen3.5 (qwen3_5_text / qwen3_5_moe_text) hybrids are supported")));
        }
        return Ok(None);
    }
    let is_moe_type = mt.starts_with("qwen3_5_moe");
    if has_moe != is_moe_type {
        return Err(crate::nn::cfg_err(format!(
            "model_type {mt:?} disagrees with MoE expert keys (has_moe = {has_moe})"
        )));
    }
    let arr = match lt {
        Json::Array(a) => a,
        _ => return Err(crate::nn::cfg_err("layer_types is not a list")),
    };
    let layer_types = arr
        .iter()
        .map(|x| match x.as_str() {
            Some("linear_attention") => Ok(LayerKind::Linear),
            Some("full_attention") => Ok(LayerKind::Full),
            other => Err(Error::Unsupported(format!("layer type {other:?}"))),
        })
        .collect::<Result<Vec<_>>>()?;
    if layer_types.len() != num_layers {
        return Err(crate::nn::cfg_err(format!("{} layer_types for {num_layers} layers", layer_types.len())));
    }
    let int = |k: &str| t.get(k).and_then(Json::as_u64).and_then(|v| usize::try_from(v).ok()).ok_or_else(|| crate::nn::cfg_err(format!("missing integer {k}")));
    let linear = crate::linear::LinearAttnConfig {
        num_k_heads: int("linear_num_key_heads")?,
        num_v_heads: int("linear_num_value_heads")?,
        k_head_dim: int("linear_key_head_dim")?,
        v_head_dim: int("linear_value_head_dim")?,
        conv_kernel: int("linear_conv_kernel_dim")?,
    };
    let l = &linear;
    if l.num_k_heads == 0 || !l.num_v_heads.is_multiple_of(l.num_k_heads) || l.k_head_dim == 0 || l.k_head_dim > reference::linear_attention::MAX_DK || l.v_head_dim == 0 || l.conv_kernel == 0 {
        return Err(Error::Unsupported(format!("linear attention {l:?}: need Hv % Hk == 0, 1 <= Dk <= {}, Dv >= 1, kernel >= 1", reference::linear_attention::MAX_DK)));
    }
    // the config's value (null = absent), else the table's for qwen3_5 (0.25); shared validator
    let rotary_dim = crate::rope::rotary_dim(head_dim, crate::rope::resolve_partial_factor(t)?)?;
    let attn_output_gate = t.get("attn_output_gate").and_then(Json::as_bool).unwrap_or(true);
    Ok(Some(HybridConfig { layer_types, linear, rotary_dim, attn_output_gate, zero_centred_norms: true, sigmoid_gate: false }))
}

/// Gated DeltaNet hyper-parameters (`linear_*` keys of a Qwen3.5 text config).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinearAttnConfig {
    pub num_k_heads: usize,
    pub num_v_heads: usize,
    pub k_head_dim: usize,
    pub v_head_dim: usize,
    pub conv_kernel: usize,
}

impl LinearAttnConfig {
    /// Conv channels: q, k and v of every head (2·Hk·Dk + Hv·Dv).
    pub fn conv_dim(&self) -> usize {
        2 * self.num_k_heads * self.k_head_dim + self.num_v_heads * self.v_head_dim
    }
}

/// Layer `i`'s mixer kind under `config` (a format error past the end of `layer_types`).
pub(crate) fn layer_kind(config: &crate::nn::Config, i: usize) -> Result<LayerKind> {
    match &config.hybrid {
        Some(h) => h.layer_types.get(i).copied().ok_or_else(|| Error::Format(format!("{} layer_types for {} layers", h.layer_types.len(), config.num_layers))),
        None => Ok(LayerKind::Full),
    }
}
