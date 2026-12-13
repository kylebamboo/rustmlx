//! Full-rank trainable decoder modules (`modules_to_save`: RMSNorms and untied dense `lm_head`)
//! trained alongside LoRA adapters with f32 master weights
//! (docs/FP_CONTRACT_MODULES_TO_SAVE.md).

use super::PEFT_PREFIX;
use super::config::{canonical_path, prefixed_path};
use crate::nn::{Linear, LlamaModel};
use crate::{Array, Dtype, Error, Result};

/// A decoder module that can be trained full-rank via `modules_to_save`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum SavedKind {
    InputNorm(usize),
    PostAttnNorm(usize),
    QNorm(usize),
    KNorm(usize),
    FinalNorm,
    LmHead,
}

impl SavedKind {
    /// Canonical Hugging Face path (`model.layers.{i}.input_layernorm`, `model.norm`, `lm_head`).
    pub fn path(self) -> String {
        match self {
            SavedKind::InputNorm(i) => format!("model.layers.{i}.input_layernorm"),
            SavedKind::PostAttnNorm(i) => format!("model.layers.{i}.post_attention_layernorm"),
            SavedKind::QNorm(i) => format!("model.layers.{i}.self_attn.q_norm"),
            SavedKind::KNorm(i) => format!("model.layers.{i}.self_attn.k_norm"),
            SavedKind::FinalNorm => "model.norm".into(),
            SavedKind::LmHead => "lm_head".into(),
        }
    }

    /// Tensor name in `adapter_model.safetensors` under PEFT 0.22.0's naming
    /// (`base_model.model.{prefix}layers.{i}...weight`, `base_model.model.{prefix}norm.weight`,
    /// `base_model.model.lm_head.weight`).
    pub fn peft_name(self, prefix: &str) -> String {
        match self {
            SavedKind::InputNorm(i) => format!("{PEFT_PREFIX}{prefix}layers.{i}.input_layernorm.weight"),
            SavedKind::PostAttnNorm(i) => format!("{PEFT_PREFIX}{prefix}layers.{i}.post_attention_layernorm.weight"),
            SavedKind::QNorm(i) => format!("{PEFT_PREFIX}{prefix}layers.{i}.self_attn.q_norm.weight"),
            SavedKind::KNorm(i) => format!("{PEFT_PREFIX}{prefix}layers.{i}.self_attn.k_norm.weight"),
            SavedKind::FinalNorm => format!("{PEFT_PREFIX}{prefix}norm.weight"),
            SavedKind::LmHead => format!("{PEFT_PREFIX}lm_head.weight"),
        }
    }

    pub fn is_norm(self) -> bool {
        !matches!(self, SavedKind::LmHead)
    }

    /// Read the current weight array of `self` from `model`.
    pub fn model_weight(self, model: &LlamaModel) -> Result<&Array> {
        match self {
            SavedKind::InputNorm(i) => model.layers.get(i).map(|b| &b.input_norm.weight).ok_or_else(|| Error::InvalidArgument(format!("layer {i} out of range"))),
            SavedKind::PostAttnNorm(i) => model.layers.get(i).map(|b| &b.post_attn_norm.weight).ok_or_else(|| Error::InvalidArgument(format!("layer {i} out of range"))),
            SavedKind::QNorm(i) => model
                .layers
                .get(i)
                .and_then(|b| b.attn())
                .and_then(|a| a.q_norm.as_ref())
                .map(|n| &n.weight)
                .ok_or_else(|| Error::Unsupported(format!("layer {i} has no q_norm"))),
            SavedKind::KNorm(i) => model
                .layers
                .get(i)
                .and_then(|b| b.attn())
                .and_then(|a| a.k_norm.as_ref())
                .map(|n| &n.weight)
                .ok_or_else(|| Error::Unsupported(format!("layer {i} has no k_norm"))),
            SavedKind::FinalNorm => Ok(&model.norm.weight),
            SavedKind::LmHead => match &model.lm_head {
                Some(Linear::Dense { w, bias: None }) => Ok(w),
                Some(Linear::Dense { bias: Some(_), .. }) => Err(Error::Unsupported("modules_to_save on lm_head with bias is not supported".into())),
                Some(_) => Err(Error::Unsupported("modules_to_save on a quantised or GGUF lm_head is not supported".into())),
                None => Err(Error::Unsupported("modules_to_save on tied lm_head is not supported".into())),
            },
        }
    }

    /// Replace the weight array of `self` in `model`.
    pub fn set_model_weight(self, model: &mut LlamaModel, w: Array) -> Result<()> {
        match self {
            SavedKind::InputNorm(i) => {
                let b = model.layers.get_mut(i).ok_or_else(|| Error::InvalidArgument(format!("layer {i} out of range")))?;
                b.input_norm.weight = w;
            }
            SavedKind::PostAttnNorm(i) => {
                let b = model.layers.get_mut(i).ok_or_else(|| Error::InvalidArgument(format!("layer {i} out of range")))?;
                b.post_attn_norm.weight = w;
            }
            SavedKind::QNorm(i) => {
                let n = model
                    .layers
                    .get_mut(i)
                    .and_then(|b| b.attn_mut())
                    .and_then(|a| a.q_norm.as_mut())
                    .ok_or_else(|| Error::Unsupported(format!("layer {i} has no q_norm")))?;
                n.weight = w;
            }
            SavedKind::KNorm(i) => {
                let n = model
                    .layers
                    .get_mut(i)
                    .and_then(|b| b.attn_mut())
                    .and_then(|a| a.k_norm.as_mut())
                    .ok_or_else(|| Error::Unsupported(format!("layer {i} has no k_norm")))?;
                n.weight = w;
            }
            SavedKind::FinalNorm => model.norm.weight = w,
            SavedKind::LmHead => match &mut model.lm_head {
                Some(Linear::Dense { w: dst, bias: None }) => *dst = w,
                Some(Linear::Dense { bias: Some(_), .. }) => return Err(Error::Unsupported("modules_to_save on lm_head with bias is not supported".into())),
                Some(_) => return Err(Error::Unsupported("modules_to_save on a quantised or GGUF lm_head is not supported".into())),
                None => return Err(Error::Unsupported("modules_to_save on tied lm_head is not supported".into())),
            },
        }
        Ok(())
    }
}

/// One full-rank saved module attached to a [`super::LoraAdapter`]: its f32 master weight,
/// storage dtype in `LlamaModel`, the base model's original weight (restored on detach/replace),
/// and a handle to the currently installed model weight `Array` (zero extra buffer memory while
/// installed; prevents allocator pointer-reuse ABA in `check_model`).
#[derive(Clone)]
pub(crate) struct SavedModule {
    pub kind: SavedKind,
    pub master: Array,
    pub target_dtype: Dtype,
    pub original: Array,
    pub installed: Option<Array>,
    /// For a clone: the weight its source had installed (never used to decide whether this
    /// adapter is installed; only to keep `original` as the base when the clone is installed over
    /// its source's trained weight).
    pub inherited: Option<Array>,
}

fn entry_matches(entry: &str, path: &str) -> bool {
    path == entry || path.strip_suffix(entry).is_some_and(|p| p.ends_with('.'))
}

/// All candidate [`SavedKind`]s of `model` in the contract's fixed parameter order.
pub(crate) fn candidates(model: &LlamaModel) -> Vec<SavedKind> {
    let mut out = Vec::with_capacity(model.layers.len() * 4 + 2);
    for (i, b) in model.layers.iter().enumerate() {
        out.push(SavedKind::InputNorm(i));
        out.push(SavedKind::PostAttnNorm(i));
        if let Some(a) = b.attn() {
            if a.q_norm.is_some() {
                out.push(SavedKind::QNorm(i));
            }
            if a.k_norm.is_some() {
                out.push(SavedKind::KNorm(i));
            }
        }
    }
    out.push(SavedKind::FinalNorm);
    out.push(SavedKind::LmHead);
    out
}

/// Resolve `modules_to_save` entries against `model` in fixed parameter order, validating every
/// entry fail-closed (docs/FP_CONTRACT_MODULES_TO_SAVE.md).
pub(crate) fn resolve(entries: &[String], model: &LlamaModel) -> Result<Vec<SavedKind>> {
    if entries.is_empty() {
        return Ok(vec![]);
    }
    let canon: Vec<String> = entries.iter().map(|s| canonical_path(s)).collect();
    let all = candidates(model);
    let is_hybrid = model.config.hybrid.is_some();
    for e in &canon {
        if e.is_empty() {
            return Err(Error::InvalidArgument("empty entry in modules_to_save".into()));
        }
        if entry_matches(e, "model.embed_tokens") || e == "embed_tokens" {
            return Err(Error::Unsupported(format!("modules_to_save {e:?}: training embed_tokens is not supported")));
        }
        let hits: Vec<SavedKind> = all.iter().copied().filter(|k| entry_matches(e, &k.path())).collect();
        if hits.is_empty() {
            return Err(Error::Unsupported(format!(
                "modules_to_save {e:?} matches no supported module (supported: input_layernorm, post_attention_layernorm, q_norm, k_norm, model.norm, untied dense lm_head)"
            )));
        }
        for k in &hits {
            if k.is_norm() && is_hybrid {
                return Err(Error::Unsupported(format!("modules_to_save {e:?}: norm modules_to_save on hybrid models is not supported")));
            }
            // Also validate model_weight availability (e.g. refuses tied or quantised lm_head)
            let w = k.model_weight(model)?;
            if !w.dtype().is_float() {
                return Err(Error::Unsupported(format!("modules_to_save {}: non-float dtype {:?}", k.path(), w.dtype())));
            }
        }
    }
    Ok(all.into_iter().filter(|k| canon.iter().any(|e| entry_matches(e, &k.path()))).collect())
}

/// Parse a `modules_to_save` tensor name from `adapter_model.safetensors`:
/// `base_model.model.{model.|model.language_model.}layers.{i}.{input_layernorm|post_attention_layernorm|self_attn.q_norm|self_attn.k_norm}.weight`,
/// `base_model.model.{model.|model.language_model.}norm.weight`, or `base_model.model.lm_head.weight`.
pub(crate) fn parse_saved_name(name: &str, num_layers: usize) -> Option<SavedKind> {
    let rest = name.strip_prefix(PEFT_PREFIX)?;
    let rest = rest.strip_suffix(".weight")?;
    if rest == "lm_head" {
        return Some(SavedKind::LmHead);
    }
    let body = rest.strip_prefix("model.language_model.").or_else(|| rest.strip_prefix("model."))?;
    if body == "norm" {
        return Some(SavedKind::FinalNorm);
    }
    let after = body.strip_prefix("layers.")?;
    let (idx_s, leaf) = after.split_once('.')?;
    if idx_s.is_empty() || !idx_s.bytes().all(|b| b.is_ascii_digit()) || (idx_s.len() > 1 && idx_s.starts_with('0')) {
        return None;
    }
    let i: usize = idx_s.parse().ok().filter(|&l| l < num_layers)?;
    match leaf {
        "input_layernorm" => Some(SavedKind::InputNorm(i)),
        "post_attention_layernorm" => Some(SavedKind::PostAttnNorm(i)),
        "self_attn.q_norm" => Some(SavedKind::QNorm(i)),
        "self_attn.k_norm" => Some(SavedKind::KNorm(i)),
        _ => None,
    }
}

/// Format a `modules_to_save` entry with the model's decoder prefix for `adapter_config.json`.
/// Always expands bare `"norm"` to `"{prefix}norm"` so PEFT's `key.endswith(target)` matches only
/// the final norm (never `input_layernorm`, `q_norm`, etc.; docs/LORA_INTEROP.md).
pub(crate) fn prefixed_saved_entry(entry: &str, prefix: &str) -> String {
    let c = canonical_path(entry);
    if c == "norm" || c == "model.norm" {
        format!("{prefix}norm")
    } else {
        prefixed_path(&c, prefix)
    }
}
