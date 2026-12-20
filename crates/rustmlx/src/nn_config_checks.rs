//! Additional fail-closed checks on a decoder's text `config.json` (`hidden_act`,
//! `use_sliding_window` / `sliding_window` / `layer_types`). Kept separate from `nn.rs`
//! to stay within the file-size cap.

use crate::json::Json;
use crate::nn::cfg_err;
use crate::{Error, Result};

/// HF `Qwen2Config` / `Qwen3Config` default for `max_window_layers` when omitted.
const HF_DEFAULT_MAX_WINDOW_LAYERS: usize = 28;

/// Reject unsupported decoder activation or active sliding-window attention in text config `t`.
///
/// - `hidden_act`: absent or `"silu"` (our MLP is SwiGLU).
/// - Sliding-window attention is refused only when at least one layer in `0..num_layers` would
///   actually use a window:
///   - `layer_types` (transformers >= 4.53): if present, must be an array of length `num_layers`
///     containing only `"full_attention"`, `"linear_attention"`, or `"sliding_attention"`; any
///     `"sliding_attention"` entry is refused only when sliding-window attention is active
///     (`use_sliding_window == Some(true)` for Qwen, `!= Some(false)` otherwise, and
///     `sliding_window` is non-null and `< max_pos`).
///   - Qwen2/Qwen3 family (`qwen2*`, `qwen3*`): requires `use_sliding_window == true` and a
///     non-null `sliding_window`; absent `max_window_layers` defaults to 28 (as HF), so layers
///     `max_window_layers..num_layers` slide.
///   - Mistral and other architectures that omit `use_sliding_window`: a non-null `sliding_window`
///     smaller than `max_position_embeddings` (or with `max_position_embeddings` absent) is active.
///     On `mistral` / `mixtral` / `phi3` (no `layer_types`) every layer slides: returned as
///     `Some(W)`, the uniform window [`crate::nn::Config::sliding_window`] the decoder applies (key
///     `j` visible from query `p` iff `p - j < W`, as HF's sliding-window causal mask). Other
///     architectures: refused.
///
/// Returns the uniform active window, `None` when no layer slides.
pub(crate) fn check(t: &Json, num_layers: usize) -> Result<Option<usize>> {
    match t.get("hidden_act").filter(|v| !v.is_null()) {
        None => {}
        Some(v) => match v.as_str() {
            Some("silu") => {}
            Some(act) => return Err(Error::Unsupported(format!("config.json: hidden_act {act:?} (only \"silu\" is supported)"))),
            None => return Err(cfg_err(format!("hidden_act {} is not a string", v.to_json()))),
        },
    }
    let use_sw = match t.get("use_sliding_window").filter(|v| !v.is_null()) {
        None => None,
        Some(v) => Some(v.as_bool().ok_or_else(|| cfg_err(format!("use_sliding_window {} is not a bool", v.to_json())))?),
    };
    let pos_int = |k: &str| -> Result<Option<usize>> {
        match t.get(k).filter(|v| !v.is_null()) {
            None => Ok(None),
            Some(v) => v
                .as_u64()
                .and_then(|x| usize::try_from(x).ok())
                .filter(|&x| x > 0)
                .map(Some)
                .ok_or_else(|| cfg_err(format!("{k} {} must be a positive integer", v.to_json()))),
        }
    };
    let sw = pos_int("sliding_window")?;
    let max_pos = pos_int("max_position_embeddings")?;
    let max_window_layers = match t.get("max_window_layers").filter(|v| !v.is_null()) {
        None => None,
        Some(v) => Some(
            v.as_u64()
                .and_then(|x| usize::try_from(x).ok())
                .ok_or_else(|| cfg_err(format!("max_window_layers {} must be a non-negative integer", v.to_json())))?,
        ),
    };
    let mt = t.get("model_type").and_then(Json::as_str);
    let is_qwen = mt.is_some_and(|m| m == "qwen2" || m.starts_with("qwen2_") || m == "qwen3" || m.starts_with("qwen3_"));
    // Explicit `layer_types` (transformers >= 4.53): validate and honour directly.
    // In HF, "sliding_attention" runs full attention when sliding_window is null (or
    // >= max_position_embeddings) or the window is switched off: `use_sliding_window` false, or,
    // for Qwen (whose config drops sliding_window unless use_sliding_window is true), not true.
    if let Some(lt) = t.get("layer_types").filter(|v| !v.is_null()) {
        let arr = lt.as_array().ok_or_else(|| cfg_err(format!("layer_types {} is not an array", lt.to_json())))?;
        if arr.len() != num_layers {
            return Err(cfg_err(format!("layer_types has {} entries, expected {num_layers}", arr.len())));
        }
        let enabled = if is_qwen { use_sw == Some(true) } else { use_sw != Some(false) };
        let sw_active = enabled && sw.is_some_and(|w| max_pos.is_none_or(|mp| w < mp));
        for entry in arr {
            match entry.as_str() {
                Some("full_attention" | "linear_attention") => {}
                Some("sliding_attention") if !sw_active => {}
                Some(other) => return Err(Error::Unsupported(format!("config.json: layer_types entry {other:?} (sliding_window = {sw:?}) is not supported"))),
                None => return Err(cfg_err(format!("layer_types entry {} is not a string", entry.to_json()))),
            }
        }
        return Ok(None);
    }
    let Some(sw) = sw else {
        return Ok(None);
    };
    if use_sw == Some(false) {
        return Ok(None);
    }
    match use_sw {
        Some(true) => {
            let mwl = max_window_layers.unwrap_or(if is_qwen { HF_DEFAULT_MAX_WINDOW_LAYERS } else { 0 });
            if mwl < num_layers && max_pos.is_none_or(|mp| sw < mp) {
                return Err(Error::Unsupported(format!(
                    "config.json: sliding-window attention (sliding_window = {sw}, max_window_layers = {mwl}, num_hidden_layers = {num_layers}) is not supported"
                )));
            }
        }
        None if !is_qwen => {
            // Mistral (and other non-Qwen configs omitting `use_sliding_window`): active when sw < max_pos.
            if max_pos.is_none_or(|mp| sw < mp) {
                if matches!(mt, Some("mistral" | "mixtral" | "phi3")) {
                    if u32::try_from(sw).is_err() {
                        return Err(Error::Unsupported(format!("config.json: sliding_window {sw} is beyond 2^32")));
                    }
                    return Ok(Some(sw));
                }
                return Err(Error::Unsupported(format!(
                    "config.json: sliding-window attention (model_type = {mt:?}, sliding_window = {sw}, max_position_embeddings = {max_pos:?}) is not supported"
                )));
            }
        }
        None | Some(false) => {}
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;
    use crate::json;

    fn run(s: &str, layers: usize) -> Result<Option<usize>> {
        check(&json::parse(s).unwrap(), layers)
    }

    #[test]
    fn hidden_act_checks() {
        assert!(run(r#"{}"#, 28).is_ok());
        assert!(run(r#"{"hidden_act": null}"#, 28).is_ok());
        assert!(run(r#"{"hidden_act": "silu"}"#, 28).is_ok());
        assert!(matches!(run(r#"{"hidden_act": "gelu"}"#, 28), Err(Error::Unsupported(_))));
        assert!(matches!(run(r#"{"hidden_act": 42}"#, 28), Err(Error::Format(_))));
    }

    #[test]
    fn sliding_window_qwen_semantics() {
        assert!(run(r#"{}"#, 28).is_ok());
        // explicitly disabled: accepted even with small sliding_window / max_window_layers
        assert!(run(r#"{"model_type":"qwen2","use_sliding_window":false,"sliding_window":4096,"max_window_layers":0}"#, 28).is_ok());
        // Qwen omits use_sliding_window (defaults false in HF): accepted
        assert!(run(r#"{"model_type":"qwen2","sliding_window":4096,"max_position_embeddings":32768}"#, 28).is_ok());
        assert!(run(r#"{"model_type":"qwen2","use_sliding_window":true,"sliding_window":null}"#, 28).is_ok());
        // max_window_layers >= num_layers: no layer slides -> accepted
        assert!(run(r#"{"model_type":"qwen2","use_sliding_window":true,"sliding_window":4096,"max_window_layers":28}"#, 28).is_ok());
        assert!(run(r#"{"model_type":"qwen2","use_sliding_window":true,"sliding_window":4096,"max_window_layers":32}"#, 28).is_ok());
        // absent max_window_layers defaults to 28 (HF Qwen2Config): 28 layers -> OK, 32 layers -> refused
        assert!(run(r#"{"model_type":"qwen2","use_sliding_window":true,"sliding_window":4096,"max_position_embeddings":32768}"#, 28).is_ok());
        assert!(matches!(run(r#"{"model_type":"qwen2","use_sliding_window":true,"sliding_window":4096,"max_position_embeddings":32768}"#, 32), Err(Error::Unsupported(_))));
        // active on at least one layer -> refused
        assert!(matches!(run(r#"{"model_type":"qwen2","use_sliding_window":true,"sliding_window":4096,"max_window_layers":27}"#, 28), Err(Error::Unsupported(_))));
        // sliding_window >= max_position_embeddings -> no token is masked -> accepted
        assert!(run(r#"{"model_type":"qwen2","use_sliding_window":true,"sliding_window":32768,"max_window_layers":0,"max_position_embeddings":32768}"#, 28).is_ok());
    }

    #[test]
    fn sliding_window_mistral_and_layer_types() {
        // Mistral v0.1 / Mixtral v0.1: sliding_window set with no use_sliding_window key -> every
        // layer slides when < max_pos (or max_pos absent)
        assert_eq!(run(r#"{"model_type":"mistral","sliding_window":4096,"max_position_embeddings":32768}"#, 32).unwrap(), Some(4096));
        assert_eq!(run(r#"{"model_type":"mistral","sliding_window":4096}"#, 32).unwrap(), Some(4096));
        assert_eq!(run(r#"{"model_type":"mixtral","sliding_window":4096,"max_position_embeddings":32768}"#, 32).unwrap(), Some(4096));
        assert!(matches!(run(r#"{"model_type":"mistral","sliding_window":4294967296}"#, 32), Err(Error::Unsupported(_))));
        // Phi-3 (HF Phi3Model: the same sliding-window causal mask whenever sliding_window is set)
        assert_eq!(run(r#"{"model_type":"phi3","sliding_window":2047,"max_position_embeddings":4096}"#, 32).unwrap(), Some(2047));
        assert_eq!(run(r#"{"model_type":"phi3","sliding_window":null,"max_position_embeddings":16384}"#, 40).unwrap(), None);
        // other non-Qwen architectures with an active window stay refused
        assert!(matches!(run(r#"{"sliding_window":4096,"max_position_embeddings":32768}"#, 32), Err(Error::Unsupported(_))));
        // Non-Qwen with use_sliding_window: true and no max_window_layers does not inherit Qwen's 28 default
        assert!(matches!(run(r#"{"model_type":"llama","use_sliding_window":true,"sliding_window":4096,"max_position_embeddings":32768}"#, 16), Err(Error::Unsupported(_))));
        // Mistral v0.2+: sliding_window null, or >= max_pos -> accepted
        assert_eq!(run(r#"{"model_type":"mistral","sliding_window":null,"max_position_embeddings":32768}"#, 32).unwrap(), None);
        assert_eq!(run(r#"{"model_type":"mistral","sliding_window":32768,"max_position_embeddings":32768}"#, 32).unwrap(), None);
        // transformers >= 4.53 explicit layer_types
        assert!(matches!(run(r#"{"model_type":"qwen2","use_sliding_window":true,"sliding_window":4096,"layer_types":["full_attention","sliding_attention"]}"#, 2), Err(Error::Unsupported(_))));
        // HF runs full attention when use_sliding_window is false or sliding_window is null
        assert!(run(r#"{"model_type":"qwen2","use_sliding_window":false,"sliding_window":4096,"layer_types":["full_attention","sliding_attention"]}"#, 2).is_ok());
        assert!(run(r#"{"model_type":"qwen2","use_sliding_window":true,"sliding_window":null,"layer_types":["full_attention","sliding_attention"]}"#, 2).is_ok());
        assert!(matches!(run(r#"{"model_type":"qwen2","layer_types":["full_attention","chunked_attention"]}"#, 2), Err(Error::Unsupported(_))));
        // Qwen with use_sliding_window absent (HF default false): the window is inactive
        assert!(run(r#"{"model_type":"qwen2","sliding_window":4096,"max_position_embeddings":32768,"layer_types":["full_attention","sliding_attention"]}"#, 2).is_ok());
        assert!(run(r#"{"model_type":"qwen3","sliding_window":4096,"use_sliding_window":null,"layer_types":["sliding_attention","sliding_attention"]}"#, 2).is_ok());
        // non-Qwen with use_sliding_window absent: active
        assert!(matches!(run(r#"{"model_type":"mistral","sliding_window":4096,"layer_types":["full_attention","sliding_attention"]}"#, 2), Err(Error::Unsupported(_))));
        // explicit layer_types with no sliding_attention -> accepted even if use_sliding_window is true
        assert!(run(r#"{"model_type":"qwen2","use_sliding_window":true,"sliding_window":4096,"max_window_layers":0,"layer_types":["full_attention","full_attention"]}"#, 2).is_ok());
        // malformed types and length mismatches always fail with Format
        assert!(matches!(run(r#"{"use_sliding_window":"yes"}"#, 28), Err(Error::Format(_))));
        assert!(matches!(run(r#"{"use_sliding_window":false,"sliding_window":"bad"}"#, 28), Err(Error::Format(_))));
        assert!(matches!(run(r#"{"use_sliding_window":true,"sliding_window":0}"#, 28), Err(Error::Format(_))));
        assert!(matches!(run(r#"{"use_sliding_window":false,"max_window_layers":-1}"#, 28), Err(Error::Format(_))));
        assert!(matches!(run(r#"{"model_type":"mistral","sliding_window":4096,"max_position_embeddings":0}"#, 32), Err(Error::Format(_))));
        assert!(matches!(run(r#"{"max_position_embeddings":"bad"}"#, 28), Err(Error::Format(_))));
        assert!(matches!(run(r#"{"layer_types":"sliding_attention"}"#, 2), Err(Error::Format(_))));
        assert!(matches!(run(r#"{"layer_types":[]}"#, 2), Err(Error::Format(_))));
        assert!(matches!(run(r#"{"layer_types":["full_attention",123]}"#, 2), Err(Error::Format(_))));
    }
}
