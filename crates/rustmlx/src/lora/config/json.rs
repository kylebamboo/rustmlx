//! PEFT `adapter_config.json` serialisation and deserialisation for [`LoraConfig`].

use super::{CONFIG_FILE, LoraConfig, Targets, canonical_path, prefixed_path};
use crate::json::{self, Json};
use crate::{Error, Result};

impl LoraConfig {
    /// `adapter_config.json` text: PEFT's fields, keys sorted (as PEFT writes them).
    pub fn to_json(&self) -> Result<String> {
        self.to_json_in("model.")
    }

    /// As [`LoraConfig::to_json`], with full paths and anchored pattern keys under the decoder
    /// prefix `prefix` (the checkpoint's, as PEFT names its modules).
    pub(crate) fn to_json_in(&self, prefix: &str) -> Result<String> {
        let num = |v: f64, what: &str| Json::from_f64(v).ok_or_else(|| Error::InvalidArgument(format!("{what} {v} is not finite")));
        let str_ = |s: &str| Json::String(s.to_string());
        let path = |s: &str| prefixed_path(&canonical_path(s), prefix);
        let targets = match &self.target_modules {
            Targets::AllLinear => str_("all-linear"),
            Targets::Modules(l) => Json::Array(l.iter().map(|s| str_(&path(s))).collect()),
        };
        let mut fields: Vec<(String, Json)> = vec![
            ("alpha_pattern".into(), Json::Object(self.alpha_pattern.iter().map(|(k, v)| Ok((path(k), num(*v, "alpha_pattern value")?))).collect::<Result<_>>()?)),
            ("base_model_name_or_path".into(), self.base_model_name_or_path.as_deref().map_or(Json::Null, str_)),
            ("bias".into(), str_("none")),
            ("fan_in_fan_out".into(), Json::Bool(false)),
            ("inference_mode".into(), Json::Bool(true)),
            ("init_lora_weights".into(), Json::Bool(true)),
            ("layers_pattern".into(), Json::Null),
            ("layers_to_transform".into(), self.layers_to_transform.as_ref().map_or(Json::Null, |l| Json::Array(l.iter().map(|&i| Json::from_u64(i as u64)).collect()))),
            ("lora_alpha".into(), num(self.alpha, "lora_alpha")?),
            ("lora_dropout".into(), if self.dropout == 0.0 { Json::from_u64(0) } else { num(self.dropout, "lora_dropout")? }),
            (
                "modules_to_save".into(),
                if self.modules_to_save.is_empty() {
                    Json::Null
                } else {
                    Json::Array(self.modules_to_save.iter().map(|s| str_(&crate::lora::saved::prefixed_saved_entry(s, prefix))).collect())
                },
            ),
            ("peft_type".into(), str_("LORA")),
            ("r".into(), Json::from_u64(self.r as u64)),
            ("rank_pattern".into(), Json::Object(self.rank_pattern.iter().map(|(k, v)| (path(k), Json::from_u64(*v as u64))).collect())),
            ("revision".into(), Json::Null),
            ("target_modules".into(), targets),
            ("task_type".into(), str_("CAUSAL_LM")),
            ("use_dora".into(), Json::Bool(self.use_dora)),
            ("use_rslora".into(), Json::Bool(self.use_rslora)),
        ];
        fields.sort_by(|a, b| a.0.cmp(&b.0));
        let mut out = String::from("{\n");
        for (i, (k, v)) in fields.iter().enumerate() {
            out.push_str("  ");
            json::write_string(k, &mut out);
            out.push_str(": ");
            out.push_str(&v.to_json());
            out.push_str(if i + 1 < fields.len() { ",\n" } else { "\n" });
        }
        out.push_str("}\n");
        Ok(out)
    }

    /// Parse a PEFT `adapter_config.json`. Honoured: `r`, `lora_alpha`, `lora_dropout`,
    /// `use_rslora`, `use_dora`, `target_modules` (a list, or `"all-linear"`), `rank_pattern`,
    /// `alpha_pattern`, `layers_to_transform` (with `layers_pattern` null or `"layers"`),
    /// `modules_to_save`, `bias: "none"`, `base_model_name_or_path`. Fields that only affect
    /// training-time initialisation or bookkeeping are ignored; any other field with a non-default
    /// value (`fan_in_fan_out`, ...) is `Unsupported`.
    pub fn from_json(j: &Json) -> Result<LoraConfig> {
        let fmt = |m: String| Error::Format(format!("{CONFIG_FILE}: {m}"));
        let obj = j.as_object().ok_or_else(|| fmt("not a JSON object".into()))?;
        let get = |k: &str| j.get(k).filter(|v| !v.is_null());
        match get("peft_type").and_then(Json::as_str) {
            Some("LORA") => {}
            Some("PREFIX_TUNING") => {
                return Err(Error::Unsupported(format!(
                    "{CONFIG_FILE}: peft_type \"PREFIX_TUNING\" is not supported (virtual prefix past_key_values are incompatible with recurrent GatedDeltaNet linear-attention states, Qwen4 QSA/PLE caches, and looped Inkling 2 KV slots; use LORA, DoRA, or IA3)"
                )));
            }
            other => return Err(Error::Unsupported(format!("{CONFIG_FILE}: peft_type {other:?} (only \"LORA\" or \"IA3\")"))),
        }
        match get("bias").map(|b| b.as_str()) {
            None | Some(Some("none")) => {}
            Some(b) => return Err(Error::Unsupported(format!("{CONFIG_FILE}: bias {b:?} (only \"none\")"))),
        }
        // fields that change nothing at inference, or are honoured below
        const KNOWN: [&str; 27] = [
            "peft_type", "bias", "r", "lora_alpha", "use_rslora", "use_dora", "target_modules", "rank_pattern", "alpha_pattern",
            "base_model_name_or_path", "revision", "task_type", "inference_mode", "lora_dropout", "init_lora_weights",
            "auto_mapping", "layers_pattern", "megatron_core", "loftq_config", "eva_config", "corda_config",
            "runtime_config", "peft_version", "qalora_group_size", "exclude_modules", "layers_to_transform",
            "modules_to_save",
        ];
        for (k, v) in obj {
            let default_like = match v {
                Json::Null | Json::Bool(false) => true,
                Json::Object(o) => o.is_empty(),
                Json::Array(a) => a.is_empty(),
                Json::String(s) => s.is_empty(),
                _ => false,
            };
            if !KNOWN.contains(&k.as_str()) && !default_like {
                return Err(Error::Unsupported(format!("{CONFIG_FILE}: {k} = {} is not supported", v.to_json())));
            }
        }
        // initialisations that assume a modified base model (PiSSA/OLoRA/CorDA replace W by a
        // residual, LoftQ re-quantises it): such adapters are wrong on the original weights
        match get("init_lora_weights") {
            None | Some(Json::Bool(_)) => {}
            Some(Json::String(s)) if ["gaussian", "eva", "orthogonal"].contains(&s.as_str()) => {}
            Some(v) => return Err(Error::Unsupported(format!("{CONFIG_FILE}: init_lora_weights {} (adapters that need a modified base model, e.g. PiSSA, OLoRA, CorDA or LoftQ, are not supported)", v.to_json()))),
        }
        if get("exclude_modules").is_some_and(|v| !matches!(v, Json::Array(a) if a.is_empty())) {
            return Err(Error::Unsupported(format!("{CONFIG_FILE}: exclude_modules is not supported")));
        }
        // layer filter: an index or a list (PEFT applies it to suffix matches); the layer
        // list of our models is `model.layers`, so `layers_pattern` may only name it
        let layers_to_transform = match get("layers_to_transform") {
            None => None,
            Some(Json::Array(a)) => Some(a.iter().map(|v| v.as_u64().and_then(|v| usize::try_from(v).ok()).ok_or_else(|| fmt("layers_to_transform entries must be integers".into()))).collect::<Result<Vec<_>>>()?),
            Some(v) => Some(vec![v.as_u64().and_then(|v| usize::try_from(v).ok()).ok_or_else(|| fmt("layers_to_transform must be an integer or a list".into()))?]),
        };
        match get("layers_pattern") {
            None => {}
            Some(Json::String(s)) if s.is_empty() || s == "layers" => {}
            Some(Json::Array(a)) if a.is_empty() || (a.len() == 1 && a[0].as_str() == Some("layers")) => {}
            Some(v) => return Err(Error::Unsupported(format!("{CONFIG_FILE}: layers_pattern {} (only \"layers\")", v.to_json()))),
        }
        let r = get("r").and_then(Json::as_u64).and_then(|v| usize::try_from(v).ok()).ok_or_else(|| fmt("r must be a non-negative integer".into()))?;
        let alpha = get("lora_alpha").and_then(Json::as_f64).ok_or_else(|| fmt("lora_alpha must be a number".into()))?;
        let use_rslora = match get("use_rslora") {
            None => false,
            Some(v) => v.as_bool().ok_or_else(|| fmt("use_rslora must be a boolean".into()))?,
        };
        let use_dora = match get("use_dora") {
            None => false,
            Some(v) => v.as_bool().ok_or_else(|| fmt("use_dora must be a boolean".into()))?,
        };
        let dropout = match get("lora_dropout") {
            None => 0.0,
            Some(v) => v.as_f64().ok_or_else(|| fmt("lora_dropout must be a number".into()))?,
        };
        let target_modules = match get("target_modules") {
            Some(Json::String(s)) if s.eq_ignore_ascii_case("all-linear") => Targets::AllLinear,
            Some(Json::String(s)) => return Err(Error::Unsupported(format!("{CONFIG_FILE}: target_modules regex {s:?} (use a list of names or \"all-linear\")"))),
            // paths under `model.language_model.` (Qwen3.5) read as `model.layers.`
            Some(Json::Array(a)) => Targets::Modules(a.iter().map(|t| t.as_str().map(canonical_path).ok_or_else(|| fmt("target_modules entries must be strings".into()))).collect::<Result<_>>()?),
            _ => return Err(fmt("target_modules must be a list of names or \"all-linear\"".into())),
        };
        let pattern = |k: &str| -> Result<Vec<(String, Json)>> {
            match get(k) {
                None => Ok(vec![]),
                Some(Json::Object(o)) => Ok(o.iter().map(|(k, v)| (canonical_path(k), v.clone())).collect()),
                Some(_) => Err(fmt(format!("{k} must be an object"))),
            }
        };
        let rank_pattern = pattern("rank_pattern")?
            .into_iter()
            .map(|(k, v)| Ok((k, v.as_u64().and_then(|v| usize::try_from(v).ok()).ok_or_else(|| fmt("rank_pattern values must be integers".into()))?)))
            .collect::<Result<_>>()?;
        let alpha_pattern = pattern("alpha_pattern")?
            .into_iter()
            .map(|(k, v)| Ok((k, v.as_f64().ok_or_else(|| fmt("alpha_pattern values must be numbers".into()))?)))
            .collect::<Result<_>>()?;
        let modules_to_save = match get("modules_to_save") {
            None => vec![],
            Some(Json::Array(a)) => a.iter().map(|v| v.as_str().map(canonical_path).ok_or_else(|| fmt("modules_to_save entries must be strings".into()))).collect::<Result<Vec<_>>>()?,
            Some(_) => return Err(fmt("modules_to_save must be a list of strings".into())),
        };
        Ok(LoraConfig {
            r,
            alpha,
            target_modules,
            use_rslora,
            use_dora,
            dropout,
            rank_pattern,
            alpha_pattern,
            layers_to_transform,
            modules_to_save,
            seed: 0,
            base_model_name_or_path: get("base_model_name_or_path").and_then(Json::as_str).map(str::to_string),
        })
    }
}
