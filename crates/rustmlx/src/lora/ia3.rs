//! Infused Adapter by Inhibiting and Amplifying Inner Activations (IA³, `peft_type = "IA3"`;
//! `docs/FP_CONTRACT_DORA.md` §3): PEFT `IA3Config` JSON & `.ia3_l` safetensors save/load,
//! output-scaled (`[out, 1]`) and pre-projection input-scaled (`[1, in]`) 2-D and 3-D MoE
//! forward application, and exact dense weight/bias `merge_into`.

use super::adapter::{LoraAdapter, LoraLayer, next_adapter_id};
use super::config::{Targets, canonical_path, prefixed_path};
use super::io::peft_prefix;
use super::saved::{self, SavedKind, SavedModule};
use super::{CONFIG_FILE, LoraConfig, Module, PEFT_PREFIX, WEIGHTS_FILE};
use crate::json::{self, Json};
use crate::nn::{Config, LlamaModel};
use crate::safetensors::SafeTensors;
use crate::{Array, BinaryOp, Dtype, Error, Result};
use std::collections::HashMap;
use std::path::Path;

/// Per-layer IA³ learned scaling vector `l` (`ia3_l`) and feedforward (input-scaling) flag.
#[derive(Clone)]
pub(crate) struct Ia3State {
    /// `F32 [out, 1]` / `[E, out, 1]` when `!is_feedforward`; `F32 [1, in]` / `[E, 1, in]` when `is_feedforward`.
    pub l: Array,
    pub is_feedforward: bool,
}

/// Hugging Face PEFT-compatible `IA3Config` (`"peft_type": "IA3"`, `docs/FP_CONTRACT_DORA.md` §3).
#[derive(Clone, Debug, PartialEq)]
pub struct Ia3Config {
    pub target_modules: Targets,
    pub feedforward_modules: Vec<String>,
    pub init_ia3_weights: bool,
    pub layers_to_transform: Option<Vec<usize>>,
    pub modules_to_save: Vec<String>,
    pub base_model_name_or_path: Option<String>,
}

impl Default for Ia3Config {
    fn default() -> Self {
        Ia3Config {
            target_modules: Targets::Modules(vec!["k_proj".into(), "v_proj".into(), "down_proj".into()]),
            feedforward_modules: vec!["down_proj".into()],
            init_ia3_weights: true,
            layers_to_transform: None,
            modules_to_save: vec![],
            base_model_name_or_path: None,
        }
    }
}

/// Training-CLI flags that configure only LoRA / DoRA adapters (IA³ has no rank, alpha, `lora_A`
/// / `lora_B` pair, random init or dropout).
const LORA_ONLY_CLI_FLAGS: [&str; 8] =
    ["--rank", "--alpha", "--rslora", "--dropout", "--seed", "--rank-pattern", "--alpha-pattern", "--loraplus-lr-ratio"];

/// Refuses explicitly passed adapter-creation flags that would be ignored: the LoRA-only flags
/// with `--ia3`, and `--feedforward-modules` without it. `seen` holds every `--flag` the user passed.
pub fn check_ia3_cli_flags<'a>(use_ia3: bool, seen: impl IntoIterator<Item = &'a str>) -> Result<()> {
    let seen: Vec<&str> = seen.into_iter().collect();
    if use_ia3 {
        let bad: Vec<&str> = LORA_ONLY_CLI_FLAGS.into_iter().filter(|f| seen.contains(f)).collect();
        if !bad.is_empty() {
            return Err(Error::InvalidArgument(format!("{} configure LoRA adapters only and do not apply with --ia3", bad.join(", "))));
        }
    } else if seen.contains(&"--feedforward-modules") {
        return Err(Error::InvalidArgument("--feedforward-modules configures IA3 adapters only: pass --ia3".into()));
    }
    Ok(())
}

impl Ia3Config {
    /// Recommended IA³ targets for `c`: `k_proj, v_proj, down_proj` (plus `in_proj_qkv, out_proj`
    /// on hybrid linear-attention layers) on dense/hybrid models, and `k_proj, v_proj, o_proj`
    /// (`feedforward_modules = ["o_proj"]`) on MoE models so default IA³ adapters stay compact 2-D.
    pub fn for_model(c: &Config) -> Self {
        if c.moe.is_some() {
            let mut targets = vec!["k_proj".into(), "v_proj".into(), "o_proj".into()];
            let mut ffn = vec!["o_proj".into()];
            if c.hybrid.is_some() {
                targets.extend(["in_proj_qkv".into(), "out_proj".into()]);
                ffn.push("out_proj".into());
            }
            Ia3Config { target_modules: Targets::Modules(targets), feedforward_modules: ffn, ..Self::default() }
        } else if c.hybrid.is_some() {
            Ia3Config {
                target_modules: Targets::Modules(vec![
                    "k_proj".into(),
                    "v_proj".into(),
                    "down_proj".into(),
                    "in_proj_qkv".into(),
                    "out_proj".into(),
                ]),
                feedforward_modules: vec!["down_proj".into(), "out_proj".into()],
                ..Self::default()
            }
        } else {
            Self::default()
        }
    }

    pub(crate) fn as_lora_selector(&self) -> LoraConfig {
        LoraConfig {
            r: 1,
            alpha: 1.0,
            target_modules: self.target_modules.clone(),
            layers_to_transform: self.layers_to_transform.clone(),
            modules_to_save: self.modules_to_save.clone(),
            base_model_name_or_path: self.base_model_name_or_path.clone(),
            ..LoraConfig::default()
        }
    }

    fn ffn_selector(&self) -> LoraConfig {
        LoraConfig {
            r: 1,
            alpha: 1.0,
            target_modules: Targets::Modules(self.feedforward_modules.clone()),
            layers_to_transform: self.layers_to_transform.clone(),
            ..LoraConfig::default()
        }
    }

    pub fn targets_at(&self, c: &Config, layer: usize, m: Module) -> bool {
        self.as_lora_selector().targets_at(c, layer, m)
    }

    pub fn is_feedforward_at(&self, c: &Config, layer: usize, m: Module) -> bool {
        !self.feedforward_modules.is_empty() && self.ffn_selector().targets_at(c, layer, m)
    }

    pub fn validate(&self, c: &Config) -> Result<()> {
        self.as_lora_selector().validate(c)?;
        if !self.feedforward_modules.is_empty() {
            let ffn_sel = self.ffn_selector();
            ffn_sel.validate(c)?;
            for entry in &self.feedforward_modules {
                let direct = match &self.target_modules {
                    Targets::AllLinear => true,
                    Targets::Modules(tl) => tl.iter().any(|t| canonical_path(t) == canonical_path(entry)),
                };
                if direct {
                    continue;
                }
                let single = LoraConfig {
                    r: 1,
                    alpha: 1.0,
                    target_modules: Targets::Modules(vec![entry.clone()]),
                    layers_to_transform: self.layers_to_transform.clone(),
                    ..LoraConfig::default()
                };
                let matched_in_targets = (0..c.num_layers).any(|i| {
                    Module::ALL.into_iter().any(|m| m.exists(c, i) && single.targets_at(c, i, m) && self.targets_at(c, i, m))
                });
                if !matched_in_targets {
                    return Err(Error::InvalidArgument(format!(
                        "IA3 feedforward_modules entry {entry:?} must be a subset of target_modules"
                    )));
                }
            }
            for i in 0..c.num_layers {
                for m in Module::ALL {
                    if m.exists(c, i)
                        && self.targets_at(c, i, m)
                        && ffn_sel.targets_at(c, i, m)
                        && !matches!(m, Module::Down | Module::SharedDown | Module::O | Module::OutProj)
                    {
                        return Err(Error::Unsupported(format!(
                            "IA3 feedforward_modules does not support input-shared projection {}.{} (supported input-scaled modules: down_proj, o_proj, out_proj)",
                            m.parent(),
                            m.name()
                        )));
                    }
                }
            }
        }
        Ok(())
    }

    pub fn to_json(&self) -> Result<String> {
        self.to_json_in("model.")
    }

    pub(crate) fn to_json_in(&self, prefix: &str) -> Result<String> {
        let str_ = |s: &str| Json::String(s.to_string());
        let path = |s: &str| prefixed_path(&canonical_path(s), prefix);
        let targets = match &self.target_modules {
            Targets::AllLinear => str_("all-linear"),
            Targets::Modules(l) => Json::Array(l.iter().map(|s| str_(&path(s))).collect()),
        };
        let ffn = Json::Array(self.feedforward_modules.iter().map(|s| str_(&path(s))).collect());
        let mut fields: Vec<(String, Json)> = vec![
            ("base_model_name_or_path".into(), self.base_model_name_or_path.as_deref().map_or(Json::Null, str_)),
            ("exclude_modules".into(), Json::Null),
            ("fan_in_fan_out".into(), Json::Bool(false)),
            ("feedforward_modules".into(), ffn),
            ("inference_mode".into(), Json::Bool(true)),
            ("init_ia3_weights".into(), Json::Bool(self.init_ia3_weights)),
            ("layers_pattern".into(), Json::Null),
            (
                "layers_to_transform".into(),
                self.layers_to_transform
                    .as_ref()
                    .map_or(Json::Null, |l| Json::Array(l.iter().map(|&i| Json::from_u64(i as u64)).collect())),
            ),
            (
                "modules_to_save".into(),
                if self.modules_to_save.is_empty() {
                    Json::Null
                } else {
                    Json::Array(self.modules_to_save.iter().map(|s| str_(&saved::prefixed_saved_entry(s, prefix))).collect())
                },
            ),
            ("peft_type".into(), str_("IA3")),
            ("revision".into(), Json::Null),
            ("target_modules".into(), targets),
            ("task_type".into(), str_("CAUSAL_LM")),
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

    pub fn from_json(j: &Json) -> Result<Ia3Config> {
        let fmt = |m: String| Error::Format(format!("{CONFIG_FILE}: {m}"));
        let obj = j.as_object().ok_or_else(|| fmt("not a JSON object".into()))?;
        let get = |k: &str| j.get(k).filter(|v| !v.is_null());
        match get("peft_type").and_then(Json::as_str) {
            Some("IA3") => {}
            other => return Err(Error::Unsupported(format!("{CONFIG_FILE}: expected peft_type \"IA3\", got {other:?}"))),
        }
        const KNOWN: [&str; 15] = [
            "peft_type", "target_modules", "feedforward_modules", "init_ia3_weights", "fan_in_fan_out",
            "modules_to_save", "base_model_name_or_path", "revision", "task_type", "inference_mode",
            "auto_mapping", "peft_version", "exclude_modules", "layers_to_transform", "layers_pattern",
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
        if get("fan_in_fan_out").and_then(Json::as_bool) == Some(true) {
            return Err(Error::Unsupported(format!("{CONFIG_FILE}: fan_in_fan_out = true is not supported")));
        }
        if get("exclude_modules").is_some_and(|v| !matches!(v, Json::Array(a) if a.is_empty())) {
            return Err(Error::Unsupported(format!("{CONFIG_FILE}: exclude_modules is not supported")));
        }
        let layers_to_transform = match get("layers_to_transform") {
            None => None,
            Some(Json::Array(a)) => Some(
                a.iter()
                    .map(|v| v.as_u64().and_then(|v| usize::try_from(v).ok()).ok_or_else(|| fmt("layers_to_transform entries must be integers".into())))
                    .collect::<Result<Vec<_>>>()?,
            ),
            Some(v) => Some(vec![v.as_u64().and_then(|v| usize::try_from(v).ok()).ok_or_else(|| fmt("layers_to_transform must be an integer or list".into()))?]),
        };
        match get("layers_pattern") {
            None => {}
            Some(Json::String(s)) if s.is_empty() || s == "layers" => {}
            Some(Json::Array(a)) if a.is_empty() || (a.len() == 1 && a[0].as_str() == Some("layers")) => {}
            Some(v) => return Err(Error::Unsupported(format!("{CONFIG_FILE}: layers_pattern {} (only \"layers\")", v.to_json()))),
        }
        let target_modules = match get("target_modules") {
            Some(Json::String(s)) if s.eq_ignore_ascii_case("all-linear") => Targets::AllLinear,
            Some(Json::String(s)) => return Err(Error::Unsupported(format!("{CONFIG_FILE}: target_modules regex {s:?}"))),
            Some(Json::Array(a)) => Targets::Modules(
                a.iter()
                    .map(|t| t.as_str().map(canonical_path).ok_or_else(|| fmt("target_modules entries must be strings".into())))
                    .collect::<Result<_>>()?,
            ),
            _ => return Err(fmt("target_modules must be a list of names or \"all-linear\"".into())),
        };
        let feedforward_modules = match get("feedforward_modules") {
            None => vec![],
            Some(Json::Array(a)) => a
                .iter()
                .map(|t| t.as_str().map(canonical_path).ok_or_else(|| fmt("feedforward_modules entries must be strings".into())))
                .collect::<Result<_>>()?,
            Some(_) => return Err(fmt("feedforward_modules must be a list of strings".into())),
        };
        let init_ia3_weights = match get("init_ia3_weights") {
            None => true,
            Some(v) => v.as_bool().ok_or_else(|| fmt("init_ia3_weights must be a boolean".into()))?,
        };
        let modules_to_save = match get("modules_to_save") {
            None => vec![],
            Some(Json::Array(a)) => a
                .iter()
                .map(|v| v.as_str().map(canonical_path).ok_or_else(|| fmt("modules_to_save entries must be strings".into())))
                .collect::<Result<_>>()?,
            Some(_) => return Err(fmt("modules_to_save must be a list of strings".into())),
        };
        Ok(Ia3Config {
            target_modules,
            feedforward_modules,
            init_ia3_weights,
            layers_to_transform,
            modules_to_save,
            base_model_name_or_path: get("base_model_name_or_path").and_then(Json::as_str).map(str::to_string),
        })
    }
}

pub(crate) fn want_ia3_shape(c: &Config, layer: usize, m: Module, is_ffn: bool) -> Vec<usize> {
    let (fin, fout) = m.dims_at(c, layer);
    let pair = if is_ffn { [1, fin] } else { [fout, 1] };
    if m.is_moe_expert(c, layer) {
        let e = c.moe.as_ref().map_or(0, |mc| mc.num_experts);
        vec![e, pair[0], pair[1]]
    } else {
        vec![pair[0], pair[1]]
    }
}

/// Pre-projection input scaling for 2-D `feedforward_modules` IA³ (`docs/FP_CONTRACT_DORA.md` §3).
pub(crate) fn scale_input(x: &Array, lora: Option<&LoraLayer>) -> Result<Array> {
    let Some(l) = lora else {
        return Ok(x.clone());
    };
    let Some(ia3) = &l.ia3 else {
        return Ok(x.clone());
    };
    if !ia3.is_feedforward {
        return Ok(x.clone());
    }
    let vec1d = ia3.l.try_reshape(&[ia3.l.size()])?;
    x.try_astype(Dtype::F32)?.try_binary(&vec1d, BinaryOp::Mul)?.try_astype(x.dtype())
}

/// Pre-projection input scaling for 3-D packed MoE `feedforward_modules` IA³ (`[E, 1, in]`).
pub(crate) fn scale_input_gathered(x: &Array, idx: &Array, lora: Option<&LoraLayer>) -> Result<Array> {
    let Some(l) = lora else {
        return Ok(x.clone());
    };
    let Some(ia3) = &l.ia3 else {
        return Ok(x.clone());
    };
    if !ia3.is_feedforward {
        return Ok(x.clone());
    }
    let &[e, _, fin] = ia3.l.shape() else {
        return Err(Error::Internal("MoE IA3 feedforward tensor must be 3-D [E, 1, in]".into()));
    };
    let flat = ia3.l.try_reshape(&[e, fin])?;
    let idx_flat = idx.try_reshape(&[idx.size()])?;
    let factor = flat.try_take_rows(&idx_flat)?.try_reshape(x.shape())?;
    x.try_astype(Dtype::F32)?.try_binary(&factor, BinaryOp::Mul)?.try_astype(x.dtype())
}

/// Post-projection output scaling for 2-D IA³ (`!is_feedforward`: `R_dt(f32(base) * l)`).
pub(crate) fn apply_ia3_2d(ia3: &Ia3State, base: &Array) -> Result<Array> {
    if ia3.is_feedforward {
        return Ok(base.clone());
    }
    let vec1d = ia3.l.try_reshape(&[ia3.l.size()])?;
    base.try_astype(Dtype::F32)?.try_binary(&vec1d, BinaryOp::Mul)?.try_astype(base.dtype())
}

/// Post-projection output scaling for 3-D packed MoE IA³ (`!is_feedforward`: `[E, out, 1]`).
pub(crate) fn apply_ia3_gathered(ia3: &Ia3State, idx: &Array, base: &Array) -> Result<Array> {
    if ia3.is_feedforward {
        return Ok(base.clone());
    }
    let &[e, fout, _] = ia3.l.shape() else {
        return Err(Error::Internal("MoE IA3 output tensor must be 3-D [E, out, 1]".into()));
    };
    let flat = ia3.l.try_reshape(&[e, fout])?;
    let idx_flat = idx.try_reshape(&[idx.size()])?;
    let factor = flat.try_take_rows(&idx_flat)?.try_reshape(base.shape())?;
    base.try_astype(Dtype::F32)?.try_binary(&factor, BinaryOp::Mul)?.try_astype(base.dtype())
}

/// Exact dense IA³ weight merge (`diag(l) @ W` when `[out, 1]`, `W @ diag(l)` when `[1, in]`,
/// and batched 3-D `[E, ...]` on MoE).
pub(crate) fn merge_ia3_weight(w: &Array, ia3: &Ia3State, dt_out: Dtype) -> Result<Array> {
    w.try_astype(Dtype::F32)?.try_binary(&ia3.l, BinaryOp::Mul)?.try_astype(dt_out)?.try_contiguous()
}

/// Scale dense `bias` (`[out]`) by `l.reshape([out])` when `!ia3.is_feedforward`; leave `None`
/// (or cast to `target_dt`) when `ia3.is_feedforward` (`docs/FP_CONTRACT_DORA.md` §3).
pub(crate) fn merge_ia3_bias(bias: &Array, ia3: &Ia3State, dt_out: Dtype) -> Result<Option<Array>> {
    if ia3.is_feedforward {
        if bias.dtype() != dt_out {
            Ok(Some(bias.try_astype(dt_out)?.try_contiguous()?))
        } else {
            Ok(None)
        }
    } else {
        let vec1d = ia3.l.try_reshape(&[ia3.l.size()])?;
        Ok(Some(bias.try_astype(Dtype::F32)?.try_binary(&vec1d, BinaryOp::Mul)?.try_astype(dt_out)?.try_contiguous()?))
    }
}

impl LoraAdapter {
    /// Construct a fresh IA³ adapter (`peft_type = "IA3"`; `ia3_l = 1.0_f32` when
    /// `config.init_ia3_weights == true`, leaving base model outputs 0-ULP bit-identical).
    pub fn new_ia3(model: &LlamaModel, config: Ia3Config) -> Result<LoraAdapter> {
        model.check_adapters_supported()?;
        if model.is_f32_residual() {
            return Err(Error::Unsupported("IA3 is not supported on --f32-residual models".into()));
        }
        let c = &model.config;
        super::config::refuse_gemma4_expert_targets(model, &config.target_modules)?;
        config.validate(c)?;
        let dev = model.device;
        let init_val = if config.init_ia3_weights { 1.0f32 } else { 0.0f32 };
        let empty = Array::from_slice(&[], &[0], dev)?;
        let id = next_adapter_id();
        let mut layers = Vec::with_capacity(c.num_layers);
        for i in 0..c.num_layers {
            let mut slots: [Option<LoraLayer>; Module::COUNT] = Default::default();
            for m in Module::ALL {
                if !config.targets_at(c, i, m) || !m.exists(c, i) {
                    continue;
                }
                let is_ffn = config.is_feedforward_at(c, i, m);
                let shape = want_ia3_shape(c, i, m, is_ffn);
                let l = Array::scalar(init_val, dev)?.try_broadcast_to(&shape)?.try_contiguous()?;
                slots[m.index()] = Some(LoraLayer::build(
                    empty.clone(),
                    empty.clone(),
                    1.0,
                    None,
                    None,
                    Some(Ia3State { l, is_feedforward: is_ffn }),
                ));
            }
            layers.push(slots);
        }
        let saved_kinds = saved::resolve(&config.modules_to_save, model)?;
        if !saved_kinds.is_empty() && super::adapter::attached_has_installed(model) {
            return Err(Error::InvalidArgument(
                "model.adapter has installed modules_to_save weights: detach it first with LoraAdapter::detach_from".into(),
            ));
        }
        let mut saved = Vec::with_capacity(saved_kinds.len());
        for kind in saved_kinds {
            let w = kind.model_weight(model)?;
            let master = w.try_astype(Dtype::F32)?.try_contiguous()?;
            saved.push(SavedModule { kind, master, target_dtype: w.dtype(), original: w.clone(), installed: Some(w.clone()), inherited: None });
        }
        let all_eval: Vec<&Array> = layers
            .iter()
            .flatten()
            .flatten()
            .filter_map(|l| l.ia3.as_ref().map(|s| &s.l))
            .chain(saved.iter().map(|s| &s.master))
            .collect();
        crate::eval(&all_eval)?;
        let lora_cfg = config.as_lora_selector();
        Ok(LoraAdapter { config: lora_cfg, ia3_cfg: Some(config), layers, saved, prefix: peft_prefix(model), id })
    }
}

pub(super) fn save_ia3(adapter: &LoraAdapter, ia3_cfg: &Ia3Config, dir: &Path, unstack_peft_experts: bool) -> Result<()> {
    std::fs::create_dir_all(dir).map_err(|e| Error::Io(format!("{}: {e}", dir.display())))?;
    let mut owned: Vec<(String, Array)> = Vec::new();
    let mut num_experts_seen = None;
    for (i, l) in adapter.layers.iter().enumerate() {
        for m in Module::ALL {
            if let Some(x) = &l[m.index()]
                && let Some(ia3) = &x.ia3
            {
                if let Some(ne) = x.num_experts()
                    && unstack_peft_experts
                {
                    num_experts_seen = Some(ne);
                    let d1 = ia3.l.shape()[1];
                    let d2 = ia3.l.shape()[2];
                    for e in 0..ne {
                        let path = format!("{}layers.{i}.mlp.experts.{e}.{}", adapter.prefix, m.name());
                        let le = ia3.l.try_slice(0, e, e + 1)?.try_reshape(&[d1, d2])?.try_contiguous()?;
                        owned.push((format!("{PEFT_PREFIX}{path}.ia3_l"), le));
                    }
                } else {
                    let path = if x.num_experts().is_some() {
                        format!("{}layers.{i}.mlp.switch_mlp.{}", adapter.prefix, m.name())
                    } else {
                        m.path_in(&adapter.prefix, i)
                    };
                    owned.push((format!("{PEFT_PREFIX}{path}.ia3_l"), ia3.l.clone()));
                }
            }
        }
    }
    for s in &adapter.saved {
        owned.push((s.kind.peft_name(&adapter.prefix), s.master.clone()));
    }
    let mut cfg_out = ia3_cfg.clone();
    if let Some(ne) = num_experts_seen {
        let mut exp_targets = Vec::new();
        let mut exp_ffn = Vec::new();
        for (i, l) in adapter.layers.iter().enumerate() {
            for m in Module::ALL {
                if let Some(x) = &l[m.index()]
                    && let Some(ia3) = &x.ia3
                {
                    if x.num_experts().is_some() {
                        for e in 0..ne {
                            let p = format!("{}layers.{i}.mlp.experts.{e}.{}", adapter.prefix, m.name());
                            if ia3.is_feedforward {
                                exp_ffn.push(p.clone());
                            }
                            exp_targets.push(p);
                        }
                    } else {
                        let p = m.path_in(&adapter.prefix, i);
                        if ia3.is_feedforward {
                            exp_ffn.push(p.clone());
                        }
                        exp_targets.push(p);
                    }
                }
            }
        }
        cfg_out.target_modules = Targets::Modules(exp_targets);
        cfg_out.feedforward_modules = exp_ffn;
        cfg_out.layers_to_transform = None;
    }
    let cfg_text = cfg_out.to_json_in(&adapter.prefix)?;
    if num_experts_seen.is_some() {
        let eval_refs: Vec<&Array> = owned.iter().map(|(_, a)| a).collect();
        crate::eval(&eval_refs)?;
    }
    let refs: Vec<(&str, &Array)> = owned.iter().map(|(n, a)| (n.as_str(), a)).collect();
    crate::safetensors::save(dir.join(WEIGHTS_FILE), &refs, &[("format", "pt")])?;
    super::io::write_atomic_text(&dir.join(CONFIG_FILE), &cfg_text)
}

fn parse_uint(s: &str) -> Option<usize> {
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) || (s.len() > 1 && s.starts_with('0')) {
        return None;
    }
    s.parse().ok()
}

fn strip_ia3_suffix(rest: &str) -> Option<&str> {
    rest.strip_suffix(".ia3_l.weight").or_else(|| rest.strip_suffix(".ia3_l"))
}

pub(super) fn load_ia3(dir: &Path, j: &Json, model: &LlamaModel, allow_saved: bool) -> Result<LoraAdapter> {
    let ia3_cfg = Ia3Config::from_json(j)?;
    let c = &model.config;
    super::config::refuse_gemma4_expert_targets(model, &ia3_cfg.target_modules)?;
    ia3_cfg.validate(c)?;
    let saved_kinds = saved::resolve(&ia3_cfg.modules_to_save, model)?;
    if !allow_saved && !saved_kinds.is_empty() {
        return Err(Error::InvalidArgument(
            "this IA3 adapter has modules_to_save: use LoraAdapter::load_into(dir, &mut model)".into(),
        ));
    }
    let st = SafeTensors::open(dir.join(WEIGHTS_FILE), model.device)?;
    let fmt = |m: String| Error::Format(format!("{WEIGHTS_FILE}: {m}"));
    let num_experts = c.moe.as_ref().map_or(0, |mc| mc.num_experts);
    let mut loaded_l: Vec<[Option<Array>; Module::COUNT]> = (0..c.num_layers).map(|_| Default::default()).collect();
    let mut per_exp: HashMap<(usize, Module), Vec<Option<Array>>> = HashMap::new();
    let mut saved_loaded: HashMap<SavedKind, Array> = HashMap::new();

    for name in st.names() {
        if let Some(kind) = saved::parse_saved_name(name, c.num_layers) {
            if !saved_kinds.contains(&kind) {
                return Err(fmt(format!("tensor {name:?} is for a module not in modules_to_save")));
            }
            let want = kind.model_weight(model)?;
            let t = st.get(name)?;
            if t.shape() != want.shape() || !t.dtype().is_float() {
                return Err(fmt(format!("tensor {name:?} shape/dtype mismatch")));
            }
            if saved_loaded.insert(kind, t.try_astype(Dtype::F32)?.try_contiguous()?).is_some() {
                return Err(fmt(format!("tensor {name:?}: duplicate saved module")));
            }
            continue;
        }
        let rest = name.strip_prefix(PEFT_PREFIX).ok_or_else(|| fmt(format!("unknown IA3 tensor {name:?}")))?;
        let rest = rest
            .strip_prefix("model.layers.")
            .or_else(|| rest.strip_prefix("model.language_model.layers."))
            .ok_or_else(|| fmt(format!("unknown IA3 tensor {name:?}")))?;
        if let Some((ls, after_exp)) = rest.split_once(".mlp.experts.") {
            let layer = parse_uint(ls).filter(|&l| l < c.num_layers).ok_or_else(|| fmt(format!("invalid layer in {name:?}")))?;
            let mod_path = strip_ia3_suffix(after_exp).ok_or_else(|| fmt(format!("expected .ia3_l suffix in {name:?}")))?;
            let (es, proj) = mod_path.split_once('.').ok_or_else(|| fmt(format!("invalid expert path in {name:?}")))?;
            let exp_idx = parse_uint(es).ok_or_else(|| fmt(format!("invalid expert index in {name:?}")))?;
            let m = [Module::Gate, Module::Up, Module::Down].into_iter().find(|m| m.name() == proj).ok_or_else(|| fmt(format!("unknown expert module in {name:?}")))?;
            if !m.is_moe_expert(c, layer) || num_experts == 0 || exp_idx >= num_experts {
                return Err(fmt(format!("expert tensor {name:?} out of range")));
            }
            if !ia3_cfg.targets_at(c, layer, m) {
                return Err(fmt(format!("tensor {name:?} is not targeted")));
            }
            let is_ffn = ia3_cfg.is_feedforward_at(c, layer, m);
            let want3 = want_ia3_shape(c, layer, m, is_ffn);
            let want2 = [want3[1], want3[2]];
            let t = st.get(name)?;
            if t.shape() != want2 || !t.dtype().is_float() {
                return Err(fmt(format!("tensor {name:?} has shape {:?}, expected {want2:?}", t.shape())));
            }
            let vec_e = per_exp.entry((layer, m)).or_insert_with(|| vec![None; num_experts]);
            if vec_e[exp_idx].is_some() {
                return Err(fmt(format!("duplicate expert {exp_idx} IA3 tensor {name:?}")));
            }
            vec_e[exp_idx] = Some(t.try_astype(Dtype::F32)?.try_reshape(&[1, want2[0], want2[1]])?);
            continue;
        }
        let (ls, mod_rest) = rest.split_once('.').ok_or_else(|| fmt(format!("invalid IA3 tensor {name:?}")))?;
        let layer = parse_uint(ls).filter(|&l| l < c.num_layers).ok_or_else(|| fmt(format!("invalid layer in {name:?}")))?;
        let mod_path = strip_ia3_suffix(mod_rest).ok_or_else(|| fmt(format!("expected .ia3_l suffix in {name:?}")))?;
        let (m, is_exp) = if let Some(ex) = mod_path.strip_prefix("mlp.switch_mlp.") {
            let m = [Module::Gate, Module::Up, Module::Down].into_iter().find(|m| m.name() == ex).ok_or_else(|| fmt(format!("unknown switch_mlp module in {name:?}")))?;
            (m, true)
        } else {
            let norm_mod = mod_path
                .replace("feed_forward.shared_expert.", "mlp.shared_expert.")
                .replace("feed_forward.shared_experts.", "mlp.shared_expert.")
                .replace("mlp.shared_experts.", "mlp.shared_expert.");
            let m = Module::ALL.into_iter().find(|m| format!("{}.{}", m.parent(), m.name()) == norm_mod).ok_or_else(|| fmt(format!("unknown IA3 module in {name:?}")))?;
            (m, false)
        };
        if is_exp != m.is_moe_expert(c, layer) || !ia3_cfg.targets_at(c, layer, m) || !m.exists(c, layer) {
            return Err(fmt(format!("tensor {name:?} does not match targeted model layout")));
        }
        let is_ffn = ia3_cfg.is_feedforward_at(c, layer, m);
        let want = want_ia3_shape(c, layer, m, is_ffn);
        let t = st.get(name)?;
        if t.shape() != want.as_slice() || !t.dtype().is_float() {
            return Err(fmt(format!("tensor {name:?} has shape {:?}, expected {want:?}", t.shape())));
        }
        let slot = &mut loaded_l[layer][m.index()];
        if slot.is_some() {
            return Err(fmt(format!("duplicate IA3 tensor {name:?}")));
        }
        *slot = Some(t.try_astype(Dtype::F32)?.try_contiguous()?);
    }

    for ((layer, m), planes) in per_exp {
        if let Some(miss) = planes.iter().position(Option::is_none) {
            return Err(fmt(format!("layer {layer} mlp.experts.{} missing expert {miss} ia3_l", m.name())));
        }
        let unwrapped: Vec<Array> = planes.into_iter().flatten().collect();
        let refs: Vec<&Array> = unwrapped.iter().collect();
        loaded_l[layer][m.index()] = Some(Array::try_concatenate(&refs, 0)?.try_contiguous()?);
    }

    let prefix = peft_prefix(model);
    let empty = Array::from_slice(&[], &[0], model.device)?;
    let id = next_adapter_id();
    let mut layers = Vec::with_capacity(c.num_layers);
    for (i, slots) in loaded_l.into_iter().enumerate() {
        let mut out: [Option<LoraLayer>; Module::COUNT] = Default::default();
        for (m, l_opt) in Module::ALL.into_iter().zip(slots) {
            if !ia3_cfg.targets_at(c, i, m) || !m.exists(c, i) {
                continue;
            }
            let Some(l) = l_opt else {
                return Err(fmt(format!("missing {PEFT_PREFIX}{}.ia3_l", m.path_in_at(c, &prefix, i))));
            };
            let is_ffn = ia3_cfg.is_feedforward_at(c, i, m);
            out[m.index()] = Some(LoraLayer::build(
                empty.clone(),
                empty.clone(),
                1.0,
                None,
                None,
                Some(Ia3State { l, is_feedforward: is_ffn }),
            ));
        }
        layers.push(out);
    }
    let mut saved = Vec::with_capacity(saved_kinds.len());
    for kind in saved_kinds {
        let master = saved_loaded.remove(&kind).ok_or_else(|| fmt(format!("missing {}", kind.peft_name(&prefix))))?;
        let w = kind.model_weight(model)?;
        saved.push(SavedModule { kind, master, target_dtype: w.dtype(), original: w.clone(), installed: None, inherited: None });
    }
    let all_eval: Vec<&Array> = layers
        .iter()
        .flatten()
        .flatten()
        .filter_map(|l| l.ia3.as_ref().map(|s| &s.l))
        .chain(saved.iter().map(|s| &s.master))
        .collect();
    crate::eval(&all_eval)?;
    Ok(LoraAdapter { config: ia3_cfg.as_lora_selector(), ia3_cfg: Some(ia3_cfg), layers, saved, prefix, id })
}
