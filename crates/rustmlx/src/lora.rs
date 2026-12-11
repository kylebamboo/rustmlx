//! LoRA / QLoRA fine-tuning: low-rank adapters on the frozen linear layers of a
//! [`LlamaModel`] (dense, MLX-quantised or GGUF base weights), trained with AdamW, saved and
//! loaded in Hugging Face PEFT's layout.
//!
//! The adapted layer, its initialisation, scale and the training loss are pinned in
//! docs/FP_CONTRACT.md "LoRA": everything is a graph of bit-exact ops, so the loss curve and
//! every adapter weight are identical on the GPU and the CPU and on every run. A freshly
//! initialised adapter (B = 0) leaves every logit unchanged, bit for bit.
//!
//! Training takes one sequence ([`LoraTrainer::step`]), a right-padded [`Batch`]
//! ([`LoraTrainer::step_batch`]) or several accumulated micro-batches
//! ([`LoraTrainer::step_accum`]) per update. The GPU is needed for real models; the CPU stream
//! is the bit-exact reference for tests on small ones.
//!
//! ```no_run
//! use rustmlx::lora::{completion_mask, LoraAdapter, LoraConfig, LoraTrainer};
//! # fn f(mut model: rustmlx::nn::LlamaModel, tokens: Vec<u32>, prompt_len: usize) -> rustmlx::Result<()> {
//! model.adapter = Some(LoraAdapter::new(&model, LoraConfig::default())?);
//! let mut trainer = LoraTrainer::new(&model, 1e-4, 0.0)?;
//! let mask = completion_mask(prompt_len, tokens.len());
//! for _ in 0..100 {
//!     let stats = trainer.step(&mut model, &tokens, &mask)?; // loss, grad_norm
//! }
//! if let Some(a) = &model.adapter {
//!     a.save("my-adapter")?;
//! }
//! # Ok(()) }
//! ```

use crate::grad::value_and_grad;
use crate::json::{self, Json};
use crate::nn::{Config, LlamaModel};
use crate::optim::AdamW;
use crate::random::Key;
use crate::safetensors::SafeTensors;
use crate::{Array, BinaryOp, Dtype, Error, Result};
use std::path::Path;

/// PEFT's weights file name inside an adapter directory.
pub const WEIGHTS_FILE: &str = "adapter_model.safetensors";
/// PEFT's config file name inside an adapter directory.
pub const CONFIG_FILE: &str = "adapter_config.json";
/// Prefix of every tensor name: `PeftModel.base_model` (a `LoraModel`) `.model` (the
/// Hugging Face model), as PEFT's `get_peft_model_state_dict` writes it.
const PEFT_PREFIX: &str = "base_model.model.";

/// A linear layer of a decoder block that can carry an adapter, in the fixed order that
/// defines [`Module::index`] (used by initialisation keys and the parameter order).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Module {
    Q,
    K,
    V,
    O,
    Gate,
    Up,
    Down,
}

impl Module {
    pub const ALL: [Module; 7] = [Module::Q, Module::K, Module::V, Module::O, Module::Gate, Module::Up, Module::Down];

    /// Position in [`Module::ALL`] (0..6).
    pub fn index(self) -> usize {
        self as usize
    }

    /// The Hugging Face module name (`q_proj`, ..., `down_proj`).
    pub fn name(self) -> &'static str {
        match self {
            Module::Q => "q_proj",
            Module::K => "k_proj",
            Module::V => "v_proj",
            Module::O => "o_proj",
            Module::Gate => "gate_proj",
            Module::Up => "up_proj",
            Module::Down => "down_proj",
        }
    }

    fn parent(self) -> &'static str {
        match self {
            Module::Q | Module::K | Module::V | Module::O => "self_attn",
            _ => "mlp",
        }
    }

    /// Module path in a Hugging Face causal LM: `model.layers.{layer}.self_attn.q_proj`.
    pub fn path(self, layer: usize) -> String {
        format!("model.layers.{layer}.{}.{}", self.parent(), self.name())
    }

    /// (in, out) features of this layer in a model with `c`.
    pub fn dims(self, c: &Config) -> (usize, usize) {
        let (d, q, kv, f) = (c.hidden_size, c.num_heads * c.head_dim, c.num_kv_heads * c.head_dim, c.intermediate_size);
        match self {
            Module::Q => (d, q),
            Module::K | Module::V => (d, kv),
            Module::O => (q, d),
            Module::Gate | Module::Up => (d, f),
            Module::Down => (f, d),
        }
    }
}

/// Which layers get adapters, as PEFT's `target_modules`.
#[derive(Clone, Debug, PartialEq)]
pub enum Targets {
    /// Module names: a layer is targeted if its path equals an entry or ends with
    /// `"." + entry` (e.g. `"q_proj"`, or `"model.layers.0.self_attn.q_proj"` for one layer).
    Modules(Vec<String>),
    /// PEFT's `"all-linear"`: all seven projections of every block (never the output head).
    AllLinear,
}

/// Adapter hyper-parameters. Field names follow PEFT's `LoraConfig`.
#[derive(Clone, Debug, PartialEq)]
pub struct LoraConfig {
    /// Rank (default 8).
    pub r: usize,
    /// `lora_alpha` (default 16). The scale is `alpha / r` (or `alpha / sqrt(r)`).
    pub alpha: f64,
    /// Default: q/k/v/o projections.
    pub target_modules: Targets,
    /// Rank-stabilised LoRA: scale `alpha / sqrt(r)` instead of `alpha / r`.
    pub use_rslora: bool,
    /// Per-module rank: `(key, r)`, first match wins (PEFT `rank_pattern`; see
    /// [`LoraConfig::rank_alpha`]).
    pub rank_pattern: Vec<(String, usize)>,
    /// Per-module alpha (PEFT `alpha_pattern`).
    pub alpha_pattern: Vec<(String, f64)>,
    /// PEFT `layers_to_transform`: only these blocks (for `target_modules` entries matched as
    /// suffixes; `None` or empty: all blocks).
    pub layers_to_transform: Option<Vec<usize>>,
    /// Seed of the A initialisation (not saved).
    pub seed: u64,
    /// Written to `adapter_config.json` as `base_model_name_or_path` (`None`: null).
    pub base_model_name_or_path: Option<String>,
}

impl Default for LoraConfig {
    fn default() -> Self {
        LoraConfig {
            r: 8,
            alpha: 16.0,
            target_modules: Targets::Modules(["q_proj", "k_proj", "v_proj", "o_proj"].iter().map(|s| s.to_string()).collect()),
            use_rslora: false,
            rank_pattern: vec![],
            alpha_pattern: vec![],
            layers_to_transform: None,
            seed: 0,
            base_model_name_or_path: None,
        }
    }
}

/// PEFT's `get_pattern_key` test: does `re.match(rf"(.*\.)?({key})$", name)` succeed?
/// Keys are restricted to `[A-Za-z0-9_.]` with an optional leading `^` (`.` matches any
/// character, as in the regex); other regex syntax is refused by [`check_pattern_key`].
fn pattern_matches(key: &str, name: &str) -> bool {
    let (anchored, k) = match key.strip_prefix('^') {
        Some(k) => (true, k),
        None => (false, key),
    };
    let (kb, nb) = (k.as_bytes(), name.as_bytes());
    let Some(s) = nb.len().checked_sub(kb.len()) else { return false };
    if (anchored && s != 0) || (s > 0 && nb[s - 1] != b'.') {
        return false;
    }
    kb.iter().zip(&nb[s..]).all(|(&k, &n)| k == b'.' || k == n)
}

fn check_pattern_key(key: &str) -> Result<()> {
    let body = key.strip_prefix('^').unwrap_or(key);
    if body.is_empty() || !body.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'.') {
        return Err(Error::Unsupported(format!("rank/alpha pattern key {key:?}: only module names ([A-Za-z0-9_.], optional leading ^) are supported, not general regular expressions")));
    }
    Ok(())
}

/// Paths PEFT would see that we never adapt (refused when targeted).
const UNSUPPORTED_PATHS: [&str; 2] = ["model.embed_tokens", "lm_head"];

impl LoraConfig {
    /// q/k/v/o plus the MLP (gate/up/down).
    pub fn with_mlp(mut self) -> Self {
        self.target_modules = Targets::Modules(Module::ALL.iter().map(|m| m.name().to_string()).collect());
        self
    }

    /// Is `module` of block `layer` adapted? (PEFT's `check_target_module_exists`.)
    pub fn targets(&self, layer: usize, module: Module) -> bool {
        match &self.target_modules {
            // PEFT expands "all-linear" to suffix names, so the layer filter applies
            Targets::AllLinear => self.layer_selected(layer),
            Targets::Modules(list) => list.iter().any(|t| self.target_hits(t, layer, module)),
        }
    }

    /// PEFT's `layers_to_transform` filter on suffix matches: `None` selects every block; a
    /// list (even an empty one) selects exactly its indices (out-of-range ones are ignored).
    fn layer_selected(&self, layer: usize) -> bool {
        self.layers_to_transform.as_ref().is_none_or(|ls| ls.contains(&layer))
    }

    /// One `target_modules` entry against one projection, as PEFT: an exact path matches
    /// regardless of `layers_to_transform`; a `"." + entry` suffix match must also pass the
    /// layer filter (if any).
    fn target_hits(&self, target: &str, layer: usize, module: Module) -> bool {
        let path = module.path(layer);
        if path == target {
            return true;
        }
        let suffix = path.strip_suffix(target).is_some_and(|p| p.ends_with('.'));
        suffix && self.layer_selected(layer)
    }

    /// (r, alpha) of the module at `path`: the value of the first `rank_pattern` /
    /// `alpha_pattern` key matching it (PEFT's `get_pattern_key`), else `r` / `alpha`.
    pub fn rank_alpha(&self, path: &str) -> (usize, f64) {
        let r = self.rank_pattern.iter().find(|(k, _)| pattern_matches(k, path)).map_or(self.r, |p| p.1);
        let a = self.alpha_pattern.iter().find(|(k, _)| pattern_matches(k, path)).map_or(self.alpha, |p| p.1);
        (r, a)
    }

    /// `f32(alpha / r)`, or `f32(alpha / sqrt(r))` with rsLoRA: f64 IEEE division and sqrt
    /// (correctly rounded), one rounding to f32 (docs/FP_CONTRACT.md "LoRA").
    pub fn scale(r: usize, alpha: f64, use_rslora: bool) -> Result<f32> {
        let rf = r as f64;
        let s = if use_rslora { alpha / rf.sqrt() } else { alpha / rf };
        let s32 = s as f32;
        if r == 0 || !(s32.is_normal() && s32 > 0.0) {
            return Err(Error::InvalidArgument(format!("LoRA r = {r}, alpha = {alpha}: the scale must be a positive normal f32 (r >= 1, alpha > 0), got {s}")));
        }
        Ok(s32)
    }

    /// Check the configuration against a model with `num_layers` blocks: ranks >= 1, scales
    /// valid, pattern keys supported, and every target naming at least one projection.
    pub fn validate(&self, num_layers: usize) -> Result<()> {
        for (k, _) in &self.rank_pattern {
            check_pattern_key(k)?;
        }
        for (k, _) in &self.alpha_pattern {
            check_pattern_key(k)?;
        }
        // a JSON object cannot repeat a key: a config with one could be saved but never loaded
        for (name, keys) in [("rank_pattern", self.rank_pattern.iter().map(|p| p.0.as_str()).collect::<Vec<_>>()), ("alpha_pattern", self.alpha_pattern.iter().map(|p| p.0.as_str()).collect())] {
            if let Some((i, k)) = keys.iter().enumerate().find(|(i, k)| keys[..*i].contains(k)) {
                let _ = i;
                return Err(Error::InvalidArgument(format!("{name} repeats the key {k:?}")));
            }
        }
        if let Targets::Modules(list) = &self.target_modules {
            if list.is_empty() {
                return Err(Error::InvalidArgument("target_modules is empty".into()));
            }
            for t in list {
                if UNSUPPORTED_PATHS.iter().any(|p| target_matches(t, p)) {
                    return Err(Error::Unsupported(format!("target module {t:?}: adapters on the embedding or the output head are not supported")));
                }
                let hit = (0..num_layers).any(|i| Module::ALL.iter().any(|m| target_matches(t, &m.path(i))));
                if !hit {
                    return Err(Error::InvalidArgument(format!("target module {t:?} matches no projection (q/k/v/o/gate/up/down_proj) of a {num_layers}-layer model")));
                }
            }
        }
        if !(0..num_layers).any(|i| Module::ALL.iter().any(|&m| self.targets(i, m))) {
            return Err(Error::InvalidArgument("the configuration adapts no layer".into()));
        }
        for i in 0..num_layers {
            for m in Module::ALL {
                if self.targets(i, m) {
                    let (r, a) = self.rank_alpha(&m.path(i));
                    LoraConfig::scale(r, a, self.use_rslora).map_err(|e| Error::InvalidArgument(format!("{}: {e}", m.path(i))))?;
                }
            }
        }
        Ok(())
    }

    /// `adapter_config.json` text: PEFT's fields, keys sorted (as PEFT writes them).
    pub fn to_json(&self) -> Result<String> {
        let num = |v: f64, what: &str| Json::from_f64(v).ok_or_else(|| Error::InvalidArgument(format!("{what} {v} is not finite")));
        let str_ = |s: &str| Json::String(s.to_string());
        let targets = match &self.target_modules {
            Targets::AllLinear => str_("all-linear"),
            Targets::Modules(l) => Json::Array(l.iter().map(|s| str_(s)).collect()),
        };
        let mut fields: Vec<(String, Json)> = vec![
            ("alpha_pattern".into(), Json::Object(self.alpha_pattern.iter().map(|(k, v)| Ok((k.clone(), num(*v, "alpha_pattern value")?))).collect::<Result<_>>()?)),
            ("base_model_name_or_path".into(), self.base_model_name_or_path.as_deref().map_or(Json::Null, str_)),
            ("bias".into(), str_("none")),
            ("fan_in_fan_out".into(), Json::Bool(false)),
            ("inference_mode".into(), Json::Bool(true)),
            ("init_lora_weights".into(), Json::Bool(true)),
            ("layers_pattern".into(), Json::Null),
            ("layers_to_transform".into(), self.layers_to_transform.as_ref().map_or(Json::Null, |l| Json::Array(l.iter().map(|&i| Json::from_u64(i as u64)).collect()))),
            ("lora_alpha".into(), num(self.alpha, "lora_alpha")?),
            ("lora_dropout".into(), Json::from_u64(0)),
            ("modules_to_save".into(), Json::Null),
            ("peft_type".into(), str_("LORA")),
            ("r".into(), Json::from_u64(self.r as u64)),
            ("rank_pattern".into(), Json::Object(self.rank_pattern.iter().map(|(k, v)| (k.clone(), Json::from_u64(*v as u64))).collect())),
            ("revision".into(), Json::Null),
            ("target_modules".into(), targets),
            ("task_type".into(), str_("CAUSAL_LM")),
            ("use_dora".into(), Json::Bool(false)),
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

    /// Parse a PEFT `adapter_config.json`. Honoured: `r`, `lora_alpha`, `use_rslora`,
    /// `target_modules` (a list, or `"all-linear"`), `rank_pattern`, `alpha_pattern`,
    /// `layers_to_transform` (with `layers_pattern` null or `"layers"`), `bias: "none"`,
    /// `base_model_name_or_path`. Fields that only affect training-time initialisation or
    /// bookkeeping are ignored; any other field with a non-default value (DoRA,
    /// `fan_in_fan_out`, `modules_to_save`, ...) is `Unsupported`.
    pub fn from_json(j: &Json) -> Result<LoraConfig> {
        let fmt = |m: String| Error::Format(format!("{CONFIG_FILE}: {m}"));
        let obj = j.as_object().ok_or_else(|| fmt("not a JSON object".into()))?;
        let get = |k: &str| j.get(k).filter(|v| !v.is_null());
        match get("peft_type").and_then(Json::as_str) {
            Some("LORA") => {}
            other => return Err(Error::Unsupported(format!("{CONFIG_FILE}: peft_type {other:?} (only \"LORA\")"))),
        }
        match get("bias").map(|b| b.as_str()) {
            None | Some(Some("none")) => {}
            Some(b) => return Err(Error::Unsupported(format!("{CONFIG_FILE}: bias {b:?} (only \"none\")"))),
        }
        // fields that change nothing at inference, or are honoured below
        const KNOWN: [&str; 25] = [
            "peft_type", "bias", "r", "lora_alpha", "use_rslora", "target_modules", "rank_pattern", "alpha_pattern",
            "base_model_name_or_path", "revision", "task_type", "inference_mode", "lora_dropout", "init_lora_weights",
            "auto_mapping", "layers_pattern", "megatron_core", "loftq_config", "eva_config", "corda_config",
            "runtime_config", "peft_version", "qalora_group_size", "exclude_modules", "layers_to_transform",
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
        let target_modules = match get("target_modules") {
            Some(Json::String(s)) if s.eq_ignore_ascii_case("all-linear") => Targets::AllLinear,
            Some(Json::String(s)) => return Err(Error::Unsupported(format!("{CONFIG_FILE}: target_modules regex {s:?} (use a list of names or \"all-linear\")"))),
            Some(Json::Array(a)) => Targets::Modules(a.iter().map(|t| t.as_str().map(str::to_string).ok_or_else(|| fmt("target_modules entries must be strings".into()))).collect::<Result<_>>()?),
            _ => return Err(fmt("target_modules must be a list of names or \"all-linear\"".into())),
        };
        let pattern = |k: &str| -> Result<Vec<(String, Json)>> {
            match get(k) {
                None => Ok(vec![]),
                Some(Json::Object(o)) => Ok(o.to_vec()),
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
        Ok(LoraConfig {
            r,
            alpha,
            target_modules,
            use_rslora,
            rank_pattern,
            alpha_pattern,
            layers_to_transform,
            seed: 0,
            base_model_name_or_path: get("base_model_name_or_path").and_then(Json::as_str).map(str::to_string),
        })
    }
}

/// PEFT's list match: the path equals `target` or ends with `"." + target`.
fn target_matches(target: &str, path: &str) -> bool {
    path == target || path.strip_suffix(target).is_some_and(|p| p.ends_with('.'))
}

/// One adapter: `A` [r, in] and `B` [out, r] (f32) and its scale.
#[derive(Clone)]
pub struct LoraLayer {
    pub a: Array,
    pub b: Array,
    pub scale: f32,
}

impl LoraLayer {
    /// The adapted output `R_dt(f32(base) - ((x32 @ A^T) @ neg(B)^T) * s)` for the layer's
    /// input `x32` (already f32) and its base output `base` (docs/FP_CONTRACT.md "LoRA").
    pub fn apply(&self, x32: &Array, base: &Array) -> Result<Array> {
        let h = x32.try_matmul(&self.a.t())?;
        let u = h.try_matmul(&self.b.try_neg()?.t())?;
        let d = u.try_binary(&Array::scalar(self.scale, u.device())?, BinaryOp::Mul)?;
        base.try_astype(Dtype::F32)?.try_binary(&d, BinaryOp::Sub)?.try_astype(base.dtype())
    }

    /// Rank.
    pub fn rank(&self) -> usize {
        self.a.shape()[0]
    }
}

/// Apply the adapters `ls[j]` (if any) to the base outputs `base[j]` of projections of the
/// one input `x` (f32(x) is computed once).
pub(crate) fn adapt_all(base: Vec<Array>, x: &Array, ls: &[Option<&LoraLayer>]) -> Result<Vec<Array>> {
    if ls.iter().all(Option::is_none) {
        return Ok(base);
    }
    if base.len() != ls.len() {
        return Err(Error::Internal(format!("{} projections but {} adapter slots", base.len(), ls.len())));
    }
    let x32 = x.try_astype(Dtype::F32)?;
    base.into_iter()
        .zip(ls)
        .map(|(b, l)| match l {
            Some(l) => l.apply(&x32, &b),
            None => Ok(b),
        })
        .collect()
}

/// The adapters of a whole model: per block, one optional [`LoraLayer`] per [`Module`].
#[derive(Clone)]
pub struct LoraAdapter {
    pub config: LoraConfig,
    layers: Vec<[Option<LoraLayer>; 7]>,
}

fn eval_layers(layers: &[[Option<LoraLayer>; 7]]) -> Result<()> {
    let all: Vec<&Array> = layers.iter().flatten().flatten().flat_map(|l| [&l.a, &l.b]).collect();
    crate::eval(&all)
}

impl LoraAdapter {
    /// Fresh adapters for `model` (docs/FP_CONTRACT.md "LoRA", initialisation): B = +0, A
    /// uniform in (-1/sqrt(in), 1/sqrt(in)) from `Key::new(seed).fold_in(layer).fold_in(m)`.
    /// The model's logits are unchanged until B moves. Evaluated on the model's device.
    pub fn new(model: &LlamaModel, config: LoraConfig) -> Result<LoraAdapter> {
        moe_targets_ok(model, &config)?;
        let c = &model.config;
        config.validate(c.num_layers)?;
        let dev = model.device;
        let key = Key::new(config.seed);
        let mut layers = vec![];
        for i in 0..c.num_layers {
            let li = u32::try_from(i).map_err(|_| Error::Unsupported("more than 2^32 layers".into()))?;
            let mut slots: [Option<LoraLayer>; 7] = Default::default();
            for m in Module::ALL {
                if !config.targets(i, m) {
                    continue;
                }
                let (r, alpha) = config.rank_alpha(&m.path(i));
                let scale = LoraConfig::scale(r, alpha, config.use_rslora)?;
                let (fin, fout) = m.dims(c);
                let bound = (1.0 / (fin as f64).sqrt()) as f32;
                let s = |v: f32| Array::scalar(v, dev);
                let u = crate::random::uniform(key.fold_in(li).fold_in(m.index() as u32), &[r, fin], dev)?;
                let a = u.try_binary(&s(2.0)?, BinaryOp::Mul)?.try_binary(&s(1.0)?, BinaryOp::Sub)?.try_binary(&s(bound)?, BinaryOp::Mul)?;
                let b = s(0.0)?.try_broadcast_to(&[fout, r])?.try_contiguous()?;
                slots[m.index()] = Some(LoraLayer { a, b, scale });
            }
            layers.push(slots);
        }
        eval_layers(&layers)?;
        Ok(LoraAdapter { config, layers })
    }

    /// The adapter of `module` in block `layer`, if any.
    pub fn get(&self, layer: usize, module: Module) -> Option<&LoraLayer> {
        self.layers.get(layer).and_then(|l| l[module.index()].as_ref())
    }

    /// Blocks covered.
    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    /// Every trainable array in the fixed order: layer, then [`Module::index`], A before B.
    pub fn params(&self) -> Vec<Array> {
        self.layers.iter().flatten().flatten().flat_map(|l| [l.a.clone(), l.b.clone()]).collect()
    }

    /// Replace the parameters (same order, shapes, f32 and device as [`LoraAdapter::params`]).
    pub fn set_params(&mut self, params: Vec<Array>) -> Result<()> {
        let old = self.params();
        if params.len() != old.len() || params.iter().zip(&old).any(|(p, o)| p.shape() != o.shape() || p.dtype() != Dtype::F32 || p.device() != o.device()) {
            return Err(Error::InvalidArgument("LoRA parameters do not match the adapter".into()));
        }
        let mut it = params.into_iter();
        for l in self.layers.iter_mut().flatten().flatten() {
            if let (Some(a), Some(b)) = (it.next(), it.next()) {
                l.a = a;
                l.b = b;
            }
        }
        Ok(())
    }

    /// `Err` unless this adapter fits `model` (blocks, shapes, device).
    pub fn check_model(&self, model: &LlamaModel) -> Result<()> {
        if self.layers.len() != model.config.num_layers {
            return Err(Error::InvalidArgument(format!("adapter has {} layers, model {}", self.layers.len(), model.config.num_layers)));
        }
        for (i, l) in self.layers.iter().enumerate() {
            for m in Module::ALL {
                if let Some(x) = &l[m.index()] {
                    let (fin, fout) = m.dims(&model.config);
                    let r = x.rank();
                    if x.a.shape() != [r, fin] || x.b.shape() != [fout, r] || x.a.device() != model.device || x.b.device() != model.device {
                        return Err(Error::InvalidArgument(format!("{}: adapter A {:?}, B {:?} do not fit [{fout}, {fin}] on {:?}", m.path(i), x.a.shape(), x.b.shape(), model.device)));
                    }
                }
            }
        }
        Ok(())
    }

    /// Write `dir/adapter_model.safetensors` (f32 tensors named
    /// `base_model.model.model.layers.{i}.{self_attn|mlp}.{name}.lora_{A|B}.weight`,
    /// metadata `format: pt`) and `dir/adapter_config.json`, as PEFT's `save_pretrained`.
    pub fn save(&self, dir: impl AsRef<Path>) -> Result<()> {
        let dir = dir.as_ref();
        std::fs::create_dir_all(dir).map_err(|e| Error::Io(format!("{}: {e}", dir.display())))?;
        let mut named: Vec<(String, &Array)> = vec![];
        for (i, l) in self.layers.iter().enumerate() {
            for m in Module::ALL {
                if let Some(x) = &l[m.index()] {
                    named.push((format!("{PEFT_PREFIX}{}.lora_A.weight", m.path(i)), &x.a));
                    named.push((format!("{PEFT_PREFIX}{}.lora_B.weight", m.path(i)), &x.b));
                }
            }
        }
        let refs: Vec<(&str, &Array)> = named.iter().map(|(n, a)| (n.as_str(), *a)).collect();
        crate::safetensors::save(dir.join(WEIGHTS_FILE), &refs, &[("format", "pt")])?;
        let cfg = dir.join(CONFIG_FILE);
        std::fs::write(&cfg, self.config.to_json()?).map_err(|e| Error::Io(format!("{}: {e}", cfg.display())))
    }

    /// Load a PEFT adapter directory (`adapter_config.json` + `adapter_model.safetensors`)
    /// for `model`, on the model's device. Tensors may be f32, f16 or bf16 (widened exactly
    /// to f32). Unknown or mismatched tensors, missing ones, and unsupported settings are
    /// errors.
    pub fn load(dir: impl AsRef<Path>, model: &LlamaModel) -> Result<LoraAdapter> {
        let checked = |config: &LoraConfig| moe_targets_ok(model, config);
        let dir = dir.as_ref();
        let cfg_path = dir.join(CONFIG_FILE);
        let text = std::fs::read(&cfg_path).map_err(|e| Error::Io(format!("{}: {e}", cfg_path.display())))?;
        let config = LoraConfig::from_json(&json::parse_bytes(&text)?)?;
        let c = &model.config;
        config.validate(c.num_layers)?;
        checked(&config)?;
        let st = SafeTensors::open(dir.join(WEIGHTS_FILE), model.device)?;
        let fmt = |m: String| Error::Format(format!("{WEIGHTS_FILE}: {m}"));
        let mut a_b: Vec<[[Option<Array>; 2]; 7]> = (0..c.num_layers).map(|_| Default::default()).collect();
        for name in st.names() {
            let (layer, m, which) = parse_name(name, c.num_layers).ok_or_else(|| {
                if ["embed", "lm_head", "magnitude", "modules_to_save", "lora_embedding"].iter().any(|s| name.contains(s)) {
                    Error::Unsupported(format!("{WEIGHTS_FILE}: tensor {name:?} (only lora_A/lora_B of decoder projections are supported)"))
                } else {
                    fmt(format!("unknown tensor {name:?}"))
                }
            })?;
            if !config.targets(layer, m) {
                return Err(fmt(format!("tensor {name:?} is for a module not in target_modules")));
            }
            let (r, _) = config.rank_alpha(&m.path(layer));
            let (fin, fout) = m.dims(c);
            let want = if which == 0 { [r, fin] } else { [fout, r] };
            let t = st.get(name)?;
            if t.shape() != want {
                return Err(fmt(format!("tensor {name:?} has shape {:?}, expected {want:?} (r = {r})", t.shape())));
            }
            if !t.dtype().is_float() {
                return Err(fmt(format!("tensor {name:?} has dtype {:?}", t.dtype())));
            }
            a_b[layer][m.index()][which] = Some(t.try_astype(Dtype::F32)?.try_contiguous()?);
        }
        let mut layers = vec![];
        for (i, slots) in a_b.into_iter().enumerate() {
            let mut out: [Option<LoraLayer>; 7] = Default::default();
            for (m, [a, b]) in Module::ALL.into_iter().zip(slots) {
                if !config.targets(i, m) {
                    continue;
                }
                let (r, alpha) = config.rank_alpha(&m.path(i));
                let scale = LoraConfig::scale(r, alpha, config.use_rslora)?;
                match (a, b) {
                    (Some(a), Some(b)) => out[m.index()] = Some(LoraLayer { a, b, scale }),
                    (a, _) => return Err(fmt(format!("missing {PEFT_PREFIX}{}.lora_{}.weight", m.path(i), if a.is_none() { "A" } else { "B" }))),
                }
            }
            layers.push(out);
        }
        eval_layers(&layers)?;
        Ok(LoraAdapter { config, layers })
    }
}

/// `base_model.model.model.layers.{i}.{parent}.{name}.lora_{A|B}.weight` -> (i, module, 0 for A / 1 for B).
fn parse_name(name: &str, num_layers: usize) -> Option<(usize, Module, usize)> {
    let rest = name.strip_prefix(PEFT_PREFIX)?.strip_prefix("model.layers.")?;
    let (i, rest) = rest.split_once('.')?;
    if i.is_empty() || !i.bytes().all(|b| b.is_ascii_digit()) || (i.len() > 1 && i.starts_with('0')) {
        return None;
    }
    let layer: usize = i.parse().ok().filter(|&l| l < num_layers)?;
    let (module_path, which) = if let Some(p) = rest.strip_suffix(".lora_A.weight") {
        (p, 0)
    } else {
        (rest.strip_suffix(".lora_B.weight")?, 1)
    };
    let m = Module::ALL.into_iter().find(|m| format!("{}.{}", m.parent(), m.name()) == module_path)?;
    Some((layer, m, which))
}

/// Loss mask for a prompt/completion pair: positions `>= prompt_len` (and >= 1) are targets.
pub fn completion_mask(prompt_len: usize, len: usize) -> Vec<bool> {
    (0..len).map(|t| t >= prompt_len.max(1)).collect()
}

/// Next-token cross-entropy of `model` (with its adapter) on `tokens`, averaged over the
/// targets `mask[t]` (docs/FP_CONTRACT.md "LoRA", training loss): a scalar f32 graph.
/// `mask[0]` must be false and at least one position a target.
pub fn loss(model: &LlamaModel, tokens: &[u32], mask: &[bool]) -> Result<Array> {
    let t = tokens.len();
    if mask.len() != t {
        return Err(Error::InvalidArgument(format!("loss mask has {} entries for {t} tokens", mask.len())));
    }
    if mask.first() == Some(&true) {
        return Err(Error::InvalidArgument("token 0 cannot be a target (nothing precedes it)".into()));
    }
    let targets: Vec<usize> = (1..t).filter(|&i| mask[i]).collect();
    let n = targets.len();
    if n == 0 {
        return Err(Error::InvalidArgument("the loss mask selects no target token".into()));
    }
    if n >= 1 << 24 {
        return Err(Error::Unsupported("more than 2^24 target tokens".into()));
    }
    let dev = model.device;
    let to_u32 = |v: usize| u32::try_from(v).map_err(|_| Error::Unsupported("sequence beyond 2^32 tokens".into()));
    let rows: Vec<u32> = targets.iter().map(|&i| to_u32(i - 1)).collect::<Result<_>>()?;
    let ids: Vec<u32> = targets.iter().map(|&i| tokens[i]).collect();
    // every other token is checked by the embedding; targets are only ever gathered
    let v = model.config.vocab_size;
    if let Some(&bad) = ids.iter().find(|&&id| id as usize >= v) {
        return Err(Error::InvalidArgument(format!("target token id {bad} >= vocabulary size {v}")));
    }
    let x = model.hidden_states(&tokens[..t - 1])?;
    let x = x.try_take_rows(&Array::from_indices(&rows, &[n], dev)?)?;
    let logits = model.logits_from_hidden(&x)?.try_astype(Dtype::F32)?;
    let lp = logits.try_log_softmax(-1)?.try_take_along_last(&Array::from_indices(&ids, &[n], dev)?)?;
    let nll = lp.try_neg()?;
    nll.try_sum(-1)?.try_binary(&Array::scalar(n as f32, dev)?, BinaryOp::Div)
}

/// LoRA v1 on MoE models adapts attention only: refuse gate/up/down targets on any MoE layer
/// (the router, the packed experts and a shared expert are not adaptable).
fn moe_targets_ok(model: &LlamaModel, config: &LoraConfig) -> Result<()> {
    for (i, b) in model.layers.iter().enumerate() {
        if matches!(b.mlp, crate::nn::FeedForward::Moe(_)) && [Module::Gate, Module::Up, Module::Down].into_iter().any(|m| config.targets(i, m)) {
            return Err(Error::Unsupported(format!(
                "LoRA targets an MLP projection of MoE layer {i}: adapters on MoE models attach to q/k/v/o only"
            )));
        }
    }
    Ok(())
}

/// A right-padded micro-batch of training sequences (docs/FP_CONTRACT.md "LoRA", padded
/// batch): each sequence with its target mask, and the pad id filling every row of the
/// forward input up to the longest sequence. Pads are never targets.
#[derive(Clone, Debug, PartialEq)]
pub struct Batch {
    seqs: Vec<(Vec<u32>, Vec<bool>)>,
    pad_id: u32,
    targets: usize,
}

impl Batch {
    /// `seqs`: `(tokens, mask)` pairs, in order (the order of the loss's targets). Each sequence
    /// is non-empty, its mask has one entry per token and `mask[0]` is false; the batch has at
    /// least one target (and fewer than 2^24). `pad_id` must be a valid token id (e.g. 0 or the
    /// tokenizer's pad; checked against the vocabulary by the forward).
    pub fn new(seqs: Vec<(Vec<u32>, Vec<bool>)>, pad_id: u32) -> Result<Batch> {
        if seqs.is_empty() {
            return Err(Error::InvalidArgument("empty batch".into()));
        }
        let mut targets = 0usize;
        for (i, (t, m)) in seqs.iter().enumerate() {
            if t.is_empty() {
                return Err(Error::InvalidArgument(format!("sequence {i} of the batch is empty")));
            }
            if m.len() != t.len() {
                return Err(Error::InvalidArgument(format!("sequence {i}: loss mask has {} entries for {} tokens", m.len(), t.len())));
            }
            if m[0] {
                return Err(Error::InvalidArgument(format!("sequence {i}: token 0 cannot be a target (nothing precedes it)")));
            }
            targets += m.iter().filter(|&&b| b).count();
        }
        if targets == 0 {
            return Err(Error::InvalidArgument("the batch's masks select no target token".into()));
        }
        if targets >= 1 << 24 {
            return Err(Error::Unsupported("more than 2^24 target tokens".into()));
        }
        Ok(Batch { seqs, pad_id, targets })
    }

    /// A batch of one sequence (no padding).
    pub fn single(tokens: &[u32], mask: &[bool]) -> Result<Batch> {
        Batch::new(vec![(tokens.to_vec(), mask.to_vec())], 0)
    }

    /// Sequences.
    pub fn len(&self) -> usize {
        self.seqs.len()
    }

    /// Always false (a batch has at least one sequence).
    pub fn is_empty(&self) -> bool {
        self.seqs.is_empty()
    }

    /// Target tokens (the loss's divisor).
    pub fn targets(&self) -> usize {
        self.targets
    }

    /// Real (non-pad) tokens over all sequences.
    pub fn tokens(&self) -> usize {
        self.seqs.iter().map(|(t, _)| t.len()).sum()
    }

    /// Forward width W = longest sequence − 1 (the forward input is [B, W]).
    pub fn width(&self) -> usize {
        self.seqs.iter().map(|(t, _)| t.len()).max().unwrap_or(1) - 1
    }

    /// The pad id.
    pub fn pad_id(&self) -> u32 {
        self.pad_id
    }

    /// The forward input [B·W], row-major: each row `tokens[..len - 1]`, then pad ids (right
    /// padding).
    pub fn input_ids(&self) -> Vec<u32> {
        let w = self.width();
        let mut out = Vec::with_capacity(self.len() * w);
        for (t, _) in &self.seqs {
            out.extend_from_slice(&t[..t.len() - 1]);
            out.resize(out.len() + w + 1 - t.len(), self.pad_id);
        }
        out
    }

    /// The targets in loss order (sequence, then position): (flattened input row, label).
    pub fn target_rows(&self) -> Vec<(usize, u32)> {
        let w = self.width();
        let mut out = vec![];
        for (b, (t, m)) in self.seqs.iter().enumerate() {
            out.extend((1..t.len()).filter(|&i| m[i]).map(|i| (b * w + i - 1, t[i])));
        }
        out
    }
}

/// Sum of the next-token NLL over every target of `batch` (docs/FP_CONTRACT.md "LoRA",
/// batched loss): one fixed-tree f32 sum over the targets in (sequence, position) order. A
/// scalar f32 graph.
pub fn batch_nll_sum(model: &LlamaModel, batch: &Batch) -> Result<Array> {
    let w = batch.width();
    if w == 0 {
        return Err(Error::InvalidArgument("the batch has no token to predict from".into()));
    }
    let tr = batch.target_rows();
    let n = tr.len();
    let dev = model.device;
    let v = model.config.vocab_size;
    if let Some(&(_, bad)) = tr.iter().find(|&&(_, id)| id as usize >= v) {
        return Err(Error::InvalidArgument(format!("target token id {bad} >= vocabulary size {v}")));
    }
    let to_u32 = |v: usize| u32::try_from(v).map_err(|_| Error::Unsupported("batch beyond 2^32 rows".into()));
    let rows: Vec<u32> = tr.iter().map(|&(r, _)| to_u32(r)).collect::<Result<_>>()?;
    let ids: Vec<u32> = tr.iter().map(|&(_, id)| id).collect();
    let b = batch.len();
    let x = model.hidden_states_batch(&batch.input_ids(), b)?.try_reshape(&[b * w, model.config.hidden_size])?;
    let x = x.try_take_rows(&Array::from_indices(&rows, &[n], dev)?)?;
    let logits = model.logits_from_hidden(&x)?.try_astype(Dtype::F32)?;
    let lp = logits.try_log_softmax(-1)?.try_take_along_last(&Array::from_indices(&ids, &[n], dev)?)?;
    lp.try_neg()?.try_sum(-1)
}

/// Mean next-token cross-entropy over every target of `batch`: `div(batch_nll_sum, f32(n))`
/// with n the batch's target count (the token-weighted mean). For a batch of one sequence the
/// graph is [`loss`]'s, bit for bit.
pub fn batch_loss(model: &LlamaModel, batch: &Batch) -> Result<Array> {
    batch_nll_sum(model, batch)?.try_binary(&Array::scalar(batch.targets() as f32, model.device)?, BinaryOp::Div)
}

/// What one training step measured (both evaluated with the update).
#[derive(Copy, Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct StepStats {
    /// The loss before the update (the mean over all targets of the step).
    pub loss: f32,
    /// [`crate::optim::grad_norm`] of the adapter gradients the update used, in parameter order
    /// (with accumulation: of the accumulated, scaled gradient).
    pub grad_norm: f32,
    /// Target tokens of the step (over all micro-batches).
    pub targets: usize,
}

/// Gradient accumulation in progress (docs/FP_CONTRACT.md "LoRA", gradient accumulation).
#[derive(Clone)]
struct Accum {
    /// `acc_k`: the running sum of the micro-batches' NLL-sum gradients, in parameter order.
    grads: Vec<Array>,
    /// `S_1 + ... + S_k`.
    nll_sum: Array,
    targets: usize,
    micro_batches: usize,
    /// Identities of the adapter parameters the gradients were taken at: every micro-batch
    /// of one accumulation must use the same weights (checked in `accumulate` and `apply`).
    params: Vec<usize>,
}

fn param_ids(params: &[Array]) -> Vec<usize> {
    params.iter().map(|p| p.ptr_id() as usize).collect()
}

/// AdamW over the adapter parameters only, with one sequence ([`LoraTrainer::step`]), one
/// padded batch ([`LoraTrainer::step_batch`]) or several accumulated micro-batches
/// ([`LoraTrainer::accumulate`] then [`LoraTrainer::apply`], or [`LoraTrainer::step_accum`])
/// per update. All state lives in the trainer.
pub struct LoraTrainer {
    pub opt: AdamW,
    accum: Option<Accum>,
}

fn adapter_params(model: &LlamaModel) -> Result<Vec<Array>> {
    Ok(model.adapter.as_ref().ok_or_else(|| Error::InvalidArgument("the model has no adapter to train".into()))?.params())
}

fn scalar_value(a: &Array) -> Result<f32> {
    a.to_vec()?.first().copied().ok_or_else(|| Error::Internal("empty scalar".into()))
}

impl LoraTrainer {
    /// AdamW state for `model`'s adapter (which must be attached).
    pub fn new(model: &LlamaModel, lr: f32, weight_decay: f32) -> Result<LoraTrainer> {
        Ok(LoraTrainer { opt: AdamW::new(&adapter_params(model)?, lr, weight_decay)?, accum: None })
    }

    fn no_pending(&self) -> Result<()> {
        match &self.accum {
            Some(a) => Err(Error::InvalidArgument(format!("{} accumulated micro-batches are pending: apply or discard them first", a.micro_batches))),
            None => Ok(()),
        }
    }

    /// The gradient norm and one AdamW update, evaluated together with `loss` (fused,
    /// plan-cached `eval`). The optimizer advances on a copy that replaces the trainer's only
    /// after the evaluation succeeded, so a failed step leaves no trace; then the model's
    /// adapter parameters are replaced. (A gradient clip would go between the norm and the
    /// AdamW step, on these final gradients.)
    fn update(&mut self, model: &mut LlamaModel, params: &[Array], loss: &Array, grads: &[Array], targets: usize) -> Result<StepStats> {
        let norm = crate::optim::grad_norm(grads)?;
        let mut opt = self.opt.clone();
        let new = opt.step(params, grads)?;
        let mut all: Vec<&Array> = new.iter().collect();
        all.extend([loss, &norm]);
        all.extend(opt.state());
        crate::eval(&all)?;
        let stats = StepStats { loss: scalar_value(loss)?, grad_norm: scalar_value(&norm)?, targets };
        let ad = model.adapter.as_mut().ok_or_else(|| Error::InvalidArgument("the model has no adapter to train".into()))?;
        ad.set_params(new)?;
        self.opt = opt;
        Ok(stats)
    }

    /// One step on `tokens` with target `mask`: forward without a KV cache, the loss, the
    /// adapter gradients and their norm, an AdamW update; all evaluated together (fused,
    /// plan-cached `eval`). Replaces the model's adapter parameters.
    pub fn step(&mut self, model: &mut LlamaModel, tokens: &[u32], mask: &[bool]) -> Result<StepStats> {
        self.no_pending()?;
        let params = adapter_params(model)?;
        let (l, grads) = value_and_grad(|_| loss(model, tokens, mask), &params)?;
        let n = mask.iter().skip(1).filter(|&&b| b).count();
        self.update(model, &params, &l, &grads, n)
    }

    /// One step on a padded batch: the gradient of [`batch_loss`] (the mean over all of the
    /// batch's targets), its norm and one AdamW update, evaluated together. A batch of one
    /// sequence gives exactly [`LoraTrainer::step`]'s losses, norms and parameters.
    pub fn step_batch(&mut self, model: &mut LlamaModel, batch: &Batch) -> Result<StepStats> {
        self.no_pending()?;
        let params = adapter_params(model)?;
        let (l, grads) = value_and_grad(|_| batch_loss(model, batch), &params)?;
        self.update(model, &params, &l, &grads, batch.targets())
    }

    /// Add one micro-batch to the pending accumulation: the gradient of its NLL sum (no
    /// division) is added to the running sum, in call order, and evaluated now (only the
    /// running sum stays in memory). The model is not changed. On error nothing is added.
    pub fn accumulate(&mut self, model: &LlamaModel, batch: &Batch) -> Result<()> {
        let params = adapter_params(model)?;
        let (s, g) = value_and_grad(|_| batch_nll_sum(model, batch), &params)?;
        let next = match &self.accum {
            None => Accum { grads: g, nll_sum: s, targets: batch.targets(), micro_batches: 1, params: param_ids(&params) },
            Some(a) => {
                if a.params != param_ids(&params) {
                    return Err(Error::InvalidArgument("the adapter's weights changed during accumulation (accumulate all micro-batches, then apply)".into()));
                }
                let targets = a.targets + batch.targets();
                if targets >= 1 << 24 {
                    return Err(Error::Unsupported("more than 2^24 accumulated target tokens".into()));
                }
                if a.grads.len() != g.len() || a.grads.iter().zip(&g).any(|(x, y)| x.shape() != y.shape() || x.device() != y.device()) {
                    return Err(Error::InvalidArgument("the adapter changed during accumulation".into()));
                }
                let grads = a.grads.iter().zip(&g).map(|(x, y)| x.try_binary(y, BinaryOp::Add)).collect::<Result<Vec<_>>>()?;
                Accum { grads, nll_sum: a.nll_sum.try_binary(&s, BinaryOp::Add)?, targets, micro_batches: a.micro_batches + 1, params: a.params.clone() }
            }
        };
        let mut all: Vec<&Array> = next.grads.iter().collect();
        all.push(&next.nll_sum);
        crate::eval(&all)?;
        self.accum = Some(next);
        Ok(())
    }

    /// (micro-batches, targets) accumulated and not yet applied.
    pub fn pending(&self) -> (usize, usize) {
        self.accum.as_ref().map_or((0, 0), |a| (a.micro_batches, a.targets))
    }

    /// Drop the pending accumulation.
    pub fn discard(&mut self) {
        self.accum = None;
    }

    /// Finish an accumulation over n targets: with `c = div(1, f32(n))`, `g = acc * c` and
    /// `loss = S * c` (the scale applied once), the norm of `g`, one AdamW step on `g`. On
    /// success the accumulation is cleared; on error the optimizer and adapter are unchanged
    /// and the accumulation stays pending (retry, or [`LoraTrainer::discard`]).
    pub fn apply(&mut self, model: &mut LlamaModel) -> Result<StepStats> {
        let params = adapter_params(model)?;
        if self.accum.as_ref().is_some_and(|a| a.params != param_ids(&params)) {
            return Err(Error::InvalidArgument("the adapter's weights changed during accumulation (accumulate all micro-batches, then apply)".into()));
        }
        let (grads, l, targets) = self.accumulated()?;
        let stats = self.update(model, &params, &l, &grads, targets)?;
        self.accum = None;
        Ok(stats)
    }

    /// The pending accumulation's final gradients `acc * c` and loss `S * c` (lazy graphs, in
    /// parameter order) with `c = div(1, f32(n))`, and n: exactly what [`LoraTrainer::apply`]
    /// steps with. `Err` if nothing is pending.
    pub fn accumulated(&self) -> Result<(Vec<Array>, Array, usize)> {
        let a = self.accum.as_ref().ok_or_else(|| Error::InvalidArgument("nothing accumulated".into()))?;
        let dev = a.nll_sum.device();
        let c = Array::scalar(1.0, dev)?.try_binary(&Array::scalar(a.targets as f32, dev)?, BinaryOp::Div)?;
        let grads = a.grads.iter().map(|g| g.try_binary(&c, BinaryOp::Mul)).collect::<Result<Vec<_>>>()?;
        Ok((grads, a.nll_sum.try_binary(&c, BinaryOp::Mul)?, a.targets))
    }

    /// One update over several micro-batches: [`LoraTrainer::accumulate`] each in order, then
    /// [`LoraTrainer::apply`]. On any error the accumulation is discarded and the optimizer
    /// and adapter are unchanged.
    pub fn step_accum(&mut self, model: &mut LlamaModel, batches: &[Batch]) -> Result<StepStats> {
        self.no_pending()?;
        if batches.is_empty() {
            return Err(Error::InvalidArgument("no micro-batches".into()));
        }
        let r = batches.iter().try_for_each(|b| self.accumulate(model, b)).and_then(|()| self.apply(model));
        if r.is_err() {
            self.accum = None;
        }
        r
    }
}

/// Every base-model array (frozen weights), for checks that training leaves them unchanged.
#[doc(hidden)]
pub fn base_arrays(model: &LlamaModel) -> Vec<Array> {
    let mut v = vec![];
    let lin = |l: &crate::nn::Linear, v: &mut Vec<Array>| match l {
        crate::nn::Linear::Dense { w, bias } => v.extend([w.clone()].into_iter().chain(bias.clone())),
        crate::nn::Linear::Quantized { wq, scales, biases, bias, .. } => v.extend([wq.clone(), scales.clone(), biases.clone()].into_iter().chain(bias.clone())),
        crate::nn::Linear::Gguf { w, bias } => {
            let (a, b) = w.planes();
            v.extend([a.clone(), b.clone()].into_iter().chain(bias.clone()))
        }
    };
    let proj = |p: &crate::nn::Projections, v: &mut Vec<Array>| match p {
        crate::nn::Projections::Fused { layer, .. } => lin(layer, v),
        crate::nn::Projections::Separate(ls) => ls.iter().for_each(|l| lin(l, v)),
    };
    lin(model.embed.linear(), &mut v);
    for b in &model.layers {
        match &b.mixer {
            crate::nn::Mixer::Attention(a) => {
                proj(&a.qkv, &mut v);
                lin(&a.o, &mut v);
                v.extend(a.q_norm.iter().chain(&a.k_norm).map(|n| n.weight.clone()));
            }
            crate::nn::Mixer::Linear(la) => {
                proj(&la.proj, &mut v);
                lin(&la.out, &mut v);
                v.extend([la.conv_w.clone(), la.dt_bias.clone(), la.neg_a.clone(), la.norm_w.clone(), la.ones.clone()]);
            }
        }
        match &b.mlp {
            crate::nn::FeedForward::Dense(m) => {
                proj(&m.gate_up, &mut v);
                lin(&m.down, &mut v);
            }
            crate::nn::FeedForward::Moe(m) => {
                lin(&m.router, &mut v);
                for e in [&m.gate, &m.up, &m.down] {
                    match e {
                        crate::moe::Experts::Dense { w } => v.push(w.clone()),
                        crate::moe::Experts::Quantized { wq, scales, biases, .. } => v.extend([wq.clone(), scales.clone(), biases.clone()]),
                    }
                }
                if let Some(sh) = &m.shared {
                    proj(&sh.mlp.gate_up, &mut v);
                    lin(&sh.mlp.down, &mut v);
                    lin(&sh.gate, &mut v);
                }
            }
        }
        v.extend([b.input_norm.weight.clone(), b.post_attn_norm.weight.clone()]);
    }
    v.push(model.norm.weight.clone());
    if let Some(h) = &model.lm_head {
        lin(h, &mut v);
    }
    v
}
