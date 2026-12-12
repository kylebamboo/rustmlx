//! Adapter configuration: the adaptable modules, PEFT's `target_modules`, rank/alpha patterns,
//! scales and `adapter_config.json` (docs/FP_CONTRACT.md "LoRA").

use super::CONFIG_FILE;
use crate::json::{self, Json};
use crate::nn::Config;
use crate::{Error, Result};

/// A linear layer of a decoder block that can carry an adapter, in the fixed order that
/// defines [`Module::index`] (used by initialisation keys and the parameter order). The last
/// five are the projections of a linear-attention (Gated DeltaNet) layer of a hybrid model
/// (docs/FP_CONTRACT_LINEAR_ATTENTION_GRAD.md, "LoRA on hybrid models").
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Module {
    Q,
    K,
    V,
    O,
    Gate,
    Up,
    Down,
    InProjQkv,
    InProjZ,
    InProjB,
    InProjA,
    OutProj,
}

impl Module {
    /// Modules per block.
    pub const COUNT: usize = 12;
    pub const ALL: [Module; Module::COUNT] = [
        Module::Q,
        Module::K,
        Module::V,
        Module::O,
        Module::Gate,
        Module::Up,
        Module::Down,
        Module::InProjQkv,
        Module::InProjZ,
        Module::InProjB,
        Module::InProjA,
        Module::OutProj,
    ];
    /// The projections of a linear-attention layer.
    pub const LINEAR_ATTN: [Module; 5] = [Module::InProjQkv, Module::InProjZ, Module::InProjB, Module::InProjA, Module::OutProj];

    /// Position in [`Module::ALL`] (0..11).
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
            Module::InProjQkv => "in_proj_qkv",
            Module::InProjZ => "in_proj_z",
            Module::InProjB => "in_proj_b",
            Module::InProjA => "in_proj_a",
            Module::OutProj => "out_proj",
        }
    }

    pub(crate) fn parent(self) -> &'static str {
        match self {
            Module::Q | Module::K | Module::V | Module::O => "self_attn",
            Module::Gate | Module::Up | Module::Down => "mlp",
            _ => "linear_attn",
        }
    }

    /// Module path in a Hugging Face causal LM: `model.layers.{layer}.self_attn.q_proj`.
    pub fn path(self, layer: usize) -> String {
        format!("model.layers.{layer}.{}.{}", self.parent(), self.name())
    }

    /// The path under the decoder prefix `prefix` (`"model."`, or `"model.language_model."`
    /// for a Qwen3.5 checkpoint): what PEFT names it in that model.
    pub fn path_in(self, prefix: &str, layer: usize) -> String {
        format!("{prefix}layers.{layer}.{}.{}", self.parent(), self.name())
    }

    /// Does block `layer` of a model with `c` have this projection? q/k/v/o: full-attention
    /// layers; the linear-attention projections: linear-attention layers; gate/up/down: every
    /// layer (an MoE layer's are refused separately).
    pub fn exists(self, c: &Config, layer: usize) -> bool {
        let linear = crate::linear::layer_kind(c, layer).is_ok_and(|k| k == crate::nn::LayerKind::Linear);
        match self.parent() {
            "self_attn" => !linear,
            "linear_attn" => linear,
            _ => layer < c.num_layers,
        }
    }

    /// (in, out) features of this layer in a model with `c` ((0, 0) for a linear-attention
    /// projection of a model without linear layers). A gated attention's q_proj has 2·H·hd
    /// outputs (query and gate).
    pub fn dims(self, c: &Config) -> (usize, usize) {
        let (d, q, kv, f) = (c.hidden_size, c.num_heads * c.head_dim, c.num_kv_heads * c.head_dim, c.intermediate_size);
        let gate = c.hybrid.as_ref().is_some_and(|h| h.attn_output_gate);
        let la = c.hybrid.as_ref().map(|h| &h.linear);
        let (conv, nv, hv) = la.map_or((0, 0, 0), |l| (l.conv_dim(), l.num_v_heads * l.v_head_dim, l.num_v_heads));
        let din = if la.is_some() { d } else { 0 };
        match self {
            Module::Q => (d, if gate { 2 * q } else { q }),
            Module::K | Module::V => (d, kv),
            Module::O => (q, d),
            Module::Gate | Module::Up => (d, f),
            Module::Down => (f, d),
            Module::InProjQkv => (din, conv),
            Module::InProjZ => (din, nv),
            Module::InProjB | Module::InProjA => (din, hv),
            Module::OutProj => (nv, din),
        }
    }
}

/// Read a path, target or pattern key written for a checkpoint whose decoder lives under
/// `model.language_model.` (Qwen3.5) in our canonical `model.layers.` form (every match on
/// targets and pattern keys goes through this, wherever the configuration came from).
pub(crate) fn canonical_path(s: &str) -> String {
    s.replace("model.language_model.", "model.").replace("language_model.layers.", "layers.").replace("language_model.embed_tokens", "embed_tokens")
}

/// A canonical full path or anchored key (`model.layers.…`, `^model.layers.…`) under the decoder
/// prefix `prefix`; other entries (leaf names, suffixes) are unchanged.
pub(crate) fn prefixed_path(s: &str, prefix: &str) -> String {
    let (caret, body) = s.strip_prefix('^').map_or(("", s), |b| ("^", b));
    match body.strip_prefix("model.layers.") {
        Some(rest) => format!("{caret}{prefix}layers.{rest}"),
        None => s.to_string(),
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
    /// Also the MLP (gate/up/down), and q/k/v/o if missing: adds to the list (with
    /// [`LoraConfig::with_linear_attn`], in either order); `"all-linear"` stays as it is.
    pub fn with_mlp(mut self) -> Self {
        if let Targets::Modules(l) = &mut self.target_modules {
            l.extend(Module::ALL[..7].iter().map(|m| m.name().to_string()).filter(|n| !l.contains(n)).collect::<Vec<_>>());
        }
        self
    }

    /// Also the five linear-attention projections (`in_proj_qkv`, `in_proj_z`, `in_proj_b`,
    /// `in_proj_a`, `out_proj`) of a hybrid model's linear layers.
    pub fn with_linear_attn(mut self) -> Self {
        if let Targets::Modules(l) = &mut self.target_modules {
            l.extend(Module::LINEAR_ATTN.iter().map(|m| m.name().to_string()).filter(|n| !l.contains(n)).collect::<Vec<_>>());
        }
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
        let target = canonical_path(target);
        let target = target.as_str();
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
        let path = &canonical_path(path);
        let r = self.rank_pattern.iter().find(|(k, _)| pattern_matches(&canonical_path(k), path)).map_or(self.r, |p| p.1);
        let a = self.alpha_pattern.iter().find(|(k, _)| pattern_matches(&canonical_path(k), path)).map_or(self.alpha, |p| p.1);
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

    /// Check the configuration against a model with config `c`: ranks >= 1, scales valid,
    /// pattern keys supported (and distinct in canonical form), every target naming at least one
    /// projection the model has, and none naming an unsupported module.
    pub fn validate(&self, c: &Config) -> Result<()> {
        let num_layers = c.num_layers;
        let modules = |i: usize| Module::ALL.into_iter().filter(move |m| m.exists(c, i));
        for (k, _) in &self.rank_pattern {
            check_pattern_key(k)?;
        }
        for (k, _) in &self.alpha_pattern {
            check_pattern_key(k)?;
        }
        // a JSON object cannot repeat a key: a config with one could be saved but never loaded
        // (in canonical form: both decoder prefixes of one key are one key once saved)
        for (name, keys) in [("rank_pattern", self.rank_pattern.iter().map(|p| canonical_path(&p.0)).collect::<Vec<_>>()), ("alpha_pattern", self.alpha_pattern.iter().map(|p| canonical_path(&p.0)).collect())] {
            if let Some((i, k)) = keys.iter().enumerate().find(|(i, k)| keys[..*i].contains(k)) {
                let _ = i;
                return Err(Error::InvalidArgument(format!("{name} repeats the key {k:?}")));
            }
        }
        if let Targets::Modules(list) = &self.target_modules {
            if list.is_empty() {
                return Err(Error::InvalidArgument("target_modules is empty".into()));
            }
            for t in &list.iter().map(|t| canonical_path(t)).collect::<Vec<_>>() {
                if UNSUPPORTED_PATHS.iter().any(|p| target_matches(t, p)) {
                    return Err(Error::Unsupported(format!("target module {t:?}: adapters on the embedding or the output head are not supported")));
                }
                let parts: Vec<&str> = t.split('.').collect();
                if parts.last() == Some(&"conv1d") || parts.iter().any(|p| ["visual", "mtp"].contains(p)) {
                    return Err(Error::Unsupported(format!("target module {t:?}: only linear projections of the text decoder can carry adapters (not conv1d, the vision tower or the MTP head)")));
                }
                // a full path naming a projection its layer does not have (e.g. self_attn.q_proj of a linear-attention layer)
                if let Some((i, m)) = (0..num_layers).flat_map(|i| Module::ALL.into_iter().map(move |m| (i, m))).find(|(i, m)| m.path(*i) == *t && !m.exists(c, *i)) {
                    return Err(Error::Unsupported(format!("target module {t:?}: layer {i} has no {}.{} (a {} layer)", m.parent(), m.name(), if m.parent() == "linear_attn" { "full-attention" } else { "linear-attention" })));
                }
                let hit = (0..num_layers).any(|i| modules(i).any(|m| target_matches(t, &m.path(i))));
                if !hit {
                    return Err(Error::InvalidArgument(format!("target module {t:?} matches no projection (q/k/v/o/gate/up/down_proj, or in_proj_qkv/z/b/a and out_proj of a linear-attention layer) of this {num_layers}-layer model")));
                }
            }
        }
        if !(0..num_layers).any(|i| modules(i).any(|m| self.targets(i, m))) {
            return Err(Error::InvalidArgument("the configuration adapts no layer".into()));
        }
        for i in 0..num_layers {
            for m in modules(i) {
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
            ("lora_dropout".into(), Json::from_u64(0)),
            ("modules_to_save".into(), Json::Null),
            ("peft_type".into(), str_("LORA")),
            ("r".into(), Json::from_u64(self.r as u64)),
            ("rank_pattern".into(), Json::Object(self.rank_pattern.iter().map(|(k, v)| (path(k), Json::from_u64(*v as u64))).collect())),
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
