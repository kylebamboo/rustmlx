//! Adapter configuration: the adaptable modules, PEFT's `target_modules`, rank/alpha patterns,
//! scales and `adapter_config.json` (docs/FP_CONTRACT.md "LoRA").

use super::CONFIG_FILE;
use crate::nn::Config;
use crate::{Error, Result};

mod json;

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
    SharedGate,
    SharedUp,
    SharedDown,
    /// Separate pre-`o_proj` attention output gate (`self_attn.gate_proj`, Muse-Glimmer).
    AttnGate,
}

impl Module {
    /// Modules per block.
    pub const COUNT: usize = 16;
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
        Module::SharedGate,
        Module::SharedUp,
        Module::SharedDown,
        Module::AttnGate,
    ];
    /// The projections of a linear-attention layer.
    pub const LINEAR_ATTN: [Module; 5] = [Module::InProjQkv, Module::InProjZ, Module::InProjB, Module::InProjA, Module::OutProj];
    /// The projections of an MoE layer's shared expert (`mlp.shared_expert.{gate,up,down}_proj`).
    pub const SHARED_EXPERT: [Module; 3] = [Module::SharedGate, Module::SharedUp, Module::SharedDown];

    /// Position in [`Module::ALL`] (0..16).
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
            Module::Gate | Module::SharedGate | Module::AttnGate => "gate_proj",
            Module::Up | Module::SharedUp => "up_proj",
            Module::Down | Module::SharedDown => "down_proj",
            Module::InProjQkv => "in_proj_qkv",
            Module::InProjZ => "in_proj_z",
            Module::InProjB => "in_proj_b",
            Module::InProjA => "in_proj_a",
            Module::OutProj => "out_proj",
        }
    }

    pub(crate) fn parent(self) -> &'static str {
        match self {
            Module::Q | Module::K | Module::V | Module::O | Module::AttnGate => "self_attn",
            Module::Gate | Module::Up | Module::Down => "mlp",
            Module::SharedGate | Module::SharedUp | Module::SharedDown => "mlp.shared_expert",
            _ => "linear_attn",
        }
    }

    /// Whether `self` at block `layer` of `c` is a packed MoE expert projection
    /// (`mlp.switch_mlp.{gate,up,down}_proj`).
    pub fn is_moe_expert(self, c: &Config, layer: usize) -> bool {
        matches!(self, Module::Gate | Module::Up | Module::Down) && c.moe.as_ref().is_some_and(|mc| mc.is_sparse(layer))
    }

    /// Module path in a Hugging Face causal LM: `model.layers.{layer}.self_attn.q_proj`.
    pub fn path(self, layer: usize) -> String {
        format!("model.layers.{layer}.{}.{}", self.parent(), self.name())
    }

    /// Module path at block `layer` of `c`: `model.layers.{layer}.mlp.switch_mlp.{name}` for
    /// packed MoE experts, otherwise [`Module::path`].
    pub fn path_at(self, c: &Config, layer: usize) -> String {
        if self.is_moe_expert(c, layer) {
            format!("model.layers.{layer}.mlp.switch_mlp.{}", self.name())
        } else {
            self.path(layer)
        }
    }

    /// The path under the decoder prefix `prefix` (`"model."`, or `"model.language_model."`
    /// for a Qwen3.5 checkpoint): what PEFT names it in that model.
    pub fn path_in(self, prefix: &str, layer: usize) -> String {
        format!("{prefix}layers.{layer}.{}.{}", self.parent(), self.name())
    }

    /// Like [`Module::path_in`], using `mlp.switch_mlp.{name}` for packed MoE experts.
    pub fn path_in_at(self, c: &Config, prefix: &str, layer: usize) -> String {
        if self.is_moe_expert(c, layer) {
            format!("{prefix}layers.{layer}.mlp.switch_mlp.{}", self.name())
        } else {
            self.path_in(prefix, layer)
        }
    }

    /// Does block `layer` of a model with `c` have this projection? q/k/v/o: full-attention
    /// layers; the linear-attention projections: linear-attention layers; gate/up/down: every
    /// layer (dense MLP or packed MoE experts); shared_expert.*: sparse MoE layers with a shared expert.
    pub fn exists(self, c: &Config, layer: usize) -> bool {
        if layer >= c.num_layers {
            return false;
        }
        let linear = crate::linear::layer_kind(c, layer).is_ok_and(|k| k == crate::nn::LayerKind::Linear);
        let la_ovr = c.layer_attn.as_ref().and_then(|v| v.get(layer));
        match self {
            Module::V => !linear && la_ovr.is_none_or(|l| l.has_v_proj),
            Module::AttnGate => !linear && la_ovr.is_some_and(|l| l.has_attn_gate),
            _ => match self.parent() {
                "self_attn" => !linear,
                "linear_attn" => linear,
                "mlp.shared_expert" => c.moe.as_ref().is_some_and(|mc| mc.is_sparse(layer) && mc.shared_intermediate_size.is_some()),
                _ => true,
            },
        }
    }

    /// (in, out) features of this layer in a model with `c` ((0, 0) for a linear-attention
    /// projection of a model without linear layers, or a shared-expert projection on a model
    /// without a shared expert). A gated attention's q_proj has 2·H·hd outputs (query and gate).
    pub fn dims(self, c: &Config) -> (usize, usize) {
        let (d, q, kv, f) = (c.hidden_size, c.num_heads * c.head_dim, c.num_kv_heads * c.head_dim, c.intermediate_size);
        let si = c.moe.as_ref().and_then(|mc| mc.shared_intermediate_size).unwrap_or(0);
        let gate = c.hybrid.as_ref().is_some_and(|h| h.attn_output_gate);
        let la = c.hybrid.as_ref().map(|h| &h.linear);
        let (conv, nv, hv) = la.map_or((0, 0, 0), |l| (l.conv_dim(), l.num_v_heads * l.v_head_dim, l.num_v_heads));
        let din = if la.is_some() { d } else { 0 };
        let ds = if si > 0 { d } else { 0 };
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
            Module::SharedGate | Module::SharedUp => (ds, si),
            Module::SharedDown => (si, ds),
            Module::AttnGate => (d, q),
        }
    }

    /// `(in, out)` features at block `layer` of `c` (uses `moe_intermediate_size` on sparse MoE
    /// layers and `c.layer_attn[layer]` when heterogeneous per-layer attention geometry is set,
    /// otherwise [`Module::dims`]).
    pub fn dims_at(self, c: &Config, layer: usize) -> (usize, usize) {
        if let Some(la) = c.layer_attn.as_ref().and_then(|v| v.get(layer)) {
            let d = c.hidden_size;
            let q = c.num_heads * la.head_dim;
            let kv = la.num_kv_heads * la.head_dim;
            match self {
                Module::Q => return (d, q),
                Module::K => return (d, kv),
                Module::V => return if la.has_v_proj { (d, kv) } else { (0, 0) },
                Module::O => return (q, d),
                Module::AttnGate => return if la.has_attn_gate { (d, q) } else { (0, 0) },
                _ => {}
            }
        }
        if let Some(mc) = c.moe.as_ref().filter(|mc| mc.is_sparse(layer)) {
            let (d, i) = (c.hidden_size, mc.moe_intermediate_size);
            match self {
                Module::Gate | Module::Up => return (d, i),
                Module::Down => return (i, d),
                _ => {}
            }
        }
        self.dims(c)
    }
}

/// Read a path, target or pattern key written for a checkpoint whose decoder lives under
/// `model.language_model.` (Qwen3.5) in our canonical `model.layers.` form (every match on
/// targets and pattern keys goes through this, wherever the configuration came from).
pub(crate) fn canonical_path(s: &str) -> String {
    let mut out = s
        .replace("model.language_model.", "model.")
        .replace("language_model.layers.", "layers.")
        .replace("language_model.norm", "norm")
        .replace("language_model.embed_tokens", "embed_tokens")
        .replace(".mlp.shared_experts.", ".mlp.shared_expert.")
        .replace(".feed_forward.shared_expert.", ".mlp.shared_expert.")
        .replace(".feed_forward.shared_experts.", ".mlp.shared_expert.");
    for (from, to) in [
        ("mlp.shared_experts.", "mlp.shared_expert."),
        ("^mlp.shared_experts.", "^mlp.shared_expert."),
        ("shared_experts.", "shared_expert."),
        ("^shared_experts.", "^shared_expert."),
        ("feed_forward.shared_expert.", "mlp.shared_expert."),
        ("^feed_forward.shared_expert.", "^mlp.shared_expert."),
        ("feed_forward.shared_experts.", "mlp.shared_expert."),
        ("^feed_forward.shared_experts.", "^mlp.shared_expert."),
    ] {
        if let Some(rest) = out.strip_prefix(from) {
            out = format!("{to}{rest}");
            break;
        }
    }
    out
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
    /// PEFT's `"all-linear"`: every linear projection of every block (q/k/v/o and gate/up/down,
    /// plus linear-attention projections on hybrids; never the embedding or output head).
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
    /// Weight-Decomposed Low-Rank Adaptation (`PEFT use_dora`; default `false`): decomposes
    /// `W + s * B @ A` into trainable row magnitude `m` (`lora_magnitude_vector`) and unit-norm
    /// direction (`docs/FP_CONTRACT_DORA.md` §2).
    pub use_dora: bool,
    /// Training-time input dropout probability in `[0, 1)` (PEFT `lora_dropout`; default `0.0`).
    /// Bit-exact Philox-4x32-10 during training; never applied during inference
    /// (docs/FP_CONTRACT_LORA_DROPOUT.md).
    pub dropout: f64,
    /// Per-module rank: `(key, r)`, first match wins (PEFT `rank_pattern`; see
    /// [`LoraConfig::rank_alpha`]).
    pub rank_pattern: Vec<(String, usize)>,
    /// Per-module alpha (PEFT `alpha_pattern`).
    pub alpha_pattern: Vec<(String, f64)>,
    /// PEFT `layers_to_transform`: only these blocks (for `target_modules` entries matched as
    /// suffixes; `None` or empty: all blocks).
    pub layers_to_transform: Option<Vec<usize>>,
    /// PEFT `modules_to_save`: full-rank decoder modules trained alongside the LoRA adapters
    /// (supported: `input_layernorm`, `post_attention_layernorm`, `q_norm`, `k_norm`, `norm`,
    /// and untied dense `lm_head`; docs/FP_CONTRACT_MODULES_TO_SAVE.md).
    pub modules_to_save: Vec<String>,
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
            use_dora: false,
            dropout: 0.0,
            rank_pattern: vec![],
            alpha_pattern: vec![],
            layers_to_transform: None,
            modules_to_save: vec![],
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

fn parse_decimal(s: &str) -> Option<usize> {
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) || (s.len() > 1 && s.starts_with('0')) {
        return None;
    }
    s.parse().ok()
}

/// Parse a canonical per-expert PEFT target entry:
/// `model.layers.{i}.mlp.experts.{e}.{gate|up|down}_proj` -> `(Some(i), e, Module)`
/// or `[mlp.]experts.{e}.{gate|up|down}_proj` -> `(None, e, Module)`.
pub(crate) fn parse_peft_expert_target(t: &str) -> Option<(Option<usize>, usize, Module)> {
    let parse_tail = |rest: &str| -> Option<(usize, Module)> {
        let (es, proj) = rest.split_once('.')?;
        let e = parse_decimal(es)?;
        let m = [Module::Gate, Module::Up, Module::Down].into_iter().find(|m| m.name() == proj)?;
        Some((e, m))
    };
    if let Some(after) = t.strip_prefix("model.layers.") {
        let (ls, rest) = after.split_once(".mlp.experts.")?;
        let i = parse_decimal(ls)?;
        let (e, m) = parse_tail(rest)?;
        return Some((Some(i), e, m));
    }
    let rest = t.strip_prefix("mlp.experts.").or_else(|| t.strip_prefix("experts."))?;
    let (e, m) = parse_tail(rest)?;
    Some((None, e, m))
}

/// Paths PEFT would see that we never adapt (refused when targeted).
const UNSUPPORTED_PATHS: [&str; 2] = ["model.embed_tokens", "lm_head"];

impl LoraConfig {
    /// Adapt every linear projection of every decoder block (`"all-linear"`): attention + FFN
    /// on dense models, plus linear-attention projections on hybrids.
    pub fn all_linear() -> Self {
        LoraConfig { target_modules: Targets::AllLinear, ..LoraConfig::default() }
    }

    /// Recommended default for `c`: attention + FFN (`all-linear`) on dense and hybrid models,
    /// and attention-only (`q/k/v/o`, plus linear-attention on hybrids) on MoE models so default
    /// adapters stay PEFT/Unsloth-interoperable and low-memory. Opt in to packed MoE expert LoRA
    /// with `LoraConfig::all_linear()` or `parse_targets("attn+experts")` / `"experts"`.
    pub fn for_model(c: &Config) -> Self {
        if c.moe.is_some() {
            let d = LoraConfig::default();
            if c.hybrid.is_some() { d.with_linear_attn() } else { d }
        } else {
            LoraConfig::all_linear()
        }
    }

    /// Parse a user-facing target specification: `"all-linear"`, `"attn"`, `"mlp"`, `"attn+mlp"`,
    /// `"experts"`, `"attn+experts"`, `"linear-attn"`, or a comma-separated list of module names
    /// or paths.
    pub fn parse_targets(spec: &str) -> Result<Targets> {
        let s = spec.trim();
        if s.is_empty() {
            return Err(Error::InvalidArgument("empty target_modules specification".into()));
        }
        if s.eq_ignore_ascii_case("all-linear") {
            return Ok(Targets::AllLinear);
        }
        let mut out = vec![];
        let mut push = |name: &str| {
            let n = name.to_string();
            if !out.contains(&n) {
                out.push(n);
            }
        };
        for part in s.split(',') {
            let p = part.trim();
            if p.is_empty() {
                return Err(Error::InvalidArgument(format!("empty entry in target_modules {spec:?}")));
            }
            if p.eq_ignore_ascii_case("all-linear") {
                return Err(Error::InvalidArgument("all-linear cannot be combined with other entries in --targets".into()));
            }
            match p.to_ascii_lowercase().as_str() {
                "attn" => ["q_proj", "k_proj", "v_proj", "o_proj"].into_iter().for_each(&mut push),
                "mlp" => ["gate_proj", "up_proj", "down_proj"].into_iter().for_each(&mut push),
                "attn+mlp" => ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"].into_iter().for_each(&mut push),
                "experts" => ["switch_mlp.gate_proj", "switch_mlp.up_proj", "switch_mlp.down_proj"].into_iter().for_each(&mut push),
                "attn+experts" => ["q_proj", "k_proj", "v_proj", "o_proj", "switch_mlp.gate_proj", "switch_mlp.up_proj", "switch_mlp.down_proj"].into_iter().for_each(&mut push),
                "shared-expert" | "shared_expert" => ["shared_expert.gate_proj", "shared_expert.up_proj", "shared_expert.down_proj"].into_iter().for_each(&mut push),
                "attn+shared-expert" | "attn+shared_expert" => {
                    ["q_proj", "k_proj", "v_proj", "o_proj", "shared_expert.gate_proj", "shared_expert.up_proj", "shared_expert.down_proj"].into_iter().for_each(&mut push);
                }
                "experts+shared-expert" | "experts+shared_expert" => {
                    ["switch_mlp.gate_proj", "switch_mlp.up_proj", "switch_mlp.down_proj", "shared_expert.gate_proj", "shared_expert.up_proj", "shared_expert.down_proj"].into_iter().for_each(&mut push);
                }
                "attn+experts+shared-expert" | "attn+experts+shared_expert" => {
                    ["q_proj", "k_proj", "v_proj", "o_proj", "switch_mlp.gate_proj", "switch_mlp.up_proj", "switch_mlp.down_proj", "shared_expert.gate_proj", "shared_expert.up_proj", "shared_expert.down_proj"]
                        .into_iter()
                        .for_each(&mut push);
                }
                "linear-attn" => Module::LINEAR_ATTN.iter().for_each(|m| push(m.name())),
                _ => push(p),
            }
        }
        Ok(Targets::Modules(out))
    }

    /// Validated `(p, inv_keep)` in f32 (docs/FP_CONTRACT_LORA_DROPOUT.md), or `None` when
    /// `f32(dropout)` is `0.0` or subnormal (exact no-dropout identity).
    pub fn dropout_params(&self) -> Result<Option<(f32, f32)>> {
        if !self.dropout.is_finite() || self.dropout < 0.0 || self.dropout >= 1.0 {
            return Err(Error::InvalidArgument(format!("lora_dropout {} must be finite and in [0, 1)", self.dropout)));
        }
        let p = self.dropout as f32;
        if p >= 1.0 {
            return Err(Error::InvalidArgument(format!("lora_dropout {} rounds to 1.0 in f32 (would drop every element)", self.dropout)));
        }
        if p == 0.0 || p.is_subnormal() {
            return Ok(None);
        }
        let inv_keep = (1.0f64 / (1.0f64 - self.dropout)) as f32;
        if !(inv_keep.is_normal() && inv_keep > 0.0) {
            return Err(Error::InvalidArgument(format!("lora_dropout {} produces non-normal inv_keep {inv_keep}", self.dropout)));
        }
        Ok(Some((p, inv_keep)))
    }

    /// Also train the layer and final RMSNorms (`input_layernorm`, `post_attention_layernorm`,
    /// `model.norm`) full-rank alongside LoRA adapters via `modules_to_save`.
    pub fn with_norms(mut self) -> Self {
        for n in ["input_layernorm", "post_attention_layernorm", "model.norm"] {
            if !self.modules_to_save.iter().any(|s| canonical_path(s) == n || (n == "model.norm" && canonical_path(s) == "norm")) {
                self.modules_to_save.push(n.to_string());
            }
        }
        self
    }

    /// Like [`LoraConfig::with_norms`], also adding `q_norm` and `k_norm` when `model` has them.
    pub fn with_all_norms(mut self, model: &crate::nn::LlamaModel) -> Self {
        self = self.with_norms();
        let has_q = model.layers.iter().any(|b| b.attn().and_then(|a| a.q_norm.as_ref()).is_some());
        let has_k = model.layers.iter().any(|b| b.attn().and_then(|a| a.k_norm.as_ref()).is_some());
        if has_q && !self.modules_to_save.iter().any(|s| s == "q_norm") {
            self.modules_to_save.push("q_norm".into());
        }
        if has_k && !self.modules_to_save.iter().any(|s| s == "k_norm") {
            self.modules_to_save.push("k_norm".into());
        }
        self
    }

    /// Also train an untied dense `lm_head` full-rank alongside LoRA adapters via `modules_to_save`.
    pub fn with_lm_head(mut self) -> Self {
        if !self.modules_to_save.iter().any(|s| s == "lm_head") {
            self.modules_to_save.push("lm_head".into());
        }
        self
    }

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

    /// Is `module` of block `layer` adapted? (PEFT's `check_target_module_exists`, dense path).
    pub fn targets(&self, layer: usize, module: Module) -> bool {
        self.targets_path(layer, &module.path(layer))
    }

    /// Is `module` of block `layer` of `c` adapted? (Matches `mlp.switch_mlp.{name}`, leaf names
    /// like `"gate_proj"`, or PEFT's per-expert `mlp.experts.{0..E}.{name}` on sparse MoE layers.)
    pub fn targets_at(&self, c: &Config, layer: usize, module: Module) -> bool {
        if self.targets_path(layer, &module.path_at(c, layer)) {
            return true;
        }
        if module.is_moe_expert(c, layer) {
            let peft_p0 = format!("model.layers.{layer}.mlp.experts.0.{}", module.name());
            return self.targets_path(layer, &peft_p0);
        }
        false
    }

    /// `(r, alpha)` of `module` at block `layer` of `c`, preserving PEFT's first-match-wins
    /// pattern order across both `mlp.switch_mlp.{name}` and `mlp.experts.{e}.{name}`.
    pub fn rank_alpha_at(&self, c: &Config, layer: usize, module: Module) -> (usize, f64) {
        self.rank_alpha_expert(c, layer, module, 0)
    }

    fn rank_alpha_expert(&self, c: &Config, layer: usize, module: Module, expert: usize) -> (usize, f64) {
        let sw = module.path_at(c, layer);
        if !module.is_moe_expert(c, layer) {
            return self.rank_alpha(&sw);
        }
        let ex = format!("model.layers.{layer}.mlp.experts.{expert}.{}", module.name());
        let hit = |raw_k: &str| {
            let ck = canonical_path(raw_k);
            pattern_matches(&ck, &sw) || pattern_matches(&ck, &ex)
        };
        let r = self.rank_pattern.iter().find(|(k, _)| hit(k)).map_or(self.r, |p| p.1);
        let a = self.alpha_pattern.iter().find(|(k, _)| hit(k)).map_or(self.alpha, |p| p.1);
        (r, a)
    }

    fn targets_path(&self, layer: usize, path: &str) -> bool {
        match &self.target_modules {
            // PEFT expands "all-linear" to suffix names, so the layer filter applies
            Targets::AllLinear => self.layer_selected(layer),
            Targets::Modules(list) => list.iter().any(|t| self.target_hits_path(t, layer, path)),
        }
    }

    /// PEFT's `layers_to_transform` filter on suffix matches: `None` selects every block; a
    /// list (even an empty one) selects exactly its indices (out-of-range ones are ignored).
    fn layer_selected(&self, layer: usize) -> bool {
        self.layers_to_transform.as_ref().is_none_or(|ls| ls.contains(&layer))
    }

    /// One `target_modules` entry against one projection path, as PEFT: an exact path matches
    /// regardless of `layers_to_transform`; a `"." + entry` suffix match must also pass the
    /// layer filter (if any).
    fn target_hits_path(&self, target: &str, layer: usize, path: &str) -> bool {
        let target = canonical_path(target);
        let target = target.as_str();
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
    /// projection the model has, and none naming an unsupported module. Full `modules_to_save`
    /// resolution (tied/quantised `lm_head`, present `q_norm`/`k_norm`) runs against `&LlamaModel`
    /// in [`super::LoraAdapter::new`] / [`super::LoraAdapter::load_into`].
    pub fn validate(&self, c: &Config) -> Result<()> {
        self.dropout_params()?;
        for raw in &self.modules_to_save {
            let e = canonical_path(raw);
            if e.is_empty() {
                return Err(Error::InvalidArgument("empty entry in modules_to_save".into()));
            }
            if target_matches(&e, "model.embed_tokens") || e == "embed_tokens" {
                return Err(Error::Unsupported(format!("modules_to_save {e:?}: training embed_tokens is not supported")));
            }
        }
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
            let canon_list: Vec<String> = list.iter().map(|t| canonical_path(t)).collect();
            let mut per_expert_hits: std::collections::HashMap<(usize, Module), std::collections::HashSet<usize>> = std::collections::HashMap::new();
            for t in &canon_list {
                if UNSUPPORTED_PATHS.iter().any(|p| target_matches(t, p)) {
                    return Err(Error::Unsupported(format!("target module {t:?}: adapters on the embedding or the output head are not supported")));
                }
                let parts: Vec<&str> = t.split('.').collect();
                if parts.contains(&"experts") {
                    let Some((opt_l, e, m)) = parse_peft_expert_target(t) else {
                        return Err(Error::Unsupported(format!("target module {t:?}: unrecognized MoE expert target path")));
                    };
                    let Some(mc) = &c.moe else {
                        return Err(Error::Unsupported(format!("target module {t:?}: model has no MoE layers")));
                    };
                    if e >= mc.num_experts {
                        return Err(Error::Format(format!("target module {t:?}: expert {e} >= num_experts {}", mc.num_experts)));
                    }
                    match opt_l {
                        Some(i) => {
                            if i >= num_layers || !m.is_moe_expert(c, i) {
                                return Err(Error::Format(format!("target module {t:?}: layer {i} is not a sparse MoE layer")));
                            }
                            per_expert_hits.entry((i, m)).or_default().insert(e);
                        }
                        None => {
                            let mut any_sparse = false;
                            for i in 0..num_layers {
                                if m.is_moe_expert(c, i) && self.layer_selected(i) {
                                    any_sparse = true;
                                    per_expert_hits.entry((i, m)).or_default().insert(e);
                                }
                            }
                            if !any_sparse {
                                return Err(Error::InvalidArgument(format!("target module {t:?} matches no selected sparse MoE layer")));
                            }
                        }
                    }
                    continue;
                }
                if parts.last() == Some(&"conv1d")
                    || parts.iter().any(|p| ["visual", "mtp", "shared_expert_gate"].contains(p))
                    || parts.ends_with(&["mlp", "gate"])
                    || *t == "gate"
                {
                    return Err(Error::Unsupported(format!(
                        "target module {t:?}: only attention, MLP/MoE experts, shared_expert, and linear-attention projections of the text decoder can carry adapters (not conv1d, router gate, shared_expert_gate, vision tower, or MTP head)"
                    )));
                }
                if parts.contains(&"shared_expert") && c.moe.as_ref().and_then(|mc| mc.shared_intermediate_size).is_none() {
                    return Err(Error::Unsupported(format!("target module {t:?}: model has no MoE shared_expert")));
                }
                // a full path naming a projection its layer does not have (e.g. self_attn.q_proj of a linear-attention layer)
                if let Some((i, m)) = (0..num_layers).flat_map(|i| Module::ALL.into_iter().map(move |m| (i, m))).find(|(i, m)| m.path_at(c, *i) == *t && !m.exists(c, *i)) {
                    return Err(Error::Unsupported(format!("target module {t:?}: layer {i} has no {}.{} (a {} layer)", m.parent(), m.name(), if m.parent() == "linear_attn" { "full-attention" } else { "linear-attention" })));
                }
                let hit = (0..num_layers).any(|i| modules(i).any(|m| target_matches(t, &m.path_at(c, i))));
                if !hit {
                    return Err(Error::InvalidArgument(format!("target module {t:?} matches no projection (q/k/v/o/gate/up/down_proj, switch_mlp.{{gate,up,down}}_proj, or in_proj_qkv/z/b/a and out_proj of a linear-attention layer) of this {num_layers}-layer model")));
                }
            }
            if let Some(mc) = &c.moe {
                for ((i, m), seen) in &per_expert_hits {
                    if !self.targets_path(*i, &m.path_at(c, *i)) && seen.len() != mc.num_experts {
                        return Err(Error::Unsupported(format!(
                            "layer {i} {}: per-expert target_modules lists {} of {} experts (partial expert subsets are not supported)",
                            m.name(),
                            seen.len(),
                            mc.num_experts
                        )));
                    }
                }
            }
        }
        if let Some(mc) = &c.moe {
            for i in 0..num_layers {
                for m in [Module::Gate, Module::Up, Module::Down] {
                    if m.is_moe_expert(c, i) && self.targets_at(c, i, m) {
                        let base_ra = self.rank_alpha_expert(c, i, m, 0);
                        let raw_ex0 = self.rank_alpha(&format!("model.layers.{i}.mlp.experts.0.{}", m.name()));
                        let has_exp_pat = self.rank_pattern.iter().any(|(k, _)| k.contains("experts."))
                            || self.alpha_pattern.iter().any(|(k, _)| k.contains("experts."));
                        if has_exp_pat && raw_ex0 != base_ra {
                            return Err(Error::Unsupported(format!(
                                "layer {i} {}: conflicting switch_mlp and experts.N rank/alpha patterns ({base_ra:?} vs {raw_ex0:?})",
                                m.name()
                            )));
                        }
                        for e in 1..mc.num_experts {
                            let ra = self.rank_alpha_expert(c, i, m, e);
                            let raw_e = self.rank_alpha(&format!("model.layers.{i}.mlp.experts.{e}.{}", m.name()));
                            if ra != base_ra || (has_exp_pat && raw_e != raw_ex0) {
                                return Err(Error::Unsupported(format!(
                                    "layer {i} {}: non-uniform per-expert rank/alpha ({base_ra:?} vs {ra:?} at expert {e}) is not supported",
                                    m.name()
                                )));
                            }
                        }
                    }
                }
            }
        }
        if !(0..num_layers).any(|i| modules(i).any(|m| self.targets_at(c, i, m))) {
            return Err(Error::InvalidArgument("the configuration adapts no layer".into()));
        }
        for i in 0..num_layers {
            for m in modules(i) {
                if self.targets_at(c, i, m) {
                    let (r, a) = self.rank_alpha_at(c, i, m);
                    LoraConfig::scale(r, a, self.use_rslora).map_err(|e| Error::InvalidArgument(format!("{}: {e}", m.path_at(c, i))))?;
                }
            }
        }
        Ok(())
    }
}

/// PEFT's list match: the path equals `target` or ends with `"." + target`.
fn target_matches(target: &str, path: &str) -> bool {
    path == target || path.strip_suffix(target).is_some_and(|p| p.ends_with('.'))
}
