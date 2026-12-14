//! Adaptable decoder block projection [`Module`] enum, PEFT paths, and per-layer geometry.

use crate::nn::Config;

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
