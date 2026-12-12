//! The adapted layer, the adapters of a model, and PEFT-layout save/load (docs/FP_CONTRACT.md
//! "LoRA").

use super::{CONFIG_FILE, LoraConfig, Module, PEFT_PREFIX, WEIGHTS_FILE};
use crate::json;
use crate::nn::{FeedForward, Linear, LlamaModel, Mixer, Projections};
use crate::random::Key;
use crate::safetensors::SafeTensors;
use crate::{Array, BinaryOp, Dtype, Error, Result};
use std::path::Path;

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
    layers: Vec<[Option<LoraLayer>; Module::COUNT]>,
    /// The model's decoder prefix (`model.`, or `model.language_model.` for Qwen3.5): the
    /// saved tensor names and full paths use it, as PEFT names that model's modules.
    prefix: String,
}

fn eval_layers(layers: &[[Option<LoraLayer>; Module::COUNT]]) -> Result<()> {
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
        config.validate(c)?;
        let dev = model.device;
        let key = Key::new(config.seed);
        let mut layers = vec![];
        for i in 0..c.num_layers {
            let li = u32::try_from(i).map_err(|_| Error::Unsupported("more than 2^32 layers".into()))?;
            let mut slots: [Option<LoraLayer>; Module::COUNT] = Default::default();
            for m in Module::ALL {
                if !config.targets(i, m) || !m.exists(c, i) {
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
        Ok(LoraAdapter { config, layers, prefix: peft_prefix(model) })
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
                    if !m.exists(&model.config, i) {
                        return Err(Error::InvalidArgument(format!("{}: the adapter has this module, but layer {i} of the model does not (another layer layout)", m.path(i))));
                    }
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
    /// `base_model.model.model.layers.{i}.{self_attn|mlp|linear_attn}.{name}.lora_{A|B}.weight`,
    /// or `model.language_model.layers` for a `*ForConditionalGeneration` model (Qwen3-VL, Qwen3.5):
    /// the prefix follows the architecture, not the weight names; metadata `format: pt`) and
    /// `dir/adapter_config.json`, as PEFT's `save_pretrained`.
    pub fn save(&self, dir: impl AsRef<Path>) -> Result<()> {
        let dir = dir.as_ref();
        std::fs::create_dir_all(dir).map_err(|e| Error::Io(format!("{}: {e}", dir.display())))?;
        let mut named: Vec<(String, &Array)> = vec![];
        for (i, l) in self.layers.iter().enumerate() {
            for m in Module::ALL {
                if let Some(x) = &l[m.index()] {
                    named.push((format!("{PEFT_PREFIX}{}.lora_A.weight", m.path_in(&self.prefix, i)), &x.a));
                    named.push((format!("{PEFT_PREFIX}{}.lora_B.weight", m.path_in(&self.prefix, i)), &x.b));
                }
            }
        }
        let refs: Vec<(&str, &Array)> = named.iter().map(|(n, a)| (n.as_str(), *a)).collect();
        crate::safetensors::save(dir.join(WEIGHTS_FILE), &refs, &[("format", "pt")])?;
        let cfg = dir.join(CONFIG_FILE);
        std::fs::write(&cfg, self.config.to_json_in(&self.prefix)?).map_err(|e| Error::Io(format!("{}: {e}", cfg.display())))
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
        config.validate(c)?;
        checked(&config)?;
        let st = SafeTensors::open(dir.join(WEIGHTS_FILE), model.device)?;
        let fmt = |m: String| Error::Format(format!("{WEIGHTS_FILE}: {m}"));
        let mut a_b: Vec<[[Option<Array>; 2]; Module::COUNT]> = (0..c.num_layers).map(|_| Default::default()).collect();
        for name in st.names() {
            let (layer, m, which) = parse_name(name, c.num_layers).ok_or_else(|| {
                if ["embed", "lm_head", "magnitude", "modules_to_save", "lora_embedding", "visual.", "mtp.", "conv1d"].iter().any(|s| name.contains(s)) {
                    Error::Unsupported(format!("{WEIGHTS_FILE}: tensor {name:?} (only lora_A/lora_B of decoder projections are supported)"))
                } else {
                    fmt(format!("unknown tensor {name:?}"))
                }
            })?;
            if !config.targets(layer, m) {
                return Err(fmt(format!("tensor {name:?} is for a module not in target_modules")));
            }
            if !m.exists(c, layer) {
                return Err(Error::Unsupported(format!("{WEIGHTS_FILE}: tensor {name:?}: layer {layer} has no {}.{}", m.parent(), m.name())));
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
            let slot = &mut a_b[layer][m.index()][which];
            if slot.is_some() {
                return Err(fmt(format!("tensor {name:?}: the same module is also stored under the other decoder prefix")));
            }
            *slot = Some(t.try_astype(Dtype::F32)?.try_contiguous()?);
        }
        let mut layers = vec![];
        for (i, slots) in a_b.into_iter().enumerate() {
            let mut out: [Option<LoraLayer>; Module::COUNT] = Default::default();
            for (m, [a, b]) in Module::ALL.into_iter().zip(slots) {
                if !config.targets(i, m) || !m.exists(c, i) {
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
        Ok(LoraAdapter { config, layers, prefix: peft_prefix(model) })
    }
}

/// `base_model.model.model.layers.{i}.{parent}.{name}.lora_{A|B}.weight` (or
/// `model.language_model.layers`) -> (i, module, 0 for A / 1 for B).
fn parse_name(name: &str, num_layers: usize) -> Option<(usize, Module, usize)> {
    let rest = name.strip_prefix(PEFT_PREFIX)?;
    let rest = rest.strip_prefix("model.layers.").or_else(|| rest.strip_prefix("model.language_model.layers."))?;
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

/// Block `i`'s feed-forward layer on its normed input `h`, with its LoRA adapters (if any).
pub(crate) fn feed_forward(model: &LlamaModel, i: usize, layer: &crate::nn::Block, h: &Array) -> Result<Array> {
    use crate::lora::Module as M;
    let lora = |m: M| model.adapter.as_ref().and_then(|ad| ad.get(i, m));
    match &layer.mlp {
        FeedForward::Dense(mlp) => {
            let gu = crate::lora::adapt_all(mlp.gate_up.forward(h)?, h, &[lora(M::Gate), lora(M::Up)])?;
            let [g, u] = gu.as_slice() else { return Err(Error::Internal("gate_up yields two outputs".into())) };
            let s = Array::try_swiglu(g, u)?;
            let [yd] = crate::lora::adapt_all(vec![mlp.down.forward(&s)?], &s, &[lora(M::Down)])?.try_into().map_err(|_| Error::Internal("down yields one output".into()))?;
            Ok(yd)
        }
        // MoE layers: adapters attach to attention only (v1); `LoraAdapter::new`/`load`
        // refuse MLP targets on them, so none can be present here
        FeedForward::Moe(moe) => {
            if [M::Gate, M::Up, M::Down].into_iter().any(|m| lora(m).is_some()) {
                return Err(Error::Unsupported(format!("LoRA on the experts of MoE layer {i}")));
            }
            moe.forward(h)
        }
    }
}

/// The decoder prefix of PEFT's module paths for `model`, from its architecture (never from the
/// weight file's names, [`crate::nn::Config::language_model_prefix`]): `model.language_model.`
/// for a `*ForConditionalGeneration` (Qwen3-VL, every published Qwen3.5 checkpoint, also as an
/// MLX conversion or GGUF file); `model.` for causal LMs (Llama, Qwen2, Qwen3, their MoE, a
/// text-only `Qwen3_5ForCausalLM`).
fn peft_prefix(model: &LlamaModel) -> String {
    if model.config.language_model_prefix { "model.language_model.".into() } else { "model.".into() }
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

/// Every base-model array (frozen weights and derived conv taps): training must not change them.
#[doc(hidden)]
pub fn base_arrays(model: &LlamaModel) -> Vec<Array> {
    let mut v = vec![];
    let lin = |l: &Linear, v: &mut Vec<Array>| match l {
        Linear::Dense { w, bias } => v.extend([w.clone()].into_iter().chain(bias.clone())),
        Linear::Quantized { wq, scales, biases, bias, .. } => v.extend([wq.clone(), scales.clone(), biases.clone()].into_iter().chain(bias.clone())),
        Linear::Gguf { w, bias } => {
            let (a, b) = w.planes();
            v.extend([a.clone(), b.clone()].into_iter().chain(bias.clone()))
        }
    };
    let proj = |p: &Projections, v: &mut Vec<Array>| match p {
        Projections::Fused { layer, .. } => lin(layer, v),
        Projections::Separate(ls) => ls.iter().for_each(|l| lin(l, v)),
    };
    lin(model.embed.linear(), &mut v);
    for b in &model.layers {
        let (p, o, extra) = match &b.mixer {
            Mixer::Attention(a) => (&a.qkv, &a.o, a.q_norm.iter().chain(&a.k_norm).map(|n| n.weight.clone()).collect()),
            Mixer::Linear(la) => (&la.proj, &la.out, [&la.conv_w, &la.dt_bias, &la.neg_a, &la.norm_w, &la.ones].into_iter().chain(&la.conv_taps).cloned().collect::<Vec<_>>()),
        };
        proj(p, &mut v);
        lin(o, &mut v);
        v.extend(extra);
        match &b.mlp {
            FeedForward::Dense(m) => {
                proj(&m.gate_up, &mut v);
                lin(&m.down, &mut v);
            }
            FeedForward::Moe(m) => {
                lin(&m.router, &mut v);
                for e in [&m.gate, &m.up, &m.down] {
                    v.extend(e.arrays());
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
