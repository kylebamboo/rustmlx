//! The adapted layer, the adapters of a model, and PEFT-layout save/load (docs/FP_CONTRACT.md
//! "LoRA").

mod install;
mod layer;

pub use layer::LoraLayer;
pub(crate) use install::SuspendedRef;
pub(crate) use layer::{adapt_all, adapt_gathered_all};
pub(super) use install::{attached_has_installed, is_installed};
pub(super) use layer::DropoutSlot;

use super::dora::{self, DoraBase, DoraState};
use super::ia3::Ia3Config;
use super::io::peft_prefix;
use super::saved::{self, SavedKind, SavedModule};
use super::{LoraConfig, Module};
use crate::nn::LlamaModel;
use crate::random::Key;
use crate::{Array, BinaryOp, Dtype, Error, Result};
use std::sync::atomic::{AtomicU64, Ordering};

/// Monotonic per-adapter identity (never reused across live or cloned adapters).
static NEXT_ADAPTER_ID: AtomicU64 = AtomicU64::new(1);

pub(super) fn next_adapter_id() -> u64 {
    NEXT_ADAPTER_ID.fetch_add(1, Ordering::Relaxed)
}

/// The adapters of a whole model: per block, one optional [`LoraLayer`] per [`Module`], plus
/// any full-rank `modules_to_save` master weights (docs/FP_CONTRACT_MODULES_TO_SAVE.md).
pub struct LoraAdapter {
    pub config: LoraConfig,
    pub(super) ia3_cfg: Option<Ia3Config>,
    pub(super) layers: Vec<[Option<LoraLayer>; Module::COUNT]>,
    pub(super) saved: Vec<SavedModule>,
    /// The model's decoder prefix (`model.`, or `model.language_model.` for Qwen3.5): the
    /// saved tensor names and full paths use it, as PEFT names that model's modules.
    pub(super) prefix: String,
    /// Unique per-adapter identity used to scope thread-local training dropout.
    pub(super) id: u64,
}

/// A clone is a new adapter (its own dropout scope) that is installed nowhere: its
/// `modules_to_save` weights must be installed with [`LoraAdapter::install_into`] before it runs
/// on, trains on, or sets parameters into a model, even the one the original is installed in.
/// Installing it over its source's trained weights keeps the source's recorded base weights.
impl Clone for LoraAdapter {
    fn clone(&self) -> Self {
        let id = next_adapter_id();
        let layers = self
            .layers
            .iter()
            .map(|slots| {
                slots.clone().map(|opt| {
                    opt.map(|mut l| {
                        if let Some(s) = &mut l.slot {
                            s.adapter_id = id;
                        }
                        l
                    })
                })
            })
            .collect();
        let saved = self.saved.iter().map(|s| SavedModule { installed: None, inherited: s.installed.clone().or_else(|| s.inherited.clone()), ..s.clone() }).collect();
        LoraAdapter { config: self.config.clone(), ia3_cfg: self.ia3_cfg.clone(), layers, saved, prefix: self.prefix.clone(), id }
    }
}

impl LoraAdapter {
    /// Whether this adapter is an IA³ (`peft_type = "IA3"`) adapter.
    pub fn is_ia3(&self) -> bool {
        self.ia3_cfg.is_some()
    }

    /// IA³ configuration if this adapter was created or loaded with `peft_type = "IA3"`.
    pub fn ia3_config(&self) -> Option<&Ia3Config> {
        self.ia3_cfg.as_ref()
    }

    /// Fresh adapters for `model` (docs/FP_CONTRACT.md "LoRA", initialisation): B = +0, A
    /// uniform in (-1/sqrt(in), 1/sqrt(in)) from `Key::new(seed).fold_in(layer).fold_in(m)`.
    /// The model's logits are unchanged until B moves. Evaluated on the model's device.
    pub fn new(model: &LlamaModel, config: LoraConfig) -> Result<LoraAdapter> {
        model.check_adapters_supported()?;
        if model.is_f32_residual() {
            return Err(Error::Unsupported("LoRA is not supported on --f32-residual models (inference-only; reload without --f32-residual)".into()));
        }
        let c = &model.config;
        super::config::refuse_gemma4_expert_targets(model, &config.target_modules)?;
        config.validate(c)?;
        let dev = model.device;
        let key = Key::new(config.seed);
        let id = next_adapter_id();
        let mut layers = vec![];
        for i in 0..c.num_layers {
            let li = u32::try_from(i).map_err(|_| Error::Unsupported("more than 2^32 layers".into()))?;
            let mut slots: [Option<LoraLayer>; Module::COUNT] = Default::default();
            for m in Module::ALL {
                if !config.targets_at(c, i, m) || !m.exists(c, i) {
                    continue;
                }
                let (r, alpha) = config.rank_alpha_at(c, i, m);
                let scale = LoraConfig::scale(r, alpha, config.use_rslora)?;
                let (fin, fout) = m.dims_at(c, i);
                let bound = (1.0 / (fin as f64).sqrt()) as f32;
                let s = |v: f32| Array::scalar(v, dev);
                let (a_shape, b_shape): (Vec<usize>, Vec<usize>) = if m.is_moe_expert(c, i) {
                    let e = c.moe.as_ref().map_or(0, |mc| mc.num_experts);
                    (vec![e, r, fin], vec![e, fout, r])
                } else {
                    (vec![r, fin], vec![fout, r])
                };
                let u = crate::random::uniform(key.fold_in(li).fold_in(m.index() as u32), &a_shape, dev)?;
                let a = u.try_binary(&s(2.0)?, BinaryOp::Mul)?.try_binary(&s(1.0)?, BinaryOp::Sub)?.try_binary(&s(bound)?, BinaryOp::Mul)?;
                let b = s(0.0)?.try_broadcast_to(&b_shape)?.try_contiguous()?;
                let slot = Some(DropoutSlot { adapter_id: id, layer: li, module: m.index() as u32 });
                slots[m.index()] = Some(LoraLayer::build(a, b, scale, slot, None, None));
            }
            layers.push(slots);
        }
        let saved_kinds = saved::resolve(&config.modules_to_save, model)?;
        if !saved_kinds.is_empty() && attached_has_installed(model) {
            return Err(Error::InvalidArgument(
                "model.adapter has installed modules_to_save weights, which would be captured as the new adapter's base weights: detach it first with LoraAdapter::detach_from".into(),
            ));
        }
        let mut saved = Vec::with_capacity(saved_kinds.len());
        for kind in saved_kinds {
            let w = kind.model_weight(model)?;
            let master = w.try_astype(Dtype::F32)?.try_contiguous()?;
            saved.push(SavedModule { kind, master, target_dtype: w.dtype(), original: w.clone(), installed: Some(w.clone()), inherited: None });
        }
        let all_eval: Vec<&Array> = layers.iter().flatten().flatten().flat_map(|l| [&l.a, &l.b]).chain(saved.iter().map(|s| &s.master)).collect();
        crate::eval(&all_eval)?;
        if config.use_dora {
            for (i, slots) in layers.iter_mut().enumerate() {
                for m in Module::ALL {
                    if let Some(l) = &mut slots[m.index()] {
                        let (base, bias) = DoraBase::extract(model, i, m)?;
                        let (raw_m, norm) = dora::compute_dora_raw_and_denom(&base, &l.a, &l.b, l.scale)?;
                        l.dora = Some(DoraState { m: raw_m, norm, base, bias });
                    }
                }
            }
        }
        Ok(LoraAdapter { config, ia3_cfg: None, layers, saved, prefix: peft_prefix(model), id })
    }

    /// The adapter of `module` in block `layer`, if any.
    pub fn get(&self, layer: usize, module: Module) -> Option<&LoraLayer> {
        self.layers.get(layer).and_then(|l| l[module.index()].as_ref())
    }

    /// Blocks covered.
    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    /// Whether this adapter includes any packed 3-D MoE expert LoRA layers
    /// (`mlp.switch_mlp.{gate,up,down}_proj`; rustmlx-only layout, not loadable by HF PEFT).
    pub fn has_moe_experts(&self) -> bool {
        self.layers.iter().flatten().flatten().any(|l| l.num_experts().is_some())
    }

    /// Saved full-rank module kinds (`modules_to_save`), in fixed parameter order.
    pub fn saved_kinds(&self) -> Vec<SavedKind> {
        self.saved.iter().map(|s| s.kind).collect()
    }

    /// Number of LoRA/DoRA/IA³ parameter tensors preceding any `modules_to_save` master weights
    /// in [`LoraAdapter::params`].
    pub(crate) fn lora_param_count(&self) -> usize {
        self.layers
            .iter()
            .flatten()
            .flatten()
            .map(|l| if l.ia3.is_some() { 1 } else if l.dora.is_some() { 3 } else { 2 })
            .sum()
    }

    /// Every trainable array in the fixed order: per adapted `(layer, Module::index)`, `ia3_l`
    /// (for IA³) or `A`, `B` (and DoRA `m` when `use_dora`), then `modules_to_save` f32 masters.
    pub fn params(&self) -> Vec<Array> {
        let mut out = Vec::with_capacity(self.lora_param_count() + self.saved.len());
        for l in self.layers.iter().flatten().flatten() {
            if let Some(ia3_st) = &l.ia3 {
                out.push(ia3_st.l.clone());
            } else {
                out.push(l.a.clone());
                out.push(l.b.clone());
                if let Some(d) = &l.dora {
                    out.push(d.m.clone());
                }
            }
        }
        out.extend(self.saved.iter().map(|s| s.master.clone()));
        out
    }

    /// All resident arrays owned by this adapter (trainable parameters, detached DoRA norms,
    /// `modules_to_save` original/installed/inherited backups, and cached `-B` copies).
    pub(crate) fn resident_arrays(&self) -> Vec<Array> {
        let mut out = self.params();
        for l in self.layers.iter().flatten().flatten() {
            if let Some(d) = &l.dora {
                out.push(d.norm.clone());
            }
            if let Some(nb) = l.cached_neg_b() {
                out.push(nb);
            }
        }
        for s in &self.saved {
            out.push(s.original.clone());
            if let Some(inst) = &s.installed {
                out.push(inst.clone());
            }
            if let Some(inh) = &s.inherited {
                out.push(inh.clone());
            }
        }
        out
    }

    /// `(installed.ptr_id(), original)` pairs for installed `modules_to_save` entries so
    /// [`LlamaModel::base_weight_bytes`] measures the base model's original tensors rather than
    /// adapter-allocated replacements.
    pub(crate) fn saved_installed_originals(&self) -> Vec<(usize, Array)> {
        self.saved
            .iter()
            .filter_map(|s| s.installed.as_ref().map(|inst| (inst.ptr_id() as usize, s.original.clone())))
            .collect()
    }

    /// Per-parameter LoRA+ learning-rate multipliers matching [`LoraAdapter::params`] order
    /// (`docs/FP_CONTRACT_DORA.md` §1): `loraplus_lr_ratio` on every `lora_B`, `1.0` on `lora_A`,
    /// DoRA `lora_magnitude_vector` (`m`) and `modules_to_save` masters. An IA³ adapter has no
    /// `lora_B`, so a ratio other than `1.0` is refused rather than ignored.
    pub fn param_lr_mults(&self, loraplus_lr_ratio: f32) -> Result<Vec<f32>> {
        if !(loraplus_lr_ratio.is_normal() && loraplus_lr_ratio > 0.0) {
            return Err(Error::InvalidArgument(format!(
                "loraplus_lr_ratio {loraplus_lr_ratio} must be a positive normal f32"
            )));
        }
        if self.is_ia3() && loraplus_lr_ratio != 1.0 {
            return Err(Error::InvalidArgument(format!(
                "LoRA+ (loraplus_lr_ratio {loraplus_lr_ratio}) needs lora_B matrices: it does not apply to an IA3 adapter"
            )));
        }
        let mut mults = Vec::with_capacity(self.lora_param_count() + self.saved.len());
        for l in self.layers.iter().flatten().flatten() {
            if l.ia3.is_some() {
                mults.push(1.0);
            } else {
                mults.push(1.0);
                mults.push(loraplus_lr_ratio);
                if l.dora.is_some() {
                    mults.push(1.0);
                }
            }
        }
        mults.resize(mults.len() + self.saved.len(), 1.0);
        Ok(mults)
    }

    /// The corresponding `model` weight arrays for `modules_to_save` (in their storage dtype,
    /// same order as the tail of [`LoraAdapter::params`]), used as differentiation leaves.
    pub(crate) fn saved_model_weights(&self, model: &LlamaModel) -> Result<Vec<Array>> {
        self.saved.iter().map(|s| Ok(s.kind.model_weight(model)?.clone())).collect()
    }

    /// Target storage dtypes of each saved module (same order as [`LoraAdapter::saved_kinds`]).
    pub(crate) fn saved_dtypes(&self) -> Vec<Dtype> {
        self.saved.iter().map(|s| s.target_dtype).collect()
    }

    /// Replace the LoRA parameters (same order, shapes, f32 and device as [`LoraAdapter::params`]).
    /// Refuses adapters with `modules_to_save`: use [`LoraAdapter::set_params_into`] so the model's
    /// weights stay in sync with the f32 master weights.
    pub fn set_params(&mut self, params: Vec<Array>) -> Result<()> {
        if !self.saved.is_empty() {
            return Err(Error::InvalidArgument("adapter has modules_to_save: use set_params_into(params, &mut model) so model weights stay in sync".into()));
        }
        self.set_lora_slice(params)
    }

    /// Replace all trainable parameters (LoRA A/B + `modules_to_save` f32 master weights) and
    /// install `R_dt(master)` into `model` (all evaluated together). The adapter must already be
    /// installed in `model` ([`Self::check_model`]; typically taken out of `model.adapter` for the
    /// call and put back). Validates adapter and model compatibility before evaluating or mutating
    /// `model`.
    pub fn set_params_into(&mut self, params: Vec<Array>, model: &mut LlamaModel) -> Result<()> {
        self.check_model(model)?;
        let old = self.params();
        if params.len() != old.len() || params.iter().zip(&old).any(|(p, o)| p.shape() != o.shape() || p.dtype() != Dtype::F32 || p.device() != o.device()) {
            return Err(Error::InvalidArgument("LoRA parameters do not match the adapter".into()));
        }
        for s in &self.saved {
            let cur = s.kind.model_weight(model)?;
            if cur.shape() != s.master.shape() || cur.dtype() != s.target_dtype || cur.device() != model.device {
                return Err(Error::InvalidArgument(format!("saved module {} does not fit model", s.kind.path())));
            }
        }
        let n_lora = self.lora_param_count();
        let mut rest = params;
        let saved_masters = rest.split_off(n_lora);
        let cast_ws: Vec<Array> = saved_masters
            .iter()
            .zip(&self.saved)
            .map(|(m, s)| if s.target_dtype == Dtype::F32 { Ok(m.clone()) } else { m.try_astype(s.target_dtype)?.try_contiguous() })
            .collect::<Result<_>>()?;
        let refs: Vec<&Array> = rest.iter().chain(&saved_masters).chain(&cast_ws).collect();
        crate::eval(&refs)?;
        self.apply_updated_params(rest, saved_masters, cast_ws, model)
    }

    /// Atomically install already-evaluated updated LoRA params, f32 master weights, and cast
    /// model weights into `self` and `model`. Validates everything before mutating either.
    pub(crate) fn apply_updated_params(&mut self, lora_params: Vec<Array>, saved_masters: Vec<Array>, model_ws: Vec<Array>, model: &mut LlamaModel) -> Result<()> {
        self.check_lora_layers(model)?;
        if saved_masters.len() != self.saved.len() || model_ws.len() != self.saved.len() {
            return Err(Error::InvalidArgument("saved module parameter count mismatch".into()));
        }
        for ((s, m), w) in self.saved.iter().zip(&saved_masters).zip(&model_ws) {
            let cur = s.kind.model_weight(model)?;
            if cur.shape() != s.master.shape() || cur.dtype() != s.target_dtype || cur.device() != model.device {
                return Err(Error::InvalidArgument(format!("saved module {} does not fit model", s.kind.path())));
            }
            if m.shape() != s.master.shape() || m.dtype() != Dtype::F32 || m.device() != s.master.device() {
                return Err(Error::InvalidArgument(format!("saved module {} master does not match", s.kind.path())));
            }
            if w.shape() != cur.shape() || w.dtype() != s.target_dtype || w.device() != model.device {
                return Err(Error::InvalidArgument(format!("saved module {} weight does not match model", s.kind.path())));
            }
        }
        self.set_lora_slice(lora_params)?;
        for ((s, m), w) in self.saved.iter_mut().zip(saved_masters).zip(model_ws) {
            let handle = w.clone();
            s.kind.set_model_weight(model, w)?;
            s.master = m;
            s.installed = Some(handle);
        }
        Ok(())
    }

    fn set_lora_slice(&mut self, params: Vec<Array>) -> Result<()> {
        let mut old = Vec::with_capacity(self.lora_param_count());
        for l in self.layers.iter().flatten().flatten() {
            if let Some(ia3_st) = &l.ia3 {
                old.push(ia3_st.l.clone());
            } else {
                old.push(l.a.clone());
                old.push(l.b.clone());
                if let Some(d) = &l.dora {
                    old.push(d.m.clone());
                }
            }
        }
        if params.len() != old.len() || params.iter().zip(&old).any(|(p, o)| p.shape() != o.shape() || p.dtype() != Dtype::F32 || p.device() != o.device()) {
            return Err(Error::InvalidArgument("LoRA parameters do not match the adapter".into()));
        }
        enum StagedUpdate {
            Ia3(Array),
            Lora { a: Array, b: Array, dora: Option<(Array, Array)> },
        }
        let mut it = params.into_iter();
        let mut staged: Vec<StagedUpdate> = Vec::new();
        for l in self.layers.iter().flatten().flatten() {
            if l.ia3.is_some() {
                let lv = it.next().ok_or_else(|| Error::Internal("missing IA3 parameter".into()))?;
                staged.push(StagedUpdate::Ia3(lv));
            } else {
                let a = it.next().ok_or_else(|| Error::Internal("missing LoRA A parameter".into()))?;
                let b = it.next().ok_or_else(|| Error::Internal("missing LoRA B parameter".into()))?;
                let dora_up = match &l.dora {
                    Some(d) => {
                        let m = it.next().ok_or_else(|| Error::Internal("missing DoRA magnitude parameter".into()))?;
                        let norm = dora::compute_dora_norm(&d.base, &a, &b, l.scale)?;
                        Some((m, norm))
                    }
                    None => None,
                };
                staged.push(StagedUpdate::Lora { a, b, dora: dora_up });
            }
        }
        for (l, upd) in self.layers.iter_mut().flatten().flatten().zip(staged) {
            match upd {
                StagedUpdate::Ia3(lv) => {
                    if let Some(ia3_st) = &mut l.ia3 {
                        ia3_st.l = lv;
                    }
                }
                StagedUpdate::Lora { a, b, dora: dora_up } => {
                    l.a = a;
                    l.b = b;
                    if let (Some(d), Some((m, norm))) = (&mut l.dora, dora_up) {
                        d.m = m;
                        d.norm = norm;
                    }
                }
            }
        }
        Ok(())
    }
}
