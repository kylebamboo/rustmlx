//! The adapted layer, the adapters of a model, and PEFT-layout save/load (docs/FP_CONTRACT.md
//! "LoRA").

use super::dora::{self, DoraBase, DoraState};
use super::ia3::{self, Ia3Config, Ia3State};
use super::io::peft_prefix;
use super::saved::{self, SavedKind, SavedModule};
use super::{LoraConfig, Module};
use crate::nn::LlamaModel;
use crate::random::Key;
use crate::{Array, BinaryOp, CompareOp, Dtype, Error, Result};
use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering};

type ReboundDora = (usize, Module, DoraBase, Option<Array>, Array);
pub(crate) type SuspendedRef = (LoraAdapter, Vec<(usize, Array)>);

/// Domain-separation mask for dropout RNG seed (distinct from A initialisation).
const DROPOUT_SEED_MASK: u64 = 0x4452_4F50_4F55_5400;

/// Monotonic per-adapter identity (never reused across live or cloned adapters).
static NEXT_ADAPTER_ID: AtomicU64 = AtomicU64::new(1);

pub(super) fn next_adapter_id() -> u64 {
    NEXT_ADAPTER_ID.fetch_add(1, Ordering::Relaxed)
}

/// Thread-local active training-time dropout context, computed live from `LoraAdapter.config`
/// when [`LoraAdapter::dropout_guard`] activates.
#[derive(Copy, Clone)]
struct ActiveDropout {
    adapter_id: u64,
    step: u32,
    micro_batch: u32,
    params: Option<(f32, f32)>,
    seed: u64,
}

thread_local! {
    /// Active training-time dropout on the current thread. Scoped via [`DropoutGuard`], so
    /// concurrent inference on `&LlamaModel` on other threads never observes active dropout,
    /// `(u32::MAX, u32::MAX)` has no sentinel collision, and changes to `adapter.config.dropout`
    /// or `adapter.config.seed` take effect immediately on the next training call.
    static ACTIVE_DROPOUT: Cell<Option<ActiveDropout>> = const { Cell::new(None) };
}

#[derive(Copy, Clone)]
pub(super) struct DropoutSlot {
    pub(super) adapter_id: u64,
    pub(super) layer: u32,
    pub(super) module: u32,
}

/// RAII guard activating deterministic LoRA dropout for one `(adapter_id, step, micro_batch)`
/// on the current thread and restoring the previous state on drop
/// (docs/FP_CONTRACT_LORA_DROPOUT.md).
pub(crate) struct DropoutGuard {
    prev: Option<ActiveDropout>,
}

impl Drop for DropoutGuard {
    fn drop(&mut self) {
        ACTIVE_DROPOUT.with(|c| c.set(self.prev));
    }
}

/// One adapter: `A` `[r, in]` and `B` `[out, r]` (or `[E, r, in]` and `[E, out, r]` for packed
/// MoE experts), f32, optional DoRA magnitude/norm state, and its scale.
#[derive(Clone)]
pub struct LoraLayer {
    pub a: Array,
    pub b: Array,
    pub scale: f32,
    pub(super) slot: Option<DropoutSlot>,
    pub(super) dora: Option<DoraState>,
    pub(super) ia3: Option<Ia3State>,
}

impl LoraLayer {
    /// Construct a standalone adapted layer without dropout or DoRA.
    pub fn new(a: Array, b: Array, scale: f32) -> LoraLayer {
        LoraLayer { a, b, scale, slot: None, dora: None, ia3: None }
    }

    /// Trainable DoRA `lora_magnitude_vector` (`F32 [out]` or `F32 [E, out]`), if `use_dora`.
    pub fn magnitude(&self) -> Option<&Array> {
        self.dora.as_ref().map(|d| &d.m)
    }

    /// Detached DoRA row L2 norm `||W + scale * (B @ A)||_2` (`F32 [out]` or `F32 [E, out]`), if `use_dora`.
    pub fn dora_norm(&self) -> Option<&Array> {
        self.dora.as_ref().map(|d| &d.norm)
    }

    /// Trainable IA³ scaling vector `ia3_l` (`F32`), if this is an IA³ layer.
    pub fn ia3_vector(&self) -> Option<&Array> {
        self.ia3.as_ref().map(|s| &s.l)
    }

    /// Whether this layer is a pre-projection input-scaled IA³ `feedforward_modules` layer.
    pub fn is_ia3_feedforward(&self) -> bool {
        self.ia3.as_ref().is_some_and(|s| s.is_feedforward)
    }

    fn dropout_input<'a>(&self, x32: &'a Array, slot_buf: &'a mut Option<Array>) -> Result<&'a Array> {
        let Some(slot) = self.slot else {
            return Ok(x32);
        };
        let Some(act) = ACTIVE_DROPOUT.with(Cell::get) else {
            return Ok(x32);
        };
        if act.adapter_id != slot.adapter_id {
            return Ok(x32);
        }
        let Some((p, inv_keep)) = act.params else {
            return Ok(x32);
        };
        let key = Key::new(act.seed ^ DROPOUT_SEED_MASK)
            .fold_in(slot.layer)
            .fold_in(slot.module)
            .fold_in(act.step)
            .fold_in(act.micro_batch);
        let dev = x32.device();
        let u = crate::random::uniform(key, x32.shape(), dev)?;
        let keep = u.try_compare(&Array::scalar(p, dev)?, CompareOp::Ge)?;
        let scaled = x32.try_binary(&Array::scalar(inv_keep, dev)?, BinaryOp::Mul)?;
        *slot_buf = Some(Array::try_where(&keep, &scaled, &Array::scalar(0.0, dev)?)?);
        slot_buf.as_ref().ok_or_else(|| Error::Internal("dropout slot empty".into()))
    }

    /// The adapted output `R_dt(f32(base) - ((x_in @ A^T) @ neg(B)^T) * s)` for the layer's
    /// input `x32` (already f32) and its base output `base` (docs/FP_CONTRACT.md "LoRA",
    /// docs/FP_CONTRACT_LORA_DROPOUT.md). During training with active dropout, `x_in` is
    /// `where(u >= p, x32 * inv_keep, +0.0)`; otherwise `x_in = x32`.
    pub fn apply(&self, x32: &Array, base: &Array) -> Result<Array> {
        if let Some(ia3_st) = &self.ia3 {
            return ia3::apply_ia3_2d(ia3_st, base);
        }
        let mut x_drop = None;
        let x_in = self.dropout_input(x32, &mut x_drop)?;
        if let Some(dora) = &self.dora {
            return dora::apply_dora_2d(x_in, &self.a, &self.b, self.scale, dora, base);
        }
        let h = x_in.try_matmul(&self.a.t())?;
        let u = h.try_matmul(&self.b.try_neg()?.t())?;
        let d = u.try_binary(&Array::scalar(self.scale, u.device())?, BinaryOp::Mul)?;
        base.try_astype(Dtype::F32)?.try_binary(&d, BinaryOp::Sub)?.try_astype(base.dtype())
    }

    /// Packed MoE expert adaptation `R_dt(f32(base) - (gather_matmul(gather_matmul(x_in, idx, A),
    /// idx, neg(B))) * s)` for routed input `x32` `[T, top_k, in]` (f32), expert indices `idx`
    /// `U32 [T, top_k]`, and base output `base` `[T, top_k, out]` (docs/FP_CONTRACT_MOE_LORA.md).
    pub fn apply_gathered(&self, x32: &Array, idx: &Array, base: &Array) -> Result<Array> {
        if let Some(ia3_st) = &self.ia3 {
            return ia3::apply_ia3_gathered(ia3_st, idx, base);
        }
        let mut x_drop = None;
        let x_in = self.dropout_input(x32, &mut x_drop)?;
        if let Some(dora) = &self.dora {
            return dora::apply_dora_gathered(x_in, idx, &self.a, &self.b, self.scale, dora, base);
        }
        let h = x_in.try_gather_matmul(idx, &self.a)?;
        let u = h.try_gather_matmul(idx, &self.b.try_neg()?)?;
        let d = u.try_binary(&Array::scalar(self.scale, u.device())?, BinaryOp::Mul)?;
        base.try_astype(Dtype::F32)?.try_binary(&d, BinaryOp::Sub)?.try_astype(base.dtype())
    }

    /// Rank (`A.shape()[0]` for dense `[r, in]`, `A.shape()[1]` for packed experts `[E, r, in]`; `1` for IA³).
    pub fn rank(&self) -> usize {
        if self.ia3.is_some() { 1 } else if self.a.ndim() == 3 { self.a.shape()[1] } else { self.a.shape()[0] }
    }

    /// Expert count `E` for packed MoE expert adapters (`[E, r, in]` or `[E, ..]` IA³), or `None` for dense adapters.
    pub fn num_experts(&self) -> Option<usize> {
        if let Some(ia3_st) = &self.ia3 {
            if ia3_st.l.ndim() == 3 { Some(ia3_st.l.shape()[0]) } else { None }
        } else if self.a.ndim() == 3 {
            Some(self.a.shape()[0])
        } else {
            None
        }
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

/// Apply packed-expert adapters `ls[j]` (if any) to gathered expert base outputs `base[j]` for
/// routed input `x` `[T, top_k, in]` and indices `idx` `U32 [T, top_k]` (`f32(x)` computed once).
pub(crate) fn adapt_gathered_all(base: Vec<Array>, x: &Array, idx: &Array, ls: &[Option<&LoraLayer>]) -> Result<Vec<Array>> {
    if ls.iter().all(Option::is_none) {
        return Ok(base);
    }
    if base.len() != ls.len() {
        return Err(Error::Internal(format!("{} expert projections but {} adapter slots", base.len(), ls.len())));
    }
    let x32 = x.try_astype(Dtype::F32)?;
    base.into_iter()
        .zip(ls)
        .map(|(b, l)| match l {
            Some(l) => l.apply_gathered(&x32, idx, &b),
            None => Ok(b),
        })
        .collect()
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
        if model.is_f32_residual() {
            return Err(Error::Unsupported("LoRA is not supported on --f32-residual models (inference-only; reload without --f32-residual)".into()));
        }
        let c = &model.config;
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
                slots[m.index()] = Some(LoraLayer { a, b, scale, slot, dora: None, ia3: None });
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

    /// Activate training-time dropout for `(step, micro_batch)` on this thread until the returned
    /// guard drops, reading `self.config.dropout` and `self.config.seed` live.
    pub(crate) fn dropout_guard(&self, step: u32, micro_batch: u32) -> Result<DropoutGuard> {
        let params = self.config.dropout_params()?;
        let act = ActiveDropout { adapter_id: self.id, step, micro_batch, params, seed: self.config.seed };
        let prev = ACTIVE_DROPOUT.with(|c| c.replace(Some(act)));
        Ok(DropoutGuard { prev })
    }

    /// Run `f` with this adapter's training-time dropout active for `(step, micro_batch)` on this
    /// thread (test helper for verifying active-dropout layer invariants).
    #[doc(hidden)]
    pub fn with_active_dropout<T>(&self, step: u32, micro_batch: u32, f: impl FnOnce() -> Result<T>) -> Result<T> {
        let _guard = self.dropout_guard(step, micro_batch)?;
        f()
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

    /// Per-parameter LoRA+ learning-rate multipliers matching [`LoraAdapter::params`] order
    /// (`docs/FP_CONTRACT_DORA.md` §1): `loraplus_lr_ratio` on every `lora_B`, `1.0` on `lora_A`,
    /// DoRA `lora_magnitude_vector` (`m`), IA³ `ia3_l`, and `modules_to_save` masters.
    pub fn param_lr_mults(&self, loraplus_lr_ratio: f32) -> Result<Vec<f32>> {
        if !(loraplus_lr_ratio.is_normal() && loraplus_lr_ratio > 0.0) {
            return Err(Error::InvalidArgument(format!(
                "loraplus_lr_ratio {loraplus_lr_ratio} must be a positive normal f32"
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

    /// Install this adapter's `modules_to_save` weights (`R_dt(master)`) into `model` and attach it
    /// as `model.adapter`, first detaching any attached adapter (restoring its base weights, as
    /// [`LoraAdapter::detach_from`]). The current weights are captured as originals, except that a
    /// slot already installed in `model` keeps its recorded original (the model holds this
    /// adapter's trained weight there). An installed adapter is always the attached one: take
    /// `model.adapter` out only transiently (as around [`Self::set_params_into`]) and detach it
    /// with [`LoraAdapter::detach_from`]. Every check and evaluation runs before `model` changes;
    /// on error `model` and `model.adapter` are unchanged and `self` is dropped (clone it first to
    /// keep it).
    pub fn install_into(mut self, model: &mut LlamaModel) -> Result<()> {
        let (ws, rebound_dora) = self.prepare_install(model)?;
        let prev = Self::detach_from(model)?;
        if let Err(e) = self.commit_install(model, ws, rebound_dora) {
            if let Some(old) = prev
                && let Err(e2) = old.install_into(model)
            {
                return Err(Error::Internal(format!("{e}; reinstalling the previous adapter also failed: {e2}")));
            }
            return Err(e);
        }
        model.adapter = Some(self);
        Ok(())
    }

    /// Validate this adapter against `model`, evaluate `R_dt(master)` weights, and rebind any DoRA
    /// base handles + norms to `model` before mutating anything.
    fn prepare_install(&self, model: &LlamaModel) -> Result<(Vec<Array>, Vec<ReboundDora>)> {
        self.check_lora_layers(model)?;
        let mut ws = Vec::with_capacity(self.saved.len());
        for s in &self.saved {
            let cur = s.kind.model_weight(model)?;
            if cur.shape() != s.master.shape() || cur.dtype() != s.target_dtype || cur.device() != model.device || s.master.device() != model.device {
                return Err(Error::InvalidArgument(format!("saved module {} does not fit model", s.kind.path())));
            }
            ws.push(if s.target_dtype == Dtype::F32 { s.master.clone() } else { s.master.try_astype(s.target_dtype)?.try_contiguous()? });
        }
        let refs: Vec<&Array> = ws.iter().collect();
        crate::eval(&refs)?;
        let mut rebound = Vec::new();
        for (i, slots) in self.layers.iter().enumerate() {
            for m in Module::ALL {
                if let Some(l) = &slots[m.index()]
                    && let Some(d) = &l.dora
                {
                    let (base, bias) = DoraBase::extract(model, i, m)?;
                    let norm = dora::compute_dora_norm(&base, &l.a, &l.b, l.scale)?;
                    if d.m.shape() != norm.shape() || d.m.device() != model.device {
                        return Err(Error::InvalidArgument(format!(
                            "{}: DoRA magnitude {:?} does not fit {:?}",
                            m.path_at(&model.config, i),
                            d.m.shape(),
                            norm.shape()
                        )));
                    }
                    rebound.push((i, m, base, bias, norm));
                }
            }
        }
        Ok((ws, rebound))
    }

    /// Place weights from [`Self::prepare_install`] into `model`, recording originals and rebound
    /// DoRA base handles.
    fn commit_install(
        &mut self,
        model: &mut LlamaModel,
        ws: Vec<Array>,
        rebound_dora: Vec<ReboundDora>,
    ) -> Result<()> {
        if ws.len() != self.saved.len() {
            return Err(Error::Internal("saved module weight count mismatch".into()));
        }
        let mut origs = Vec::with_capacity(self.saved.len());
        for s in &self.saved {
            // keep the recorded base when the model holds this adapter's (or, for a clone, its
            // source's) trained weight
            let cur = s.kind.model_weight(model)?;
            let ours = is_installed(s, model) || s.inherited.as_ref().is_some_and(|h| h.ptr_id() == cur.ptr_id());
            origs.push(if ours { s.original.clone() } else { cur.clone() });
        }
        for ((s, orig), w) in self.saved.iter_mut().zip(origs).zip(ws) {
            let handle = w.clone();
            s.kind.set_model_weight(model, w)?;
            s.original = orig;
            s.installed = Some(handle);
        }
        for (i, m, base, bias, norm) in rebound_dora {
            if let Some(l) = &mut self.layers[i][m.index()]
                && let Some(d) = &mut l.dora
            {
                d.base = base;
                d.bias = bias;
                d.norm = norm;
            }
        }
        Ok(())
    }

    /// Restore the base model's original weights for every `modules_to_save` slot installed in
    /// `model` (undoing in-place installation) and mark those slots uninstalled. Slots whose
    /// installed weight is not in `model` (never installed there, or replaced since) are left
    /// untouched, so a stale adapter can always be detached. Validates before mutating `model`.
    pub fn restore_into(&mut self, model: &mut LlamaModel) -> Result<()> {
        let mut todo = Vec::with_capacity(self.saved.len());
        for (k, s) in self.saved.iter().enumerate() {
            if !is_installed(s, model) {
                continue;
            }
            let w = s.kind.model_weight(model)?;
            if s.original.shape() != w.shape() || s.original.dtype() != w.dtype() || s.original.device() != model.device {
                return Err(Error::InvalidArgument(format!("saved module {}: original weight does not fit model", s.kind.path())));
            }
            todo.push(k);
        }
        for k in todo {
            if let Some(s) = self.saved.get_mut(k) {
                s.kind.set_model_weight(model, s.original.clone())?;
                s.installed = None;
            }
        }
        Ok(())
    }

    /// Detach `model.adapter` and restore any `modules_to_save` weights back to the base model's
    /// original arrays (docs/FP_CONTRACT_MODULES_TO_SAVE.md). On error `model.adapter` stays
    /// attached unchanged.
    pub fn detach_from(model: &mut LlamaModel) -> Result<Option<LoraAdapter>> {
        let Some(mut ad) = model.adapter.take() else {
            return Ok(None);
        };
        if let Err(e) = ad.restore_into(model) {
            model.adapter = Some(ad);
            return Err(e);
        }
        Ok(Some(ad))
    }

    /// Temporarily suspend `model.adapter` and swap any installed `modules_to_save` weights back to
    /// their recorded `original` base weights for a zero-extra-RAM reference forward pass
    /// (`docs/FP_CONTRACT_DPO.md` §1). Pair with [`Self::resume_from_ref`].
    pub(crate) fn suspend_for_ref(model: &mut LlamaModel) -> Result<Option<SuspendedRef>> {
        let Some(ad) = model.adapter.take() else {
            return Ok(None);
        };
        let mut swapped = Vec::new();
        for (k, s) in ad.saved.iter().enumerate() {
            if is_installed(s, model) {
                let cur = match s.kind.model_weight(model) {
                    Ok(w) => w.clone(),
                    Err(e) => {
                        Self::resume_from_ref(model, Some((ad, swapped)));
                        return Err(e);
                    }
                };
                if let Err(e) = s.kind.set_model_weight(model, s.original.clone()) {
                    Self::resume_from_ref(model, Some((ad, swapped)));
                    return Err(e);
                }
                swapped.push((k, cur));
            }
        }
        Ok(Some((ad, swapped)))
    }

    /// Restore a suspended adapter and its installed `modules_to_save` weights after a reference pass.
    pub(crate) fn resume_from_ref(model: &mut LlamaModel, state: Option<SuspendedRef>) {
        if let Some((ad, swapped)) = state {
            for (k, prev) in swapped.into_iter().rev() {
                let _ = ad.saved[k].kind.set_model_weight(model, prev);
            }
            model.adapter = Some(ad);
        }
    }

    pub(super) fn check_lora_layers(&self, model: &LlamaModel) -> Result<()> {
        if model.is_f32_residual() {
            return Err(Error::Unsupported("LoRA adapters are not supported with --f32-residual".into()));
        }
        if self.layers.len() != model.config.num_layers {
            return Err(Error::InvalidArgument(format!("adapter has {} layers, model {}", self.layers.len(), model.config.num_layers)));
        }
        for (i, l) in self.layers.iter().enumerate() {
            for m in Module::ALL {
                if let Some(x) = &l[m.index()] {
                    if !m.exists(&model.config, i) {
                        return Err(Error::InvalidArgument(format!("{}: the adapter has this module, but layer {i} of the model does not (another layer layout)", m.path(i))));
                    }
                    if let Some(ia3_st) = &x.ia3 {
                        let want = ia3::want_ia3_shape(&model.config, i, m, ia3_st.is_feedforward);
                        if ia3_st.l.shape() != want.as_slice() || ia3_st.l.device() != model.device {
                            return Err(Error::InvalidArgument(format!(
                                "{}: IA3 vector {:?} does not fit {want:?} on {:?}",
                                m.path_at(&model.config, i),
                                ia3_st.l.shape(),
                                model.device
                            )));
                        }
                        continue;
                    }
                    let (fin, fout) = m.dims_at(&model.config, i);
                    let r = x.rank();
                    let (want_a, want_b): (Vec<usize>, Vec<usize>) = if m.is_moe_expert(&model.config, i) {
                        let e = model.config.moe.as_ref().map_or(0, |mc| mc.num_experts);
                        (vec![e, r, fin], vec![e, fout, r])
                    } else {
                        (vec![r, fin], vec![fout, r])
                    };
                    if x.a.shape() != want_a.as_slice() || x.b.shape() != want_b.as_slice() || x.a.device() != model.device || x.b.device() != model.device {
                        return Err(Error::InvalidArgument(format!(
                            "{}: adapter A {:?}, B {:?} do not fit A {want_a:?}, B {want_b:?} on {:?}",
                            m.path_at(&model.config, i),
                            x.a.shape(),
                            x.b.shape(),
                            model.device
                        )));
                    }
                    if let Some(d) = &x.dora {
                        let want_m: Vec<usize> = if m.is_moe_expert(&model.config, i) {
                            let e = model.config.moe.as_ref().map_or(0, |mc| mc.num_experts);
                            vec![e, fout]
                        } else {
                            vec![fout]
                        };
                        if d.m.shape() != want_m.as_slice() || d.norm.shape() != want_m.as_slice() || d.m.device() != model.device {
                            return Err(Error::InvalidArgument(format!(
                                "{}: DoRA magnitude {:?} does not fit {want_m:?} on {:?}",
                                m.path_at(&model.config, i),
                                d.m.shape(),
                                model.device
                            )));
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// `Err` unless this adapter fits `model` (blocks, shapes, device, and installed
    /// `modules_to_save` weights).
    pub fn check_model(&self, model: &LlamaModel) -> Result<()> {
        self.check_lora_layers(model)?;
        for s in &self.saved {
            let w = s.kind.model_weight(model)?;
            if w.shape() != s.master.shape() || w.dtype() != s.target_dtype || w.device() != model.device {
                return Err(Error::InvalidArgument(format!("saved module {} does not fit model", s.kind.path())));
            }
            if !s.installed.as_ref().is_some_and(|ins| w.ptr_id() == ins.ptr_id()) {
                return Err(Error::InvalidArgument(format!(
                    "saved module {} is not installed in this model: use LoraAdapter::load_into or install_into",
                    s.kind.path()
                )));
            }
        }
        Ok(())
    }
}

/// Whether saved module `s` is installed in `model` (the model holds its installed weight).
pub(super) fn is_installed(s: &SavedModule, model: &LlamaModel) -> bool {
    s.installed.as_ref().zip(s.kind.model_weight(model).ok()).is_some_and(|(ins, w)| ins.ptr_id() == w.ptr_id())
}

/// Whether `model.adapter` has any `modules_to_save` weight installed in `model`.
pub(super) fn attached_has_installed(model: &LlamaModel) -> bool {
    model.adapter.as_ref().is_some_and(|a| a.saved.iter().any(|s| is_installed(s, model)))
}
