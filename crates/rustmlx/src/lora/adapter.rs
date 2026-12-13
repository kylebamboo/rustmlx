//! The adapted layer, the adapters of a model, and PEFT-layout save/load (docs/FP_CONTRACT.md
//! "LoRA").

use super::saved::{self, SavedKind, SavedModule};
use super::{CONFIG_FILE, LoraConfig, Module, PEFT_PREFIX, WEIGHTS_FILE};
use crate::json;
use crate::nn::{FeedForward, Linear, LlamaModel, Mixer, Projections};
use crate::random::Key;
use crate::safetensors::SafeTensors;
use crate::{Array, BinaryOp, CompareOp, Dtype, Error, Result};
use std::cell::Cell;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

/// Domain-separation mask for dropout RNG seed (distinct from A initialisation).
const DROPOUT_SEED_MASK: u64 = 0x4452_4F50_4F55_5400;

/// Monotonic per-adapter identity (never reused across live or cloned adapters).
static NEXT_ADAPTER_ID: AtomicU64 = AtomicU64::new(1);

fn next_adapter_id() -> u64 {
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
struct DropoutSlot {
    adapter_id: u64,
    layer: u32,
    module: u32,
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
/// MoE experts), f32, and its scale.
#[derive(Clone)]
pub struct LoraLayer {
    pub a: Array,
    pub b: Array,
    pub scale: f32,
    slot: Option<DropoutSlot>,
}

impl LoraLayer {
    /// Construct a standalone adapted layer without dropout.
    pub fn new(a: Array, b: Array, scale: f32) -> LoraLayer {
        LoraLayer { a, b, scale, slot: None }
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
        let mut x_drop = None;
        let x_in = self.dropout_input(x32, &mut x_drop)?;
        let h = x_in.try_matmul(&self.a.t())?;
        let u = h.try_matmul(&self.b.try_neg()?.t())?;
        let d = u.try_binary(&Array::scalar(self.scale, u.device())?, BinaryOp::Mul)?;
        base.try_astype(Dtype::F32)?.try_binary(&d, BinaryOp::Sub)?.try_astype(base.dtype())
    }

    /// Packed MoE expert adaptation `R_dt(f32(base) - (gather_matmul(gather_matmul(x_in, idx, A),
    /// idx, neg(B))) * s)` for routed input `x32` `[T, top_k, in]` (f32), expert indices `idx`
    /// `U32 [T, top_k]`, and base output `base` `[T, top_k, out]` (docs/FP_CONTRACT_MOE_LORA.md).
    pub fn apply_gathered(&self, x32: &Array, idx: &Array, base: &Array) -> Result<Array> {
        let mut x_drop = None;
        let x_in = self.dropout_input(x32, &mut x_drop)?;
        let h = x_in.try_gather_matmul(idx, &self.a)?;
        let u = h.try_gather_matmul(idx, &self.b.try_neg()?)?;
        let d = u.try_binary(&Array::scalar(self.scale, u.device())?, BinaryOp::Mul)?;
        base.try_astype(Dtype::F32)?.try_binary(&d, BinaryOp::Sub)?.try_astype(base.dtype())
    }

    /// Rank (`A.shape()[0]` for dense `[r, in]`, `A.shape()[1]` for packed experts `[E, r, in]`).
    pub fn rank(&self) -> usize {
        if self.a.ndim() == 3 { self.a.shape()[1] } else { self.a.shape()[0] }
    }

    /// Expert count `E` for packed MoE expert adapters (`[E, r, in]`), or `None` for dense adapters.
    pub fn num_experts(&self) -> Option<usize> {
        if self.a.ndim() == 3 { Some(self.a.shape()[0]) } else { None }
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
    layers: Vec<[Option<LoraLayer>; Module::COUNT]>,
    saved: Vec<SavedModule>,
    /// The model's decoder prefix (`model.`, or `model.language_model.` for Qwen3.5): the
    /// saved tensor names and full paths use it, as PEFT names that model's modules.
    prefix: String,
    /// Unique per-adapter identity used to scope thread-local training dropout.
    id: u64,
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
        LoraAdapter { config: self.config.clone(), layers, saved, prefix: self.prefix.clone(), id }
    }
}

impl LoraAdapter {
    /// Fresh adapters for `model` (docs/FP_CONTRACT.md "LoRA", initialisation): B = +0, A
    /// uniform in (-1/sqrt(in), 1/sqrt(in)) from `Key::new(seed).fold_in(layer).fold_in(m)`.
    /// The model's logits are unchanged until B moves. Evaluated on the model's device.
    pub fn new(model: &LlamaModel, config: LoraConfig) -> Result<LoraAdapter> {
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
                let (r, alpha) = config.rank_alpha(&m.path_at(c, i));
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
                slots[m.index()] = Some(LoraLayer { a, b, scale, slot });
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
        Ok(LoraAdapter { config, layers, saved, prefix: peft_prefix(model), id })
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

    /// Number of LoRA A/B parameter tensors (preceding any `modules_to_save` master weights in
    /// [`LoraAdapter::params`]).
    pub(crate) fn lora_param_count(&self) -> usize {
        self.layers.iter().flatten().flatten().count() * 2
    }

    /// Every trainable array in the fixed order: LoRA A/B (layer, [`Module::index`], A before B),
    /// then `modules_to_save` f32 master weights (layer norms, final norm, `lm_head`).
    pub fn params(&self) -> Vec<Array> {
        self.layers
            .iter()
            .flatten()
            .flatten()
            .flat_map(|l| [l.a.clone(), l.b.clone()])
            .chain(self.saved.iter().map(|s| s.master.clone()))
            .collect()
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
        let old: Vec<Array> = self.layers.iter().flatten().flatten().flat_map(|l| [l.a.clone(), l.b.clone()]).collect();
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
        let ws = self.prepare_install(model)?;
        let prev = Self::detach_from(model)?;
        if let Err(e) = self.commit_install(model, ws) {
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

    /// Validate this adapter against `model` and evaluate the `R_dt(master)` weights
    /// [`Self::commit_install`] places, without mutating anything.
    fn prepare_install(&self, model: &LlamaModel) -> Result<Vec<Array>> {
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
        Ok(ws)
    }

    /// Place weights from [`Self::prepare_install`] into `model`, recording originals.
    fn commit_install(&mut self, model: &mut LlamaModel, ws: Vec<Array>) -> Result<()> {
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

    fn check_lora_layers(&self, model: &LlamaModel) -> Result<()> {
        if self.layers.len() != model.config.num_layers {
            return Err(Error::InvalidArgument(format!("adapter has {} layers, model {}", self.layers.len(), model.config.num_layers)));
        }
        for (i, l) in self.layers.iter().enumerate() {
            for m in Module::ALL {
                if let Some(x) = &l[m.index()] {
                    if !m.exists(&model.config, i) {
                        return Err(Error::InvalidArgument(format!("{}: the adapter has this module, but layer {i} of the model does not (another layer layout)", m.path(i))));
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

    /// Write `dir/adapter_model.safetensors` (f32 tensors named
    /// `base_model.model.model.layers.{i}.{self_attn|mlp|mlp.switch_mlp|linear_attn}.{name}.lora_{A|B}.weight`,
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
                    let path = if x.num_experts().is_some() {
                        format!("{}layers.{i}.mlp.switch_mlp.{}", self.prefix, m.name())
                    } else {
                        m.path_in(&self.prefix, i)
                    };
                    named.push((format!("{PEFT_PREFIX}{path}.lora_A.weight"), &x.a));
                    named.push((format!("{PEFT_PREFIX}{path}.lora_B.weight"), &x.b));
                }
            }
        }
        for s in &self.saved {
            named.push((s.kind.peft_name(&self.prefix), &s.master));
        }
        let refs: Vec<(&str, &Array)> = named.iter().map(|(n, a)| (n.as_str(), *a)).collect();
        crate::safetensors::save(dir.join(WEIGHTS_FILE), &refs, &[("format", "pt")])?;
        let cfg = dir.join(CONFIG_FILE);
        std::fs::write(&cfg, self.config.to_json_in(&self.prefix)?).map_err(|e| Error::Io(format!("{}: {e}", cfg.display())))
    }

    /// Load a PEFT adapter directory (`adapter_config.json` + `adapter_model.safetensors`)
    /// for `model`, on the model's device. Tensors may be f32, f16 or bf16 (widened exactly
    /// to f32). Refuses adapters with `modules_to_save` before opening the weights file
    /// (use [`LoraAdapter::load_into`] so saved module weights are installed into `model`).
    pub fn load(dir: impl AsRef<Path>, model: &LlamaModel) -> Result<LoraAdapter> {
        Self::load_inner(dir.as_ref(), model, false)
    }

    /// Load a PEFT adapter directory, restoring any previously attached adapter's
    /// `modules_to_save` base weights first, then install any new `modules_to_save` weights
    /// (`R_dt(master)`) into `model` and attach `model.adapter`. Works for both plain LoRA and
    /// `modules_to_save`; on error `model` is left unchanged.
    pub fn load_into(dir: impl AsRef<Path>, model: &mut LlamaModel) -> Result<()> {
        Self::load_inner(dir.as_ref(), model, true)?.install_into(model)
    }

    fn load_inner(dir: &Path, model: &LlamaModel, allow_saved: bool) -> Result<LoraAdapter> {
        let cfg_path = dir.join(CONFIG_FILE);
        let text = std::fs::read(&cfg_path).map_err(|e| Error::Io(format!("{}: {e}", cfg_path.display())))?;
        let config = LoraConfig::from_json(&json::parse_bytes(&text)?)?;
        let c = &model.config;
        config.validate(c)?;
        let saved_kinds = saved::resolve(&config.modules_to_save, model)?;
        if !allow_saved && !saved_kinds.is_empty() {
            return Err(Error::InvalidArgument("this adapter has modules_to_save: use LoraAdapter::load_into(dir, &mut model) to install them".into()));
        }
        let st = SafeTensors::open(dir.join(WEIGHTS_FILE), model.device)?;
        let fmt = |m: String| Error::Format(format!("{WEIGHTS_FILE}: {m}"));
        let mut a_b: Vec<[[Option<Array>; 2]; Module::COUNT]> = (0..c.num_layers).map(|_| Default::default()).collect();
        let mut saved_loaded: std::collections::HashMap<SavedKind, Array> = std::collections::HashMap::new();
        for name in st.names() {
            if let Some(kind) = saved::parse_saved_name(name, c.num_layers) {
                if !saved_kinds.contains(&kind) {
                    return Err(fmt(format!("tensor {name:?} is for a module not in modules_to_save")));
                }
                let want = kind.model_weight(model)?;
                let t = st.get(name)?;
                if t.shape() != want.shape() {
                    return Err(fmt(format!("tensor {name:?} has shape {:?}, expected {:?}", t.shape(), want.shape())));
                }
                if !t.dtype().is_float() {
                    return Err(fmt(format!("tensor {name:?} has dtype {:?}", t.dtype())));
                }
                if saved_loaded.insert(kind, t.try_astype(Dtype::F32)?.try_contiguous()?).is_some() {
                    return Err(fmt(format!("tensor {name:?}: duplicate saved module under another decoder prefix")));
                }
                continue;
            }
            let (layer, m, which, is_expert) = parse_name(name, c.num_layers).ok_or_else(|| {
                if ["embed", "lm_head", "magnitude", "modules_to_save", "lora_embedding", "visual.", "mtp.", "conv1d", "shared_expert", ".experts.", ".mlp.gate."].iter().any(|s| name.contains(s)) {
                    Error::Unsupported(format!("{WEIGHTS_FILE}: tensor {name:?} (only dense/switch_mlp lora_A/lora_B and supported modules_to_save tensors are supported)"))
                } else {
                    fmt(format!("unknown tensor {name:?}"))
                }
            })?;
            if is_expert != m.is_moe_expert(c, layer) {
                return Err(fmt(format!("tensor {name:?} does not match layer {layer}'s {} MLP layout", if m.is_moe_expert(c, layer) { "sparse MoE" } else { "dense" })));
            }
            if !config.targets_at(c, layer, m) {
                return Err(fmt(format!("tensor {name:?} is for a module not in target_modules")));
            }
            if !m.exists(c, layer) {
                return Err(Error::Unsupported(format!("{WEIGHTS_FILE}: tensor {name:?}: layer {layer} has no {}.{}", m.parent(), m.name())));
            }
            let (r, _) = config.rank_alpha(&m.path_at(c, layer));
            let (fin, fout) = m.dims_at(c, layer);
            let want: Vec<usize> = if is_expert {
                let e = c.moe.as_ref().map_or(0, |mc| mc.num_experts);
                if which == 0 { vec![e, r, fin] } else { vec![e, fout, r] }
            } else if which == 0 {
                vec![r, fin]
            } else {
                vec![fout, r]
            };
            let t = st.get(name)?;
            if t.shape() != want.as_slice() {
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
        let prefix = peft_prefix(model);
        let id = next_adapter_id();
        let mut layers = vec![];
        for (i, slots) in a_b.into_iter().enumerate() {
            let li = u32::try_from(i).map_err(|_| Error::Unsupported("more than 2^32 layers".into()))?;
            let mut out: [Option<LoraLayer>; Module::COUNT] = Default::default();
            for (m, [a, b]) in Module::ALL.into_iter().zip(slots) {
                if !config.targets_at(c, i, m) || !m.exists(c, i) {
                    continue;
                }
                let (r, alpha) = config.rank_alpha(&m.path_at(c, i));
                let scale = LoraConfig::scale(r, alpha, config.use_rslora)?;
                let slot = Some(DropoutSlot { adapter_id: id, layer: li, module: m.index() as u32 });
                match (a, b) {
                    (Some(a), Some(b)) => out[m.index()] = Some(LoraLayer { a, b, scale, slot }),
                    (a, _) => return Err(fmt(format!("missing {PEFT_PREFIX}{}.lora_{}.weight", m.path_in_at(c, &prefix, i), if a.is_none() { "A" } else { "B" }))),
                }
            }
            layers.push(out);
        }
        let mut saved = Vec::with_capacity(saved_kinds.len());
        for kind in saved_kinds {
            let master = saved_loaded.remove(&kind).ok_or_else(|| fmt(format!("missing {}", kind.peft_name(&prefix))))?;
            let w = kind.model_weight(model)?;
            saved.push(SavedModule { kind, master, target_dtype: w.dtype(), original: w.clone(), installed: None, inherited: None });
        }
        let all_eval: Vec<&Array> = layers.iter().flatten().flatten().flat_map(|l| [&l.a, &l.b]).chain(saved.iter().map(|s| &s.master)).collect();
        crate::eval(&all_eval)?;
        Ok(LoraAdapter { config, layers, saved, prefix, id })
    }
}

/// `base_model.model.model.layers.{i}.{parent}.{name}.lora_{A|B}.weight` (or
/// `model.language_model.layers`, or `mlp.switch_mlp.{gate,up,down}_proj` for packed MoE experts)
/// -> `(i, module, 0 for A / 1 for B, is_moe_expert)`.
fn parse_name(name: &str, num_layers: usize) -> Option<(usize, Module, usize, bool)> {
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
    if let Some(ex) = module_path.strip_prefix("mlp.switch_mlp.") {
        let m = [Module::Gate, Module::Up, Module::Down].into_iter().find(|m| m.name() == ex)?;
        return Some((layer, m, which, true));
    }
    let m = Module::ALL.into_iter().find(|m| format!("{}.{}", m.parent(), m.name()) == module_path)?;
    Some((layer, m, which, false))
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
        FeedForward::Moe(moe) => moe_forward_adapted(moe, h, lora(M::Gate), lora(M::Up), lora(M::Down)),
    }
}

/// Sparse MoE forward with optional packed-expert LoRA adapters (docs/FP_CONTRACT_MOE_LORA.md).
fn moe_forward_adapted(moe: &crate::moe::SparseMoe, x: &Array, gate_l: Option<&LoraLayer>, up_l: Option<&LoraLayer>, down_l: Option<&LoraLayer>) -> Result<Array> {
    if gate_l.is_none() && up_l.is_none() && down_l.is_none() {
        return moe.forward(x);
    }
    let d = x.shape().last().copied().unwrap_or(0);
    let t = x.size().checked_div(d).unwrap_or(0);
    let h = x.try_reshape(&[t, d])?;
    let dt = h.dtype();
    let logits = moe.router.forward(&h)?;
    let (idx, w, hb) = if moe.sigmoid_pre_input {
        let l32 = logits.try_astype(Dtype::F32)?;
        let idx = l32.try_top_k(moe.top_k)?;
        let w = crate::moe::sigmoid(&l32.try_gather_last(&idx)?, dt)?;
        let hb = h.try_reshape(&[t, 1, d])?.try_broadcast_to(&[t, moe.top_k, d])?.try_binary(&w.try_reshape(&[t, moe.top_k, 1])?, BinaryOp::Mul)?;
        (idx, w, hb)
    } else {
        let (idx, w) = crate::moe::route(&logits, moe.top_k, moe.norm_topk_prob, dt)?;
        let hb = h.try_reshape(&[t, 1, d])?.try_broadcast_to(&[t, moe.top_k, d])?;
        (idx, w, hb)
    };
    let a = if gate_l.is_none() && up_l.is_none() {
        match (&moe.gate, &moe.up) {
            (crate::moe::Experts::Gguf { w: g }, crate::moe::Experts::Gguf { w: u }) => hb.try_gather_gguf_swiglu(&idx, g, u)?,
            _ => Array::try_swiglu(&moe.gate.forward(&hb, &idx)?, &moe.up.forward(&hb, &idx)?)?,
        }
    } else {
        let g_base = moe.gate.forward(&hb, &idx)?;
        let u_base = moe.up.forward(&hb, &idx)?;
        let gu = adapt_gathered_all(vec![g_base, u_base], &hb, &idx, &[gate_l, up_l])?;
        let [g, u] = gu.as_slice() else { return Err(Error::Internal("expert gate_up yields two outputs".into())) };
        Array::try_swiglu(g, u)?
    };
    let y_base = moe.down.forward(&a, &idx)?;
    let [y] = adapt_gathered_all(vec![y_base], &a, &idx, &[down_l])?.try_into().map_err(|_| Error::Internal("expert down yields one output".into()))?;
    let mut out = if moe.sigmoid_pre_input {
        let mut acc = y.try_slice(1, 0, 1)?.try_reshape(&[t, d])?;
        for s in 1..moe.top_k {
            acc = acc.try_binary(&y.try_slice(1, s, s + 1)?.try_reshape(&[t, d])?, BinaryOp::Add)?;
        }
        acc
    } else {
        crate::moe::combine(&w, &y)?
    };
    if let Some(s) = &moe.shared {
        let mut sh = s.mlp.forward(&h)?;
        if let Some(g) = &s.gate {
            sh = crate::moe::sigmoid(&g.forward(&h)?, dt)?.try_binary(&sh, BinaryOp::Mul)?;
        }
        out = out.try_binary(&sh, BinaryOp::Add)?;
    }
    out.try_reshape(x.shape())
}

/// The decoder prefix of PEFT's module paths for `model`, from its architecture (never from the
/// weight file's names, [`crate::nn::Config::language_model_prefix`]): `model.language_model.`
/// for a `*ForConditionalGeneration` (Qwen3-VL, every published Qwen3.5 checkpoint, also as an
/// MLX conversion or GGUF file); `model.` for causal LMs (Llama, Qwen2, Qwen3, their MoE, a
/// text-only `Qwen3_5ForCausalLM`).
fn peft_prefix(model: &LlamaModel) -> String {
    if model.config.language_model_prefix { "model.language_model.".into() } else { "model.".into() }
}

/// Every base-model array (frozen weights and derived conv taps): training must not change them
/// when `modules_to_save` is empty.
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
                    if let Some(g) = &sh.gate {
                        lin(g, &mut v);
                    }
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

/// Whether saved module `s` is installed in `model` (the model holds its installed weight).
fn is_installed(s: &SavedModule, model: &LlamaModel) -> bool {
    s.installed.as_ref().zip(s.kind.model_weight(model).ok()).is_some_and(|(ins, w)| ins.ptr_id() == w.ptr_id())
}

/// Whether `model.adapter` has any `modules_to_save` weight installed in `model`.
fn attached_has_installed(model: &LlamaModel) -> bool {
    model.adapter.as_ref().is_some_and(|a| a.saved.iter().any(|s| is_installed(s, model)))
}
