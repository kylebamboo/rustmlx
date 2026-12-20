//! Installing, detaching, suspending, and validating [`LoraAdapter`] instances on a [`LlamaModel`].

use super::LoraAdapter;
use crate::lora::Module;
use crate::lora::dora::{self, DoraBase};
use crate::lora::ia3;
use crate::lora::saved::SavedModule;
use crate::nn::LlamaModel;
use crate::{Array, Dtype, Error, Result};

type ReboundDora = (usize, Module, DoraBase, Option<Array>, Array);
pub(crate) type SuspendedRef = (LoraAdapter, Vec<(usize, Array)>);

impl LoraAdapter {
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
        model.install_in_progress = true;
        let committed = self.commit_install(model, ws, rebound_dora);
        if committed.is_err() {
            model.install_in_progress = false; // returned normally: the error path below reinstalls
        }
        if let Err(e) = committed {
            if let Some(old) = prev
                && let Err(e2) = old.install_into(model)
            {
                return Err(Error::Internal(format!("{e}; reinstalling the previous adapter also failed: {e2}")));
            }
            return Err(e);
        }
        model.adapter = Some(self);
        model.install_in_progress = false;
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

    pub(in crate::lora) fn check_lora_layers(&self, model: &LlamaModel) -> Result<()> {
        model.check_adapters_supported()?;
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
pub(in crate::lora) fn is_installed(s: &SavedModule, model: &LlamaModel) -> bool {
    s.installed.as_ref().zip(s.kind.model_weight(model).ok()).is_some_and(|(ins, w)| ins.ptr_id() == w.ptr_id())
}

/// Whether `model.adapter` has any `modules_to_save` weight installed in `model`.
pub(in crate::lora) fn attached_has_installed(model: &LlamaModel) -> bool {
    model.adapter.as_ref().is_some_and(|a| a.saved.iter().any(|s| is_installed(s, model)))
}
