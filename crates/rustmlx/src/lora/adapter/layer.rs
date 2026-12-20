//! Single adapted projection [`LoraLayer`], thread-local training dropout guard, and batched
//! projection adaptation helpers.

use super::LoraAdapter;
use crate::lora::dora::{self, DoraState};
use crate::lora::ia3::{self, Ia3State};
use crate::random::Key;
use crate::{Array, BinaryOp, CompareOp, Dtype, Error, Result};
use std::cell::Cell;
use std::sync::{Arc, Mutex, Weak};

/// The inference `-B` cache: `(B's node, -B)` (see [`LoraLayer::neg_b`]).
type NegBCache = Option<(Weak<crate::array::Node>, Array)>;

/// Domain-separation mask for dropout RNG seed (distinct from A initialisation).
const DROPOUT_SEED_MASK: u64 = 0x4452_4F50_4F55_5400;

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
pub(in crate::lora) struct DropoutSlot {
    pub(in crate::lora) adapter_id: u64,
    pub(in crate::lora) layer: u32,
    pub(in crate::lora) module: u32,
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
    pub(in crate::lora) slot: Option<DropoutSlot>,
    pub(in crate::lora) dora: Option<DoraState>,
    pub(in crate::lora) ia3: Option<Ia3State>,
    /// `(B's node, -B)`: a `Weak` (not B's bare address) identifies B, and while held keeps
    /// that address from being handed to a new `B` (an address key served a dropped `B`'s
    /// `-B` once the allocator reused it); it does not keep B's storage alive.
    neg_b_cache: Arc<Mutex<NegBCache>>,
}

impl LoraLayer {
    /// Construct a standalone adapted layer without dropout or DoRA.
    pub fn new(a: Array, b: Array, scale: f32) -> LoraLayer {
        Self::build(a, b, scale, None, None, None)
    }

    pub(in crate::lora) fn build(
        a: Array,
        b: Array,
        scale: f32,
        slot: Option<DropoutSlot>,
        dora: Option<DoraState>,
        ia3: Option<Ia3State>,
    ) -> LoraLayer {
        LoraLayer { a, b, scale, slot, dora, ia3, neg_b_cache: Arc::new(Mutex::new(None)) }
    }

    pub(in crate::lora) fn cached_neg_b(&self) -> Option<Array> {
        self.neg_b_cache.lock().ok().and_then(|g| g.as_ref().map(|(_, a)| a.clone()))
    }

    /// `-B`: during inference (`!grad::is_tracing()`) when `self.b` is a ready weight leaf,
    /// caches the `Array` keyed by a `Weak` to `self.b`'s node so `neg(B)` evaluates once on the
    /// first forward and is reused (`State::Ready`) on every subsequent token (eliminating
    /// hundreds of MiB/tok of 3-D MoE expert negations). Reassigning `self.b` invalidates it
    /// (the `Weak` pins the old node's address, so a new `B` can never match it); during `vjp`
    /// tracing, emits a live `Unary(Neg)` node.
    pub(in crate::lora) fn neg_b(&self) -> Result<Array> {
        if crate::grad::is_tracing() || self.b.storage().is_none() {
            return self.b.try_neg();
        }
        if let Ok(g) = self.neg_b_cache.lock()
            && let Some((cached_b, arr)) = g.as_ref()
            && std::ptr::eq(cached_b.as_ptr(), self.b.ptr_id())
        {
            return Ok(arr.clone());
        }
        let nb = self.b.try_neg()?;
        if let Ok(mut g) = self.neg_b_cache.lock() {
            *g = Some((Arc::downgrade(&self.b.0), nb.clone()));
        }
        Ok(nb)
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
        let nb = self.neg_b()?;
        if let Some(dora) = &self.dora {
            return dora::apply_dora_2d(x_in, &self.a, &nb, self.scale, dora, base);
        }
        let h = x_in.try_matmul(&self.a.try_t()?)?;
        let u = h.try_matmul(&nb.try_t()?)?;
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
        let nb = self.neg_b()?;
        if let Some(dora) = &self.dora {
            return dora::apply_dora_gathered(x_in, idx, &self.a, &nb, self.scale, dora, base);
        }
        let h = x_in.try_gather_matmul(idx, &self.a)?;
        let u = h.try_gather_matmul(idx, &nb)?;
        let d = u.try_binary(&Array::scalar(self.scale, u.device())?, BinaryOp::Mul)?;
        base.try_astype(Dtype::F32)?.try_binary(&d, BinaryOp::Sub)?.try_astype(base.dtype())
    }

    /// Rank (`A.shape()[0]` for dense `[r, in]`, `A.shape()[1]` for packed experts `[E, r, in]`; `1` for IA³; `0` if 0-D).
    pub fn rank(&self) -> usize {
        if self.ia3.is_some() {
            1
        } else if self.a.ndim() == 3 {
            self.a.shape()[1]
        } else {
            self.a.shape().first().copied().unwrap_or(0)
        }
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

impl LoraAdapter {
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
}
