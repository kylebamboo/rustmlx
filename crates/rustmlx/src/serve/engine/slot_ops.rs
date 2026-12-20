//! Engine side of `POST /slots/{id}?action=save|restore|erase` (see `serve::slot_store`): run on
//! the engine thread between ticks, on idle slots only (`409` for a busy slot).

use super::tick::{EngineCtx, EngineState};
use crate::serve::ctx_shift::sanitize_slot;
use crate::serve::radix::{EngineSlot, PrefixAnchor, flush_pending_mtp};
use crate::serve::slot_store::{
    SavedState, SlotOp, SlotOpKind, SlotOpReply, decode_state, encode_state, model_fingerprint, restore_reply, save_reply,
    write_atomic,
};
use crate::{Error, Result};
use std::time::Instant;

/// Answer every queued slot action, in order.
pub(super) fn run_slot_ops(ctx: &EngineCtx<'_>, st: &mut EngineState, ops: Vec<SlotOp>) {
    for op in ops {
        let reply = run_one(ctx, st, &op);
        if let Err((code, msg)) = &reply {
            eprintln!("[slot {}] slot action failed ({code}): {msg}", op.id);
        }
        let _ = op.tx.send(reply);
    }
}

fn internal(e: &Error) -> (u16, String) {
    match e {
        Error::InvalidArgument(m) | Error::Format(m) | Error::Unsupported(m) => (400, m.clone()),
        other => (500, other.to_string()),
    }
}

fn run_one(ctx: &EngineCtx<'_>, st: &mut EngineState, op: &SlotOp) -> SlotOpReply {
    st.clock += 1;
    let clock = st.clock;
    let Some(slot) = st.slots.get_mut(op.id) else {
        return Err((400, format!("slot id {} out of range", op.id)));
    };
    if slot.active.is_some() {
        return Err((409, format!("slot {} is busy processing a request; retry when it is idle", op.id)));
    }
    sanitize_slot(slot);
    let fp = model_fingerprint(ctx.model, &ctx.kv_cfg, &ctx.sched.persist().model_id).map_err(|e| (500, e.to_string()))?;
    let t0 = Instant::now();
    let ms = || t0.elapsed().as_secs_f64() * 1e3;
    let body = match &op.kind {
        SlotOpKind::Save { path, filename } => {
            // Saved KV must be base-model KV: slot files carry no adapter-set key.
            if !slot.lora.key.is_empty() {
                return Err((400, format!("slot {} holds KV computed with LoRA adapters; only base-model slots can be saved", op.id)));
            }
            flush_pending_mtp(slot.mtp_state.as_ref(), slot.mtp_last_hc.as_ref()).map_err(|e| internal(&e))?;
            let mtp = slot.mtp_state.as_ref().map(|ms| (ms, slot.mtp_last_hc.as_ref()));
            let n = write_atomic(path, |w| encode_state(w, "slot", &fp, &slot.cached_tokens, &slot.cache, mtp).map(|(_, n)| n))
                .map_err(|e| internal(&e))?;
            eprintln!("[slot {}] saved {} tokens to {} ({n} bytes)", op.id, slot.cached_tokens.len(), path.display());
            save_reply(op.id, filename, slot.cached_tokens.len(), n, ms())
        }
        SlotOpKind::Restore { path, filename } => {
            let f = std::fs::File::open(path).map_err(|e| (404, format!("open {filename:?}: {e}")))?;
            let mtp_cfg = slot.mtp_state.is_some().then_some(ctx.kv_cfg);
            let (state, n) = decode_state(std::io::BufReader::with_capacity(1 << 20, f), &fp, ctx.model, ctx.kv_cfg, mtp_cfg)
                .map_err(|e| internal(&e))?;
            let n_tok = state.tokens.len();
            install_state(slot, state).map_err(|e| internal(&e))?;
            slot.last_used = clock;
            eprintln!("[slot {}] restored {n_tok} tokens from {} ({n} bytes)", op.id, path.display());
            restore_reply(op.id, filename, n_tok, n, ms())
        }
        SlotOpKind::Erase => {
            let n = slot.cached_tokens.len();
            let fresh = ctx.model.new_cache_with(ctx.kv_cfg).map_err(|e| internal(&e))?;
            reset_slot(slot, fresh);
            format!("{{\"id_slot\":{},\"n_erased\":{n}}}", op.id)
        }
    };
    ctx.sched.update_slot(op.id, false, None, slot.cached_tokens.len(), 0);
    Ok(body)
}

fn reset_slot(slot: &mut EngineSlot, mut fresh: crate::kvcache::KvCache) {
    fresh.qwen4_capture_res_hc = slot.mtp_state.is_some();
    slot.cache = fresh;
    if let Some(ms) = slot.mtp_state.as_mut() {
        ms.clear();
    }
    slot.mtp_last_hc = None;
    slot.cached_tokens.clear();
    slot.system_anchor = None;
    slot.shared_anchor = None;
    slot.body_anchor = None;
    slot.prompt_anchor = None;
    slot.shifted_keep = None;
    // Restored / erased KV is base-model KV.
    slot.lora = Default::default();
}

/// Make `state` the slot's KV: a later request whose prompt extends its tokens continues it
/// (slot reuse plan), and a recurrent model also gets an anchor at the restored boundary.
fn install_state(slot: &mut EngineSlot, state: SavedState) -> Result<()> {
    let SavedState { tokens, cache, mtp } = state;
    reset_slot(slot, cache);
    if slot.mtp_state.is_some()
        && let Some((ms, hc)) = mtp
    {
        slot.mtp_state = Some(ms);
        slot.mtp_last_hc = hc;
    }
    slot.cached_tokens = tokens;
    if slot.cache.has_recurrent_state() && !slot.cached_tokens.is_empty() {
        slot.shared_anchor = Some(PrefixAnchor {
            tokens: slot.cached_tokens.clone(),
            snap: slot.cache.snapshot_prefix()?,
            mtp_last_hc: slot.mtp_last_hc.clone(),
        });
    }
    Ok(())
}
