//! Stepped `GatedDeltaNet` speculative verification capture (`M <= 4`) and recurrent state
//! memory estimation (`docs/FP_CONTRACT_LINEAR_ATTENTION.md`).

use super::LinearState;
use crate::{Array, Dtype, Error, Result};

/// Run `Array::try_gated_delta_rule` as one batched node (`!capture_steps || t <= 1`) or as `t`
/// chained `T = 1` nodes (`capture_steps && t > 1`, speculative verify `M <= 4`) so every
/// intermediate `(conv, s)` prefix state `1 .. t` is captured with `0-ULP` bit-identity and zero
/// Metal shader changes.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gdr_with_steps(
    xp: &Array,
    kk: usize,
    q: &Array,
    k: &Array,
    v: &Array,
    alpha: &Array,
    beta: &Array,
    s0: &Array,
    t: usize,
    capture_steps: bool,
) -> Result<(Array, Array, Vec<LinearState>)> {
    if !capture_steps || t <= 1 {
        let (s1, y) = Array::try_gated_delta_rule(q, k, v, alpha, beta, s0)?;
        let s1 = if t > 1 { s1.try_copy()? } else { s1 };
        return Ok((s1, y, Vec::new()));
    }
    let mut s_cur = s0.clone();
    let mut ys = Vec::with_capacity(t);
    let mut steps = Vec::with_capacity(t - 1);
    for step in 0..t {
        let qs = q.try_slice(1, step, step + 1)?;
        let ks = k.try_slice(1, step, step + 1)?;
        let vs = v.try_slice(1, step, step + 1)?;
        let as_ = alpha.try_slice(1, step, step + 1)?;
        let bs = beta.try_slice(1, step, step + 1)?;
        let (sn, yn) = Array::try_gated_delta_rule(&qs, &ks, &vs, &as_, &bs, &s_cur)?;
        if step + 1 < t {
            let conv_p = xp.try_slice(1, step + 1, step + 1 + kk - 1)?.try_copy()?;
            steps.push(LinearState {
                conv: conv_p,
                s: sn.clone(),
            });
        }
        s_cur = sn;
        ys.push(yn);
    }
    let y_refs: Vec<&Array> = ys.iter().collect();
    let y = Array::try_concatenate(&y_refs, 1)
        .map_err(|e| Error::Internal(format!("gdr_with_steps concat: {e}")))?;
    Ok((s_cur, y, steps))
}

/// The linear layers' recurrent states for `kv_estimate`: (stored, checkpoint, transient) bytes,
/// or `None` without linear layers.
pub(crate) fn state_estimate(
    m: &crate::nn::LlamaModel,
    dt: Dtype,
    prompt: usize,
    context: usize,
    config: &crate::kvcache::KvCacheConfig,
    usage: crate::kvcache::KvUse,
) -> Option<(usize, usize, usize)> {
    let call = if usage == crate::kvcache::KvUse::MultiTurn {
        prompt.max(context.saturating_sub(prompt))
    } else {
        prompt
    };
    let t = config.chunk().map_or(call, |c| c.min(call)).max(1);
    let (mut stored, mut transient) = (0usize, 0usize);
    for l in &m.layers {
        if let crate::nn::Mixer::Linear(la) = &l.mixer {
            let c = &la.cfg;
            let s = c.num_v_heads * c.v_head_dim * c.k_head_dim * 4;
            let conv = c
                .conv_kernel
                .saturating_sub(1)
                .saturating_mul(c.conv_dim())
                .saturating_mul(dt.size());
            let bucket = crate::alloc::bucket;
            stored = stored
                .saturating_add(bucket(conv).saturating_add(bucket(s + c.num_v_heads * c.v_head_dim * 4)));
            let packed = s.saturating_add(t.saturating_mul(c.num_v_heads * c.v_head_dim * 4));
            transient = transient.saturating_add(bucket(packed).saturating_add(bucket(s)));
        }
    }
    let later = usage == crate::kvcache::KvUse::MultiTurn;
    (stored > 0).then_some((
        stored,
        if later { stored } else { 0 },
        if t > 1 { transient } else { 0 },
    ))
}
