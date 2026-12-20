//! Stepped `GatedDeltaNet` speculative verification capture (`M <= 4`) and recurrent state
//! memory estimation (`docs/FP_CONTRACT_LINEAR_ATTENTION.md`).

use super::LinearState;
use crate::{Array, BinaryOp, Dtype, Error, Result};

/// Run `Array::try_gated_delta_rule` as one `T = t` node. When `capture_steps && t > 1`
/// (speculative verify), also build `t - 1` lazy prefix replay nodes (`0..step+1`) from `s0` so
/// `KvCache::truncate_speculative` can rewind rejected draft tokens with `0-ULP` bit-identity
/// while the happy path (100% draft accept) runs 1 `GatedDeltaRule` dispatch and 0 intermediate
/// `S` snapshots.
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
    let (s1, y) = Array::try_gated_delta_rule(q, k, v, alpha, beta, s0)?;
    if !capture_steps || t <= 1 {
        let s1 = if t > 1 { s1.try_copy()? } else { s1 };
        return Ok((s1, y, Vec::new()));
    }
    let mut steps = Vec::with_capacity(t - 1);
    for step in 0..t - 1 {
        let m = step + 1;
        let qs = q.try_slice(1, 0, m)?;
        let ks = k.try_slice(1, 0, m)?;
        let vs = v.try_slice(1, 0, m)?;
        let as_ = alpha.try_slice(1, 0, m)?;
        let bs = beta.try_slice(1, 0, m)?;
        let (sn, _) = Array::try_gated_delta_rule(&qs, &ks, &vs, &as_, &bs, s0)?;
        let conv_p = xp.try_slice(1, m, m + kk - 1)?.try_copy()?;
        steps.push(LinearState { conv: conv_p, s: sn });
    }
    Ok((s1, y, steps))
}

/// Ragged `B > 1` batched multi-token step for [`super::GatedDeltaNet`].
///
/// Runs `in_proj` (`la.proj`) once on `h: [1, M_tot, D]` and `out_proj` (`la.out`) once on
/// `[1, M_tot, nv]` so all projection weights are read once across all `B` slots and their ragged
/// token spans `slot_ranges[s] = (lo, hi)` (`m_s = hi - lo >= 1`), while running each slot's
/// independent recurrent `(conv, S)` update (`0-ULP` identical to per-slot `forward_adapted_spec`).
///
/// When `capture_spec_steps` is true and a slot has `m_s > 1`, returns `m_s - 1` intermediate
/// [`LinearState`] prefix snapshots for that slot so [`crate::kvcache::KvCache::truncate_speculative`]
/// can rewind rejected draft tokens in O(1).
///
/// `lora` adapts `in_proj_qkv`, `in_proj_z`, `in_proj_b`, `in_proj_a` and `out_proj` (in that
/// order) exactly as [`super::GatedDeltaNet::forward_adapted_spec`] does: the input adapters on
/// the batched projections, and with an `out_proj` adapter the recurrence emits the Hugging Face
/// head order and the adapted projection reads it.
#[allow(clippy::type_complexity)]
pub(crate) fn gdn_batch_tokens_step(
    la: &super::GatedDeltaNet,
    h: &Array,
    slot_ranges: &[(usize, usize)],
    prev_states: &[Option<&LinearState>],
    lora: &[Option<&crate::lora::LoraLayer>; 5],
    mm: crate::MatmulImpl,
    capture_spec_steps: bool,
) -> Result<(Array, Vec<LinearState>, Vec<Vec<LinearState>>, Vec<Array>)> {
    let &[1, m_tot, _] = h.shape() else {
        return Err(Error::InvalidArgument(format!(
            "gdn_batch_tokens_step expects [1, M_tot, D], got {:?}",
            h.shape()
        )));
    };
    let b = slot_ranges.len();
    if b == 0 || b != prev_states.len() || m_tot == 0 {
        return Err(Error::InvalidArgument(format!(
            "gdn_batch_tokens_step: batch {b} (m_tot={m_tot}) must be positive and match prev_states ({})",
            prev_states.len()
        )));
    }
    let cfg = &la.cfg;
    let (hk, hv, dk, dv, kk) = (cfg.num_k_heads, cfg.num_v_heads, cfg.k_head_dim, cfg.v_head_dim, cfg.conv_kernel);
    let (nk, nv) = (hk * dk, hv * dv);
    let (dt, dev) = (h.dtype(), h.device());

    let ys = crate::lora::adapt_all(la.proj.forward_with(h, mm)?, h, &lora[..4])?;
    let [qkv, z, bl, al] = ys.as_slice() else {
        return Err(Error::Internal("linear attention projections yield four outputs".into()));
    };

    // Zero-copy pointer-array batched ragged multi-token decode (`2 <= B <= 16`, `0-ULP` T2):
    // collapses per-slot GDN dispatches (`~33` -> `4` per layer) with zero `S`-state copies and
    // zero eager intermediate `S` snapshots (lazy `spec_steps` only evaluate on draft rejection).
    let ragged_ok = (2..=super::batch_t1::MAX_GDN_BATCH).contains(&b)
        && slot_ranges.iter().fold(0usize, |cur, &(lo, hi)| if lo == cur && hi > lo { hi } else { usize::MAX }) == m_tot
        && slot_ranges.iter().all(|&(lo, hi)| hi - lo <= crate::eval::params::GDN_FUSED_MAX_T);
    if ragged_ok
        && la.conv_w.dtype() == dt
        && qkv.dtype() == dt
        && bl.dtype() == dt
        && al.dtype() == dt
        && z.dtype() == dt
        && la.dt_bias.dtype() == Dtype::F32
        && la.neg_a.dtype() == Dtype::F32
        && (la.norm_w.dtype() == dt || la.norm_w.dtype() == Dtype::F32)
        && dk <= 256
        && kk >= 1
        && (mm == crate::MatmulImpl::Fast || prev_states.iter().all(Option::is_some))
    {
        let mut owned_zeros: Vec<Option<LinearState>> = Vec::with_capacity(b);
        for prev in prev_states {
            owned_zeros.push(if prev.is_none() { Some(la.zero_state(1, dt, dev)?) } else { None });
        }
        let mut st_convs: Vec<&Array> = Vec::with_capacity(b);
        let mut st_ss: Vec<&Array> = Vec::with_capacity(b);
        let mut conv_ok = true;
        for (prev, zst) in prev_states.iter().zip(&owned_zeros) {
            let st: &LinearState = match (prev, zst) {
                (Some(s), _) => s,
                (None, Some(s)) => s,
                (None, None) => return Err(Error::Internal("gdn batch state missing".into())),
            };
            if st.conv.dtype() != dt || st.s.dtype() != Dtype::F32 {
                conv_ok = false;
                break;
            }
            st_convs.push(&st.conv);
            st_ss.push(&st.s);
        }
        if conv_ok {
            let out_tiled_hk = match lora[4] {
                Some(_) => 0,
                None => la.out_tiled.filter(|&k| k > 0 && hv.is_multiple_of(k)).unwrap_or(0),
            };
            let (post, next_states, all_steps, lazy_keep) = super::batch_t1::forward_batch_mt(
                &st_convs, &st_ss, slot_ranges, qkv, &la.conv_w, bl, al, &la.dt_bias, &la.neg_a,
                &la.norm_w, z, hk, hv, dk, dv, kk, out_tiled_hk, la.sigmoid_gate, la.eps,
                capture_spec_steps,
            )?;
            let out = match lora[4] {
                Some(_) => la.out_adapted(&post, 1, m_tot, lora[4], mm)?,
                None => la.out.forward_with(&post, mm)?,
            };
            return Ok((out, next_states, all_steps, lazy_keep));
        }
    }

    let mut posts = Vec::with_capacity(b);
    let mut next_states = Vec::with_capacity(b);
    let mut all_steps = Vec::with_capacity(b);
    let mut fallback_lazy = Vec::new();
    for (&(lo, hi), prev) in slot_ranges.iter().zip(prev_states) {
        let t = hi.saturating_sub(lo);
        if t == 0 || hi > m_tot {
            return Err(Error::InvalidArgument(format!(
                "gdn_batch_tokens_step: invalid slot range [{lo}..{hi}) for m_tot={m_tot}"
            )));
        }
        let qkv_s = qkv.try_slice(1, lo, hi)?;
        let z_s = z.try_slice(1, lo, hi)?;
        let bl_s = bl.try_slice(1, lo, hi)?;
        let al_s = al.try_slice(1, lo, hi)?;
        let zero;
        let st = match prev {
            Some(st) => st,
            None => {
                zero = la.zero_state(1, dt, dev)?;
                &zero
            }
        };
        if crate::eval::params::use_gdn_fused_decode(1, t)
            && (prev.is_some() || mm == crate::MatmulImpl::Fast)
            && la.conv_w.dtype() == dt
            && st.conv.dtype() == dt
            && qkv_s.dtype() == dt
            && bl_s.dtype() == dt
            && al_s.dtype() == dt
            && z_s.dtype() == dt
            && la.dt_bias.dtype() == Dtype::F32
            && la.neg_a.dtype() == Dtype::F32
            && (la.norm_w.dtype() == dt || la.norm_w.dtype() == Dtype::F32)
            && dk <= 256
            && kk >= 1
        {
            let out_tiled_hk = match lora[4] {
                Some(_) => 0,
                None => la.out_tiled.filter(|&k| k > 0 && hv.is_multiple_of(k)).unwrap_or(0),
            };
            let (post_s, conv_next, s1, steps, keep_s) = super::fused_t1::forward_t1_fused(
                &st.conv,
                &qkv_s,
                &la.conv_w,
                &bl_s,
                &al_s,
                &la.dt_bias,
                &la.neg_a,
                &st.s,
                &la.norm_w,
                &z_s,
                hk,
                hv,
                dk,
                dv,
                kk,
                out_tiled_hk,
                la.sigmoid_gate,
                la.eps,
                capture_spec_steps,
            )?;
            posts.push(post_s);
            next_states.push(LinearState { conv: conv_next, s: s1 });
            all_steps.push(steps);
            fallback_lazy.extend(keep_s);
            continue;
        }
        let xp = Array::try_concatenate(&[&st.conv, &qkv_s], 1)?;
        let rows = (0..kk).map(|j| xp.try_slice(1, j, j + t)).collect::<Result<Vec<_>>>()?;
        let c = super::conv_of_rows(&rows, &la.conv_taps, dt)?;
        let conv_next = xp.try_slice(1, t, t + kk - 1)?.try_copy()?;
        let u = super::silu_f32(&c.try_astype(Dtype::F32)?)?.try_astype(dt)?;
        let split = |s_lo: usize, n: usize, heads: usize, hd: usize| -> Result<Array> {
            u.try_slice(-1, s_lo, s_lo + n)?.try_reshape(&[1, t, heads, hd])
        };
        let qk = super::l2_normalize_f32(&split(0, 2 * nk, 2 * hk, dk)?.try_astype(Dtype::F32)?, 1e-6)?
            .try_binary(&la.qk_scale.on(dev), BinaryOp::Mul)?;
        let (q, k) = (qk.try_slice(2, 0, hk)?, qk.try_slice(2, hk, 2 * hk)?);
        let v = split(2 * nk, nv, hv, dv)?.try_astype(Dtype::F32)?;
        let beta = super::sigmoid_f32(&bl_s.try_astype(Dtype::F32)?)?.try_astype(dt)?.try_astype(Dtype::F32)?;
        let x = al_s.try_astype(Dtype::F32)?.try_binary(&la.dt_bias, BinaryOp::Add)?;
        let alpha = la.neg_a.try_binary(&super::softplus_f32(&x)?, BinaryOp::Mul)?.try_exp()?;
        let (s1, y, steps) = gdr_with_steps(&xp, kk, &q, &k, &v, &alpha, &beta, &st.s, t, capture_spec_steps)?;
        if capture_spec_steps && t > 1 {
            fallback_lazy.extend([xp, q, k, v, alpha, beta]);
        }
        let o = y.try_astype(dt)?;
        let ones = if la.ones.dtype() == dt {
            la.ones.clone()
        } else {
            Array::scalar(1.0, dev)?.try_astype(dt)?.try_broadcast_to(&[dv])?
        };
        let n = o.try_rms_norm(&ones, la.eps)?;
        let m = if la.norm_w.dtype() == Dtype::F32 {
            n.try_astype(Dtype::F32)?.try_binary(&la.norm_w, BinaryOp::Mul)?
        } else {
            n.try_binary(&la.norm_w, BinaryOp::Mul)?.try_astype(Dtype::F32)?
        };
        let zf = z_s.try_reshape(&[1, t, hv, dv])?.try_astype(Dtype::F32)?;
        let gate = if la.sigmoid_gate { super::sigmoid_f32(&zf)? } else { super::silu_f32(&zf)? };
        let g = m.try_binary(&gate, BinaryOp::Mul)?.try_astype(dt)?;
        let gt = match la.out_tiled.filter(|&k| k > 0 && hv.is_multiple_of(k) && lora[4].is_none()) {
            Some(hk_t) => g
                .try_reshape(&[1, t, hk_t, hv / hk_t, dv])?
                .try_transpose(&[0, 1, 3, 2, 4])?
                .try_contiguous()?,
            None => g,
        };
        posts.push(gt.try_reshape(&[1, t, nv])?);
        next_states.push(LinearState { conv: conv_next, s: s1 });
        all_steps.push(steps);
    }
    let post_refs: Vec<&Array> = posts.iter().collect();
    let post = Array::try_concatenate(&post_refs, 1)?;
    let out = match lora[4] {
        Some(_) => la.out_adapted(&post, 1, m_tot, lora[4], mm)?,
        None => la.out.forward_with(&post, mm)?,
    };
    Ok((out, next_states, all_steps, fallback_lazy))
}

impl super::GatedDeltaNet {
    #[allow(clippy::type_complexity)]
    pub(crate) fn batch_tokens_step(
        &self,
        h: &Array,
        slot_ranges: &[(usize, usize)],
        prev_states: &[Option<&LinearState>],
        lora: &[Option<&crate::lora::LoraLayer>; 5],
        mm: crate::MatmulImpl,
        capture_spec_steps: bool,
    ) -> Result<(Array, Vec<LinearState>, Vec<Vec<LinearState>>, Vec<Array>)> {
        gdn_batch_tokens_step(self, h, slot_ranges, prev_states, lora, mm, capture_spec_steps)
    }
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
