//! Ragged `B > 1` batched multi-token forward for Gemma 4 (`gemma4`, e.g. `gemma-4-26B-A4B-it`
//! parallel Dense + 128E MoE and `gemma-4-31B-it` dense) models (`docs/FP_CONTRACT_GEMMA4.md`).
//!
//! Batches all weight-heavy projections (`input_norm`, `a.qkv`, hoisted `q_norm`/`k_norm`/unit
//! `v_norm`, batched RoPE, `a.o`, `post_attn_norm`, dense GeGLU MLP, parallel 128E GeGLU MoE,
//! `layer_output_scale`, and `lm_head` + `final_logit_softcapping`) across `[1, M_tot, D]` so
//! every model weight is read **once** across all `B` slots, while running heterogeneous 5:1 SWA /
//! global `k_eq_v` attention (`D = 256 / 512`) independently at each slot's arbitrary context offset
//! (`0-ULP` identical to `B` independent `forward()` calls under `ExecMode::Exact`). The active LoRA
//! adapter (shared by every slot of the call) adapts `q/k/v/o` and the dense MLP as in the
//! single-slot forward.

use super::{Gemma4Extra, geglu, run_gemma4_moe};
use crate::kvcache::KvCache;
use crate::llama4::scaled_tables_with_freqs;
use crate::nn::{FeedForward, LlamaModel, Mixer};
use crate::{Array, BinaryOp, Dtype, Error, Result};

struct Gemma4SlotSpan {
    lo: usize,
    hi: usize,
    m: usize,
}

/// Ragged `B >= 1` batched multi-token forward for Gemma 4 models. When `all_rows_per_slot` is
/// provided and `flags[s]` is `false`, slices hidden states to the last row of slot `s` before
/// `norm + lm_head`.
pub(crate) fn forward_batch_tokens_selected(
    model: &LlamaModel,
    g4: &Gemma4Extra,
    slot_tokens: &[&[u32]],
    caches: &mut [&mut KvCache],
    all_rows_per_slot: Option<&[bool]>,
) -> Result<Array> {
    let b = slot_tokens.len();
    if b == 0 || b != caches.len() {
        return Err(Error::InvalidArgument(format!(
            "Gemma4 forward_batch_tokens: slot_tokens ({b}) must be non-empty and match caches ({})",
            caches.len()
        )));
    }
    if model.steer.is_some() {
        return Err(Error::Unsupported("residual steering on Gemma 4 batched decode is not supported".into()));
    }
    let n = model.layers.len();
    if g4.layers.len() != n || g4.config.is_swa.len() != n {
        return Err(Error::Internal("Gemma 4 layer metadata length mismatch".into()));
    }
    let has_swa = g4.config.is_swa.iter().any(|&s| s);
    let has_glo = g4.config.is_swa.iter().any(|&s| !s);
    let any_large_hd = g4.config.head_dim_swa > 256 || g4.config.head_dim_global > 256;
    let swa_w = u32::try_from(g4.config.sliding_window)
        .map_err(|_| Error::Unsupported("Gemma 4 sliding_window beyond u32".into()))?;

    let mut m_tot = 0usize;
    for (s, (toks, ca)) in slot_tokens.iter().zip(caches.iter()).enumerate() {
        if toks.is_empty() {
            return Err(Error::InvalidArgument(format!("Gemma4 forward_batch_tokens: slot[{s}] has 0 tokens")));
        }
        m_tot += toks.len();
        if ca.poisoned {
            return Err(Error::Unsupported(
                "this KV cache was left inconsistent by a failed forward whose rollback also failed: start a new cache".into(),
            ));
        }
        if ca.num_layers() != n {
            return Err(Error::InvalidArgument(format!(
                "Gemma4 forward_batch_tokens: cache[{s}] has {} layers, model has {n}",
                ca.num_layers()
            )));
        }
        if (has_swa || any_large_hd) && (ca.config().window.is_some() || ca.config().quant.is_some()) {
            return Err(Error::Unsupported(
                "Gemma 4 heterogeneous SWA / D=512 attention does not support external sliding-window or quantised KV cache modes".into(),
            ));
        }
    }

    let (c, dev) = (&model.config, model.device);
    let mm = model.effective_matmul();
    let fast = model.exec_mode == crate::ExecMode::Fast;
    let add = |a: &Array, rhs: &Array| a.try_binary(rhs, BinaryOp::Add);

    let mut slots = Vec::with_capacity(b);
    let mut flat_tokens = Vec::with_capacity(m_tot);
    let (mut cos_swa_v, mut sin_swa_v) = (Vec::with_capacity(b), Vec::with_capacity(b));
    let (mut cos_glo_v, mut sin_glo_v) = (Vec::with_capacity(b), Vec::with_capacity(b));
    let mut cursor = 0usize;
    for (&toks, ca) in slot_tokens.iter().zip(caches.iter()) {
        let m = toks.len();
        let off = ca.len();
        let off32 = u32::try_from(off).map_err(|_| Error::Unsupported("context beyond 2^32 tokens".into()))?;
        let _ = u32::try_from(off + m).map_err(|_| Error::Unsupported("context beyond 2^32 tokens".into()))?;
        let end = (off + m) as u64;
        if has_swa {
            let (c_s, s_s) = crate::rope::scaled_tables(
                off32, m, g4.config.head_dim_swa, g4.config.rope_freq_base_swa, &c.rope_scaling, end, dev,
            )?;
            cos_swa_v.push(c_s);
            sin_swa_v.push(s_s);
        }
        if has_glo {
            let (c_g, s_g) = scaled_tables_with_freqs(
                off32, m, g4.config.head_dim_global, g4.config.rope_freq_base_global,
                &c.rope_scaling, g4.rope_freqs_global.as_deref(), end, dev,
            )?;
            cos_glo_v.push(c_g);
            sin_glo_v.push(s_g);
        }
        slots.push(Gemma4SlotSpan { lo: cursor, hi: cursor + m, m });
        flat_tokens.extend_from_slice(toks);
        cursor += m;
    }
    let rope_swa_all = if has_swa {
        let cs: Vec<&Array> = cos_swa_v.iter().collect();
        let ss: Vec<&Array> = sin_swa_v.iter().collect();
        Some((Array::try_concatenate(&cs, 0)?, Array::try_concatenate(&ss, 0)?))
    } else {
        None
    };
    let rope_glo_all = if has_glo {
        let cs: Vec<&Array> = cos_glo_v.iter().collect();
        let ss: Vec<&Array> = sin_glo_v.iter().collect();
        Some((Array::try_concatenate(&cs, 0)?, Array::try_concatenate(&ss, 0)?))
    } else {
        None
    };

    // Post-embedding sqrt(D) scaling (docs/FP_CONTRACT_GEMMA4.md §2.2)
    if flat_tokens.iter().any(|&t| crate::vision::media::is_media(t)) {
        return Err(Error::Unsupported("Gemma 4 image tokens run in the single-sequence forward (non-causal image block)".into()));
    }
    let emb = model.embed.forward(&flat_tokens, dev)?.try_reshape(&[1, m_tot, c.hidden_size])?;
    let dt = emb.dtype();
    let sqrt_d = reference::ops::sqrt(c.hidden_size as f32);
    let mut x = emb
        .try_astype(Dtype::F32)?
        .try_binary(&Array::scalar(sqrt_d, dev)?, BinaryOp::Mul)?
        .try_astype(dt)?;

    let unit_v_swa = Array::scalar(1.0, dev)?.try_astype(dt)?.try_broadcast_to(&[g4.config.head_dim_swa])?;
    let unit_v_glo = Array::scalar(1.0, dev)?.try_astype(dt)?.try_broadcast_to(&[g4.config.head_dim_global])?;
    let unit_d_f32 = Array::scalar(1.0, dev)?.try_broadcast_to(&[c.hidden_size])?;
    let inv_sqrt_d = Array::scalar(reference::ops::div(1.0, sqrt_d), dev)?;

    let mut new_kv: Vec<Vec<Option<(Array, Array)>>> = (0..b).map(|_| Vec::with_capacity(n)).collect();

    for (i, (layer, gl)) in model.layers.iter().zip(&g4.layers).enumerate() {
        let Mixer::Attention(a) = &layer.mixer else {
            return Err(Error::Internal("Gemma 4 layer has non-attention mixer".into()));
        };
        let lora_ad = model.active_adapter();
        let lora = |m: crate::lora::Module| lora_ad.get(i, m);
        use crate::lora::Module as M;
        let (hd, hkv) = (gl.head_dim, gl.num_kv_heads);
        let h_in = layer.input_norm.forward(&x)?;

        let (yq, yk, yv) = if gl.has_v_proj {
            let qkv = crate::lora::adapt_all(a.qkv.forward_with(&h_in, mm)?, &h_in, &[lora(M::Q), lora(M::K), lora(M::V)])?;
            let [yq, yk, yv] = qkv.as_slice() else {
                return Err(Error::Internal("SWA qkv yields three outputs".into()));
            };
            (yq.clone(), yk.clone(), yv.clone())
        } else {
            let qk = crate::lora::adapt_all(a.qkv.forward_with(&h_in, mm)?, &h_in, &[lora(M::Q), lora(M::K)])?;
            let [yq, yk] = qk.as_slice() else {
                return Err(Error::Internal("k_eq_v qk yields two outputs".into()));
            };
            (yq.clone(), yk.clone(), yk.clone())
        };

        let q_norm = a.q_norm.as_ref().ok_or_else(|| Error::Internal("Gemma 4 missing q_norm".into()))?;
        let k_norm = a.k_norm.as_ref().ok_or_else(|| Error::Internal("Gemma 4 missing k_norm".into()))?;
        let is_swa = g4.config.is_swa[i];
        let unit_v = if is_swa { &unit_v_swa } else { &unit_v_glo };

        // Hoist Q/K/V norms and batched RoPE across all M_tot tokens once (0-ULP identical).
        let (cos_all, sin_all) = if is_swa {
            rope_swa_all.as_ref().ok_or_else(|| Error::Internal("missing SWA RoPE tables".into()))?
        } else {
            rope_glo_all.as_ref().ok_or_else(|| Error::Internal("missing global RoPE tables".into()))?
        };
        let q_all = q_norm
            .forward(&yq.try_reshape(&[1, m_tot, c.num_heads, hd])?)?
            .try_transpose(&[0, 2, 1, 3])?
            .try_rope(cos_all, sin_all, false)?;
        let k_all = k_norm
            .forward(&yk.try_reshape(&[1, m_tot, hkv, hd])?)?
            .try_transpose(&[0, 2, 1, 3])?
            .try_rope(cos_all, sin_all, false)?;
        let v_all = yv
            .try_reshape(&[1, m_tot, hkv, hd])?
            .try_rms_norm(unit_v, c.rms_norm_eps)?
            .try_transpose(&[0, 2, 1, 3])?;

        let window = if is_swa { swa_w } else { 0 };
        let first_store_dt = caches[0].config().store_dtype;
        let use_batched_decode = fast
            && dev == crate::Device::Gpu
            && (2..=crate::eval::fast_attn_batch::MAX_FLASH_DECODE_BATCH).contains(&b)
            && matches!(hd, 64 | 128 | 256 | 512)
            && caches.iter().all(|ca| {
                ca.config().window.is_none()
                    && ca.config().quant.is_none()
                    && ca.config().store_dtype == first_store_dt
            })
            && slots.iter().all(|sl| sl.m <= crate::eval::fast_attn::T1_DECODE_SPLITK_MAX_TQ);
        let o = if use_batched_decode {
            crate::alloc::clear_prefill_scratch();
            let mut ks = Vec::with_capacity(b);
            let mut vs = Vec::with_capacity(b);
            let mut meta_u32 = Vec::with_capacity(m_tot * 4);
            let mut max_vis = 0u32;
            for (s, (ca, sl)) in caches.iter().zip(&slots).enumerate() {
                let k_s = k_all.try_slice(2, sl.lo, sl.hi)?;
                let v_s = v_all.try_slice(2, sl.lo, sl.hi)?;
                let (kb, vb) = ca.append_kv_raw(i, &k_s, &v_s)?;
                let off = ca.len();
                for q_i in 0..sl.m {
                    let k_end = (off + q_i + 1) as u32;
                    let k_start = if window > 0 && k_end > window { k_end - window } else { 0 };
                    max_vis = max_vis.max(k_end - k_start);
                    meta_u32.extend_from_slice(&[s as u32, 0, k_start, k_end]);
                }
                new_kv[s].push(Some((kb.clone(), vb.clone())));
                ks.push(kb);
                vs.push(vb);
            }
            let meta = Array::from_indices(&meta_u32, &[m_tot, 4], dev)?;
            Array::try_fast_flash_decode_batch(&q_all, &meta, &ks, &vs, 1.0, max_vis)?
        } else {
            let mut slot_outs = Vec::with_capacity(b);
            for (s, (ca, sl)) in caches.iter().zip(&slots).enumerate() {
                let q_s = q_all.try_slice(2, sl.lo, sl.hi)?;
                let k_s = k_all.try_slice(2, sl.lo, sl.hi)?;
                let v_s = v_all.try_slice(2, sl.lo, sl.hi)?;
                let (o_s, kv_s) = ca.attend_window_mode(i, &q_s, &k_s, &v_s, 1.0, window, model.attn_impl, fast)?;
                new_kv[s].push(Some(kv_s));
                slot_outs.push(o_s.try_transpose(&[0, 2, 1, 3])?.try_reshape(&[1, sl.m, c.num_heads * hd])?);
            }
            let o_refs: Vec<&Array> = slot_outs.iter().collect();
            Array::try_concatenate(&o_refs, 1)?
        };
        let yo = crate::lora::linear_adapted(&a.o, &o, lora(M::O), mm)?;
        let u = add(&x, &gl.post_attn_norm.forward(&yo)?)?;

        // Batched dense GeGLU branch (Block.mlp)
        let FeedForward::Dense(mlp) = &layer.mlp else {
            return Err(Error::Internal("Gemma 4 Block.mlp must be Dense".into()));
        };
        let h_mlp = layer.post_attn_norm.forward(&u)?;
        let act_mlp = if lora(M::Gate).is_none()
            && lora(M::Up).is_none()
            && let Some(fused) = mlp.gate_up.try_fast_gguf_act(&h_mlp, true, mm)?
        {
            fused
        } else {
            let gu = crate::lora::adapt_all(mlp.gate_up.forward_with(&h_mlp, mm)?, &h_mlp, &[lora(M::Gate), lora(M::Up)])?;
            let [yg, yu] = gu.as_slice() else {
                return Err(Error::Internal("gate_up yields two outputs".into()));
            };
            geglu(yg, yu)?
        };
        let yd_mlp = crate::lora::linear_adapted(&mlp.down, &act_mlp, lora(M::Down), mm)?;

        // Batched parallel MoE branch (reads router + expert weights once across all M_tot tokens)
        let y_ffn = match &gl.moe {
            None => gl.post_ffn_norm.forward(&yd_mlp)?,
            Some(moe) => {
                let y1 = moe.post_ffw_norm_1.forward(&yd_mlp)?;
                let y2 = run_gemma4_moe(
                    moe, &u, m_tot, c.hidden_size, c.rms_norm_eps,
                    g4.config.num_experts_per_tok, &unit_d_f32, &inv_sqrt_d, mm,
                )?;
                gl.post_ffn_norm.forward(&add(&y1, &y2)?)?
            }
        };

        let mut z = add(&u, &y_ffn)?;
        if let Some(ls) = &gl.layer_output_scale {
            z = z.try_astype(Dtype::F32)?.try_binary(ls, BinaryOp::Mul)?.try_astype(dt)?;
        }
        x = z;
    }

    // Compute final norm + lm_head + final_logit_softcapping BEFORE committing any cache (atomic).
    // When `all_rows_per_slot` is provided, slice to only the requested rows before `lm_head`
    // (saves ~1 GiB of unused 262k-vocab logits when piggybacking a prefill chunk!).
    let (head_in, logits_rows) = match all_rows_per_slot {
        Some(flags) => {
            if flags.len() != b {
                return Err(Error::InvalidArgument(format!(
                    "Gemma4 forward_batch_tokens_selected: flags len {} != b ({b})",
                    flags.len()
                )));
            }
            if flags.iter().zip(&slots).any(|(&all, sl)| !all && sl.m > 1) {
                let mut parts = Vec::with_capacity(b);
                let mut n_rows = 0usize;
                for (&all, sl) in flags.iter().zip(&slots) {
                    if all || sl.m == 1 {
                        parts.push(x.try_slice(1, sl.lo, sl.hi)?);
                        n_rows += sl.m;
                    } else {
                        parts.push(x.try_slice(1, sl.hi - 1, sl.hi)?);
                        n_rows += 1;
                    }
                }
                let refs: Vec<&Array> = parts.iter().collect();
                (Array::try_concatenate(&refs, 1)?, n_rows)
            } else {
                (x, m_tot)
            }
        }
        None => (x, m_tot),
    };
    let logits = model.logits_from_hidden(&head_in.try_reshape(&[logits_rows, c.hidden_size])?)?;
    for ((ca, kv), sl) in caches.iter_mut().zip(new_kv).zip(&slots) {
        ca.commit(kv, vec![None; n], sl.m);
    }
    Ok(logits)
}
