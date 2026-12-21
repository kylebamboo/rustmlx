//! Inkling 2 / Inkling 2 Loop forward execution (`docs/FP_CONTRACT_INKLING2.md` §§2–6):
//! relative-position + dynamic-sink GQA attention, 48-slot KV + shortconv state updates,
//! prelude-reset looped core passes with cross-pass message controllers, and coda output mixing.

use super::{
    Inkling2AttnKind, Inkling2Config, Inkling2Extra, Inkling2Layer, Inkling2LoopLayer,
    depth_mix_normed, l2_clip_f32, loop_control, norm_depth_block, shortconv_mode, tau_table,
    try_fast_rel_sink_attention, try_rel_sink_attention,
};
use crate::kvcache::KvCache;
use crate::linear::sigmoid_f32;
use crate::nn::LlamaModel;
use crate::qwen4::append_kv_4d;
use crate::{Array, BinaryOp, Dtype, Error, Result};

struct SlotState<'a> {
    cache: Option<&'a KvCache>,
    new_kv: Vec<Option<(Array, Array)>>,
    new_conv: Vec<Option<Array>>,
    offset: usize,
    off32: u32,
}

#[allow(clippy::too_many_arguments)]
fn run_layer(
    model: &LlamaModel,
    ink: &Inkling2Extra,
    cfg: &Inkling2Config,
    layer: &Inkling2Layer,
    il: usize,
    ip: usize,
    cur: &Array,
    blocks: &mut Vec<Array>,
    messages: Option<&Array>,
    loop_layer: Option<&Inkling2LoopLayer>,
    tau: &Array,
    state: &mut SlotState<'_>,
) -> Result<Array> {
    let c = &model.config;
    let &[b, t, d] = cur.shape() else {
        return Err(Error::Internal("run_layer expects [B, T, D]".into()));
    };
    let (dt, dev, mm) = (cur.dtype(), cur.device(), model.effective_matmul());
    let is_swa = cfg.is_swa[ip];
    let c_kv = c.num_kv_heads * c.head_dim;
    let k_hist = cfg.shortconv_l_cache - 1;

    // Unpack or zero-init the 4 shortconv histories for logical slot `il`.
    let (past_k, past_v, past_ap, past_fp) = match state.cache.and_then(|ca| ca.inkling2_conv.get(il).and_then(Option::as_ref)) {
        Some(prev) => (
            prev.try_slice(2, 0, c_kv)?,
            prev.try_slice(2, c_kv, 2 * c_kv)?,
            prev.try_slice(2, 2 * c_kv, 2 * c_kv + d)?,
            prev.try_slice(2, 2 * c_kv + d, 2 * c_kv + 2 * d)?,
        ),
        None => {
            let z0 = Array::scalar(0.0, dev)?;
            let z_kv = z0.try_broadcast_to(&[b, k_hist, c_kv])?;
            let z_d = z0.try_broadcast_to(&[b, k_hist, d])?;
            (z_kv.clone(), z_kv, z_d.clone(), z_d)
        }
    };

    let inp_sa = cur.clone();
    let mut cur_normed: Option<Array> = None;
    let mut inputs = match &layer.attn_res_query {
        None => [cur.clone(), cur.clone(), cur.clone()],
        Some(q_res) => {
            let cn = norm_depth_block(cur, &ink.unit_d)?;
            let mixed = depth_mix_normed(blocks, &cn, dt, q_res, mm)?; // [B, T, 1 or 3, D]
            cur_normed = Some(cn);
            if is_swa {
                let m0 = mixed.try_slice(2, 0, 1)?.try_reshape(&[b, t, d])?;
                [m0.clone(), m0.clone(), m0]
            } else {
                [
                    mixed.try_slice(2, 0, 1)?.try_reshape(&[b, t, d])?,
                    mixed.try_slice(2, 1, 2)?.try_reshape(&[b, t, d])?,
                    mixed.try_slice(2, 2, 3)?.try_reshape(&[b, t, d])?,
                ]
            }
        }
    };

    if let (Some(msgs), Some(ll)) = (messages, loop_layer) {
        for (j, inp) in inputs.iter_mut().enumerate() {
            let msg_j = msgs.try_slice(2, j, j + 1)?.try_reshape(&[b, t, d])?;
            *inp = loop_control(inp, &msg_j, &ll.ctrls[j], &ink.unit_d, mm)?;
        }
    }

    let (dyn_k, dyn_v) = match &layer.kind {
        Inkling2AttnKind::Swa { norm } => {
            if messages.is_some() {
                for inp in &mut inputs {
                    *inp = norm.forward(inp)?;
                }
            } else {
                let n0 = norm.forward(&inputs[0])?;
                inputs = [n0.clone(), n0.clone(), n0];
            }
            (None, None)
        }
        Inkling2AttnKind::Global { q_norm, k_norm, v_norm, k_conv_proj, v_conv_proj } => {
            inputs[0] = q_norm.forward(&inputs[0])?;
            inputs[1] = k_norm.forward(&inputs[1])?;
            inputs[2] = v_norm.forward(&inputs[2])?;
            let dk = k_conv_proj
                .forward_with(&inputs[1], mm)?
                .try_astype(Dtype::F32)?
                .try_reshape(&[b, t, c.num_kv_heads, cfg.shortconv_l_cache])?;
            let dv = v_conv_proj
                .forward_with(&inputs[2], mm)?
                .try_astype(Dtype::F32)?
                .try_reshape(&[b, t, c.num_kv_heads, cfg.shortconv_l_cache])?;
            (Some(dk), Some(dv))
        }
    };

    // Self-attention: [Q, R, sink, gate] share `inputs[0]`; physical layer `ip` owns any adapter.
    use crate::lora::Module as M;
    let lora_ad = model.active_adapter();
    let lora = |m: M| lora_ad.get(ip, m);
    let qrsg = layer.q_rel_sink_gate.forward_with(&inputs[0], mm)?;
    let [q0, r_raw, sink_raw, g0] = qrsg.as_slice() else {
        return Err(Error::Internal("q_rel_sink_gate yields four outputs".into()));
    };
    let qg = crate::lora::adapt_all(vec![q0.clone(), g0.clone()], &inputs[0], &[lora(M::Q), lora(M::AttnGate)])?;
    let [q_raw, gate_raw] = qg.as_slice() else {
        return Err(Error::Internal("inkling2 q/gate adapt yields two outputs".into()));
    };
    let k_lin = crate::lora::linear_adapted(&layer.k_proj, &inputs[1], lora(M::K), mm)?;
    let v_lin = crate::lora::linear_adapted(&layer.v_proj, &inputs[2], lora(M::V), mm)?;
    let fast_sc = model.exec_mode == crate::ExecMode::Fast;
    let (k_conv, next_k) = shortconv_mode(&past_k, &k_lin, &layer.k_conv, dyn_k.as_ref(), fast_sc)?;
    let (v_conv, next_v) = shortconv_mode(&past_v, &v_lin, &layer.v_conv, dyn_v.as_ref(), fast_sc)?;

    let mut q32 = l2_clip_f32(
        &q_raw.try_reshape(&[b, t, c.num_heads, c.head_dim])?.try_astype(Dtype::F32)?,
        Some(&layer.q_clip),
        cfg.qk_clip,
    )?;
    let k32 = l2_clip_f32(
        &k_conv.try_reshape(&[b, t, c.num_kv_heads, c.head_dim])?.try_astype(Dtype::F32)?,
        None,
        cfg.qk_clip,
    )?;
    let v32 = v_conv
        .try_reshape(&[b, t, c.num_kv_heads, c.head_dim])?
        .try_astype(Dtype::F32)?
        .try_rms_norm(&ink.unit_hd, c.rms_norm_eps)?;
    let mut r32 = l2_clip_f32(
        &r_raw.try_reshape(&[b, t, c.num_heads, cfg.relative_length])?.try_astype(Dtype::F32)?,
        Some(&layer.rel_clip),
        cfg.relative_clip,
    )?;

    if !is_swa {
        q32 = q32.try_binary(tau, BinaryOp::Mul)?;
        r32 = r32.try_binary(tau, BinaryOp::Mul)?;
    }

    let q_heads = q32.try_astype(dt)?.try_transpose(&[0, 2, 1, 3])?;
    let k_heads = k32.try_astype(dt)?.try_transpose(&[0, 2, 1, 3])?;
    let v_heads = v32.try_astype(dt)?.try_transpose(&[0, 2, 1, 3])?;

    let r_heads = r32.try_transpose(&[0, 2, 1, 3])?; // [B, H, T, D_rel]
    let sinks = sink_raw.try_astype(Dtype::F32)?.try_reshape(&[b, t, c.num_heads])?.try_transpose(&[0, 2, 1])?.try_reshape(&[b, c.num_heads, t, 1])?;
    let rel_table = mm
        .matmul(&r_heads, &layer.rel_bias_padded.try_transpose(&[1, 0])?)?
        .try_binary(&sinks, BinaryOp::Sub)?; // [B, H, T, E_layer + 1]

    let (window, extent) = if is_swa {
        let w32 = u32::try_from(cfg.sliding_window).map_err(|_| Error::Unsupported("sliding_window exceeds u32".into()))?;
        (w32, cfg.sliding_window)
    } else {
        (0, cfg.relative_extent)
    };
    // Decode (t <= 4) takes the split-K rel-sink kernel; prefill (t >= 16) takes Flash prefill;
    // 5..15 keeps the differentiable exact prim (matching gpt_oss.rs).
    let use_fast_rel = model.exec_mode == crate::ExecMode::Fast && (t <= 4 || t >= 16);
    let attn_ctx = match state.cache {
        None => {
            if use_fast_rel {
                try_fast_rel_sink_attention(&q_heads, &k_heads, &v_heads, &rel_table, t, state.off32, window, extent)?
            } else {
                try_rel_sink_attention(&q_heads, &k_heads, &v_heads, &rel_table, t, state.off32, window, extent)?
            }
        }
        Some(ca) => {
            let need = state.offset + t;
            let target = ca.rows_at(need);
            let (kn, vn) = (ca.store_rows(&k_heads)?, ca.store_rows(&v_heads)?);
            let (pk, pv) = ca.stores(il).map_or((None, None), |(ak, av)| (Some(ak), Some(av)));
            let (kb, vb) = (append_kv_4d(pk, &kn, state.offset, target)?, append_kv_4d(pv, &vn, state.offset, target)?);
            let o = if use_fast_rel {
                try_fast_rel_sink_attention(&q_heads, &kb, &vb, &rel_table, need, state.off32, window, extent)?
            } else {
                try_rel_sink_attention(&q_heads, &kb, &vb, &rel_table, need, state.off32, window, extent)?
            };
            state.new_kv[il] = Some((kb, vb));
            o
        }
    };

    let attn_flat = attn_ctx.try_transpose(&[0, 2, 1, 3])?.try_reshape(&[b, t, c.num_heads * c.head_dim])?;
    let gate_sig = sigmoid_f32(&gate_raw.try_astype(Dtype::F32)?)?.try_astype(dt)?;
    let gated_attn = attn_flat.try_binary(&gate_sig, BinaryOp::Mul)?;
    let o_lin = crate::lora::linear_adapted(&layer.o_proj, &gated_attn, lora(M::O), mm)?;
    let (attn_out, next_ap) = shortconv_mode(&past_ap, &o_lin, &layer.attn_post_conv, None, fast_sc)?;

    // Block attention residual boundary vs intra-block residual (`inkling2.cpp:405-410`).
    let ffn_inp = if ip.is_multiple_of(cfg.attn_res_block_size) {
        let nb = match cur_normed {
            Some(cn) => cn,
            None => norm_depth_block(&inp_sa, &ink.unit_d)?,
        };
        blocks.push(nb);
        attn_out
    } else {
        inp_sa.try_binary(&attn_out, BinaryOp::Add)?
    };

    // MoE FFN with depth mix, optional cross-pass controller `LOOP_CTRL_FFN = 3`, and post-conv.
    let ffn_normed = norm_depth_block(&ffn_inp, &ink.unit_d)?;
    let mut h_ffn = depth_mix_normed(blocks, &ffn_normed, dt, &layer.ffn_res_query, mm)?.try_reshape(&[b, t, d])?;
    if let (Some(msgs), Some(ll)) = (messages, loop_layer) {
        let msg_ffn = msgs.try_slice(2, 3, 4)?.try_reshape(&[b, t, d])?;
        h_ffn = loop_control(&h_ffn, &msg_ffn, &ll.ctrls[3], &ink.unit_d, mm)?;
    }
    let h_ffn = layer.ffn_norm.forward(&h_ffn)?;
    let moe_out = layer.moe.forward_adapted_with(&h_ffn, [lora(M::Gate), lora(M::Up), lora(M::Down)], mm)?;
    let (ffn_out, next_fp) = shortconv_mode(&past_fp, &moe_out, &layer.ffn_post_conv, None, fast_sc)?;

    if state.cache.is_some() {
        state.new_conv[il] = Some(Array::try_concatenate(&[&next_k, &next_v, &next_ap, &next_fp], 2)?);
    }

    ffn_inp.try_binary(&ffn_out, BinaryOp::Add)
}

/// Run the Inkling 2 / Inkling 2 Loop decoder up to the pre-`output_norm` hidden state (`[b*T, D]`).
pub fn forward_hidden(
    model: &LlamaModel,
    ink: &Inkling2Extra,
    tokens: &[u32],
    b: usize,
    cache: Option<&mut KvCache>,
) -> Result<Array> {
    let c = &model.config;
    let cfg = &ink.config;
    if model.steer.is_some() {
        return Err(Error::Unsupported("residual-stream steering is not yet supported on Inkling 2 looped models".into()));
    }
    if cache.as_deref().is_some_and(|ca| ca.poisoned) {
        return Err(Error::Unsupported("this KV cache was left inconsistent by a failed forward whose rollback also failed: start a new cache".into()));
    }
    if cache.as_deref().is_some_and(|ca| ca.config().window.is_some() || ca.config().quant.is_some()) {
        return Err(Error::Unsupported("Inkling 2 relative-sink attention does not support --kv-window or --kv-quant cache overrides".into()));
    }
    if let Some(&bad) = tokens.iter().find(|&&id| id as usize >= cfg.vocab_size_unpadded) {
        return Err(Error::InvalidArgument(format!(
            "token id {bad} >= unpadded vocabulary size {}",
            cfg.vocab_size_unpadded
        )));
    }
    let t = tokens.len() / b;
    let n_slots = cfg.cache_slots();
    let offset = cache.as_deref().map_or(0, KvCache::len);
    let off32 = u32::try_from(offset).map_err(|_| Error::Unsupported("context beyond 2^32 tokens".into()))?;
    let dev = model.device;
    let tau = tau_table(off32, t, cfg.log_scale_floor, cfg.log_scale_alpha, dev)?;

    let mut cur = ink.tok_norm.forward(&model.embed.forward(tokens, dev)?.try_reshape(&[b, t, c.hidden_size])?)?;
    let mut blocks: Vec<Array> = Vec::new();
    let mut state = SlotState {
        cache: cache.as_deref(),
        new_kv: (0..n_slots).map(|_| None).collect(),
        new_conv: (0..n_slots).map(|_| None).collect(),
        offset,
        off32,
    };

    let n_phys = ink.layers.len();
    match &cfg.loop_cfg {
        None => {
            for (ip, layer) in ink.layers.iter().enumerate() {
                cur = run_layer(model, ink, cfg, layer, ip, ip, &cur, &mut blocks, None, None, &tau, &mut state)?;
            }
        }
        Some(lp) => {
            for ip in 0..lp.core_start {
                cur = run_layer(model, ink, cfg, &ink.layers[ip], ip, ip, &cur, &mut blocks, None, None, &tau, &mut state)?;
            }
            let prelude = cur.clone();
            let prelude_blocks = blocks.clone();
            let core_len = lp.core_end - lp.core_start;

            for pass in 0..lp.num_passes {
                let prev_bank = if pass > 0 {
                    let bank = blocks[prelude_blocks.len() + 1..].to_vec();
                    let bank_out_normed = norm_depth_block(&cur, &ink.unit_d)?;
                    let bank_dt = cur.dtype();
                    cur = prelude.clone();
                    blocks = prelude_blocks.clone();
                    Some((bank, bank_out_normed, bank_dt))
                } else {
                    None
                };

                for ip in lp.core_start..lp.core_end {
                    let il = if pass == 0 { ip } else { n_phys + (pass - 1) * core_len + (ip - lp.core_start) };
                    if let Some((bank, bank_out_normed, bank_dt)) = &prev_bank {
                        let ll = &ink.loop_layers[ip - lp.core_start];
                        let msgs = depth_mix_normed(bank, bank_out_normed, *bank_dt, &ll.msg_query, model.effective_matmul())?;
                        cur = run_layer(
                            model,
                            ink,
                            cfg,
                            &ink.layers[ip],
                            il,
                            ip,
                            &cur,
                            &mut blocks,
                            Some(&msgs),
                            Some(ll),
                            &tau,
                            &mut state,
                        )?;
                    } else {
                        cur = run_layer(model, ink, cfg, &ink.layers[ip], il, ip, &cur, &mut blocks, None, None, &tau, &mut state)?;
                    }
                }
            }

            for ip in lp.core_end..n_phys {
                cur = run_layer(model, ink, cfg, &ink.layers[ip], ip, ip, &cur, &mut blocks, None, None, &tau, &mut state)?;
            }
        }
    }

    let out_normed = norm_depth_block(&cur, &ink.unit_d)?;
    let out = depth_mix_normed(&blocks, &out_normed, cur.dtype(), &ink.output_res_query, model.effective_matmul())?
        .try_reshape(&[b * t, c.hidden_size])?;
    let SlotState { new_kv, new_conv, .. } = state;
    if let Some(ca) = cache {
        ca.commit_inkling2(new_kv, new_conv, t);
    }
    Ok(out)
}
