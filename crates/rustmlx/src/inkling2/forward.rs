//! Inkling 2 / Inkling 2 Loop forward execution (`docs/FP_CONTRACT_INKLING2.md` §§2–6):
//! relative-position + dynamic-sink GQA attention, 48-slot KV + shortconv state updates,
//! prelude-reset looped core passes with cross-pass message controllers, and coda output mixing.

use super::{
    Inkling2AttnKind, Inkling2Config, Inkling2Extra, Inkling2Layer, Inkling2LoopLayer, depth_mix,
    l2_clip_f32, loop_control, shortconv, tau_table,
};
use crate::kvcache::KvCache;
use crate::linear::sigmoid_f32;
use crate::nn::LlamaModel;
use crate::qwen4::append_kv_4d;
use crate::{Array, BinaryOp, Device, Dtype, Error, MatmulImpl, Result};

/// Query-row tile size for [`rel_sink_gqa_attention`]: rows are independent, so tiling changes
/// zero bits while bounding `[B, H, tile, T_kv + 1]` `f32` score/softmax temporaries.
pub(crate) const ATTN_Q_TILE: usize = 128;

/// Precomputed per-tile relative-distance bucket indices (`[1, 1, sub_q, T_kv]` `u32`) and
/// causal/SWA additive visibility mask (`[1, 1, 1, sub_q, T_kv]` `f32`: `0.0` visible, `-inf` masked).
struct RelPosTile {
    q_start: usize,
    sub_q: usize,
    buckets: Array,
    vis_mask: Array,
}

/// Shared SWA and global relative-position / mask tiles for all 48 layer visits of one forward call.
struct CallTables {
    tau: Array,
    swa_tiles: Vec<RelPosTile>,
    global_tiles: Vec<RelPosTile>,
}

fn build_rel_tiles(
    offset: usize,
    tq: usize,
    tk: usize,
    extent: usize,
    window: Option<usize>,
    dev: Device,
) -> Result<Vec<RelPosTile>> {
    let mut tiles = Vec::with_capacity(tq.div_ceil(ATTN_Q_TILE));
    let mut q0 = 0;
    while q0 < tq {
        let sub_q = (tq - q0).min(ATTN_Q_TILE);
        let mut buckets = vec![0u32; sub_q * tk];
        let mut mask = vec![f32::NEG_INFINITY; sub_q * tk];
        let ext_u32 = u32::try_from(extent).map_err(|_| Error::Unsupported("relative_extent exceeds u32".into()))?;
        for qi in 0..sub_q {
            let pq = offset + q0 + qi;
            for pk in 0..tk {
                if pk <= pq {
                    let dist = pq - pk;
                    let visible = window.is_none_or(|w| dist < w);
                    if visible {
                        mask[qi * tk + pk] = 0.0;
                    }
                    buckets[qi * tk + pk] = if dist < extent { dist as u32 } else { ext_u32 };
                } else {
                    buckets[qi * tk + pk] = ext_u32;
                }
            }
        }
        tiles.push(RelPosTile {
            q_start: q0,
            sub_q,
            buckets: Array::from_indices(&buckets, &[1, 1, sub_q, tk], dev)?,
            vis_mask: Array::from_slice(&mask, &[1, 1, 1, sub_q, tk], dev)?,
        });
        q0 += sub_q;
    }
    Ok(tiles)
}

/// Relative-position + per-query dynamic-sink GQA attention (`docs/FP_CONTRACT_INKLING2.md` §2.3).
fn rel_sink_gqa_attention(
    q: &Array,
    k: &Array,
    v: &Array,
    rel_table: &Array,
    tiles: &[RelPosTile],
    mm: MatmulImpl,
) -> Result<Array> {
    let (&[b, h, _tq, d], &[bk, hkv, tk, dk]) = (q.shape(), k.shape()) else {
        return Err(Error::InvalidArgument("rel_sink_gqa_attention expects 4-D Q/K/V".into()));
    };
    if bk != b || dk != d || v.shape() != [b, hkv, tk, d] || h == 0 || hkv == 0 || !h.is_multiple_of(hkv) {
        return Err(Error::InvalidArgument("rel_sink_gqa_attention Q/K/V shape mismatch".into()));
    }
    let gq = h / hkv;
    let (dt, dev) = (q.dtype(), q.device());
    let k5t = k.try_reshape(&[b, hkv, 1, tk, d])?.try_transpose(&[0, 1, 2, 4, 3])?;
    let v5 = v.try_reshape(&[b, hkv, 1, tk, d])?;
    let scale = Array::scalar(reference::ops::rsqrt(d as f32), dev)?;
    let zero_sink = Array::scalar(0.0, dev)?;

    let mut outs = Vec::with_capacity(tiles.len());
    for tile in tiles {
        let sq = tile.sub_q;
        let q_sub = q.try_slice(2, tile.q_start, tile.q_start + sq)?.try_reshape(&[b, hkv, gq, sq, d])?;
        let qk = mm.matmul(&q_sub, &k5t)?.try_astype(Dtype::F32)?.try_binary(&scale, BinaryOp::Mul)?;

        let rt_sub = rel_table.try_slice(2, tile.q_start, tile.q_start + sq)?;
        let b_idx = tile.buckets.try_broadcast_to(&[b, h, sq, tk])?;
        let rel_b = rt_sub.try_gather_last(&b_idx)?.try_reshape(&[b, hkv, gq, sq, tk])?;

        let scores = qk.try_binary(&rel_b, BinaryOp::Add)?.try_binary(&tile.vis_mask, BinaryOp::Add)?;
        let sink_col = zero_sink.try_broadcast_to(&[b, hkv, gq, sq, 1])?;
        let scores_with_sink = Array::try_concatenate(&[&sink_col, &scores], -1)?;
        let probs = scores_with_sink.try_softmax(-1)?.try_slice(-1, 1, tk + 1)?.try_astype(dt)?;
        let ctx = mm.matmul(&probs, &v5)?.try_reshape(&[b, h, sq, d])?;
        outs.push(ctx);
    }
    if outs.len() == 1 {
        Ok(outs.swap_remove(0))
    } else {
        let refs: Vec<&Array> = outs.iter().collect();
        Array::try_concatenate(&refs, 2)
    }
}

struct SlotState<'a> {
    cache: Option<&'a KvCache>,
    new_kv: Vec<Option<(Array, Array)>>,
    new_conv: Vec<Option<Array>>,
    offset: usize,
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
    tables: &CallTables,
    state: &mut SlotState<'_>,
) -> Result<Array> {
    let c = &model.config;
    let &[b, t, d] = cur.shape() else {
        return Err(Error::Internal("run_layer expects [B, T, D]".into()));
    };
    let (dt, dev, mm) = (cur.dtype(), cur.device(), model.matmul_impl);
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
    let mut inputs = match &layer.attn_res_query {
        None => [cur.clone(), cur.clone(), cur.clone()],
        Some(q_res) => {
            let mixed = depth_mix(blocks, cur, q_res, &ink.unit_d, mm)?; // [B, T, 1 or 3, D]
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
    let lora = |m: M| model.adapter.as_ref().and_then(|ad| ad.get(ip, m));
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
    let (k_conv, next_k) = shortconv(&past_k, &k_lin, &layer.k_conv, dyn_k.as_ref())?;
    let (v_conv, next_v) = shortconv(&past_v, &v_lin, &layer.v_conv, dyn_v.as_ref())?;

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
        q32 = q32.try_binary(&tables.tau, BinaryOp::Mul)?;
        r32 = r32.try_binary(&tables.tau, BinaryOp::Mul)?;
    }

    let q_heads = q32.try_astype(dt)?.try_transpose(&[0, 2, 1, 3])?;
    let k_heads = k32.try_astype(dt)?.try_transpose(&[0, 2, 1, 3])?;
    let v_heads = v32.try_astype(dt)?.try_transpose(&[0, 2, 1, 3])?;

    let r_heads = r32.try_transpose(&[0, 2, 1, 3])?; // [B, H, T, D_rel]
    let sinks = sink_raw.try_astype(Dtype::F32)?.try_reshape(&[b, t, c.num_heads])?.try_transpose(&[0, 2, 1])?.try_reshape(&[b, c.num_heads, t, 1])?;
    let rel_table = mm
        .matmul(&r_heads, &layer.rel_bias_padded.try_transpose(&[1, 0])?)?
        .try_binary(&sinks, BinaryOp::Sub)?; // [B, H, T, E_layer + 1]

    let tiles = if is_swa { &tables.swa_tiles } else { &tables.global_tiles };
    let attn_ctx = match state.cache {
        None => rel_sink_gqa_attention(&q_heads, &k_heads, &v_heads, &rel_table, tiles, mm)?,
        Some(ca) => {
            let need = state.offset + t;
            let target = ca.config().rows_at(need);
            let (kn, vn) = (ca.store_rows(&k_heads)?, ca.store_rows(&v_heads)?);
            let (pk, pv) = ca.stores(il).map_or((None, None), |(ak, av)| (Some(ak), Some(av)));
            let (kb, vb) = (append_kv_4d(pk, &kn, state.offset, target)?, append_kv_4d(pv, &vn, state.offset, target)?);
            let ku = crate::kvcache::store::widened(&kb.try_slice(2, 0, need)?, dt)?;
            let vu = crate::kvcache::store::widened(&vb.try_slice(2, 0, need)?, dt)?;
            state.new_kv[il] = Some((kb, vb));
            rel_sink_gqa_attention(&q_heads, &ku, &vu, &rel_table, tiles, mm)?
        }
    };

    let attn_flat = attn_ctx.try_transpose(&[0, 2, 1, 3])?.try_reshape(&[b, t, c.num_heads * c.head_dim])?;
    let gate_sig = sigmoid_f32(&gate_raw.try_astype(Dtype::F32)?)?.try_astype(dt)?;
    let gated_attn = attn_flat.try_binary(&gate_sig, BinaryOp::Mul)?;
    let o_lin = crate::lora::linear_adapted(&layer.o_proj, &gated_attn, lora(M::O), mm)?;
    let (attn_out, next_ap) = shortconv(&past_ap, &o_lin, &layer.attn_post_conv, None)?;

    // Block attention residual boundary vs intra-block residual (`inkling2.cpp:405-410`).
    let ffn_inp = if ip.is_multiple_of(cfg.attn_res_block_size) {
        blocks.push(inp_sa);
        attn_out
    } else {
        inp_sa.try_binary(&attn_out, BinaryOp::Add)?
    };

    // MoE FFN with depth mix, optional cross-pass controller `LOOP_CTRL_FFN = 3`, and post-conv.
    let mut h_ffn = depth_mix(blocks, &ffn_inp, &layer.ffn_res_query, &ink.unit_d, mm)?.try_reshape(&[b, t, d])?;
    if let (Some(msgs), Some(ll)) = (messages, loop_layer) {
        let msg_ffn = msgs.try_slice(2, 3, 4)?.try_reshape(&[b, t, d])?;
        h_ffn = loop_control(&h_ffn, &msg_ffn, &ll.ctrls[3], &ink.unit_d, mm)?;
    }
    let h_ffn = layer.ffn_norm.forward(&h_ffn)?;
    let moe_out = layer.moe.forward_adapted_with(&h_ffn, [lora(M::Gate), lora(M::Up), lora(M::Down)], mm)?;
    let (ffn_out, next_fp) = shortconv(&past_fp, &moe_out, &layer.ffn_post_conv, None)?;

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
    let tk = offset + t;
    let dev = model.device;

    let tables = CallTables {
        tau: tau_table(off32, t, cfg.log_scale_floor, cfg.log_scale_alpha, dev)?,
        swa_tiles: build_rel_tiles(offset, t, tk, cfg.sliding_window, Some(cfg.sliding_window), dev)?,
        global_tiles: build_rel_tiles(offset, t, tk, cfg.relative_extent, None, dev)?,
    };

    let mut cur = ink.tok_norm.forward(&model.embed.forward(tokens, dev)?.try_reshape(&[b, t, c.hidden_size])?)?;
    let mut blocks: Vec<Array> = Vec::new();
    let mut state = SlotState {
        cache: cache.as_deref(),
        new_kv: (0..n_slots).map(|_| None).collect(),
        new_conv: (0..n_slots).map(|_| None).collect(),
        offset,
    };

    let n_phys = ink.layers.len();
    match &cfg.loop_cfg {
        None => {
            for (ip, layer) in ink.layers.iter().enumerate() {
                cur = run_layer(model, ink, cfg, layer, ip, ip, &cur, &mut blocks, None, None, &tables, &mut state)?;
            }
        }
        Some(lp) => {
            for ip in 0..lp.core_start {
                cur = run_layer(model, ink, cfg, &ink.layers[ip], ip, ip, &cur, &mut blocks, None, None, &tables, &mut state)?;
            }
            let prelude = cur.clone();
            let prelude_blocks = blocks.clone();
            let core_len = lp.core_end - lp.core_start;

            for pass in 0..lp.num_passes {
                let prev_bank = if pass > 0 {
                    let bank = blocks[prelude_blocks.len() + 1..].to_vec();
                    let bank_out = cur;
                    cur = prelude.clone();
                    blocks = prelude_blocks.clone();
                    Some((bank, bank_out))
                } else {
                    None
                };

                for ip in lp.core_start..lp.core_end {
                    let il = if pass == 0 { ip } else { n_phys + (pass - 1) * core_len + (ip - lp.core_start) };
                    if let Some((bank, bank_out)) = &prev_bank {
                        let ll = &ink.loop_layers[ip - lp.core_start];
                        let msgs = depth_mix(bank, bank_out, &ll.msg_query, &ink.unit_d, model.matmul_impl)?;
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
                            &tables,
                            &mut state,
                        )?;
                    } else {
                        cur = run_layer(model, ink, cfg, &ink.layers[ip], il, ip, &cur, &mut blocks, None, None, &tables, &mut state)?;
                    }
                }
            }

            for ip in lp.core_end..n_phys {
                cur = run_layer(model, ink, cfg, &ink.layers[ip], ip, ip, &cur, &mut blocks, None, None, &tables, &mut state)?;
            }
        }
    }

    let out = depth_mix(&blocks, &cur, &ink.output_res_query, &ink.unit_d, model.matmul_impl)?
        .try_reshape(&[b * t, c.hidden_size])?;
    let SlotState { new_kv, new_conv, .. } = state;
    if let Some(ca) = cache {
        ca.commit_inkling2(new_kv, new_conv, t);
    }
    Ok(out)
}
