//! Gemma 4 (`gemma4` GGUF) activation statistics: `crate::gemma4::forward_hidden_tapped`
//! uncached, `B = 1`, from position 0, with `AttnImpl::Exact` and `MatmulImpl::Exact`
//! (docs/FP_CONTRACT_IMATRIX.md §4, Gemma 4). Only the statistics are added: the residual stream
//! is the model's own, value for value.

use super::{Stat, col_sum2, expert_sum2};
use crate::gemma4::{Gemma4Extra, Gemma4MoeBranch, geglu};
use crate::llama4::scaled_tables_with_freqs;
use crate::moe::{Experts, combine, route};
use crate::nn::{FeedForward, LlamaModel, Mixer};
use crate::{Array, AttnImpl, AttnMask, BinaryOp, Dtype, Error, MatmulImpl, Result};

/// Per-chunk statistics of a Gemma 4 model; `x` after the last layer is returned for
/// `--process-output`.
pub(super) fn chunk_stats(model: &LlamaModel, g4: &Gemma4Extra, tokens: &[u32], stats: &mut Vec<Stat>) -> Result<Array> {
    let c = &model.config;
    let t = tokens.len();
    let rows = t as i64;
    let n = model.layers.len();
    if g4.layers.len() != n || g4.config.is_swa.len() != n {
        return Err(Error::Internal("Gemma 4 extra layer count mismatch".into()));
    }
    let dev = model.device;
    let mm = MatmulImpl::Exact;
    let end = t as u64;
    let swa_w = u32::try_from(g4.config.sliding_window).map_err(|_| Error::Unsupported("sliding_window beyond 2^32".into()))?;
    let rope_swa = if g4.config.is_swa.iter().any(|&s| s) {
        Some(crate::rope::scaled_tables(0, t, g4.config.head_dim_swa, g4.config.rope_freq_base_swa, &c.rope_scaling, end, dev)?)
    } else {
        None
    };
    let rope_glo = if g4.config.is_swa.iter().any(|&s| !s) {
        Some(scaled_tables_with_freqs(0, t, g4.config.head_dim_global, g4.config.rope_freq_base_global, &c.rope_scaling, g4.rope_freqs_global.as_deref(), end, dev)?)
    } else {
        None
    };
    // post-embedding sqrt(D) scaling (docs/FP_CONTRACT_GEMMA4.md §2.2)
    let emb = model.embed.forward(tokens, dev)?.try_reshape(&[1, t, c.hidden_size])?;
    let dt = emb.dtype();
    let sqrt_d = reference::ops::sqrt(c.hidden_size as f32);
    let mut x = emb.try_astype(Dtype::F32)?.try_binary(&Array::scalar(sqrt_d, dev)?, BinaryOp::Mul)?.try_astype(dt)?;
    let unit_v_swa = Array::scalar(1.0, dev)?.try_astype(dt)?.try_broadcast_to(&[g4.config.head_dim_swa])?;
    let unit_v_glo = Array::scalar(1.0, dev)?.try_astype(dt)?.try_broadcast_to(&[g4.config.head_dim_global])?;
    let unit_d_f32 = Array::scalar(1.0, dev)?.try_broadcast_to(&[c.hidden_size])?;
    let inv_sqrt_d = Array::scalar(reference::ops::div(1.0, sqrt_d), dev)?;
    let add = |a: &Array, b: &Array| a.try_binary(b, BinaryOp::Add);
    let flat = |a: &Array| -> Result<Array> {
        let k = a.shape().last().copied().unwrap_or(0);
        a.try_reshape(&[t, k])
    };

    for (i, (layer, gl)) in model.layers.iter().zip(&g4.layers).enumerate() {
        let lora = |m: crate::lora::Module| model.adapter.as_ref().and_then(|ad| ad.get(i, m));
        use crate::lora::Module as M;
        let Mixer::Attention(a) = &layer.mixer else {
            return Err(Error::Internal("Gemma 4 layer has non-attention mixer".into()));
        };
        let (hd, hkv) = (gl.head_dim, gl.num_kv_heads);
        let h_in = layer.input_norm.forward(&x)?;
        let mut qkv_names = vec![format!("blk.{i}.attn_q.weight"), format!("blk.{i}.attn_k.weight")];
        if gl.has_v_proj {
            qkv_names.push(format!("blk.{i}.attn_v.weight"));
        }
        stats.push(Stat::Dense { names: qkv_names, s2: col_sum2(&flat(&h_in)?)?, rows });
        let (yq, yk, yv) = if gl.has_v_proj {
            let qkv = crate::lora::adapt_all(a.qkv.forward_with(&h_in, mm)?, &h_in, &[lora(M::Q), lora(M::K), lora(M::V)])?;
            let [yq, yk, yv] = qkv.as_slice() else { return Err(Error::Internal("SWA qkv yields three outputs".into())) };
            (yq.clone(), yk.clone(), yv.clone())
        } else {
            let qk = crate::lora::adapt_all(a.qkv.forward_with(&h_in, mm)?, &h_in, &[lora(M::Q), lora(M::K)])?;
            let [yq, yk] = qk.as_slice() else { return Err(Error::Internal("k_eq_v qk yields two outputs".into())) };
            (yq.clone(), yk.clone(), yk.clone())
        };
        let q_norm = a.q_norm.as_ref().ok_or_else(|| Error::Internal("Gemma 4 missing q_norm".into()))?;
        let k_norm = a.k_norm.as_ref().ok_or_else(|| Error::Internal("Gemma 4 missing k_norm".into()))?;
        let q = q_norm.forward(&yq.try_reshape(&[1, t, c.num_heads, hd])?)?.try_transpose(&[0, 2, 1, 3])?;
        let k = k_norm.forward(&yk.try_reshape(&[1, t, hkv, hd])?)?.try_transpose(&[0, 2, 1, 3])?;
        let is_swa = g4.config.is_swa[i];
        let unit_v = if is_swa { &unit_v_swa } else { &unit_v_glo };
        let v = yv.try_reshape(&[1, t, hkv, hd])?.try_rms_norm(unit_v, c.rms_norm_eps)?.try_transpose(&[0, 2, 1, 3])?;
        let (cos, sin) = if is_swa {
            rope_swa.as_ref().ok_or_else(|| Error::Internal("missing SWA RoPE tables".into()))?
        } else {
            rope_glo.as_ref().ok_or_else(|| Error::Internal("missing global RoPE tables".into()))?
        };
        let (q, k) = (q.try_rope(cos, sin, false)?, k.try_rope(cos, sin, false)?);
        let window = if is_swa { swa_w } else { 0 };
        let o = AttnImpl::Exact.attend(&q, &k, &v, 1.0, AttnMask::Causal { offset: 0, window })?;
        let o = o.try_transpose(&[0, 2, 1, 3])?.try_reshape(&[1, t, c.num_heads * hd])?;
        let o_in = crate::lora::scale_input(&o, lora(M::O))?;
        stats.push(Stat::Dense { names: vec![format!("blk.{i}.attn_output.weight")], s2: col_sum2(&flat(&o_in)?)?, rows });
        let yo = crate::lora::linear_adapted(&a.o, &o, lora(M::O), mm)?;
        let u = add(&x, &gl.post_attn_norm.forward(&yo)?)?;

        // dense GeGLU branch (Block.mlp), unfused as under MatmulImpl::Exact
        let FeedForward::Dense(mlp) = &layer.mlp else {
            return Err(Error::Internal("Gemma 4 Block.mlp must be Dense".into()));
        };
        let h_mlp = layer.post_attn_norm.forward(&u)?;
        stats.push(Stat::Dense { names: vec![format!("blk.{i}.ffn_gate.weight"), format!("blk.{i}.ffn_up.weight")], s2: col_sum2(&flat(&h_mlp)?)?, rows });
        let gu = crate::lora::adapt_all(mlp.gate_up.forward_with(&h_mlp, mm)?, &h_mlp, &[lora(M::Gate), lora(M::Up)])?;
        let [yg, yu] = gu.as_slice() else { return Err(Error::Internal("gate_up yields two outputs".into())) };
        let act_mlp = geglu(yg, yu)?;
        let act_in = crate::lora::scale_input(&act_mlp, lora(M::Down))?;
        stats.push(Stat::Dense { names: vec![format!("blk.{i}.ffn_down.weight")], s2: col_sum2(&flat(&act_in)?)?, rows });
        let yd_mlp = crate::lora::linear_adapted(&mlp.down, &act_mlp, lora(M::Down), mm)?;

        let y_ffn = match &gl.moe {
            None => gl.post_ffn_norm.forward(&yd_mlp)?,
            Some(moe) => {
                let y1 = moe.post_ffw_norm_1.forward(&yd_mlp)?;
                let y2 = moe_tapped(moe, &u, i, t, c.hidden_size, c.rms_norm_eps, g4.config.num_experts_per_tok, &unit_d_f32, &inv_sqrt_d, mm, stats)?;
                gl.post_ffn_norm.forward(&add(&y1, &y2)?)?
            }
        };
        let mut z = add(&u, &y_ffn)?;
        if let Some(ls) = &gl.layer_output_scale {
            z = z.try_astype(Dtype::F32)?.try_binary(ls, BinaryOp::Mul)?.try_astype(dt)?;
        }
        x = z;
    }
    x.try_reshape(&[t, c.hidden_size])
}

/// `crate::gemma4::run_gemma4_moe` with its expert inputs recorded: the routed `pre_ffw_norm_2`
/// input for the gate/up experts (fused `ffn_gate_up_exps` or split) and the routed GeGLU for
/// `ffn_down_exps`, per expert. The router (`ffn_gate_inp`, F32) is not recorded.
#[allow(clippy::too_many_arguments)]
fn moe_tapped(
    moe: &Gemma4MoeBranch,
    u: &Array,
    i: usize,
    rows: usize,
    d: usize,
    eps: f32,
    top_k: usize,
    unit_d_f32: &Array,
    inv_sqrt_d: &Array,
    mm: MatmulImpl,
    stats: &mut Vec<Stat>,
) -> Result<Array> {
    let dt = u.dtype();
    let u2 = u.try_reshape(&[rows, d])?;
    let r_in = u2
        .try_astype(Dtype::F32)?
        .try_rms_norm(unit_d_f32, eps)?
        .try_binary(inv_sqrt_d, BinaryOp::Mul)?
        .try_binary(&moe.router_scale, BinaryOp::Mul)?;
    let logits = moe.router.forward_with(&r_in, mm)?;
    let (idx, w_route) = route(&logits, top_k, true, dt)?;
    let num_experts = moe.gate_exps.num_experts();
    let idx_flat = idx.try_reshape(&[rows * top_k])?;
    let h2 = moe.pre_ffw_norm_2.forward(&u2)?.try_reshape(&[rows, 1, d])?.try_broadcast_to(&[rows, top_k, d])?;
    stats.push(Stat::Moe {
        names: vec![format!("blk.{i}.ffn_gate_up_exps.weight"), format!("blk.{i}.ffn_gate_exps.weight"), format!("blk.{i}.ffn_up_exps.weight")],
        s2: expert_sum2(&h2, &idx_flat, num_experts)?,
        idx: idx_flat.clone(),
        num_experts,
    });
    let a_exp = match (&moe.gate_exps, &moe.up_exps) {
        (Experts::Gguf { w: g }, Experts::Gguf { w: up }) => h2.try_gather_gguf_geglu(&idx, g, up, mm)?,
        _ => geglu(&moe.gate_exps.forward_with(&h2, &idx, mm)?, &moe.up_exps.forward_with(&h2, &idx, mm)?)?,
    };
    stats.push(Stat::Moe { names: vec![format!("blk.{i}.ffn_down_exps.weight")], s2: expert_sum2(&a_exp, &idx_flat, num_experts)?, idx: idx_flat.clone(), num_experts });
    let mut d_exp = moe.down_exps.forward_with(&a_exp, &idx, mm)?;
    if let Some(ds) = &moe.down_exps_scale {
        let s_exp = ds.try_reshape(&[ds.size(), 1])?.try_take_rows(&idx_flat)?.try_reshape(&[rows, top_k, 1])?;
        d_exp = d_exp.try_astype(Dtype::F32)?.try_binary(&s_exp, BinaryOp::Mul)?.try_astype(dt)?;
    }
    let combined = combine(&w_route, &d_exp)?;
    moe.post_ffw_norm_2.forward(&combined)?.try_reshape(u.shape())
}
