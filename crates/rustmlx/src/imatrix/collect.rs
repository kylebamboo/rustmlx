//! Native importance matrix (`Imatrix`) activation collector (`docs/FP_CONTRACT_IMATRIX.md`).
//!
//! Runs an isolated uncached single-sequence forward (`AttnImpl::Exact`, `MatmulImpl::Exact`)
//! over contiguous `chunk_size` token chunks without adding any overhead or hooks to
//! `LlamaModel::forward`. Every per-chunk reduction uses T2 `GPU == CPU` 0-ULP primitives
//! (`try_sum(0)` for 2-D projections, `try_scatter_add_rows` for 3-D MoE routed experts), and
//! cross-chunk accumulation runs on the host in chunk order via `reference::ops::add`.

use super::{Imatrix, ImatrixEntry, ImatrixFormat};
use crate::linear::{GatedDeltaNet, conv_of_rows, l2_normalize_f32, sigmoid_f32, silu_f32, softplus_f32};
use crate::llama4::{nope_temp_scale, scaled_tables_with_freqs};
use crate::moe::{Experts, SparseMoe, combine, route, sigmoid};
use crate::nn::{FeedForward, LlamaModel, Mixer, RmsNorm};
use crate::{Array, AttnImpl, AttnMask, BinaryOp, Dtype, Error, MatmulImpl, Result};
use reference::ops::add;
use std::collections::BTreeMap;

mod gemma4;

/// Options for [`collect_imatrix`] and [`ImatrixCollector`].
#[derive(Clone, Debug)]
pub struct CollectOptions {
    /// Tokens per calibration chunk (`>= 1`, default `512`).
    pub chunk_size: usize,
    /// Optional cap on the number of chunks processed (`None`: all full chunks).
    pub max_chunks: Option<usize>,
    /// Also collect activations for the output vocabulary projection (`output.weight` when
    /// untied, `token_embd.weight` when tied; the reference imatrix tool's `--process-output`).
    pub process_output: bool,
    /// Calibration dataset label(s) stored in `imatrix.datasets`.
    pub datasets: Vec<String>,
}

impl Default for CollectOptions {
    fn default() -> Self {
        CollectOptions { chunk_size: 512, max_chunks: None, process_output: false, datasets: Vec::new() }
    }
}

/// Running host-side `Imatrix` accumulator across calibration chunks.
pub struct ImatrixCollector {
    chunk_size: u32,
    chunk_count: i32,
    process_output: bool,
    datasets: Vec<String>,
    entries: BTreeMap<String, ImatrixEntry>,
}

/// One pending device reduction from a single calibration chunk.
enum Stat {
    /// Shared 1-D `[K]` `F32` sum-of-squares vector emitted under one or more GGUF weight names.
    Dense { names: Vec<String>, s2: Array, rows: i64 },
    /// Shared 2-D `[E, K]` `F32` per-expert sum-of-squares matrix + routed `U32 [M]` indices.
    Moe { names: Vec<String>, s2: Array, idx: Array, num_experts: usize },
}

/// Sum of squared activations along axis 0 of a `[T, K]` tensor (`[K]` `F32`).
fn col_sum2(x: &Array) -> Result<Array> {
    let xf = x.try_astype(Dtype::F32)?;
    xf.try_binary(&xf, BinaryOp::Mul)?.try_sum(0)
}

/// Per-expert sum of squared activations `[E, K]` `F32` via deterministic `scatter_add_rows`.
fn expert_sum2(x: &Array, idx_flat: &Array, num_experts: usize) -> Result<Array> {
    let k = x.shape().last().copied().unwrap_or(0);
    let m = idx_flat.size();
    let xf = x.try_reshape(&[m, k])?.try_astype(Dtype::F32)?;
    let x2 = xf.try_binary(&xf, BinaryOp::Mul)?;
    let zero = Array::scalar(0.0, x.device())?.try_broadcast_to(&[num_experts, k])?;
    Array::try_scatter_add_rows(&zero, idx_flat, &x2)
}

fn validate_model(model: &LlamaModel) -> Result<()> {
    if model.qwen4.is_some() {
        return Err(Error::Unsupported("imatrix: Qwen4 4-stream hyper-connection models are not supported".into()));
    }
    if model.nanbeige.is_some() {
        return Err(Error::Unsupported("imatrix: looped Nanbeige models are not supported (one weight set serves several logical layers)".into()));
    }
    if model.inkling2.is_some() {
        return Err(Error::Unsupported("imatrix: Inkling 2 looped MoE models are not supported".into()));
    }
    if model.muse.is_some() {
        return Err(Error::Unsupported("imatrix: Muse-Glimmer GGUF models are not supported".into()));
    }
    if model.steer.is_some() {
        return Err(Error::Unsupported("imatrix: residual steering must be disabled during collection".into()));
    }
    if let Some(ad) = &model.adapter {
        ad.check_model(model)?;
    }
    Ok(())
}

impl ImatrixCollector {
    /// Create a collector for `model` with `chunk_size` (`>= 1`).
    pub fn new(model: &LlamaModel, opts: &CollectOptions) -> Result<ImatrixCollector> {
        if opts.chunk_size == 0 {
            return Err(Error::InvalidArgument("imatrix: chunk_size must be at least 1".into()));
        }
        let chunk_size = u32::try_from(opts.chunk_size).map_err(|_| Error::InvalidArgument("imatrix: chunk_size overflows u32".into()))?;
        if opts.max_chunks == Some(0) {
            return Err(Error::InvalidArgument("imatrix: max_chunks must be at least 1".into()));
        }
        validate_model(model)?;
        Ok(ImatrixCollector {
            chunk_size,
            chunk_count: 0,
            process_output: opts.process_output,
            datasets: opts.datasets.clone(),
            entries: BTreeMap::new(),
        })
    }

    /// Number of calibration chunks accumulated so far.
    pub fn chunk_count(&self) -> usize {
        self.chunk_count.max(0) as usize
    }

    /// Run one full chunk of `tokens` (`tokens.len() == chunk_size`) and accumulate all layer
    /// squared-activation sums and counts. Atomic on error (`self` is mutated only after every
    /// projection's update is verified finite and shape-compatible).
    pub fn collect_chunk(&mut self, model: &LlamaModel, tokens: &[u32]) -> Result<()> {
        validate_model(model)?;
        if tokens.len() != self.chunk_size as usize {
            return Err(Error::InvalidArgument(format!("imatrix: chunk has {} tokens, expected {}", tokens.len(), self.chunk_size)));
        }
        let next_count = self.chunk_count.checked_add(1).ok_or_else(|| Error::Unsupported("imatrix: chunk_count overflow".into()))?;
        let stats = build_chunk_stats(model, tokens, self.process_output)?;
        let mut roots: Vec<&Array> = Vec::with_capacity(stats.len() * 2);
        for st in &stats {
            match st {
                Stat::Dense { s2, .. } => roots.push(s2),
                Stat::Moe { s2, idx, .. } => {
                    roots.push(s2);
                    roots.push(idx);
                }
            }
        }
        crate::eval(&roots)?;

        let mut staged: Vec<(Vec<String>, Vec<f32>, Vec<i64>)> = Vec::with_capacity(stats.len());
        for st in stats {
            let (names, vals, c_add) = match st {
                Stat::Dense { names, s2, rows } => (names, s2.to_vec()?, vec![rows]),
                Stat::Moe { names, s2, idx, num_experts } => {
                    let vals = s2.to_vec()?;
                    let ids = idx.to_bits()?;
                    let mut c_add = vec![0i64; num_experts];
                    for id in ids {
                        if let Some(slot) = c_add.get_mut(id as usize) {
                            *slot += 1;
                        }
                    }
                    (names, vals, c_add)
                }
            };
            if vals.iter().any(|v| !v.is_finite()) {
                return Err(Error::Unsupported(format!(
                    "imatrix: non-finite activation squared sum in {:?}",
                    names.first().map_or("", String::as_str)
                )));
            }
            for name in &names {
                if let Some(e) = self.entries.get(name) {
                    if e.in_sum2.len() != vals.len() || e.counts.len() != c_add.len() {
                        return Err(Error::InvalidArgument(format!(
                            "imatrix: entry {name:?} shape changed across chunks ([{}, {}] vs [{}, {}])",
                            e.in_sum2.len(),
                            e.counts.len(),
                            vals.len(),
                            c_add.len()
                        )));
                    }
                    if e.in_sum2.iter().zip(&vals).any(|(&dst, &v)| !add(dst, v).is_finite()) {
                        return Err(Error::Unsupported(format!("imatrix: accumulated sum2 overflowed f32 in {name:?}")));
                    }
                }
            }
            staged.push((names, vals, c_add));
        }

        for (names, vals, c_add) in staged {
            for name in names {
                let e = self.entries.entry(name).or_insert_with(|| ImatrixEntry {
                    in_sum2: vec![0.0; vals.len()],
                    counts: vec![0; c_add.len()],
                    in_sum: None,
                });
                for (dst, &v) in e.in_sum2.iter_mut().zip(&vals) {
                    *dst = add(*dst, v);
                }
                for (dst, &c) in e.counts.iter_mut().zip(&c_add) {
                    *dst += c;
                }
            }
        }
        self.chunk_count = next_count;
        Ok(())
    }

    /// Finish collection and return the populated [`Imatrix`].
    pub fn finish(self) -> Result<Imatrix> {
        if self.chunk_count <= 0 || self.entries.is_empty() {
            return Err(Error::InvalidArgument("imatrix: no calibration chunks were collected".into()));
        }
        Ok(Imatrix {
            format: ImatrixFormat::Gguf,
            entries: self.entries,
            datasets: self.datasets,
            chunk_count: self.chunk_count,
            chunk_size: self.chunk_size,
        })
    }
}

/// Collect an [`Imatrix`] over `tokens` partitioned into `opts.chunk_size` chunks (dropping any
/// trailing partial chunk, capped at `opts.max_chunks`), calling `on_chunk(done, total)` after
/// each chunk.
pub fn collect_imatrix(
    model: &LlamaModel,
    tokens: &[u32],
    opts: &CollectOptions,
    mut on_chunk: impl FnMut(usize, usize),
) -> Result<Imatrix> {
    let mut col = ImatrixCollector::new(model, opts)?;
    let cs = opts.chunk_size;
    let available = tokens.len() / cs;
    if available == 0 {
        return Err(Error::InvalidArgument(format!(
            "imatrix: corpus has {} tokens, fewer than one chunk of {}",
            tokens.len(),
            cs
        )));
    }
    let total = opts.max_chunks.map_or(available, |m| m.min(available));
    for (k, chunk) in tokens.chunks_exact(cs).take(total).enumerate() {
        col.collect_chunk(model, chunk)?;
        on_chunk(k + 1, total);
    }
    col.finish()
}

fn build_chunk_stats(model: &LlamaModel, tokens: &[u32], process_output: bool) -> Result<Vec<Stat>> {
    let c = &model.config;
    let t = tokens.len();
    let rows = t as i64;
    if let Some(g4) = &model.gemma4 {
        let mut stats = Vec::with_capacity(model.layers.len() * 6 + 1);
        let x = gemma4::chunk_stats(model, g4, tokens, &mut stats)?;
        if process_output {
            let out_name = if model.lm_head.is_some() { "output.weight" } else { "token_embd.weight" };
            stats.push(Stat::Dense { names: vec![out_name.into()], s2: col_sum2(&model.norm_hidden_for_logits(&x)?)?, rows });
        }
        return Ok(stats);
    }
    let dev = model.device;
    let mm = MatmulImpl::Exact;
    let scale = 1.0 / (c.head_dim as f32).sqrt();
    let mask = AttnMask::Causal { offset: 0, window: model.swa_window()? };

    let (cos, sin) = if let Some(l4) = &model.llama4 {
        scaled_tables_with_freqs(0, t, c.head_dim, c.rope_theta, &c.rope_scaling, l4.rope_freqs.as_deref(), t as u64, dev)?
    } else {
        let rotary = c.hybrid.as_ref().map_or(c.head_dim, |h| h.rotary_dim);
        crate::rope::scaled_tables(0, t, rotary, c.rope_theta, &c.rope_scaling, t as u64, dev)?
    };

    let mut x = model.embed.forward(tokens, dev)?.try_reshape(&[1, t, c.hidden_size])?;
    let dt = x.dtype();
    let unit_qk = if model.llama4.as_ref().is_some_and(|l| l.config.use_qk_norm) {
        Some(Array::scalar(1.0, dev)?.try_astype(dt)?.try_broadcast_to(&[c.head_dim])?)
    } else {
        None
    };
    let temp_arr = match &model.llama4 {
        Some(l4) if l4.config.no_rope_layer_step > 0 && l4.config.attn_temp_floor_scale > 0 && t >= l4.config.attn_temp_floor_scale => {
            let vals: Vec<f32> = (0..t).map(|r| nope_temp_scale(r, l4.config.attn_temp_floor_scale, l4.config.attn_temp_scale)).collect();
            Some(Array::from_slice(&vals, &[1, 1, t, 1], dev)?.try_astype(dt)?)
        }
        Some(_) => None,
        // Mistral3 log-position Q temperature (as the inference forward)
        None => crate::nn::attn_temp_scale_array(c.attn_temp_scale, 0, t, dt, dev)?,
    };

    let mut stats = Vec::with_capacity(model.layers.len() * 4 + 1);
    let add_arr = |a: &Array, b: &Array| a.try_binary(b, BinaryOp::Add);

    for (i, layer) in model.layers.iter().enumerate() {
        let lora = |m: crate::lora::Module| model.adapter.as_ref().and_then(|ad| ad.get(i, m));
        use crate::lora::Module as M;
        let h = layer.input_norm.forward(&x)?;
        let h_2d = h.try_reshape(&[t, c.hidden_size])?;

        let y_mix = match &layer.mixer {
            Mixer::Linear(la) => {
                stats.push(Stat::Dense {
                    names: vec![
                        format!("blk.{i}.attn_qkv.weight"),
                        format!("blk.{i}.attn_gate.weight"),
                        format!("blk.{i}.attn_qkv_gate.weight"),
                        format!("blk.{i}.ssm_beta.weight"),
                        format!("blk.{i}.ssm_alpha.weight"),
                        format!("blk.{i}.ssm_beta_alpha.weight"),
                    ],
                    s2: col_sum2(&h_2d)?,
                    rows,
                });
                let ads = [M::InProjQkv, M::InProjZ, M::InProjB, M::InProjA, M::OutProj].map(lora);
                let (ym, g_ssm_tiled) = gdn_forward_tapped(la, &h, &ads, mm)?;
                stats.push(Stat::Dense { names: vec![format!("blk.{i}.ssm_out.weight")], s2: col_sum2(&g_ssm_tiled)?, rows });
                ym
            }
            Mixer::Attention(a) => {
                stats.push(Stat::Dense {
                    names: vec![
                        format!("blk.{i}.attn_q.weight"),
                        format!("blk.{i}.attn_k.weight"),
                        format!("blk.{i}.attn_v.weight"),
                    ],
                    s2: col_sum2(&h_2d)?,
                    rows,
                });
                let qkv = crate::lora::adapt_all(a.qkv.forward_with(&h, mm)?, &h, &[lora(M::Q), lora(M::K), lora(M::V)])?;
                let [yq, yk, yv] = qkv.as_slice() else { return Err(Error::Internal("qkv yields three outputs".into())) };
                let (yq, gate) = if a.output_gate {
                    let qg = yq.try_reshape(&[1, t, c.num_heads, 2 * c.head_dim])?;
                    let gate = qg.try_slice(-1, c.head_dim, 2 * c.head_dim)?.try_reshape(&[1, t, c.num_heads * c.head_dim])?;
                    (qg.try_slice(-1, 0, c.head_dim)?, Some(gate))
                } else {
                    (yq.clone(), None)
                };
                let o = if let Some(l4) = &model.llama4 {
                    let heads = |y: &Array, nh: usize, norm: &Option<RmsNorm>| -> Result<Array> {
                        let y = y.try_reshape(&[1, t, nh, c.head_dim])?;
                        let y = match norm {
                            Some(nm) => nm.forward(&y)?,
                            None => y,
                        };
                        y.try_transpose(&[0, 2, 1, 3])
                    };
                    let mut q = heads(&yq, c.num_heads, &a.q_norm)?;
                    let mut k = heads(yk, c.num_kv_heads, &a.k_norm)?;
                    let v = heads(yv, c.num_kv_heads, &None)?;
                    let use_rope = l4.config.no_rope_layer_step == 0 || !(i + 1).is_multiple_of(l4.config.no_rope_layer_step);
                    if use_rope {
                        q = q.try_rope(&cos, &sin, true)?;
                        k = k.try_rope(&cos, &sin, true)?;
                        if let Some(uqk) = &unit_qk {
                            q = q.try_rms_norm(uqk, c.rms_norm_eps)?;
                            k = k.try_rms_norm(uqk, c.rms_norm_eps)?;
                        }
                    } else if let Some(tp) = &temp_arr {
                        q = q.try_binary(tp, BinaryOp::Mul)?;
                    }
                    let chunk_sz = if use_rope { l4.config.attn_chunk_size } else { 0 };
                    if chunk_sz > 0 && t > chunk_sz {
                        attend_chunks(&q, &k, &v, scale, chunk_sz)?
                    } else {
                        AttnImpl::Exact.attend(&q, &k, &v, scale, mask)?
                    }
                } else {
                    let heads = |y: &Array, nh: usize, norm: &Option<RmsNorm>| -> Result<Array> {
                        let y = y.try_reshape(&[1, t, nh, c.head_dim])?.try_transpose(&[0, 2, 1, 3])?;
                        match norm {
                            Some(nm) => nm.forward(&y),
                            None => Ok(y),
                        }
                    };
                    let q = heads(&yq, c.num_heads, &a.q_norm)?.try_rope(&cos, &sin, false)?;
                    let q = match &temp_arr {
                        Some(tp) => q.try_binary(tp, BinaryOp::Mul)?,
                        None => q,
                    };
                    let k = heads(yk, c.num_kv_heads, &a.k_norm)?.try_rope(&cos, &sin, false)?;
                    let v = heads(yv, c.num_kv_heads, &None)?;
                    AttnImpl::Exact.attend(&q, &k, &v, scale, mask)?
                };
                let o = o.try_transpose(&[0, 2, 1, 3])?.try_reshape(&[1, t, c.num_heads * c.head_dim])?;
                let o = match &gate {
                    Some(g) => o.try_binary(&sigmoid_f32(&g.try_astype(Dtype::F32)?)?.try_astype(o.dtype())?, BinaryOp::Mul)?,
                    None => o,
                };
                let o_in = crate::lora::scale_input(&o, lora(M::O))?;
                stats.push(Stat::Dense {
                    names: vec![format!("blk.{i}.attn_output.weight")],
                    s2: col_sum2(&o_in.try_reshape(&[t, c.num_heads * c.head_dim])?)?,
                    rows,
                });
                let [yo] = crate::lora::adapt_all(vec![a.o.forward_with(&o_in, mm)?], &o_in, &[lora(M::O)])?
                    .try_into()
                    .map_err(|_| Error::Internal("o_proj yields one output".into()))?;
                yo
            }
        };
        x = add_arr(&x, &y_mix)?;

        let h_ffn = layer.post_attn_norm.forward(&x)?;
        let h_ffn_2d = h_ffn.try_reshape(&[t, c.hidden_size])?;
        let y_ffn = match &layer.mlp {
            FeedForward::Dense(mlp) => {
                stats.push(Stat::Dense {
                    names: vec![format!("blk.{i}.ffn_gate.weight"), format!("blk.{i}.ffn_up.weight")],
                    s2: col_sum2(&h_ffn_2d)?,
                    rows,
                });
                let gu = crate::lora::adapt_all(mlp.gate_up.forward_with(&h_ffn, mm)?, &h_ffn, &[lora(M::Gate), lora(M::Up)])?;
                let [g, u] = gu.as_slice() else { return Err(Error::Internal("gate_up yields two outputs".into())) };
                let sw = Array::try_swiglu(g, u)?;
                let sw_in = crate::lora::scale_input(&sw, lora(M::Down))?;
                stats.push(Stat::Dense {
                    names: vec![format!("blk.{i}.ffn_down.weight")],
                    s2: col_sum2(&sw_in.try_reshape(&[t, mlp.down.in_features()])?)?,
                    rows,
                });
                let [yd] = crate::lora::adapt_all(vec![mlp.down.forward_with(&sw_in, mm)?], &sw_in, &[lora(M::Down)])?
                    .try_into()
                    .map_err(|_| Error::Internal("down yields one output".into()))?;
                yd
            }
            FeedForward::Moe(moe) => moe_forward_tapped(
                moe,
                &h_ffn,
                i,
                rows,
                [lora(M::Gate), lora(M::Up), lora(M::Down)],
                [lora(M::SharedGate), lora(M::SharedUp), lora(M::SharedDown)],
                mm,
                &mut stats,
            )?,
        };
        x = add_arr(&x, &y_ffn)?;
    }

    if process_output {
        let h_out = model.norm_hidden_for_logits(&x.try_reshape(&[t, c.hidden_size])?)?;
        let out_name = if model.lm_head.is_some() { "output.weight" } else { "token_embd.weight" };
        stats.push(Stat::Dense { names: vec![out_name.into()], s2: col_sum2(&h_out)?, rows });
    }
    Ok(stats)
}

/// Disjoint-chunked causal attention from position 0 (Llama 4 RoPE layers when `t > chunk`).
fn attend_chunks(q: &Array, k: &Array, v: &Array, scale: f32, chunk: usize) -> Result<Array> {
    let t = q.shape()[2];
    let n_ch = t.div_ceil(chunk);
    let mut parts = Vec::with_capacity(n_ch);
    for ch in 0..n_ch {
        let (lo, hi) = (ch * chunk, ((ch + 1) * chunk).min(t));
        parts.push(AttnImpl::Exact.attend(
            &q.try_slice(2, lo, hi)?,
            &k.try_slice(2, lo, hi)?,
            &v.try_slice(2, lo, hi)?,
            scale,
            AttnMask::Causal { offset: 0, window: 0 },
        )?);
    }
    let refs: Vec<&Array> = parts.iter().collect();
    Array::try_concatenate(&refs, 2)
}

/// Uncached `GatedDeltaNet` forward returning `(out [1, T, D], g_ssm_tiled [T, Hv * Dv])`, where
/// `g_ssm_tiled` is always in GGUF tiled value-head order when `Hk < Hv` (`docs/FP_CONTRACT_IMATRIX.md` §4).
fn gdn_forward_tapped(
    la: &GatedDeltaNet,
    h: &Array,
    lora: &[Option<&crate::lora::LoraLayer>; 5],
    mm: MatmulImpl,
) -> Result<(Array, Array)> {
    let cfg = &la.cfg;
    let (b, t) = (h.shape()[0], h.shape()[1]);
    let (hk, hv, dk, dv, kk) = (cfg.num_k_heads, cfg.num_v_heads, cfg.k_head_dim, cfg.v_head_dim, cfg.conv_kernel);
    let dt = h.dtype();
    let ys = crate::lora::adapt_all(la.proj.forward_with(h, mm)?, h, &lora[..4])?;
    let [qkv, z, bl, al] = ys.as_slice() else { return Err(Error::Internal("linear attention projections yield four outputs".into())) };
    let st = la.zero_state(b, dt, h.device())?;
    let xp = Array::try_concatenate(&[&st.conv, qkv], 1)?;
    let rows = (0..kk).map(|j| xp.try_slice(1, j, j + t)).collect::<Result<Vec<_>>>()?;
    let c = conv_of_rows(&rows, &la.conv_taps, dt)?;
    let u = silu_f32(&c.try_astype(Dtype::F32)?)?.try_astype(dt)?;
    let split = |lo: usize, n: usize, heads: usize, hd: usize| -> Result<Array> { u.try_slice(-1, lo, lo + n)?.try_reshape(&[b, t, heads, hd]) };
    let (nk, nv) = (hk * dk, hv * dv);
    let q = l2_normalize_f32(&split(0, nk, hk, dk)?.try_astype(Dtype::F32)?, 1e-6)?;
    let scale = Array::scalar(reference::ops::rsqrt(dk as f32), h.device())?;
    let q = q.try_binary(&scale, BinaryOp::Mul)?;
    let k = l2_normalize_f32(&split(nk, nk, hk, dk)?.try_astype(Dtype::F32)?, 1e-6)?;
    let v = split(2 * nk, nv, hv, dv)?.try_astype(Dtype::F32)?;
    let beta = sigmoid_f32(&bl.try_astype(Dtype::F32)?)?.try_astype(dt)?.try_astype(Dtype::F32)?;
    let x = al.try_astype(Dtype::F32)?.try_binary(&la.dt_bias, BinaryOp::Add)?;
    let alpha = la.neg_a.try_binary(&softplus_f32(&x)?, BinaryOp::Mul)?.try_exp()?;
    let (_s1, y) = Array::try_gated_delta_rule(&q, &k, &v, &alpha, &beta, &st.s)?;
    let o = y.try_astype(dt)?;
    let ones = if la.ones.dtype() == dt { la.ones.clone() } else { Array::scalar(1.0, o.device())?.try_astype(dt)?.try_broadcast_to(&[dv])? };
    let n = o.try_rms_norm(&ones, la.eps)?;
    let m = if la.norm_w.dtype() == Dtype::F32 {
        n.try_astype(Dtype::F32)?.try_binary(&la.norm_w, BinaryOp::Mul)?
    } else {
        n.try_binary(&la.norm_w, BinaryOp::Mul)?.try_astype(Dtype::F32)?
    };
    let zf = z.try_reshape(&[b, t, hv, dv])?.try_astype(Dtype::F32)?;
    let gate = if la.sigmoid_gate { sigmoid_f32(&zf)? } else { silu_f32(&zf)? };
    let g = m.try_binary(&gate, BinaryOp::Mul)?.try_astype(dt)?;
    let g_flat = crate::lora::scale_input(&g.try_reshape(&[b, t, nv])?, lora[4])?;
    let g = g_flat.try_reshape(&[b, t, hv, dv])?;

    // GGUF always stores `blk.{i}.ssm_out.weight` input columns in tiled value-head order when Hk < Hv.
    let g_gguf_tiled = if hk < hv && hk > 0 && hv.is_multiple_of(hk) {
        g.try_reshape(&[b, t, hk, hv / hk, dv])?.try_transpose(&[0, 1, 3, 2, 4])?.try_contiguous()?
    } else {
        g.clone()
    };
    let gt_base = if la.out_tiled.is_some() { g_gguf_tiled.clone() } else { g.clone() };
    let out = la.out.forward_with(&gt_base.try_reshape(&[b, t, nv])?, mm)?;
    let [out] = crate::lora::adapt_all(vec![out], &g_flat, &lora[4..])?
        .try_into()
        .map_err(|_| Error::Internal("out_proj yields one output".into()))?;
    Ok((out, g_gguf_tiled.try_reshape(&[b * t, nv])?))
}

#[allow(clippy::too_many_arguments)]
fn moe_forward_tapped(
    moe: &SparseMoe,
    x: &Array,
    layer_idx: usize,
    rows: i64,
    [gate_l, up_l, down_l]: [Option<&crate::lora::LoraLayer>; 3],
    [sh_gate_l, sh_up_l, sh_down_l]: [Option<&crate::lora::LoraLayer>; 3],
    mm: MatmulImpl,
    stats: &mut Vec<Stat>,
) -> Result<Array> {
    let d = x.shape().last().copied().unwrap_or(0);
    let t = x.size().checked_div(d).unwrap_or(0);
    let h = x.try_reshape(&[t, d])?;
    let dt = h.dtype();
    let num_experts = moe.gate.num_experts();
    let logits = moe.router.forward_with(&h, mm)?;
    let (idx, w, hb) = if moe.sigmoid_pre_input {
        let l32 = logits.try_astype(Dtype::F32)?;
        let idx = l32.try_top_k(moe.top_k)?;
        let w = sigmoid(&l32.try_gather_last(&idx)?, dt)?;
        let hb = h.try_reshape(&[t, 1, d])?.try_broadcast_to(&[t, moe.top_k, d])?.try_binary(&w.try_reshape(&[t, moe.top_k, 1])?, BinaryOp::Mul)?;
        (idx, w, hb)
    } else {
        let (idx, w) = route(&logits, moe.top_k, moe.norm_topk_prob, dt)?;
        let hb = h.try_reshape(&[t, 1, d])?.try_broadcast_to(&[t, moe.top_k, d])?;
        (idx, w, hb)
    };
    let idx_flat = idx.try_reshape(&[t * moe.top_k])?;
    stats.push(Stat::Moe {
        names: vec![format!("blk.{layer_idx}.ffn_gate_exps.weight"), format!("blk.{layer_idx}.ffn_up_exps.weight")],
        s2: expert_sum2(&hb, &idx_flat, num_experts)?,
        idx: idx_flat.clone(),
        num_experts,
    });

    let a = if gate_l.is_none() && up_l.is_none() {
        match (&moe.gate, &moe.up) {
            (Experts::Gguf { w: g }, Experts::Gguf { w: u }) => hb.try_gather_gguf_swiglu(&idx, g, u)?,
            (
                Experts::Quantized { wq: gq, scales: gs, biases: gb, group: gg, bits: gbits },
                Experts::Quantized { wq: uq, scales: us, biases: ub, group: ug, bits: ubits },
            ) => hb.try_gather_q_swiglu(&idx, (gq, gs, gb, *gg, *gbits), (uq, us, ub, *ug, *ubits))?,
            _ => Array::try_swiglu(&moe.gate.forward_with(&hb, &idx, mm)?, &moe.up.forward_with(&hb, &idx, mm)?)?,
        }
    } else {
        let g_base = moe.gate.forward_with(&hb, &idx, mm)?;
        let u_base = moe.up.forward_with(&hb, &idx, mm)?;
        let gu = crate::lora::adapt_gathered_all(vec![g_base, u_base], &hb, &idx, &[gate_l, up_l])?;
        let [g, u] = gu.as_slice() else { return Err(Error::Internal("expert gate_up yields two outputs".into())) };
        Array::try_swiglu(g, u)?
    };
    let a_in = crate::lora::scale_input_gathered(&a, &idx, down_l)?;
    stats.push(Stat::Moe {
        names: vec![format!("blk.{layer_idx}.ffn_down_exps.weight")],
        s2: expert_sum2(&a_in, &idx_flat, num_experts)?,
        idx: idx_flat,
        num_experts,
    });

    let y_base = moe.down.forward_with(&a_in, &idx, mm)?;
    let [y] = crate::lora::adapt_gathered_all(vec![y_base], &a_in, &idx, &[down_l])?
        .try_into()
        .map_err(|_| Error::Internal("expert down yields one output".into()))?;
    let mut out = if moe.sigmoid_pre_input {
        let mut acc = y.try_slice(1, 0, 1)?.try_reshape(&[t, d])?;
        for s in 1..moe.top_k {
            acc = acc.try_binary(&y.try_slice(1, s, s + 1)?.try_reshape(&[t, d])?, BinaryOp::Add)?;
        }
        acc
    } else {
        combine(&w, &y)?
    };
    if let Some(s) = &moe.shared {
        stats.push(Stat::Dense {
            names: vec![format!("blk.{layer_idx}.ffn_gate_shexp.weight"), format!("blk.{layer_idx}.ffn_up_shexp.weight")],
            s2: col_sum2(&h)?,
            rows,
        });
        let gu = crate::lora::adapt_all(s.mlp.gate_up.forward_with(&h, mm)?, &h, &[sh_gate_l, sh_up_l])?;
        let [sg, su] = gu.as_slice() else { return Err(Error::Internal("shared gate_up yields two outputs".into())) };
        let sw = Array::try_swiglu(sg, su)?;
        let sw_in = crate::lora::scale_input(&sw, sh_down_l)?;
        stats.push(Stat::Dense {
            names: vec![format!("blk.{layer_idx}.ffn_down_shexp.weight")],
            s2: col_sum2(&sw_in)?,
            rows,
        });
        let [mut sh] = crate::lora::adapt_all(vec![s.mlp.down.forward_with(&sw_in, mm)?], &sw_in, &[sh_down_l])?
            .try_into()
            .map_err(|_| Error::Internal("shared down yields one output".into()))?;
        if let Some(g) = &s.gate {
            sh = sigmoid(&g.forward_with(&h, mm)?, dt)?.try_binary(&sh, BinaryOp::Mul)?;
        }
        out = out.try_binary(&sh, BinaryOp::Add)?;
    }
    out.try_reshape(x.shape())
}
