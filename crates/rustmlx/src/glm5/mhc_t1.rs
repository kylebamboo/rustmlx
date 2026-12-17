//! Tier T1 fused Metal kernels for GLM-5.3 / `Glm5Next`:
//! - `Prim::FastMhcPreMix`: 1-dispatch `n`-stream mHC pre-sublayer aggregation.
//! - `Prim::FastMhcSinkhornPost`: 1-dispatch 20-iteration Sinkhorn-Knopp Birkhoff-polytope
//!   projection + doubly-stochastic post-sublayer residual stream update.
//! - `Prim::FastKda`: 1-dispatch `float4` coalesced / `simd_sum` Kimi Delta Attention (KDA)
//!   channel-wise diagonal decay recurrence (`alpha: [B, T, Hv, Dk]`).

use crate::alloc::Storage;
use crate::array::{Array, Prim};
use crate::linear::fused_t1::read_bits;
use crate::{Dtype, Error, Result};
use kernels::THREADGROUP;
use kernels::metal::MTLSize;
use std::sync::Arc;

/// Maximum stream count supported by the fused T1 mHC kernels (`T1_MHC_MAX_N` in `mhc_t1.metal`).
pub const T1_MHC_MAX_STREAMS: usize = 16;

fn mhc_params_bytes(bt: usize, n: usize, c: usize, iters: u32) -> Result<[u8; 16]> {
    let bt32 = u32::try_from(bt).map_err(|_| Error::Unsupported("FastMhc bt overflow".into()))?;
    let n32 = u32::try_from(n).map_err(|_| Error::Unsupported("FastMhc n overflow".into()))?;
    let c32 = u32::try_from(c).map_err(|_| Error::Unsupported("FastMhc c overflow".into()))?;
    let mut out = [0u8; 16];
    out[0..4].copy_from_slice(&bt32.to_ne_bytes());
    out[4..8].copy_from_slice(&n32.to_ne_bytes());
    out[8..12].copy_from_slice(&c32.to_ne_bytes());
    out[12..16].copy_from_slice(&iters.to_ne_bytes());
    Ok(out)
}

fn kda_params_bytes(b: usize, t: usize, hk: usize, hv: usize, dk: usize, dv: usize) -> Result<[u8; 24]> {
    let to_u32 = |v: usize, name: &str| {
        u32::try_from(v).map_err(|_| Error::Unsupported(format!("FastKda {name} overflow")))
    };
    let mut out = [0u8; 24];
    out[0..4].copy_from_slice(&to_u32(b, "b")?.to_ne_bytes());
    out[4..8].copy_from_slice(&to_u32(t, "t")?.to_ne_bytes());
    out[8..12].copy_from_slice(&to_u32(hk, "hk")?.to_ne_bytes());
    out[12..16].copy_from_slice(&to_u32(hv, "hv")?.to_ne_bytes());
    out[16..20].copy_from_slice(&to_u32(dk, "dk")?.to_ne_bytes());
    out[20..24].copy_from_slice(&to_u32(dv, "dv")?.to_ne_bytes());
    Ok(out)
}

/// Mode-aware mHC pre-sublayer stream aggregation: dispatches `Prim::FastMhcPreMix` when `fast`
/// is true (and `n <= 16` on GPU), else exact T2 [`super::mhc_pre_mix`].
pub fn mhc_pre_mix_mode(x_streams: &Array, h_pre: &Array, fast: bool) -> Result<Array> {
    let &[b, t, n, c] = x_streams.shape() else {
        return Err(Error::InvalidArgument(format!(
            "mhc_pre_mix_mode: expected x_streams [B, T, n, C], got {:?}",
            x_streams.shape()
        )));
    };
    if b == 0 || t == 0 || c == 0 || n == 0 {
        return Err(Error::InvalidArgument("mhc_pre_mix_mode: dimensions must be > 0".into()));
    }
    if !fast || n > T1_MHC_MAX_STREAMS || !x_streams.dtype().is_float() {
        return super::mhc_pre_mix(x_streams, h_pre);
    }
    let dt = x_streams.dtype();
    let dev = x_streams.device();
    let hp32 = h_pre.try_reshape(&[b, t, n])?.try_astype(Dtype::F32)?.try_contiguous()?;
    let x_c = x_streams.try_contiguous()?;
    Array::op(Prim::FastMhcPreMix, dt, vec![b, t, c], dev, vec![x_c, hp32])
}

/// Mode-aware fused Sinkhorn-Knopp + post-sublayer mHC residual update: dispatches
/// `Prim::FastMhcSinkhornPost` (1 Metal launch) when `fast` is true and `n <= 16`, else exact T2
/// `sinkhorn_knopp` + `mhc_post_mix`.
pub fn mhc_sinkhorn_post_mix_mode(
    x_streams: &Array,
    sub_out: &Array,
    h_res_logits: &Array,
    h_post: &Array,
    iters: usize,
    fast: bool,
) -> Result<Array> {
    let &[b, t, n, c] = x_streams.shape() else {
        return Err(Error::InvalidArgument(format!(
            "mhc_sinkhorn_post_mix_mode: expected x_streams [B, T, n, C], got {:?}",
            x_streams.shape()
        )));
    };
    if b == 0 || t == 0 || c == 0 || n == 0 {
        return Err(Error::InvalidArgument("mhc_sinkhorn_post_mix_mode: dimensions must be > 0".into()));
    }
    if !fast || n > T1_MHC_MAX_STREAMS || !x_streams.dtype().is_float() {
        let h_res = super::sinkhorn_knopp(h_res_logits, iters)?;
        return super::mhc_post_mix(x_streams, sub_out, &h_res, h_post);
    }
    let dt = x_streams.dtype();
    let dev = x_streams.device();
    let iters32 = u32::try_from(iters).map_err(|_| Error::Unsupported("mHC iters overflow".into()))?;
    let x_c = x_streams.try_contiguous()?;
    let sub_c = sub_out.try_reshape(&[b, t, c])?.try_astype(dt)?.try_contiguous()?;
    let hres_c = h_res_logits.try_reshape(&[b, t, n, n])?.try_astype(Dtype::F32)?.try_contiguous()?;
    let hpost_c = h_post.try_reshape(&[b, t, n])?.try_astype(Dtype::F32)?.try_contiguous()?;
    Array::op(
        Prim::FastMhcSinkhornPost { iters: iters32 },
        dt,
        vec![b, t, n, c],
        dev,
        vec![x_c, sub_c, hres_c, hpost_c],
    )
}

/// Mode-aware Kimi Delta Attention (KDA) recurrence (`alpha: [B, T, Hv, Dk]`):
/// dispatches `Prim::FastKda` (`t1_kda_f32_vec4` / `t1_kda_f32`) when `fast` is true, else
/// `0-ULP` T2 `Array::try_gated_delta_rule`.
pub fn kda_recurrence_mode(
    q: &Array,
    k: &Array,
    v: &Array,
    alpha: &Array,
    beta: &Array,
    state: &Array,
    fast: bool,
) -> Result<(Array, Array)> {
    if !fast {
        return Array::try_gated_delta_rule(q, k, v, alpha, beta, state);
    }
    if q.ndim() != 4 || k.ndim() != 4 || v.ndim() != 4 || alpha.ndim() != 4 || beta.ndim() != 3 || state.ndim() != 4 {
        return Err(Error::InvalidArgument("kda_recurrence_mode: invalid input ranks".into()));
    }
    let (b, t, hk, dk) = (q.shape()[0], q.shape()[1], q.shape()[2], q.shape()[3]);
    let (hv, dv) = (v.shape()[2], v.shape()[3]);
    if k.shape() != [b, t, hk, dk]
        || v.shape() != [b, t, hv, dv]
        || alpha.shape() != [b, t, hv, dk]
        || beta.shape() != [b, t, hv]
        || state.shape() != [b, hv, dv, dk]
        || b == 0
        || t == 0
        || hk == 0
        || hv == 0
        || dv == 0
        || !hv.is_multiple_of(hk)
        || dk == 0
        || dk > reference::linear_attention::MAX_DK
    {
        return Err(Error::InvalidArgument("kda_recurrence_mode: incompatible shapes".into()));
    }
    let dev = q.device();
    let ins = vec![
        q.try_astype(Dtype::F32)?.try_contiguous()?,
        k.try_astype(Dtype::F32)?.try_contiguous()?,
        v.try_astype(Dtype::F32)?.try_contiguous()?,
        alpha.try_astype(Dtype::F32)?.try_contiguous()?,
        beta.try_astype(Dtype::F32)?.try_contiguous()?,
        state.try_astype(Dtype::F32)?.try_contiguous()?,
    ];
    let s_elems = b * hv * dv * dk;
    let y_elems = b * t * hv * dv;
    let packed = Array::op(Prim::FastKda, Dtype::F32, vec![s_elems + y_elems], dev, ins)?;
    let s_out = packed.try_slice(0, 0, s_elems)?.try_reshape(&[b, hv, dv, dk])?;
    let y_out = packed.try_slice(0, s_elems, s_elems + y_elems)?.try_reshape(&[b, t, hv, dv])?;
    Ok((s_out, y_out))
}

pub(crate) fn encode_mhc_pre_gpu(
    (ctx, enc): (&kernels::Context, &crate::eval::NodeEncoder),
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
) -> Result<usize> {
    let dt = node.dtype();
    let &[b, t, n, c] = inputs[0].shape() else {
        return Err(Error::Internal("FastMhcPreMix x_streams not 4-D".into()));
    };
    let bt = b * t;
    let p = mhc_params_bytes(bt, n, c, 0)?;
    enc.set_pipeline(&*ctx.pipeline(&format!("t1_mhc_pre_mix_{}", dt.name()))?);
    enc.set_buffer(0, ins[0].buffer(), inputs[0].offset() * dt.size());
    enc.set_buffer(1, ins[1].buffer(), inputs[1].offset() * Dtype::F32.size());
    enc.set_buffer(2, out.buffer(), 0);
    enc.set_bytes(3, &p);
    enc.dispatch_threadgroups(MTLSize::new(c.div_ceil(THREADGROUP), bt, 1), MTLSize::x(THREADGROUP));
    Ok(1)
}

pub(crate) fn run_mhc_pre_cpu(node: &Array, inputs: &[Array], ins: &[Arc<Storage>]) -> Result<Vec<u32>> {
    let dt = node.dtype();
    let &[b, t, n, c] = inputs[0].shape() else {
        return Err(Error::Internal("FastMhcPreMix x_streams not 4-D".into()));
    };
    let bt = b * t;
    let x_b = read_bits(&ins[0], &inputs[0])?;
    let hp_b = read_bits(&ins[1], &inputs[1])?;
    let (x_o, hp_o) = (inputs[0].offset(), inputs[1].offset());
    let mut out = vec![0u32; bt * c];
    for tok in 0..bt {
        for col in 0..c {
            let mut acc = 0.0f32;
            for s in 0..n {
                let w = f32::from_bits(hp_b[hp_o + tok * n + s]);
                let xv = dt.load(x_b[x_o + (tok * n + s) * c + col]);
                acc = reference::ops::add(acc, reference::ops::mul(w, xv));
            }
            out[tok * c + col] = dt.store(acc);
        }
    }
    Ok(out)
}

pub(crate) fn encode_mhc_sinkhorn_post_gpu(
    (ctx, enc): (&kernels::Context, &crate::eval::NodeEncoder),
    iters: u32,
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
) -> Result<usize> {
    let dt = node.dtype();
    let &[b, t, n, c] = inputs[0].shape() else {
        return Err(Error::Internal("FastMhcSinkhornPost x_streams not 4-D".into()));
    };
    let bt = b * t;
    let p = mhc_params_bytes(bt, n, c, iters)?;
    enc.set_pipeline(&*ctx.pipeline(&format!("t1_mhc_sinkhorn_post_{}", dt.name()))?);
    enc.set_buffer(0, ins[0].buffer(), inputs[0].offset() * dt.size());
    enc.set_buffer(1, ins[1].buffer(), inputs[1].offset() * dt.size());
    enc.set_buffer(2, ins[2].buffer(), inputs[2].offset() * Dtype::F32.size());
    enc.set_buffer(3, ins[3].buffer(), inputs[3].offset() * Dtype::F32.size());
    enc.set_buffer(4, out.buffer(), 0);
    enc.set_bytes(5, &p);
    enc.dispatch_threadgroups(MTLSize::new(c.div_ceil(THREADGROUP), bt, 1), MTLSize::x(THREADGROUP));
    Ok(1)
}

pub(crate) fn run_mhc_sinkhorn_post_cpu(
    iters: u32,
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
) -> Result<Vec<u32>> {
    let dt = node.dtype();
    let &[b, t, n, c] = inputs[0].shape() else {
        return Err(Error::Internal("FastMhcSinkhornPost x_streams not 4-D".into()));
    };
    let bt = b * t;
    let x_b = read_bits(&ins[0], &inputs[0])?;
    let sub_b = read_bits(&ins[1], &inputs[1])?;
    let logits_b = read_bits(&ins[2], &inputs[2])?;
    let hp_b = read_bits(&ins[3], &inputs[3])?;
    let (x_o, sub_o, l_o, hp_o) = (inputs[0].offset(), inputs[1].offset(), inputs[2].offset(), inputs[3].offset());
    let mut out = vec![0u32; bt * n * c];
    let mut hres = vec![0.0f32; n * n];
    for tok in 0..bt {
        let lb = l_o + tok * n * n;
        let mut mx = f32::from_bits(logits_b[lb]);
        for idx in 1..(n * n) {
            mx = mx.max(f32::from_bits(logits_b[lb + idx]));
        }
        for idx in 0..(n * n) {
            hres[idx] = (f32::from_bits(logits_b[lb + idx]) - mx).exp();
        }
        for _ in 0..iters {
            for r in 0..n {
                let mut rsum = 1e-20f32;
                for k in 0..n {
                    rsum += hres[r * n + k];
                }
                for k in 0..n {
                    hres[r * n + k] /= rsum;
                }
            }
            for k in 0..n {
                let mut csum = 1e-20f32;
                for r in 0..n {
                    csum += hres[r * n + k];
                }
                for r in 0..n {
                    hres[r * n + k] /= csum;
                }
            }
        }
        for col in 0..c {
            let sv = dt.load(sub_b[sub_o + tok * c + col]);
            for s in 0..n {
                let mut acc = f32::from_bits(hp_b[hp_o + tok * n + s]) * sv;
                for k in 0..n {
                    acc += hres[s * n + k] * dt.load(x_b[x_o + (tok * n + k) * c + col]);
                }
                out[(tok * n + s) * c + col] = dt.store(acc);
            }
        }
    }
    Ok(out)
}

pub(crate) fn encode_fast_kda_gpu(
    (ctx, enc): (&kernels::Context, &crate::eval::NodeEncoder),
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
) -> Result<usize> {
    let (b, t, hk, dk) = (inputs[0].shape()[0], inputs[0].shape()[1], inputs[0].shape()[2], inputs[0].shape()[3]);
    let (hv, dv) = (inputs[2].shape()[2], inputs[2].shape()[3]);
    let p = kda_params_bytes(b, t, hk, hv, dk, dv)?;
    let vec4_aligned = [0usize, 1, 3, 5].iter().all(|&i| inputs[i].offset().is_multiple_of(4));
    let kname = if dk.is_multiple_of(4) && dk <= 256 && vec4_aligned {
        let ne4 = (dk / 4).div_ceil(32).max(1);
        format!("t1_kda_f32_vec4_e{ne4}")
    } else {
        let ne = dk.div_ceil(32).clamp(1, 8);
        format!("t1_kda_f32_e{ne}")
    };
    enc.set_pipeline(&*ctx.pipeline(&kname)?);
    for (i, (a, s)) in inputs.iter().zip(ins).enumerate() {
        enc.set_buffer(i, s.buffer(), a.offset() * Dtype::F32.size());
    }
    enc.set_buffer(6, out.buffer(), 0);
    enc.set_bytes(7, &p);
    let cols_per_tg = 4usize;
    enc.dispatch_threadgroups(MTLSize::new(dv.div_ceil(cols_per_tg), hv, b), MTLSize::x(cols_per_tg * 32));
    Ok(1)
}
