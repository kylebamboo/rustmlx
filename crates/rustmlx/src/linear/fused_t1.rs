//! Single-token (`B = 1, T = 1`) fused GatedDeltaNet pre-GDR and post-GDR (`0-ULP` T2).
//! Collapses 10-11 non-projection dispatches per GDN layer down to 3 (`gdn_pre_t1`,
//! `gdr_t1_f32`, `gdn_post_norm_t1`) with bit-identical `GPU == CPU` parity.

use crate::alloc::Storage;
use crate::array::{Array, Prim};
use crate::layout::{Win, span};
use crate::{Dtype, Result};
use kernels::metal::MTLSize;
use kernels::THREADGROUP;
use std::sync::Arc;

pub(super) struct GdnPreParams {
    pub(super) hk: u32,
    pub(super) hv: u32,
    pub(super) dk: u32,
    pub(super) dv: u32,
    pub(super) kk: u32,
    pub(super) c_total: u32,
    pub(super) bl_rs: u32,
    pub(super) t: u32,
    pub(super) eps: f32,
    pub(super) q_scale: f32,
    pub(super) al_rs: u32,
    pub(super) qkv_rs: u32,
}

impl GdnPreParams {
    pub(super) fn to_bytes(&self) -> [u8; 48] {
        let mut out = [0u8; 48];
        out[0..4].copy_from_slice(&self.hk.to_ne_bytes());
        out[4..8].copy_from_slice(&self.hv.to_ne_bytes());
        out[8..12].copy_from_slice(&self.dk.to_ne_bytes());
        out[12..16].copy_from_slice(&self.dv.to_ne_bytes());
        out[16..20].copy_from_slice(&self.kk.to_ne_bytes());
        out[20..24].copy_from_slice(&self.c_total.to_ne_bytes());
        out[24..28].copy_from_slice(&self.bl_rs.to_ne_bytes());
        out[28..32].copy_from_slice(&self.t.to_ne_bytes());
        out[32..36].copy_from_slice(&self.eps.to_ne_bytes());
        out[36..40].copy_from_slice(&self.q_scale.to_ne_bytes());
        out[40..44].copy_from_slice(&self.al_rs.to_ne_bytes());
        out[44..48].copy_from_slice(&self.qkv_rs.to_ne_bytes());
        out
    }
}

struct GdnPostParams {
    hv: u32,
    dv: u32,
    out_tiled_hk: u32,
    norm_w_f32: u32,
    sigmoid_gate: u32,
    t: u32,
    z_rs: u32,
    eps: f32,
}

impl GdnPostParams {
    fn to_bytes(&self) -> [u8; 40] {
        let mut out = [0u8; 40];
        out[0..4].copy_from_slice(&self.hv.to_ne_bytes());
        out[4..8].copy_from_slice(&self.dv.to_ne_bytes());
        out[8..12].copy_from_slice(&self.out_tiled_hk.to_ne_bytes());
        out[12..16].copy_from_slice(&self.norm_w_f32.to_ne_bytes());
        out[16..20].copy_from_slice(&self.sigmoid_gate.to_ne_bytes());
        out[20..24].copy_from_slice(&self.t.to_ne_bytes());
        out[24..28].copy_from_slice(&self.z_rs.to_ne_bytes());
        out[32..36].copy_from_slice(&self.eps.to_ne_bytes());
        out
    }
}

pub(super) fn keep_unit_last_stride(a: &Array) -> Result<Array> {
    if a.ndim() == 3 && a.strides()[2] == 1 && a.strides()[1] >= 0 && u32::try_from(a.strides()[1]).is_ok() {
        Ok(a.clone())
    } else {
        a.try_contiguous()
    }
}

pub(super) fn row_stride_3d(a: &Array, default: u32) -> u32 {
    if a.ndim() == 3 && a.shape()[1] > 1 { a.strides()[1] as u32 } else { default }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_pre_gpu(
    (ctx, enc): (&kernels::Context, &crate::eval::NodeEncoder),
    hk: u32,
    hv: u32,
    dk: u32,
    dv: u32,
    kk: u32,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
) -> Result<usize> {
    let dt = inputs[0].dtype();
    let t = u32::try_from(inputs[2].shape().get(1).copied().unwrap_or(1))
        .map_err(|_| crate::Error::Unsupported("GdnPreT1 t overflow".into()))?;
    let kname = format!("gdn_pre_t1_{}", dt.name());
    enc.set_pipeline(&*ctx.pipeline(&kname)?);
    for (j, (a, s)) in inputs.iter().zip(ins).enumerate() {
        enc.set_buffer(j, s.buffer(), a.offset() * a.dtype().size());
    }
    enc.set_buffer(6, out.buffer(), 0);
    let c_total = 2 * hk * dk + hv * dv;
    let params = GdnPreParams {
        hk,
        hv,
        dk,
        dv,
        kk,
        c_total,
        bl_rs: row_stride_3d(&inputs[2], hv),
        t,
        eps: 1e-6,
        q_scale: reference::ops::rsqrt(dk as f32),
        al_rs: row_stride_3d(&inputs[3], hv),
        qkv_rs: c_total,
    };
    enc.set_bytes(7, &params.to_bytes());
    let grid = MTLSize::new((2 * hk + hv) as usize, t as usize, 1);
    enc.dispatch_threadgroups(grid, MTLSize::x(THREADGROUP));
    Ok(1)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_post_gpu(
    (ctx, enc): (&kernels::Context, &crate::eval::NodeEncoder),
    hv: u32,
    dv: u32,
    out_tiled_hk: u32,
    sigmoid_gate: bool,
    eps_bits: u32,
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
) -> Result<usize> {
    let dt = node.dtype();
    let t = u32::try_from(inputs[0].shape().get(1).copied().unwrap_or(1))
        .map_err(|_| crate::Error::Unsupported("GdnPostNormT1 t overflow".into()))?;
    let kname = format!("gdn_post_norm_t1_{}", dt.name());
    enc.set_pipeline(&*ctx.pipeline(&kname)?);
    for (j, (a, s)) in inputs.iter().zip(ins).enumerate() {
        enc.set_buffer(j, s.buffer(), a.offset() * a.dtype().size());
    }
    enc.set_buffer(3, out.buffer(), 0);
    let params = GdnPostParams {
        hv,
        dv,
        out_tiled_hk,
        norm_w_f32: u32::from(inputs[1].dtype() == Dtype::F32),
        sigmoid_gate: u32::from(sigmoid_gate),
        t,
        z_rs: row_stride_3d(&inputs[2], hv * dv),
        eps: f32::from_bits(eps_bits),
    };
    enc.set_bytes(4, &params.to_bytes());
    enc.dispatch_threadgroups(MTLSize::new(hv as usize, t as usize, 1), MTLSize::x(THREADGROUP));
    Ok(1)
}

pub(crate) fn read_bits(st: &Storage, a: &Array) -> Result<Win<u32>> {
    let (lo, hi) = span(a.shape(), a.strides(), a.offset());
    Ok(Win::new(st.read_bits_range(a.dtype(), lo, hi)?, lo))
}

pub(super) fn silu_cpu(x: f32) -> f32 {
    use reference::ops::{add, div};
    div(x, add(1.0, reference::math::exp_f32(-x)))
}

pub(crate) fn sigmoid_cpu(x: f32) -> f32 {
    use reference::ops::{add, div};
    div(1.0, add(1.0, reference::math::exp_f32(-x)))
}

pub(super) fn softplus_cpu(x: f32) -> f32 {
    if reference::fp::flush(x) > 20.0 {
        x
    } else {
        reference::math::log_f32(reference::ops::add(1.0, reference::math::exp_f32(x)))
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_pre_cpu(
    hk: u32,
    hv: u32,
    dk: u32,
    dv: u32,
    kk: u32,
    inputs: &[Array],
    ins: &[Arc<Storage>],
) -> Result<Vec<u32>> {
    use reference::ops::{add, mul, rsqrt};
    let (hk, hv, dk, dv, kk) = (hk as usize, hv as usize, dk as usize, dv as usize, kk as usize);
    let dt = inputs[0].dtype();
    let (xp_b, cw_b, bl_b, al_b, dtb_b, na_b) = (
        read_bits(&ins[0], &inputs[0])?,
        read_bits(&ins[1], &inputs[1])?,
        read_bits(&ins[2], &inputs[2])?,
        read_bits(&ins[3], &inputs[3])?,
        read_bits(&ins[4], &inputs[4])?,
        read_bits(&ins[5], &inputs[5])?,
    );
    let (xpo, wo, bo, ao, dtbo, nao) = (
        inputs[0].offset(),
        inputs[1].offset(),
        inputs[2].offset(),
        inputs[3].offset(),
        inputs[4].offset(),
        inputs[5].offset(),
    );
    let t = inputs[2].shape().get(1).copied().unwrap_or(1);
    let nk = hk * dk;
    let nv = hv * dv;
    let c_total = 2 * nk + nv;
    let t_nk = t * nk;
    let t_nv = t * nv;
    let t_hv = t * hv;
    let mut out = vec![0u32; 2 * t_nk + t_nv + 2 * t_hv];
    let q_scale = rsqrt(dk as f32);

    let conv_silu = |ti: usize, c: usize| -> f32 {
        let mut acc = 0.0f32;
        for j in 0..kk {
            let xj = dt.load(xp_b[xpo + (ti + j) * c_total + c]);
            let wj = dt.load(cw_b[wo + c * kk + j]);
            let prod = mul(xj, wj);
            acc = if j == 0 { prod } else { add(acc, prod) };
        }
        let c_dt = dt.load(dt.store(acc));
        dt.load(dt.store(silu_cpu(c_dt)))
    };

    let bl_rs = row_stride_3d(&inputs[2], hv as u32) as usize;
    let al_rs = row_stride_3d(&inputs[3], hv as u32) as usize;
    for ti in 0..t {
        // Q and K heads
        for tg in 0..2 * hk {
            let is_q = tg < hk;
            let head = if is_q { tg } else { tg - hk };
            let c_base = (if is_q { 0 } else { nk }) + head * dk;
            let mut u_vals = vec![0.0f32; dk];
            let mut sq_vals = vec![0.0f32; dk];
            for d in 0..dk {
                let u = conv_silu(ti, c_base + d);
                u_vals[d] = u;
                sq_vals[d] = mul(u, u);
            }
            let ss = reference::reduce::sum_row_f32(&sq_vals);
            let inv = rsqrt(add(ss, 1e-6));
            let dst_off = (if is_q { 0 } else { t_nk }) + (ti * hk + head) * dk;
            for d in 0..dk {
                let normed = mul(u_vals[d], inv);
                let v = if is_q { mul(normed, q_scale) } else { normed };
                out[dst_off + d] = Dtype::F32.store(v);
            }
        }

        // V heads + alpha/beta
        for h in 0..hv {
            let c_base = 2 * nk + h * dv;
            let v_off = 2 * t_nk + (ti * hv + h) * dv;
            for d in 0..dv {
                out[v_off + d] = Dtype::F32.store(conv_silu(ti, c_base + d));
            }
            let th = ti * hv + h;
            let bf = dt.load(bl_b[bo + ti * bl_rs + h]);
            let beta_v = dt.load(dt.store(sigmoid_cpu(bf)));
            let af = add(dt.load(al_b[ao + ti * al_rs + h]), f32::from_bits(dtb_b[dtbo + h]));
            let alpha_v = reference::math::exp_f32(mul(f32::from_bits(na_b[nao + h]), softplus_cpu(af)));
            out[2 * t_nk + t_nv + th] = Dtype::F32.store(alpha_v);
            out[2 * t_nk + t_nv + t_hv + th] = Dtype::F32.store(beta_v);
        }
    }

    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_post_cpu(
    hv: u32,
    dv: u32,
    out_tiled_hk: u32,
    sigmoid_gate: bool,
    eps_bits: u32,
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
) -> Result<Vec<u32>> {
    use reference::ops::{add, div, mul, rsqrt};
    let (hv, dv, hk) = (hv as usize, dv as usize, out_tiled_hk as usize);
    let dt = node.dtype();
    let eps = f32::from_bits(eps_bits);
    let (yb, nwb, zb) = (
        read_bits(&ins[0], &inputs[0])?,
        read_bits(&ins[1], &inputs[1])?,
        read_bits(&ins[2], &inputs[2])?,
    );
    let (yo, nwo, zo) = (inputs[0].offset(), inputs[1].offset(), inputs[2].offset());
    let t = inputs[0].shape().get(1).copied().unwrap_or(1);
    let nw_dt = inputs[1].dtype();
    let mut out = vec![0u32; t * hv * dv];

    let z_rs = row_stride_3d(&inputs[2], (hv * dv) as u32) as usize;
    for ti in 0..t {
        for h in 0..hv {
            let base = (ti * hv + h) * dv;
            let z_base = ti * z_rs + h * dv;
            let mut o_vals = vec![0.0f32; dv];
            let mut sq = vec![0.0f32; dv];
            for d in 0..dv {
                let o = dt.load(dt.store(f32::from_bits(yb[yo + base + d])));
                o_vals[d] = o;
                sq[d] = mul(o, o);
            }
            let ss = reference::reduce::sum_row_f32(&sq);
            let r = rsqrt(add(div(ss, dv as f32), eps));
            let dst_h = if let Some(rr) = hv.checked_div(hk) {
                (h % rr) * hk + (h / rr)
            } else {
                h
            };
            let dst_base = (ti * hv + dst_h) * dv;
            for d in 0..dv {
                let n = dt.load(dt.store(mul(mul(o_vals[d], r), 1.0)));
                let nw = nw_dt.load(nwb[nwo + d]);
                let m = if nw_dt == Dtype::F32 {
                    mul(n, nw)
                } else {
                    dt.load(dt.store(mul(n, nw)))
                };
                let zf = dt.load(zb[zo + z_base + d]);
                let gate = if sigmoid_gate { sigmoid_cpu(zf) } else { silu_cpu(zf) };
                out[dst_base + d] = dt.store(mul(m, gate));
            }
        }
    }
    Ok(out)
}

/// Dispatch helper called from `GatedDeltaNet::forward_adapted_spec` and `gdn_batch_tokens_step`
/// when `B == 1, T in 1..=GDN_FUSED_MAX_T`, `lora.is_none()`, `conv_w.dtype() == dt`, `dk <= 256`.
/// Supports `capture_spec_steps` via `spec::gdr_with_steps` (0-ULP identical to unfused path).
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(crate) fn forward_t1_fused(
    st_conv: &Array,
    qkv: &Array,
    conv_w: &Array,
    bl: &Array,
    al: &Array,
    dt_bias: &Array,
    neg_a: &Array,
    st_s: &Array,
    norm_w: &Array,
    z: &Array,
    hk: usize,
    hv: usize,
    dk: usize,
    dv: usize,
    kk: usize,
    out_tiled_hk: usize,
    sigmoid_gate: bool,
    eps: f32,
    capture_spec_steps: bool,
) -> Result<(Array, Array, Array, Vec<super::LinearState>, Vec<Array>)> {
    let dt = st_conv.dtype();
    let dev = st_conv.device();
    let t = qkv.shape()[1];
    let nk = hk * dk;
    let nv = hv * dv;
    let t_nk = t * nk;
    let t_nv = t * nv;
    let t_hv = t * hv;
    let pre_len = 2 * t_nk + t_nv + 2 * t_hv;
    let xp = Array::try_concatenate(&[st_conv, qkv], 1)?.try_contiguous()?;
    let conv_next = xp.try_slice(1, t, t + kk - 1)?.try_copy()?;

    let pre_ins = vec![
        xp.clone(),
        conv_w.try_contiguous()?,
        keep_unit_last_stride(bl)?,
        keep_unit_last_stride(al)?,
        dt_bias.try_contiguous()?,
        neg_a.try_contiguous()?,
    ];
    let pre = Array::op(
        Prim::GdnPreT1 {
            hk: hk as u32,
            hv: hv as u32,
            dk: dk as u32,
            dv: dv as u32,
            kk: kk as u32,
        },
        Dtype::F32,
        vec![pre_len],
        dev,
        pre_ins,
    )?;

    let q = pre.try_slice(0, 0, t_nk)?.try_reshape(&[1, t, hk, dk])?;
    let k = pre.try_slice(0, t_nk, 2 * t_nk)?.try_reshape(&[1, t, hk, dk])?;
    let v = pre.try_slice(0, 2 * t_nk, 2 * t_nk + t_nv)?.try_reshape(&[1, t, hv, dv])?;
    let alpha = pre.try_slice(0, 2 * t_nk + t_nv, 2 * t_nk + t_nv + t_hv)?.try_reshape(&[1, t, hv])?;
    let beta = pre.try_slice(0, 2 * t_nk + t_nv + t_hv, pre_len)?.try_reshape(&[1, t, hv])?;

    let (s1, y, steps) = super::spec::gdr_with_steps(
        &xp,
        kk,
        &q,
        &k,
        &v,
        &alpha,
        &beta,
        st_s,
        t,
        capture_spec_steps,
    )?;

    let post_ins = vec![y.try_contiguous()?, norm_w.try_contiguous()?, keep_unit_last_stride(z)?];
    let post = Array::op(
        Prim::GdnPostNormT1 {
            hv: hv as u32,
            dv: dv as u32,
            out_tiled_hk: out_tiled_hk as u32,
            sigmoid_gate,
            eps_bits: eps.to_bits(),
        },
        dt,
        vec![1, t, nv],
        dev,
        post_ins,
    )?;
    let lazy_keep = if capture_spec_steps && t > 1 {
        vec![xp, pre]
    } else {
        Vec::new()
    };
    Ok((post, conv_next, s1, steps, lazy_keep))
}
