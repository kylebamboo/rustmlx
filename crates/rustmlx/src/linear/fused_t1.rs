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

struct GdnPreParams {
    hk: u32,
    hv: u32,
    dk: u32,
    dv: u32,
    kk: u32,
    c_total: u32,
    write_conv_f32: u32,
    eps: f32,
    q_scale: f32,
}

impl GdnPreParams {
    fn to_bytes(&self) -> [u8; 40] {
        let mut out = [0u8; 40];
        out[0..4].copy_from_slice(&self.hk.to_ne_bytes());
        out[4..8].copy_from_slice(&self.hv.to_ne_bytes());
        out[8..12].copy_from_slice(&self.dk.to_ne_bytes());
        out[12..16].copy_from_slice(&self.dv.to_ne_bytes());
        out[16..20].copy_from_slice(&self.kk.to_ne_bytes());
        out[20..24].copy_from_slice(&self.c_total.to_ne_bytes());
        out[24..28].copy_from_slice(&self.write_conv_f32.to_ne_bytes());
        // 28..32: _pad
        out[32..36].copy_from_slice(&self.eps.to_ne_bytes());
        out[36..40].copy_from_slice(&self.q_scale.to_ne_bytes());
        out
    }
}

struct GdnPostParams {
    hv: u32,
    dv: u32,
    out_tiled_hk: u32,
    norm_w_f32: u32,
    sigmoid_gate: u32,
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
        // 20..32: _pad0..2
        out[32..36].copy_from_slice(&self.eps.to_ne_bytes());
        // 36..40: _pad3
        out
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_pre_gpu(
    (ctx, enc): (&kernels::Context, &crate::eval::NodeEncoder),
    hk: u32,
    hv: u32,
    dk: u32,
    dv: u32,
    kk: u32,
    write_conv_f32: bool,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
) -> Result<usize> {
    let dt = inputs[0].dtype();
    let kname = format!("gdn_pre_t1_{}", dt.name());
    enc.set_pipeline(&*ctx.pipeline(&kname)?);
    for (j, (a, s)) in inputs.iter().zip(ins).enumerate() {
        enc.set_buffer(j, s.buffer(), a.offset() * a.dtype().size());
    }
    enc.set_buffer(7, out.buffer(), 0);
    let c_total = 2 * hk * dk + hv * dv;
    let params = GdnPreParams {
        hk,
        hv,
        dk,
        dv,
        kk,
        c_total,
        write_conv_f32: u32::from(write_conv_f32),
        eps: 1e-6,
        q_scale: reference::ops::rsqrt(dk as f32),
    };
    enc.set_bytes(8, &params.to_bytes());
    let grid = MTLSize::x((2 * hk + hv) as usize);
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
        eps: f32::from_bits(eps_bits),
    };
    enc.set_bytes(4, &params.to_bytes());
    enc.dispatch_threadgroups(MTLSize::x(hv as usize), MTLSize::x(THREADGROUP));
    Ok(1)
}

fn read_bits(st: &Storage, a: &Array) -> Result<Win<u32>> {
    let (lo, hi) = span(a.shape(), a.strides(), a.offset());
    Ok(Win::new(st.read_bits_range(a.dtype(), lo, hi)?, lo))
}

fn silu_cpu(x: f32) -> f32 {
    use reference::ops::{add, div};
    div(x, add(1.0, reference::math::exp_f32(-x)))
}

fn sigmoid_cpu(x: f32) -> f32 {
    use reference::ops::{add, div};
    div(1.0, add(1.0, reference::math::exp_f32(-x)))
}

fn softplus_cpu(x: f32) -> f32 {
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
    write_conv_f32: bool,
    inputs: &[Array],
    ins: &[Arc<Storage>],
) -> Result<Vec<u32>> {
    use reference::ops::{add, mul, rsqrt};
    let (hk, hv, dk, dv, kk) = (hk as usize, hv as usize, dk as usize, dv as usize, kk as usize);
    let dt = inputs[0].dtype();
    let (st_b, qkv_b, cw_b, bl_b, al_b, dtb_b, na_b) = (
        read_bits(&ins[0], &inputs[0])?,
        read_bits(&ins[1], &inputs[1])?,
        read_bits(&ins[2], &inputs[2])?,
        read_bits(&ins[3], &inputs[3])?,
        read_bits(&ins[4], &inputs[4])?,
        read_bits(&ins[5], &inputs[5])?,
        read_bits(&ins[6], &inputs[6])?,
    );
    let (so, qo, wo, bo, ao, dtbo, nao) = (
        inputs[0].offset(),
        inputs[1].offset(),
        inputs[2].offset(),
        inputs[3].offset(),
        inputs[4].offset(),
        inputs[5].offset(),
        inputs[6].offset(),
    );
    let nk = hk * dk;
    let nv = hv * dv;
    let c_total = 2 * nk + nv;
    let k_prev = kk - 1;
    let conv_off = if write_conv_f32 { k_prev * c_total } else { 0 };
    let mut out = vec![0u32; conv_off + 2 * nk + nv + 2 * hv];
    let q_scale = rsqrt(dk as f32);

    let conv_silu = |c: usize| -> f32 {
        let mut acc = 0.0f32;
        for j in 0..kk {
            let xj = if j < k_prev {
                dt.load(st_b[so + j * c_total + c])
            } else {
                dt.load(qkv_b[qo + c])
            };
            let wj = dt.load(cw_b[wo + c * kk + j]);
            let prod = mul(xj, wj);
            acc = if j == 0 { prod } else { add(acc, prod) };
        }
        let c_dt = dt.load(dt.store(acc));
        dt.load(dt.store(silu_cpu(c_dt)))
    };

    if write_conv_f32 {
        for c in 0..c_total {
            for j in 0..k_prev.saturating_sub(1) {
                out[j * c_total + c] = Dtype::F32.store(dt.load(st_b[so + (j + 1) * c_total + c]));
            }
            if k_prev > 0 {
                out[(k_prev - 1) * c_total + c] = Dtype::F32.store(dt.load(qkv_b[qo + c]));
            }
        }
    }

    // Q and K heads
    for tg in 0..2 * hk {
        let is_q = tg < hk;
        let head = if is_q { tg } else { tg - hk };
        let c_base = (if is_q { 0 } else { nk }) + head * dk;
        let mut u_vals = vec![0.0f32; dk];
        let mut sq_vals = vec![0.0f32; dk];
        for d in 0..dk {
            let u = conv_silu(c_base + d);
            u_vals[d] = u;
            sq_vals[d] = mul(u, u);
        }
        let ss = reference::reduce::sum_row_f32(&sq_vals);
        let inv = rsqrt(add(ss, 1e-6));
        let dst_off = conv_off + (if is_q { 0 } else { nk }) + head * dk;
        for d in 0..dk {
            let normed = mul(u_vals[d], inv);
            let v = if is_q { mul(normed, q_scale) } else { normed };
            out[dst_off + d] = Dtype::F32.store(v);
        }
    }

    // V heads + alpha/beta
    for h in 0..hv {
        let c_base = 2 * nk + h * dv;
        let v_off = conv_off + 2 * nk + h * dv;
        for d in 0..dv {
            out[v_off + d] = Dtype::F32.store(conv_silu(c_base + d));
        }
        let bf = dt.load(bl_b[bo + h]);
        let beta_v = dt.load(dt.store(sigmoid_cpu(bf)));
        let af = add(dt.load(al_b[ao + h]), f32::from_bits(dtb_b[dtbo + h]));
        let alpha_v = reference::math::exp_f32(mul(f32::from_bits(na_b[nao + h]), softplus_cpu(af)));
        out[conv_off + 2 * nk + nv + h] = Dtype::F32.store(alpha_v);
        out[conv_off + 2 * nk + nv + hv + h] = Dtype::F32.store(beta_v);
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
    let nw_dt = inputs[1].dtype();
    let mut out = vec![0u32; hv * dv];

    for h in 0..hv {
        let base = h * dv;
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
        let dst_base = dst_h * dv;
        for d in 0..dv {
            let n = dt.load(dt.store(mul(mul(o_vals[d], r), 1.0)));
            let nw = nw_dt.load(nwb[nwo + d]);
            let m = if nw_dt == Dtype::F32 {
                mul(n, nw)
            } else {
                dt.load(dt.store(mul(n, nw)))
            };
            let zf = dt.load(zb[zo + base + d]);
            let gate = if sigmoid_gate { sigmoid_cpu(zf) } else { silu_cpu(zf) };
            out[dst_base + d] = dt.store(mul(m, gate));
        }
    }
    Ok(out)
}

/// Dispatch helper called from `GatedDeltaNet::forward_adapted_spec` when `B == 1, T == 1`,
/// `!capture_steps`, `lora[4].is_none()`, `conv_w.dtype() == dt`, and `dk <= 256`.
#[allow(clippy::too_many_arguments)]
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
) -> Result<(Array, Array, Array)> {
    let dt = st_conv.dtype();
    let dev = st_conv.device();
    let nk = hk * dk;
    let nv = hv * dv;
    let c_total = 2 * nk + nv;
    let k_prev = kk - 1;
    let write_conv_f32 = dt == Dtype::F32;
    let conv_off = if write_conv_f32 { k_prev * c_total } else { 0 };
    let pre_len = conv_off + 2 * nk + nv + 2 * hv;

    let pre_ins = vec![
        st_conv.try_contiguous()?,
        qkv.try_contiguous()?,
        conv_w.try_contiguous()?,
        bl.try_contiguous()?,
        al.try_contiguous()?,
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
            write_conv_f32,
        },
        Dtype::F32,
        vec![pre_len],
        dev,
        pre_ins,
    )?;

    let conv_next = if write_conv_f32 {
        pre.try_slice(0, 0, conv_off)?.try_reshape(&[1, k_prev, c_total])?
    } else {
        let xp = Array::try_concatenate(&[st_conv, qkv], 1)?;
        xp.try_slice(1, 1, kk)?.try_copy()?
    };
    let q = pre.try_slice(0, conv_off, conv_off + nk)?.try_reshape(&[1, 1, hk, dk])?;
    let k = pre.try_slice(0, conv_off + nk, conv_off + 2 * nk)?.try_reshape(&[1, 1, hk, dk])?;
    let v = pre.try_slice(0, conv_off + 2 * nk, conv_off + 2 * nk + nv)?.try_reshape(&[1, 1, hv, dv])?;
    let alpha = pre.try_slice(0, conv_off + 2 * nk + nv, conv_off + 2 * nk + nv + hv)?.try_reshape(&[1, 1, hv])?;
    let beta = pre.try_slice(0, conv_off + 2 * nk + nv + hv, pre_len)?.try_reshape(&[1, 1, hv])?;

    let (s1, y) = Array::try_gated_delta_rule(&q, &k, &v, &alpha, &beta, st_s)?;

    let post_ins = vec![y.try_contiguous()?, norm_w.try_contiguous()?, z.try_contiguous()?];
    let post = Array::op(
        Prim::GdnPostNormT1 {
            hv: hv as u32,
            dv: dv as u32,
            out_tiled_hk: out_tiled_hk as u32,
            sigmoid_gate,
            eps_bits: eps.to_bits(),
        },
        dt,
        vec![1, 1, nv],
        dev,
        post_ins,
    )?;
    Ok((post, conv_next, s1))
}
