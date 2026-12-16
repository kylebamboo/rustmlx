//! Zero-copy pointer-array batched GatedDeltaNet decode (`B >= 2`, `T = 1` per slot, `0-ULP` T2).
//!
//! Collapses `30 x (4*Concat + 4*Copy + 4*GdnPreT1 + 4*GatedDeltaRule + 4*GdnPostNormT1 + Concat)`
//! (`630` dispatches/step at `B = 4`) down to `4` batched dispatches/layer (`120` dispatches/step)
//! with **zero** `S`-state input or output copies via Metal 3 `gpuAddress` + `useResource`.

use super::fused_t1::{GdnPreParams, keep_unit_last_stride, read_bits, row_stride_3d, sigmoid_cpu, silu_cpu, softplus_cpu};
use crate::alloc::Storage;
use crate::array::{Array, Prim};
use crate::{Dtype, Error, Result};
use kernels::metal::MTLSize;
use kernels::{GdrParams, THREADGROUP};
use reference::linear_attention::GdrDims;
use std::sync::Arc;

/// Value columns per threadgroup (`RX_GDR_COLS` in `linear_attention.metal`).
const GDR_COLS: usize = 4;

/// Maximum slots in one pointer-array batched GDN dispatch (fits 128-byte inline constant buffer).
pub(crate) const MAX_GDN_BATCH: usize = 16;

fn gpu_ptrs_bytes(arrays: &[Array], storages: &[Arc<Storage>], enc: &crate::eval::NodeEncoder) -> Result<Vec<u8>> {
    if arrays.is_empty() || arrays.len() > MAX_GDN_BATCH {
        return Err(Error::Unsupported(format!(
            "batched GDN requires 1..={MAX_GDN_BATCH} slots, got {}",
            arrays.len()
        )));
    }
    let mut out = Vec::with_capacity(arrays.len() * 8);
    for (a, s) in arrays.iter().zip(storages) {
        enc.use_resource(s.buffer(), false);
        let byte_off = a
            .offset()
            .checked_mul(a.dtype().size())
            .and_then(|o| u64::try_from(o).ok())
            .ok_or_else(|| Error::Internal("GDN buffer byte offset overflow".into()))?;
        let addr = s
            .buffer()
            .gpu_address()
            .checked_add(byte_off)
            .ok_or_else(|| Error::Internal("GDN buffer gpuAddress overflow".into()))?;
        out.extend_from_slice(&addr.to_ne_bytes());
    }
    Ok(out)
}

pub(crate) fn encode_conv_shift_gpu(
    (ctx, enc): (&kernels::Context, &crate::eval::NodeEncoder),
    kk: u32,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
) -> Result<usize> {
    let qkv = &inputs[0];
    let dt = qkv.dtype();
    let b = inputs.len().saturating_sub(1);
    let c_total = u32::try_from(qkv.shape()[2]).map_err(|_| Error::Unsupported("GdnConvShift c_total overflow".into()))?;
    let b_u32 = u32::try_from(b).map_err(|_| Error::Unsupported("GdnConvShift b overflow".into()))?;
    let qkv_rs = row_stride_3d(qkv, c_total);
    let ptrs = gpu_ptrs_bytes(&inputs[1..], &ins[1..], enc)?;
    let mut params = [0u8; 16];
    params[0..4].copy_from_slice(&c_total.to_ne_bytes());
    params[4..8].copy_from_slice(&kk.to_ne_bytes());
    params[8..12].copy_from_slice(&b_u32.to_ne_bytes());
    params[12..16].copy_from_slice(&qkv_rs.to_ne_bytes());
    enc.set_pipeline(&*ctx.pipeline(&format!("gdn_conv_shift_batch_{}", dt.name()))?);
    enc.set_buffer(0, ins[0].buffer(), qkv.offset() * dt.size());
    enc.set_bytes(1, &ptrs);
    enc.set_buffer(2, out.buffer(), 0);
    enc.set_bytes(3, &params);
    enc.dispatch_threadgroups(MTLSize::new((c_total as usize).div_ceil(THREADGROUP), b, 1), MTLSize::x(THREADGROUP));
    Ok(1)
}

pub(crate) fn run_conv_shift_cpu(kk: u32, inputs: &[Array], ins: &[Arc<Storage>]) -> Result<Vec<u32>> {
    let qkv = &inputs[0];
    let b = inputs.len().saturating_sub(1);
    let c_total = qkv.shape()[2];
    let k1 = (kk as usize).saturating_sub(1);
    if k1 == 0 || b == 0 {
        return Ok(Vec::new());
    }
    let qkv_b = read_bits(&ins[0], qkv)?;
    let qkv_o = qkv.offset();
    let qkv_rs = row_stride_3d(qkv, c_total as u32) as usize;
    let mut out = vec![0u32; b * k1 * c_total];
    for bi in 0..b {
        let cin_b = read_bits(&ins[1 + bi], &inputs[1 + bi])?;
        let cin_o = inputs[1 + bi].offset();
        let dst_b = bi * k1 * c_total;
        for j in 0..k1.saturating_sub(1) {
            for c in 0..c_total {
                out[dst_b + j * c_total + c] = cin_b[cin_o + (j + 1) * c_total + c];
            }
        }
        for c in 0..c_total {
            out[dst_b + (k1 - 1) * c_total + c] = qkv_b[qkv_o + bi * qkv_rs + c];
        }
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_pre_batch_gpu(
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
    let b = inputs.len().saturating_sub(6);
    let b_u32 = u32::try_from(b).map_err(|_| Error::Unsupported("GdnPreBatch1 b overflow".into()))?;
    let c_total = 2 * hk * dk + hv * dv;
    let ptrs = gpu_ptrs_bytes(&inputs[6..], &ins[6..], enc)?;
    enc.set_pipeline(&*ctx.pipeline(&format!("gdn_pre_batch_t1_{}", dt.name()))?);
    for (j, (a, s)) in inputs[..6].iter().zip(&ins[..6]).enumerate() {
        enc.set_buffer(j, s.buffer(), a.offset() * a.dtype().size());
    }
    enc.set_buffer(6, out.buffer(), 0);
    let params = GdnPreParams {
        hk,
        hv,
        dk,
        dv,
        kk,
        c_total,
        bl_rs: row_stride_3d(&inputs[2], hv),
        t: b_u32,
        eps: 1e-6,
        q_scale: reference::ops::rsqrt(dk as f32),
        al_rs: row_stride_3d(&inputs[3], hv),
        qkv_rs: row_stride_3d(&inputs[0], c_total),
    };
    enc.set_bytes(7, &params.to_bytes());
    enc.set_bytes(8, &ptrs);
    enc.dispatch_threadgroups(MTLSize::new((2 * hk + hv) as usize, b, 1), MTLSize::x(THREADGROUP));
    Ok(1)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_pre_batch_cpu(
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
    let b = inputs.len().saturating_sub(6);
    let (qkv_b, cw_b, bl_b, al_b, dtb_b, na_b) = (
        read_bits(&ins[0], &inputs[0])?,
        read_bits(&ins[1], &inputs[1])?,
        read_bits(&ins[2], &inputs[2])?,
        read_bits(&ins[3], &inputs[3])?,
        read_bits(&ins[4], &inputs[4])?,
        read_bits(&ins[5], &inputs[5])?,
    );
    let (qkvo, wo, bo, ao, dtbo, nao) = (
        inputs[0].offset(),
        inputs[1].offset(),
        inputs[2].offset(),
        inputs[3].offset(),
        inputs[4].offset(),
        inputs[5].offset(),
    );
    let (nk, nv) = (hk * dk, hv * dv);
    let c_total = 2 * nk + nv;
    let qkv_rs = row_stride_3d(&inputs[0], c_total as u32) as usize;
    let bl_rs = row_stride_3d(&inputs[2], hv as u32) as usize;
    let al_rs = row_stride_3d(&inputs[3], hv as u32) as usize;
    let (b_nk, b_nv, b_hv) = (b * nk, b * nv, b * hv);
    let mut out = vec![0u32; 2 * b_nk + b_nv + 2 * b_hv];
    let q_scale = rsqrt(dk as f32);

    for bi in 0..b {
        let cin_b = read_bits(&ins[6 + bi], &inputs[6 + bi])?;
        let cin_o = inputs[6 + bi].offset();
        let conv_silu = |c: usize| -> f32 {
            let mut acc = 0.0f32;
            for j in 0..kk {
                let xj = if j + 1 < kk {
                    dt.load(cin_b[cin_o + j * c_total + c])
                } else {
                    dt.load(qkv_b[qkvo + bi * qkv_rs + c])
                };
                let wj = dt.load(cw_b[wo + c * kk + j]);
                let prod = mul(xj, wj);
                acc = if j == 0 { prod } else { add(acc, prod) };
            }
            let c_dt = dt.load(dt.store(acc));
            dt.load(dt.store(silu_cpu(c_dt)))
        };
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
            let inv = rsqrt(add(reference::reduce::sum_row_f32(&sq_vals), 1e-6));
            let dst_off = (if is_q { 0 } else { b_nk }) + (bi * hk + head) * dk;
            for d in 0..dk {
                let normed = mul(u_vals[d], inv);
                out[dst_off + d] = Dtype::F32.store(if is_q { mul(normed, q_scale) } else { normed });
            }
        }
        for h in 0..hv {
            let c_base = 2 * nk + h * dv;
            let v_off = 2 * b_nk + (bi * hv + h) * dv;
            for d in 0..dv {
                out[v_off + d] = Dtype::F32.store(conv_silu(c_base + d));
            }
            let bh = bi * hv + h;
            let beta_v = dt.load(dt.store(sigmoid_cpu(dt.load(bl_b[bo + bi * bl_rs + h]))));
            let af = add(dt.load(al_b[ao + bi * al_rs + h]), f32::from_bits(dtb_b[dtbo + h]));
            let alpha_v = reference::math::exp_f32(mul(f32::from_bits(na_b[nao + h]), softplus_cpu(af)));
            out[2 * b_nk + b_nv + bh] = Dtype::F32.store(alpha_v);
            out[2 * b_nk + b_nv + b_hv + bh] = Dtype::F32.store(beta_v);
        }
    }
    Ok(out)
}

pub(crate) fn encode_gdr_batch_gpu(
    (ctx, enc): (&kernels::Context, &crate::eval::NodeEncoder),
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
) -> Result<usize> {
    let (q, v) = (&inputs[0], &inputs[2]);
    let (b, hk, dk) = (q.shape()[0], q.shape()[2], q.shape()[3]);
    let (hv, dv) = (v.shape()[2], v.shape()[3]);
    let ne = dk.div_ceil(32);
    let ptrs = gpu_ptrs_bytes(&inputs[5..], &ins[5..], enc)?;
    let p = GdrParams {
        b: u32::try_from(b).map_err(|_| Error::Unsupported("GdnGdrBatch1 b overflow".into()))?,
        t: 1,
        hk: hk as u32,
        hv: hv as u32,
        dk: dk as u32,
        dv: dv as u32,
    };
    enc.set_pipeline(&*ctx.pipeline(&format!("gdr_t1_batch_f32_e{ne}"))?);
    for j in 0..5 {
        enc.set_buffer(j, ins[j].buffer(), inputs[j].offset() * 4);
    }
    enc.set_bytes(5, &ptrs);
    enc.set_buffer(6, out.buffer(), 0);
    enc.set_bytes(7, &p.to_bytes());
    enc.dispatch_threadgroups(MTLSize::new(dv.div_ceil(GDR_COLS), hv, b), MTLSize::x(GDR_COLS * 32));
    Ok(1)
}

pub(crate) fn run_gdr_batch_cpu(inputs: &[Array], ins: &[Arc<Storage>]) -> Result<Vec<u32>> {
    let (q, v) = (&inputs[0], &inputs[2]);
    let (b, hk, dk) = (q.shape()[0], q.shape()[2], q.shape()[3]);
    let (hv, dv) = (v.shape()[2], v.shape()[3]);
    let d = GdrDims { b, t: 1, hk, hv, dk, dv };
    let to_f32 = |i: usize| -> Result<Vec<f32>> {
        let a = &inputs[i];
        let w = read_bits(&ins[i], a)?;
        Ok((0..a.size()).map(|k| f32::from_bits(w[a.offset() + k])).collect())
    };
    let (qv, kv, vv, av, bv) = (to_f32(0)?, to_f32(1)?, to_f32(2)?, to_f32(3)?, to_f32(4)?);
    let s_total = d.state_len();
    let mut out = vec![0u32; s_total + d.y_len()];
    for bi in 0..b {
        let sb = read_bits(&ins[5 + bi], &inputs[5 + bi])?;
        let so = inputs[5 + bi].offset();
        for h in 0..hv {
            for j in 0..dv {
                let in_row = (h * dv + j) * dk;
                let out_row = ((bi * hv + h) * dv + j) * dk;
                let mut s_col: Vec<f32> = (0..dk).map(|i| f32::from_bits(sb[so + in_row + i])).collect();
                let y = reference::linear_attention::column(&d, &qv, &kv, &vv, &av, &bv, bi, h, j, &mut s_col);
                for i in 0..dk {
                    out[out_row + i] = Dtype::F32.store(s_col[i]);
                }
                out[s_total + (bi * hv + h) * dv + j] = Dtype::F32.store(y[0]);
            }
        }
    }
    Ok(out)
}

/// Zero-copy pointer-array batched 1-token GDN step across `B` slots (`2 <= B <= MAX_GDN_BATCH`).
/// Returns `(post [1, B, Hv*Dv], Vec<LinearState>)` with `0` `S`-state copies and `0-ULP` parity.
///
/// Note: each returned `LinearState` holds a zero-copy slice into the shared `B`-slot `packed`
/// (`s1_all`) and `conv_next_all` buffers. In normal batched decode all slots advance together so
/// the prior batch's buffers drop on the next step (`KvCache::checkpoint` deep-copies); any path
/// that parks a single slot indefinitely without checkpointing should call `try_copy()` on its
/// `LinearState` fields to avoid pinning the whole batch allocation.
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_batch_1tok(
    st_convs: &[&Array],
    st_ss: &[&Array],
    qkv: &Array,
    conv_w: &Array,
    bl: &Array,
    al: &Array,
    dt_bias: &Array,
    neg_a: &Array,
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
) -> Result<(Array, Vec<super::LinearState>)> {
    let b = st_convs.len();
    let dt = qkv.dtype();
    let dev = qkv.device();
    let (nk, nv) = (hk * dk, hv * dv);
    let c_total = 2 * nk + nv;
    let qkv_u = keep_unit_last_stride(qkv)?;
    let bl_u = keep_unit_last_stride(bl)?;
    let al_u = keep_unit_last_stride(al)?;
    let z_u = keep_unit_last_stride(z)?;

    // 1. Shift conv windows for all B slots in ONE dispatch (zero Concat, zero per-slot Copy).
    let conv_next_all = if kk > 1 {
        let mut c_ins = Vec::with_capacity(1 + b);
        c_ins.push(qkv_u.clone());
        for &c in st_convs {
            c_ins.push(c.try_contiguous()?);
        }
        Some(Array::op(Prim::GdnConvShiftBatch { kk: kk as u32 }, dt, vec![b, kk - 1, c_total], dev, c_ins)?)
    } else {
        None
    };

    // 2. Fused pre-GDR across all B slots reading per-slot `conv_in` via GPU pointer array.
    let (b_nk, b_nv, b_hv) = (b * nk, b * nv, b * hv);
    let pre_len = 2 * b_nk + b_nv + 2 * b_hv;
    let mut pre_ins = Vec::with_capacity(6 + b);
    pre_ins.push(qkv_u);
    pre_ins.push(conv_w.try_contiguous()?);
    pre_ins.push(bl_u);
    pre_ins.push(al_u);
    pre_ins.push(dt_bias.try_contiguous()?);
    pre_ins.push(neg_a.try_contiguous()?);
    for &c in st_convs {
        pre_ins.push(c.try_contiguous()?);
    }
    let pre = Array::op(
        Prim::GdnPreBatch1 { hk: hk as u32, hv: hv as u32, dk: dk as u32, dv: dv as u32, kk: kk as u32 },
        Dtype::F32,
        vec![pre_len],
        dev,
        pre_ins,
    )?;
    let q = pre.try_slice(0, 0, b_nk)?.try_reshape(&[b, 1, hk, dk])?;
    let k = pre.try_slice(0, b_nk, 2 * b_nk)?.try_reshape(&[b, 1, hk, dk])?;
    let v = pre.try_slice(0, 2 * b_nk, 2 * b_nk + b_nv)?.try_reshape(&[b, 1, hv, dv])?;
    let alpha = pre.try_slice(0, 2 * b_nk + b_nv, 2 * b_nk + b_nv + b_hv)?.try_reshape(&[b, 1, hv])?;
    let beta = pre.try_slice(0, 2 * b_nk + b_nv + b_hv, pre_len)?.try_reshape(&[b, 1, hv])?;

    // 3. Zero-copy pointer-array GDR recurrence across all B slots (`grid = (Dv/4, Hv, B)`).
    let s_total = b * hv * dv * dk;
    let y_total = b * hv * dv;
    let mut gdr_ins = Vec::with_capacity(5 + b);
    gdr_ins.push(q);
    gdr_ins.push(k);
    gdr_ins.push(v);
    gdr_ins.push(alpha);
    gdr_ins.push(beta);
    for &s in st_ss {
        gdr_ins.push(s.try_contiguous()?);
    }
    let packed = Array::op(Prim::GdnGdrBatch1, Dtype::F32, vec![s_total + y_total], dev, gdr_ins)?;
    let s1_all = packed.try_slice(0, 0, s_total)?.try_reshape(&[b, hv, dv, dk])?;
    let y_all = packed.try_slice(0, s_total, s_total + y_total)?.try_reshape(&[1, b, hv, dv])?;

    // 4. Batched post-norm + gate across all B slots directly into `[1, B, Hv*Dv]` (zero Concat).
    let post = Array::op(
        Prim::GdnPostNormT1 {
            hv: hv as u32,
            dv: dv as u32,
            out_tiled_hk: out_tiled_hk as u32,
            sigmoid_gate,
            eps_bits: eps.to_bits(),
        },
        dt,
        vec![1, b, nv],
        dev,
        vec![y_all, norm_w.try_contiguous()?, z_u],
    )?;

    let mut next_states = Vec::with_capacity(b);
    for (bi, &c_in) in st_convs.iter().enumerate() {
        let conv = match &conv_next_all {
            Some(c_all) => c_all.try_slice(0, bi, bi + 1)?,
            None => c_in.clone(),
        };
        let s = s1_all.try_slice(0, bi, bi + 1)?;
        next_states.push(super::LinearState { conv, s });
    }
    Ok((post, next_states))
}

#[cfg(test)]
mod tests {
    use super::forward_batch_1tok;
    use crate::linear::fused_t1::forward_t1_fused;
    use crate::{Array, Device, Dtype, Result};

    #[test]
    fn batch_1tok_matches_single_slot_0ulp_gpu_and_cpu() -> Result<()> {
        let (b, hk, hv, dk, dv, kk) = (3usize, 2usize, 4usize, 32usize, 32usize, 4usize);
        let (nk, nv) = (hk * dk, hv * dv);
        let c_total = 2 * nk + nv;
        let mk = |n: usize, s: f32| -> Vec<f32> { (0..n).map(|i| ((i as f32) * 0.13 + s).sin() * 0.3).collect() };
        for (dev, dt, tiled) in [(Device::Cpu, Dtype::F32, 0usize), (Device::Cpu, Dtype::BF16, 2), (Device::Gpu, Dtype::F32, 0), (Device::Gpu, Dtype::BF16, 2)] {
            let convs: Vec<Array> = (0..b)
                .map(|i| Array::from_slice(&mk((kk - 1) * c_total, i as f32), &[1, kk - 1, c_total], dev)?.try_astype(dt))
                .collect::<Result<_>>()?;
            let ss: Vec<Array> = (0..b)
                .map(|i| Array::from_slice(&mk(hv * dv * dk, 10.0 + i as f32), &[1, hv, dv, dk], dev))
                .collect::<Result<_>>()?;
            let total = c_total + nv + 2 * hv;
            let fused = Array::from_slice(&mk(b * total, 20.0), &[1, b, total], dev)?.try_astype(dt)?;
            let qkv = fused.try_slice(2, 0, c_total)?;
            let z = fused.try_slice(2, c_total, c_total + nv)?;
            let bl = fused.try_slice(2, c_total + nv, c_total + nv + hv)?;
            let al = fused.try_slice(2, c_total + nv + hv, total)?;
            let cw = Array::from_slice(&mk(c_total * kk, 30.0), &[c_total, kk], dev)?.try_astype(dt)?;
            let dtb = Array::from_slice(&mk(hv, 60.0), &[hv], dev)?;
            let na = Array::from_slice(&mk(hv, 70.0), &[hv], dev)?;
            let nw = Array::from_slice(&mk(dv, 80.0), &[dv], dev)?;
            let c_refs: Vec<&Array> = convs.iter().collect();
            let s_refs: Vec<&Array> = ss.iter().collect();
            let (b_post, b_states) = forward_batch_1tok(
                &c_refs, &s_refs, &qkv, &cw, &bl, &al, &dtb, &na, &nw, &z,
                hk, hv, dk, dv, kk, tiled, false, 1e-6,
            )?;
            let mut single_posts = Vec::new();
            for bi in 0..b {
                let (p, cn, s1, _) = forward_t1_fused(
                    &convs[bi], &qkv.try_slice(1, bi, bi + 1)?, &cw,
                    &bl.try_slice(1, bi, bi + 1)?, &al.try_slice(1, bi, bi + 1)?,
                    &dtb, &na, &ss[bi], &nw, &z.try_slice(1, bi, bi + 1)?,
                    hk, hv, dk, dv, kk, tiled, false, 1e-6, false,
                )?;
                assert_eq!(b_states[bi].conv.to_bits()?, cn.to_bits()?, "conv mismatch slot {bi} on {dev:?} {dt:?}");
                assert_eq!(b_states[bi].s.to_bits()?, s1.to_bits()?, "s mismatch slot {bi} on {dev:?} {dt:?}");
                single_posts.push(p);
            }
            let p_refs: Vec<&Array> = single_posts.iter().collect();
            let expected = Array::try_concatenate(&p_refs, 1)?;
            assert_eq!(b_post.to_bits()?, expected.to_bits()?, "post mismatch on {dev:?} {dt:?}");
            assert_eq!(b_post.dtype(), dt);
            let c_refs2: Vec<&Array> = b_states.iter().map(|st| &st.conv).collect();
            let s_refs2: Vec<&Array> = b_states.iter().map(|st| &st.s).collect();
            let (b_post2, b_states2) = forward_batch_1tok(
                &c_refs2, &s_refs2, &qkv, &cw, &bl, &al, &dtb, &na, &nw, &z,
                hk, hv, dk, dv, kk, tiled, false, 1e-6,
            )?;
            let mut sp2 = Vec::new();
            for bi in 0..b {
                let (p, cn, s1, _) = forward_t1_fused(
                    &b_states[bi].conv, &qkv.try_slice(1, bi, bi + 1)?, &cw,
                    &bl.try_slice(1, bi, bi + 1)?, &al.try_slice(1, bi, bi + 1)?,
                    &dtb, &na, &b_states[bi].s, &nw, &z.try_slice(1, bi, bi + 1)?,
                    hk, hv, dk, dv, kk, tiled, false, 1e-6, false,
                )?;
                assert_eq!(b_states2[bi].conv.to_bits()?, cn.to_bits()?, "step2 conv mismatch slot {bi} on {dev:?} {dt:?}");
                assert_eq!(b_states2[bi].s.to_bits()?, s1.to_bits()?, "step2 s mismatch slot {bi} on {dev:?} {dt:?}");
                sp2.push(p);
            }
            let p_refs2: Vec<&Array> = sp2.iter().collect();
            assert_eq!(b_post2.to_bits()?, Array::try_concatenate(&p_refs2, 1)?.to_bits()?, "step2 post mismatch on {dev:?} {dt:?}");
        }
        Ok(())
    }

    #[test]
    fn batch_1tok_edge_cases_f16_kk1_unaligned_dims_sigmoid_0ulp() -> Result<()> {
        // Exercises F16, kk == 1 (conv_next_all = None), dk not multiple of 32 (48),
        // dv not multiple of 4 (18), hv > hk GQA (3:1), and sigmoid_gate = true.
        let (b, hk, hv, dk, dv, kk) = (2usize, 1usize, 3usize, 48usize, 18usize, 1usize);
        let (nk, nv) = (hk * dk, hv * dv);
        let c_total = 2 * nk + nv;
        let mk = |n: usize, s: f32| -> Vec<f32> { (0..n).map(|i| ((i as f32) * 0.17 + s).cos() * 0.25).collect() };
        for dev in [Device::Cpu, Device::Gpu] {
            let dt = Dtype::F16;
            let convs: Vec<Array> = (0..b)
                .map(|_| Array::from_slice(&[], &[1, 0, c_total], dev)?.try_astype(dt))
                .collect::<Result<_>>()?;
            let ss: Vec<Array> = (0..b)
                .map(|i| Array::from_slice(&mk(hv * dv * dk, 5.0 + i as f32), &[1, hv, dv, dk], dev))
                .collect::<Result<_>>()?;
            let qkv = Array::from_slice(&mk(b * c_total, 11.0), &[1, b, c_total], dev)?.try_astype(dt)?;
            let z = Array::from_slice(&mk(b * nv, 17.0), &[1, b, nv], dev)?.try_astype(dt)?;
            let bl = Array::from_slice(&mk(b * hv, 23.0), &[1, b, hv], dev)?.try_astype(dt)?;
            let al = Array::from_slice(&mk(b * hv, 29.0), &[1, b, hv], dev)?.try_astype(dt)?;
            let cw = Array::from_slice(&mk(c_total * kk, 31.0), &[c_total, kk], dev)?.try_astype(dt)?;
            let dtb = Array::from_slice(&mk(hv, 37.0), &[hv], dev)?;
            let na = Array::from_slice(&mk(hv, 41.0), &[hv], dev)?;
            let nw = Array::from_slice(&mk(dv, 43.0), &[dv], dev)?.try_astype(dt)?;
            let c_refs: Vec<&Array> = convs.iter().collect();
            let s_refs: Vec<&Array> = ss.iter().collect();
            let (b_post, b_states) = forward_batch_1tok(
                &c_refs, &s_refs, &qkv, &cw, &bl, &al, &dtb, &na, &nw, &z,
                hk, hv, dk, dv, kk, 0, true, 1e-6,
            )?;
            let mut single_posts = Vec::new();
            for bi in 0..b {
                let (p, _cn, s1, _) = forward_t1_fused(
                    &convs[bi], &qkv.try_slice(1, bi, bi + 1)?, &cw,
                    &bl.try_slice(1, bi, bi + 1)?, &al.try_slice(1, bi, bi + 1)?,
                    &dtb, &na, &ss[bi], &nw, &z.try_slice(1, bi, bi + 1)?,
                    hk, hv, dk, dv, kk, 0, true, 1e-6, false,
                )?;
                assert_eq!(b_states[bi].conv.shape(), &[1, 0, c_total]);
                assert_eq!(b_states[bi].s.to_bits()?, s1.to_bits()?, "kk1 f16 s mismatch slot {bi} on {dev:?}");
                single_posts.push(p);
            }
            let p_refs: Vec<&Array> = single_posts.iter().collect();
            assert_eq!(b_post.to_bits()?, Array::try_concatenate(&p_refs, 1)?.to_bits()?, "kk1 f16 post mismatch on {dev:?}");
        }
        Ok(())
    }
}
