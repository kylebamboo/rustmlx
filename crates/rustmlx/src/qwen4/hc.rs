//! Fused `0-ULP` T2 Qwen4 Hyper-Connection stream reduce (`HcReduce`) and combine (`HcCombine`).
//!
//! Collapses `81` `HcMixer` tails (`sigmoid + mul + 3*add + mul`) and `80` `hc_combine` chains
//! (`sigmoid + mul(2) + mul + add`) into 1 dispatch each (`0-ULP` identical to the unfused graph
//! across `F32`/`F16`/`BF16` on both GPU and CPU).

use crate::alloc::Storage;
use crate::array::{Array, Prim};
use crate::linear::fused_t1::{read_bits, sigmoid_cpu};
use crate::{Error, Result};
use kernels::THREADGROUP;
use kernels::metal::MTLSize;
use std::sync::Arc;

fn hc_params_bytes(bt: usize, hc: u32, d: usize, inv_hc: f32) -> Result<[u8; 24]> {
    let bt_u32 = u32::try_from(bt).map_err(|_| Error::Unsupported("HcParams bt overflow".into()))?;
    let d_u32 = u32::try_from(d).map_err(|_| Error::Unsupported("HcParams d overflow".into()))?;
    let mut out = [0u8; 24];
    out[0..4].copy_from_slice(&bt_u32.to_ne_bytes());
    out[4..8].copy_from_slice(&hc.to_ne_bytes());
    out[8..12].copy_from_slice(&d_u32.to_ne_bytes());
    out[16..20].copy_from_slice(&inv_hc.to_ne_bytes());
    Ok(out)
}

pub(crate) fn encode_hc_reduce_gpu(
    (ctx, enc): (&kernels::Context, &crate::eval::NodeEncoder),
    hc: u32,
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
) -> Result<usize> {
    let dt = node.dtype();
    let d = *node.shape().last().ok_or_else(|| Error::Internal("HcReduce missing last dim".into()))?;
    let bt = node.size() / d.max(1);
    let inv_hc = dt.load(dt.store(reference::ops::div(1.0f32, hc as f32)));
    let p = hc_params_bytes(bt, hc, d, inv_hc)?;
    enc.set_pipeline(&*ctx.pipeline(&format!("hc_reduce_{}", dt.name()))?);
    enc.set_buffer(0, ins[0].buffer(), inputs[0].offset() * dt.size());
    enc.set_buffer(1, ins[1].buffer(), inputs[1].offset() * dt.size());
    enc.set_buffer(2, out.buffer(), 0);
    enc.set_bytes(3, &p);
    enc.dispatch_threadgroups(MTLSize::new(d.div_ceil(THREADGROUP), bt, 1), MTLSize::x(THREADGROUP));
    Ok(1)
}

pub(crate) fn run_hc_reduce_cpu(hc: u32, node: &Array, inputs: &[Array], ins: &[Arc<Storage>]) -> Result<Vec<u32>> {
    use reference::ops::{add, div, mul};
    let dt = node.dtype();
    let hc_u = hc as usize;
    let d = *node.shape().last().ok_or_else(|| Error::Internal("HcReduce missing last dim".into()))?;
    let bt = node.size() / d.max(1);
    let xn_b = read_bits(&ins[0], &inputs[0])?;
    let gate_b = read_bits(&ins[1], &inputs[1])?;
    let (xn_o, gate_o) = (inputs[0].offset(), inputs[1].offset());
    let inv_hc = dt.load(dt.store(div(1.0f32, hc as f32)));
    let mut out = vec![0u32; bt * d];
    for i in 0..bt {
        let base = i * hc_u * d;
        for c in 0..d {
            let mut acc = 0.0f32;
            for s in 0..hc_u {
                let idx = base + s * d + c;
                let sig = dt.load(dt.store(sigmoid_cpu(dt.load(gate_b[gate_o + idx]))));
                let prod = dt.load(dt.store(mul(dt.load(xn_b[xn_o + idx]), sig)));
                acc = if s == 0 { prod } else { dt.load(dt.store(add(acc, prod))) };
            }
            out[i * d + c] = dt.store(mul(acc, inv_hc));
        }
    }
    Ok(out)
}

pub(crate) fn encode_hc_combine_gpu(
    (ctx, enc): (&kernels::Context, &crate::eval::NodeEncoder),
    hc: u32,
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
) -> Result<usize> {
    let dt = node.dtype();
    let d = *node.shape().last().ok_or_else(|| Error::Internal("HcCombine missing last dim".into()))?;
    let bt = node.size() / (hc as usize * d).max(1);
    let p = hc_params_bytes(bt, hc, d, 0.0)?;
    enc.set_pipeline(&*ctx.pipeline(&format!("hc_combine_{}", dt.name()))?);
    enc.set_buffer(0, ins[0].buffer(), inputs[0].offset() * dt.size());
    enc.set_buffer(1, ins[1].buffer(), inputs[1].offset() * dt.size());
    enc.set_buffer(2, ins[2].buffer(), inputs[2].offset() * dt.size());
    enc.set_buffer(3, out.buffer(), 0);
    enc.set_bytes(4, &p);
    enc.dispatch_threadgroups(MTLSize::new(d.div_ceil(THREADGROUP), bt, hc as usize), MTLSize::x(THREADGROUP));
    Ok(1)
}

pub(crate) fn run_hc_combine_cpu(hc: u32, node: &Array, inputs: &[Array], ins: &[Arc<Storage>]) -> Result<Vec<u32>> {
    use reference::ops::{add, mul};
    let dt = node.dtype();
    let hc_u = hc as usize;
    let d = *node.shape().last().ok_or_else(|| Error::Internal("HcCombine missing last dim".into()))?;
    let bt = node.size() / (hc_u * d).max(1);
    let res_b = read_bits(&ins[0], &inputs[0])?;
    let blk_b = read_bits(&ins[1], &inputs[1])?;
    let inj_b = read_bits(&ins[2], &inputs[2])?;
    let (res_o, blk_o, inj_o) = (inputs[0].offset(), inputs[1].offset(), inputs[2].offset());
    let mut out = vec![0u32; bt * hc_u * d];
    for i in 0..bt {
        for s in 0..hc_u {
            let sig = dt.load(dt.store(sigmoid_cpu(dt.load(inj_b[inj_o + i * hc_u + s]))));
            let w = dt.load(dt.store(mul(sig, 2.0f32)));
            let row_out = (i * hc_u + s) * d;
            let row_blk = i * d;
            for c in 0..d {
                let scaled = dt.load(dt.store(mul(dt.load(blk_b[blk_o + row_blk + c]), w)));
                out[row_out + c] = dt.store(add(dt.load(res_b[res_o + row_out + c]), scaled));
            }
        }
    }
    Ok(out)
}

pub(crate) fn try_hc_reduce(xn: &Array, gate: &Array, b: usize, t: usize, hc: usize, d: usize) -> Result<Array> {
    let dt = xn.dtype();
    let dev = xn.device();
    if hc == 0 || !dt.is_float() || gate.dtype() != dt || gate.device() != dev {
        return Err(Error::InvalidArgument(format!(
            "try_hc_reduce requires hc>=1 and matching float dtype/device (hc={hc}, xn={dt:?}/{dev:?}, gate={:?}/{:?})",
            gate.dtype(),
            gate.device(),
        )));
    }
    let expected = b.checked_mul(t).and_then(|bt| bt.checked_mul(hc)).and_then(|v| v.checked_mul(d))
        .ok_or_else(|| Error::InvalidArgument("try_hc_reduce shape overflow".into()))?;
    if xn.size() != expected || gate.size() != expected {
        return Err(Error::InvalidArgument(format!(
            "try_hc_reduce expects {expected} elements for [{b}, {t}, {hc}, {d}], got xn={} gate={}",
            xn.size(),
            gate.size(),
        )));
    }
    Array::op(
        Prim::HcReduce { hc: u32::try_from(hc).map_err(|_| Error::Unsupported("hc overflow".into()))? },
        dt,
        vec![b, t, d],
        dev,
        vec![xn.try_contiguous()?, gate.try_contiguous()?],
    )
}

pub(crate) fn try_hc_combine(res_hc: &Array, block_out: &Array, inject: &Array, b: usize, t: usize, hc: usize, d: usize) -> Result<Array> {
    let dt = res_hc.dtype();
    let dev = res_hc.device();
    if hc == 0 || !dt.is_float() || block_out.dtype() != dt || inject.dtype() != dt || block_out.device() != dev || inject.device() != dev {
        return Err(Error::InvalidArgument(format!(
            "try_hc_combine requires hc>=1 and matching float dtype/device (hc={hc}, res={dt:?}/{dev:?}, blk={:?}/{:?}, inj={:?}/{:?})",
            block_out.dtype(),
            block_out.device(),
            inject.dtype(),
            inject.device(),
        )));
    }
    let bt = b.checked_mul(t).ok_or_else(|| Error::InvalidArgument("try_hc_combine shape overflow".into()))?;
    let expected_res = bt.checked_mul(hc).and_then(|v| v.checked_mul(d))
        .ok_or_else(|| Error::InvalidArgument("try_hc_combine shape overflow".into()))?;
    let expected_blk = bt.checked_mul(d).ok_or_else(|| Error::InvalidArgument("try_hc_combine shape overflow".into()))?;
    let expected_inj = bt.checked_mul(hc).ok_or_else(|| Error::InvalidArgument("try_hc_combine shape overflow".into()))?;
    if res_hc.size() != expected_res || block_out.size() != expected_blk || inject.size() != expected_inj {
        return Err(Error::InvalidArgument(format!(
            "try_hc_combine size mismatch for [{b}, {t}, {hc}, {d}]: res={}, blk={}, inj={}",
            res_hc.size(),
            block_out.size(),
            inject.size(),
        )));
    }
    Array::op(
        Prim::HcCombine { hc: u32::try_from(hc).map_err(|_| Error::Unsupported("hc overflow".into()))? },
        dt,
        vec![b, t, hc, d],
        dev,
        vec![res_hc.try_contiguous()?, block_out.try_contiguous()?, inject.try_contiguous()?],
    )
}

#[cfg(test)]
mod tests {
    use super::{try_hc_combine, try_hc_reduce};
    use crate::linear::sigmoid_f32;
    use crate::{Array, BinaryOp, Device, Dtype, Result};

    #[test]
    fn hc_reduce_and_combine_match_unfused_0ulp_gpu_and_cpu() -> Result<()> {
        let mk = |n: usize, s: f32| -> Vec<f32> { (0..n).map(|i| ((i as f32) * 0.13 + s).sin() * 1.5).collect() };
        for &(b, t, hc, d) in &[(1usize, 4usize, 4usize, 130usize), (1, 2, 1, 17), (1, 2, 3, 33)] {
            for dev in [Device::Cpu, Device::Gpu] {
                for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
                    let mut xv = mk((b * t + 1) * hc * d, 0.5);
                    let mut gv = mk((b * t + 1) * hc * d, 2.0);
                    // Inject IEEE-754 edge cases: NaN, +/-inf, -0.0, extreme +/-100.0
                    let off = hc * d;
                    xv[off] = -0.0;
                    xv[off + 1] = f32::INFINITY;
                    xv[off + 2] = f32::NEG_INFINITY;
                    xv[off + 3] = f32::NAN;
                    gv[off] = -100.0;
                    gv[off + 1] = 100.0;
                    gv[off + 2] = f32::NAN;
                    // Slice at non-zero offset to test offset handling
                    let xn = Array::from_slice(&xv, &[b, t + 1, hc * d], dev)?.try_astype(dt)?.try_slice(1, 1, t + 1)?;
                    let gate = Array::from_slice(&gv, &[b, t + 1, hc * d], dev)?.try_astype(dt)?.try_slice(1, 1, t + 1)?;
                    let fused = try_hc_reduce(&xn, &gate, b, t, hc, d)?;

                    let inv_hc = Array::scalar(1.0 / (hc as f32), dev)?.try_astype(dt)?;
                    let sig = sigmoid_f32(&gate.try_astype(Dtype::F32)?)?.try_astype(dt)?;
                    let gated = xn.try_binary(&sig, BinaryOp::Mul)?.try_reshape(&[b, t, hc, d])?;
                    let mut acc = gated.try_slice(2, 0, 1)?.try_reshape(&[b, t, d])?;
                    for s in 1..hc {
                        acc = acc.try_binary(&gated.try_slice(2, s, s + 1)?.try_reshape(&[b, t, d])?, BinaryOp::Add)?;
                    }
                    let ref_red = acc.try_binary(&inv_hc, BinaryOp::Mul)?;
                    assert_eq!(fused.to_bits()?, ref_red.to_bits()?, "hc_reduce 0-ULP mismatch hc={hc} {dev:?} {dt:?}");

                    let res_hc = xn.try_reshape(&[b, t, hc, d])?;
                    let mut bv = mk(b * t * d, 4.0);
                    let mut iv = mk(b * t * hc, 6.0);
                    bv[0] = f32::NAN;
                    iv[0] = -100.0;
                    if iv.len() > 1 {
                        iv[1] = 100.0;
                    }
                    let blk = Array::from_slice(&bv, &[b, t, d], dev)?.try_astype(dt)?;
                    let inj = Array::from_slice(&iv, &[b, t, hc], dev)?.try_astype(dt)?;
                    let fused_c = try_hc_combine(&res_hc, &blk, &inj, b, t, hc, d)?;
                    let two = Array::scalar(2.0, dev)?.try_astype(dt)?;
                    let w = sigmoid_f32(&inj.try_astype(Dtype::F32)?)?.try_astype(dt)?.try_binary(&two, BinaryOp::Mul)?.try_reshape(&[b, t, hc, 1])?;
                    let ref_c = res_hc.try_binary(&blk.try_reshape(&[b, t, 1, d])?.try_binary(&w, BinaryOp::Mul)?, BinaryOp::Add)?;
                    assert_eq!(fused_c.to_bits()?, ref_c.to_bits()?, "hc_combine 0-ULP mismatch hc={hc} {dev:?} {dt:?}");
                }
            }
        }
        // Zero-size & validation guards (both t == 0 and d == 0, evaluated on CPU & GPU)
        for dev in [Device::Cpu, Device::Gpu] {
            let empty_xn = Array::from_slice(&[], &[1, 0, 16], dev)?;
            let empty_g = Array::from_slice(&[], &[1, 0, 16], dev)?;
            let r0 = try_hc_reduce(&empty_xn, &empty_g, 1, 0, 4, 4)?;
            assert_eq!(r0.shape(), &[1, 0, 4]);
            assert!(r0.to_bits()?.is_empty());
            let c0 = try_hc_combine(
                &Array::from_slice(&[], &[1, 0, 4, 4], dev)?,
                &Array::from_slice(&[], &[1, 0, 4], dev)?,
                &Array::from_slice(&[], &[1, 0, 4], dev)?,
                1, 0, 4, 4,
            )?;
            assert_eq!(c0.shape(), &[1, 0, 4, 4]);
            assert!(c0.to_bits()?.is_empty());
            let rd0 = try_hc_reduce(
                &Array::from_slice(&[], &[1, 2, 0], dev)?,
                &Array::from_slice(&[], &[1, 2, 0], dev)?,
                1, 2, 4, 0,
            )?;
            assert_eq!(rd0.shape(), &[1, 2, 0]);
            assert!(rd0.to_bits()?.is_empty());
            let cd0 = try_hc_combine(
                &Array::from_slice(&[], &[1, 2, 4, 0], dev)?,
                &Array::from_slice(&[], &[1, 2, 0], dev)?,
                &Array::from_slice(&[0.0; 8], &[1, 2, 4], dev)?,
                1, 2, 4, 0,
            )?;
            assert_eq!(cd0.shape(), &[1, 2, 4, 0]);
            assert!(cd0.to_bits()?.is_empty());
            assert!(try_hc_reduce(&empty_xn, &empty_g, 1, 0, 0, 4).is_err());
        }
        Ok(())
    }
}
