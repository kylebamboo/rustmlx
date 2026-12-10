#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Phase 2.1: f16/bf16 dtypes and casts, bit-exact on both streams against an independent
//! oracle built directly from `reference::{fp, ops}`.

use reference::dtype::Dtype;
use reference::elementwise::{BinaryOp, binary_f32};
use reference::fp::{f16_to_f32, f32_to_bf16, f32_to_f16};
use reference::rng::Rng;
use rustmlx::{Array, Device};

const HALVES: [Dtype; 2] = [Dtype::F16, Dtype::BF16];

/// GPU and CPU streams must give identical bits; returns them.
fn on_both(build: impl Fn(Device) -> Array) -> Vec<u32> {
    let g = build(Device::Gpu).to_bits().unwrap();
    let c = build(Device::Cpu).to_bits().unwrap();
    assert_eq!(g, c, "GPU and CPU streams differ");
    g
}

fn all_u16() -> Vec<u16> {
    (0..=u16::MAX).collect()
}

/// Oracle widening (independent of rustmlx; NaN canonical so bit comparison is meaningful).
fn widen(dt: Dtype, h: u16) -> f32 {
    match dt {
        Dtype::F16 => f16_to_f32(h),
        Dtype::BF16 => reference::fp::bf16_to_f32(h),
        Dtype::F32 | Dtype::U32 => unreachable!(),
    }
}

fn narrow(dt: Dtype, x: f32) -> u32 {
    match dt {
        Dtype::F16 => f32_to_f16(x) as u32,
        Dtype::BF16 => f32_to_bf16(x) as u32,
        Dtype::F32 => reference::fp::canon(x).to_bits(),
        Dtype::U32 => unreachable!(),
    }
}

#[test]
fn exhaustive_half_to_f32_and_back() {
    for dt in HALVES {
        let x = all_u16();
        let widened = on_both(|d| Array::from_bits16(&x, &[x.len()], dt, d).unwrap().astype(Dtype::F32));
        let want: Vec<u32> = x.iter().map(|&h| widen(dt, h).to_bits()).collect();
        assert_eq!(widened, want, "{dt:?} -> f32");

        let back = on_both(|d| Array::from_bits16(&x, &[x.len()], dt, d).unwrap().astype(Dtype::F32).astype(dt));
        let want: Vec<u32> = x.iter().map(|&h| if widen(dt, h).is_nan() { dt.canonical_nan().unwrap() } else { h as u32 }).collect();
        assert_eq!(back, want, "{dt:?} -> f32 -> {dt:?} must be the identity (NaN canonical)");
    }
}

#[test]
fn exhaustive_f16_bf16_cross_casts() {
    let x = all_u16();
    for (src, dst) in [(Dtype::F16, Dtype::BF16), (Dtype::BF16, Dtype::F16)] {
        let got = on_both(|d| Array::from_bits16(&x, &[x.len()], src, d).unwrap().astype(dst));
        let want: Vec<u32> = x.iter().map(|&h| narrow(dst, widen(src, h))).collect();
        assert_eq!(got, want, "{src:?} -> {dst:?}");
    }
}

#[test]
fn f32_to_half_rounding_edges() {
    let mut r = Rng::new(21);
    let mut x: Vec<f32> = (0..1 << 18).map(|_| r.any_f32()).collect(); // incl. NaN payloads, subnormals
    for h in 0..=u16::MAX as u32 {
        // exact ties and +/-1 ulp around them for both formats
        let f16v = f16_to_f32(h as u16).to_bits();
        let bf = h << 16;
        for base in [f16v, bf] {
            x.extend([base, base + 0x1000, base + 0x0fff, base + 0x1001, base + 0x8000, base + 0x7fff].map(f32::from_bits));
        }
    }
    for dt in HALVES {
        let got = on_both(|d| Array::from_slice(&x, &[x.len()], d).unwrap().astype(dt));
        let want: Vec<u32> = x.iter().map(|&v| narrow(dt, v)).collect();
        let bad = (0..x.len()).find(|&i| got[i] != want[i]);
        assert!(bad.is_none(), "{dt:?}: x={:#010x} got={:#06x} want={:#06x}", x[bad.unwrap()].to_bits(), got[bad.unwrap()], want[bad.unwrap()]);
    }
}

#[test]
fn half_binary_ops_widen_compute_round() {
    let mut r = Rng::new(22);
    for dt in HALVES {
        for op in [BinaryOp::Add, BinaryOp::Sub, BinaryOp::Mul, BinaryOp::Div] {
            // random bit patterns cover subnormals, inf, NaN; plus a broadcast row
            let a: Vec<u16> = (0..64 * 256).map(|_| r.next_u32() as u16).collect();
            let b: Vec<u16> = (0..256).map(|_| r.next_u32() as u16).collect();
            let got = on_both(|d| {
                let a = Array::from_bits16(&a, &[64, 256], dt, d).unwrap();
                let b = Array::from_bits16(&b, &[256], dt, d).unwrap();
                a.binary(&b, op)
            });
            let want: Vec<u32> =
                (0..a.len()).map(|i| narrow(dt, binary_f32(op, widen(dt, a[i]), widen(dt, b[i % 256])))).collect();
            assert_eq!(got, want, "{dt:?} {op:?}");
        }
    }
}

#[test]
fn half_exp_exhaustive_and_sum() {
    let x = all_u16();
    for dt in HALVES {
        let got = on_both(|d| Array::from_bits16(&x, &[x.len()], dt, d).unwrap().exp());
        let want: Vec<u32> = x.iter().map(|&h| narrow(dt, reference::math::exp_f32(widen(dt, h)))).collect();
        assert_eq!(got, want, "exp {dt:?}");

        // sum: f32 accumulation through the fixed tree, one rounding at the end
        let mut r = Rng::new(23);
        let rows: Vec<u16> = (0..9 * 3000).map(|_| narrow(dt, r.uniform(-8.0, 8.0)) as u16).collect();
        let got = on_both(|d| Array::from_bits16(&rows, &[9, 3000], dt, d).unwrap().sum(-1));
        let want: Vec<u32> = rows
            .chunks(3000)
            .map(|c| narrow(dt, reference::reduce::sum_row_f32(&c.iter().map(|&h| widen(dt, h)).collect::<Vec<_>>())))
            .collect();
        assert_eq!(got, want, "sum {dt:?}");
    }
}

#[test]
fn mixed_dtypes_are_rejected_and_views_keep_dtype() {
    let g = Device::Gpu;
    let a = Array::from_slice(&[1.0, 2.0], &[2], g).unwrap();
    let h = a.astype(Dtype::F16);
    assert!(matches!(a.try_binary(&h, BinaryOp::Add), Err(rustmlx::Error::InvalidArgument(_))));
    assert_eq!(h.t().dtype(), Dtype::F16);
    assert_eq!(h.reshape(&[1, 2]).dtype(), Dtype::F16);
    assert!(Array::from_bits16(&[0], &[1], Dtype::F32, g).is_err());
    // strided half view through a copy, then sum
    let x: Vec<u16> = (0..12).map(|i| f32_to_f16(i as f32)).collect();
    let s = Array::from_bits16(&x, &[3, 4], Dtype::F16, g).unwrap().t().sum(-1).to_vec().unwrap();
    assert_eq!(s, vec![12.0, 15.0, 18.0, 21.0]);
}

/// Fused SwiGLU == the graph of separate ops it is defined as, on both streams, every dtype,
/// including NaN, infinities, exp overflow/underflow and (f32) subnormals under DAZ.
#[test]
fn swiglu_equals_its_unfused_graph() {
    let mut r = Rng::new(97);
    let mut vals: Vec<f32> = (0..4000).map(|_| r.uniform(-12.0, 12.0)).collect();
    vals.extend([0.0, -0.0, 1.0, -1.0, 88.0, -88.0, 100.0, -100.0, 1e30, -1e30, f32::INFINITY, f32::NEG_INFINITY, f32::NAN]);
    vals.extend([f32::from_bits(1), -f32::from_bits(1), f32::from_bits(0x007f_ffff), f32::MIN_POSITIVE]);
    let n = vals.len();
    let gate = vals.clone();
    let up: Vec<f32> = vals.iter().rev().copied().collect();
    for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
        let mut results = vec![];
        for d in [Device::Gpu, Device::Cpu] {
            let g = Array::from_slice(&gate, &[n], d).unwrap().astype(dt);
            let u = Array::from_slice(&up, &[n], d).unwrap().astype(dt);
            let fused = Array::swiglu(&g, &u).to_bits().unwrap();
            let (g32, u32) = (g.astype(Dtype::F32), u.astype(Dtype::F32));
            let one = Array::scalar(1.0, d).unwrap();
            let neg = Array::scalar(-1.0, d).unwrap();
            let graph = (&(&g32 / &(&one + &(&g32 * &neg).exp())) * &u32).astype(dt).to_bits().unwrap();
            assert_eq!(fused, graph, "{dt:?} {d:?}: fused != unfused");
            results.push(fused);
        }
        assert_eq!(results[0], results[1], "{dt:?}: GPU != CPU");
    }
}
