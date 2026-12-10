#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Phase 2.2: max / argmax / mean, softmax, RMSNorm, LayerNorm. GPU == CPU == oracle (the
//! reference row functions applied directly) in f32, f16 and bf16.

use reference::dtype::Dtype;
use reference::rng::Rng;
use reference::{norm, reduce};
use rustmlx::{Array, Device};

const FLOATS: [Dtype; 3] = [Dtype::F32, Dtype::F16, Dtype::BF16];
/// Row lengths around the 256-thread / 32-lane tree boundaries.
const LENS: [usize; 7] = [1, 31, 255, 256, 257, 1000, 4097];

fn on_both(build: impl Fn(Device) -> Array) -> Vec<u32> {
    let g = build(Device::Gpu).to_bits().unwrap();
    let c = build(Device::Cpu).to_bits().unwrap();
    assert_eq!(g, c, "GPU and CPU streams differ");
    g
}

/// Values stored in `dt` (bits) that exercise NaN, +-0, subnormals, +-inf, ties, extremes.
fn adversarial(r: &mut Rng, n: usize, dt: Dtype) -> Vec<u32> {
    (0..n)
        .map(|i| {
            let v = match i % 11 {
                0 => r.uniform(-4.0, 4.0),
                1 => -0.0,
                2 => 0.0,
                3 => f32::from_bits(r.next_u32() & 0x807f_ffff), // f32 subnormal
                4 => r.uniform(-60.0, 60.0),
                5 => 3.0, // repeated value: ties
                6 => r.uniform(-1e4, 1e4),
                _ => r.uniform(-1.0, 1.0),
            };
            dt.store(v)
        })
        .collect()
}

fn make(bits: &[u32], shape: &[usize], dt: Dtype, d: Device) -> Array {
    match dt {
        Dtype::F32 => Array::from_slice(&bits.iter().map(|&b| f32::from_bits(b)).collect::<Vec<_>>(), shape, d).unwrap(),
        _ => Array::from_bits16(&bits.iter().map(|&b| b as u16).collect::<Vec<_>>(), shape, dt, d).unwrap(),
    }
}

fn rows(bits: &[u32], row: usize, dt: Dtype) -> Vec<Vec<f32>> {
    bits.chunks(row).map(|c| c.iter().map(|&b| dt.load(b)).collect()).collect()
}

#[test]
fn max_argmax_mean_last_axis() {
    let mut r = Rng::new(31);
    for dt in FLOATS {
        for &len in &LENS {
            let mut x = adversarial(&mut r, 6 * len, dt);
            // row 4: contains NaNs (max -> NaN, argmax -> first NaN); row 5: all -inf
            if len > 2 {
                x[4 * len + len / 2] = dt.store(f32::NAN);
                x[4 * len + len - 1] = dt.store(f32::NAN);
            }
            for v in &mut x[5 * len..6 * len] {
                *v = dt.store(f32::NEG_INFINITY);
            }
            let rs = rows(&x, len, dt);
            let shape = [6, len];

            let got = on_both(|d| make(&x, &shape, dt, d).max(-1));
            let want: Vec<u32> = rs.iter().map(|row| dt.store(reduce::max_row_f32(row))).collect();
            assert_eq!(got, want, "max {dt:?} len={len}");

            let got = on_both(|d| make(&x, &shape, dt, d).argmax(-1));
            let want: Vec<u32> = rs.iter().map(|row| reduce::argmax_row_f32(row)).collect();
            assert_eq!(got, want, "argmax {dt:?} len={len}");

            let got = on_both(|d| make(&x, &shape, dt, d).mean(-1));
            let want: Vec<u32> = rs.iter().map(|row| dt.store(reduce::mean_row_f32(row))).collect();
            assert_eq!(got, want, "mean {dt:?} len={len}");
        }
    }
}

#[test]
fn reductions_over_leading_axes() {
    let mut r = Rng::new(32);
    let dt = Dtype::BF16;
    let x = adversarial(&mut r, 3 * 300 * 5, dt);
    let shape = [3, 300, 5];
    for axis in [0isize, 1] {
        let got = on_both(|d| make(&x, &shape, dt, d).argmax(axis));
        let ax = axis as usize;
        let others: Vec<usize> = (0..3).filter(|&d| d != ax).collect();
        let mut want = vec![];
        for i in 0..shape[others[0]] {
            for j in 0..shape[others[1]] {
                let fibre: Vec<f32> = (0..shape[ax])
                    .map(|k| {
                        let mut c = [0; 3];
                        c[others[0]] = i;
                        c[others[1]] = j;
                        c[ax] = k;
                        dt.load(x[(c[0] * 300 + c[1]) * 5 + c[2]])
                    })
                    .collect();
                want.push(reduce::argmax_row_f32(&fibre));
            }
        }
        assert_eq!(got, want, "argmax axis {axis}");
    }
}

#[test]
fn softmax_last_and_middle_axis() {
    let mut r = Rng::new(33);
    for dt in FLOATS {
        for &len in &LENS {
            let mut x = adversarial(&mut r, 4 * len, dt);
            for v in &mut x[3 * len..4 * len] {
                *v = dt.store(f32::NEG_INFINITY); // all -inf row -> NaN row
            }
            let got = on_both(|d| make(&x, &[4, len], dt, d).softmax(-1));
            let want: Vec<u32> = rows(&x, len, dt).iter().flat_map(|row| norm::softmax_row(row)).map(|v| dt.store(v)).collect();
            assert_eq!(got, want, "softmax {dt:?} len={len}");
        }
    }
    // middle axis: result must equal softmax over that axis, in the original layout
    let dt = Dtype::F32;
    let x = adversarial(&mut r, 4 * 33 * 6, dt);
    let got = on_both(|d| make(&x, &[4, 33, 6], dt, d).softmax(1));
    let mut want = vec![0u32; x.len()];
    for i in 0..4 {
        for k in 0..6 {
            let fibre: Vec<f32> = (0..33).map(|j| dt.load(x[(i * 33 + j) * 6 + k])).collect();
            for (j, v) in norm::softmax_row(&fibre).into_iter().enumerate() {
                want[(i * 33 + j) * 6 + k] = dt.store(v);
            }
        }
    }
    assert_eq!(got, want, "softmax axis 1");
}

#[test]
fn rms_norm_and_layer_norm() {
    let mut r = Rng::new(34);
    for dt in FLOATS {
        for &len in &LENS {
            let x = adversarial(&mut r, 5 * len, dt);
            let w: Vec<u32> = (0..len).map(|_| dt.store(r.uniform(-2.0, 2.0))).collect();
            let b: Vec<u32> = (0..len).map(|_| dt.store(r.uniform(-1.0, 1.0))).collect();
            let (wf, bf) = (rows(&w, len, dt).remove(0), rows(&b, len, dt).remove(0));
            for eps in [1e-5f32, 1e-6, 0.0] {
                let got = on_both(|d| make(&x, &[5, len], dt, d).rms_norm(&make(&w, &[len], dt, d), eps));
                let want: Vec<u32> =
                    rows(&x, len, dt).iter().flat_map(|row| norm::rms_norm_row(row, &wf, eps)).map(|v| dt.store(v)).collect();
                assert_eq!(got, want, "rms_norm {dt:?} len={len} eps={eps}");

                let got = on_both(|d| {
                    make(&x, &[5, len], dt, d).layer_norm(&make(&w, &[len], dt, d), &make(&b, &[len], dt, d), eps)
                });
                let want: Vec<u32> = rows(&x, len, dt)
                    .iter()
                    .flat_map(|row| norm::layer_norm_row(row, &wf, &bf, eps))
                    .map(|v| dt.store(v))
                    .collect();
                assert_eq!(got, want, "layer_norm {dt:?} len={len} eps={eps}");
            }
        }
    }
}

#[test]
fn norm_and_reduce_argument_errors() {
    let g = Device::Gpu;
    let x = Array::from_slice(&[1.0; 6], &[2, 3], g).unwrap();
    let w3 = Array::from_slice(&[1.0; 3], &[3], g).unwrap();
    let w4 = Array::from_slice(&[1.0; 4], &[4], g).unwrap();
    assert!(x.try_rms_norm(&w4, 1e-5).is_err(), "weight length");
    assert!(x.try_rms_norm(&w3.astype(Dtype::F16), 1e-5).is_err(), "weight dtype");
    assert!(x.try_rms_norm(&w3.on(Device::Cpu), 1e-5).is_err(), "weight device");
    assert!(Array::from_slice(&[], &[2, 0], g).unwrap().try_argmax(-1).is_err(), "argmax of empty axis");
    let idx = x.argmax(-1);
    assert_eq!(idx.dtype(), Dtype::U32);
    assert_eq!(idx.to_bits().unwrap(), vec![0, 0]);
    assert!(matches!(idx.try_sum(-1), Err(rustmlx::Error::Unsupported(_))), "float op on u32");
    assert!(idx.try_binary(&idx, rustmlx::BinaryOp::Add).is_err());
    assert!(x.try_softmax(2).is_err());
    // empty-axis semantics: max -> -inf, mean -> NaN, softmax of empty -> empty
    let e = Array::from_slice(&[], &[2, 0], g).unwrap();
    assert_eq!(e.max(-1).to_vec().unwrap(), vec![f32::NEG_INFINITY; 2]);
    assert!(e.mean(-1).to_vec().unwrap().iter().all(|v| v.is_nan()));
    assert!(e.softmax(-1).to_vec().unwrap().is_empty());
}
