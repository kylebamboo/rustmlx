#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! A1 operators: sign, selection and comparison ops, `where`, reductions over axis sets.
//! Oracles here are written from docs/FP_CONTRACT.md directly (bit rules), not from the
//! `reference` crate, so a shared mistake cannot hide.

use reference::dtype::Dtype;
use reference::rng::Rng;
use rustmlx::{Array, CompareOp, Device};

const QNAN: u32 = 0x7fc0_0000;
fn flush(x: f32) -> f32 {
    if x.to_bits() & 0x7f80_0000 == 0 { f32::from_bits(x.to_bits() & 0x8000_0000) } else { x }
}
fn canon(x: f32) -> f32 {
    if x.is_nan() { f32::from_bits(QNAN) } else { x }
}
fn maximum(a: f32, b: f32) -> f32 {
    let (a, b) = (flush(a), flush(b));
    if a.is_nan() || b.is_nan() {
        return f32::from_bits(QNAN);
    }
    // b wins if strictly larger, or on a tie (incl. +0 vs -0) when a is negative
    let b_wins = b > a || (a == b && a.is_sign_negative());
    if b_wins { b } else { a }
}
fn minimum(a: f32, b: f32) -> f32 {
    let (a, b) = (flush(a), flush(b));
    if a.is_nan() || b.is_nan() {
        return f32::from_bits(QNAN);
    }
    // b wins if strictly smaller, or on a tie when b is negative
    let b_wins = b < a || (a == b && b.is_sign_negative());
    if b_wins { b } else { a }
}

/// f32 values covering the semantics' edges.
fn specials() -> Vec<f32> {
    let mut v: Vec<f32> = [0.0, -0.0, 1.0, -1.0, 0.5, -2.5, 3.0e38, -3.0e38, f32::MIN_POSITIVE, -f32::MIN_POSITIVE, f32::INFINITY, f32::NEG_INFINITY, f32::NAN]
        .to_vec();
    v.extend([1u32, 0x8000_0001, 0x007f_ffff, 0x807f_ffff, 0x0040_0000, 0x7fc0_1234, 0xffc0_0001].map(f32::from_bits)); // subnormals, NaN payloads
    let mut r = Rng::new(61);
    v.extend((0..12).map(|_| r.uniform(-4.0, 4.0)));
    v
}

fn on_both(build: impl Fn(Device) -> Array) -> Vec<u32> {
    let g = build(Device::Gpu).to_bits().unwrap();
    let c = build(Device::Cpu).to_bits().unwrap();
    assert_eq!(g, c, "GPU and CPU streams differ");
    g
}

fn arr(v: &[f32], shape: &[usize], dt: Dtype, d: Device) -> Array {
    Array::from_slice(v, shape, d).unwrap().astype(dt)
}

#[test]
fn unary_sign_ops_exhaustive_16_bit_and_f32_specials() {
    for dt in [Dtype::F16, Dtype::BF16] {
        let all: Vec<u16> = (0..=u16::MAX).collect();
        let x = |d| Array::from_bits16(&all, &[all.len()], dt, d).unwrap();
        let ld = |b: u16| dt.load(u32::from(b));
        let neg = on_both(|d| x(d).try_neg().unwrap());
        let abs = on_both(|d| x(d).try_abs().unwrap());
        let relu = on_both(|d| x(d).try_relu().unwrap());
        for (i, &b) in all.iter().enumerate() {
            let v = ld(b);
            assert_eq!(neg[i], dt.store(canon(f32::from_bits(v.to_bits() ^ 0x8000_0000))), "{dt:?} neg {b:#06x}");
            assert_eq!(abs[i], dt.store(canon(f32::from_bits(v.to_bits() & 0x7fff_ffff))), "{dt:?} abs {b:#06x}");
            assert_eq!(relu[i], dt.store(maximum(v, 0.0)), "{dt:?} relu {b:#06x}");
        }
    }
    let s = specials();
    let x = |d| arr(&s, &[s.len()], Dtype::F32, d);
    let neg = on_both(|d| x(d).try_neg().unwrap());
    let relu = on_both(|d| x(d).try_relu().unwrap());
    for (i, &v) in s.iter().enumerate() {
        assert_eq!(neg[i], canon(f32::from_bits(v.to_bits() ^ 0x8000_0000)).to_bits(), "neg keeps subnormals: {v:e}");
        assert_eq!(relu[i], maximum(v, 0.0).to_bits(), "relu {v:e}");
    }
    assert_eq!(neg[s.iter().position(|v| v.to_bits() == 1).unwrap()], 0x8000_0001, "neg(min subnormal) is exact");
}

#[test]
fn binary_selections_and_comparisons_on_the_special_grid() {
    let s = specials();
    let n = s.len();
    let (a, b): (Vec<f32>, Vec<f32>) = (0..n * n).map(|i| (s[i / n], s[i % n])).unzip();
    for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
        let (la, lb): (Vec<f32>, Vec<f32>) = a.iter().zip(&b).map(|(&x, &y)| (dt.load(dt.store(x)), dt.load(dt.store(y)))).unzip();
        let mx = on_both(|d| arr(&a, &[n * n], dt, d).try_maximum(&arr(&b, &[n * n], dt, d)).unwrap());
        let mn = on_both(|d| arr(&a, &[n * n], dt, d).try_minimum(&arr(&b, &[n * n], dt, d)).unwrap());
        for i in 0..n * n {
            assert_eq!(mx[i], dt.store(maximum(la[i], lb[i])), "{dt:?} maximum({:e}, {:e})", la[i], lb[i]);
            assert_eq!(mn[i], dt.store(minimum(la[i], lb[i])), "{dt:?} minimum({:e}, {:e})", la[i], lb[i]);
        }
        for (op, f) in [
            (CompareOp::Eq, (|x, y| x == y) as fn(f32, f32) -> bool),
            (CompareOp::Ne, |x, y| x != y),
            (CompareOp::Lt, |x, y| x < y),
            (CompareOp::Le, |x, y| x <= y),
            (CompareOp::Gt, |x, y| x > y),
            (CompareOp::Ge, |x, y| x >= y),
        ] {
            let got = on_both(|d| arr(&a, &[n * n], dt, d).try_compare(&arr(&b, &[n * n], dt, d), op).unwrap());
            for i in 0..n * n {
                assert_eq!(got[i], u32::from(f(flush(la[i]), flush(lb[i]))), "{dt:?} {op:?}({:e}, {:e})", la[i], lb[i]);
            }
        }
    }
    // -0 == +0, subnormal == 0, NaN unordered
    let t = |x: f32, y: f32, op| Array::from_slice(&[x], &[1], Device::Gpu).unwrap().try_compare(&Array::from_slice(&[y], &[1], Device::Gpu).unwrap(), op).unwrap().to_bits().unwrap()[0];
    assert_eq!((t(-0.0, 0.0, CompareOp::Eq), t(f32::from_bits(1), 0.0, CompareOp::Eq), t(f32::NAN, f32::NAN, CompareOp::Ne), t(f32::NAN, 1.0, CompareOp::Lt)), (1, 1, 1, 0));
}

#[test]
fn where_broadcasts_and_moves_bits() {
    let payload = f32::from_bits(0x7fc0_1234);
    for dt in [Dtype::F32, Dtype::BF16] {
        let got = on_both(|d| {
            let c = Array::from_indices(&[1, 0, 7], &[3, 1], d).unwrap(); // [3, 1]
            let a = arr(&[1.0, 2.0], &[2], dt, d); // [2]
            let b = Array::scalar(-5.0, d).unwrap().astype(dt); // []
            Array::try_where(&c, &a, &b).unwrap() // [3, 2]
        });
        let want: Vec<u32> = [1.0, 2.0, -5.0, -5.0, 1.0, 2.0].iter().map(|&x| dt.store(x)).collect();
        assert_eq!(got, want, "{dt:?}");
    }
    // a bit move: a NaN payload passes through untouched (like copy)
    let got = on_both(|d| {
        let c = Array::from_indices(&[1], &[1], d).unwrap();
        Array::try_where(&c, &Array::from_slice(&[payload], &[1], d).unwrap(), &Array::from_slice(&[0.0], &[1], d).unwrap()).unwrap()
    });
    assert_eq!(got, [0x7fc0_1234]);
    let g = Device::Gpu;
    let f = Array::from_slice(&[1.0], &[1], g).unwrap();
    assert!(Array::try_where(&f, &f, &f).is_err(), "condition must be u32");
    assert!(Array::try_where(&Array::from_indices(&[1], &[1], g).unwrap(), &f, &f.astype(Dtype::F16)).is_err(), "a and b dtypes");
}

#[test]
fn reductions_over_axis_sets() {
    let mut r = Rng::new(62);
    let (d0, d1, d2, d3) = (2, 3, 4, 5);
    let x: Vec<f32> = (0..d0 * d1 * d2 * d3).map(|_| r.uniform(-3.0, 3.0)).collect();
    let at = |i: usize, j: usize, k: usize, l: usize| x[((i * d1 + j) * d2 + k) * d3 + l];
    // sum over axes {1, 3}: per (i, k), the row over (j, l) in row-major order of (1, 3)
    let got = on_both(|d| Array::from_slice(&x, &[d0, d1, d2, d3], d).unwrap().try_sum_axes(&[3, 1], false).unwrap());
    let mut want = vec![];
    for i in 0..d0 {
        for k in 0..d2 {
            let row: Vec<f32> = (0..d1).flat_map(|j| (0..d3).map(move |l| (j, l))).map(|(j, l)| at(i, j, k, l)).collect();
            want.push(reference::reduce::sum_row_f32(&row).to_bits());
        }
    }
    assert_eq!(got, want, "sum over {{1, 3}} = one flattened row in row-major axis order");
    let keep = Array::from_slice(&x, &[d0, d1, d2, d3], Device::Gpu).unwrap().try_sum_axes(&[1, 3], true).unwrap();
    assert_eq!(keep.shape(), [d0, 1, d2, 1]);
    assert_eq!(keep.to_bits().unwrap(), want);
    // max / mean over everything
    let mx = on_both(|d| Array::from_slice(&x, &[d0, d1, d2, d3], d).unwrap().try_max_axes(&[0, 1, 2, 3], false).unwrap());
    assert_eq!(mx, [reference::reduce::max_row_f32(&x).to_bits()]);
    let mean = on_both(|d| Array::from_slice(&x, &[d0, d1, d2, d3], d).unwrap().try_mean_axes(&[-1, -2], false).unwrap());
    assert_eq!(mean.len(), d0 * d1);
    // sum_to_shape: the broadcast VJP
    let y = |d| Array::from_slice(&x, &[d0, d1, d2, d3], d).unwrap();
    let s = on_both(|d| y(d).try_sum_to_shape(&[d1, 1, d3]).unwrap());
    let direct = on_both(|d| y(d).try_sum_axes(&[0, 2], true).unwrap().try_reshape(&[d1, 1, d3]).unwrap());
    assert_eq!(s, direct);
    assert!(y(Device::Gpu).try_sum_to_shape(&[d1, 2, d3]).is_err(), "not a broadcast source");
    assert!(y(Device::Gpu).try_sum_axes(&[1, 1], false).is_err(), "repeated axis");
    let sub = Array::from_slice(&[f32::from_bits(1), -0.0], &[2], Device::Gpu).unwrap();
    assert_eq!(sub.try_max_axes(&[], false).unwrap().to_bits().unwrap(), [1, 0x8000_0000], "no axes: identity");
    assert!(y(Device::Gpu).try_sum_axes(&[4], false).is_err(), "axis out of range");
}

/// A2: log, sqrt, rsqrt elementwise over every f16 / bf16 input and f32 specials; the
/// definition is reference::math::log_f32 / the measured hardware sqrt and rsqrt.
#[test]
fn log_sqrt_rsqrt_exhaustive_16_bit() {
    use reference::elementwise::{UnaryOp, unary};
    for dt in [Dtype::F16, Dtype::BF16] {
        let all: Vec<u16> = (0..=u16::MAX).collect();
        let x = |d| Array::from_bits16(&all, &[all.len()], dt, d).unwrap();
        for (op, f) in [
            (UnaryOp::Log, (|a: &Array| a.try_log()) as fn(&Array) -> rustmlx::Result<Array>),
            (UnaryOp::Sqrt, |a: &Array| a.try_sqrt()),
            (UnaryOp::Rsqrt, |a: &Array| a.try_rsqrt()),
        ] {
            let got = on_both(|d| f(&x(d)).unwrap());
            for (i, &b) in all.iter().enumerate() {
                assert_eq!(got[i], dt.store(unary(op, dt.load(u32::from(b)))), "{dt:?} {op:?} {b:#06x}");
            }
        }
    }
    let s = specials();
    let got = on_both(|d| arr(&s, &[s.len()], Dtype::F32, d).try_log().unwrap());
    for (i, &v) in s.iter().enumerate() {
        assert_eq!(got[i], reference::math::log_f32(v).to_bits(), "log {v:e}");
    }
}

#[test]
fn logsumexp_and_log_softmax() {
    let ninf = f32::NEG_INFINITY;
    let rows: Vec<[f32; 4]> = vec![
        [1.0, 2.0, 3.0, 4.0],
        [-1000.0, -1000.0, 0.0, 5.0],     // large spread: the shift avoids underflow everywhere
        [ninf, ninf, ninf, ninf],         // all -inf -> -inf
        [1.0, f32::INFINITY, 2.0, 3.0],   // +inf -> +inf
        [1.0, f32::NAN, 2.0, 3.0],        // NaN -> NaN
        [88.0, 88.5, 87.0, 89.0],         // exp(x) alone would overflow
    ];
    let flat: Vec<f32> = rows.iter().flatten().copied().collect();
    for dt in [Dtype::F32, Dtype::BF16] {
        let x = |d| arr(&flat, &[rows.len(), 4], dt, d);
        let lse = on_both(|d| x(d).try_logsumexp(-1).unwrap());
        let ls = on_both(|d| x(d).try_log_softmax(-1).unwrap());
        // the same graph built by hand from primitive ops
        let by_hand = on_both(|d| {
            let x = x(d);
            let m = x.try_max_axes(&[-1], true).unwrap();
            let inf = Array::scalar(f32::INFINITY, d).unwrap().astype(dt);
            let zero = Array::scalar(0.0, d).unwrap().astype(dt);
            let m = Array::try_where(&m.try_abs().unwrap().try_compare(&inf, CompareOp::Eq).unwrap(), &zero, &m).unwrap();
            let y = &x - &m;
            let l = y.exp().try_sum_axes(&[-1], true).unwrap().try_log().unwrap();
            &y - &l
        });
        assert_eq!(ls, by_hand, "{dt:?} log_softmax == its defining graph");
        let v: Vec<f32> = lse.iter().map(|&b| dt.load(b)).collect();
        assert_eq!(v[2], ninf, "all -inf");
        assert_eq!(v[3], f32::INFINITY, "+inf");
        assert!(v[4].is_nan(), "NaN");
        for (r, row) in rows.iter().enumerate().filter(|&(r, _)| [0, 1, 5].contains(&r)) {
            let lr: Vec<f64> = row.iter().map(|&e| f64::from(dt.load(dt.store(e)))).collect();
            let m = lr.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let want = m + lr.iter().map(|e| (e - m).exp()).sum::<f64>().ln();
            assert!((f64::from(v[r]) - want).abs() <= want.abs() * if dt == Dtype::F32 { 1e-6 } else { 1e-2 }, "{dt:?} row {r}: {} vs {want}", v[r]);
        }
    }
}

/// Dense f32 sample for the owned log (the 16-bit checks above cannot see a 1-ulp f32
/// change after rounding); the full 2^32 sweep is in `fpcheck --full`.
#[test]
fn log_f32_dense_sample_matches_reference() {
    let mut r = Rng::new(63);
    let x: Vec<f32> = (0..1 << 20).map(|i| if i % 2 == 0 { f32::from_bits(r.next_u32() & 0x7fff_ffff) } else { r.uniform(0.0, 4.0) }).collect();
    let got = on_both(|d| Array::from_slice(&x, &[x.len()], d).unwrap().try_log().unwrap());
    for (i, &v) in x.iter().enumerate() {
        assert_eq!(got[i], reference::math::log_f32(v).to_bits(), "log {v:e} ({:#010x})", v.to_bits());
    }
}
