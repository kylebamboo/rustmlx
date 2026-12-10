#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Phase 3.1: fused attention == the unfused graph softmax((q @ k^T) * scale + mask) @ v,
//! bit for bit, on both streams, in every dtype.

use reference::dtype::Dtype;
use reference::rng::Rng;
use rustmlx::{Array, AttnMask, Device};

struct Case {
    b: usize,
    h: usize,
    hkv: usize,
    tq: usize,
    tk: usize,
    d: usize,
    mask: AttnMask,
}

fn unfused(q: &Array, k: &Array, v: &Array, c: &Case, scale: f32, dt: Dtype, dev: Device) -> Array {
    let g = c.h / c.hkv;
    let q5 = q.reshape(&[c.b, c.hkv, g, c.tq, c.d]);
    let k5 = k.reshape(&[c.b, c.hkv, 1, c.tk, c.d]);
    let v5 = v.reshape(&[c.b, c.hkv, 1, c.tk, c.d]);
    let sc = Array::scalar(scale, dev).unwrap().astype(dt);
    let mut s = &q5.matmul(&k5.transpose(&[0, 1, 2, 4, 3])) * &sc;
    if let AttnMask::Causal { .. } = c.mask {
        let m: Vec<f32> = (0..c.tq * c.tk)
            .map(|e| if c.mask.visible(e / c.tk, e % c.tk).unwrap() { 0.0 } else { f32::NEG_INFINITY })
            .collect();
        s = &s + &Array::from_slice(&m, &[c.tq, c.tk], dev).unwrap().astype(dt);
    }
    s.softmax(-1).matmul(&v5).reshape(&[c.b, c.h, c.tq, c.d])
}

fn run(c: &Case, dt: Dtype, seed: u64) {
    let mut r = Rng::new(seed);
    let mut data = |n: usize| -> Vec<f32> { (0..n).map(|_| r.uniform(-2.0, 2.0)).collect() };
    let (qd, kd, vd) = (data(c.b * c.h * c.tq * c.d), data(c.b * c.hkv * c.tk * c.d), data(c.b * c.hkv * c.tk * c.d));
    let scale = 1.0 / (c.d as f32).sqrt();
    let mk = |x: &[f32], s: &[usize], dev| Array::from_slice(x, s, dev).unwrap().astype(dt);
    let mut results = vec![];
    for dev in [Device::Gpu, Device::Cpu] {
        let q = mk(&qd, &[c.b, c.h, c.tq, c.d], dev);
        let k = mk(&kd, &[c.b, c.hkv, c.tk, c.d], dev);
        let v = mk(&vd, &[c.b, c.hkv, c.tk, c.d], dev);
        let fused = Array::attention(&q, &k, &v, scale, c.mask).to_bits().unwrap();
        let reference = unfused(&q, &k, &v, c, scale, dt, dev).to_bits().unwrap();
        assert_eq!(fused, reference, "{dt:?} {dev:?} fused != unfused: b{} h{} hkv{} tq{} tk{} d{} {:?}", c.b, c.h, c.hkv, c.tq, c.tk, c.d, c.mask);
        results.push(fused);
    }
    assert_eq!(results[0], results[1], "GPU and CPU streams differ");
}

#[test]
fn fused_equals_unfused_across_shapes_masks_and_dtypes() {
    let causal = AttnMask::Causal { offset: 0, window: 0 };
    let cases = [
        Case { b: 1, h: 2, hkv: 2, tq: 5, tk: 5, d: 16, mask: AttnMask::None },
        Case { b: 2, h: 4, hkv: 4, tq: 17, tk: 17, d: 64, mask: causal },
        Case { b: 1, h: 8, hkv: 2, tq: 9, tk: 9, d: 32, mask: causal }, // GQA
        Case { b: 1, h: 4, hkv: 1, tq: 1, tk: 300, d: 128, mask: AttnMask::Causal { offset: 299, window: 0 } }, // decode, MQA
        Case { b: 1, h: 2, hkv: 2, tq: 3, tk: 600, d: 24, mask: AttnMask::Causal { offset: 597, window: 0 } }, // > 2 key blocks
        Case { b: 1, h: 2, hkv: 1, tq: 40, tk: 40, d: 32, mask: AttnMask::Causal { offset: 0, window: 7 } }, // sliding window
        Case { b: 1, h: 2, hkv: 2, tq: 33, tk: 257, d: 256, mask: AttnMask::None },
    ];
    for (n, c) in cases.iter().enumerate() {
        for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
            run(c, dt, 100 + n as u64);
        }
    }
}

/// Few query rows (Tq <= 4) use the three-stage decode schedule: same bits as the graph.
#[test]
fn decode_schedule_equals_unfused() {
    let c = |b, h, hkv, tq, tk, d, mask| Case { b, h, hkv, tq, tk, d, mask };
    let causal = |offset, window| AttnMask::Causal { offset, window };
    let cases = [
        c(1, 8, 2, 1, 1, 64, causal(0, 0)),       // a single key
        c(2, 8, 2, 1, 37, 128, causal(36, 0)),    // batch 2, GQA, Tk not a multiple of 32
        c(1, 4, 4, 2, 17, 256, causal(15, 5)),    // d = 256, sliding window
        c(1, 2, 1, 4, 40, 32, causal(36, 7)),     // Tq = 4 (largest decode case)
        c(1, 4, 1, 3, 1100, 96, AttnMask::None), // several 32-key load steps + tail
        c(1, 2, 2, 1, 64, 8, causal(2, 0)),       // most keys masked (offset < Tk - 1)
    ];
    for (n, cs) in cases.iter().enumerate() {
        for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
            run(cs, dt, 200 + n as u64);
        }
    }
}

#[test]
fn fully_masked_rows_are_nan_and_offsets_work() {
    // offset 50 with window 4 over only 10 keys: every key is outside the window -> NaN rows
    let c = Case { b: 1, h: 1, hkv: 1, tq: 2, tk: 10, d: 8, mask: AttnMask::Causal { offset: 50, window: 4 } };
    run(&c, Dtype::F32, 7);
    let q = Array::from_slice(&[0.5; 16], &[1, 1, 2, 8], Device::Gpu).unwrap();
    let kv = Array::from_slice(&[0.25; 80], &[1, 1, 10, 8], Device::Gpu).unwrap();
    let o = Array::attention(&q, &kv, &kv, 0.35, c.mask).to_vec().unwrap();
    assert!(o.iter().all(|x| x.is_nan()));
    // inputs that are views at odd element offsets in 16-bit dtypes: byte offsets of 2 mod 4
    for dt in [Dtype::BF16, Dtype::F16] {
        let big = Array::from_slice(&(0..3 * 17).map(|i| (i % 7) as f32 * 0.1).collect::<Vec<_>>(), &[3 * 17], Device::Gpu).unwrap().astype(dt);
        let q = big.slice(0, 1, 49).reshape(&[1, 1, 3, 16]); // offset 1 element
        let k = big.slice(0, 3, 35).reshape(&[1, 1, 2, 16]); // offset 3
        let got = Array::attention(&q, &k, &k, 0.25, AttnMask::None).to_bits().unwrap();
        let want = Array::attention(&q.on(Device::Cpu), &k.on(Device::Cpu), &k.on(Device::Cpu), 0.25, AttnMask::None).to_bits().unwrap();
        assert_eq!(got, want, "{dt:?}");
    }
}

#[test]
fn attention_argument_errors() {
    let g = Device::Gpu;
    let q = Array::from_slice(&[0.0; 3 * 2 * 4], &[1, 3, 2, 4], g).unwrap();
    let kv = Array::from_slice(&[0.0; 2 * 2 * 4], &[1, 2, 2, 4], g).unwrap();
    assert!(Array::try_attention(&q, &kv, &kv, 0.5, AttnMask::None).is_err(), "H % Hkv != 0");
    let big = Array::from_slice(&vec![0.0; 300], &[1, 1, 1, 300], g).unwrap();
    assert!(Array::try_attention(&big, &big, &big, 0.5, AttnMask::None).is_err(), "D > 256");
    assert!(Array::try_attention(&q, &q, &q, f32::NAN, AttnMask::None).is_err());
    assert!(Array::try_attention(&q, &q.astype(Dtype::F16), &q, 0.5, AttnMask::None).is_err());
    // query positions offset + i must fit the GPU's uint
    let near_max = AttnMask::Causal { offset: u32::MAX - 1, window: 0 };
    assert!(Array::try_attention(&q, &q, &q, 0.5, near_max).is_err(), "offset + Tq overflows");
    assert!(Array::try_attention(&q, &q, &q, 0.5, AttnMask::Causal { offset: u32::MAX - 2, window: 0 }).is_ok());
}
