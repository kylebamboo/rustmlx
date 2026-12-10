#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Phase 2.5: RoPE. Tables from owned f64 trig (OS-independent), rotation bit-exact:
//! GPU == CPU == oracle (`reference::rope::rotate`) in f32/f16/bf16, both pair layouts,
//! partial rotary, leading batch/head dims, position offsets.

use reference::dtype::Dtype;
use reference::rng::Rng;
use rustmlx::{Array, Device, rope_tables};

fn on_both(build: impl Fn(Device) -> Array) -> Vec<u32> {
    let g = build(Device::Gpu).to_bits().unwrap();
    let c = build(Device::Cpu).to_bits().unwrap();
    assert_eq!(g, c, "GPU and CPU streams differ");
    g
}

#[test]
fn rope_bit_exact_all_layouts_and_dtypes() {
    let mut r = Rng::new(61);
    let (b, h, t) = (2usize, 3usize, 17usize);
    for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
        for (d, dims) in [(64usize, 64usize), (64, 32), (24, 8)] {
            for traditional in [false, true] {
                for offset in [0u32, 1000, 131_072] {
                    let x: Vec<f32> = (0..b * h * t * d).map(|_| r.uniform(-4.0, 4.0)).collect();
                    let got = on_both(|dev| {
                        let (c, s) = rope_tables(offset, t, dims, 10_000.0, 1.0, dev).unwrap();
                        Array::from_slice(&x, &[b, h, t, d], dev).unwrap().astype(dt).rope(&c, &s, traditional)
                    });
                    let (c, s) = reference::rope::tables(offset, t, dims, 10_000.0, 1.0);
                    let half = dims / 2;
                    let mut want = vec![];
                    for (row_i, row) in x.chunks(d).enumerate() {
                        let p = row_i % t;
                        let loaded: Vec<f32> = row.iter().map(|&v| dt.load(dt.store(v))).collect();
                        let y = reference::rope::rotate(&loaded, &c[p * half..(p + 1) * half], &s[p * half..(p + 1) * half], dims, traditional);
                        want.extend(y.into_iter().map(|v| dt.store(v)));
                    }
                    assert_eq!(got, want, "{dt:?} d={d} dims={dims} trad={traditional} offset={offset}");
                }
            }
        }
    }
}

#[test]
fn rope_on_transposed_heads_and_properties() {
    // [T, H, D] viewed as [H, T, D] (the usual reshape/transpose before attention)
    let (t, h, d) = (9usize, 4usize, 32usize);
    let x: Vec<f32> = (0..t * h * d).map(|i| ((i * 37) % 101) as f32 / 50.0 - 1.0).collect();
    let got = on_both(|dev| {
        let (c, s) = rope_tables(5, t, d, 500_000.0, 1.0, dev).unwrap();
        Array::from_slice(&x, &[t, h, d], dev).unwrap().transpose(&[1, 0, 2]).rope(&c, &s, false)
    });
    // rotation preserves each pair's norm (to f32 rounding)
    let y: Vec<f32> = got.iter().map(|&b| f32::from_bits(b)).collect();
    for hh in 0..h {
        for tt in 0..t {
            for j in 0..d / 2 {
                let xin = |k: usize| x[(tt * h + hh) * d + k];
                let yo = |k: usize| y[(hh * t + tt) * d + k];
                let n0 = xin(j).hypot(xin(j + d / 2));
                let n1 = yo(j).hypot(yo(j + d / 2));
                assert!((n0 - n1).abs() <= 1e-5 * n0.max(1.0));
            }
        }
    }
    // position 0 with offset 0 is the identity rotation
    let id = on_both(|dev| {
        let (c, s) = rope_tables(0, 1, 8, 10_000.0, 1.0, dev).unwrap();
        Array::from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], &[1, 8], dev).unwrap().rope(&c, &s, false)
    });
    assert_eq!(id, [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0].map(f32::to_bits));
}

#[test]
fn rope_argument_errors() {
    let g = Device::Gpu;
    let x = Array::from_slice(&[0.0; 4 * 8], &[4, 8], g).unwrap();
    let (c, s) = rope_tables(0, 4, 8, 10_000.0, 1.0, g).unwrap();
    assert!(x.try_rope(&c.slice(0, 0, 3), &s, false).is_err(), "T mismatch");
    let (c16, s16) = rope_tables(0, 4, 16, 10_000.0, 1.0, g).unwrap();
    assert!(x.try_rope(&c16, &s16, false).is_err(), "dims > D");
    assert!(x.try_rope(&c.astype(Dtype::BF16), &s, false).is_err(), "tables must be F32");
    assert!(rope_tables(0, 4, 7, 10_000.0, 1.0, g).is_err(), "odd dims");
    assert!(rope_tables(0, 4, 8, f64::NAN, 1.0, g).is_err());
    assert!(rope_tables(2_000_000, 4, 8, 10_000.0, 1.0, g).is_err(), "positions beyond reduction range");
}
