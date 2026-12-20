//! The Mamba2 scan primitive: GPU == CPU == `reference::mamba2` bit for bit, chunked == one call,
//! and the reference against an independent f64 recurrence (so it is the right recurrence).

use super::*;
use reference::mamba2::{ScanDims, mamba2_scan};

struct Inputs {
    d: ScanDims,
    x: Vec<f32>,
    dt: Vec<f32>,
    da: Vec<f32>,
    b: Vec<f32>,
    c: Vec<f32>,
    s: Vec<f32>,
}

fn inputs(d: ScanDims, seed: u64) -> Inputs {
    let (bt, bthg) = (d.b * d.t, d.b * d.t * d.g * d.n);
    Inputs {
        d,
        x: rand(bt * d.h * d.p, seed, -1.5, 1.5),
        dt: rand(bt * d.h, seed + 1, 0.01, 0.4),
        da: rand(bt * d.h, seed + 2, 0.3, 0.999),
        b: rand(bthg, seed + 3, -1.0, 1.0),
        c: rand(bthg, seed + 4, -1.0, 1.0),
        s: rand(d.state_len(), seed + 5, -0.5, 0.5),
    }
}

fn run(i: &Inputs, dev: Device) -> (Vec<u32>, Vec<u32>) {
    let d = &i.d;
    let (s1, y) = Array::try_mamba2_scan(
        &arr(&i.x, &[d.b, d.t, d.h, d.p], dev),
        &arr(&i.dt, &[d.b, d.t, d.h], dev),
        &arr(&i.da, &[d.b, d.t, d.h], dev),
        &arr(&i.b, &[d.b, d.t, d.g, d.n], dev),
        &arr(&i.c, &[d.b, d.t, d.g, d.n], dev),
        &arr(&i.s, &[d.b, d.h, d.p, d.n], dev),
    )
    .unwrap();
    (bits(&s1), bits(&y))
}

fn dims() -> Vec<ScanDims> {
    vec![
        ScanDims { b: 1, t: 1, g: 2, h: 4, n: 128, p: 8 },
        ScanDims { b: 2, t: 9, g: 2, h: 4, n: 128, p: 6 },
        ScanDims { b: 1, t: 33, g: 1, h: 3, n: 100, p: 5 },
        ScanDims { b: 1, t: 5, g: 4, h: 8, n: 16, p: 4 },
        ScanDims { b: 1, t: 3, g: 1, h: 2, n: 256, p: 3 },
    ]
}

#[test]
fn scan_gpu_cpu_and_reference_agree_bit_for_bit() {
    let _g = serial();
    for (k, d) in dims().into_iter().enumerate() {
        let i = inputs(d, 100 + k as u64);
        let (rs, ry) = mamba2_scan(&d, &i.x, &i.dt, &i.da, &i.b, &i.c, &i.s);
        let (rs, ry): (Vec<u32>, Vec<u32>) = (rs.iter().map(|x| x.to_bits()).collect(), ry.iter().map(|x| x.to_bits()).collect());
        for dev in [Device::Cpu, Device::Gpu] {
            let (s, y) = run(&i, dev);
            assert_eq!(s, rs, "state, {dev:?}, {d:?}");
            assert_eq!(y, ry, "y, {dev:?}, {d:?}");
        }
    }
}

#[test]
fn scan_chunked_equals_one_call() {
    let _g = serial();
    let d = ScanDims { b: 1, t: 11, g: 2, h: 4, n: 128, p: 4 };
    let i = inputs(d, 7);
    let (s_all, y_all) = run(&i, Device::Gpu);
    let mut st = i.s.clone();
    let mut ys = vec![];
    for (lo, hi) in [(0, 4), (4, 5), (5, 11)] {
        let part = ScanDims { t: hi - lo, ..d };
        let sl = |v: &[f32], w: usize| v[lo * w..hi * w].to_vec();
        let ci = Inputs { d: part, x: sl(&i.x, d.h * d.p), dt: sl(&i.dt, d.h), da: sl(&i.da, d.h), b: sl(&i.b, d.g * d.n), c: sl(&i.c, d.g * d.n), s: st.clone() };
        let dev = Device::Gpu;
        let (s1, y) = Array::try_mamba2_scan(
            &arr(&ci.x, &[1, part.t, d.h, d.p], dev),
            &arr(&ci.dt, &[1, part.t, d.h], dev),
            &arr(&ci.da, &[1, part.t, d.h], dev),
            &arr(&ci.b, &[1, part.t, d.g, d.n], dev),
            &arr(&ci.c, &[1, part.t, d.g, d.n], dev),
            &arr(&ci.s, &[1, d.h, d.p, d.n], dev),
        )
        .unwrap();
        st = s1.to_vec().unwrap();
        ys.extend(bits(&y));
    }
    assert_eq!(ys, y_all);
    assert_eq!(st.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), s_all);
}

/// `s = s * dA + x * dt * B; y = s . C` in f64 and the straightforward order.
#[test]
fn reference_is_the_mamba2_recurrence() {
    let d = ScanDims { b: 1, t: 6, g: 2, h: 4, n: 40, p: 3 };
    let i = inputs(d, 55);
    let (rs, ry) = mamba2_scan(&d, &i.x, &i.dt, &i.da, &i.b, &i.c, &i.s);
    let mut st: Vec<f64> = i.s.iter().map(|&v| v as f64).collect();
    let mut worst = 0f64;
    for t in 0..d.t {
        for h in 0..d.h {
            let g = h / (d.h / d.g);
            for p in 0..d.p {
                let row = (h * d.p + p) * d.n;
                let (xv, dtv, dav) = (i.x[(t * d.h + h) * d.p + p] as f64, i.dt[t * d.h + h] as f64, i.da[t * d.h + h] as f64);
                let mut y = 0f64;
                for n in 0..d.n {
                    let bn = i.b[(t * d.g + g) * d.n + n] as f64;
                    let cn = i.c[(t * d.g + g) * d.n + n] as f64;
                    st[row + n] = st[row + n] * dav + bn * xv * dtv;
                    y += st[row + n] * cn;
                }
                worst = worst.max((y - ry[(t * d.h + h) * d.p + p] as f64).abs());
            }
        }
    }
    assert!(worst < 1e-4, "y differs from the f64 recurrence by {worst}");
    for (a, b) in st.iter().zip(&rs) {
        assert!((a - *b as f64).abs() < 1e-4);
    }
}
