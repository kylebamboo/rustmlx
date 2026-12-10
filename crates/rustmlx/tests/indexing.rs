#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Phase 2.4: slice / concatenate / take_rows, and the Phase-2 exit test: a hand-written
//! tiny transformer whose logits are bit-identical on the GPU and CPU streams.

use reference::dtype::Dtype;
use reference::rng::Rng;
use rustmlx::{Array, Device};

fn on_both(build: impl Fn(Device) -> Array) -> Vec<u32> {
    let g = build(Device::Gpu).to_bits().unwrap();
    let c = build(Device::Cpu).to_bits().unwrap();
    assert_eq!(g, c, "GPU and CPU streams differ");
    g
}

fn vals(r: &mut Rng, n: usize, scale: f32) -> Vec<f32> {
    (0..n).map(|_| r.uniform(-scale, scale)).collect()
}

#[test]
fn slice_and_concatenate() {
    let x: Vec<f32> = (0..4 * 5 * 6).map(|i| i as f32).collect();
    // slice along each axis, then make contiguous: oracle by index arithmetic
    for (axis, a, b) in [(0isize, 1, 3), (1, 2, 5), (2, 0, 4), (-1, 5, 6), (1, 3, 3)] {
        let got = on_both(|d| Array::from_slice(&x, &[4, 5, 6], d).unwrap().slice(axis, a, b).contiguous());
        let ax = if axis < 0 { (axis + 3) as usize } else { axis as usize };
        let mut want = vec![];
        for i in 0..4 {
            for j in 0..5 {
                for k in 0..6 {
                    let c = [i, j, k][ax];
                    if c >= a && c < b {
                        want.push(x[(i * 5 + j) * 6 + k].to_bits());
                    }
                }
            }
        }
        assert_eq!(got, want, "slice axis {axis} {a}..{b}");
    }
    // concatenate strided pieces (incl. a transposed one and an empty one) along axis 1
    let got = on_both(|d| {
        let base = Array::from_slice(&x, &[4, 5, 6], d).unwrap();
        let p0 = base.slice(1, 0, 2);
        let p1 = base.slice(1, 2, 2); // empty
        let p2 = base.transpose(&[0, 2, 1]).slice(2, 0, 3).transpose(&[0, 2, 1]); // rows 0..3, strided
        Array::concatenate(&[&p0, &p1, &p2], 1)
    });
    let mut want = vec![];
    for i in 0..4 {
        for j in (0..2).chain(0..3) {
            for k in 0..6 {
                want.push(x[(i * 5 + j) * 6 + k].to_bits());
            }
        }
    }
    assert_eq!(got, want);
    // dtypes are bit-moved: bf16 and u32 concatenation
    let h = on_both(|d| {
        let a = Array::from_slice(&x[..6], &[6], d).unwrap().astype(Dtype::BF16);
        Array::concatenate(&[&a, &a.slice(0, 1, 3)], 0)
    });
    assert_eq!(h.len(), 8);
    let g = Device::Gpu;
    let a = Array::from_slice(&x[..6], &[2, 3], g).unwrap();
    assert!(a.try_slice(1, 2, 4).is_err());
    assert!(Array::try_concatenate(&[&a, &a.t()], 0).is_err());
}

#[test]
fn take_rows_gathers_and_marks_out_of_range() {
    let mut r = Rng::new(51);
    for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
        let table = vals(&mut r, 10 * 7, 3.0);
        let idx = [3u32, 0, 9, 3, 10, 4_000_000_000, 1];
        let got = on_both(|d| {
            Array::from_slice(&table, &[10, 7], d).unwrap().astype(dt).take_rows(&Array::from_indices(&idx, &[7], d).unwrap())
        });
        let stored: Vec<u32> = table.iter().map(|&v| dt.store(v)).collect();
        let want = reference::index::take_rows(&stored, 10, 7, &idx, dt);
        assert_eq!(got, want, "{dt:?}");
        assert!(dt.load(got[4 * 7]).is_nan(), "out-of-range row is NaN");
    }
    // zero-length gather and all-identical indices
    let e = on_both(|d| Array::from_slice(&[1.0; 6], &[3, 2], d).unwrap().take_rows(&Array::from_indices(&[], &[0], d).unwrap()));
    assert!(e.is_empty());
    let same = on_both(|d| Array::from_slice(&[1.0, 2.0, 3.0, 4.0], &[2, 2], d).unwrap().take_rows(&Array::from_indices(&[1; 300], &[300], d).unwrap()));
    assert!(same.chunks(2).all(|r| r == [3.0f32.to_bits(), 4.0f32.to_bits()]));
    // N-d indices
    let t = Array::from_slice(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Gpu).unwrap();
    let i = Array::from_indices(&[1, 0, 1, 1], &[2, 2], Device::Gpu).unwrap();
    let y = t.take_rows(&i);
    assert_eq!(y.shape(), [2, 2, 2]);
    assert_eq!(y.to_vec().unwrap(), vec![3.0, 4.0, 1.0, 2.0, 3.0, 4.0, 3.0, 4.0]);
}

struct Weights {
    emb: Vec<f32>,
    layers: Vec<[Vec<f32>; 7]>, // wq wk wv wo w1 w2 norm
    final_norm: Vec<f32>,
}

const V: usize = 50;
const D: usize = 64;
const H: usize = 4;
const HD: usize = D / H;
const F: usize = 128;
const T: usize = 12;

fn weights() -> Weights {
    let mut r = Rng::new(52);
    let s = 1.0 / (D as f32).sqrt();
    Weights {
        emb: vals(&mut r, V * D, 1.0),
        layers: (0..2)
            .map(|_| {
                [
                    vals(&mut r, D * D, s),
                    vals(&mut r, D * D, s),
                    vals(&mut r, D * D, s),
                    vals(&mut r, D * D, s),
                    vals(&mut r, F * D, s),
                    vals(&mut r, D * F, 1.0 / (F as f32).sqrt()),
                    (0..D).map(|_| r.uniform(0.5, 1.5)).collect(),
                ]
            })
            .collect(),
        final_norm: (0..D).map(|_| r.uniform(0.5, 1.5)).collect(),
    }
}

/// Llama-style pre-norm decoder: x = emb[tok]; per layer: x += Attn(RMSNorm(x)) with RoPE
/// (split-half, base 10000) on q and k; x += MLP(RMSNorm(x)); logits = RMSNorm(x) @ emb^T.
/// Linear weights are stored [out, in] and used as `w.t()`.
fn forward(w: &Weights, tokens: &[u32], dt: Dtype, d: Device) -> Array {
    let arr = |v: &[f32], shape: &[usize]| Array::from_slice(v, shape, d).unwrap().astype(dt);
    let scalar = |v: f32| Array::scalar(v, d).unwrap().astype(dt);
    let emb = arr(&w.emb, &[V, D]);
    let mut x = emb.take_rows(&Array::from_indices(tokens, &[T], d).unwrap());
    let (cos, sin) = rustmlx::rope_tables(0, T, HD, 10_000.0, 1.0, d).unwrap();
    let mask: Vec<f32> = (0..T * T).map(|i| if i % T > i / T { f32::NEG_INFINITY } else { 0.0 }).collect();
    let mask = arr(&mask, &[T, T]);
    let (one, neg_one, scale) = (scalar(1.0), scalar(-1.0), scalar(1.0 / (HD as f32).sqrt()));
    for l in &w.layers {
        let [wq, wk, wv, wo, w1, w2, g] = l;
        let h = x.rms_norm(&arr(g, &[D]), 1e-5);
        let heads = |wt: &[f32]| h.matmul(&arr(wt, &[D, D]).t()).reshape(&[T, H, HD]).transpose(&[1, 0, 2]); // [H, T, HD]
        let (q, k, v) = (heads(wq).rope(&cos, &sin, false), heads(wk).rope(&cos, &sin, false), heads(wv));
        let att = (&(&q.matmul(&k.transpose(&[0, 2, 1])) * &scale) + &mask).softmax(-1); // [H, T, T]
        let o = att.matmul(&v).transpose(&[1, 0, 2]).reshape(&[T, D]);
        x = &x + &o.matmul(&arr(wo, &[D, D]).t());
        let h = x.rms_norm(&arr(g, &[D]), 1e-5);
        let u = h.matmul(&arr(w1, &[F, D]).t());
        let silu = &u / &(&one + &(&u * &neg_one).exp()); // x * sigmoid(x) = x / (1 + exp(-x))
        x = &x + &silu.matmul(&arr(w2, &[D, F]).t());
    }
    x.rms_norm(&arr(&w.final_norm, &[D]), 1e-5).matmul(&emb.t()) // [T, V]
}

#[test]
fn tiny_transformer_logits_are_bit_identical_across_streams() {
    let w = weights();
    let tokens: Vec<u32> = (0..T as u32).map(|i| (i * 17 + 3) % V as u32).collect();
    for dt in [Dtype::F32, Dtype::BF16] {
        let logits = on_both(|d| forward(&w, &tokens, dt, d));
        assert_eq!(logits.len(), T * V);
        let vals: Vec<f32> = logits.iter().map(|&b| dt.load(b)).collect();
        assert!(vals.iter().all(|v| v.is_finite()), "{dt:?} logits finite");
        // greedy next token from the last position agrees too
        let next = on_both(|d| forward(&w, &tokens, dt, d).slice(0, T - 1, T).argmax(-1));
        assert!(next[0] < V as u32);
        // deterministic across runs
        assert_eq!(forward(&w, &tokens, dt, Device::Gpu).to_bits().unwrap(), logits);
    }
}

/// write_slice: values on both streams; an array still referenced (directly or through a
/// view) is never modified, whether or not the buffer could have been reused.
#[test]
fn write_slice_values_and_immutability() {
    let mut r = Rng::new(53);
    for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
        let base = vals(&mut r, 2 * 3 * 8 * 4, 2.0);
        let src = vals(&mut r, 2 * 3 * 2 * 4, 2.0);
        let got = on_both(|d| {
            let dest = Array::from_slice(&base, &[2, 3, 8, 4], d).unwrap().astype(dt);
            let s = Array::from_slice(&src, &[2, 3, 2, 4], d).unwrap().astype(dt);
            Array::write_slice(&dest, &s, 2, 5)
        });
        let mut want: Vec<u32> = base.iter().map(|&x| dt.store(x)).collect();
        for (i, &x) in src.iter().enumerate() {
            let (b, h, t, c) = (i / 24, (i / 8) % 3, (i / 4) % 2, i % 4);
            want[((b * 3 + h) * 8 + 5 + t) * 4 + c] = dt.store(x);
        }
        assert_eq!(got, want, "{dt:?}");
    }
    for d in [Device::Gpu, Device::Cpu] {
        let dest = Array::from_slice(&[0.0; 16], &[1, 1, 4, 4], d).unwrap();
        dest.eval().unwrap();
        let row = Array::from_slice(&[1.0; 4], &[1, 1, 1, 4], d).unwrap();
        // still held by `dest`: must be copied, never written in place
        let y = Array::write_slice(&dest, &row, 2, 1);
        assert_eq!(y.to_vec().unwrap()[4..8], [1.0; 4]);
        assert!(dest.to_vec().unwrap().iter().all(|&x| x == 0.0), "{d:?}: dest changed");
        // held only through an evaluated view: also never modified
        let view = y.slice(2, 1, 2);
        view.eval().unwrap();
        let z = Array::write_slice(&y, &Array::from_slice(&[2.0; 4], &[1, 1, 1, 4], d).unwrap(), 2, 1);
        drop(y);
        assert_eq!(z.to_vec().unwrap()[4..8], [2.0; 4]);
        assert_eq!(view.to_vec().unwrap(), [1.0; 4], "{d:?}: a live view saw the write");
    }
    let a = Array::from_slice(&[0.0; 8], &[2, 4], Device::Gpu).unwrap();
    assert!(Array::try_write_slice(&a, &Array::from_slice(&[0.0; 4], &[1, 4], Device::Gpu).unwrap(), 0, 2).is_err(), "out of range");
    assert!(Array::try_write_slice(&a, &Array::from_slice(&[0.0; 3], &[1, 3], Device::Gpu).unwrap(), 0, 0).is_err(), "shape");
}

/// The unshared case does reuse the buffer (the point of the op).
#[test]
fn write_slice_reuses_an_unshared_buffer() {
    let dest = Array::from_slice(&[0.0; 4096], &[1, 1, 1024, 4], Device::Gpu).unwrap();
    dest.eval().unwrap();
    let before = rustmlx::alloc::in_place_writes();
    let y = Array::write_slice(&dest, &Array::from_slice(&[3.0; 4], &[1, 1, 1, 4], Device::Gpu).unwrap(), 2, 7);
    drop(dest); // only the pending op refers to it now
    assert_eq!(y.to_vec().unwrap()[28..32], [3.0; 4]);
    assert!(rustmlx::alloc::in_place_writes() > before);
}
