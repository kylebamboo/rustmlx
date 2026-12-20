//! Independent host (`f64`) reference maths for tiny encoder checkpoints: written from the
//! published model code (Hugging Face / remote code), not from the crate's graphs, so a
//! wrong weight layout or activation order shows up as a value mismatch.

use rustmlx::{Array, Device, safetensors};
use crate::tmp_path::TmpPath;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

pub fn temp_dir(tag: &str) -> TmpPath {
    static N: AtomicU64 = AtomicU64::new(0);
    let id = N.fetch_add(1, Ordering::Relaxed);
    TmpPath::dir("rustmlx-encsem", &format!("{tag}-{id}"))
}

pub fn det_f32(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
    (0..n)
        .map(|_| {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            let u = s.wrapping_mul(0x2545_F491_4F6C_DD1D);
            let f = ((u >> 40) as f32) / ((1u32 << 24) as f32);
            (f * 2.0 - 1.0) * scale
        })
        .collect()
}

/// Named `f32` tensors kept on the host (for the reference) and written as SafeTensors.
#[derive(Default)]
pub struct Tensors(pub Vec<(String, Vec<f32>, Vec<usize>)>);

impl Tensors {
    pub fn push(&mut self, name: &str, shape: &[usize], seed: u64, scale: f32) -> Vec<f32> {
        let v = det_f32(shape.iter().product(), seed, scale);
        self.0.push((name.into(), v.clone(), shape.to_vec()));
        v
    }
    pub fn put(&mut self, name: &str, shape: &[usize], v: Vec<f32>) {
        self.0.push((name.into(), v, shape.to_vec()));
    }
    pub fn get(&self, name: &str) -> &[f32] {
        &self.0.iter().find(|(n, ..)| n == name).unwrap_or_else(|| panic!("no tensor {name}")).1
    }
    pub fn save(&self, dir: &Path) {
        let arrays: Vec<(String, Array)> =
            self.0.iter().map(|(n, v, s)| (n.clone(), Array::from_slice(v, s, Device::Cpu).unwrap())).collect();
        let refs: Vec<(&str, &Array)> = arrays.iter().map(|(n, a)| (n.as_str(), a)).collect();
        safetensors::save(dir.join("model.safetensors"), &refs, &[]).unwrap();
    }
}

/// Row-major `[rows, cols]` host matrix.
#[derive(Clone, Debug)]
pub struct M {
    pub r: usize,
    pub c: usize,
    pub d: Vec<f64>,
}

impl M {
    pub fn zeros(r: usize, c: usize) -> M {
        M { r, c, d: vec![0.0; r * c] }
    }
    pub fn at(&self, i: usize, j: usize) -> f64 {
        self.d[i * self.c + j]
    }
    pub fn rows_of(&self, ids: &[u32]) -> M {
        let mut out = M::zeros(ids.len(), self.c);
        for (t, &id) in ids.iter().enumerate() {
            out.d[t * self.c..(t + 1) * self.c].copy_from_slice(&self.d[id as usize * self.c..(id as usize + 1) * self.c]);
        }
        out
    }
    pub fn add(&self, o: &M) -> M {
        assert_eq!((self.r, self.c), (o.r, o.c));
        M { r: self.r, c: self.c, d: self.d.iter().zip(&o.d).map(|(a, b)| a + b).collect() }
    }
    pub fn add_row(&self, row: &[f32]) -> M {
        let mut out = self.clone();
        for i in 0..self.r {
            for j in 0..self.c {
                out.d[i * self.c + j] += f64::from(row[j]);
            }
        }
        out
    }
    pub fn cols(&self, lo: usize, hi: usize) -> M {
        let mut out = M::zeros(self.r, hi - lo);
        for i in 0..self.r {
            for j in lo..hi {
                out.d[i * (hi - lo) + j - lo] = self.at(i, j);
            }
        }
        out
    }
    pub fn map2(&self, o: &M, f: impl Fn(f64, f64) -> f64) -> M {
        M { r: self.r, c: self.c, d: self.d.iter().zip(&o.d).map(|(&a, &b)| f(a, b)).collect() }
    }
}

pub fn mat(v: &[f32], r: usize, c: usize) -> M {
    assert_eq!(v.len(), r * c);
    M { r, c, d: v.iter().map(|&x| f64::from(x)).collect() }
}

/// `x @ w^T (+ b)` with `w` `[out, in]` (PyTorch `nn.Linear`).
pub fn linear(x: &M, w: &[f32], out: usize, b: Option<&[f32]>) -> M {
    let inn = x.c;
    assert_eq!(w.len(), out * inn);
    let mut y = M::zeros(x.r, out);
    for i in 0..x.r {
        for o in 0..out {
            let mut acc = b.map_or(0.0, |b| f64::from(b[o]));
            for k in 0..inn {
                acc += x.at(i, k) * f64::from(w[o * inn + k]);
            }
            y.d[i * out + o] = acc;
        }
    }
    y
}

pub fn layer_norm(x: &M, w: &[f32], b: &[f32], eps: f64) -> M {
    let mut y = x.clone();
    for i in 0..x.r {
        let row = &x.d[i * x.c..(i + 1) * x.c];
        let mu = row.iter().sum::<f64>() / x.c as f64;
        let var = row.iter().map(|v| (v - mu) * (v - mu)).sum::<f64>() / x.c as f64;
        for j in 0..x.c {
            y.d[i * x.c + j] = (row[j] - mu) / (var + eps).sqrt() * f64::from(w[j]) + f64::from(b[j]);
        }
    }
    y
}

pub fn rms_norm(x: &M, w: &[f32], eps: f64) -> M {
    let mut y = x.clone();
    for i in 0..x.r {
        let row = &x.d[i * x.c..(i + 1) * x.c];
        let ms = row.iter().map(|v| v * v).sum::<f64>() / x.c as f64;
        for j in 0..x.c {
            y.d[i * x.c + j] = row[j] / (ms + eps).sqrt() * f64::from(w[j]);
        }
    }
    y
}

/// `erf` to ~1e-15 (Maclaurin series near 0, continued fraction for the tail).
fn erf(x: f64) -> f64 {
    let a = x.abs();
    let r = if a < 3.0 {
        let (mut term, mut sum, mut n) = (a, a, 0.0);
        while term.abs() > 1e-17 * sum.abs() {
            n += 1.0;
            term *= -a * a / n;
            sum += term / (2.0 * n + 1.0);
        }
        sum * 2.0 / std::f64::consts::PI.sqrt()
    } else {
        // erfc continued fraction (Lentz), plenty accurate for |x| >= 3
        let mut f = 0.0;
        for k in (1..60).rev() {
            f = f64::from(k) / 2.0 / (a + f);
        }
        1.0 - (-a * a).exp() / std::f64::consts::PI.sqrt() / (a + f)
    };
    r.copysign(x)
}

pub fn gelu_erf(x: f64) -> f64 {
    0.5 * x * (1.0 + erf(x / std::f64::consts::SQRT_2))
}

pub fn silu(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

/// Multi-head attention over `[T, H * hd]` q / k / v with an additive score bias `bias(h, i, j)`
/// (`f64::NEG_INFINITY` masks the key).
pub fn attention(q: &M, k: &M, v: &M, heads: usize, hd: usize, scale: f64, bias: impl Fn(usize, usize, usize) -> f64) -> M {
    let t = q.r;
    let mut out = M::zeros(t, heads * hd);
    for h in 0..heads {
        for i in 0..t {
            let s: Vec<f64> = (0..t)
                .map(|j| (0..hd).map(|e| q.at(i, h * hd + e) * k.at(j, h * hd + e)).sum::<f64>() * scale + bias(h, i, j))
                .collect();
            let m = s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let p: Vec<f64> = s.iter().map(|x| (x - m).exp()).collect();
            let z: f64 = p.iter().sum();
            for e in 0..hd {
                out.d[i * heads * hd + h * hd + e] = (0..t).map(|j| p[j] / z * v.at(j, h * hd + e)).sum();
            }
        }
    }
    out
}

/// RoPE on `[T, H * hd]` at positions `0..T`. `interleaved`: rotate adjacent pairs `(2i, 2i+1)`
/// (`view_as_complex` on `reshape(..., -1, 2)`); otherwise NeoX halves `(i, i + hd/2)`.
pub fn rope(x: &M, heads: usize, hd: usize, theta: f64, interleaved: bool) -> M {
    let mut y = x.clone();
    for t in 0..x.r {
        for h in 0..heads {
            for i in 0..hd / 2 {
                let ang = t as f64 / theta.powf(2.0 * i as f64 / hd as f64);
                let (c, s) = (ang.cos(), ang.sin());
                let (a, b) = if interleaved { (2 * i, 2 * i + 1) } else { (i, i + hd / 2) };
                let (xa, xb) = (x.at(t, h * hd + a), x.at(t, h * hd + b));
                y.d[t * x.c + h * hd + a] = xa * c - xb * s;
                y.d[t * x.c + h * hd + b] = xa * s + xb * c;
            }
        }
    }
    y
}

/// `|got - want| <= tol` element-wise against an `[T, D]` model output.
pub fn assert_close(got: &Array, want: &M, tol: f64, ctx: &str) {
    assert_eq!(got.shape(), [want.r, want.c], "{ctx}: shape");
    let g = got.to_vec().unwrap();
    let mut worst = (0.0_f64, 0);
    for (i, (&a, &b)) in g.iter().zip(&want.d).enumerate() {
        let e = (f64::from(a) - b).abs();
        if e > worst.0 {
            worst = (e, i);
        }
    }
    assert!(worst.0 <= tol, "{ctx}: max |err| {} at [{}] (got {}, want {})", worst.0, worst.1, g[worst.1], want.d[worst.1]);
}
