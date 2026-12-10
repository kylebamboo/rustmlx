#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! GGUF block quantisation (Q8_0, Q4_K, Q6_K). The pinned dequantisation (docs/FP_CONTRACT.md,
//! "GGUF quantisation") on both streams equals an independent decoder of the raw bytes
//! written here (f64 arithmetic, no `reference` code), on random and adversarial blocks;
//! `gguf_matmul` (decode matvec and tiled prefill) equals the unfused dense graph; the
//! x-gradient matches the dense twin. Real tensors: ignored tests, see `real_*` below.

use reference::dtype::Dtype;
use reference::rng::Rng;
use rustmlx::grad::grad;
use rustmlx::{Array, Device, GgufFormat, GgufWeight, Result};

const DTYPES: [Dtype; 3] = [Dtype::F32, Dtype::F16, Dtype::BF16];

fn on_both(build: impl Fn(Device) -> Array) -> Vec<u32> {
    let g = build(Device::Gpu).to_bits().unwrap();
    let c = build(Device::Cpu).to_bits().unwrap();
    assert_eq!(g, c, "GPU and CPU streams differ");
    g
}

// ---- independent decoder (raw GGUF bytes -> exact f64 -> one rounding) --------------------

/// IEEE half -> f64, by hand.
fn half(h: u16) -> f64 {
    let s = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let e = ((h >> 10) & 0x1f) as i32;
    let m = (h & 0x3ff) as f64;
    match e {
        0 => s * m * 2f64.powi(-24),
        31 if m == 0.0 => s * f64::INFINITY,
        31 => f64::NAN,
        _ => s * (1.0 + m / 1024.0) * 2f64.powi(e - 15),
    }
}

/// Every weight of `raw` (n rows of k) as dtype bits. All products are exact in f64 and the
/// Q4_K difference needs < 53 bits, so `as f32` is the only rounding before the dtype store.
/// Q6_K follows llama.cpp's `dequantize_row_q6_K` loop literally.
fn decode(fmt: GgufFormat, raw: &[u8], k: usize, dt: Dtype) -> Vec<u32> {
    let mut out = vec![];
    match fmt {
        GgufFormat::Q8_0 => {
            for b in raw.chunks(34) {
                let d = half(u16::from_le_bytes([b[0], b[1]]));
                for &q in &b[2..34] {
                    out.push(d * (q as i8) as f64);
                }
            }
        }
        GgufFormat::Q4K => {
            for b in raw.chunks(144) {
                let d = half(u16::from_le_bytes([b[0], b[1]]));
                let dmin = half(u16::from_le_bytes([b[2], b[3]]));
                let s = &b[4..16];
                let qs = &b[16..144];
                // 6-bit scale/min of sub-block j, written out from the bit layout
                let sm = |j: usize| -> (f64, f64) {
                    let (sc, m) = if j < 4 {
                        (s[j] % 64, s[j + 4] % 64)
                    } else {
                        (s[j + 4] % 16 + (s[j - 4] / 64) * 16, s[j + 4] / 16 + (s[j] / 64) * 16)
                    };
                    (sc as f64, m as f64)
                };
                for e in 0..256 {
                    let (c, l, high) = (e / 64, e % 32, (e % 64) >= 32);
                    let byte = qs[32 * c + l];
                    let q = if high { byte / 16 } else { byte % 16 } as f64;
                    let (sc, m) = sm(e / 32);
                    out.push(d * sc * q - dmin * m);
                }
            }
        }
        GgufFormat::Q6K => {
            for b in raw.chunks(210) {
                let d = half(u16::from_le_bytes([b[208], b[209]]));
                let mut y = [0f64; 256];
                for n in 0..2 {
                    let (ql, qh, sc) = (&b[64 * n..], &b[128 + 32 * n..], &b[192 + 8 * n..]);
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = ((ql[l] & 0xf) | ((qh[l] & 3) << 4)) as i32 - 32;
                        let q2 = ((ql[l + 32] & 0xf) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
                        let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
                        let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
                        let s = |i: usize| sc[i] as i8 as f64;
                        y[128 * n + l] = d * s(is) * q1 as f64;
                        y[128 * n + l + 32] = d * s(is + 2) * q2 as f64;
                        y[128 * n + l + 64] = d * s(is + 4) * q3 as f64;
                        y[128 * n + l + 96] = d * s(is + 6) * q4 as f64;
                    }
                }
                out.extend(y);
            }
        }
    }
    assert!(out.len().is_multiple_of(k));
    out.into_iter().map(|v| dt.store(v as f32)).collect()
}

// ---- block generators --------------------------------------------------------------------

/// Adversarial f16 scales: ±0, subnormals, extremes, ±inf, NaNs.
const SPECIAL_D: [u16; 12] = [0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x0400, 0x7bff, 0xfbff, 0x7c00, 0xfc00, 0x7e00, 0x7d01];

/// A random finite, moderate f16 (|x| in about [2^-14, 2^2]).
fn rand_half(r: &mut Rng) -> u16 {
    let e = 1 + r.next_u32() % 17;
    ((r.next_u32() & 1) << 15) as u16 | (e << 10) as u16 | (r.next_u32() & 0x3ff) as u16
}

fn rand_bytes(r: &mut Rng, n: usize) -> Vec<u8> {
    (0..n).map(|_| r.next_u32() as u8).collect()
}

/// `blocks` raw blocks; `adv` mixes in adversarial scales and quant/scale extremes.
fn blocks(fmt: GgufFormat, r: &mut Rng, blocks: usize, adv: bool) -> Vec<u8> {
    let mut raw = vec![];
    for b in 0..blocks {
        let pick = |r: &mut Rng| if adv && r.next_u32().is_multiple_of(3) { SPECIAL_D[(r.next_u32() as usize) % SPECIAL_D.len()] } else { rand_half(r) };
        match fmt {
            GgufFormat::Q8_0 => {
                raw.extend(pick(r).to_le_bytes());
                let mut q = rand_bytes(r, 32);
                if adv {
                    match b % 4 {
                        0 => q.iter_mut().for_each(|v| *v = 0x80), // -128
                        1 => q.iter_mut().for_each(|v| *v = 0x7f), // 127
                        2 => q[..4].copy_from_slice(&[0x80, 0x7f, 0x00, 0xff]),
                        _ => {}
                    }
                }
                raw.extend(q);
            }
            GgufFormat::Q4K => {
                raw.extend(pick(r).to_le_bytes());
                raw.extend(pick(r).to_le_bytes());
                let mut s = rand_bytes(r, 12);
                let mut q = rand_bytes(r, 128);
                if adv {
                    match b % 5 {
                        0 => s.iter_mut().for_each(|v| *v = 0xff), // every sc = m = 63
                        1 => s.iter_mut().for_each(|v| *v = 0x00), // every sc = m = 0
                        2 => q.iter_mut().for_each(|v| *v = 0xff), // q = 15
                        3 => q.iter_mut().for_each(|v| *v = 0x00), // q = 0
                        _ => {}
                    }
                }
                raw.extend(s);
                raw.extend(q);
            }
            GgufFormat::Q6K => {
                let (mut ql, mut qh, mut sc) = (rand_bytes(r, 128), rand_bytes(r, 64), rand_bytes(r, 16));
                if adv {
                    match b % 6 {
                        0 => sc.iter_mut().for_each(|v| *v = 0x80), // every scale -128
                        1 => sc.iter_mut().for_each(|v| *v = 0x7f), // every scale 127
                        2 => (ql.fill(0xff), qh.fill(0xff)).1,      // q = 63
                        3 => (ql.fill(0x00), qh.fill(0x00)).1,      // q = 0
                        4 => {
                            // q = 63 / 0 alternating by element, scales -128 / 127 / 0 / -1
                            ql.fill(0x0f);
                            qh.fill(0x33);
                            sc.iter_mut().enumerate().for_each(|(i, v)| *v = [0x80, 0x7f, 0x00, 0xff][i % 4]);
                        }
                        _ => {}
                    }
                }
                raw.extend(ql);
                raw.extend(qh);
                raw.extend(sc);
                raw.extend(pick(r).to_le_bytes());
            }
        }
    }
    raw
}

fn formats() -> [(GgufFormat, &'static [usize]); 3] {
    // K: one block, a partial last 64-chunk (Q8_0: 96, 224), several 64-chunks
    [(GgufFormat::Q8_0, &[32, 96, 224, 1024]), (GgufFormat::Q4K, &[256, 768]), (GgufFormat::Q6K, &[256, 768])]
}

// ---- tests ---------------------------------------------------------------------------------

#[test]
fn known_blocks_on_both_streams() {
    // Q8_0: d = -2 (0xc000), q = -128..127 stepping
    let mut raw = vec![0x00, 0xc0];
    raw.extend((0..32).map(|i| (i as i8).wrapping_mul(9).wrapping_add(i8::MIN) as u8));
    let w = GgufWeight::from_blocks(&raw, GgufFormat::Q8_0, &[1, 32], Device::Gpu).unwrap();
    let got = on_both(|d| w.on(d).dequantize(Dtype::F32));
    let want: Vec<u32> = (0..32).map(|i| (-2.0 * (i as i8).wrapping_mul(9).wrapping_add(i8::MIN) as f32).to_bits()).collect();
    assert_eq!(got, want);

    // Q4_K: d = 0.5, dmin = 1/1024 + 1/2^24 (inexact difference); sc = 63, m = 63 everywhere;
    // q = 15 in low nibbles and 1 in high nibbles
    let mut raw = vec![0x00, 0x38, 0x01, 0x14];
    raw.extend([0xff; 12]);
    raw.extend([0x1f; 128]);
    let w = GgufWeight::from_blocks(&raw, GgufFormat::Q4K, &[256], Device::Gpu).unwrap();
    assert_eq!(w.shape(), &[256]);
    let got = on_both(|d| w.on(d).dequantize(Dtype::F32));
    let dmin = (1.0f64 + 1.0 / 1024.0) * 2f64.powi(-10);
    for (e, g) in got.iter().enumerate() {
        let q = if (e % 64) < 32 { 15.0 } else { 1.0 };
        let want = (0.5 * 63.0 * q - dmin * 63.0) as f32; // exact f64, one rounding
        assert_eq!(f32::from_bits(*g), want, "e {e}");
    }
    assert_ne!(f32::from_bits(got[0]) as f64, 0.5 * 63.0 * 15.0 - dmin * 63.0, "the subtract does round here");

    // Q6_K: d = 1 + 2^-10 (11 significant bits), scales alternate -128 / 127, q = 63 in the
    // first 128-half and 0 in the second: d*sc*(q-32) needs up to 23 bits, exact in f32
    let mut raw = vec![0xffu8; 64]; // ql[0..64]: low and high nibbles 15
    raw.extend([0x00; 64]); // ql[64..128]
    raw.extend([0xff; 32]); // qh[0..32]: every 2-bit pair 3
    raw.extend([0x00; 32]); // qh[32..64]
    raw.extend((0..16).map(|i| if i % 2 == 0 { 0x80u8 } else { 0x7f }));
    raw.extend([0x01, 0x3c]);
    let w = GgufWeight::from_blocks(&raw, GgufFormat::Q6K, &[1, 256], Device::Gpu).unwrap();
    for dt in DTYPES {
        let got = on_both(|d| w.on(d).dequantize(dt));
        for (e, g) in got.iter().enumerate() {
            let sc = if (e / 16) % 2 == 0 { -128.0 } else { 127.0 };
            let q = if e < 128 { 31.0 } else { -32.0 };
            let want = (1.0 + 1.0 / 1024.0) * sc * q; // exact in f64 and in f32
            assert_eq!(want as f32 as f64, want, "exact in f32");
            assert_eq!(*g, dt.store(want as f32), "{dt:?} e {e}");
        }
    }
}

#[test]
fn dequantize_matches_independent_decoder() {
    let mut r = Rng::new(9001);
    for (fmt, ks) in formats() {
        for &k in ks {
            for adv in [false, true] {
                let n = 7;
                let raw = blocks(fmt, &mut r, n * k / fmt.block_elems(), adv);
                let w = GgufWeight::from_blocks(&raw, fmt, &[n, k], Device::Gpu).unwrap();
                for dt in DTYPES {
                    let got = on_both(|d| w.on(d).dequantize(dt));
                    assert_eq!(got, decode(fmt, &raw, k, dt), "{fmt:?} k={k} adv={adv} {dt:?}");
                }
            }
        }
    }
}

#[test]
fn gguf_matmul_equals_unfused_on_both_streams() {
    let mut r = Rng::new(9002);
    for (fmt, ks) in formats() {
        for &k in ks {
            // n not a multiple of 32; m <= 4 is the matvec, m > 4 the tiled kernel
            for &(m, n) in &[(1usize, 70usize), (3, 33), (4, 1), (5, 40), (33, 65)] {
                for adv in [false, true] {
                    let raw = blocks(fmt, &mut r, n * k / fmt.block_elems(), adv);
                    let w = GgufWeight::from_blocks(&raw, fmt, &[n, k], Device::Gpu).unwrap();
                    let x: Vec<f32> = (0..m * k).map(|_| r.uniform(-2.0, 2.0)).collect();
                    for dt in DTYPES {
                        let tag = format!("{fmt:?} m={m} k={k} n={n} adv={adv} {dt:?}");
                        let xa = |d| Array::from_slice(&x, &[m, k], d).unwrap().astype(dt);
                        let fused = on_both(|d| xa(d).gguf_matmul(&w.on(d)));
                        let unfused = on_both(|d| xa(d).matmul(&w.on(d).dequantize(dt).t()));
                        assert_eq!(fused, unfused, "{tag}");
                    }
                }
            }
        }
    }
}

#[test]
fn gguf_matmul_batched_and_strided_inputs() {
    let mut r = Rng::new(9003);
    for (fmt, k) in [(GgufFormat::Q8_0, 96usize), (GgufFormat::Q4K, 256), (GgufFormat::Q6K, 256)] {
        let n = 37;
        let raw = blocks(fmt, &mut r, n * k / fmt.block_elems(), false);
        let w = GgufWeight::from_blocks(&raw, fmt, &[n, k], Device::Gpu).unwrap();
        for shape in [vec![1usize, 2, k], vec![2, 3, k], vec![2, 1, 2, k]] {
            let x: Vec<f32> = (0..shape.iter().product()).map(|_| r.uniform(-1.0, 1.0)).collect();
            let fused = on_both(|d| Array::from_slice(&x, &shape, d).unwrap().gguf_matmul(&w.on(d)));
            let unfused = on_both(|d| Array::from_slice(&x, &shape, d).unwrap().matmul(&w.on(d).dequantize(Dtype::F32).t()));
            assert_eq!(fused, unfused, "{fmt:?} {shape:?}");
        }
        // x as a transposed view (column stride != 1), decode and prefill row counts
        for m in [2usize, 9] {
            let x: Vec<f32> = (0..m * k).map(|_| r.uniform(-1.0, 1.0)).collect();
            let fused = on_both(|d| Array::from_slice(&x, &[k, m], d).unwrap().t().gguf_matmul(&w.on(d)));
            let unfused = on_both(|d| Array::from_slice(&x, &[k, m], d).unwrap().t().matmul(&w.on(d).dequantize(Dtype::F32).t()));
            assert_eq!(fused, unfused, "{fmt:?} transposed m={m}");
        }
    }
}

fn sum_all(x: &Array) -> Result<Array> {
    let axes: Vec<isize> = (0..x.ndim() as isize).collect();
    x.try_sum_axes(&axes, false)
}

#[test]
fn gradient_wrt_x_matches_dense_twin() {
    let mut r = Rng::new(9004);
    for (fmt, k) in [(GgufFormat::Q8_0, 64usize), (GgufFormat::Q4K, 256), (GgufFormat::Q6K, 256)] {
        let n = 24;
        let raw = blocks(fmt, &mut r, n * k / fmt.block_elems(), false);
        for m in [1usize, 6] {
            let x: Vec<f32> = (0..m * k).map(|_| r.uniform(-0.1, 0.1)).collect();
            let mut per_dev = vec![];
            for d in [Device::Gpu, Device::Cpu] {
                let w = GgufWeight::from_blocks(&raw, fmt, &[n, k], d).unwrap();
                let xa = Array::from_slice(&x, &[m, k], d).unwrap();
                let gq = grad(|p| sum_all(&p[0].try_gguf_matmul(&w)?.exp()), std::slice::from_ref(&xa)).unwrap();
                let wd = w.dequantize(Dtype::F32);
                let gd = grad(|p| sum_all(&p[0].try_matmul(&wd.t())?.exp()), &[xa]).unwrap();
                let (a, b) = (gq[0].to_bits().unwrap(), gd[0].to_bits().unwrap());
                assert_eq!(a, b, "{fmt:?} m={m} {d:?}: gguf gradient == dense-twin gradient");
                per_dev.push(a);
            }
            assert_eq!(per_dev[0], per_dev[1], "{fmt:?} m={m}: GPU and CPU gradients differ");
        }
    }
}

#[test]
fn rejects_bad_input() {
    let raw = vec![0u8; 34 * 2];
    assert!(GgufWeight::from_blocks(&raw, GgufFormat::Q8_0, &[2, 32], Device::Gpu).is_ok());
    assert!(GgufWeight::from_blocks(&raw, GgufFormat::Q8_0, &[1, 64], Device::Gpu).is_ok());
    assert!(GgufWeight::from_blocks(&raw[..67], GgufFormat::Q8_0, &[2, 32], Device::Gpu).is_err(), "short");
    assert!(GgufWeight::from_blocks(&raw, GgufFormat::Q8_0, &[4, 16], Device::Gpu).is_err(), "K not a block multiple");
    assert!(GgufWeight::from_blocks(&raw, GgufFormat::Q8_0, &[], Device::Gpu).is_err(), "no shape");
    assert!(GgufWeight::from_blocks(&raw, GgufFormat::Q4K, &[1, 256], Device::Gpu).is_err(), "wrong format length");
    assert!(GgufWeight::from_blocks(&[0u8; 210], GgufFormat::Q6K, &[1, 256], Device::Gpu).is_ok());
    assert!(GgufWeight::from_blocks(&[0u8; 210], GgufFormat::Q6K, &[2, 128], Device::Gpu).is_err(), "Q6_K K not a 256 multiple");
    assert!(GgufWeight::from_blocks(&[0u8; 209], GgufFormat::Q6K, &[1, 256], Device::Gpu).is_err(), "Q6_K short");
    let w = GgufWeight::from_blocks(&raw, GgufFormat::Q8_0, &[2, 32], Device::Gpu).unwrap();
    assert!(w.try_dequantize(Dtype::U32).is_err());
    let x = Array::from_slice(&[0.0; 64], &[2, 32], Device::Gpu).unwrap();
    assert!(x.try_gguf_matmul(&w).is_ok());
    assert!(Array::from_slice(&[0.0; 64], &[1, 64], Device::Gpu).unwrap().try_gguf_matmul(&w).is_err(), "K mismatch");
    assert!(x.on(Device::Cpu).try_gguf_matmul(&w).is_err(), "device mismatch");
    let w3 = GgufWeight::from_blocks(&raw, GgufFormat::Q8_0, &[1, 2, 32], Device::Gpu).unwrap();
    assert_eq!(w3.dequantize(Dtype::F32).shape(), &[1, 2, 32]);
    assert!(x.try_gguf_matmul(&w3).is_err(), "matmul needs a 2-D weight");
}

// ---- real GGUF files (ignored; paths from env vars) -----------------------------------------
//
// RUSTMLX_GGUF       a GGUF file with Q8_0 tensors (e.g. Qwen3-Embedding-0.6B-Q8_0.gguf)
// RUSTMLX_GGUF_Q4K   a GGUF file with Q4_K tensors (e.g. `llama-quantize --allow-requantize
//                    <q8_0 file> <out> Q4_K_M`)
//                    Q4_K_M files also hold the Q6_K tensors (token_embd, attn_v, some ffn_down)
// RUSTMLX_GGUF_F32 / RUSTMLX_GGUF_Q4K_F32 (optional): the same files converted to F32 by
//                    `llama-quantize --allow-requantize <file> <out> F32`, i.e. dequantised by
//                    llama.cpp's own `dequantize_row_*`; then the agreement is measured.
//
// cargo test --release -p rustmlx --test gguf_quant -- --ignored --nocapture

/// Minimal test-only GGUF reader: tensor name -> (ggml type, ne, absolute data offset).
/// Parses just the header (GGUF v2/v3); not a loader.
mod mini_gguf {
    use std::collections::HashMap;
    use std::io::{Read, Seek, SeekFrom};

    pub struct Info {
        pub ty: u32,
        pub ne: Vec<u64>,
        pub offset: u64,
    }

    struct R<F: Read>(F, u64);
    impl<F: Read> R<F> {
        fn bytes(&mut self, n: usize) -> Vec<u8> {
            let mut b = vec![0u8; n];
            self.0.read_exact(&mut b).unwrap();
            self.1 += n as u64;
            b
        }
        fn u32(&mut self) -> u32 {
            u32::from_le_bytes(self.bytes(4).try_into().unwrap())
        }
        fn u64(&mut self) -> u64 {
            u64::from_le_bytes(self.bytes(8).try_into().unwrap())
        }
        fn string(&mut self) -> String {
            let n = self.u64() as usize;
            String::from_utf8(self.bytes(n)).unwrap()
        }
        /// Skip one value of `ty`, returning it if it is a u32 (for general.alignment).
        fn value(&mut self, ty: u32) -> Option<u32> {
            match ty {
                0 | 1 | 7 => drop(self.bytes(1)),
                2 | 3 => drop(self.bytes(2)),
                4 | 5 => return Some(self.u32()),
                6 => drop(self.bytes(4)),
                10..=12 => drop(self.bytes(8)),
                8 => drop(self.string()),
                9 => {
                    let (et, n) = (self.u32(), self.u64());
                    for _ in 0..n {
                        self.value(et);
                    }
                }
                t => panic!("GGUF value type {t}"),
            }
            None
        }
    }

    pub fn read(path: &str) -> HashMap<String, Info> {
        let f = std::io::BufReader::new(std::fs::File::open(path).unwrap());
        let mut r = R(f, 0);
        assert_eq!(r.bytes(4), b"GGUF");
        let version = r.u32();
        assert!(version >= 2, "GGUF v{version}");
        let (nt, nkv) = (r.u64(), r.u64());
        let mut align = 32u64;
        for _ in 0..nkv {
            let key = r.string();
            let ty = r.u32();
            let v = r.value(ty);
            if key == "general.alignment" {
                align = v.unwrap() as u64;
            }
        }
        let mut infos = vec![];
        for _ in 0..nt {
            let name = r.string();
            let nd = r.u32();
            let ne: Vec<u64> = (0..nd).map(|_| r.u64()).collect();
            let (ty, off) = (r.u32(), r.u64());
            infos.push((name, Info { ty, ne, offset: off }));
        }
        let data = r.1.div_ceil(align) * align;
        infos.into_iter().map(|(n, mut i)| (n, { i.offset += data; i })).collect()
    }

    pub fn tensor_bytes(path: &str, off: u64, len: usize) -> Vec<u8> {
        let mut f = std::fs::File::open(path).unwrap();
        f.seek(SeekFrom::Start(off)).unwrap();
        let mut b = vec![0u8; len];
        f.read_exact(&mut b).unwrap();
        b
    }
}

fn real(fmt: GgufFormat, var: &str, f32_var: &str) {
    let Ok(path) = std::env::var(var) else {
        eprintln!("{var} not set: skipped");
        return;
    };
    let reference = std::env::var(f32_var).ok().map(|p| (mini_gguf::read(&p), p));
    let infos = mini_gguf::read(&path);
    let mut names: Vec<&String> = infos.iter().filter(|(_, i)| i.ty == fmt.ggml_type() && i.ne.len() == 2).map(|(n, _)| n).collect();
    names.sort();
    // two whole layers plus one more tensor of each other kind keep the CPU stream quick; for
    // Q6_K (which has few block tensors) also the embedding
    let names: Vec<&String> = names
        .into_iter()
        .filter(|n| n.starts_with("blk.0.") || n.starts_with("blk.27.") || n.starts_with("output") || (fmt == GgufFormat::Q6K && n.starts_with("token_embd")))
        .collect();
    assert!(!names.is_empty(), "no {fmt:?} tensors in {path}");
    let mut r = Rng::new(77);
    let (mut checked, mut weights, mut llama_diff) = (0, 0usize, 0usize);
    for name in names {
        let i = &infos[name];
        let (k, n) = (i.ne[0] as usize, i.ne[1] as usize);
        let len = n * k / fmt.block_elems() * fmt.block_bytes();
        let raw = mini_gguf::tensor_bytes(&path, i.offset, len);
        let w = GgufWeight::from_blocks(&raw, fmt, &[n, k], Device::Gpu).unwrap();
        let deq = on_both(|d| w.on(d).dequantize(Dtype::F32));
        assert!(deq.iter().all(|&b| f32::from_bits(b).is_finite()), "{name}: non-finite weight");
        assert_eq!(deq, decode(fmt, &raw, k, Dtype::F32), "{name}: independent decoder");
        if let Some((ref_infos, ref_path)) = &reference {
            let ri = &ref_infos[name];
            assert_eq!(ri.ty, 0, "{name}: reference file tensor is not F32");
            let b = mini_gguf::tensor_bytes(ref_path, ri.offset, n * k * 4);
            let lc: Vec<u32> = b.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            llama_diff += lc.iter().zip(&deq).filter(|(a, b)| a != b).count();
        }
        // decode matvec and a tiled prefill == the dequantised dense matmul, bit for bit
        for m in [1usize, 4, 8] {
            let x: Vec<f32> = (0..m * k).map(|_| r.uniform(-1.0, 1.0)).collect();
            for dt in [Dtype::F32, Dtype::BF16] {
                let fused = on_both(|d| Array::from_slice(&x, &[m, k], d).unwrap().astype(dt).gguf_matmul(&w.on(d)));
                let dense = Array::from_slice(&x, &[m, k], Device::Gpu).unwrap().astype(dt).matmul(&w.dequantize(dt).t()).to_bits().unwrap();
                assert_eq!(fused, dense, "{name} m={m} {dt:?}");
            }
        }
        checked += 1;
        weights += n * k;
    }
    eprintln!("{fmt:?}: {checked} tensors, {weights} weights: finite, == independent decoder, matvec/matmul == dense (GPU == CPU)");
    if reference.is_some() {
        eprintln!("{fmt:?}: llama.cpp dequantize_row_* (F32 copy) differs in {llama_diff} of {weights} weights");
        assert_eq!(llama_diff, 0, "f32 dequant is expected to agree with llama.cpp bit for bit");
    }
}

#[test]
#[ignore = "needs RUSTMLX_GGUF (a Q8_0 GGUF file)"]
fn real_q8_0_tensors() {
    real(GgufFormat::Q8_0, "RUSTMLX_GGUF", "RUSTMLX_GGUF_F32");
}

#[test]
#[ignore = "needs RUSTMLX_GGUF_Q4K (a GGUF file with Q4_K tensors)"]
fn real_q4_k_tensors() {
    real(GgufFormat::Q4K, "RUSTMLX_GGUF_Q4K", "RUSTMLX_GGUF_Q4K_F32");
}

#[test]
#[ignore = "needs RUSTMLX_GGUF_Q4K (a Q4_K_M GGUF file, which holds Q6_K tensors)"]
fn real_q6_k_tensors() {
    real(GgufFormat::Q6K, "RUSTMLX_GGUF_Q4K", "RUSTMLX_GGUF_Q4K_F32");
}
