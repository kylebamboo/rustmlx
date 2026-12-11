#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! GGUF block quantisation (every `GgufFormat`). The pinned dequantisation (docs/FP_CONTRACT.md,
//! "GGUF quantisation") on both streams equals an independent decoder of the raw bytes
//! written here (f64 arithmetic, no `reference` code), on random and adversarial blocks;
//! `gguf_matmul` (decode matvec and tiled prefill) equals the contract's unfused graph (f32
//! weights, 256-element K segments folded in order) and a host oracle over the decoder's f32
//! weights; the x-gradient matches the dense twin. Real tensors: ignored tests, see `real_*`.

#[path = "support/qmm.rs"]
mod qmm;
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

/// llama.cpp `kvalues_iq4nl`, copied here from ggml-common.h.
const KV: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

/// 6-bit (scale, min) of sub-block j from Q4_K/Q5_K's 12 scale bytes, written out from the
/// bit layout (arithmetic, not llama.cpp's masks).
fn sm4(s: &[u8], j: usize) -> (f64, f64) {
    let (sc, m) = if j < 4 { (s[j] % 64, s[j + 4] % 64) } else { (s[j + 4] % 16 + (s[j - 4] / 64) * 16, s[j + 4] / 16 + (s[j] / 64) * 16) };
    (sc as f64, m as f64)
}

/// Every weight of `raw` (n rows of k) as dtype bits. All products are exact in f64 and every
/// sum or difference needs < 53 bits, so `as f32` is the only rounding before the dtype store.
/// Q6_K and the later formats follow llama.cpp's `dequantize_row_*` loops literally.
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
                for e in 0..256 {
                    let (c, l, high) = (e / 64, e % 32, (e % 64) >= 32);
                    let byte = qs[32 * c + l];
                    let q = if high { byte / 16 } else { byte % 16 } as f64;
                    let (sc, m) = sm4(s, e / 32);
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
        // The rest follow llama.cpp's `dequantize_row_*` loops literally (312cf03), in f64.
        GgufFormat::Q5K => {
            for b in raw.chunks(176) {
                let d = half(u16::from_le_bytes([b[0], b[1]]));
                let min = half(u16::from_le_bytes([b[2], b[3]]));
                let scales = &b[4..16];
                let qh = &b[16..48];
                let mut ql = &b[48..176];
                let mut is = 0;
                let (mut u1, mut u2) = (1u8, 2u8);
                for _j in (0..256).step_by(64) {
                    let (sc, m) = sm4(scales, is);
                    let (d1, m1) = (d * sc, min * m);
                    let (sc, m) = sm4(scales, is + 1);
                    let (d2, m2) = (d * sc, min * m);
                    for l in 0..32 {
                        out.push(d1 * ((ql[l] & 0xF) as f64 + if qh[l] & u1 != 0 { 16.0 } else { 0.0 }) - m1);
                    }
                    for l in 0..32 {
                        out.push(d2 * ((ql[l] >> 4) as f64 + if qh[l] & u2 != 0 { 16.0 } else { 0.0 }) - m2);
                    }
                    ql = &ql[32..];
                    is += 2;
                    u1 = u1.wrapping_shl(2);
                    u2 = u2.wrapping_shl(2);
                }
            }
        }
        GgufFormat::Q3K => {
            for b in raw.chunks(110) {
                let (hm, mut q) = (&b[0..32], &b[32..96]);
                let d_all = half(u16::from_le_bytes([b[108], b[109]]));
                let (kmask1, kmask2) = (0x03030303u32, 0x0f0f0f0fu32);
                let w = |i: usize| u32::from_le_bytes(b[96 + 4 * i..100 + 4 * i].try_into().unwrap());
                let mut aux = [w(0), w(1), w(2), 0];
                let tmp = aux[2];
                aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
                aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
                aux[0] = (aux[0] & kmask2) | ((tmp & kmask1) << 4);
                aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
                let scales: Vec<i8> = aux.iter().flat_map(|a| a.to_le_bytes()).map(|x| x as i8).collect();
                let mut m = 1u8;
                let mut is = 0;
                for _n in 0..2 {
                    let mut shift = 0;
                    for _j in 0..4 {
                        let dl = d_all * (scales[is] as i32 - 32) as f64;
                        is += 1;
                        for l in 0..16 {
                            out.push(dl * (((q[l] >> shift) & 3) as i32 - if hm[l] & m != 0 { 0 } else { 4 }) as f64);
                        }
                        let dl = d_all * (scales[is] as i32 - 32) as f64;
                        is += 1;
                        for l in 0..16 {
                            out.push(dl * (((q[l + 16] >> shift) & 3) as i32 - if hm[l + 16] & m != 0 { 0 } else { 4 }) as f64);
                        }
                        shift += 2;
                        m = m.wrapping_shl(1);
                    }
                    q = &q[32..];
                }
            }
        }
        GgufFormat::Q2K => {
            for b in raw.chunks(84) {
                let (sc, mut q) = (&b[0..16], &b[16..80]);
                let d = half(u16::from_le_bytes([b[80], b[81]]));
                let min = half(u16::from_le_bytes([b[82], b[83]]));
                let mut is = 0;
                for _n in 0..2 {
                    let mut shift = 0;
                    for _j in 0..4 {
                        for half16 in 0..2 {
                            let s = sc[is];
                            is += 1;
                            let (dl, ml) = (d * (s & 0xF) as f64, min * (s >> 4) as f64);
                            for l in 0..16 {
                                out.push(dl * ((q[l + 16 * half16] >> shift) & 3) as f64 - ml);
                            }
                        }
                        shift += 2;
                    }
                    q = &q[32..];
                }
            }
        }
        GgufFormat::Q4_0 | GgufFormat::Q4_1 | GgufFormat::Q5_0 | GgufFormat::Q5_1 | GgufFormat::IQ4NL => {
            for b in raw.chunks(fmt.block_bytes()) {
                let d = half(u16::from_le_bytes([b[0], b[1]]));
                let mut y = [0f64; 32];
                match fmt {
                    GgufFormat::Q4_0 | GgufFormat::IQ4NL => {
                        let qs = &b[2..18];
                        for j in 0..16 {
                            if fmt == GgufFormat::IQ4NL {
                                y[j] = d * KV[(qs[j] & 0xf) as usize] as f64;
                                y[j + 16] = d * KV[(qs[j] >> 4) as usize] as f64;
                            } else {
                                let (x0, x1) = ((qs[j] & 0x0F) as i32 - 8, (qs[j] >> 4) as i32 - 8);
                                y[j] = x0 as f64 * d;
                                y[j + 16] = x1 as f64 * d;
                            }
                        }
                    }
                    GgufFormat::Q4_1 => {
                        let m = half(u16::from_le_bytes([b[2], b[3]]));
                        let qs = &b[4..20];
                        for j in 0..16 {
                            y[j] = (qs[j] & 0x0F) as f64 * d + m;
                            y[j + 16] = (qs[j] >> 4) as f64 * d + m;
                        }
                    }
                    _ => {
                        let one = fmt == GgufFormat::Q5_1;
                        let m = if one { half(u16::from_le_bytes([b[2], b[3]])) } else { 0.0 };
                        let o = if one { 4 } else { 2 };
                        let qh = u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
                        let qs = &b[o + 4..o + 20];
                        for j in 0..16 {
                            let xh_0 = (((qh >> j) << 4) & 0x10) as u8;
                            let xh_1 = ((qh >> (j + 12)) & 0x10) as u8;
                            let (x0, x1) = (((qs[j] & 0x0F) | xh_0) as i32, ((qs[j] >> 4) | xh_1) as i32);
                            if one {
                                y[j] = x0 as f64 * d + m;
                                y[j + 16] = x1 as f64 * d + m;
                            } else {
                                y[j] = (x0 - 16) as f64 * d;
                                y[j + 16] = (x1 - 16) as f64 * d;
                            }
                        }
                    }
                }
                out.extend(y);
            }
        }
        GgufFormat::IQ4XS => {
            for b in raw.chunks(136) {
                let d = half(u16::from_le_bytes([b[0], b[1]]));
                let scales_h = u16::from_le_bytes([b[2], b[3]]) as i32;
                let scales_l = &b[4..8];
                let mut qs = &b[8..136];
                for ib in 0..8 {
                    let ls = ((scales_l[ib / 2] as i32 >> (4 * (ib % 2))) & 0xf) | (((scales_h >> (2 * ib)) & 3) << 4);
                    let dl = d * (ls - 32) as f64;
                    let mut y = [0f64; 32];
                    for j in 0..16 {
                        y[j] = dl * KV[(qs[j] & 0xf) as usize] as f64;
                        y[j + 16] = dl * KV[(qs[j] >> 4) as usize] as f64;
                    }
                    out.extend(y);
                    qs = &qs[16..];
                }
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
            _ => {
                // random bytes; adversarial: every quant/scale/high-bit byte 0xff, 0x00, mixed
                // {0x00, 0xff, 0x0f, 0xf0, random}, then the f16 fields set by `pick`
                let mut blk = rand_bytes(r, fmt.block_bytes());
                if adv {
                    match b % 4 {
                        0 => blk.fill(0xff),
                        1 => blk.fill(0x00),
                        2 => blk.iter_mut().for_each(|v| *v = [0x00, 0xff, 0x0f, 0xf0, *v][(r.next_u32() % 5) as usize]),
                        _ => {}
                    }
                }
                for &o in f16_fields(fmt) {
                    blk[o..o + 2].copy_from_slice(&pick(r).to_le_bytes());
                }
                raw.extend(blk);
            }
        }
    }
    raw
}

/// Byte offsets of the f16 fields (d, dmin, m) of the formats generated generically.
fn f16_fields(fmt: GgufFormat) -> &'static [usize] {
    match fmt {
        GgufFormat::Q5K | GgufFormat::Q4_1 | GgufFormat::Q5_1 => &[0, 2],
        GgufFormat::Q2K => &[80, 82],
        GgufFormat::Q3K => &[108],
        _ => &[0],
    }
}

fn formats() -> Vec<(GgufFormat, &'static [usize])> {
    // K: one block, below one 256-segment (32-blocks: 96, 224), several segments (1024, 768), and
    // a short last segment (800 = 3 x 256 + 32)
    GgufFormat::ALL.into_iter().map(|f| (f, if f.block_elems() == 32 { &[32, 96, 224, 800, 1024][..] } else { &[256, 768][..] })).collect()
}

/// The decoder's f32 weights of `raw` as an [n, k] array on `d` (the values in the chains).
fn w32(fmt: GgufFormat, raw: &[u8], n: usize, k: usize, d: Device) -> Array {
    let v: Vec<f32> = decode(fmt, raw, k, Dtype::F32).into_iter().map(f32::from_bits).collect();
    Array::from_slice(&v, &[n, k], d).unwrap()
}

/// fused == the unfused graph == the host oracle (both over the decoder's f32 weights).
fn check_def(fused: &[u32], x: &Array, fmt: GgufFormat, raw: &[u8], n: usize, dt: Dtype, tag: &str) {
    let k = *x.shape().last().unwrap();
    let unfused = on_both(|d| qmm::unfused(&x.on(d), &w32(fmt, raw, n, k, d), dt));
    assert_eq!(fused, unfused, "fused vs unfused {tag}");
    let wv: Vec<f32> = decode(fmt, raw, k, Dtype::F32).into_iter().map(f32::from_bits).collect();
    assert_eq!(fused, qmm::oracle(&x.astype(Dtype::F32).to_vec().unwrap(), &wv, k, dt), "fused vs oracle {tag}");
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

/// Dequantise one hand-built block on both streams in every dtype and compare each weight
/// with `want(e)`, an exact hand-worked value (or one f64 expression rounded once to f32).
fn check_block(fmt: GgufFormat, raw: &[u8], want: impl Fn(usize) -> f64) {
    let w = GgufWeight::from_blocks(raw, fmt, &[1, fmt.block_elems()], Device::Gpu).unwrap();
    for dt in DTYPES {
        let got = on_both(|d| w.on(d).dequantize(dt));
        for (e, g) in got.iter().enumerate() {
            assert_eq!(*g, dt.store(want(e) as f32), "{fmt:?} {dt:?} e {e}");
        }
    }
}

#[test]
fn known_blocks_of_the_other_formats() {
    // Q5_K: d = 1, dmin = 0.5; every sub-block sc = 2, m = 3; qh[l] = 0x55 for even l (high
    // bit set in even sub-blocks), 0 for odd l; qs bytes 0x73 (low nibble 3, high 7)
    let mut raw = vec![0x00, 0x3c, 0x00, 0x38, 2, 2, 2, 2, 3, 3, 3, 3, 0x32, 0x32, 0x32, 0x32];
    raw.extend((0..32).map(|l| if l % 2 == 0 { 0x55u8 } else { 0 }));
    raw.extend([0x73; 128]);
    let q5k = |e: usize| {
        let nib = if e % 64 < 32 { 3 } else { 7 };
        let hb = (e % 32).is_multiple_of(2) && (e / 32).is_multiple_of(2);
        2.0 * (nib + if hb { 16 } else { 0 }) as f64 - 1.5
    };
    assert_eq!((q5k(0), q5k(1), q5k(33), q5k(64)), (36.5, 4.5, 12.5, 36.5));
    check_block(GgufFormat::Q5K, &raw, q5k);

    // Q3_K: d = 0.5; the 16 6-bit scales s below; hmask[l] = 0xf0 (high bit set for e >= 128);
    // qs bytes 0xe4 (2-bit value t for t = 0..3): q = (e % 128) / 32 - (e < 128 ? 4 : 0)
    let s: [u8; 16] = [0, 63, 32, 31, 1, 62, 16, 48, 5, 10, 20, 40, 7, 14, 28, 56];
    let mut sc = [0u8; 12];
    for (i, &v) in s.iter().enumerate() {
        sc[i % 8] |= (v & 0xf) << (4 * (i / 8));
        sc[8 + i % 4] |= (v >> 4) << (2 * (i / 4));
    }
    let mut raw = vec![0xf0u8; 32];
    raw.extend([0xe4; 64]);
    raw.extend(sc);
    raw.extend([0x00, 0x38]);
    let q3k = |e: usize| 0.5 * (s[e / 16] as f64 - 32.0) * (((e % 128) / 32) as f64 - if e < 128 { 4.0 } else { 0.0 });
    // e = 0: 0.5 * -32 * -4; e = 16: 0.5 * 31 * -4; e = 200: 0.5 * (7 - 32) * 2
    assert_eq!((q3k(0), q3k(16), q3k(200)), (64.0, -62.0, -25.0));
    check_block(GgufFormat::Q3K, &raw, q3k);

    // Q2_K: d = 0.25, dmin = 2; scales[i] = i | (15 - i) << 4; qs bytes 0xe4 (q = (e % 128) / 32)
    let mut raw: Vec<u8> = (0..16u8).map(|i| i | ((15 - i) << 4)).collect();
    raw.extend([0xe4; 64]);
    raw.extend([0x00, 0x34, 0x00, 0x40]);
    let q2k = |e: usize| 0.25 * (e / 16) as f64 * ((e % 128) / 32) as f64 - 2.0 * (15 - e / 16) as f64;
    assert_eq!((q2k(0), q2k(250)), (-30.0, 11.25));
    check_block(GgufFormat::Q2K, &raw, q2k);

    // Q4_0: d = -0.5; qs[j] = j | (15 - j) << 4: element j < 16 has q = j, element 16 + j q = 15 - j
    let mut raw = vec![0x00, 0xb8];
    raw.extend((0..16u8).map(|j| j | ((15 - j) << 4)));
    let nib = |e: usize| if e < 16 { e } else { 31 - e } as f64;
    let q40 = |e: usize| (nib(e) - 8.0) * -0.5;
    assert_eq!((q40(0), q40(16), q40(31)), (4.0, -3.5, 4.0));
    check_block(GgufFormat::Q4_0, &raw, q40);

    // IQ4_NL: d = 0.5, same nibbles: w = 0.5 * kvalues[q]
    raw[1] = 0x38;
    let iq4nl = |e: usize| 0.5 * KV[nib(e) as usize] as f64;
    assert_eq!((iq4nl(0), iq4nl(15), iq4nl(16)), (-63.5, 56.5, 56.5));
    check_block(GgufFormat::IQ4NL, &raw, iq4nl);

    // Q4_1: d = 2^-24 (subnormal), m = 1 + 2^-10: q*d + m needs 25 bits, so the add rounds
    let mut raw = vec![0x01, 0x00, 0x01, 0x3c];
    raw.extend((0..16u8).map(|j| j | ((15 - j) << 4)));
    let q41 = |e: usize| nib(e) * 2f64.powi(-24) + (1.0 + 2f64.powi(-10));
    assert_ne!(q41(1) as f32 as f64, q41(1), "the add rounds for odd q");
    check_block(GgufFormat::Q4_1, &raw, q41);

    // Q5_0: d = 1; qh = 0xaaaaaaaa (fifth bit on odd elements); qs[j] = j | j << 4
    let mut raw = vec![0x00, 0x3c, 0xaa, 0xaa, 0xaa, 0xaa];
    raw.extend((0..16u8).map(|j| j | (j << 4)));
    let q50 = |e: usize| ((e % 16) + if e % 2 == 1 { 16 } else { 0 }) as f64 - 16.0;
    assert_eq!((q50(0), q50(1), q50(31)), (-16.0, 1.0, 15.0));
    check_block(GgufFormat::Q5_0, &raw, q50);

    // Q5_1: d = 2, m = -40; qh = 0x0000ffff (fifth bit on the first 16 elements)
    let mut raw = vec![0x00, 0x40, 0x00, 0xd1, 0xff, 0xff, 0x00, 0x00];
    raw.extend((0..16u8).map(|j| j | ((15 - j) << 4)));
    let q51 = |e: usize| 2.0 * (nib(e) + if e < 16 { 16.0 } else { 0.0 }) - 40.0;
    assert_eq!((q51(0), q51(15), q51(16)), (-8.0, 22.0, -10.0));
    check_block(GgufFormat::Q5_1, &raw, q51);

    // IQ4_XS: d = 1; 6-bit sub-block scales ls below; qs[16b + j] = j | (15 - j) << 4
    let ls: [u16; 8] = [0, 63, 32, 31, 1, 33, 16, 48];
    let sh: u16 = ls.iter().enumerate().map(|(b, &v)| (v >> 4) << (2 * b)).sum();
    let mut raw = vec![0x00, 0x3c];
    raw.extend(sh.to_le_bytes());
    raw.extend((0..4).map(|i| (ls[2 * i] & 0xf) as u8 | (((ls[2 * i + 1] & 0xf) as u8) << 4)));
    for _ in 0..8 {
        raw.extend((0..16u8).map(|j| j | ((15 - j) << 4)));
    }
    let iq4xs = |e: usize| (ls[e / 32] as f64 - 32.0) * KV[nib(e % 32) as usize] as f64;
    // e = 0: -32 * -127; e = 32: 31 * -127; e = 48: 31 * kvalues[15]
    assert_eq!((iq4xs(0), iq4xs(32), iq4xs(48)), (4064.0, -3937.0, 3503.0));
    check_block(GgufFormat::IQ4XS, &raw, iq4xs);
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
            // n not a multiple of 32; m <= 4 is the matvec, m > 4 the tiled core (32x64 tiles up
            // to m = 192, 64x64 above: at the largest k only, to bound the test time)
            let big = if k == ks[ks.len() - 1] { &[(200usize, 70usize)][..] } else { &[] };
            for &(m, n) in [(1usize, 70usize), (3, 33), (4, 1), (4, 40), (5, 40), (33, 65)].iter().chain(big) {
                for adv in [false, true] {
                    let raw = blocks(fmt, &mut r, n * k / fmt.block_elems(), adv);
                    let w = GgufWeight::from_blocks(&raw, fmt, &[n, k], Device::Gpu).unwrap();
                    let x: Vec<f32> = (0..m * k).map(|_| r.uniform(-2.0, 2.0)).collect();
                    for dt in DTYPES {
                        let tag = format!("{fmt:?} m={m} k={k} n={n} adv={adv} {dt:?}");
                        let xa = |d| Array::from_slice(&x, &[m, k], d).unwrap().astype(dt);
                        let fused = on_both(|d| xa(d).gguf_matmul(&w.on(d)));
                        check_def(&fused, &xa(Device::Gpu), fmt, &raw, n, dt, &tag);
                        // the last row alone (matvec) == that row of the call
                        let row = on_both(|d| xa(d).slice(0, m - 1, m).gguf_matmul(&w.on(d)));
                        assert_eq!(row[..], fused[(m - 1) * n..], "last row alone {tag}");
                    }
                }
            }
        }
    }
}

#[test]
fn gguf_matmul_batched_and_strided_inputs() {
    let mut r = Rng::new(9003);
    for (fmt, k) in GgufFormat::ALL.map(|f| (f, if f.block_elems() == 32 { 288usize } else { 512 })) {
        let n = 37;
        let raw = blocks(fmt, &mut r, n * k / fmt.block_elems(), false);
        let w = GgufWeight::from_blocks(&raw, fmt, &[n, k], Device::Gpu).unwrap();
        for shape in [vec![1usize, 2, k], vec![2, 3, k], vec![2, 1, 2, k]] {
            let x: Vec<f32> = (0..shape.iter().product()).map(|_| r.uniform(-1.0, 1.0)).collect();
            let fused = on_both(|d| Array::from_slice(&x, &shape, d).unwrap().gguf_matmul(&w.on(d)));
            check_def(&fused, &Array::from_slice(&x, &shape, Device::Gpu).unwrap(), fmt, &raw, n, Dtype::F32, &format!("{fmt:?} {shape:?}"));
        }
        // x as a transposed view (column stride != 1), decode and prefill row counts
        for m in [2usize, 9] {
            let x: Vec<f32> = (0..m * k).map(|_| r.uniform(-1.0, 1.0)).collect();
            let fused = on_both(|d| Array::from_slice(&x, &[k, m], d).unwrap().t().gguf_matmul(&w.on(d)));
            check_def(&fused, &Array::from_slice(&x, &[k, m], Device::Gpu).unwrap().t(), fmt, &raw, n, Dtype::F32, &format!("{fmt:?} transposed m={m}"));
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
    for (fmt, k) in GgufFormat::ALL.map(|f| (f, if f.block_elems() == 32 { 64usize } else { 256 })) {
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
    for fmt in GgufFormat::ALL {
        let bb = fmt.block_bytes();
        assert!(GgufWeight::from_blocks(&vec![0u8; 2 * bb], fmt, &[2, fmt.block_elems()], Device::Gpu).is_ok(), "{fmt:?}");
        assert!(GgufWeight::from_blocks(&vec![0u8; 2 * bb - 1], fmt, &[2, fmt.block_elems()], Device::Gpu).is_err(), "{fmt:?} short");
        assert!(GgufWeight::from_blocks(&vec![0u8; 2 * bb], fmt, &[4, fmt.block_elems() / 2], Device::Gpu).is_err(), "{fmt:?} K");
    }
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

/// Checks every 2-D tensor of the formats `fmts` in the GGUF file `path`: GPU dequant finite
/// and == the independent decoder, and (with `f32_path`, llama.cpp's F32 copy of the same
/// file) the number of weights that differ from llama.cpp's `dequantize_row_*`. The tensors
/// of the first and last layers and `output` also run on the CPU stream and through the decode
/// matvec and a tiled prefill (== the dequantised dense matmul, bit for bit). Returns
/// (format, tensors, weights, weights differing from llama.cpp) per format present.
fn real_file(path: &str, f32_path: Option<&str>, fmts: &[GgufFormat]) -> Vec<(GgufFormat, usize, usize, usize)> {
    let reference = f32_path.map(|p| (mini_gguf::read(p), p));
    let infos = mini_gguf::read(path);
    let last = infos.keys().filter_map(|n| n.strip_prefix("blk.")?.split('.').next()?.parse::<usize>().ok()).max().unwrap_or(0);
    let mut r = Rng::new(77);
    let mut report = vec![];
    for &fmt in fmts {
        let mut names: Vec<&String> = infos.iter().filter(|(_, i)| i.ty == fmt.ggml_type() && i.ne.len() == 2).map(|(n, _)| n).collect();
        if names.is_empty() {
            continue;
        }
        names.sort();
        let (mut weights, mut llama_diff) = (0usize, 0usize);
        for name in &names {
            let i = &infos[*name];
            let (k, n) = (i.ne[0] as usize, i.ne[1] as usize);
            let raw = mini_gguf::tensor_bytes(path, i.offset, n * k / fmt.block_elems() * fmt.block_bytes());
            let w = GgufWeight::from_blocks(&raw, fmt, &[n, k], Device::Gpu).unwrap();
            let full = name.starts_with("blk.0.") || name.starts_with(&format!("blk.{last}.")) || name.starts_with("output");
            let deq = if full { on_both(|d| w.on(d).dequantize(Dtype::F32)) } else { w.dequantize(Dtype::F32).to_bits().unwrap() };
            assert!(deq.iter().all(|&b| f32::from_bits(b).is_finite()), "{name}: non-finite weight");
            assert!(deq == decode(fmt, &raw, k, Dtype::F32), "{name}: != independent decoder");
            if let Some((ref_infos, ref_path)) = &reference {
                let ri = &ref_infos[*name];
                assert_eq!(ri.ty, 0, "{name}: reference file tensor is not F32");
                let b = mini_gguf::tensor_bytes(ref_path, ri.offset, n * k * 4);
                llama_diff += b.chunks(4).zip(&deq).filter(|(c, d)| u32::from_le_bytes((*c).try_into().unwrap()) != **d).count();
            }
            weights += n * k;
            if !full {
                continue;
            }
            // decode matvec and a tiled prefill == the contract's unfused graph, bit for bit
            for m in [1usize, 4, 8] {
                let x: Vec<f32> = (0..m * k).map(|_| r.uniform(-1.0, 1.0)).collect();
                for dt in [Dtype::F32, Dtype::BF16] {
                    let fused = on_both(|d| Array::from_slice(&x, &[m, k], d).unwrap().astype(dt).gguf_matmul(&w.on(d)));
                    let xa = Array::from_slice(&x, &[m, k], Device::Gpu).unwrap().astype(dt);
                    let unfused = qmm::unfused(&xa, &w.dequantize(Dtype::F32), dt).to_bits().unwrap();
                    assert_eq!(fused, unfused, "{name} m={m} {dt:?}");
                }
            }
        }
        eprintln!("{path}: {fmt:?}: {} tensors, {weights} weights: finite, == independent decoder, layers 0/{last}/output also CPU stream and matvec/matmul == unfused", names.len());
        if reference.is_some() {
            eprintln!("{path}: {fmt:?}: llama.cpp dequantize_row_* (F32 copy) differs in {llama_diff} of {weights} weights");
        }
        report.push((fmt, names.len(), weights, llama_diff));
    }
    report
}

fn real(fmt: GgufFormat, var: &str, f32_var: &str) {
    let Ok(path) = std::env::var(var) else {
        eprintln!("{var} not set: skipped");
        return;
    };
    let f32_path = std::env::var(f32_var).ok();
    let report = real_file(&path, f32_path.as_deref(), &[fmt]);
    assert!(!report.is_empty(), "no {fmt:?} tensors in {path}");
    assert!(report.iter().all(|r| r.3 == 0), "f32 dequant is expected to agree with llama.cpp bit for bit");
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

/// RUSTMLX_GGUF_MIX: comma-separated `quantised.gguf=f32.gguf` pairs (the F32 copy made by
/// `llama-quantize --allow-requantize <file> <out> F32`), e.g. Q5_K_M, Q3_K_M, Q2_K, Q4_0,
/// Q4_1, Q5_0, Q5_1, IQ4_NL and IQ4_XS copies of one model. Every supported format in every
/// file is checked; the per-format totals are printed and must show no difference.
#[test]
#[ignore = "needs RUSTMLX_GGUF_MIX (quantised=f32 GGUF file pairs)"]
fn real_mixed_files() {
    let Ok(list) = std::env::var("RUSTMLX_GGUF_MIX") else {
        eprintln!("RUSTMLX_GGUF_MIX not set: skipped");
        return;
    };
    let mut total: std::collections::BTreeMap<String, (usize, usize, usize)> = Default::default();
    for pair in list.split(',').filter(|p| !p.is_empty()) {
        let (q, f) = pair.split_once('=').map_or((pair, None), |(q, f)| (q, Some(f)));
        for (fmt, t, w, diff) in real_file(q, f, &GgufFormat::ALL) {
            let e = total.entry(format!("{fmt:?}")).or_default();
            *e = (e.0 + t, e.1 + w, e.2 + diff);
        }
    }
    for (fmt, (t, w, diff)) in &total {
        eprintln!("total {fmt}: {t} tensors, {w} weights, {diff} differ from llama.cpp");
    }
    assert!(total.values().all(|v| v.2 == 0), "f32 dequant is expected to agree with llama.cpp bit for bit");
}
