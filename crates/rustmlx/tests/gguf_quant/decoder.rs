use super::*;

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

/// GGUF reference `kvalues_iq4nl`, copied here from ggml-common.h.
pub(crate) const KV: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

/// 6-bit (scale, min) of sub-block j from Q4_K/Q5_K's 12 scale bytes, written out from the
/// bit layout (arithmetic, not the GGUF reference's masks).
fn sm4(s: &[u8], j: usize) -> (f64, f64) {
    let (sc, m) = if j < 4 { (s[j] % 64, s[j + 4] % 64) } else { (s[j + 4] % 16 + (s[j - 4] / 64) * 16, s[j + 4] / 16 + (s[j] / 64) * 16) };
    (sc as f64, m as f64)
}

/// Every weight of `raw` (n rows of k) as dtype bits. All products are exact in f64 and every
/// sum or difference needs < 53 bits, so `as f32` is the only rounding before the dtype store.
/// Q6_K and the later formats follow the GGUF reference's `dequantize_row_*` loops literally.
pub(crate) fn decode(fmt: GgufFormat, raw: &[u8], k: usize, dt: Dtype) -> Vec<u32> {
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
        // The rest follow the GGUF reference's `dequantize_row_*` loops literally (312cf03), in f64.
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
        GgufFormat::IQ3XXS => {
            // Literal transcription of GGUF reference dequantize_row_iq3_xxs (ggml-quants.c:2591).
            for b in raw.chunks(98) {
                let d = half(u16::from_le_bytes([b[0], b[1]]));
                let mut qs = &b[2..66];
                let scales_and_signs = &b[66..98];
                for ib32 in 0..8 {
                    let aux32 = u32::from_le_bytes(scales_and_signs[4 * ib32..4 * ib32 + 4].try_into().unwrap());
                    let db = d * (0.5 + (aux32 >> 28) as f64) * 0.5;
                    for l in 0..4 {
                        let s7 = ((aux32 >> (7 * l)) & 127) as u8;
                        let signs = s7 | (((s7.count_ones() as u8) & 1) << 7);
                        let g1 = reference::gguf::IQ3XXS_GRID[qs[2 * l] as usize].to_le_bytes();
                        let g2 = reference::gguf::IQ3XXS_GRID[qs[2 * l + 1] as usize].to_le_bytes();
                        let mut y = [0f64; 8];
                        for j in 0..4 {
                            y[j] = db * g1[j] as f64 * if (signs & (1 << j)) != 0 { -1.0 } else { 1.0 };
                            y[j + 4] = db * g2[j] as f64 * if (signs & (1 << (j + 4))) != 0 { -1.0 } else { 1.0 };
                        }
                        out.extend(y);
                    }
                    qs = &qs[8..];
                }
            }
        }
        GgufFormat::IQ3S => {
            // Literal transcription of GGUF reference dequantize_row_iq3_s (ggml-quants.c:2623).
            for b in raw.chunks(110) {
                let d = half(u16::from_le_bytes([b[0], b[1]]));
                let mut qs = &b[2..66];
                let mut qh = &b[66..74];
                let mut signs = &b[74..106];
                let scales = &b[106..110];
                for ib32 in (0..8).step_by(2) {
                    let db1 = d * (1 + 2 * (scales[ib32 / 2] & 0xf) as i32) as f64;
                    let db2 = d * (1 + 2 * (scales[ib32 / 2] >> 4) as i32) as f64;
                    for (half_idx, db) in [(0usize, db1), (1usize, db2)] {
                        for l in 0..4 {
                            let i1 = (qs[2 * l] as usize) | (((qh[half_idx] as usize) << (8 - 2 * l)) & 256);
                            let i2 = (qs[2 * l + 1] as usize) | (((qh[half_idx] as usize) << (7 - 2 * l)) & 256);
                            let g1 = reference::gguf::IQ3S_GRID[i1].to_le_bytes();
                            let g2 = reference::gguf::IQ3S_GRID[i2].to_le_bytes();
                            let mut y = [0f64; 8];
                            for j in 0..4 {
                                y[j] = db * g1[j] as f64 * if (signs[l] & (1 << j)) != 0 { -1.0 } else { 1.0 };
                                y[j + 4] = db * g2[j] as f64 * if (signs[l] & (1 << (j + 4))) != 0 { -1.0 } else { 1.0 };
                            }
                            out.extend(y);
                        }
                        qs = &qs[8..];
                        signs = &signs[4..];
                    }
                    qh = &qh[2..];
                }
            }
        }
        GgufFormat::TQ1_0 => {
            // Literal transcription of GGUF reference dequantize_row_tq1_0 (ggml-quants.c:2281).
            let pow3 = [1u8, 3, 9, 27, 81, 243];
            let tri = |b: u8, n: usize| ((((b.wrapping_mul(pow3[n])) as u16 * 3) >> 8) as i32 - 1) as f64;
            for b in raw.chunks(54) {
                let d = half(u16::from_le_bytes([b[52], b[53]]));
                for n in 0..5 {
                    out.extend((0..32).map(|m| tri(b[m], n) * d));
                }
                for n in 0..5 {
                    out.extend((0..16).map(|m| tri(b[32 + m], n) * d));
                }
                for n in 0..4 {
                    out.extend((0..4).map(|j| tri(b[48 + j], n) * d));
                }
            }
        }
        GgufFormat::TQ2_0 => {
            // Literal transcription of GGUF reference dequantize_row_tq2_0 (ggml-quants.c:2320).
            for b in raw.chunks(66) {
                let d = half(u16::from_le_bytes([b[64], b[65]]));
                for j in [0, 32] {
                    for l in 0..4 {
                        out.extend((0..32).map(|m| (((b[j + m] >> (2 * l)) & 3) as i32 - 1) as f64 * d));
                    }
                }
            }
        }
        GgufFormat::IQ1S | GgufFormat::IQ1M => {
            // Literal transcriptions of GGUF reference dequantize_row_iq1_s / _iq1_m (ggml-quants.c:2503, 2528).
            let grid = |idx: usize, j: usize| (reference::gguf::iq1s_grid_u64(idx) >> (8 * j)) as u8 as i8 as f64;
            for b in raw.chunks(fmt.block_bytes()) {
                if fmt == GgufFormat::IQ1S {
                    let d = half(u16::from_le_bytes([b[0], b[1]]));
                    for ib in 0..8 {
                        let qh = u16::from_le_bytes([b[34 + 2 * ib], b[35 + 2 * ib]]) as usize;
                        let dl = d * (2 * ((qh >> 12) & 7) + 1) as f64;
                        let delta = if qh & 0x8000 != 0 { -0.125 } else { 0.125 };
                        for l in 0..4 {
                            let idx = b[2 + 4 * ib + l] as usize | (((qh >> (3 * l)) & 7) << 8);
                            out.extend((0..8).map(|j| dl * (grid(idx, j) + delta)));
                        }
                    }
                } else {
                    let sc = |i: usize| u16::from_le_bytes([b[48 + 2 * i], b[49 + 2 * i]]) as usize;
                    let d = half(((sc(0) >> 12) | ((sc(1) >> 8) & 0xf0) | ((sc(2) >> 4) & 0xf00) | (sc(3) & 0xf000)) as u16);
                    for ib in 0..8 {
                        let (qs, qh) = (&b[4 * ib..4 * ib + 4], &b[32 + 2 * ib..34 + 2 * ib]);
                        let dl1 = d * (2 * ((sc(ib / 2) >> (6 * (ib % 2))) & 7) + 1) as f64;
                        let dl2 = d * (2 * ((sc(ib / 2) >> (6 * (ib % 2) + 3)) & 7) + 1) as f64;
                        let (h0, h1) = (qh[0] as usize, qh[1] as usize);
                        let idx = [qs[0] as usize | ((h0 << 8) & 0x700), qs[1] as usize | ((h0 << 4) & 0x700), qs[2] as usize | ((h1 << 8) & 0x700), qs[3] as usize | ((h1 << 4) & 0x700)];
                        let delta = [h0 & 0x08, h0 & 0x80, h1 & 0x08, h1 & 0x80].map(|v| if v != 0 { -0.125 } else { 0.125 });
                        for l in 0..4 {
                            let dl = if l < 2 { dl1 } else { dl2 };
                            out.extend((0..8).map(|j| dl * (grid(idx[l], j) + delta[l])));
                        }
                    }
                }
            }
        }
        GgufFormat::MXFP4 => {
            // OCP MX spec, by hand: E2M1 nibble (sign bit 3, 2-bit exponent, 1-bit mantissa;
            // exponent 0 is subnormal 0.5 * m) times the E8M0 scale 2^(e - 127). As the GGUF
            // reference: e = 0xff is 2^127 (not NaN) and -0 decodes to +0 (kvalues_mxfp4[8] = 0).
            // Results below 2^-126 flush to a signed zero (the FTZ of docs/FP_CONTRACT.md).
            for b in raw.chunks(17) {
                let scale = 2f64.powi(b[0] as i32 - 127);
                for j in 0..32 {
                    let nib = if j < 16 { b[1 + j] & 0xf } else { b[1 + j - 16] >> 4 };
                    let (exp, man) = ((nib >> 1) & 3, (nib & 1) as f64);
                    let mag = if exp == 0 { 0.5 * man } else { 2f64.powi(exp as i32 - 1) * (1.0 + 0.5 * man) };
                    let v = if nib & 8 != 0 && mag != 0.0 { -mag * scale } else { mag * scale };
                    out.push(if v.abs() < 2f64.powi(-126) { 0f64.copysign(v) } else { v });
                }
            }
        }
        GgufFormat::NVFP4 => {
            // Literal transcription of GGUF reference dequantize_row_nvfp4: the UE4M3 scale of each 16 weights (sign bit
            // ignored, 0 and 0x7f read as 0, halved) times the doubled E2M1 integers.
            let kv = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];
            let ue = |x: u8| match x {
                0 | 0x7f => 0.0,
                _ if (x >> 3) & 0xf == 0 => (x & 7) as f64 * 2f64.powi(-9) * 0.5,
                _ => (1.0 + (x & 7) as f64 / 8.0) * 2f64.powi(((x >> 3) & 0xf) as i32 - 7) * 0.5,
            };
            for b in raw.chunks(36) {
                for s in 0..4 {
                    let d = ue(b[s]);
                    out.extend((0..8).map(|j| kv[(b[4 + 8 * s + j] & 0xf) as usize] as f64 * d));
                    out.extend((0..8).map(|j| kv[(b[4 + 8 * s + j] >> 4) as usize] as f64 * d));
                }
            }
        }
        GgufFormat::Q1_0 => {
            for b in raw.chunks(18) {
                let d = half(u16::from_le_bytes([b[0], b[1]]));
                out.extend((0..128).map(|j| if (b[2 + j / 8] >> (j % 8)) & 1 != 0 { d } else { -d }));
            }
        }
        GgufFormat::Q2_0 => {
            for b in raw.chunks(18) {
                let d = half(u16::from_le_bytes([b[0], b[1]]));
                out.extend((0..64).map(|j| (((b[2 + j / 4] >> (2 * (j % 4))) & 3) as i32 - 1) as f64 * d));
            }
        }
        GgufFormat::PTQ1_0 => {
            // Literal transcription of GGUF reference dequantize_row_ptq1_0: 16- then 8-byte stages of five digits
            // per byte, then the two `qh` bytes with four.
            let pow3 = [1u8, 3, 9, 27, 81];
            let tri = |b: u8, n: usize| ((((b.wrapping_mul(pow3[n])) as u16 * 3) >> 8) as i32 - 1) as f64;
            for b in raw.chunks(28) {
                let d = half(u16::from_le_bytes([b[26], b[27]]));
                for (j, c) in [(0usize, 16usize), (16, 8)] {
                    for n in 0..5 {
                        out.extend((0..c).map(|m| tri(b[j + m], n) * d));
                    }
                }
                for n in 0..4 {
                    out.extend((0..2).map(|h| tri(b[24 + h], n) * d));
                }
            }
        }
        GgufFormat::IQ2XXS => {
            // Literal transcription of GGUF reference dequantize_row_iq2_xxs (ggml-quants.c:2341).
            for b in raw.chunks(66) {
                let d = half(u16::from_le_bytes([b[0], b[1]]));
                let qs = &b[2..66];
                for ib32 in 0..8 {
                    let aux0 = &qs[8 * ib32..8 * ib32 + 4];
                    let aux1 = u32::from_le_bytes(qs[8 * ib32 + 4..8 * ib32 + 8].try_into().unwrap());
                    let db = d * (0.5 + (aux1 >> 28) as f64) * 0.25;
                    for (l, &g_idx) in aux0.iter().enumerate() {
                        let grid = reference::gguf::IQ2XXS_GRID[g_idx as usize].to_le_bytes();
                        let s7 = ((aux1 >> (7 * l)) & 127) as u8;
                        let signs = s7 | (((s7.count_ones() as u8) & 1) << 7);
                        for (j, &gv) in grid.iter().enumerate() {
                            out.push(db * gv as f64 * if (signs & (1 << j)) != 0 { -1.0 } else { 1.0 });
                        }
                    }
                }
            }
        }
        GgufFormat::IQ2XS => {
            // Literal transcription of GGUF reference dequantize_row_iq2_xs (ggml-quants.c:2369).
            for b in raw.chunks(74) {
                let d = half(u16::from_le_bytes([b[0], b[1]]));
                let qs = &b[2..66];
                let scales = &b[66..74];
                for ib32 in 0..8 {
                    let db = [
                        d * (0.5 + (scales[ib32] & 0xf) as f64) * 0.25,
                        d * (0.5 + (scales[ib32] >> 4) as f64) * 0.25,
                    ];
                    for l in 0..4 {
                        let q16 = u16::from_le_bytes([qs[8 * ib32 + 2 * l], qs[8 * ib32 + 2 * l + 1]]);
                        let grid = reference::gguf::IQ2XS_GRID[(q16 & 511) as usize].to_le_bytes();
                        let s7 = (q16 >> 9) as u8;
                        let signs = s7 | (((s7.count_ones() as u8) & 1) << 7);
                        for (j, &gv) in grid.iter().enumerate() {
                            out.push(db[l / 2] * gv as f64 * if (signs & (1 << j)) != 0 { -1.0 } else { 1.0 });
                        }
                    }
                }
            }
        }
        GgufFormat::IQ2S => {
            // Literal transcription of GGUF reference dequantize_row_iq2_s (ggml-quants.c:2396).
            for b in raw.chunks(82) {
                let d = half(u16::from_le_bytes([b[0], b[1]]));
                let mut qs = &b[2..34];
                let mut signs = &b[34..66];
                let qh = &b[66..74];
                let scales = &b[74..82];
                for ib32 in 0..8 {
                    let db = [
                        d * (0.5 + (scales[ib32] & 0xf) as f64) * 0.25,
                        d * (0.5 + (scales[ib32] >> 4) as f64) * 0.25,
                    ];
                    for l in 0..4 {
                        let idx = (qs[l] as usize) | (((qh[ib32] as usize) << (8 - 2 * l)) & 0x300);
                        let grid = reference::gguf::IQ2S_GRID[idx].to_le_bytes();
                        for (j, &gv) in grid.iter().enumerate() {
                            out.push(db[l / 2] * gv as f64 * if (signs[l] & (1 << j)) != 0 { -1.0 } else { 1.0 });
                        }
                    }
                    qs = &qs[4..];
                    signs = &signs[4..];
                }
            }
        }
    }
    assert!(out.len().is_multiple_of(k));
    out.into_iter().map(|v| dt.store(v as f32)).collect()
}
