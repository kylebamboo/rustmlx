use super::*;
use crate::blocks::{blocks, check_def, check_def_decoded, decode_f32, formats};
use crate::decoder::{KV, decode};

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

    // IQ3_XXS: d = 0.5 (0x3800); qs[g] = g*4 (64 groups of 4); aux32[ib] packs 4-bit scale = ib*2
    // and four 7-bit sign words (0x00 -> signs 0x00, 0x01 -> odd popcount -> bit 7 set = 0x81,
    // 0x03 -> even popcount -> 0x03, 0x7f -> 7 ones -> bit 7 set = 0xff).
    let mut raw = vec![0x00, 0x38];
    raw.extend((0..64u8).map(|g| g.wrapping_mul(4)));
    let s7s: [u32; 4] = [0x00, 0x01, 0x03, 0x7f];
    let signs8: [u8; 4] = [0x00, 0x81, 0x03, 0xff];
    for ib in 0..8u32 {
        let aux32 = ((ib * 2) << 28) | s7s[0] | (s7s[1] << 7) | (s7s[2] << 14) | (s7s[3] << 21);
        raw.extend(aux32.to_le_bytes());
    }
    let iq3xxs = |e: usize| {
        let ib = e / 32;
        let l = (e % 32) / 8;
        let db = 0.5 * (0.5 + (ib * 2) as f64) * 0.5;
        let g_idx = ((e / 4) as u8).wrapping_mul(4) as usize;
        let mag = reference::gguf::IQ3XXS_GRID[g_idx].to_le_bytes()[e % 4] as f64;
        let sign = if (signs8[l] >> (e % 8)) & 1 != 0 { -1.0 } else { 1.0 };
        db * mag * sign
    };
    // e = 0: db = 0.125, grid[0][0] = 4, sign +1 -> 0.5; e = 8: l = 1 (signs 0x81, bit 0 = 1) -> neg;
    // e = 15: l = 1 (signs 0x81, bit 7 parity = 1) -> neg; e = 31: l = 3 (signs 0xff) -> neg
    assert!(iq3xxs(0) == 0.5 && iq3xxs(8) < 0.0 && iq3xxs(15) < 0.0 && iq3xxs(31) < 0.0);
    check_block(GgufFormat::IQ3XXS, &raw, iq3xxs);

    // IQ3_S: d = 0.25 (0x3400); qs[g] = g*3; qh[b] = 0xaa (9th bit set on odd 4-groups);
    // signs[s] = 0x5a; scales = [0x10, 0x32, 0x54, 0x76] (sub-block ib has sc = ib).
    let mut raw = vec![0x00, 0x34];
    raw.extend((0..64u8).map(|g| g.wrapping_mul(3)));
    raw.extend([0xaau8; 8]);
    raw.extend([0x5au8; 32]);
    raw.extend([0x10u8, 0x32, 0x54, 0x76]);
    let iq3s = |e: usize| {
        let ib = e / 32;
        let db = 0.25 * (1 + 2 * ib) as f64;
        let grp = e / 4;
        let idx = ((grp as u8).wrapping_mul(3) as usize) | if grp % 2 == 1 { 256 } else { 0 };
        let mag = reference::gguf::IQ3S_GRID[idx].to_le_bytes()[e % 4] as f64;
        let sign = if (0x5au8 >> (e % 8)) & 1 != 0 { -1.0 } else { 1.0 };
        db * mag * sign
    };
    // e = 0: ib = 0 (db = 0.25), idx = 0 (grid = 0x01010101 -> 1), bit 0 of 0x5a is 0 -> +0.25
    // e = 1: bit 1 of 0x5a is 1 -> -0.25
    assert_eq!((iq3s(0), iq3s(1)), (0.25, -0.25));
    check_block(GgufFormat::IQ3S, &raw, iq3s);

    // IQ2_XXS: d = 0.5 (0x3800); per ib32: aux0 bytes = [ib*4 + l], aux1 = ((ib * 2) << 28) | 4 x s7.
    let mut raw = vec![0x00, 0x38];
    for ib in 0..8u32 {
        for l in 0..4u32 {
            raw.push((ib * 4 + l) as u8);
        }
        let aux1 = ((ib * 2) << 28) | s7s[0] | (s7s[1] << 7) | (s7s[2] << 14) | (s7s[3] << 21);
        raw.extend(aux1.to_le_bytes());
    }
    let iq2xxs = |e: usize| {
        let ib = e / 32;
        let l = (e % 32) / 8;
        let db = 0.5 * (0.5 + (ib * 2) as f64) * 0.25;
        let mag = reference::gguf::IQ2XXS_GRID[ib * 4 + l].to_le_bytes()[e % 8] as f64;
        let sign = if (signs8[l] >> (e % 8)) & 1 != 0 { -1.0 } else { 1.0 };
        db * mag * sign
    };
    // e = 0: db = 0.5 * 0.5 * 0.25 = 0.0625, grid[0][0] = 8 -> +0.5; e = 15 (l = 1, bit 7 parity = 1) -> neg
    assert!(iq2xxs(0) == 0.5 && iq2xxs(8) < 0.0 && iq2xxs(15) < 0.0 && iq2xxs(31) < 0.0);
    check_block(GgufFormat::IQ2XXS, &raw, iq2xxs);

    // IQ2_XS: d = 0.5 (0x3800); 32 x u16 packing 9-bit idx = (g * 13) & 511 and 7-bit s7 = s7s[g % 4];
    // scales[ib] = (2*ib) | (((2*ib + 1) & 0xf) << 4).
    let mut raw = vec![0x00, 0x38];
    for g in 0..32u16 {
        let q16 = ((g * 13) & 511) | ((s7s[(g as usize) % 4] as u16) << 9);
        raw.extend(q16.to_le_bytes());
    }
    for ib in 0..8u8 {
        raw.push(((2 * ib) & 0xf) | (((2 * ib + 1) & 0xf) << 4));
    }
    let iq2xs = |e: usize| {
        let s16 = e / 16;
        let g = e / 8;
        let db = 0.5 * (0.5 + (s16 & 0xf) as f64) * 0.25;
        let mag = reference::gguf::IQ2XS_GRID[(g * 13) & 511].to_le_bytes()[e % 8] as f64;
        let sign = if (signs8[g % 4] >> (e % 8)) & 1 != 0 { -1.0 } else { 1.0 };
        db * mag * sign
    };
    assert!(iq2xs(0) == 0.5 && iq2xs(8) < 0.0 && iq2xs(15) < 0.0);
    check_block(GgufFormat::IQ2XS, &raw, iq2xs);

    // IQ2_S: d = 0.5 (0x3800); qs[g] = g*7 (low 8 bits), signs[g] = 0xa5, qh[ib] = 0xe4 (group l gets high2 = l),
    // scales[ib] = (2*ib) | (((2*ib + 1) & 0xf) << 4).
    let mut raw = vec![0x00, 0x38];
    raw.extend((0..32u8).map(|g| g.wrapping_mul(7)));
    raw.extend([0xa5u8; 32]);
    raw.extend([0xe4u8; 8]);
    for ib in 0..8u8 {
        raw.push(((2 * ib) & 0xf) | (((2 * ib + 1) & 0xf) << 4));
    }
    let iq2s = |e: usize| {
        let s16 = e / 16;
        let g = e / 8;
        let l = g % 4;
        let db = 0.5 * (0.5 + (s16 & 0xf) as f64) * 0.25;
        let idx = ((g as u8).wrapping_mul(7) as usize) | (l << 8);
        let mag = reference::gguf::IQ2S_GRID[idx].to_le_bytes()[e % 8] as f64;
        let sign = if (0xa5u8 >> (e % 8)) & 1 != 0 { -1.0 } else { 1.0 };
        db * mag * sign
    };
    // e = 0: bit 0 of 0xa5 is 1 -> -0.5; e = 1: bit 1 of 0xa5 is 0 -> > 0
    assert!(iq2s(0) == -0.5 && iq2s(1) > 0.0);
    check_block(GgufFormat::IQ2S, &raw, iq2s);

    // MXFP4: e = 125 (2^-2); element j < 16 low nibble j, element j + 16 high nibble 15 - j;
    // E2M1 magnitudes 0 0.5 1 1.5 2 3 4 6, nibble bit 3 the sign (-0 reads as +0)
    let mut raw = vec![125u8];
    raw.extend((0..16u8).map(|j| j | ((15 - j) << 4)));
    let mx = |e: usize| {
        let q = if e < 16 { e } else { 31 - e };
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][q % 8] * if q >= 8 { -0.25 } else { 0.25 }
    };
    assert!(mx(8) == 0.0 && mx(17) == -1.0 && mx(7) == 1.5);
    check_block(GgufFormat::MXFP4, &raw, |e| if mx(e) == 0.0 { 0.0 } else { mx(e) });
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
            // n not a multiple of 32; m <= 16 is the matvec family (mr1 / mr2 / mr4), m > 16 the
            // tiled core (32x64 tiles up to m = 192, 64x64 above: at the largest k only)
            let big = if k == ks[ks.len() - 1] { &[(200usize, 70usize)][..] } else { &[] };
            for &(m, n) in [(1usize, 70usize), (3, 33), (4, 1), (4, 40), (16, 40), (17, 40), (33, 65)].iter().chain(big) {
                for adv in [false, true] {
                    let raw = blocks(fmt, &mut r, n * k / fmt.block_elems(), adv);
                    let wv = decode_f32(fmt, &raw, k);
                    let w = GgufWeight::from_blocks(&raw, fmt, &[n, k], Device::Gpu).unwrap();
                    let x: Vec<f32> = (0..m * k).map(|_| r.uniform(-2.0, 2.0)).collect();
                    for dt in DTYPES {
                        let tag = format!("{fmt:?} m={m} k={k} n={n} adv={adv} {dt:?}");
                        let xa = |d| Array::from_slice(&x, &[m, k], d).unwrap().astype(dt);
                        let fused = on_both(|d| xa(d).gguf_matmul(&w.on(d)));
                        check_def_decoded(&fused, &xa(Device::Gpu), &wv, n, dt, &tag);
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
        for m in [2usize, 9, 17] {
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

/// 0-ULP bit parity against the GGUF reference's C reference `dequantize_row_iq3_xxs` and
/// `dequantize_row_iq3_s` (`libggml-base.dylib`), pinned as FNV-1a hashes across 64 super-blocks
/// (16,384 weights each) covering positive/negative exponents, all sub-block scales, and parity signs.
#[test]
fn iq3_matches_pinned_reference_dequantize() {
    let make_corpus = |nb: usize, bb: usize, mut state: u64| -> Vec<u8> {
        let mut raw = Vec::with_capacity(nb * bb);
        let mut step = || -> u64 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            state
        };
        for _ in 0..nb {
            let u = (step() >> 32) as u32;
            let d = (((u & 1) << 15) | ((1 + ((u >> 1) % 24)) << 10) | ((u >> 10) & 0x3ff)) as u16;
            raw.extend_from_slice(&d.to_le_bytes());
            for _ in 0..bb - 2 {
                raw.push((step() >> 56) as u8);
            }
        }
        raw
    };
    let fnv1a = |words: &[u32]| -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for &w in words {
            for b in w.to_le_bytes() {
                h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        h
    };
    for (fmt, seed, want_hash) in [
        (GgufFormat::IQ3XXS, 0x0193_0001u64, 0xc231_2a7a_3c51_c829u64),
        (GgufFormat::IQ3S, 0x0193_0002u64, 0x1f13_e28e_a306_969au64),
        (GgufFormat::IQ2XXS, 0x0192_0001u64, 0x24d2_0de6_60de_e06au64),
        (GgufFormat::IQ2XS, 0x0192_0002u64, 0x807a_bb89_5c20_40dcu64),
        (GgufFormat::IQ2S, 0x0192_0003u64, 0x2c42_9bcf_3784_6bc3u64),
    ] {
        let raw = make_corpus(64, fmt.block_bytes(), seed);
        let w = GgufWeight::from_blocks(&raw, fmt, &[64, 256], Device::Gpu).unwrap();
        let bits = on_both(|d| w.on(d).dequantize(Dtype::F32));
        assert_eq!(fnv1a(&bits), want_hash, "{fmt:?} differs from GGUF reference dequantize_row");
    }
}

/// Low-bit formats against the GGUF reference's own `dequantize_row_*` (Homebrew ggml 1.3.0
/// `ggml_get_type_traits(type)->to_float`, run once offline on the same corpus): FNV-1a of the
/// f32 bits. MXFP4 scale bytes stay in [100, 160) (no subnormal results, which the FP contract
/// flushes and the reference keeps).
#[test]
fn low_bit_formats_match_pinned_reference_dequantize() {
    let mut state = 0x01a0_0001u64;
    let mut step = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (state >> 56) as u8
    };
    let mut raw = Vec::new();
    for _ in 0..512 {
        raw.push(100 + step() % 60);
        raw.extend((0..16).map(|_| step()));
    }
    let w = GgufWeight::from_blocks(&raw, GgufFormat::MXFP4, &[64, 256], Device::Gpu).unwrap();
    let bits = on_both(|d| w.on(d).dequantize(Dtype::F32));
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in bits.iter().flat_map(|w| w.to_le_bytes()) {
        h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    assert_eq!(h, 0x79f7_dc14_9880_3973, "MXFP4 differs from GGUF reference dequantize_row_mxfp4");
}

/// IQ1_S, IQ1_M, TQ1_0, TQ2_0 against the GGUF reference's `dequantize_row_*` (Homebrew ggml 1.3.0,
/// run once offline on the same corpus): random blocks with a moderate positive f16 `d`.
#[test]
fn iq1_and_ternary_match_pinned_reference_dequantize() {
    for (fmt, seed, want) in [
        (GgufFormat::IQ1S, 0x01a1_0001u64, 0x5036_0dca_9d70_7f6bu64),
        (GgufFormat::IQ1M, 0x01a1_0002, 0x6a33_1e42_e70d_19c9),
        (GgufFormat::TQ1_0, 0x01a1_0003, 0x7408_e58d_97d6_10e7),
        (GgufFormat::TQ2_0, 0x01a1_0004, 0x86c0_c568_6564_f515),
    ] {
        let mut state = seed;
        let mut step = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 56) as u16
        };
        let mut raw = Vec::new();
        for _ in 0..64 {
            let mut b: Vec<u8> = (0..fmt.block_bytes()).map(|_| step() as u8).collect();
            let d = 0x2c00u16 | (step() << 2);
            match fmt {
                GgufFormat::IQ1S => b[0..2].copy_from_slice(&d.to_le_bytes()),
                GgufFormat::TQ1_0 => b[52..54].copy_from_slice(&d.to_le_bytes()),
                GgufFormat::TQ2_0 => b[64..66].copy_from_slice(&d.to_le_bytes()),
                _ => (0..4).for_each(|i| b[49 + 2 * i] = (b[49 + 2 * i] & 0x0f) | ((((d >> (4 * i)) & 0xf) as u8) << 4)),
            }
            raw.extend(b);
        }
        let w = GgufWeight::from_blocks(&raw, fmt, &[64, 256], Device::Gpu).unwrap();
        let bits = on_both(|d| w.on(d).dequantize(Dtype::F32));
        let h = bits.iter().flat_map(|w| w.to_le_bytes()).fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3));
        assert_eq!(h, want, "{fmt:?} differs from GGUF reference dequantize_row");
    }
}

/// The T1 fast matmul (`try_fast_gguf_matmul`) on the formats without T1 shaders falls back to
/// the exact T2 kernels: bit-identical for decode and prefill row counts.
#[test]
fn fast_matmul_falls_back_exactly_for_iq1_and_ternary() {
    let mut r = Rng::new(31);
    for fmt in [GgufFormat::IQ1S, GgufFormat::IQ1M, GgufFormat::TQ1_0, GgufFormat::TQ2_0] {
        let (n, k) = (40, 512);
        let raw = crate::blocks::blocks(fmt, &mut r, n * k / 256, false);
        let w = GgufWeight::from_blocks(&raw, fmt, &[n, k], Device::Gpu).unwrap();
        for m in [1usize, 9, 40] {
            let xv: Vec<f32> = (0..m * k).map(|_| r.uniform(-1.0, 1.0)).collect();
            let x = Array::from_slice(&xv, &[m, k], Device::Gpu).unwrap();
            let fast = x.try_fast_gguf_matmul(&w).unwrap().to_bits().unwrap();
            assert_eq!(fast, x.try_gguf_matmul(&w).unwrap().to_bits().unwrap(), "{fmt:?} m={m}");
        }
    }
}

/// NVFP4, Q1_0, Q2_0 and PTQ1_0 against the GGUF reference's `dequantize_row_*` (Homebrew ggml 1.3.0, run once
/// offline): 128 random blocks, f16 `d` moderate; NVFP4's four UE4M3 scales are random bytes (0 and 0x7f read as 0).
#[test]
fn nvfp4_and_low_bit_match_pinned_reference_dequantize() {
    for (fmt, seed, want) in [
        (GgufFormat::NVFP4, 0x01a1_0010u64, 0xf889_a3d5_cc3e_8bbbu64),
        (GgufFormat::Q1_0, 0x01a1_0011, 0x2465_bd60_7903_9c25),
        (GgufFormat::Q2_0, 0x01a1_0012, 0x8d56_f5c5_5bb5_3cd2),
        (GgufFormat::PTQ1_0, 0x01a1_0013, 0xf153_0192_c5b9_7af0),
    ] {
        let mut state = seed;
        let mut step = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 56) as u16
        };
        let mut raw = Vec::new();
        for _ in 0..128 {
            let mut b: Vec<u8> = (0..fmt.block_bytes()).map(|_| step() as u8).collect();
            let d = 0x2c00u16 | (step() << 2);
            match fmt {
                GgufFormat::Q1_0 | GgufFormat::Q2_0 => b[0..2].copy_from_slice(&d.to_le_bytes()),
                GgufFormat::PTQ1_0 => b[26..28].copy_from_slice(&d.to_le_bytes()),
                _ => {}
            }
            raw.extend(b);
        }
        let w = GgufWeight::from_blocks(&raw, fmt, &[64, 2 * fmt.block_elems()], Device::Gpu).unwrap();
        let bits = on_both(|d| w.on(d).dequantize(Dtype::F32));
        let h = bits.iter().flat_map(|w| w.to_le_bytes()).fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3));
        assert_eq!(h, want, "{fmt:?} differs from GGUF reference dequantize_row");
    }
}

/// The tensor scale of an NVFP4 weight multiplies every value exactly, per tensor, per row and per expert, on both streams.
#[test]
fn nvfp4_tensor_scale_is_baked_exactly() {
    let mut r = Rng::new(0x5ca1e);
    let (n, k) = (8usize, 128usize);
    let raw = blocks::blocks(GgufFormat::NVFP4, &mut r, n * k / 64, false);
    let plain = GgufWeight::from_blocks(&raw, GgufFormat::NVFP4, &[n, k], Device::Gpu).unwrap();
    let base = on_both(|d| plain.on(d).dequantize(Dtype::F32));
    for (shape, scales) in [(vec![n, k], vec![0.25f32]), (vec![n, k], vec![0.5, 2.0, 1.5, 0.125, 3.0, 0.75, 1.0, 0.0625]), (vec![2, n / 2, k], vec![0.5, 4.0])] {
        let w = GgufWeight::from_blocks_scaled(&raw, GgufFormat::NVFP4, &shape, Device::Gpu, &scales).unwrap();
        let got = on_both(|d| w.on(d).dequantize(Dtype::F32));
        let rows_per = n / scales.len();
        for (i, (&g, &b)) in got.iter().zip(&base).enumerate() {
            let want = f32::from_bits(b) * scales[i / k / rows_per];
            assert_eq!(f32::from_bits(g).to_bits(), if want == 0.0 { g } else { want.to_bits() }, "{scales:?} element {i}");
        }
    }
    assert!(GgufWeight::from_blocks_scaled(&raw, GgufFormat::NVFP4, &[n, k], Device::Gpu, &[1.0; 3]).is_err());
    assert!(GgufWeight::from_blocks_scaled(&raw, GgufFormat::NVFP4, &[n, k], Device::Gpu, &[1.0; 2]).is_err(), "2 scales need an expert axis");
    assert!(GgufWeight::from_blocks_scaled(&raw[..36], GgufFormat::Q8_0, &[1, 32], Device::Gpu, &[1.0]).is_err());
}
