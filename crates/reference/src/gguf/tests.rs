use super::*;

#[test]
fn q8_0_known_block() {
    // d = 0.5 (0x3800), q = -128, -1, 0, 1, 127, then 2, 3, ...
    let mut raw = vec![0x00, 0x38];
    let q: Vec<i8> = [-128i8, -1, 0, 1, 127].into_iter().chain(2..29).collect();
    raw.extend(q.iter().map(|&v| v as u8));
    let p = repack(GgufFormat::Q8_0, &raw, 1, 32).unwrap();
    let w: Vec<f32> = (0..32).map(|k| dequant_at(GgufFormat::Q8_0, Dtype::F32, &p, 32, 0, k)).collect();
    assert_eq!(&w[..5], &[-64.0, -0.5, 0.0, 0.5, 63.5]);
    assert_eq!(w[31], 14.0);
    assert!(repack(GgufFormat::Q8_0, &raw[..33], 1, 32).is_err());
    assert!(repack(GgufFormat::Q8_0, &raw, 1, 16).is_err());
}

#[test]
fn q4_k_known_block() {
    // d = 1, dmin = 0.25; sub-block j has sc = j + 1, m = 2j (j < 4 direct; j >= 4 split)
    let mut s = [0u8; 12];
    for j in 0..8u8 {
        let (sc, m) = (j + 1, 2 * j + 40); // m >= 16 exercises the high bits for j >= 4
        if j < 4 {
            s[j as usize] = sc;
            s[j as usize + 4] = m;
        } else {
            s[j as usize + 4] = (sc & 0xf) | ((m & 0xf) << 4);
            s[j as usize - 4] |= (sc >> 4) << 6;
            s[j as usize] |= (m >> 4) << 6;
        }
    }
    for j in 0..8 {
        assert_eq!(scale_min_k4(j, &s), (j as u32 + 1, 2 * j as u32 + 40), "j {j}");
    }
    let mut raw = vec![0x00, 0x3c, 0x00, 0x34];
    raw.extend(s);
    // element e has q = e % 16
    let mut qs = [0u8; 128];
    for c in 0..4 {
        for l in 0..32 {
            qs[32 * c + l] = ((64 * c + l) % 16) as u8 | ((((64 * c + 32 + l) % 16) as u8) << 4);
        }
    }
    raw.extend(qs);
    let p = repack(GgufFormat::Q4K, &raw, 1, 256).unwrap();
    for e in 0..256 {
        let j = e / 32;
        let want = (j as f32 + 1.0) * (e % 16) as f32 - 0.25 * (2.0 * j as f32 + 40.0); // exact here
        assert_eq!(dequant_at(GgufFormat::Q4K, Dtype::F32, &p, 256, 0, e), want, "e {e}");
    }
}

/// Raw Q6_K block whose element e has the 6-bit q(e) (the GGUF reference's byte layout, built
/// element by element), scales `sc`, f16 bits `d`.
fn q6k_block(q: impl Fn(usize) -> u8, sc: [i8; 16], d: u16) -> Vec<u8> {
    let (mut ql, mut qh) = ([0u8; 128], [0u8; 64]);
    for e in 0..256 {
        let (h, t, l) = (e / 128, (e % 128) / 32, e % 32);
        let v = q(e);
        ql[64 * h + 32 * (t & 1) + l] |= (v & 0xf) << (4 * (t / 2));
        qh[32 * h + l] |= (v >> 4) << (2 * t);
    }
    let mut raw = ql.to_vec();
    raw.extend(qh);
    raw.extend(sc.map(|s| s as u8));
    raw.extend(d.to_le_bytes());
    raw
}

#[test]
fn q6_k_known_block() {
    // d = 0.5; sub-block s has scale [-128, 127, -1, 1, 0, 5, 6, ..., 15][s]; element e has
    // q = e % 64 (so q - 32 covers -32..31 in every sub-block pair)
    let mut sc = [0i8; 16];
    for (s, v) in sc.iter_mut().enumerate() {
        *v = [-128, 127, -1, 1, 0][s.min(4)] + if s >= 5 { s as i8 } else { 0 };
    }
    let raw = q6k_block(|e| (e % 64) as u8, sc, 0x3800);
    assert_eq!(raw.len(), 210);
    let p = repack(GgufFormat::Q6K, &raw, 1, 256).unwrap();
    assert_eq!((p.qs.len(), p.meta.len()), (32 + Q6K_META, 0)); // interleaved: header words, then quants
    for e in 0..256 {
        let want = 0.5 * sc[e / 16] as f32 * ((e % 64) as f32 - 32.0); // exact here
        assert_eq!(dequant_at(GgufFormat::Q6K, Dtype::F32, &p, 256, 0, e), want, "e {e}");
    }
    // hand-worked: e = 0 (q 0, sc -128): 0.5 * -128 * -32 = 2048; e = 31 (q 31, sc 127):
    // 0.5 * 127 * -1; e = 47 (q 47, sc -1): 0.5 * -1 * 15
    let w = |e| dequant_at(GgufFormat::Q6K, Dtype::F32, &p, 256, 0, e);
    assert_eq!((w(0), w(31), w(47)), (2048.0, -63.5, -7.5));
    // second row and the second 128-half of the block: q = 63 everywhere, d = -2
    let mut two = raw.clone();
    two.extend(q6k_block(|_| 63, [3; 16], 0xc000));
    let p = repack(GgufFormat::Q6K, &two, 2, 256).unwrap();
    for e in [0, 127, 128, 200, 255] {
        assert_eq!(dequant_at(GgufFormat::Q6K, Dtype::F32, &p, 256, 1, e), -2.0 * 3.0 * 31.0, "e {e}");
    }
    assert!(repack(GgufFormat::Q6K, &raw[..209], 1, 256).is_err());
    assert!(repack(GgufFormat::Q6K, &raw, 1, 128).is_err());
}

#[test]
fn k_of_qs_row_rejects_malformed_widths() {
    assert_eq!(GgufFormat::Q4K.k_of_qs_row(0), None);
    assert_eq!(GgufFormat::Q4K.k_of_qs_row(35), None, "not a whole super-block");
    assert_eq!(GgufFormat::Q4K.k_of_qs_row(32), None, "a planar K / 8 plane of one block");
    assert_eq!(GgufFormat::Q4K.k_of_qs_row(72), Some(512));
    assert_eq!(GgufFormat::Q8_0.k_of_qs_row(8), Some(32));
    assert_eq!(GgufFormat::Q8_0.k_of_qs_row(usize::MAX), None);
}

#[test]
fn q4_0_rows_are_pair_interleaved() {
    let f = GgufFormat::Q4_0;
    for (nb, words) in [(1usize, 5usize), (2, 9), (3, 14), (4, 18), (7, 32), (208, 936)] {
        assert_eq!(f.qs_per_row(nb * 32), words, "{nb} blocks");
        assert_eq!(f.k_of_qs_row(words), Some(nb * 32), "{nb} blocks");
    }
    for bad in [0usize, 1, 4, 6, 8, 10, 13] {
        assert_eq!(f.k_of_qs_row(bad), None, "{bad} words");
    }
    // blocks 0 and 1 share the first word (`d0 | d1 << 16`), each block's 4 quant words follow it
    let raw: Vec<u8> = (0..2usize).flat_map(|b| (0..18u8).map(move |i| if i < 2 { [0x11, 0x3c][i as usize] + b as u8 } else { 16 * b as u8 + i })).collect();
    let p = repack(f, &raw, 1, 64).unwrap();
    assert_eq!((p.qs.len(), p.meta.len()), (9, 0));
    assert_eq!(p.qs[0], 0x3d12_3c11);
    assert_eq!(&p.qs[1..5], &repack(GgufFormat::IQ4NL, &raw[..18], 1, 32).unwrap().qs[..]);
}

#[test]
fn plane_sizes_and_ids() {
    for f in GgufFormat::ALL {
        let k = f.block_elems();
        let p = repack(f, &vec![0xa5; f.block_bytes()], 1, k).unwrap();
        assert_eq!((p.qs.len(), p.meta.len()), (f.qs_per_row(k), f.meta_per_row(k)), "{f:?}");
        assert_eq!(f.k_of_qs_row(f.qs_per_row(k)), Some(k), "{f:?}");
        let pad = match f {
            GgufFormat::IQ2XXS => 6,
            GgufFormat::MXFP4 => 1,
            GgufFormat::IQ1S => 16,
            GgufFormat::IQ1M => 10,
            GgufFormat::TQ1_0 => 12,
            GgufFormat::NVFP4 => 12,
            GgufFormat::Q1_0 => 16,
            GgufFormat::PTQ1_0 => 6,
            GgufFormat::Q5_0
            | GgufFormat::Q4_0 // a lone block takes the 5-word tail row
            | GgufFormat::Q3K
            | GgufFormat::Q6K
            | GgufFormat::IQ3XXS
            | GgufFormat::IQ3S
            | GgufFormat::IQ2XS
            | GgufFormat::IQ2S => 2,
            _ => 0,
        };
        assert_eq!(4 * p.qs.len() + f.meta_dtype().size() * p.meta.len(), f.block_bytes() + pad, "{f:?}");
        assert_eq!(GgufFormat::from_ggml_type(f.ggml_type()), Some(f));
        assert!(k.is_multiple_of(f.per_word() * 2) && (f.block_elems() == 32 || f.per_word() <= 16), "{f:?}");
    }
    assert_eq!(GgufFormat::from_ggml_type(15), None, "Q8_K");
}

#[test]
fn mxfp4_known_block() {
    // e = 127 (scale 2^-1 after halving: E2M1 values exactly), element j < 16 = low nibble j,
    // element j + 16 = high nibble 15 - j; OCP E2M1 by hand: 0 0.5 1 1.5 2 3 4 6, sign bit 3
    let e2m1 = [0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0];
    let mut raw = vec![127u8];
    raw.extend((0..16u8).map(|j| j | ((15 - j) << 4)));
    let p = repack(GgufFormat::MXFP4, &raw, 1, 32).unwrap();
    for k in 0..32 {
        let q = if k < 16 { k } else { 15 - (k - 16) };
        assert_eq!(dequant_at(GgufFormat::MXFP4, Dtype::F32, &p, 32, 0, k), e2m1[q], "k {k}");
    }
    // scale bytes: 2^(e - 127) * E2M1; e < 2 is subnormal (flushed by the FTZ product)
    for (e, want) in [(130u8, 8.0 * 6.0), (255, f32::INFINITY), (254, f32::INFINITY), (2, 12.0 * 2f32.powi(-126)), (1, 12.0 * 2f32.powi(-127)), (0, 12.0 * 2f32.powi(-128))] {
        let mut r = raw.clone();
        r[0] = e;
        let p = repack(GgufFormat::MXFP4, &r, 1, 32).unwrap();
        let got = dequant_at(GgufFormat::MXFP4, Dtype::F32, &p, 32, 0, 7); // q = 7 (+6)
        assert_eq!(got, want, "e {e}");
    }
    assert_eq!(f32::from_bits(e8m0_to_f32_half_bits(2)), 2f32.powi(-126));
    assert_eq!(f32::from_bits(e8m0_to_f32_half_bits(0)), 2f64.powi(-128) as f32);
    assert_eq!(f32::from_bits(e8m0_to_f32_half_bits(255)), 2f32.powi(127));
}

#[test]
fn mxfp4_small_scales_keep_normal_results() {
    // e = 0: 2^-128 * kv is normal for |kv| >= 4, flushed (signed zero) below
    assert_eq!(mxfp4_value(0, 4), 2f32.powi(-126));
    assert_eq!(mxfp4_value(0, -12).to_bits(), (-12.0 * 2f64.powi(-128) as f32).to_bits());
    assert_eq!(mxfp4_value(0, 3).to_bits(), 0);
    assert_eq!(mxfp4_value(1, -1).to_bits(), 0x8000_0000);
    assert_eq!(mxfp4_value(1, 2), 2f32.powi(-126));
    assert_eq!(mxfp4_value(255, -1), -(2f32.powi(127)));
    assert_eq!(mxfp4_value(255, 3), f32::INFINITY);
}

/// Q4_K is `verbatim`: the repacked `qs` is the file's bytes as little-endian words (rows back to back), which is
/// what lets a mapped file serve as the weight; no other format claims it, and `verbatim` implies `interleaved`.
#[test]
fn q4k_qs_is_the_files_bytes() {
    let raw: Vec<u8> = (0..2 * 144).map(|i| (i * 37 + 11) as u8).collect();
    let p = repack(GgufFormat::Q4K, &raw, 2, 256).unwrap();
    let words: Vec<u32> = raw.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
    assert_eq!(p.qs, words);
    assert!(p.meta.is_empty());
    for f in GgufFormat::ALL {
        assert_eq!(f.verbatim(), f == GgufFormat::Q4K, "{f:?}");
        assert!(!f.verbatim() || f.interleaved());
    }
}

#[test]
fn nvfp4_known_block_and_tensor_scale() {
    // scales 0x38 (1.0 / 2), 0x40 (2.0 / 2), 0x00 (0), 0x7f (0: the reference decodes it as zero); nibble 5 = 3.0,
    // 13 = -3.0 doubled; qs[j] = (13 << 4) | 5 for every byte
    let mut raw = vec![0x38, 0x40, 0x00, 0x7f];
    raw.extend([0xd5u8; 32]);
    let p = repack(GgufFormat::NVFP4, &raw, 1, 64).unwrap();
    for k in 0..64 {
        let kv = if k % 16 < 8 { 6.0f32 } else { -6.0 };
        assert_eq!(dequant_f32(GgufFormat::NVFP4, &p, 64, 0, k), kv * [0.5f32, 1.0, 0.0, 0.0][k / 16], "k {k}");
    }
    // a tensor scale of 0.125 per row / per group of rows multiplies the planes exactly
    let two = [raw.clone(), raw].concat();
    let mut p2 = repack(GgufFormat::NVFP4, &two, 2, 64).unwrap();
    apply_nvfp4_scales(&mut p2.meta, 2, 64, &[0.125, 0.5]).unwrap();
    assert_eq!(dequant_f32(GgufFormat::NVFP4, &p2, 64, 0, 0), 6.0 * 0.5 * 0.125);
    assert_eq!(dequant_f32(GgufFormat::NVFP4, &p2, 64, 1, 25), -6.0 * 1.0 * 0.5);
    assert!(apply_nvfp4_scales(&mut p2.meta, 2, 64, &[1.0, 1.0, 1.0]).is_err());
    assert_eq!(ue4m3_to_f32(0x01), 2f32.powi(-10));
    assert_eq!(ue4m3_to_f32(0x7e), 224.0);
    assert_eq!(ue4m3_to_f32(0xb8), 0.5, "the sign bit is ignored");
}

#[test]
fn q1_q2_ptq1_known_blocks() {
    // Q1_0: d = 2.0 (0x4000), bit set = +d: bytes 0b0000_0101 then zeros
    let mut raw = vec![0x00, 0x40, 0b0000_0101];
    raw.extend([0u8; 15]);
    let p = repack(GgufFormat::Q1_0, &raw, 1, 128).unwrap();
    let w: Vec<f32> = (0..9).map(|k| dequant_f32(GgufFormat::Q1_0, &p, 128, 0, k)).collect();
    assert_eq!(w, [2.0, -2.0, 2.0, -2.0, -2.0, -2.0, -2.0, -2.0, -2.0]);
    // Q2_0: d = 0.5; codes 0, 1, 2, 3 in byte 0 -> -0.5, 0, 0.5, 1
    let mut raw = vec![0x00, 0x38, 0b11_10_01_00];
    raw.extend([0xffu8; 15]);
    let p = repack(GgufFormat::Q2_0, &raw, 1, 64).unwrap();
    let w: Vec<f32> = (0..5).map(|k| dequant_f32(GgufFormat::Q2_0, &p, 64, 0, k)).collect();
    assert_eq!(w, [-0.5, 0.0, 0.5, 1.0, 1.0]);
    // PTQ1_0: encoding then decoding a ternary row gives it back (d = 1)
    let row: Vec<f32> = (0..128).map(|i| [-1.0f32, 0.0, 1.0][(i * 7 + i / 5) % 3]).collect();
    let raw = crate::gguf_quant::quantize(GgufFormat::PTQ1_0, &row, None).unwrap();
    let p = repack(GgufFormat::PTQ1_0, &raw, 1, 128).unwrap();
    for (k, &x) in row.iter().enumerate() {
        assert_eq!(dequant_f32(GgufFormat::PTQ1_0, &p, 128, 0, k), x, "k {k}");
    }
}

/// `dequantize_row_*` of the GGUF reference (Homebrew ggml 1.3.0, run once offline) on 128 random blocks per type.
#[test]
fn nvfp4_and_low_bit_match_pinned_reference_dequantize() {
    for (fmt, seed, want) in [
        (GgufFormat::NVFP4, 0x01a1_0010u64, 0xf889_a3d5_cc3e_8bbbu64),
        (GgufFormat::Q1_0, 0x01a1_0011, 0x2465_bd60_7903_9c25),
        (GgufFormat::Q2_0, 0x01a1_0012, 0x8d56_f5c5_5bb5_3cd2),
        (GgufFormat::PTQ1_0, 0x01a1_0013, 0xf153_0192_c5b9_7af0),
    ] {
        let mut st = seed;
        let mut step = || {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (st >> 56) as u16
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
        let k = 2 * fmt.block_elems();
        let p = repack(fmt, &raw, 64, k).unwrap();
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for n in 0..64 {
            for kk in 0..k {
                for b in dequant_f32(fmt, &p, k, n, kk).to_le_bytes() {
                    h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
                }
            }
        }
        assert_eq!(h, want, "{fmt:?}");
    }
}
