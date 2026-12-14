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

/// Raw Q6_K block whose element e has the 6-bit q(e) (llama.cpp's byte layout, built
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
    assert_eq!((p.qs.len(), p.meta.len()), (32, Q6K_META));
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
fn plane_sizes_and_ids() {
    for f in GgufFormat::ALL {
        let k = f.block_elems();
        let p = repack(f, &vec![0xa5; f.block_bytes()], 1, k).unwrap();
        assert_eq!((p.qs.len(), p.meta.len()), (k / f.per_word(), f.meta_per_row(k)), "{f:?}");
        let pad = match f {
            GgufFormat::IQ2XXS => 6,
            GgufFormat::Q5_0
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
