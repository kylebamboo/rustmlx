//! WebP decoding (docs/VISION.md §2): lossless and lossy fixtures decode to exactly libwebp's
//! RGB bytes (hashes in `fixtures/images/webp/expected.txt`, measured with `dwebp -nodither`),
//! the container is validated (animation refused, canvas / size checks, unknown chunks skipped),
//! the pixel limit is checked before allocation, and corrupt input is an error, never a panic.

use reference::rng::Rng;
use rustmlx::image::{self, Format};
use rustmlx::Error;
use std::path::PathBuf;

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/images/webp")
}

fn fnv1a64(b: &[u8]) -> u64 {
    b.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &x| (h ^ x as u64).wrapping_mul(0x0100_0000_01b3))
}

fn expected() -> Vec<(String, u32, u32, u64)> {
    let txt = std::fs::read_to_string(dir().join("expected.txt")).unwrap_or_default();
    txt.lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
        .filter_map(|l| {
            let f: Vec<&str> = l.split_whitespace().collect();
            Some((f[0].to_string(), f[1].parse().ok()?, f[2].parse().ok()?, u64::from_str_radix(f[3], 16).ok()?))
        })
        .collect()
}

fn read(name: &str) -> Vec<u8> {
    std::fs::read(dir().join(name)).unwrap_or_default()
}

/// A RIFF/WEBP file made of `(fourcc, payload)` chunks (payloads padded to even size).
fn riff(chunks: &[(&[u8; 4], Vec<u8>)]) -> Vec<u8> {
    let mut body = b"WEBP".to_vec();
    for (id, d) in chunks {
        body.extend_from_slice(*id);
        body.extend_from_slice(&(d.len() as u32).to_le_bytes());
        body.extend_from_slice(d);
        if d.len() % 2 == 1 {
            body.push(0);
        }
    }
    let mut out = b"RIFF".to_vec();
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend_from_slice(&body);
    out
}

/// The payload of the first `VP8 ` / `VP8L` chunk of a simple-format file.
fn payload(file: &[u8]) -> (bool, Vec<u8>) {
    let n = u32::from_le_bytes([file[16], file[17], file[18], file[19]]) as usize;
    (&file[12..16] == b"VP8L", file[20..20 + n].to_vec())
}

fn vp8x(flags: u8, w: usize, h: usize) -> Vec<u8> {
    let mut d = vec![flags, 0, 0, 0];
    d.extend_from_slice(&((w - 1) as u32).to_le_bytes()[..3]);
    d.extend_from_slice(&((h - 1) as u32).to_le_bytes()[..3]);
    d
}

#[test]
fn fixtures_match_libwebp_pixels() {
    let exp = expected();
    assert!(exp.len() >= 30, "fixture manifest missing ({} entries)", exp.len());
    let mut bad = Vec::new();
    for (name, w, h, hash) in &exp {
        let bytes = read(name);
        assert_eq!(image::detect(&bytes), Format::WebP, "{name}");
        match image::decode(&bytes) {
            Ok(im) if im.width == *w && im.height == *h && fnv1a64(&im.pixels) == *hash => {}
            Ok(im) => bad.push(format!("{name}: got {}x{} {:016x}, want {w}x{h} {hash:016x}", im.width, im.height, fnv1a64(&im.pixels))),
            Err(e) => bad.push(format!("{name}: {e}")),
        }
        assert_eq!(image::dimensions(&bytes).ok(), Some((*w as usize, *h as usize)), "{name}");
    }
    assert!(bad.is_empty(), "{} of {} fixtures differ from libwebp:\n{}", bad.len(), exp.len(), bad.join("\n"));
}

#[test]
fn extended_container_is_parsed_and_animation_refused() {
    let plain = read("ll_photo_67x45.webp");
    let (lossless, data) = payload(&plain);
    assert!(lossless);
    let want = image::decode(&plain).expect("plain file decodes");
    // VP8X with an ICC profile and an unknown chunk before the image: same pixels
    let wrapped = riff(&[(b"VP8X", vp8x(0x30, 67, 45)), (b"ICCP", vec![1, 2, 3]), (b"ZZZZ", vec![9; 4]), (b"VP8L", data.clone())]);
    assert_eq!(image::decode(&wrapped).expect("wrapped file decodes"), want);
    // a canvas that differs from the image is corrupt
    let bad_canvas = riff(&[(b"VP8X", vp8x(0, 68, 45)), (b"VP8L", data.clone())]);
    assert!(matches!(image::decode(&bad_canvas), Err(Error::Format(_))));
    // animation (flag or ANIM / ANMF chunks) is refused with a clear error
    for file in [riff(&[(b"VP8X", vp8x(0x02, 67, 45)), (b"VP8L", data.clone())]), riff(&[(b"VP8X", vp8x(0, 67, 45)), (b"ANIM", vec![0; 6]), (b"ANMF", vec![0; 16])])] {
        match image::decode(&file) {
            Err(Error::Unsupported(m)) => assert!(m.contains("animated"), "{m}"),
            other => panic!("expected an animation refusal, got {other:?}"),
        }
    }
    // a RIFF size beyond the file is tolerated while the image chunk is intact
    let mut long = plain.clone();
    long[4..8].copy_from_slice(&(plain.len() as u32 + 100).to_le_bytes());
    assert_eq!(image::decode(&long).expect("oversized RIFF size is clamped"), want);
    // a file without image data, a short header
    // and a non-key frame reports the same error from dimensions() as from decode()
    let (_, mut lossy) = payload(&read("ly_q75_67x45.webp"));
    lossy[0] |= 1;
    let f = riff(&[(b"VP8 ", lossy)]);
    assert!(matches!(image::dimensions(&f), Err(Error::Unsupported(_))));
    assert!(matches!(image::decode(&f), Err(Error::Unsupported(_))));
    assert!(matches!(image::decode(&riff(&[(b"EXIF", vec![0; 8])])), Err(Error::Format(_))));
    assert!(matches!(image::decode(b"RIFF\x04\0\0\0WEBP"), Err(Error::Format(_))));
}

#[test]
fn size_limit_is_checked_before_allocation() {
    let f = read("ll_photo_67x45.webp");
    assert!(image::decode_with_limit(&f, 3015).is_ok());
    assert!(matches!(image::decode_with_limit(&f, 3014), Err(Error::InvalidArgument(_))));
    // a lossless header claiming 16384 x 16384 fails on the limit, not on memory
    let mut bomb = payload(&f).1;
    let ver = (bomb[4] as u32 & 0xe0) << 24;
    bomb[1..5].copy_from_slice(&((16383u32 | (16383 << 14)) | ver).to_le_bytes());
    assert!(matches!(image::decode(&riff(&[(b"VP8L", bomb)])), Err(Error::InvalidArgument(_))));
    // so does a lossy key-frame header claiming 16383 x 16383
    let mut lossy = vec![0x10, 0, 0, 0x9d, 0x01, 0x2a, 0xff, 0x3f, 0xff, 0x3f];
    lossy.extend_from_slice(&[0; 32]);
    assert!(matches!(image::decode(&riff(&[(b"VP8 ", lossy)])), Err(Error::InvalidArgument(_))));
}

/// LSB-first bit writer for hand-made VP8L streams.
struct BitW {
    bytes: Vec<u8>,
    n: usize,
}

impl BitW {
    fn put(&mut self, v: u32, bits: usize) {
        for i in 0..bits {
            if self.n.is_multiple_of(8) {
                self.bytes.push(0);
            }
            if (v >> i) & 1 == 1 {
                let last = self.bytes.len() - 1;
                self.bytes[last] |= 1 << (self.n % 8);
            }
            self.n += 1;
        }
    }
    /// A simple one-symbol prefix code (a zero-bit code).
    fn one_symbol(&mut self, sym: u32) {
        self.put(1, 1);
        self.put(0, 1);
        if sym < 2 {
            self.put(0, 1);
            self.put(sym, 1);
        } else {
            self.put(1, 1);
            self.put(sym, 8);
        }
    }
}

/// A 64x64 lossless file whose meta image names prefix group 65535, so the stream carries 65 536
/// groups of five codes each (about 160 KB) but uses only one: the decoder must validate the
/// unused ones cheaply instead of building about 8 KB of tables for each of them.
#[test]
fn many_prefix_groups_cost_in_proportion_to_their_use() {
    let mut w = BitW { bytes: vec![0x2f], n: 8 };
    w.put(63, 14);
    w.put(63, 14);
    w.put(0, 4); // alpha hint, version
    w.put(0, 1); // no transform
    w.put(0, 1); // no colour cache
    w.put(1, 1); // meta prefix image
    w.put(0, 3); // 4-pixel tiles: a 16 x 16 meta image
    w.put(0, 1); // meta image: no colour cache
    for sym in [255, 255, 0, 0, 0] {
        w.one_symbol(sym); // every meta pixel is red 0xff, green 0xff: group 65535
    }
    for _ in 0..65536 * 5 {
        w.one_symbol(0);
    }
    let file = riff(&[(b"VP8L", w.bytes)]);
    assert!(file.len() > 150_000, "{}", file.len());
    let t = std::time::Instant::now();
    let im = image::decode(&file).expect("a valid file with many unused groups decodes");
    assert_eq!((im.width, im.height), (64, 64));
    assert!(im.pixels.iter().all(|&b| b == 0));
    let took = t.elapsed();
    assert!(took.as_secs_f64() < 0.25, "decoding took {took:?} (about 8 ms expected, 480 ms with per-group tables)");
    // and the same file truncated inside the group list is refused, also quickly
    let t = std::time::Instant::now();
    assert!(image::decode(&file[..file.len() / 2]).is_err());
    assert!(t.elapsed().as_secs_f64() < 2.0);
}

#[test]
fn every_truncation_of_a_fixture_is_an_error() {
    for name in ["ll_photo_67x45.webp", "ll_pal16_35x12.webp", "ll_alpha_67x45.webp", "ly_q75_67x45.webp", "vpx_4parts_64x96.webp", "ly_alpha_67x45.webp"] {
        let good = read(name);
        for cut in (0..good.len()).step_by(7) {
            assert!(image::decode(&good[..cut]).is_err(), "{name} cut at {cut}");
        }
        // with the RIFF size patched to match, the bitstream itself is short
        for cut in (21..good.len()).step_by(13) {
            let mut b = good[..cut].to_vec();
            b[4..8].copy_from_slice(&((cut - 8) as u32).to_le_bytes());
            b[16..20].copy_from_slice(&((cut - 20) as u32).to_le_bytes());
            assert!(image::decode(&b).is_err(), "{name} bitstream cut at {cut}");
        }
    }
}

#[test]
fn lossy_frames_other_than_displayable_key_frames_are_refused() {
    let good = read("ly_q75_67x45.webp");
    let (lossless, data) = payload(&good);
    assert!(!lossless);
    let wrap = |d: Vec<u8>| riff(&[(b"VP8 ", d)]);
    let mut inter = data.clone();
    inter[0] |= 1; // inter frame
    assert!(matches!(image::decode(&wrap(inter)), Err(Error::Unsupported(_)) | Err(Error::Format(_))));
    let mut hidden = data.clone();
    hidden[0] &= !0x10; // show_frame = 0
    assert!(matches!(image::decode(&wrap(hidden)), Err(Error::Unsupported(_))));
    let mut code = data.clone();
    code[3] ^= 0xff; // start code
    assert!(matches!(image::decode(&wrap(code)), Err(Error::Format(_))));
    // a partition length beyond the data
    let mut long = data;
    long[0..3].copy_from_slice(&[0x10 | 0xe0, 0xff, 0xff]);
    assert!(matches!(image::decode(&wrap(long)), Err(Error::Format(_))));
}

#[test]
fn alpha_chunks_are_skipped_not_decoded() {
    let f = read("ly_alpha_67x45.webp");
    let want = image::decode(&f).expect("fixture decodes");
    let pos = f.windows(4).position(|w| w == b"ALPH").expect("fixture has an ALPH chunk");
    let n = u32::from_le_bytes([f[pos + 4], f[pos + 5], f[pos + 6], f[pos + 7]]) as usize;
    let mut g = f.clone();
    g[pos + 8..pos + 8 + n].fill(0xa5);
    assert_eq!(image::decode(&g).expect("garbage alpha is ignored"), want);
}

/// Random corruption of every fixture: each result is Ok or Err, nothing panics, and the pixel
/// limit keeps corrupted headers from allocating large images.
#[test]
fn random_corruptions_never_panic() {
    let mut r = Rng::new(2027);
    let mut errs = 0usize;
    let mut total = 0usize;
    for (name, ..) in expected() {
        let good = read(&name);
        assert!(!good.is_empty(), "{name}");
        for i in 0..400 {
            let mut b = good.clone();
            for _ in 0..1 + (r.next_u32() % 4) {
                let at = 20 + (r.next_u32() as usize) % (b.len() - 20);
                match i % 3 {
                    0 => b[at] = r.next_u32() as u8,
                    1 if at + 2 <= b.len() => b[at..at + 2].copy_from_slice(&(r.next_u32() as u16).to_be_bytes()),
                    _ => b[at] ^= 1 << (r.next_u32() % 8),
                }
            }
            total += 1;
            errs += image::decode_with_limit(&b, 1 << 18).is_err() as usize;
        }
    }
    assert!(errs > total / 20, "{errs} of {total} corrupted inputs were rejected");
}
