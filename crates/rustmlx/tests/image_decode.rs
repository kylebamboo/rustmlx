//! Image decoding (docs/VISION.md §2): every fixture decodes to exactly the RGB bytes the
//! reference server's decoder produces (hashes in `fixtures/images/expected.txt`, measured
//! with the reference binary), unsupported formats are refused by name, and corrupt input is an
//! error, never a panic.

use reference::rng::Rng;
use rustmlx::image::{self, Format};
use rustmlx::Error;
use std::path::PathBuf;

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/images")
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

#[test]
fn fixtures_match_reference_pixels() {
    let exp = expected();
    assert!(exp.len() >= 100, "fixture manifest missing ({} entries)", exp.len());
    let mut bad = Vec::new();
    for (name, w, h, hash) in &exp {
        let bytes = std::fs::read(dir().join(name)).unwrap_or_default();
        match image::decode(&bytes) {
            Ok(im) if im.width == *w && im.height == *h && fnv1a64(&im.pixels) == *hash => {}
            Ok(im) => bad.push(format!("{name}: got {}x{} {:016x}, want {w}x{h} {hash:016x}", im.width, im.height, fnv1a64(&im.pixels))),
            Err(e) => bad.push(format!("{name}: {e}")),
        }
    }
    assert!(bad.is_empty(), "{} of {} fixtures differ from the reference:\n{}", bad.len(), exp.len(), bad.join("\n"));
}

#[test]
fn formats_are_detected_and_out_of_scope_ones_refused_by_name() {
    let tga = {
        let mut b = vec![0u8; 18 + 3];
        b[2] = 2; // true-colour
        b[12] = 1;
        b[14] = 1;
        b[16] = 24;
        b
    };
    let mut pic = vec![0u8; 100];
    pic[..4].copy_from_slice(b"\x53\x80\xf6\x34");
    pic[88..92].copy_from_slice(b"PICT");
    let cases: Vec<(Vec<u8>, Format, &str)> = vec![
        (b"8BPS\x00\x01rest".to_vec(), Format::Psd, "PSD"),
        (b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n".to_vec(), Format::Hdr, "HDR"),
        (b"#?RGBE\n".to_vec(), Format::Hdr, "HDR"),
        (pic, Format::Pic, "PIC"),
        (b"P6\n1 1\n255\n\x00\x00\x00".to_vec(), Format::Pnm, "PNM"),
        (b"P5\n1 1\n255\n\x00".to_vec(), Format::Pnm, "PNM"),
        (tga, Format::Tga, "TGA"),
    ];
    for (b, f, name) in cases {
        assert_eq!(image::detect(&b), f, "{name}");
        match image::decode(&b) {
            Err(Error::Unsupported(m)) => assert!(m.contains(name), "{name}: {m}"),
            other => panic!("{name}: expected Unsupported, got {other:?}"),
        }
    }
    assert_eq!(image::detect(b"RIFF\0\0\0\0WEBPVP8 "), Format::WebP);
    assert!(matches!(image::decode(b"hello world, not an image"), Err(Error::Unsupported(m)) if m.contains("unsupported image format")));
    assert!(matches!(image::decode(b""), Err(Error::Unsupported(_))));
}

#[test]
fn size_limit_is_checked_before_allocation() {
    let png = std::fs::read(dir().join("p_rgb.png")).unwrap_or_default();
    // 67 x 45 = 3015 pixels
    assert!(image::decode_with_limit(&png, 3015).is_ok());
    assert!(matches!(image::decode_with_limit(&png, 3014), Err(Error::InvalidArgument(_))));
    // a JPEG header claiming 65535 x 65535 fails on the limit, not on memory
    let mut jpg = std::fs::read(dir().join("j_420.jpg")).unwrap_or_default();
    let sof = jpg.windows(2).position(|w| w == [0xff, 0xc0]).unwrap_or(0);
    assert!(sof > 0);
    jpg[sof + 5..sof + 9].copy_from_slice(&[0xff, 0xff, 0xff, 0xff]);
    assert!(matches!(image::decode(&jpg), Err(Error::InvalidArgument(_))));
}

/// Random corruption of every fixture kind: each result is Ok or Err, nothing panics, and the
/// pixel limit keeps corrupted headers from allocating large images.
#[test]
fn random_corruptions_never_panic() {
    let names = ["j_420.jpg", "jp_420.jpg", "jp_422.jpg", "x_jp_rst.jpg", "j_cmyk.jpg", "p_rgb.png", "p_adam7.png", "p_pal.png", "g.gif", "x_g_inter.gif", "b24.bmp", "b8.bmp", "x_b565.bmp"];
    let mut r = Rng::new(2026);
    let mut errs = 0usize;
    let mut total = 0usize;
    for name in names {
        let good = std::fs::read(dir().join(name)).unwrap_or_default();
        assert!(!good.is_empty(), "{name}");
        for i in 0..1500 {
            let mut b = good.clone();
            for _ in 0..1 + (r.next_u32() % 4) {
                let at = (r.next_u32() as usize) % b.len();
                match i % 3 {
                    0 => b[at] = r.next_u32() as u8,
                    1 if at + 2 <= b.len() => b[at..at + 2].copy_from_slice(&(r.next_u32() as u16).to_be_bytes()),
                    _ => b[at] ^= 1 << (r.next_u32() % 8),
                }
            }
            if r.next_u32().is_multiple_of(6) {
                b.truncate((r.next_u32() as usize) % b.len());
            }
            total += 1;
            errs += image::decode_with_limit(&b, 1 << 16).is_err() as usize;
        }
    }
    // JPEG data errors are tolerated by design (missing bits read as zeros), so only a share fail
    assert!(errs > total / 10, "{errs} of {total} corrupted inputs were rejected");
}
