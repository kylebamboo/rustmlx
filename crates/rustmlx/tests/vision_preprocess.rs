//! Vision preprocessing (docs/VISION.md §3): token grids equal the reference server's for
//! every aspect ratio and size class, and the resampler is Pillow's, byte for byte.

use rustmlx::image;
use rustmlx::vision::preprocess::{normalize_planar, resize, target_size, Filter, SizeRule};
use std::path::PathBuf;

const QWEN: SizeRule = SizeRule { align: 32, min_pixels: 8 * 1024, max_pixels: 46 * 46 * 1024, round_half_even: true };
const GEMMA: SizeRule = SizeRule { align: 48, min_pixels: 70 * 2304, max_pixels: 280 * 2304, round_half_even: false };

fn fnv1a64(b: &[u8]) -> u64 {
    b.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &x| (h ^ x as u64).wrapping_mul(0x0100_0000_01b3))
}

/// `(w, h)` -> the reference's merged-token grid (Qwen: `nx x ny`) and Gemma 4 token count,
/// read from the reference binary's tokenizer output for images of these sizes.
type Grid = ((usize, usize), (usize, usize), usize);
const GRIDS: &[Grid] = &[
    ((4000, 3000), (53, 39), 266),
    ((10, 1000), (1, 31), 84),
    ((1000, 10), (31, 1), 84),
    ((3, 3), (3, 3), 81),
    ((1, 1), (3, 3), 81),
    ((512, 512), (16, 16), 121),
    ((1920, 1080), (60, 34), 264),
    ((333, 777), (10, 24), 112),
    ((48, 48), (3, 3), 81),
    ((1500, 50), (47, 2), 92),
    ((67, 45), (4, 3), 77),
    ((640, 488), (20, 15), 0),
    ((800, 450), (25, 14), 0),
];

#[test]
fn token_grids_match_reference() {
    for &((w, h), (nx, ny), gemma_tokens) in GRIDS {
        let (tw, th) = target_size(w, h, &QWEN).unwrap_or((0, 0));
        assert_eq!((tw / 32, th / 32), (nx, ny), "qwen {w}x{h} -> {tw}x{th}");
        if gemma_tokens > 0 {
            let (gw, gh) = target_size(w, h, &GEMMA).unwrap_or((0, 0));
            assert_eq!((gw / 48) * (gh / 48), gemma_tokens, "gemma {w}x{h} -> {gw}x{gh}");
        }
    }
}

#[test]
fn half_way_sizes_round_as_the_reference() {
    // Qwen rounds half to even (48/32 = 1.5 -> 2, 80/32 = 2.5 -> 2); Gemma 4 half away (120/48 = 2.5 -> 3)
    let big = SizeRule { min_pixels: 0, max_pixels: 0, ..QWEN };
    assert_eq!(target_size(48, 80, &big).ok(), Some((64, 64)));
    assert_eq!(target_size(80, 80, &big).ok(), Some((64, 64)));
    let g = SizeRule { min_pixels: 0, max_pixels: 0, ..GEMMA };
    assert_eq!(target_size(72, 120, &g).ok(), Some((96, 144)));
    assert!(target_size(0, 5, &QWEN).is_err());
}

/// Hashes of Pillow's `Image.resize(size, BICUBIC / BILINEAR / LANCZOS)` of `p_rgb.png` (67 x 45).
#[test]
fn resize_is_pillow_byte_for_byte() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/images");
    let img = image::decode(&std::fs::read(dir.join("p_rgb.png")).unwrap_or_default()).unwrap_or_else(|e| panic!("{e}"));
    let cases = [
        (128, 96, Filter::Bicubic, 0xc14b_1953_c515_c50bu64),
        (32, 32, Filter::Bicubic, 0xbd6f_6288_dbb4_4f65),
        (67, 96, Filter::Bicubic, 0xbbce_f65d_028c_194c),
        (50, 70, Filter::Bilinear, 0x620b_c4bb_e472_5877),
        // Pillow 13.0.0 `LANCZOS` (the Muse Glimmer 1.5 projector's filter)
        (128, 96, Filter::Lanczos, 0x60aa_eff5_6bef_397d),
        (32, 28, Filter::Lanczos, 0xbab1_96ea_7b10_c55a),
        (67, 96, Filter::Lanczos, 0xb5b8_d5d5_bc03_9f8f),
        (28, 28, Filter::Lanczos, 0x76f3_e5b1_60b2_f2dd),
    ];
    for (w, h, f, want) in cases {
        let r = resize(&img, w, h, f).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!((r.width as usize, r.height as usize), (w, h));
        assert_eq!(fnv1a64(&r.pixels), want, "{w}x{h} {f:?}");
    }
    let same = resize(&img, 67, 45, Filter::Bicubic).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(same.pixels, img.pixels, "an unchanged size is a copy");
}

#[test]
fn normalisation_is_u8_over_255_then_mean_std() {
    let img = image::RgbImage { width: 2, height: 1, pixels: vec![0, 128, 255, 51, 102, 204] };
    let p = normalize_planar(&img, [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]);
    let f = |u: u8| (u as f32 / 255.0 - 0.5) / 0.5;
    assert_eq!(p, vec![f(0), f(51), f(128), f(102), f(255), f(204)]);
}

fn qwen_store() -> rustmlx::vision::media::MediaStore {
    use rustmlx::vision::{ProjectorKind, VisionConfig};
    let cfg = VisionConfig {
        kind: ProjectorKind::Qwen3Vl,
        patch_size: 16,
        n_embd: 1152,
        n_head: 16,
        n_ff: 4304,
        n_layer: 27,
        eps: 1e-6,
        projection_dim: 2048,
        mean: [0.5; 3],
        std: [0.5; 3],
        n_merge: 2,
        rope_theta: 10_000.0,
        size: QWEN,
        filter: Filter::Bicubic,
    };
    rustmlx::vision::media::MediaStore::with_config(1, 1 << 20, cfg)
}

/// A Pixtral image's token count includes an `[IMG_BREAK]` after every row but the last, while
/// `--image-max-tokens` counts merged patches: a capped image has `rows - 1` more tokens than the cap.
#[test]
fn pixtral_token_counts_include_the_break_rows() {
    use rustmlx::vision::{ProjectorKind, VisionConfig};
    let cfg = VisionConfig {
        kind: ProjectorKind::Pixtral,
        patch_size: 14,
        n_embd: 1024,
        n_head: 16,
        n_ff: 4096,
        n_layer: 24,
        eps: 1e-5,
        projection_dim: 4096,
        mean: [0.5; 3],
        std: [0.5; 3],
        n_merge: 2,
        rope_theta: 10_000.0,
        size: rustmlx::vision::preprocess::SizeRule { align: 28, min_pixels: 8 * 784, max_pixels: 1024 * 784, round_half_even: false },
        filter: Filter::Bilinear,
    };
    assert_eq!(cfg.tokens_for(28 * 5, 28 * 3), 5 * 3 + 2);
    let store = rustmlx::vision::media::MediaStore::with_config(1, 1 << 20, cfg);
    let mut huge = fixture("j_420.jpg");
    let sof = huge.windows(2).position(|w| w == [0xff, 0xc0]).unwrap_or(0);
    assert!(sof > 0);
    huge[sof + 5..sof + 9].copy_from_slice(&[0x16, 0xa0, 0x16, 0xa0]); // 5792 x 5792
    assert_eq!(store.plan(&huge).ok(), Some(32 * 32 + 31), "1024 merged patches in 32 rows, 31 breaks");
}

fn fixture(name: &str) -> Vec<u8> {
    std::fs::read(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/images").join(name)).unwrap_or_default()
}

/// A prepared image keeps only its projector-size copy, not the decoded file.
#[test]
fn prepared_images_keep_the_resized_copy_only() {
    let store = qwen_store();
    let (p, ids) = store.prepare(&fixture("p_rgb.png")).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!((p.image.width, p.image.height), (128, 96), "67x45 is resized to its 4x3-token grid");
    assert_eq!(ids.len(), 12);
}

/// WebP goes through the same media path as every other format: a lossless WebP of an image is
/// prepared to exactly the pixels of its PNG, a lossy one gets the same token plan.
#[test]
fn webp_images_take_the_png_media_path() {
    let store = qwen_store();
    let (png, ids) = store.prepare(&fixture("p_rgb.png")).unwrap_or_else(|e| panic!("{e}"));
    let (lossless, lids) = store.prepare(&fixture("webp/ll_p_rgb_67x45.webp")).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(lossless.image, png.image, "lossless WebP must reproduce the PNG pixels");
    assert_eq!(lids.len(), ids.len());
    let lossy = fixture("webp/ly_p_rgb_67x45.webp");
    assert_eq!(store.plan(&lossy).ok(), Some(12));
    let (p, _) = store.prepare(&lossy).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!((p.image.width, p.image.height), (128, 96));
}

/// The token budget is checked from the headers before any pixel is decoded, and a request
/// carries at most MAX_IMAGES_PER_REQUEST images.
#[test]
fn image_budgets_are_checked_from_headers() {
    let store = qwen_store();
    let mut huge = fixture("j_420.jpg");
    let sof = huge.windows(2).position(|w| w == [0xff, 0xc0]).unwrap_or(0);
    assert!(sof > 0);
    huge[sof + 5..sof + 9].copy_from_slice(&[0x16, 0xa0, 0x16, 0xa0]); // 5792 x 5792
    assert_eq!(rustmlx::image::dimensions(&huge).ok(), Some((5792, 5792)));
    assert_eq!(store.plan(&huge).ok(), Some(46 * 46), "capped at the default 2116 tokens");
    let e = rustmlx::serve::media::prepare(&store, &[huge.clone(), huge], 3000).err().map(|e| e.to_string()).unwrap_or_default();
    assert!(e.contains("more than 3000 tokens"), "{e}");
    let many = vec![fixture("p_rgb.png"); rustmlx::serve::media::MAX_IMAGES_PER_REQUEST + 1];
    let e = rustmlx::serve::media::prepare(&store, &many, 1 << 20).err().map(|e| e.to_string()).unwrap_or_default();
    assert!(e.contains("images in one request"), "{e}");
    for f in ["p_rgb.png", "g.gif", "b24.bmp", "jp_420.jpg"] {
        let b = fixture(f);
        let im = rustmlx::image::decode(&b).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(rustmlx::image::dimensions(&b).ok(), Some((im.width as usize, im.height as usize)), "{f}");
    }
}
