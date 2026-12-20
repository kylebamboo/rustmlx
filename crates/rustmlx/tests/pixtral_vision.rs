//! The `pixtral` projector (Mistral Small 3.1 / 4 `--mmproj`) against transformers: a random
//! 2-layer `PixtralVisionModel` + `Mistral3MultiModalProjector` (2x2 patch merger, tanh GELU),
//! written to an mmproj GGUF the way the reference converter stores it (adjacent-pair permuted
//! `attn_q` / `attn_k`), a 24x40 image, and the `[IMG_BREAK]` row after every merged row but the
//! last. Under the Exact mode GPU == CPU bit for bit.

use rustmlx::image::RgbImage;
use rustmlx::vision::VisionModel;
use rustmlx::{Device, Result};
use std::path::PathBuf;

fn fx(n: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/pixtral_tiny").join(n)
}

fn check(mmproj: &str, reference: &str, theta: f64) -> Result<()> {
    let pixels = std::fs::read(fx("image_24x40.rgb")).unwrap_or_default();
    let img = RgbImage { width: 40, height: 24, pixels };
    let raw = std::fs::read(fx(reference)).unwrap_or_default();
    let want: Vec<f32> = raw.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
    assert_eq!(want.len(), 17 * 48);
    let mut bits = Vec::new();
    for dev in [Device::Gpu, Device::Cpu] {
        let vm = VisionModel::load(fx(mmproj), dev)?;
        assert_eq!(vm.config.rope_theta, theta);
        let e = vm.encode_sized(&img)?;
        // 3 rows of 5 merged tokens plus 2 break rows
        assert_eq!(e.embeds.shape(), [17, 48]);
        assert_eq!(e.n_tokens(), 17);
        assert_eq!(vm.config.tokens_for(40, 24), 17);
        let got = e.embeds.to_vec()?;
        let d = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let m = want.iter().fold(0.0f32, |m, b| m.max(b.abs()));
        assert!(d <= 1e-4 * m.max(1.0), "{dev:?}: max |diff| {d} (max |row value| {m})");
        bits.push(got.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
    }
    assert_eq!(bits[0], bits[1], "GPU != CPU");
    Ok(())
}

#[test]
fn tiny_pixtral_matches_transformers_and_gpu_equals_cpu() -> Result<()> {
    check("mmproj.gguf", "ref.bin", 10_000.0)
}

/// `clip.vision.rope_theta` is read (a tower with base 5000 matches transformers with base 5000, and
/// differs from the default-base reference).
#[test]
fn pixtral_reads_the_vision_rope_theta_from_the_mmproj() -> Result<()> {
    check("mmproj_theta5000.gguf", "ref_theta5000.bin", 5_000.0)?;
    assert_ne!(std::fs::read(fx("ref.bin")).unwrap_or_default(), std::fs::read(fx("ref_theta5000.bin")).unwrap_or_default());
    Ok(())
}
