//! The GGUF encoder against llama.cpp's own reference quantisers, called through
//! `scripts/ggml_quant_harness.c` linked to the installed ggml-base library (ignored; set
//! `RUSTMLX_GGML_QUANT_HARNESS` to the built harness binary). Measured, not contractual: see
//! docs/QUANTIZE.md.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use reference::gguf::GgufFormat;
use reference::gguf_quant::quantize;
use reference::rng::Rng;
use std::process::Command;

/// Rows (256 values each) from many distributions: Gaussian-like, uniform, heavy-tailed,
/// tiny and huge scales, one-signed, sparse, constant, f16-valued and bf16-valued.
pub fn corpus(seed: u64, rows: usize) -> Vec<f32> {
    let mut r = Rng::new(seed);
    let mut out = Vec::with_capacity(rows * 256);
    for i in 0..rows {
        let kind = i % 12;
        let scale = [1e-3f32, 0.02, 0.1, 1.0, 37.0, 3e-5][(i / 12) % 6];
        for k in 0..256 {
            let g = r.uniform(-1.0, 1.0) + r.uniform(-1.0, 1.0) + r.uniform(-1.0, 1.0) + r.uniform(-1.0, 1.0);
            let u = r.uniform(-1.0, 1.0);
            let v = match kind {
                0 => g,
                1 => u,
                2 => if r.next_u32().is_multiple_of(64) { g * 30.0 } else { g },
                3 => g.abs(),
                4 => -g.abs() - 0.5,
                5 => if r.next_u32().is_multiple_of(4) { g } else { 0.0 },
                6 => if (k / 32) % 2 == 0 { 0.25 } else { -1.5 },
                7 => reference::fp::f16_to_f32(reference::fp::f32_to_f16(g)),
                8 => reference::fp::bf16_to_f32(reference::fp::f32_to_bf16(g)),
                9 => g + 3.0,
                10 => if k % 16 == 0 { g * 100.0 } else { g * 1e-3 },
                _ => (g * 4.0).round() / 4.0,
            };
            out.push(v * scale);
        }
    }
    out
}

fn ggml(harness: &str, ty: &str, x: &[f32]) -> Vec<u8> {
    let dir = std::env::temp_dir().join(format!("rustmlx-quant-harness-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (fin, fout) = (dir.join("in.f32"), dir.join(format!("out.{ty}")));
    std::fs::write(&fin, x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    let st = Command::new(harness).arg(ty).arg(&fin).arg(&fout).status().unwrap();
    assert!(st.success(), "harness failed");
    std::fs::read(&fout).unwrap()
}

#[test]
#[ignore = "needs RUSTMLX_GGML_QUANT_HARNESS (scripts/ggml_quant_harness.c built against ggml-base)"]
fn encoder_matches_ggml_reference_quantisers() {
    let harness = std::env::var("RUSTMLX_GGML_QUANT_HARNESS").expect("set RUSTMLX_GGML_QUANT_HARNESS");
    let x = corpus(7, 12 * 6 * 40); // 2880 super-blocks
    let mut failed = vec![];
    for (fmt, ty) in [(GgufFormat::Q8_0, "q8_0"), (GgufFormat::Q4K, "q4_K"), (GgufFormat::Q6K, "q6_K")] {
        let ours = quantize(fmt, &x, None).unwrap();
        let theirs = ggml(&harness, ty, &x);
        assert_eq!(ours.len(), theirs.len());
        let bb = fmt.block_bytes();
        let diff: Vec<usize> = (0..ours.len() / bb).filter(|&b| ours[b * bb..(b + 1) * bb] != theirs[b * bb..(b + 1) * bb]).collect();
        println!("{ty}: {} of {} blocks differ (first: {:?})", diff.len(), ours.len() / bb, diff.iter().take(8).collect::<Vec<_>>());
        if !diff.is_empty() {
            failed.push(ty);
        }
    }
    assert!(failed.is_empty(), "differ: {failed:?}");
}

fn fnv1a(b: &[u8]) -> u64 {
    b.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &x| (h ^ x as u64).wrapping_mul(0x0000_0100_0000_01b3))
}

/// The encoder's bytes on the corpus of `encoder_matches_ggml_reference_quantisers`, pinned
/// as hashes. The pinned values are llama.cpp's own output (that ignored test found 0 differing
/// blocks), so this keeps the measured agreement as an always-on regression test.
#[test]
fn encoder_bytes_are_pinned() {
    let x = corpus(7, 12 * 6 * 40);
    let got: Vec<(&str, u64)> = [(GgufFormat::Q8_0, "q8_0"), (GgufFormat::Q4K, "q4_K"), (GgufFormat::Q6K, "q6_K")]
        .into_iter()
        .map(|(f, n)| (n, fnv1a(&quantize(f, &x, None).unwrap())))
        .collect();
    println!("{got:x?}");
    assert_eq!(got, PINNED);
}

const PINNED: [(&str, u64); 3] = [("q8_0", 0xc537_c1cb_052c_bd8d), ("q4_K", 0x97e7_258a_c814_becd), ("q6_K", 0xd8e8_8326_1003_2378)];
