//! The GGUF encoder against the GGUF reference's own quantisers, called through
//! `scripts/ggml_quant_harness.c` linked to the installed ggml-base library (ignored; set
//! `RUSTMLX_GGML_QUANT_HARNESS` to the built harness binary). Measured, not contractual: see
//! docs/QUANTIZE_MEASUREMENTS.md.
#![allow(clippy::unwrap_used, clippy::expect_used)]

#[path = "../../rustmlx/tests/support/tmp_path.rs"]
mod tmp_path;

use reference::gguf::GgufFormat;
use reference::gguf_quant::quantize;
use reference::rng::Rng;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use tmp_path::TmpPath;

/// A fresh scratch directory for one harness call, removed when dropped.
fn harness_dir(tag: &str) -> TmpPath {
    static N: AtomicU64 = AtomicU64::new(0);
    TmpPath::dir("rustmlx-quant-harness", &format!("{tag}-{}", N.fetch_add(1, Ordering::Relaxed)))
}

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
    let dir = harness_dir("plain");
    let (fin, fout) = (dir.join("in.f32"), dir.join(format!("out.{ty}")));
    std::fs::write(&fin, x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    let st = Command::new(harness).arg(ty).arg(&fin).arg(&fout).status().unwrap();
    assert!(st.success(), "harness failed");
    let out = std::fs::read(&fout).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    out
}

#[test]
#[ignore = "needs RUSTMLX_GGML_QUANT_HARNESS (scripts/ggml_quant_harness.c built against ggml-base)"]
fn encoder_matches_ggml_reference_quantisers() {
    let harness = std::env::var("RUSTMLX_GGML_QUANT_HARNESS").expect("set RUSTMLX_GGML_QUANT_HARNESS");
    let x = corpus(7, 12 * 6 * 40); // 2880 super-blocks
    let mut failed = vec![];
    for (fmt, ty) in TYPES {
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
/// as hashes. The pinned values are the GGUF reference's own output (that ignored test found 0 differing
/// blocks), so this keeps the measured agreement as an always-on regression test.
#[test]
fn encoder_bytes_are_pinned() {
    let x = corpus(7, 12 * 6 * 40);
    let got: Vec<(&str, u64)> = TYPES
        .into_iter()
        .map(|(f, n)| (n, fnv1a(&quantize(f, &x, None).unwrap())))
        .collect();
    println!("{got:x?}");
    assert_eq!(got, PINNED);
}

/// Every type the encoder writes, with the harness's name for it.
const TYPES: [(GgufFormat, &str); 11] = [
    (GgufFormat::Q8_0, "q8_0"),
    (GgufFormat::Q4K, "q4_K"),
    (GgufFormat::Q6K, "q6_K"),
    (GgufFormat::Q5_0, "q5_0"),
    (GgufFormat::Q5K, "q5_K"),
    (GgufFormat::Q4_0, "q4_0"),
    (GgufFormat::Q5_1, "q5_1"),
    (GgufFormat::Q3K, "q3_K"),
    (GgufFormat::Q2K, "q2_K"),
    (GgufFormat::IQ4NL, "iq4_nl"),
    (GgufFormat::IQ4XS, "iq4_xs"),
];

const PINNED: [(&str, u64); 11] = [
    ("q8_0", 0xc537_c1cb_052c_bd8d),
    ("q4_K", 0x97e7_258a_c814_becd),
    ("q6_K", 0xd8e8_8326_1003_2378),
    ("q5_0", 0x35be_e43b_a0ca_de97),
    ("q5_K", 0x8bb8_a719_9974_ce94),
    ("q4_0", 0xe802_f30e_3694_210a),
    ("q5_1", 0xc49e_65ae_12e8_4dd6),
    ("q3_K", 0x99f3_17de_76d3_2853),
    ("q2_K", 0x8e5f_88c1_fc35_8531),
    ("iq4_nl", 0xa1e7_eb9e_cdf4_b9ee),
    ("iq4_xs", 0xe1a4_7356_3664_b3ef),
];

// ---- the weighted (imatrix) path ----------------------------------------------------------

/// Row length of the weighted corpus: 4 super-blocks per row, so a weight vector covers a row
/// the way the reference quantiser's imatrix covers a tensor row.
const N_PER_ROW: usize = 1024;

/// Per-column importance weights (one per value of a row), of several shapes: imatrix-like
/// (mean squared activations spread over decades, with dead columns), uniform, one dominant
/// column per sub-block, steep ramps, and tiny or huge magnitudes. Every value is finite and
/// >= 0, and products with the corpus stay clear of f32 subnormals.
pub fn weight_sets() -> Vec<(&'static str, Vec<f32>)> {
    let mut r = Rng::new(99);
    let mut sets = vec![];
    let imat: Vec<f32> = (0..N_PER_ROW)
        .map(|c| {
            let u = r.uniform(-1.0, 1.0) + r.uniform(-1.0, 1.0);
            if c % 97 == 5 { 0.0 } else { (u * 4.0).exp() * 1e-2 }
        })
        .collect();
    sets.push(("imatrix-like", imat));
    sets.push(("uniform", vec![1.0; N_PER_ROW]));
    sets.push(("spike", (0..N_PER_ROW).map(|c| if c % 32 == 3 { 1000.0 } else { 0.5 }).collect()));
    sets.push(("ramp", (0..N_PER_ROW).map(|c| ((c % 256) as f32 + 1.0).powi(2)).collect()));
    sets.push(("tiny", (0..N_PER_ROW).map(|_| r.uniform(1e-6, 1e-4)).collect()));
    sets.push(("huge", (0..N_PER_ROW).map(|_| r.uniform(1e3, 1e6)).collect()));
    sets.push(("sparse", (0..N_PER_ROW).map(|c| if c % 5 == 0 { r.uniform(0.0, 2.0) } else { 0.0 }).collect()));
    sets
}

fn ggml_weighted(harness: &str, ty: &str, x: &[f32], w: &[f32]) -> Vec<u8> {
    let dir = harness_dir("w");
    let (fin, fw, fout) = (dir.join("in.f32"), dir.join("w.f32"), dir.join(format!("out.{ty}")));
    std::fs::write(&fin, x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    std::fs::write(&fw, w.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    let st = Command::new(harness).arg(ty).arg(&fin).arg(&fout).arg(&fw).arg(N_PER_ROW.to_string()).status().unwrap();
    assert!(st.success(), "harness failed");
    let out = std::fs::read(&fout).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    out
}

const WEIGHTED: [(GgufFormat, &str); 11] = TYPES;

/// Our weighted encoding of `x` (rows of N_PER_ROW) with one row's weights `w`: row by row, as
/// the reference quantiser calls `quantize_<type>` (weighted Q5_0's `sigma2` is per row).
fn ours_weighted(fmt: GgufFormat, x: &[f32], w: &[f32]) -> Vec<u8> {
    x.chunks(w.len()).flat_map(|r| quantize(fmt, r, Some(w)).unwrap()).collect()
}

#[test]
#[ignore = "needs RUSTMLX_GGML_QUANT_HARNESS (scripts/ggml_quant_harness.c built against ggml-base)"]
fn weighted_encoder_matches_ggml_quantisers() {
    let harness = std::env::var("RUSTMLX_GGML_QUANT_HARNESS").expect("set RUSTMLX_GGML_QUANT_HARNESS");
    let x = corpus(7, 12 * 6 * 40);
    let mut failed = vec![];
    for (set, w) in weight_sets() {
        for (fmt, ty) in WEIGHTED {
            let ours = ours_weighted(fmt, &x, &w);
            let theirs = ggml_weighted(&harness, ty, &x, &w);
            assert_eq!(ours.len(), theirs.len());
            let bb = fmt.block_bytes();
            let diff: Vec<usize> = (0..ours.len() / bb).filter(|&b| ours[b * bb..(b + 1) * bb] != theirs[b * bb..(b + 1) * bb]).collect();
            println!("{set:>12} {ty}: {} of {} blocks differ (first: {:?})", diff.len(), ours.len() / bb, diff.iter().take(8).collect::<Vec<_>>());
            if !diff.is_empty() {
                failed.push(format!("{set}/{ty}"));
            }
        }
    }
    assert!(failed.is_empty(), "differ: {failed:?}");
}

/// The weighted encoder's bytes on `weighted_encoder_matches_ggml_quantisers`'s corpus and
/// weight sets, pinned as one hash per type (the GGUF reference's own output: that ignored test found 0
/// differing blocks).
#[test]
fn weighted_encoder_bytes_are_pinned() {
    let x = corpus(7, 12 * 6 * 40);
    let sets = weight_sets();
    let got: Vec<(&str, u64)> = WEIGHTED
        .iter()
        .map(|&(f, n)| {
            let mut h = Vec::new();
            for (_, w) in &sets {
                h.extend(fnv1a(&ours_weighted(f, &x, w)).to_le_bytes());
            }
            (n, fnv1a(&h))
        })
        .collect();
    println!("{got:x?}");
    assert_eq!(got, PINNED_WEIGHTED);
}

const PINNED_WEIGHTED: [(&str, u64); 11] = [
    ("q8_0", 0xede8_73c2_1f38_446c),
    ("q4_K", 0x8aaa_b407_8cd8_3ba6),
    ("q6_K", 0x8a69_b089_ee94_73be),
    ("q5_0", 0x38b5_6c20_91c3_defa),
    ("q5_K", 0x373c_2854_d9aa_1717),
    ("q4_0", 0x3620_5a1a_5ab2_e2b2),
    ("q5_1", 0xe34e_ae9c_a2cb_01cb),
    ("q3_K", 0x2b0b_8039_043d_6c61),
    ("q2_K", 0xc7dd_0831_ebfe_032d),
    ("iq4_nl", 0x3fed_68b6_4de2_1403),
    ("iq4_xs", 0xdc67_31e8_c608_d6ad),
];

/// A stress corpus for the GGUF reference's `make_qp_quants` (the weighted 6-bit scale codes): Q4_K
/// super-blocks whose sub-blocks are constant. A positive constant c gives make_qkx3's exact
/// `(1/(15/c), 0)` (every candidate has D = 0), a negative one `(0, -c)`, so the 8 scales, 8
/// mins and their weights `sw_j` (the per-column weights are constant within a sub-block) are
/// chosen directly. Values and weights are log-uniform over several decades, with repeats.
/// Returned as one row (x, and that row's weights).
pub fn qp_stress(seed: u64, blocks: usize) -> (Vec<f32>, Vec<f32>) {
    let mut r = Rng::new(seed);
    let (mut x, mut w) = (Vec::with_capacity(blocks * 256), Vec::with_capacity(blocks * 256));
    for b in 0..blocks {
        let spread = [0.5f32, 2.0, 6.0][b % 3];
        let mut prev = 1.0f32;
        for _ in 0..8 {
            let c = if r.next_u32().is_multiple_of(5) { prev } else { r.uniform(-spread, spread).exp() * 0.01 };
            prev = c;
            let sign = if r.next_u32().is_multiple_of(4) { -1.0 } else { 1.0 };
            let q = r.uniform(-spread, spread).exp();
            x.extend(std::iter::repeat_n(sign * c, 32));
            w.extend(std::iter::repeat_n(q, 32));
        }
    }
    (x, w)
}

const QP_BLOCKS: usize = 20_000;

#[test]
#[ignore = "needs RUSTMLX_GGML_QUANT_HARNESS (scripts/ggml_quant_harness.c built against ggml-base)"]
fn weighted_q4_k_scale_codes_match_ggml() {
    let harness = std::env::var("RUSTMLX_GGML_QUANT_HARNESS").expect("set RUSTMLX_GGML_QUANT_HARNESS");
    let (x, w) = qp_stress(5, QP_BLOCKS);
    for (fmt, ty) in [(GgufFormat::Q4K, "q4_K"), (GgufFormat::Q5K, "q5_K")] {
        let ours = quantize(fmt, &x, Some(&w)).unwrap();
        let theirs = ggml_weighted_row(&harness, ty, &x, &w, x.len());
        let bb = fmt.block_bytes();
        let diff: Vec<usize> = (0..QP_BLOCKS).filter(|&b| ours[b * bb..(b + 1) * bb] != theirs[b * bb..(b + 1) * bb]).collect();
        println!("qp-stress {ty}: {} of {QP_BLOCKS} blocks differ (first: {:?})", diff.len(), diff.iter().take(8).collect::<Vec<_>>());
        assert!(diff.is_empty());
    }
}

/// `weighted_q4_k_scale_codes_match_ggml`'s bytes, pinned (0 blocks differed from the GGUF reference).
#[test]
fn weighted_q4_k_scale_codes_are_pinned() {
    let (x, w) = qp_stress(5, QP_BLOCKS);
    let h = fnv1a(&quantize(GgufFormat::Q4K, &x, Some(&w)).unwrap());
    let h5 = fnv1a(&quantize(GgufFormat::Q5K, &x, Some(&w)).unwrap());
    println!("{h:#x} {h5:#x}");
    assert_eq!((h, h5), PINNED_QP);
}

const PINNED_QP: (u64, u64) = (0x582e_8a0d_5bd4_15ca, 0xe5d1_d9cb_5c28_f7e0);

fn ggml_weighted_row(harness: &str, ty: &str, x: &[f32], w: &[f32], n_per_row: usize) -> Vec<u8> {
    let dir = harness_dir("qp");
    let (fin, fw, fout) = (dir.join("in.f32"), dir.join("w.f32"), dir.join(format!("out.{ty}")));
    std::fs::write(&fin, x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    std::fs::write(&fw, w.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    let st = Command::new(harness).arg(ty).arg(&fin).arg(&fout).arg(&fw).arg(n_per_row.to_string()).status().unwrap();
    assert!(st.success(), "harness failed");
    let out = std::fs::read(&fout).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    out
}

/// Subnormal inputs and subnormal intermediates (tiny values, tiny weights), plain and weighted,
/// against the reference library, which computes with IEEE subnormals.
#[test]
#[ignore = "needs RUSTMLX_GGML_QUANT_HARNESS (scripts/ggml_quant_harness.c built against ggml-base)"]
fn subnormal_rows_match_ggml() {
    let harness = std::env::var("RUSTMLX_GGML_QUANT_HARNESS").expect("set RUSTMLX_GGML_QUANT_HARNESS");
    let k = 256 * 4;
    let rows: Vec<(&str, Vec<f32>)> = vec![
        // -0 and subnormals of both signs (gguf_quant::tests::zero_rows_are_zero_bytes)
        ("subnormal", (0..k).map(|i| if i % 2 == 0 { -0.0 } else { f32::from_bits(1 + i as u32) * if i % 4 == 1 { -1.0 } else { 1.0 } }).collect()),
        // tiny normals whose products and cubes are subnormal
        ("tiny", (0..k).map(|i| ((i % 37) as f32 - 18.0) * 1.0e-15).collect()),
        // normals with subnormals mixed in
        ("mixed", (0..k).map(|i| if i % 3 == 0 { f32::from_bits(7 + 3 * i as u32) } else { ((i % 11) as f32 - 5.0) * 0.1 }).collect()),
    ];
    let w_tiny: Vec<f32> = (0..k).map(|i| 1.0e-30 * (1 + i % 5) as f32).collect();
    let mut failed = vec![];
    for (name, x) in &rows {
        for (fmt, ty) in TYPES {
            if quantize(fmt, x, None).unwrap() != ggml(&harness, ty, x) {
                failed.push(format!("{name}/{ty}"));
            }
            if ours_weighted(fmt, x, &w_tiny) != ggml_weighted(&harness, ty, x, &w_tiny) {
                failed.push(format!("{name}/{ty}/tiny-weights"));
            }
        }
    }
    assert!(failed.is_empty(), "differ: {failed:?}");
}
