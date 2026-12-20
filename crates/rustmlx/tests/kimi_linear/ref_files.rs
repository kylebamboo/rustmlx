//! A tiny random Kimi-Linear against a float64 PyTorch reference of the Hugging Face slow path:
//! the committed fixture (`model.gguf` with `attn_k_b` / `attn_v_b`, `model_fused.gguf` with
//! `attn_kv_b`, `ref_logits.npy`, `ref_hidden_all.npy`, `tokens.json`), and a larger one in
//! RUSTMLX_KIMI_TINY_DIR (`{a,b}/model.gguf`, ignored without it).

use super::{fixture, serial};
use rustmlx::Device;
use rustmlx::gguf::Gguf;

/// A `.npy` of little-endian f32, C order: (shape, data).
fn read_npy(path: &std::path::Path) -> (Vec<usize>, Vec<f32>) {
    let b = std::fs::read(path).unwrap();
    let hlen = u16::from_le_bytes([b[8], b[9]]) as usize;
    let header = std::str::from_utf8(&b[10..10 + hlen]).unwrap();
    let shape: Vec<usize> = header.split("'shape': (").nth(1).unwrap().split(')').next().unwrap().split(',').filter_map(|s| s.trim().parse().ok()).collect();
    let data = b[10 + hlen..].as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
    (shape, data)
}

fn tokens(dir: &std::path::Path) -> Vec<u32> {
    let s = std::fs::read_to_string(dir.join("tokens.json")).unwrap();
    s.split('[').nth(1).unwrap().split(']').next().unwrap().split(',').map(|x| x.trim().parse().unwrap()).collect()
}

fn root() -> std::path::PathBuf {
    std::path::PathBuf::from(std::env::var("RUSTMLX_KIMI_TINY_DIR").expect("RUSTMLX_KIMI_TINY_DIR"))
}

fn check(dir: &std::path::Path, model: &str) {
    let _g = serial();
    let kind = model;
    let toks = tokens(dir);
    let (shape, want) = read_npy(&dir.join("ref_logits.npy"));
    let v = shape[1];
    let mut got = vec![];
    for dev in [Device::Cpu, Device::Gpu] {
        let m = Gguf::open(dir.join(model), dev).unwrap().load_model().unwrap();
        // f32 K/V rows: the default cache stores bf16, not the f64 model
        let kv = || m.new_cache_with(rustmlx::kvcache::KvCacheConfig { store_dtype: Some(rustmlx::Dtype::F32), ..Default::default() }).unwrap();
        let mut c = kv();
        let all = m.forward(&toks, &mut c, false).unwrap().to_vec().unwrap();
        // one call == token by token
        let mut c2 = kv();
        let mut step = vec![];
        for &t in &toks {
            step.extend(m.forward(&[t], &mut c2, false).unwrap().to_vec().unwrap());
        }
        let worst = all.iter().zip(&step).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(worst < 2e-4, "{dev:?}: cached prefill vs decode differ by {worst}");
        got.push(all);
    }
    assert_eq!(got[0].iter().map(|x| x.to_bits()).collect::<Vec<_>>(), got[1].iter().map(|x| x.to_bits()).collect::<Vec<_>>(), "GPU != CPU");
    let worst = got[0].iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    let scale = want.iter().fold(0f32, |m, x| m.max(x.abs()));
    eprintln!("{kind}: {} rows x {v}: max |rustmlx - torch f64| = {worst:e} (logit scale {scale})", toks.len());
    assert!(worst < 1e-4 * scale.max(1.0), "{kind}: logits differ from the f64 reference by {worst}");
}

#[test]
fn fixture_split_kv_b_matches_torch_reference() {
    check(&fixture(""), "model.gguf");
}

#[test]
fn fixture_fused_kv_b_matches_torch_reference() {
    check(&fixture(""), "model_fused.gguf");
}

#[test]
#[ignore]
fn tiny_larger_matches_torch_reference() {
    check(&root().join("a"), "model.gguf");
    check(&root().join("b"), "model.gguf");
}

/// Where the rows first leave the reference: the model truncated to its first `n` blocks against
/// the reference's `n`-th residual stream (3-D npy `[L, T, D]`).
#[test]
fn fixture_blocks_against_torch_reference() {
    let _g = serial();
    for model in ["model.gguf", "model_fused.gguf"] {
        let dir = fixture("");
        let kind = model;
        let toks = tokens(&dir);
        let (shape, want) = read_npy(&dir.join("ref_hidden_all.npy"));
        let (l, t, d) = (shape[0], shape[1], shape[2]);
        for n in 1..=l {
            let mut m = Gguf::open(dir.join(model), Device::Gpu).unwrap().load_model().unwrap();
            m.glm5.as_mut().unwrap().layers.truncate(n);
            let h = m.hidden_states(&toks).unwrap().to_vec().unwrap();
            let w = &want[(n - 1) * t * d..n * t * d];
            let worst = h.iter().zip(w).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(worst < 1e-4, "{kind} after block {n}: max |diff| = {worst:e}");
        }
    }
}
