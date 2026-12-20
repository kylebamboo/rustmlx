//! A tiny random Nemotron-H converted by the GGUF reference's converter, against a float64
//! PyTorch reference of the Hugging Face slow path (ignored; RUSTMLX_NEMOTRON_TINY_DIR holds
//! `{moe,dense}.gguf`, `{moe,dense}/ref_logits.npy`, `{moe,dense}/tokens.json`).

use super::*;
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

fn check(kind: &str) {
    let _g = serial();
    let root = std::path::PathBuf::from(std::env::var("RUSTMLX_NEMOTRON_TINY_DIR").expect("RUSTMLX_NEMOTRON_TINY_DIR"));
    let toks = tokens(&root.join(kind));
    let (shape, want) = read_npy(&root.join(kind).join("ref_logits.npy"));
    let v = shape[1];
    let mut got = vec![];
    for dev in [Device::Cpu, Device::Gpu] {
        let m = Gguf::open(root.join(format!("{kind}.gguf")), dev).unwrap().load_model().unwrap();
        // f32 K/V rows: the default cache stores bf16 (the reference's f16-like cache), not the f64 model
        let kv = || m.new_cache_with(rustmlx::kvcache::KvCacheConfig { store_dtype: Some(rustmlx::Dtype::F32), ..Default::default() }).unwrap();
        let mut c = kv();
        let all = m.forward(&toks, &mut c, false).unwrap();
        // one call == token by token
        let mut c2 = kv();
        let mut step = vec![];
        for &t in &toks {
            step.extend(m.forward(&[t], &mut c2, false).unwrap().to_vec().unwrap());
        }
        let all = all.to_vec().unwrap();
        let worst = all.iter().zip(&step).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(worst < 2e-4, "{dev:?}: cached prefill vs decode differ by {worst}");
        got.push(all);
    }
    assert_eq!(got[0].iter().map(|x| x.to_bits()).collect::<Vec<_>>(), got[1].iter().map(|x| x.to_bits()).collect::<Vec<_>>(), "GPU != CPU");
    let worst = got[0].iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    let scale = want.iter().fold(0f32, |m, x| m.max(x.abs()));
    let (wi, _) = got[0].iter().zip(&want).enumerate().map(|(i, (a, b))| (i, (a - b).abs())).fold((0, 0f32), |m, x| if x.1 > m.1 { x } else { m });
    eprintln!("worst at row {} col {}: {} vs {}", wi / v, wi % v, got[0][wi], want[wi]);
    eprintln!("{kind}: {} rows x {v}: max |rustmlx - torch f64| = {worst:e} (logit scale {scale})", toks.len());
    assert!(worst < 1e-4 * scale.max(1.0), "{kind}: logits differ from the f64 reference by {worst}");
}

#[test]
#[ignore]
fn tiny_moe_matches_torch_reference() {
    check("moe");
}

#[test]
#[ignore]
fn tiny_dense_matches_torch_reference() {
    check("dense");
}

/// Where the rows first leave the reference: the model truncated to its first `n` blocks against
/// the reference's `n`-th residual stream (3-D npy `[L, T, D]`).
#[test]
#[ignore]
fn tiny_blocks_against_torch_reference() {
    let _g = serial();
    let root = std::path::PathBuf::from(std::env::var("RUSTMLX_NEMOTRON_TINY_DIR").expect("RUSTMLX_NEMOTRON_TINY_DIR"));
    for kind in ["dense", "moe"] {
        let toks = tokens(&root.join(kind));
        let (shape, want) = read_npy(&root.join(kind).join("ref_hidden_all.npy"));
        let (l, t, d) = (shape[0], shape[1], shape[2]);
        for n in 1..=l {
            let mut m = Gguf::open(root.join(format!("{kind}.gguf")), Device::Gpu).unwrap().load_model().unwrap();
            m.nemotron_h.as_mut().unwrap().layers.truncate(n);
            let h = m.hidden_states(&toks).unwrap().to_vec().unwrap();
            let w = &want[(n - 1) * t * d..n * t * d];
            let worst = h.iter().zip(w).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(worst < 1e-4, "{kind} after block {n}: max |diff| = {worst:e}");
        }
    }
}
