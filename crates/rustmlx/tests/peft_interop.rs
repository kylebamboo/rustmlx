#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Interop with Hugging Face PEFT (docs/LORA_INTEROP.md). The fixtures under
//! `tests/fixtures/peft/` were written by PEFT itself (`scripts/peft_reference.py fixtures`):
//! a tiny random Qwen3 model in HF format, three adapters saved with PEFT's
//! `save_pretrained` (plain, rsLoRA, rank/alpha patterns) and the logits PyTorch + PEFT
//! compute for a fixed token sequence (CPU, f32, eager attention).
//!
//! rustmlx is not bit-identical to PyTorch (different summation orders), so logits are
//! compared with a tolerance: every row r must satisfy
//! `max_j |ours[r][j] - ref[r][j]| <= LOGIT_TOL * max_j |ref[r][j]|`.
//! Measured on the base model (M3 Ultra, PyTorch 2.15.0 CPU): 2.4e-7 (7.6e-6 absolute on
//! logits up to 36.5); PyTorch's own f32 vs an f64 forward: 1.7e-7; merged vs unmerged
//! PEFT adapters in f32: <= 2.0e-7. LOGIT_TOL = 1e-5 leaves ~40x headroom for valid
//! re-orderings, while the adapters move the logits by 2.5 to 6.1 (7e-2 to 1.7e-1
//! relative), four orders of magnitude above it.

use rustmlx::json::{self, Json};
use rustmlx::nn::LlamaModel;
use rustmlx::safetensors::SafeTensors;
use rustmlx::{Device, Dtype};
use std::path::PathBuf;

const LOGIT_TOL: f64 = 1e-5;

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/peft")
}

fn reference() -> Json {
    json::parse_bytes(&std::fs::read(fixtures().join("reference_logits.json")).unwrap()).unwrap()
}

fn tokens(r: &Json) -> Vec<u32> {
    r.get("tokens").unwrap().as_array().unwrap().iter().map(|t| u32::try_from(t.as_u64().unwrap()).unwrap()).collect()
}

/// Reference logits `name` ("base", "lora", "rslora", "rank_pattern") as [T][V] f32.
fn ref_logits(r: &Json, name: &str) -> Vec<Vec<f32>> {
    let rows = r.get("logits").unwrap().get(name).unwrap().as_array().unwrap();
    rows.iter().map(|row| row.as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect()).collect()
}

fn logits(model: &LlamaModel, toks: &[u32]) -> Vec<Vec<f32>> {
    let v = model.config.vocab_size;
    // the f32 KV store (the fixture is f32; PyTorch keeps K/V in f32): the bf16 default store
    // is a different model (docs/FP_CONTRACT_KV_DTYPE.md)
    let cfg = rustmlx::kvcache::KvCacheConfig { store_dtype: Some(model.activation_dtype()), ..Default::default() };
    let out = model.forward(toks, &mut model.new_cache_with(cfg).unwrap(), false).unwrap();
    assert_eq!(out.shape(), [toks.len(), v]);
    out.to_vec().unwrap().chunks(v).map(<[f32]>::to_vec).collect()
}

/// Worst row-normalised gap `max_j |a - b| / max_j |b|` over the rows.
fn gap(ours: &[Vec<f32>], reference: &[Vec<f32>]) -> f64 {
    assert_eq!(ours.len(), reference.len());
    let mut worst = 0.0f64;
    for (a, b) in ours.iter().zip(reference) {
        assert_eq!(a.len(), b.len());
        let scale = b.iter().fold(0.0f64, |m, &y| m.max(f64::from(y).abs()));
        let d = a.iter().zip(b).fold(0.0f64, |m, (&x, &y)| m.max((f64::from(x) - f64::from(y)).abs()));
        worst = worst.max(d / scale);
    }
    worst
}

/// rustmlx loads PEFT's/transformers' base model directory as is and matches PyTorch's
/// logits within LOGIT_TOL (and GPU == CPU bit for bit, as everywhere).
#[test]
fn base_model_matches_pytorch() {
    let r = reference();
    let toks = tokens(&r);
    let want = ref_logits(&r, "base");
    let g = LlamaModel::load(fixtures().join("base"), Device::Gpu).unwrap();
    let c = LlamaModel::load(fixtures().join("base"), Device::Cpu).unwrap();
    assert!(g.lm_head.is_none(), "the fixture ties its embeddings");
    let (lg, lc) = (logits(&g, &toks), logits(&c, &toks));
    let bits = |l: &[Vec<f32>]| l.iter().flatten().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&lg), bits(&lc), "GPU != CPU");
    let d = gap(&lg, &want);
    eprintln!("base: worst row-normalised gap vs PyTorch = {d:.3e} (tolerance {LOGIT_TOL:.0e})");
    assert!(d <= LOGIT_TOL, "base logits differ from PyTorch by {d:.3e} > {LOGIT_TOL:.0e}");
}

/// The adapters are in PEFT's saved layout (docs/LORA_INTEROP.md): f32 tensors
/// `base_model.model.<module path>.lora_A.weight` [r, in] and `.lora_B.weight` [out, r],
/// no adapter name in the keys, metadata `format: pt`, and the per-module rank PEFT used
/// (recorded in the reference's "scales") matches the tensor shapes.
#[test]
fn adapter_files_have_peft_layout() {
    let r = reference();
    let scales = r.get("scales").unwrap();
    for name in ["lora", "rslora", "rank_pattern"] {
        let st = SafeTensors::open(fixtures().join(name).join("adapter_model.safetensors"), Device::Cpu).unwrap();
        assert!(st.metadata().iter().any(|(k, v)| k == "format" && v == "pt"), "{name}: metadata");
        let modules = scales.get(name).unwrap().as_object().unwrap();
        assert_eq!(st.names().count(), 2 * modules.len(), "{name}: one A and one B per adapted module");
        for (path, s) in modules {
            let rank = usize::try_from(s.get("r").unwrap().as_u64().unwrap()).unwrap();
            let a = st.get(&format!("base_model.model.{path}.lora_A.weight")).unwrap();
            let b = st.get(&format!("base_model.model.{path}.lora_B.weight")).unwrap();
            assert_eq!((a.dtype(), b.dtype()), (Dtype::F32, Dtype::F32), "{name} {path}");
            assert_eq!((a.shape()[0], b.shape()[1]), (rank, rank), "{name} {path}: rank");
            assert!(a.to_vec().unwrap().iter().any(|&x| x != 0.0) && b.to_vec().unwrap().iter().any(|&x| x != 0.0), "{name} {path}: A and B nonzero");
        }
        let cfg = json::parse_bytes(&std::fs::read(fixtures().join(name).join("adapter_config.json")).unwrap()).unwrap();
        assert_eq!(cfg.get("peft_type").and_then(Json::as_str), Some("LORA"));
        assert_eq!(cfg.get("r").and_then(Json::as_u64), Some(4));
        assert_eq!(cfg.get("lora_alpha").and_then(Json::as_u64), Some(8));
        assert_eq!(cfg.get("use_rslora").and_then(Json::as_bool), Some(name == "rslora"));
    }
}

// ---------------------------------------------------------------------------------------
// Adapter logits vs PEFT (enabled with the LoRA merge).
//
// PEFT-written adapters (plain, rsLoRA, rank_pattern) loaded by `lora::LoraAdapter::load` give
// PEFT's logits within LOGIT_TOL, bit-identical on GPU and CPU, and visibly differ from base.
//
#[test]
fn adapters_match_peft() {
    let r = reference();
    let toks = tokens(&r);
    let base = ref_logits(&r, "base");
    for name in ["lora", "rslora", "rank_pattern"] {
        let want = ref_logits(&r, name);
        let mut per_device = vec![];
        for dev in [Device::Gpu, Device::Cpu] {
            let mut model = LlamaModel::load(fixtures().join("base"), dev).unwrap();
            let adapter = rustmlx::lora::LoraAdapter::load(fixtures().join(name), &model).unwrap(); // API name
            model.adapter = Some(adapter); // API name
            per_device.push(logits(&model, &toks));
        }
        let bits = |l: &[Vec<f32>]| l.iter().flatten().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&per_device[0]), bits(&per_device[1]), "{name}: GPU != CPU");
        let d = gap(&per_device[0], &want);
        eprintln!("{name}: worst row-normalised gap vs PEFT = {d:.3e} (tolerance {LOGIT_TOL:.0e})");
        assert!(d <= LOGIT_TOL, "{name}: logits differ from PEFT by {d:.3e} > {LOGIT_TOL:.0e}");
        // the adapter must actually matter: far outside the tolerance from the base logits
        assert!(gap(&per_device[0], &base) > 1e3 * LOGIT_TOL, "{name}: adapter had no effect");
    }
}
//
// Also worth adding with the merge (the fixtures already cover them):
// - per-module scales: compare `LoraConfig::scale(r, alpha, use_rslora)` for every module of
//   the reference's "scales" entry with `scaling as f32` (exact for all values used here;
//   L1 q_proj in rank_pattern has 8/6, a non-dyadic scale).
// - save round trip: load each fixture adapter, `save` it to a temp dir, and check the
//   safetensors keys/shapes/bits equal the PEFT-written file and the config re-parses
//   to the same LoraConfig.
// ---------------------------------------------------------------------------------------
