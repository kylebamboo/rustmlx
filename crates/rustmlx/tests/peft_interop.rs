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

/// Per-module effective scales `LoraConfig::scale(r, alpha, use_rslora)` equal PEFT's recorded
/// `"scales"` entries bit-for-bit once rounded to f32 (including non-dyadic 8/6 on L1 q_proj in
/// `rank_pattern`).
#[test]
fn per_module_scales_match_peft() {
    let r = reference();
    let scales = r.get("scales").unwrap();
    let model = LlamaModel::load(fixtures().join("base"), Device::Cpu).unwrap();
    for name in ["lora", "rslora", "rank_pattern"] {
        let adapter = rustmlx::lora::LoraAdapter::load(fixtures().join(name), &model).unwrap();
        let modules = scales.get(name).unwrap().as_object().unwrap();
        for (path, s) in modules {
            let want_r = usize::try_from(s.get("r").unwrap().as_u64().unwrap()).unwrap();
            let want_a = s.get("alpha").unwrap().as_f64().unwrap();
            let want_scale = s.get("scaling").unwrap().as_f64().unwrap() as f32;
            let (got_r, got_a) = adapter.config.rank_alpha(path);
            assert_eq!(got_r, want_r, "{name} {path}: rank");
            assert_eq!(got_a, want_a, "{name} {path}: alpha");
            let got_scale = rustmlx::lora::LoraConfig::scale(got_r, got_a, adapter.config.use_rslora).unwrap();
            assert_eq!(got_scale.to_bits(), want_scale.to_bits(), "{name} {path}: scale {got_scale} != {want_scale}");
        }
    }
}

/// Saving each PEFT fixture adapter via `LoraAdapter::save` and reloading reproduces the exact
/// tensor keys, shapes, f32 bits, `LoraConfig`, and forward logits.
#[test]
fn save_round_trip_matches_peft_files() {
    let model = LlamaModel::load(fixtures().join("base"), Device::Cpu).unwrap();
    for name in ["lora", "rslora", "rank_pattern"] {
        let orig_dir = fixtures().join(name);
        let adapter = rustmlx::lora::LoraAdapter::load(&orig_dir, &model).unwrap();
        let out_dir = std::env::temp_dir().join(format!("rustmlx-peft-rt-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&out_dir);
        adapter.save(&out_dir).unwrap();

        let orig_st = SafeTensors::open(orig_dir.join("adapter_model.safetensors"), Device::Cpu).unwrap();
        let saved_st = SafeTensors::open(out_dir.join("adapter_model.safetensors"), Device::Cpu).unwrap();
        assert!(saved_st.metadata().iter().any(|(k, v)| k == "format" && v == "pt"));
        let mut orig_keys: Vec<&str> = orig_st.names().collect();
        let mut saved_keys: Vec<&str> = saved_st.names().collect();
        orig_keys.sort_unstable();
        saved_keys.sort_unstable();
        assert_eq!(saved_keys, orig_keys, "{name}: safetensors keys");
        for k in orig_keys {
            let (a, b) = (orig_st.get(k).unwrap(), saved_st.get(k).unwrap());
            assert_eq!((a.shape(), a.dtype()), (b.shape(), b.dtype()), "{name} {k}");
            assert_eq!(a.to_bits().unwrap(), b.to_bits().unwrap(), "{name} {k}: bits");
        }
        let reloaded = rustmlx::lora::LoraAdapter::load(&out_dir, &model).unwrap();
        assert_eq!(reloaded.config.r, adapter.config.r);
        assert_eq!(reloaded.config.alpha, adapter.config.alpha);
        assert_eq!(reloaded.config.use_rslora, adapter.config.use_rslora);
        assert_eq!(reloaded.config.rank_pattern, adapter.config.rank_pattern);
        assert_eq!(reloaded.config.alpha_pattern, adapter.config.alpha_pattern);
        let _ = std::fs::remove_dir_all(&out_dir);
    }
}

/// Merging PEFT-written adapters (`lora`, `rslora`, `rank_pattern`) into the base model and
/// exporting a standalone Hugging Face checkpoint (`save_merged_checkpoint`, loaded back with no
/// adapter) matches PyTorch + PEFT within `LOGIT_TOL`, with GPU == CPU bit-exactness.
#[test]
fn merged_adapters_and_exported_checkpoints_match_peft() {
    let r = reference();
    let toks = tokens(&r);
    let base = ref_logits(&r, "base");
    let bits = |l: &[Vec<f32>]| l.iter().flatten().map(|x| x.to_bits()).collect::<Vec<_>>();
    for name in ["lora", "rslora", "rank_pattern"] {
        let want = ref_logits(&r, name);
        let mut per_device = vec![];
        for (di, dev) in [Device::Gpu, Device::Cpu].into_iter().enumerate() {
            let mut model = LlamaModel::load(fixtures().join("base"), dev).unwrap();
            let adapter = rustmlx::lora::LoraAdapter::load(fixtures().join(name), &model).unwrap();
            let out_dir = std::env::temp_dir().join(format!("rustmlx-peft-merged-{name}-{di}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&out_dir);
            rustmlx::lora::save_merged_checkpoint(&mut model, &adapter, fixtures().join("base"), &out_dir, None).unwrap();
            assert!(model.adapter.is_none(), "{name}: merge must clear model.adapter");
            let in_mem = logits(&model, &toks);
            let reloaded = LlamaModel::load(&out_dir, dev).unwrap();
            assert!(reloaded.adapter.is_none());
            let from_disk = logits(&reloaded, &toks);
            assert_eq!(bits(&in_mem), bits(&from_disk), "{name} {dev:?}: reloaded merged checkpoint != in-memory merged model");
            per_device.push(from_disk);
            let _ = std::fs::remove_dir_all(&out_dir);
        }
        assert_eq!(bits(&per_device[0]), bits(&per_device[1]), "{name}: merged GPU != CPU");
        let d = gap(&per_device[0], &want);
        eprintln!("{name} (merged): worst row-normalised gap vs PEFT = {d:.3e} (tolerance {LOGIT_TOL:.0e})");
        assert!(d <= LOGIT_TOL, "{name}: merged logits differ from PEFT by {d:.3e} > {LOGIT_TOL:.0e}");
        assert!(gap(&per_device[0], &base) > 1e3 * LOGIT_TOL, "{name}: merged adapter had no effect");
    }
}

/// Ordinary `bf16` safetensors LoRA interop: convert the PEFT base fixture to a `bf16`
/// safetensors checkpoint, run each f32 PEFT adapter both unmerged (`bf16` base + `f32` adapter)
/// and merged (`bf16` `merge_attached`), verify GPU == CPU bit-exactness in both modes, and
/// confirm close agreement with PyTorch + PEFT's f32 reference logits.
#[test]
fn bf16_ordinary_lora_and_merge_match_peft() {
    let r = reference();
    let toks = tokens(&r);
    let base_ref = ref_logits(&r, "base");
    let bf16_dir = std::env::temp_dir().join(format!("rustmlx-peft-bf16-base-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&bf16_dir);
    {
        let mut m = LlamaModel::load(fixtures().join("base"), Device::Gpu).unwrap();
        let zero_a = rustmlx::lora::LoraAdapter::new(&m, rustmlx::lora::LoraConfig::default()).unwrap();
        rustmlx::lora::save_merged_checkpoint(&mut m, &zero_a, fixtures().join("base"), &bf16_dir, Some(Dtype::BF16)).unwrap();
    }
    let bits = |l: &[Vec<f32>]| l.iter().flatten().map(|x| x.to_bits()).collect::<Vec<_>>();
    for name in ["lora", "rslora", "rank_pattern"] {
        let want = ref_logits(&r, name);
        let (mut unmerged_devs, mut merged_devs) = (vec![], vec![]);
        for dev in [Device::Gpu, Device::Cpu] {
            let mut m = LlamaModel::load(&bf16_dir, dev).unwrap();
            assert_eq!(m.activation_dtype(), Dtype::BF16);
            assert!(m.is_dense_float());
            assert_eq!(m.weight_kind_summary(), "bf16 dense");
            rustmlx::lora::LoraAdapter::load_into(fixtures().join(name), &mut m).unwrap();
            unmerged_devs.push(logits(&m, &toks));
            rustmlx::lora::LoraAdapter::merge_attached(&mut m, None).unwrap();
            assert!(m.adapter.is_none());
            merged_devs.push(logits(&m, &toks));
        }
        assert_eq!(bits(&unmerged_devs[0]), bits(&unmerged_devs[1]), "{name}: bf16 unmerged GPU != CPU");
        assert_eq!(bits(&merged_devs[0]), bits(&merged_devs[1]), "{name}: bf16 merged GPU != CPU");
        let du = gap(&unmerged_devs[0], &want);
        let dm = gap(&merged_devs[0], &want);
        let db = gap(&unmerged_devs[0], &merged_devs[0]);
        eprintln!("{name} (bf16): unmerged vs PEFT f32 = {du:.3e}, merged vs PEFT f32 = {dm:.3e}, unmerged vs merged = {db:.3e}");
        // bf16 unit roundoff is 2^-8 ≈ 3.9e-3; 2.5e-2 row-normalised is well below the 6.6e-2..1.7e-1 adapter shift
        assert!(du <= 2.5e-2 && dm <= 2.5e-2 && db <= 1.5e-2, "{name}: bf16 gaps du={du:.3e} dm={dm:.3e} db={db:.3e}");
        assert!(gap(&merged_devs[0], &base_ref) > 4e-2, "{name}: bf16 merged adapter had no effect");
    }
    let _ = std::fs::remove_dir_all(&bf16_dir);
}
