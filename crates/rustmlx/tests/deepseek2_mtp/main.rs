//! End-to-end Tier T2 `0-ULP` GPU == CPU and lossless speculative equivalence tests for
//! DeepSeek-V3 / R1 (`deepseek2`) and GLM MLA (`glm4_moe_lite`, `glm_moe_dsa`) MTP heads.

#![allow(clippy::unwrap_used, clippy::expect_used)]

#[path = "../support/tmp_path.rs"]
mod tmp_path;

mod cascade;
mod fixture;
mod generic;
mod serve;

use fixture::{build_synthetic_deepseek2_mtp_gguf, write_temp_gguf};
use rustmlx::gguf::Gguf;
use rustmlx::kvcache::KvCacheConfig;
use rustmlx::random::{DryBreakers, Key, SamplerChainParams, SamplerState};
use rustmlx::{Device, Result};

#[test]
fn deepseek2_mtp_lossless_and_gpu_cpu_bit_exact() -> Result<()> {
    let bytes = build_synthetic_deepseek2_mtp_gguf("deepseek2", 1, true, false, 64)?;
    let prompt = [3u32, 11, 25, 7, 42, 19];
    let max_new = 14usize;

    let path = write_temp_gguf("ds2_mtp_v3", &bytes)?;
    let cpu_model = Gguf::open(&path, Device::Cpu)?.load_model()?;
    let gpu_model = Gguf::open(&path, Device::Gpu)?.load_model()?;
    let _ = std::fs::remove_file(&path);
    assert!(cpu_model.mtp_head().is_some());
    assert!(gpu_model.mtp_head().is_some());

    for (temp, top_k, top_p) in [(0.0f32, 0usize, 1.0f32), (0.7, 16, 0.9)] {
        let params = SamplerChainParams { temperature: temp, top_k, top_p, ..Default::default() };

        // Baseline: plain non-MTP generation on CPU.
        let mut base_cache = cpu_model.new_cache_with(KvCacheConfig::default())?;
        let mut base_state = SamplerState::new(&params, DryBreakers::default(), &prompt);
        let baseline = cpu_model.generate_with_sampler_in(
            &mut base_cache,
            &prompt,
            max_new,
            &[],
            &params,
            &mut base_state,
            Key::new(999),
            &mut |_| {},
        )?;

        for draft_k in [1usize, 2, 3] {
            for (dev_label, model) in [("CPU", &cpu_model), ("GPU", &gpu_model)] {
                let mtp = model.mtp_head().unwrap();
                let mut cache = model.new_cache_with(KvCacheConfig::default())?;
                let mut mtp_state = mtp.new_state(KvCacheConfig::default());
                let mut sstate = SamplerState::new(&params, DryBreakers::default(), &prompt);
                let (toks, _acc, prop) = mtp.generate_with_sampler_in(
                    model,
                    &mut cache,
                    &mut mtp_state,
                    &prompt,
                    max_new,
                    &[],
                    &params,
                    &mut sstate,
                    Key::new(999),
                    draft_k,
                    &mut |_| {},
                )?;
                assert!(prop > 0, "{dev_label} K={draft_k}: expected non-zero MTP proposals");
                assert_eq!(
                    toks, baseline,
                    "{dev_label} temp={temp} K={draft_k} diverged from --no-mtp baseline"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn glm_mla_multi_block_mtp_lossless() -> Result<()> {
    for arch in ["glm4_moe_lite", "glm_moe_dsa"] {
        let bytes = build_synthetic_deepseek2_mtp_gguf(arch, 2, true, true, 64)?;
        let path = write_temp_gguf(&format!("ds2_mtp_{arch}"), &bytes)?;
        let model = Gguf::open(&path, Device::Gpu)?.load_model()?;
        let _ = std::fs::remove_file(&path);
        let mtp = model.mtp_head().expect("GLM MLA MTP head should load");
        let prompt = [5u32, 9, 14, 2, 31];
        let max_new = 12usize;
        let params = SamplerChainParams { temperature: 0.0, ..Default::default() };

        let mut base_cache = model.new_cache_with(KvCacheConfig::default())?;
        let mut base_state = SamplerState::new(&params, DryBreakers::default(), &prompt);
        let baseline = model.generate_with_sampler_in(
            &mut base_cache,
            &prompt,
            max_new,
            &[],
            &params,
            &mut base_state,
            Key::new(77),
            &mut |_| {},
        )?;

        for draft_k in [1usize, 2, 3] {
            let mut cache = model.new_cache_with(KvCacheConfig::default())?;
            let mut mtp_state = mtp.new_state(KvCacheConfig::default());
            let mut sstate = SamplerState::new(&params, DryBreakers::default(), &prompt);
            let (toks, _acc, prop) = mtp.generate_with_sampler_in(
                &model,
                &mut cache,
                &mut mtp_state,
                &prompt,
                max_new,
                &[],
                &params,
                &mut sstate,
                Key::new(77),
                draft_k,
                &mut |_| {},
            )?;
            assert!(prop > 0, "{arch} K={draft_k}: expected proposals");
            assert_eq!(toks, baseline, "{arch} K={draft_k} must be 0-ULP lossless");
        }
    }
    Ok(())
}

#[test]
fn deepseek2_stripped_mtp_tensors_degrade_gracefully() -> Result<()> {
    let bytes = build_synthetic_deepseek2_mtp_gguf("deepseek2", 1, false, false, 64)?;
    let path = write_temp_gguf("ds2_mtp_stripped", &bytes)?;
    let model = Gguf::open(&path, Device::Cpu)?.load_model()?;
    let _ = std::fs::remove_file(&path);
    assert!(model.mtp_head().is_none(), "stripped nextn tensors must leave mtp = None");
    let mut cache = model.new_cache_with(KvCacheConfig::default())?;
    let logits = model.forward(&[1u32, 2, 3], &mut cache, true)?;
    logits.eval()?;
    assert_eq!(logits.shape(), &[1, 64]);
    Ok(())
}

/// A control vector addresses the blocks the forward runs: on a DeepSeek2 model with an MTP
/// block, a direction for the MTP block's index (`block_count - 1`) is refused when the control
/// vector is loaded, and one for the last decoder block is accepted.
#[test]
fn deepseek2_control_vector_for_the_mtp_block_is_refused_at_load() -> Result<()> {
    use rustmlx::gguf::{GgmlType, Value};
    use rustmlx::gguf_write::{GgufWriter, TensorSpec};
    let bytes = build_synthetic_deepseek2_mtp_gguf("deepseek2", 1, true, false, 64)?;
    let path = write_temp_gguf("ds2_mtp_cvec_model", &bytes)?;
    let g = Gguf::open(&path, Device::Cpu)?;
    let block_count = g.model_config()?.mtp_layers + g.model_config()?.config.num_layers;
    let model = g.load_model()?;
    let _ = std::fs::remove_file(&path);
    assert!(model.deepseek2.as_ref().is_some_and(|ds| ds.mtp.is_some()), "fixture has an MTP block");
    let n = model.steerable_layers()?;
    assert_eq!(n + 1, block_count, "steerable blocks exclude the MTP block");
    let d = model.config.hidden_size;
    let write = |layer: usize| -> Result<String> {
        let p = std::env::temp_dir().join(format!("rustmlx_test_ds2_cvec_{layer}_{}.gguf", std::process::id()));
        let md = vec![("general.architecture".to_string(), Value::String("deepseek2".into()))];
        let spec = TensorSpec { name: format!("direction.{layer}"), ty: GgmlType::F32, dims: vec![d] };
        let mut w = GgufWriter::new(std::fs::File::create(&p).map_err(|e| rustmlx::Error::Io(e.to_string()))?, &md, vec![spec])?;
        w.write_tensor(&vec![0u8; d * 4])?;
        w.finish()?;
        Ok(p.display().to_string())
    };
    let (mtp, last) = (write(n)?, write(n - 1)?);
    let refused = rustmlx::steer::load_control_vectors(&[(mtp.clone(), 1.0)], None, &model);
    let accepted = rustmlx::steer::load_control_vectors(&[(last.clone(), 1.0)], None, &model);
    let _ = (std::fs::remove_file(&mtp), std::fs::remove_file(&last));
    let e = refused.err().map(|e| e.to_string()).unwrap_or_default();
    assert!(e.contains(&format!("direction.{n}")) && e.contains(&format!("out of range 1..{n}")), "MTP-index direction: {e:?}");
    assert!(accepted?.is_some(), "a direction for the last decoder block loads");
    Ok(())
}
