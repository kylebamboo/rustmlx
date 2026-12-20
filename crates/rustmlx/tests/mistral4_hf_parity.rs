//! Mistral Small 4 against Hugging Face transformers: `tests/fixtures/mistral4_tiny` is a random
//! 3-layer `Mistral4ForCausalLM` (one dense layer, two MoE layers with a shared expert, YaRN with
//! `original_max_position_embeddings` 16 and the Llama-4 query temperature, so a 40-token prompt
//! crosses two temperature buckets), saved as bfloat16 with the float32 logits transformers 5.x
//! computes from those exact weights. The model directory is converted to GGUF by `convert_hf_dir`
//! and loaded; logits agree to f32 round-off, and GPU == CPU bit-for-bit.

#[path = "support/tmp_path.rs"]
mod tmp_path;
use tmp_path::TmpPath;

use rustmlx::gguf::{GgmlType, Gguf};
use rustmlx::hf_to_gguf::{ConvertOptions, convert_hf_dir};
use rustmlx::kvcache::KvCacheConfig;
use rustmlx::{Device, Result};
use std::path::PathBuf;

fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/mistral4_tiny")
}

fn reference() -> (Vec<u32>, Vec<f32>) {
    let ids = std::fs::read_to_string(fixture().join("ref_ids.json")).unwrap_or_default();
    let ids: Vec<u32> = ids.split(['[', ']', ',', ' ']).filter_map(|s| s.parse().ok()).collect();
    let raw = std::fs::read(fixture().join("ref_logits_f32.bin")).unwrap_or_default();
    (ids, raw.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect())
}

fn converted(tag: &str, ty: GgmlType) -> Result<TmpPath> {
    let out = TmpPath::new("rustmlx_test", &format!("{tag}.gguf"));
    let mut o = ConvertOptions::new(ty);
    o.pre_tokenizer = Some("pixtral".into());
    convert_hf_dir(&fixture(), &out, &o)?;
    Ok(out)
}

#[test]
fn tiny_mistral4_logits_match_transformers_and_gpu_equals_cpu() -> Result<()> {
    let (ids, want) = reference();
    assert_eq!(ids.len(), 40, "{ids:?}");
    assert_eq!(want.len(), 40 * 300);
    let path = converted("m4_parity", GgmlType::F32)?;
    let mut bits = Vec::new();
    for dev in [Device::Gpu, Device::Cpu] {
        let m = Gguf::open(&path, dev)?.load_model()?;
        assert_eq!(m.config.attn_temp_scale, Some((0.1, 16)));
        let mut c = m.new_cache_with(KvCacheConfig::default())?;
        let got = m.forward(&ids, &mut c, false)?;
        let v = got.to_vec()?;
        assert_eq!(v.len(), want.len());
        let (mut max_d, mut max_ref) = (0.0f32, 0.0f32);
        for (a, b) in v.iter().zip(&want) {
            max_d = max_d.max((a - b).abs());
            max_ref = max_ref.max(b.abs());
        }
        assert!(max_d <= 2e-4 * max_ref.max(1.0), "{dev:?}: max |diff| {max_d} (max |logit| {max_ref})");
        for (p, row) in v.chunks(300).zip(want.chunks(300)).enumerate() {
            let top = |r: &[f32]| r.iter().enumerate().fold((0, f32::MIN), |m, (i, &x)| if x > m.1 { (i, x) } else { m }).0;
            assert_eq!(top(row.0), top(row.1), "{dev:?}: top-1 at position {p}");
        }
        bits.push(got.to_bits()?);
    }
    assert_eq!(bits[0], bits[1], "GPU != CPU");
    Ok(())
}

#[test]
fn tiny_mistral4_decode_after_prefill_matches_one_shot() -> Result<()> {
    let (ids, want) = reference();
    let path = converted("m4_decode", GgmlType::F32)?;
    let m = Gguf::open(&path, Device::Gpu)?.load_model()?;
    let mut c = m.new_cache_with(KvCacheConfig::default())?;
    m.forward(&ids[..37], &mut c, true)?;
    let mut last = Vec::new();
    for (i, &t) in ids[37..].iter().enumerate() {
        let l = m.forward(&[t], &mut c, true)?.to_vec()?;
        let w = &want[(37 + i) * 300..(38 + i) * 300];
        let d = l.iter().zip(w).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(d < 1e-3, "decode position {}: {d}", 37 + i);
        last = l;
    }
    assert_eq!(last.len(), 300);
    Ok(())
}

/// FP8 checkpoints are refused with the bfloat16-export message wherever the quantisation block
/// sits: at the root of the released Mistral3 wrapper, or inside its text config.
#[test]
fn fp8_checkpoints_are_refused_at_the_root_and_in_the_text_config() {
    let cfg = std::fs::read_to_string(fixture().join("config.json")).unwrap_or_default();
    let block = r#""quantization_config": {"quant_method": "fp8"}"#;
    let variants = [
        ("root", cfg.replacen('{', &format!("{{{block},"), 1)),
        ("text", format!(r#"{{"architectures":["Mistral3ForConditionalGeneration"],"text_config":{}}}"#, cfg.replacen('{', &format!("{{{block},"), 1))),
    ];
    for (tag, body) in variants {
        let d = TmpPath::dir("rustmlx_test", &format!("m4_fp8_{tag}"));
        std::fs::write(d.join("config.json"), body).unwrap_or_default();
        std::fs::copy(fixture().join("model.safetensors"), d.join("model.safetensors")).unwrap_or_default();
        let mut o = ConvertOptions::new(GgmlType::F32);
        o.pre_tokenizer = Some("pixtral".into());
        let e = convert_hf_dir(&d, &d.join("out.gguf"), &o).err().map(|e| e.to_string()).unwrap_or_default();
        assert!(e.contains("convert from a bfloat16 export"), "{tag}: {e}");
    }
}
