#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Sampled generation, LoRA attach / detach and `ExecMode` through the C ABI and the Python
//! `ctypes` bindings. The Rust API computes the expected tokens here; the C11 consumer
//! (`tests/c/sampling_lora.c`) and the Python consumer (`tests/py/sampling_lora.py`) must
//! reproduce them exactly, and detaching a LoRA must restore the base logits bit for bit.

mod common;
#[path = "../../rustmlx/tests/support/tmp_path.rs"]
mod tmp_path;

use common::{compile_c, find_or_build_cdylib, write_phi4_and_lora};
use rustmlx::gguf::Gguf;
use rustmlx::lora::{LoraAdapter, LoraConfig, LoraTrainer, Targets, completion_mask};
use rustmlx::nn::LlamaModel;
use rustmlx::random::{DryBreakers, Key, SamplerChainParams, SamplerState, dry_breakers_from_tokenizer};
use rustmlx::tokenizer::Tokenizer;
use rustmlx::{Device, ExecMode};
use std::path::{Path, PathBuf};
use std::process::Command;
use tmp_path::TmpPath;

const PROMPT: [u32; 3] = [1, 4, 7];
const MAX_NEW: usize = 12;

/// The WordPiece vocabulary (16 tokens, one per model id) used for DRY sequence breakers.
const DRY_TOKENIZER_JSON: &str = r###"{
  "added_tokens": [{"id": 0, "content": "[PAD]", "special": true}, {"id": 1, "content": "[UNK]", "special": true}],
  "normalizer": {"type": "BertNormalizer", "lowercase": true},
  "pre_tokenizer": {"type": "BertPreTokenizer"},
  "model": {"type": "WordPiece", "unk_token": "[UNK]", "continuing_subword_prefix": "##",
    "vocab": {"[PAD]": 0, "[UNK]": 1, "a": 2, "b": 3, "c": 4, ":": 5, "d": 6, "e": 7, "f": 8, "g": 9,
              "h": 10, "i": 11, "j": 12, "k": 13, "l": 14, "m": 15}},
  "decoder": {"type": "WordPiece", "prefix": "##", "cleanup": true}
}"###;

/// Chain A: penalties + top-k / top-p / min-p / typical / top-n-sigma / XTC (seed 20261218).
fn params_a() -> SamplerChainParams {
    SamplerChainParams {
        temperature: 0.9,
        top_k: 10,
        top_p: 0.95,
        min_p: 0.1,
        typical_p: 0.98,
        repeat_last_n: 16,
        repeat_penalty: 1.15,
        frequency_penalty: 0.05,
        presence_penalty: 0.1,
        top_n_sigma: 3.0,
        xtc_probability: 0.5,
        xtc_threshold: 0.1,
        ..SamplerChainParams::default()
    }
}

/// Chain B: Mirostat v2 + DRY without a tokenizer (seed 7).
fn params_b() -> SamplerChainParams {
    SamplerChainParams {
        temperature: 1.0,
        mirostat: 2,
        mirostat_tau: 2.0,
        mirostat_eta: 0.5,
        dry_multiplier: 0.8,
        dry_allowed_length: 1,
        ..SamplerChainParams::default()
    }
}

/// Chain C: greedy + DRY with breaker `":"` resolved through `DRY_TOKENIZER_JSON` (seed 99).
fn params_c() -> SamplerChainParams {
    SamplerChainParams {
        dry_multiplier: 1.5,
        dry_allowed_length: 1,
        dry_sequence_breakers: vec![":".into()],
        ..SamplerChainParams::default()
    }
}

fn sampled(m: &LlamaModel, p: &SamplerChainParams, br: DryBreakers, seed: u64, stop: &[u32]) -> Vec<u32> {
    let mut st = SamplerState::new(p, br, &PROMPT);
    m.generate_with_sampler(&PROMPT, MAX_NEW, stop, p, &mut st, Key::new(seed), |_| {}).unwrap()
}

fn csv(v: &[u32]) -> String {
    v.iter().map(u32::to_string).collect::<Vec<_>>().join(",")
}

fn load(path: &Path, dev: Device) -> LlamaModel {
    Gguf::open(path, dev).unwrap().load_model().unwrap()
}

#[test]
fn sampled_generation_lora_and_exec_mode_match_the_rust_api() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let dylib = find_or_build_cdylib(&manifest_dir);
    let dylib_dir = dylib.parent().unwrap();
    let work = TmpPath::dir("rustmlx-capi-sampling", "work");
    let (model_path, lora_path, peft_dir) = (work.join("phi4.gguf"), work.join("lora.gguf"), work.join("peft"));
    write_phi4_and_lora(&model_path, &lora_path, 0x5341_4d50_4c45_4421);

    // Expected tokens from the Rust API.
    let cpu = load(&model_path, Device::Cpu);
    let greedy = cpu.generate_greedy(&PROMPT, MAX_NEW, &[], |_| {}).unwrap();
    let a = sampled(&cpu, &params_a(), DryBreakers::default(), 20261218, &[]);
    let b = sampled(&cpu, &params_b(), DryBreakers::default(), 7, &[]);
    let stop = [a[3]];
    let a_stop = sampled(&cpu, &params_a(), DryBreakers::default(), 20261218, &stop);
    assert!(a_stop.len() <= 4 && a_stop.last() == Some(&a[3]));
    assert_ne!(a, greedy, "chain A should not reduce to greedy decoding on this fixture");
    assert_ne!(b, greedy, "chain B should not reduce to greedy decoding on this fixture");
    let a_no_min_p = sampled(&cpu, &SamplerChainParams { min_p: 0.0, ..params_a() }, DryBreakers::default(), 20261218, &[]);
    assert_ne!(a, a_no_min_p, "min_p should matter in chain A on this fixture");
    let b_eta = sampled(&cpu, &SamplerChainParams { mirostat_eta: 0.1, ..params_b() }, DryBreakers::default(), 7, &[]);
    assert_ne!(b, b_eta, "mirostat_eta should matter in chain B on this fixture");
    let tok = Tokenizer::from_json(&rustmlx::json::parse_bytes(DRY_TOKENIZER_JSON.as_bytes()).unwrap()).unwrap();
    let pc = params_c();
    let c = sampled(&cpu, &pc, dry_breakers_from_tokenizer(&tok, &pc.dry_sequence_breakers).unwrap(), 99, &[]);
    assert_ne!(c, sampled(&cpu, &pc, DryBreakers::default(), 99, &[]), "the DRY breakers should matter on this fixture");

    let mut with_lora = load(&model_path, Device::Cpu);
    // The GGUF adapter saved as a PEFT directory (its target_modules name the adapted modules).
    LoraAdapter::load_gguf(&lora_path, &with_lora).unwrap().save_peft(&peft_dir).unwrap();

    // A PEFT adapter with a trained `modules_to_save` final norm: installing it replaces the
    // model's norm weight in place, so only a real detach (restore_into) gets the base logits back.
    let m2s_dir = work.join("peft-m2s");
    let mut tr_model = load(&model_path, Device::Cpu);
    let cfg = LoraConfig { r: 2, alpha: 4.0, target_modules: Targets::Modules(vec!["o_proj".into()]), modules_to_save: vec!["norm".into()], seed: 3, ..LoraConfig::default() };
    tr_model.adapter = Some(LoraAdapter::new(&tr_model, cfg).unwrap());
    let toks = [1u32, 4, 7, 2, 9, 11, 3, 5];
    let mut tr = LoraTrainer::new(&tr_model, 5e-2, 0.0).unwrap();
    for _ in 0..3 {
        tr.step(&mut tr_model, &toks, &completion_mask(3, toks.len())).unwrap();
    }
    tr_model.adapter.as_ref().unwrap().save(&m2s_dir).unwrap();
    LoraAdapter::load_gguf(&lora_path, &with_lora).unwrap().install_into(&mut with_lora).unwrap();
    let lora_greedy = with_lora.generate_greedy(&PROMPT, MAX_NEW, &[], |_| {}).unwrap();
    assert_ne!(lora_greedy, greedy, "the LoRA fixture should change greedy decoding");

    let mut fast = load(&model_path, Device::Gpu);
    fast.exec_mode = ExecMode::Fast;
    let fast_greedy = fast.generate_greedy(&PROMPT, MAX_NEW, &[], |_| {}).unwrap();
    let last_logits = |m: &LlamaModel| m.forward(&PROMPT, &mut m.new_cache(), true).unwrap().to_bits().unwrap();
    let fast_logits = last_logits(&fast);
    assert_ne!(fast_logits, last_logits(&cpu), "ExecMode::Fast should change the logits bits on this fixture");

    let expected = [csv(&greedy), csv(&a), csv(&b), csv(&stop), csv(&a_stop), csv(&lora_greedy), csv(&fast_greedy), csv(&fast_logits), csv(&c)];

    // C11 consumer.
    let c_src = manifest_dir.join("tests/c/sampling_lora.c");
    let c_bin = compile_c(&manifest_dir, dylib_dir, &c_src, &work.join("sampling_lora"));
    let c_run = Command::new(&c_bin).arg(&model_path).arg(&lora_path).args(&expected[..8]).arg(&m2s_dir).output().unwrap();
    assert!(
        c_run.status.success(),
        "C11 sampling / LoRA test failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&c_run.stdout),
        String::from_utf8_lossy(&c_run.stderr)
    );

    // Python consumer.
    let py_out = Command::new("python3")
        .arg("-B")
        .arg(manifest_dir.join("tests/py/sampling_lora.py"))
        .arg(&model_path)
        .arg(&peft_dir)
        .args(&expected)
        .arg(DRY_TOKENIZER_JSON)
        .env("PYTHONPATH", manifest_dir.join("python"))
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .env("RUSTMLX_CAPI_LIB", &dylib)
        .output()
        .unwrap();
    drop(work);
    assert!(
        py_out.status.success(),
        "Python sampling / LoRA test failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&py_out.stdout),
        String::from_utf8_lossy(&py_out.stderr)
    );
}
