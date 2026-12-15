//! Tests for Phase 3 unified speculative decoding (`rustmlx::spec`):
//! - `AdaptiveK` EMA ramp-up / throttle-down bounds
//! - `verify_draft_logits` greedy & Leviathan/Chen rejection sampling
//! - End-to-end `DraftModelProposer` + `generate_speculative`:
//!   - identical draft -> 100% token-identical to autoregressive greedy + 100% acceptance
//!   - mismatched draft -> 100% token-identical to autoregressive greedy despite rollbacks
//!   - non-greedy (`temp = 0.7`) -> 100% accept on identical draft, clean sync on mismatch

use reference::rng::Rng;
use rustmlx::kvcache::KvCacheConfig;
use rustmlx::nn::LlamaModel;
use rustmlx::random::{DryBreakers, Key, SamplerChainParams, SamplerState};
use rustmlx::spec::{
    AdaptiveK, DraftModelProposer, DraftProposal, MAX_SPEC_DRAFT_K, generate_speculative,
    verify_draft_logits,
};
use rustmlx::{Array, Device, Dtype, ExecMode, Result};
use std::collections::HashMap;

fn tiny_qwen3(dev: Device, seed: u64, exec_mode: ExecMode) -> Result<LlamaModel> {
    let (d, h, hkv, hd, f, vocab, layers) = (64usize, 4usize, 2usize, 32usize, 96usize, 80usize, 2usize);
    let cfg = format!(
        r#"{{"model_type":"qwen3","hidden_size":{d},"num_hidden_layers":{layers},"num_attention_heads":{h},"num_key_value_heads":{hkv},"head_dim":{hd},
        "intermediate_size":{f},"vocab_size":{vocab},"rms_norm_eps":1e-06,"rope_theta":1000000.0,"tie_word_embeddings":false}}"#
    );
    let config = rustmlx::nn::Config::from_json(&rustmlx::json::parse(&cfg)?)?;
    let mut r = Rng::new(seed);
    let mut wts = HashMap::new();
    let mut add = |name: String, shape: Vec<usize>, scale: f32, center: f32| -> Result<()> {
        let n: usize = shape.iter().product();
        let v: Vec<f32> = (0..n).map(|_| center + r.uniform(-scale, scale)).collect();
        wts.insert(name, Array::from_slice(&v, &shape, dev)?.try_astype(Dtype::BF16)?);
        Ok(())
    };
    add("model.embed_tokens.weight".into(), vec![vocab, d], 1.0, 0.0)?;
    for i in 0..layers {
        let p = format!("model.layers.{i}");
        for (n, o, k) in [
            ("q_proj", h * hd, d),
            ("k_proj", hkv * hd, d),
            ("v_proj", hkv * hd, d),
            ("o_proj", d, h * hd),
        ] {
            add(format!("{p}.self_attn.{n}.weight"), vec![o, k], 1.0 / (k as f32).sqrt(), 0.0)?;
        }
        add(format!("{p}.self_attn.q_norm.weight"), vec![hd], 0.3, 1.0)?;
        add(format!("{p}.self_attn.k_norm.weight"), vec![hd], 0.3, 1.0)?;
        add(format!("{p}.mlp.gate_proj.weight"), vec![f, d], 1.0 / (d as f32).sqrt(), 0.0)?;
        add(format!("{p}.mlp.up_proj.weight"), vec![f, d], 1.0 / (d as f32).sqrt(), 0.0)?;
        add(format!("{p}.mlp.down_proj.weight"), vec![d, f], 1.0 / (f as f32).sqrt(), 0.0)?;
        add(format!("{p}.input_layernorm.weight"), vec![d], 0.3, 1.0)?;
        add(format!("{p}.post_attention_layernorm.weight"), vec![d], 0.3, 1.0)?;
    }
    add("model.norm.weight".into(), vec![d], 0.3, 1.0)?;
    add("lm_head.weight".into(), vec![vocab, d], 1.0 / (d as f32).sqrt(), 0.0)?;
    let mut m = LlamaModel::from_weights(config, &rustmlx::nn::Weights::from_arrays(wts), dev)?;
    m.exec_mode = exec_mode;
    Ok(m)
}

#[test]
fn adaptive_k_ramps_and_throttles() {
    let mut ak = AdaptiveK::new(3, 99);
    assert_eq!(ak.current(), 3);
    for _ in 0..10 {
        ak.update(3, 3);
    }
    assert_eq!(ak.current(), MAX_SPEC_DRAFT_K);
    assert!(ak.ema_alpha() >= 0.75);

    for _ in 0..15 {
        ak.update(0, 4);
    }
    assert_eq!(ak.current(), 1);
    assert!(ak.ema_alpha() < 0.40);
}

#[test]
fn verify_draft_logits_greedy_and_rejection() -> Result<()> {
    let r0 = [0.1f32, 5.0, 0.2, 0.3]; // argmax = 1
    let r1 = [0.1f32, 0.2, 6.0, 0.3]; // argmax = 2
    let r2 = [4.0f32, 0.2, 0.1, 0.3]; // argmax = 0 (bonus)
    let rows: Vec<&[f32]> = vec![&r0, &r1, &r2];
    let mut rng = Rng::new(7);

    // Greedy all-accept
    let p_ok = DraftProposal { tokens: vec![1, 2], draft_probs: vec![] };
    let out = verify_draft_logits(&rows, &p_ok, 0.0, &mut rng)?;
    assert_eq!(out.accepted, 2);
    assert_eq!(out.emitted, vec![1, 2, 0]);

    // Greedy reject at index 1
    let p_rej = DraftProposal { tokens: vec![1, 3], draft_probs: vec![] };
    let out = verify_draft_logits(&rows, &p_rej, 0.0, &mut rng)?;
    assert_eq!(out.accepted, 1);
    assert_eq!(out.emitted, vec![1, 2]);

    // Non-greedy identical distribution -> 100% accept
    let softmax = |xs: &[f32]| -> Vec<f32> {
        let m = xs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let ex: Vec<f32> = xs.iter().map(|&x| (x - m).exp()).collect();
        let s: f32 = ex.iter().sum();
        ex.into_iter().map(|e| e / s).collect()
    };
    let p_same = DraftProposal {
        tokens: vec![1, 2],
        draft_probs: vec![softmax(&r0), softmax(&r1)],
    };
    let out = verify_draft_logits(&rows, &p_same, 1.0, &mut rng)?;
    assert_eq!(out.accepted, 2);
    assert_eq!(out.emitted.len(), 3);
    assert_eq!(&out.emitted[..2], &[1, 2]);
    Ok(())
}

#[test]
fn speculative_greedy_identical_draft_100pct_accept() -> Result<()> {
    let dev = Device::Gpu;
    let target = tiny_qwen3(dev, 101, ExecMode::Exact)?;
    let draft = tiny_qwen3(dev, 101, ExecMode::Exact)?;
    let prompt = [3u32, 17, 42, 9, 55];
    let max_new = 24usize;

    // Autoregressive greedy reference
    let mut ref_cache = target.new_cache();
    let params = SamplerChainParams::default();
    let mut st = SamplerState::new(&params, DryBreakers::default(), &prompt);
    let expected = target.generate_with_sampler_in(
        &mut ref_cache,
        &prompt,
        max_new,
        &[],
        &params,
        &mut st,
        Key::new(0),
        |_| {},
    )?;

    // Speculative with identical draft
    let mut spec_cache = target.new_cache();
    let mut proposer = DraftModelProposer::new(&draft, KvCacheConfig::default())?;
    let mut streamed = Vec::new();
    let (got, stats) = generate_speculative(
        &target,
        &mut spec_cache,
        &mut proposer,
        &prompt,
        max_new,
        0.0,
        3,
        5,
        0,
        |_| false,
        |t| {
            streamed.push(t);
            Ok(())
        },
    )?;

    assert_eq!(got, expected, "speculative greedy must match autoregressive token-for-token");
    assert_eq!(streamed, expected);
    assert_eq!(stats.total_accepted, stats.total_drafted);
    assert!(stats.total_drafted > 0);
    assert_eq!(stats.final_k, 5, "AdaptiveK should ramp to max_k under 100% acceptance");
    Ok(())
}

#[test]
fn speculative_greedy_mismatched_draft_exact_parity() -> Result<()> {
    let dev = Device::Gpu;
    let target = tiny_qwen3(dev, 202, ExecMode::Exact)?;
    let draft = tiny_qwen3(dev, 999, ExecMode::Exact)?; // completely different weights
    let prompt = [5u32, 12, 31, 7];
    let max_new = 20usize;

    let mut ref_cache = target.new_cache();
    let params = SamplerChainParams::default();
    let mut st = SamplerState::new(&params, DryBreakers::default(), &prompt);
    let expected = target.generate_with_sampler_in(
        &mut ref_cache,
        &prompt,
        max_new,
        &[],
        &params,
        &mut st,
        Key::new(0),
        |_| {},
    )?;

    let mut spec_cache = target.new_cache();
    let mut proposer = DraftModelProposer::new(&draft, KvCacheConfig::default())?;
    let (got, stats) = generate_speculative(
        &target,
        &mut spec_cache,
        &mut proposer,
        &prompt,
        max_new,
        0.0,
        4,
        4,
        0,
        |_| false,
        |_| Ok(()),
    )?;

    assert_eq!(got, expected, "mismatched draft must still yield exact greedy target tokens");
    assert!(stats.total_accepted < stats.total_drafted, "mismatched draft should trigger rejections");
    assert_eq!(stats.emitted_tokens, max_new);
    Ok(())
}

#[test]
fn speculative_nongreedy_identical_and_mismatched() -> Result<()> {
    let dev = Device::Gpu;
    let target = tiny_qwen3(dev, 303, ExecMode::Fast)?;
    let same = tiny_qwen3(dev, 303, ExecMode::Fast)?;
    let diff = tiny_qwen3(dev, 404, ExecMode::Fast)?;
    let prompt = [1u32, 2, 3, 4];

    // Identical draft at temp=0.7 -> 100% acceptance
    let mut c1 = target.new_cache();
    let mut p1 = DraftModelProposer::new(&same, KvCacheConfig::default())?;
    let (out1, st1) = generate_speculative(
        &target,
        &mut c1,
        &mut p1,
        &prompt,
        16,
        0.7,
        3,
        4,
        42,
        |_| false,
        |_| Ok(()),
    )?;
    assert_eq!(out1.len(), 16);
    assert_eq!(st1.total_accepted, st1.total_drafted);

    // Mismatched draft at temp=0.7 -> clean completion + KV sync
    let mut c2 = target.new_cache();
    let mut p2 = DraftModelProposer::new(&diff, KvCacheConfig::default())?;
    let (out2, st2) = generate_speculative(
        &target,
        &mut c2,
        &mut p2,
        &prompt,
        16,
        0.7,
        3,
        4,
        42,
        |_| false,
        |_| Ok(()),
    )?;
    assert_eq!(out2.len(), 16);
    assert_eq!(st2.emitted_tokens, 16);
    Ok(())
}
