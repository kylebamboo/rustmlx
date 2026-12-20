//! The generic (DeepSeek2 / GLM) MTP generation loop's guards, the hidden state MTP reads, the
//! cascade under coupled sampling, and loading the MTP blocks only when MTP will run.

use super::fixture::{build_synthetic_deepseek2_mtp_gguf, load};
use rustmlx::gguf::GgufLoadOptions;
use rustmlx::kvcache::KvCacheConfig;
use rustmlx::nn::LlamaModel;
use rustmlx::random::{DryBreakers, Key, SamplerChainParams, SamplerState};
use rustmlx::{Device, Dtype, Result};

fn model(tag: &str, blocks: usize, dev: Device) -> LlamaModel {
    let bytes = build_synthetic_deepseek2_mtp_gguf("deepseek2", blocks, true, false, 64).unwrap();
    load(tag, &bytes, dev, GgufLoadOptions::default()).unwrap()
}

/// Plain decoding of `prompt` after `ctx` was already decoded into a cache of config `kv`.
fn plain(model: &LlamaModel, kv: KvCacheConfig, ctx: &[u32], prompt: &[u32], n: usize, params: &SamplerChainParams) -> Vec<u32> {
    let mut cache = model.new_cache_with(kv).unwrap();
    if !ctx.is_empty() {
        model.forward(ctx, &mut cache, true).unwrap();
    }
    let mut st = SamplerState::new(params, DryBreakers::default(), prompt);
    model.generate_with_sampler_in(&mut cache, prompt, n, &[], params, &mut st, Key::new(5), &mut |_| {}).unwrap()
}

/// With a cache that already holds context the MTP state cannot follow the main cache:
/// generation falls back to plain decoding (no proposals, same tokens). Invalid sampler
/// parameters are refused before any prefill.
#[test]
fn generic_mtp_loop_falls_back_where_mtp_state_cannot_follow() -> Result<()> {
    let m = model("generic_guard", 1, Device::Cpu);
    let head = m.mtp_head().expect("MTP head");
    let params = SamplerChainParams { temperature: 0.0, ..Default::default() };
    let prompt = [5u32, 9, 14, 2, 31];
    let (kv, ctx) = (KvCacheConfig::default(), [7u32, 8, 9, 10]);
    let want = plain(&m, kv, &ctx, &prompt, 10, &params);
    let mut cache = m.new_cache_with(kv)?;
    m.forward(&ctx, &mut cache, true)?;
    let mut ms = head.new_state(kv);
    let mut st = SamplerState::new(&params, DryBreakers::default(), &prompt);
    let (toks, _, prop) =
        head.generate_with_sampler_in(&m, &mut cache, &mut ms, &prompt, 10, &[], &params, &mut st, Key::new(5), 3, &mut |_| {})?;
    assert_eq!(prop, 0, "MTP must not draft on a cache that already holds context");
    assert_eq!(toks, want);
    let bad = SamplerChainParams { repeat_penalty: 0.0, ..Default::default() };
    let mut cache = m.new_cache_with(KvCacheConfig::default())?;
    let mut ms = head.new_state(KvCacheConfig::default());
    let mut st = SamplerState::new(&params, DryBreakers::default(), &prompt);
    let res = head.generate_with_sampler_in(&m, &mut cache, &mut ms, &prompt, 4, &[], &bad, &mut st, Key::new(5), 3, &mut |_| {});
    assert!(res.is_err(), "invalid sampler parameters must be refused");
    assert!(cache.is_empty(), "refused before any prefill");
    Ok(())
}

/// MTP reads the main model's hidden after the final `output_norm` (the reference's `h_nextn`):
/// projecting the captured hidden through the LM head reproduces the model's logits.
#[test]
fn mtp_reads_the_post_norm_hidden_state() -> Result<()> {
    let m = model("post_norm", 1, Device::Cpu);
    let prompt = [3u32, 11, 25, 7, 42, 19];
    let mut cache = m.new_cache_with(KvCacheConfig::default())?;
    cache.set_mtp_capture(true);
    let logits = m.forward(&prompt, &mut cache, false)?;
    let h = cache.take_mtp_hidden().expect("captured hidden");
    assert_eq!(h.shape(), &[1, prompt.len(), 64]);
    let head = m.lm_head.as_ref().expect("synthetic model has an output head");
    let re = head.forward_with(&h.try_reshape(&[prompt.len(), 64])?, m.effective_matmul())?;
    let (a, b) = (logits.try_astype(Dtype::F32)?.to_vec()?, re.try_astype(Dtype::F32)?.to_vec()?);
    let max_diff = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
    assert!(max_diff < 1e-4, "LM head of the captured hidden differs from the logits by {max_diff}");
    Ok(())
}

/// Multi-block cascades stay lossless under greedy and coupled Philox sampling, on CPU and GPU.
#[test]
fn deepseek2_multi_block_mtp_lossless_greedy_and_sampled() -> Result<()> {
    let prompt = [3u32, 11, 25, 7, 42, 19, 8, 8, 30];
    for blocks in [2usize, 3] {
        for dev in [Device::Cpu, Device::Gpu] {
            let m = model(&format!("lossless{blocks}_{dev:?}"), blocks, dev);
            let head = m.mtp_head().expect("MTP head");
            for (temp, top_k, top_p) in [(0.0f32, 0usize, 1.0f32), (0.8, 24, 0.95)] {
                let params = SamplerChainParams { temperature: temp, top_k, top_p, ..Default::default() };
                let want = plain(&m, KvCacheConfig::default(), &[], &prompt, 24, &params);
                for k in 1..=3 {
                    let mut cache = m.new_cache_with(KvCacheConfig::default())?;
                    let mut ms = head.new_state(KvCacheConfig::default());
                    let mut st = SamplerState::new(&params, DryBreakers::default(), &prompt);
                    let (toks, _, prop) = head.generate_with_sampler_in(
                        &m, &mut cache, &mut ms, &prompt, 24, &[], &params, &mut st, Key::new(5), k, &mut |_| {},
                    )?;
                    assert!(prop > 0, "{blocks} blocks {dev:?} temp={temp} K={k}: no proposals");
                    assert_eq!(toks, want, "{blocks} blocks {dev:?} temp={temp} K={k}: not lossless");
                }
            }
        }
    }
    Ok(())
}

/// `skip_mtp` leaves the `nextn` blocks unloaded, and loaded MTP blocks count towards the
/// model's resident weight bytes (serve memory budgets and auto slots use them).
#[test]
fn mtp_blocks_load_only_when_wanted_and_are_counted() -> Result<()> {
    let with = build_synthetic_deepseek2_mtp_gguf("deepseek2", 1, true, false, 64)?;
    let stripped = build_synthetic_deepseek2_mtp_gguf("deepseek2", 1, false, false, 64)?;
    let full = load("load_full", &with, Device::Cpu, GgufLoadOptions::default())?;
    let skipped = load("load_skip", &with, Device::Cpu, GgufLoadOptions { skip_mtp: true, ..Default::default() })?;
    let bare = load("load_bare", &stripped, Device::Cpu, GgufLoadOptions::default())?;
    assert!(full.mtp_head().is_some());
    assert!(skipped.mtp_head().is_none(), "skip_mtp must not load the MTP head");
    assert!(
        full.weight_bytes() > bare.weight_bytes(),
        "MTP blocks must be counted: {} vs {}",
        full.weight_bytes(),
        bare.weight_bytes()
    );
    assert_eq!(skipped.weight_bytes(), bare.weight_bytes(), "skipped MTP blocks must hold no weights");
    Ok(())
}
