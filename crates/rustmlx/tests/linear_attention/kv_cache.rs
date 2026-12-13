//! Hybrids in the KV cache: atomic chunked calls, KV modes, and the memory estimates.

use super::*;

/// A chunked forward is atomic for the recurrent states too: a failure in the last chunk leaves
/// the length, the KV rows and every conv/S state exactly as before the call, and a retry equals
/// a fresh run bit for bit (logits, states, the next step).
#[test]
pub(crate) fn failed_chunked_forward_restores_linear_states() {
    let _g = super::serial();
    use rustmlx::nn::KvCacheConfig;
    let dir = synth_model(&HYBRID, 7, "atomic");
    let cfgs = [
        KvCacheConfig { prefill_chunk: Some(4), ..Default::default() },
        KvCacheConfig { window: Some(8), sinks: 2, prefill_chunk: Some(4), ..Default::default() },
    ];
    let (prefix, good) = (tokens(9, 7), tokens(15, 8));
    let mut bad = good.clone();
    bad[14] = V as u32; // out of range: refused while building the last chunk
    for dev in [Device::Gpu, Device::Cpu] {
        let m = LlamaModel::load(&dir, dev).unwrap();
        for cfg in cfgs {
            let mut fresh = m.new_cache_with(cfg).unwrap();
            m.forward(&prefix, &mut fresh, true).unwrap().eval().unwrap();
            let want = m.forward(&good, &mut fresh, false).unwrap().to_bits().unwrap();
            let want_states = linear_states(&m, &fresh);
            let want_next = m.forward(&[3], &mut fresh, true).unwrap().to_bits().unwrap();

            let mut cache = m.new_cache_with(cfg).unwrap();
            m.forward(&prefix, &mut cache, true).unwrap().eval().unwrap();
            let before = linear_states(&m, &cache);
            assert!(m.forward(&bad, &mut cache, false).is_err());
            assert_eq!(cache.len(), prefix.len(), "{dev:?} {cfg:?}: length advanced");
            assert!(linear_states(&m, &cache) == before, "{dev:?} {cfg:?}: conv/S states changed by a failed call");
            let got = m.forward(&good, &mut cache, false).unwrap().to_bits().unwrap();
            assert!(got == want, "{dev:?} {cfg:?}: retry logits != fresh run");
            assert!(linear_states(&m, &cache) == want_states, "{dev:?} {cfg:?}: retry states != fresh run");
            assert!(m.forward(&[3], &mut cache, true).unwrap().to_bits().unwrap() == want_next, "{dev:?} {cfg:?}: next step");
        }
    }
}

/// KV cache modes apply to the full-attention layers only; the linear layers keep their
/// constant-size states. A window (with sinks) and a q8 cache on a hybrid: GPU == CPU, and one
/// call == chunks == token-by-token decode in each mode.
#[test]
pub(crate) fn kv_modes_on_hybrid_models() {
    let _g = super::serial();
    use rustmlx::nn::KvCacheConfig;
    let dir = synth_model(&HYBRID, 8, "modes");
    let toks = tokens(26, 9);
    let cfgs = [
        KvCacheConfig { window: Some(8), sinks: 2, prefill_chunk: Some(5), ..Default::default() },
        KvCacheConfig { quant: Some(rustmlx::kvcache::KvQuant::Q8), ..Default::default() },
        KvCacheConfig { window: Some(6), sinks: 1, quant: Some(rustmlx::kvcache::KvQuant::Q8), prefill_chunk: Some(3), ..Default::default() },
    ];
    for cfg in cfgs {
        let mut per_dev = vec![];
        for dev in [Device::Gpu, Device::Cpu] {
            let m = LlamaModel::load(&dir, dev).unwrap();
            let mut c = m.new_cache_with(cfg).unwrap();
            let one = m.forward(&toks, &mut c, false).unwrap().to_bits().unwrap();
            let st = linear_states(&m, &c);
            let mut d = m.new_cache_with(cfg).unwrap();
            let mut steps = vec![];
            for t in &toks {
                steps.extend(m.forward(&[*t], &mut d, false).unwrap().to_bits().unwrap());
            }
            assert!(steps == one, "{dev:?} {cfg:?}: decode != one call");
            assert!(linear_states(&m, &d) == st, "{dev:?} {cfg:?}: decode states != one call");
            per_dev.push((one, st));
        }
        assert!(per_dev[0] == per_dev[1], "{cfg:?}: GPU != CPU");
    }
}

/// `kv_estimate` counts KV rows for the attention layers only, plus the linear states.
#[test]
pub(crate) fn kv_estimate_counts_linear_states() {
    let _g = super::serial();
    let dir = synth_model(&HYBRID, 10, "estimate");
    let m = LlamaModel::load(&dir, Device::Gpu).unwrap();
    let mut cache = m.new_cache();
    m.forward(&tokens(20, 1), &mut cache, true).unwrap().eval().unwrap();
    let est = m.kv_estimate(20, 20, &Default::default(), rustmlx::kvcache::KvUse::PromptThenDecode);
    // every buffer page-rounded, as allocated, in both `bytes()` and the estimate
    let page = |b: usize| b.div_ceil(16 << 10) * (16 << 10);
    let states = 6 * (page((KC - 1) * C * 2) + page(HV * DV * DK * 4 + HV * DV * 4));
    assert_eq!(cache.bytes(), est.bytes, "stored bytes != estimate");
    let dims = rustmlx::kvcache::KvDims { layers: 2, heads: H, kv_heads: HKV, head_dim: HD, dt: Dtype::BF16, device: rustmlx::Device::Gpu, attn: rustmlx::AttnImpl::Exact };
    let attn_only = rustmlx::kvcache::estimate(&dims, 20, 20, &Default::default(), rustmlx::kvcache::KvUse::PromptThenDecode);
    assert_eq!(est.bytes, attn_only.bytes + states);
    assert!(est.peak_bytes >= est.bytes + attn_only.growth_bytes);
}

/// Review findings: the estimates overflowed at huge contexts (`bucket` of a saturated store
/// wrapped to 0 in release and panicked in debug; the CPU window checkpoint and the linear
/// states too). They saturate now. And a `MultiTurn` cache without a chunk sized the largest
/// multi-token call as the prompt, though a later call can be up to `context - prompt` long.
#[test]
pub(crate) fn hybrid_estimates_saturate_and_count_a_later_long_call() {
    let _g = super::serial();
    use rustmlx::kvcache::{KvQuant, KvUse};
    use rustmlx::nn::KvCacheConfig;
    let dir = synth_model(&HYBRID, 13, "huge");
    for dev in [Device::Gpu, Device::Cpu] {
        let m = LlamaModel::load(&dir, dev).unwrap();
        let huge = 1usize << 60;
        for cfg in [
            KvCacheConfig::default(),
            KvCacheConfig { prefill_chunk: Some(512), ..Default::default() },
            KvCacheConfig { window: Some(1 << 20), sinks: 4, ..Default::default() },
            KvCacheConfig { window: Some(huge / 2), sinks: 4, prefill_chunk: Some(512), ..Default::default() },
            KvCacheConfig { quant: Some(KvQuant::Q8), ..Default::default() },
        ] {
            for usage in [KvUse::PromptThenDecode, KvUse::MultiTurn] {
                for prompt in [1, huge / 2, huge] {
                    let e = m.kv_estimate(prompt, huge, &cfg, usage);
                    assert!(e.peak_bytes >= e.bytes && e.bytes > 0, "{cfg:?} {usage:?} {prompt}: {e:?}");
                }
            }
        }
        let ptd = m.kv_estimate(10, 1000, &KvCacheConfig::default(), KvUse::PromptThenDecode);
        let mt = m.kv_estimate(10, 1000, &KvCacheConfig::default(), KvUse::MultiTurn);
        // per linear layer, a 990-token call's y rows (Hv * Dv f32 each) instead of 10 tokens'
        let rows = |t: usize| t * HV * DV * 4;
        assert!(mt.transient_bytes >= ptd.transient_bytes + 6 * (rows(990) - rows(10)) - 6 * (16 << 10), "MultiTurn sizes the later call: {} vs {}", mt.transient_bytes, ptd.transient_bytes);
    }
}
