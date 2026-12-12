use super::estimate::rows_before_growth;
use super::*;
use crate::alloc::fault;
use crate::nn::{Config, LlamaModel, Weights};
use crate::{Array, Device};

/// At the scale of the review finding (Qwen3-VL-4B: 8 KV heads x 4 query heads each, window
/// 32k + 4 sinks, chunk 512, bf16) a window-mode chunk's scores run in blocks of at most
/// KV_PREFILL_SCRATCH bytes instead of one block of over 1 GB.
#[test]
fn window_prefill_scores_are_split_within_the_scratch_budget() {
    let keys = 4 + 32_768 + 512 - 1;
    let row_bytes = 8 * 4 * keys * 2;
    let rows = prefill_block_rows(row_bytes, 512);
    assert!(rows > 1 && rows < 512 && rows * row_bytes <= KV_PREFILL_SCRATCH, "{rows} rows of {row_bytes} bytes");
    assert!(512 * row_bytes > 1_000_000_000, "the unsplit block is over 1 GB");
    assert_eq!(prefill_block_rows(100, 7), 7);
    assert_eq!(prefill_block_rows(usize::MAX, 7), 1);
}

#[test]
fn rows_before_growth_follows_the_growth_steps() {
    for (rows, from) in [(256, 0), (300, 256), (512, 256), (32_768, 16_384), (33_284, 32_768), (65_536, 32_768), (98_304, 65_536)] {
        assert_eq!(rows_before_growth(rows), from, "{rows}");
    }
}

/// Review finding: the window-mode estimate counted two blocks of KV_PREFILL_SCRATCH whatever
/// the block really is: too much for a short context (one block of `t` rows), too little when
/// one query row's scores exceed the scratch (the block is that one row).
#[test]
fn window_estimate_counts_the_real_score_block() {
    let m = KvDims { layers: 2, heads: 32, kv_heads: 8, head_dim: 128, dt: Dtype::BF16, device: Device::Gpu, attn: crate::AttnImpl::Exact };
    let dense = |keys: usize| 2 * 8 * keys * 128 * 2;
    let win = |w| KvCacheConfig { window: Some(w), ..Default::default() };
    const U: KvUse = KvUse::PromptThenDecode; // (every case: two layers of temporaries alive)
    // 10 tokens: one block of 10 query rows over 10 keys
    let row = 32 * 10 * 2;
    assert_eq!(estimate(&m, 10, 10, &win(64), U).transient_bytes, 2 * (dense(10) + 2 * 10 * row));
    // 4M-token window: one query row's scores (32 heads x 3M keys, 192 MB) exceed the scratch
    let keys = 3_000_000;
    let row = 32 * keys * 2;
    assert!(row > KV_PREFILL_SCRATCH);
    assert_eq!(estimate(&m, keys, keys, &win(1 << 22), U).transient_bytes, 2 * (dense(keys) + 2 * row));
    // at the 4B scale: 63 rows of 33283 keys per block (just under 128 MiB)
    let m4 = KvDims { layers: 36, ..m };
    let est = estimate(&m4, 1 << 20, 1 << 20, &KvCacheConfig { sinks: 4, ..win(32_768) }, U);
    assert_eq!(est.transient_bytes, 2 * (dense(33_283) + 2 * 63 * (32 * 33_283 * 2)));
}

// ---- rollback under a deterministic eval failure --------------------------------------------

const V: usize = 50;
const L: usize = 2;

/// A small Qwen3-style model (q/k norms, tied embeddings), bf16, built in memory.
fn model(dev: Device) -> LlamaModel {
    let (d, h, hkv, hd, f) = (32, 4, 2, 64, 64);
    let mut r = reference::rng::Rng::new(5);
    let mut w = std::collections::HashMap::new();
    let mut add = |name: String, shape: &[usize], scale: f32, center: f32| {
        let v: Vec<f32> = (0..shape.iter().product()).map(|_| center + r.uniform(-scale, scale)).collect();
        w.insert(name, Array::from_slice(&v, shape, dev).unwrap().astype(Dtype::BF16));
    };
    add("model.embed_tokens.weight".into(), &[V, d], 1.0, 0.0);
    for i in 0..L {
        let p = format!("model.layers.{i}");
        for (n, o, k) in [("q_proj", h * hd, d), ("k_proj", hkv * hd, d), ("v_proj", hkv * hd, d), ("o_proj", d, h * hd)] {
            add(format!("{p}.self_attn.{n}.weight"), &[o, k], 1.0 / (k as f32).sqrt(), 0.0);
        }
        for n in ["self_attn.q_norm", "self_attn.k_norm"] {
            add(format!("{p}.{n}.weight"), &[hd], 0.3, 1.0);
        }
        for (n, o, k) in [("gate_proj", f, d), ("up_proj", f, d), ("down_proj", d, f)] {
            add(format!("{p}.mlp.{n}.weight"), &[o, k], 1.0 / (k as f32).sqrt(), 0.0);
        }
        for n in ["input_layernorm", "post_attention_layernorm"] {
            add(format!("{p}.{n}.weight"), &[d], 0.3, 1.0);
        }
    }
    add("model.norm.weight".into(), &[d], 0.3, 1.0);
    let config = Config {
        hidden_size: d,
        num_layers: L,
        num_heads: h,
        num_kv_heads: hkv,
        head_dim: hd,
        intermediate_size: f,
        vocab_size: V,
        rms_norm_eps: 1e-6,
        rope_theta: 1e6,
        rope_scaling: Default::default(),
        tie_word_embeddings: Some(true),
        quantization: None,
        moe: None,
        hybrid: None,
        language_model_prefix: false,
    };
    LlamaModel::from_weights(config, &Weights::from_arrays(w), dev).unwrap()
}

fn tokens(n: usize, seed: u32) -> Vec<u32> {
    (0..n as u32).map(|i| (i.wrapping_mul(2654435761).wrapping_add(seed) >> 7) % V as u32).collect()
}

/// Bits of every row a query at `cache.len()` can still read (per layer, K and V of each KV
/// head at the visible positions below `len`).
fn visible_rows(cache: &KvCache) -> Vec<u32> {
    let lay = cache.config().layout();
    let vis = lay.visible(cache.len());
    let mut out = vec![];
    for layer in 0..L {
        let Some((k, v)) = cache.stores(layer) else { continue };
        for st in [k, v] {
            let (hkv, rows, e) = (st.shape()[1], st.shape()[2], st.shape()[3]);
            let bits = st.to_bits().unwrap();
            for h in 0..hkv {
                for l in 0..vis.n.saturating_sub(1) {
                    let at = (h * rows + lay.row(vis.pos(l))) * e;
                    out.extend_from_slice(&bits[at..at + e]);
                }
            }
        }
    }
    out
}

/// Review findings: (1) rollback re-evaluated every store, the failed chunk's pending graph
/// included, so a deterministic failure (an out-of-memory) failed again and poisoned the
/// cache; (2) after a failed first chunked call on a fresh cache, `len` was 0 but the stores
/// were populated. Here every allocation from the n-th on fails, persistently, for n across
/// the whole call (building the graph, saving rows, every chunk's evaluation): each failure
/// rolls back without evaluating the failed chunk again (the write-backs run in place, with
/// no allocation), the cache is not poisoned, the length and visible rows are unchanged (a
/// fresh cache is empty again), and a retry gives the bits of a fresh run. (3) A failing
/// chunk that grows the stores (full and q8, 250 of 256 rows cached) poisoned the cache: the
/// growth reads the old store through a view, so no handle to it survived. (4) On the CPU
/// stream (which never writes in place) window mode's write-backs allocated, and failed too.
#[test]
fn rollback_after_a_persistent_failure_reruns_nothing() {
    let _serial = fault::GPU_COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let models = [(Device::Gpu, model(Device::Gpu)), (Device::Cpu, model(Device::Cpu))];
    let w = |window, sinks, chunk| KvCacheConfig { window: Some(window), sinks, prefill_chunk: Some(chunk), ..Default::default() };
    let cfgs = [
        ("full chunked", KvCacheConfig { prefill_chunk: Some(4), ..Default::default() }),
        ("q8 full chunked", KvCacheConfig { prefill_chunk: Some(4), quant: Some(KvQuant::Q8), ..Default::default() }),
        ("window 8 + 2 sinks", w(8, 2, 4)),
        ("q8 window 6 + 3 sinks", KvCacheConfig { quant: Some(KvQuant::Q8), ..w(6, 3, 2) }),
    ];
    let good = tokens(15, 8);
    for ((dev, m), (name, cfg)) in models.iter().flat_map(|dm| cfgs.iter().map(move |c| (dm, *c))) {
        let name = format!("{name} {dev:?}");
        // full mode: 250 cached tokens of 256 rows, so the call's second chunk grows the stores
        // (on the CPU only that case: the rollback through the old buffer's weak handle)
        let lens: &[usize] = match (cfg.window, dev) {
            (None, Device::Gpu) => &[0, 20, 250],
            (None, Device::Cpu) => &[250],
            _ => &[0, 20],
        };
        for prefix in lens.iter().map(|&n| tokens(n, 7)) {
            let cache_with_prefix = || {
                let mut cache = m.new_cache_with(cfg).unwrap();
                if !prefix.is_empty() {
                    m.forward(&prefix, &mut cache, true).unwrap().eval().unwrap();
                }
                cache
            };
            m.forward(&good, &mut cache_with_prefix(), false).unwrap().eval().unwrap(); // warm the plan caches
            let mut fresh = cache_with_prefix();
            let n0 = fault::count();
            let y = m.forward(&good, &mut fresh, false).unwrap();
            let allocs = fault::count() - n0;
            let (want, want_next) = (y.to_bits().unwrap(), m.forward(&[3], &mut fresh, true).unwrap().to_bits().unwrap());
            let mut failures = 0;
            // every second allocation of the call when it grows (the growing chunk included)
            let step = if prefix.len() == 250 && *dev == Device::Gpu { 2 } else { (allocs / 24).max(1) };
            for n in (0..allocs).step_by(step) {
                let mut cache = cache_with_prefix();
                let (before, cap) = (visible_rows(&cache), cache.capacity());
                fault::fail_after(n);
                let r = m.forward(&good, &mut cache, false);
                fault::clear();
                let Err(err) = r else {
                    // (a concurrent plan-cache test can change the count by a few)
                    assert!(n + 32 > allocs, "{name}: allocation {n} of {allocs} did not fail");
                    continue;
                };
                assert!(format!("{err}").contains("injected"), "{name}: {err}");
                failures += 1;
                assert!(!cache.poisoned, "{name} prefix {}: allocation {n} of {allocs}: rollback failed", prefix.len());
                assert_eq!(cache.len(), prefix.len(), "{name}: length after a failure at allocation {n}");
                assert!(visible_rows(&cache) == before, "{name}: visible rows changed by a failure at allocation {n}");
                if prefix.is_empty() {
                    assert!((0..L).all(|l| cache.stores(l).is_none()), "{name}: a fresh cache kept stores after a failure at allocation {n}");
                    assert_eq!((cap, cache.capacity(), cache.bytes()), (0, 0, 0));
                }
                assert!(m.forward(&good, &mut cache, false).unwrap().to_bits().unwrap() == want, "{name}: retry after allocation {n} != fresh run");
                assert!(m.forward(&[3], &mut cache, true).unwrap().to_bits().unwrap() == want_next, "{name}: next step after allocation {n}");
            }
            assert!(failures >= 10, "{name}: {failures} failure points");
        }
    }
}
