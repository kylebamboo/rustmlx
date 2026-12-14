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
    let rows = block_rows(row_bytes, 512); // the rule (prefill_block_rows also reads a test knob)
    assert!(rows > 1 && rows < 512 && rows * row_bytes <= KV_PREFILL_SCRATCH, "{rows} rows of {row_bytes} bytes");
    assert!(512 * row_bytes > 1_000_000_000, "the unsplit block is over 1 GB");
    assert_eq!(block_rows(100, 7), 7);
    assert_eq!(block_rows(usize::MAX, 7), 1);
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
        layer_attn: None,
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
            let base_cache = {
                let mut cache = m.new_cache_with(cfg).unwrap();
                if !prefix.is_empty() {
                    m.forward(&prefix, &mut cache, true).unwrap().eval().unwrap();
                }
                cache
            };
            let cache_with_prefix = || base_cache.deep_clone_for_tests().unwrap();
            m.forward(&good, &mut cache_with_prefix(), false).unwrap().eval().unwrap(); // warm the plan caches
            let mut fresh = cache_with_prefix();
            let n0 = fault::count();
            let y = m.forward(&good, &mut fresh, false).unwrap();
            let allocs = fault::count() - n0;
            let (want, want_next) = (y.to_bits().unwrap(), m.forward(&[3], &mut fresh, true).unwrap().to_bits().unwrap());
            let mut failures = 0;
            let step = if prefix.len() == 250 && *dev == Device::Gpu { (allocs / 32).max(2) } else { (allocs / 20).max(1) };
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

/// The KV kernels skip rows past the call's (batch index >= B): a pass dispatched over more rows
/// than a partial query chunk holds (the `heads * c` for `heads * cc` mutant) must not write
/// into the output's page padding. The output buffer is a pooled one pre-filled with a
/// sentinel; after a forced-chunk run every padding byte still holds it. Detects the unguarded
/// kernels under that mutant (an out-of-bounds write the bit tests cannot see).
#[test]
fn kv_attention_never_writes_past_its_rows() {
    let _g = fault::GPU_COUNTERS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    /// Restores the process-wide schedule knobs when dropped, also when a check panics (they never
    /// change a bit, and the estimate and the pure rule functions ignore them).
    struct Knobs;
    impl Drop for Knobs {
        fn drop(&mut self) {
            QUERY_CHUNK_ROWS.store(0, std::sync::atomic::Ordering::Relaxed);
            crate::eval::SCRATCH_CAP_FORCE.store(0, std::sync::atomic::Ordering::Relaxed);
        }
    }
    // 36 heads (G = 9), 3 query rows, d = 200, f32: 86400 output bytes in a 98304-byte buffer
    let (h, hkv, tq, d, rows) = (36, 4, 3, 200, 603);
    let dev = Device::Gpu;
    let ramp = |n: usize, k: usize| -> Vec<f32> { (0..n).map(|e| ((e * k) % 97) as f32 / 48.0 - 1.0).collect() };
    let q = Array::from_slice(&ramp(h * tq * d, 7), &[1, h, tq, d], dev).unwrap();
    let k = Array::from_slice(&ramp(hkv * rows * d, 11), &[1, hkv, rows, d], dev).unwrap();
    let v = Array::from_slice(&ramp(hkv * rows * d, 13), &[1, hkv, rows, d], dev).unwrap();
    for a in [&q, &k, &v] {
        a.eval().unwrap();
    }
    let out = h * tq * d * 4;
    let size = crate::alloc::bucket(out);
    assert!(size > out + 2 * d * 4, "padding past the output");
    let row_bytes = rows * 4; // visible keys of the last row: positions 0 ..= 602
    // query chunks of 2 (the last holds 1 row of each head), passes of 2 * h rows
    let _knobs = Knobs;
    QUERY_CHUNK_ROWS.store(2, std::sync::atomic::Ordering::Relaxed);
    crate::eval::SCRATCH_CAP_FORCE.store(2 * h * row_bytes, std::sync::atomic::Ordering::Relaxed);
    let mut checked = false;
    for _ in 0..5 {
        crate::alloc::clear_cache();
        let mut seed = Storage::alloc(out).unwrap();
        seed.write(0, &vec![0xA5u8; size]).unwrap();
        drop(seed); // to the pool: the output's allocation (the only one of its size) takes it
        let o = Array::try_kv_attention(&q, &k, &v, 0.125, 600, KvLayout::FULL, None).unwrap();
        o.eval().unwrap();
        let st = o.storage().unwrap();
        let pad = st.buffer().to_vec::<u8>(out, size - out).unwrap();
        // the first two padding rows lie before any out-of-bounds row (batch 1, head 0, query 2):
        // if they lost the sentinel, the buffer came from elsewhere (a concurrent test): retry
        if pad[..2 * d * 4].iter().any(|&b| b != 0xA5) {
            continue;
        }
        assert!(pad.iter().all(|&b| b == 0xA5), "a KV-attention kernel wrote past its rows");
        checked = true;
        break;
    }
    assert!(checked, "the sentinel buffer was never the output's");
}

/// 256-aligned (`Exact`) and 128-aligned (`Flash`) zero-copy SWA window views in
/// `KvCache::attend_window`: cached prefill + 1-by-1 decode past 512 tokens (`w0 = 256`, `512`)
/// matches full `[0..need]` causal-window attention bit-for-bit on both `Exact` and `Flash`, and
/// `D = 512` runs natively on `Exact` (even when `Flash` is requested).
#[test]
fn attend_window_aligned_slicing_and_d512_match_full_history() {
    let mut rng = reference::rng::Rng::new(7788);
    let mut vals = |n: usize| -> Vec<f32> { (0..n).map(|_| rng.uniform(-1.2, 1.2)).collect() };
    let (h, hkv, total, win) = (4usize, 2usize, 560usize, 40u32);
    for (d, attn) in [(64usize, crate::AttnImpl::Exact), (64, crate::AttnImpl::Flash), (512, crate::AttnImpl::Flash)] {
        let eff = if d > 256 { crate::AttnImpl::Exact } else { attn };
        let (q_all, k_all, v_all) = (vals(h * total * d), vals(hkv * total * d), vals(hkv * total * d));
        let q_full = Array::from_slice(&q_all, &[1, h, total, d], Device::Gpu).unwrap().astype(Dtype::BF16);
        let k_full = Array::from_slice(&k_all, &[1, hkv, total, d], Device::Gpu).unwrap().astype(Dtype::BF16);
        let v_full = Array::from_slice(&v_all, &[1, hkv, total, d], Device::Gpu).unwrap().astype(Dtype::BF16);
        let want_out = eff
            .attend(&q_full, &k_full, &v_full, 0.125, AttnMask::Causal { offset: 0, window: win })
            .unwrap();
        let want_all = crate::eval::eval_with(&[&want_out], crate::eval::EvalOptions { fuse: false })
            .and_then(|()| want_out.to_bits())
            .unwrap();

        let mut cache = KvCache::new(1, KvCacheConfig { store_dtype: Some(Dtype::BF16), ..Default::default() });
        let pre = 520usize;
        let (o_pre, kv_pre) = cache
            .attend_window(0, &q_full.slice(2, 0, pre), &k_full.slice(2, 0, pre), &v_full.slice(2, 0, pre), 0.125, win, attn)
            .unwrap();
        cache.commit(vec![Some(kv_pre)], vec![None], pre);
        let pre_bits = crate::eval::eval_with(&[&o_pre], crate::eval::EvalOptions { fuse: false })
            .and_then(|()| o_pre.to_bits())
            .unwrap();
        for pos in 0..pre {
            for hh in 0..h {
                let a = (hh * pre + pos) * d;
                let b = (hh * total + pos) * d;
                assert_eq!(&pre_bits[a..a + d], &want_all[b..b + d], "d={d} {attn:?} prefill pos={pos} h={hh}");
            }
        }
        for pos in pre..total {
            let (o_step, kv_step) = cache
                .attend_window(0, &q_full.slice(2, pos, pos + 1), &k_full.slice(2, pos, pos + 1), &v_full.slice(2, pos, pos + 1), 0.125, win, attn)
                .unwrap();
            cache.commit(vec![Some(kv_step)], vec![None], 1);
            let step_bits = crate::eval::eval_with(&[&o_step], crate::eval::EvalOptions { fuse: false })
                .and_then(|()| o_step.to_bits())
                .unwrap();
            for hh in 0..h {
                let a = hh * d;
                let b = (hh * total + pos) * d;
                assert_eq!(&step_bits[a..a + d], &want_all[b..b + d], "d={d} {attn:?} decode pos={pos} h={hh}");
            }
        }
    }
}
