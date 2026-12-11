#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! KV memory estimate (`kvcache::estimate`) against live bytes measured on synthetic models
//! whose KV stores dominate (many KV heads, tiny hidden size): the growth overlap at a real
//! growth step, and the rollback copies of a chunked call on a full window cache.
//!
//! The tests read the process-wide live-byte counters, so they run one at a time.

use reference::dtype::Dtype;
use reference::rng::Rng;
use rustmlx::kvcache::{KvCacheConfig, KvDims, KvQuant, KvUse, estimate};
use rustmlx::nn::{Config, KvCache, LlamaModel, Weights};
use rustmlx::{Array, Device, alloc};
use std::sync::Mutex;

static SERIAL: Mutex<()> = Mutex::new(());
fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

const V: usize = 96;
const PAGE: usize = 16 << 10;

/// A Qwen3-style bf16 model (q/k norms, tied embeddings) built in memory: `layers` layers of
/// `kv_heads` KV heads (one query head each) of dimension 128, hidden size 64.
fn model(layers: usize, kv_heads: usize) -> LlamaModel {
    model_on(layers, kv_heads, Device::Gpu)
}

fn model_on(layers: usize, kv_heads: usize, dev: Device) -> LlamaModel {
    let (d, hd, f) = (64, 128, 64);
    let mut r = Rng::new(3);
    let mut w = std::collections::HashMap::new();
    let mut add = |name: String, shape: &[usize], scale: f32, center: f32| {
        let v: Vec<f32> = (0..shape.iter().product()).map(|_| center + r.uniform(-scale, scale)).collect();
        w.insert(name, Array::from_slice(&v, shape, dev).unwrap().astype(Dtype::BF16));
    };
    add("model.embed_tokens.weight".into(), &[V, d], 1.0, 0.0);
    for i in 0..layers {
        let p = format!("model.layers.{i}");
        for (n, o, k) in [("q_proj", kv_heads * hd, d), ("k_proj", kv_heads * hd, d), ("v_proj", kv_heads * hd, d), ("o_proj", d, kv_heads * hd)] {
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
        num_layers: layers,
        num_heads: kv_heads,
        num_kv_heads: kv_heads,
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
    };
    LlamaModel::from_weights(config, &Weights::from_arrays(w), dev).unwrap()
}

fn tokens(n: usize, seed: u32) -> Vec<u32> {
    (0..n as u32).map(|i| (i.wrapping_mul(2654435761).wrapping_add(seed) >> 7) % V as u32).collect()
}

/// Live bytes allocated at the peak of `f`, beyond those live before it.
fn peak_of(f: impl FnOnce()) -> usize {
    let live = alloc::live_bytes();
    alloc::reset_peak();
    f();
    (alloc::peak_bytes() - live) as usize
}

/// Review finding: the growth overlap counted every layer's old buffer, and counted it even
/// when no growth happens (a 70k prompt on the 4B in full mode allocates its 98304 rows at
/// once: 14.5 GB, estimated 24.2 GB). Growth is now counted only if the first call allocates
/// fewer rows than the context needs, and only the old stores alive until eval's next batch
/// flush (256 MiB of outputs): for the 4B growing to 98304 rows, a new store is 192 MiB, so
/// two old stores of 128 MiB. Measured on the small analogue (2 layers of 64 KV heads growing
/// from 4096 to 8192 rows: new stores of 128 MiB, so again two old stores alive, not four).
#[test]
fn growth_overlap_is_what_eval_keeps_alive() {
    let _g = serial();
    let m4 = KvDims { layers: 36, heads: 32, kv_heads: 8, head_dim: 128, dt: Dtype::BF16, device: Device::Gpu };
    let (full, tok) = (KvCacheConfig::default(), 147_456usize);
    let store = |kv_heads: usize, rows: usize| kv_heads * rows * 256;
    let est = estimate(&m4, 70_000, 70_256, &full, KvUse::PromptThenDecode);
    assert_eq!((est.rows, est.growth_bytes, est.transient_bytes, est.peak_bytes), (98_304, 0, 0, tok * 98_304));
    let est = estimate(&m4, 65_000, 70_000, &full, KvUse::PromptThenDecode); // decode crosses 65536 rows
    assert_eq!((est.growth_bytes, est.peak_bytes), (2 * store(8, 65_536), tok * 98_304 + 2 * store(8, 65_536)));
    // no growth after the first allocation; small stores: every layer's old buffers together
    assert_eq!(estimate(&m4, 1000, 1024, &full, KvUse::PromptThenDecode).growth_bytes, 0);
    assert_eq!(estimate(&m4, 1, 300, &full, KvUse::PromptThenDecode).growth_bytes, tok * 256);
    // a chunked prompt grows from its first chunk
    let chunked = KvCacheConfig { prefill_chunk: Some(512), ..full };
    assert_eq!(estimate(&m4, 70_000, 70_000, &chunked, KvUse::PromptThenDecode).growth_bytes, 2 * store(8, 65_536));

    // measured: the KV live bytes at the peak of a decode step that grows the stores
    let m = model(2, 64);
    let mut cache = m.new_cache_with(chunked).unwrap();
    m.forward(&tokens(4095, 1), &mut cache, true).unwrap().eval().unwrap();
    let step = |cache: &mut KvCache| peak_of(|| m.forward(&[5], cache, true).unwrap().eval().unwrap());
    let activations = step(&mut cache); // 4095 -> 4096 tokens: no growth
    let old = cache.bytes();
    let kv_peak = step(&mut cache) - activations + old;
    assert_eq!((cache.capacity(), cache.bytes()), (8192, 2 * old));
    let est = m.kv_estimate(4095, 4097, &chunked, KvUse::PromptThenDecode);
    assert_eq!(est.growth_bytes, 2 * store(64, 4096), "two old stores, not {}", 4 * store(64, 4096));
    // the baseline step's activations are partly released early by the growth step's flushes
    // (measured 670.4 MB for an estimate of 671.1 MB; every layer's old stores would be 805 MB)
    assert!(kv_peak.abs_diff(est.peak_bytes) <= 1 << 20, "measured KV peak {kv_peak}, estimated {} (stored {})", est.peak_bytes, est.bytes);
}

/// Review findings: a chunked call on a window cache saves the still-visible ring rows its
/// chunks overwrite (for its rollback), up to W - 1 rows per layer (4.8 GB at W = 32k on the
/// 4B), and the estimate did not count them; then the copies were many small buffers, each
/// rounded up to a 16 KiB page, while the estimate counted exact rows. Measured on a full
/// window cache (W 64, 2 sinks, chunk 16, ring 80), with 64 KV heads (rows of whole pages)
/// and 50 (rows of 12.5 KiB): the same tokens as one chunked call and as separate unchunked
/// calls (no checkpoint, outputs kept alike) differ at their peaks by the copies, one
/// page-rounded buffer per layer and chunk (the peak chunk of both is the one that wraps the
/// ring, by when all 63 rows per layer are saved), within the estimate's `checkpoint_bytes`.
/// `KvUse::PromptThenDecode` (no later chunked call) counts none.
#[test]
fn chunked_window_call_copies_are_in_the_estimate() {
    let _g = serial();
    let cfg = KvCacheConfig { window: Some(64), sinks: 2, prefill_chunk: Some(16), ..Default::default() };
    let (prefix, call) = (tokens(250, 1), tokens(96, 2)); // chunk 4 of the call wraps at 322
    for kv_heads in [64, 50] {
        let m = model(2, kv_heads);
        let filled = || {
            let mut cache = m.new_cache_with(cfg).unwrap();
            m.forward(&prefix, &mut cache, true).unwrap().eval().unwrap();
            cache
        };
        let mut cache = filled();
        m.forward(&call, &mut cache, false).unwrap().eval().unwrap(); // warm the plan caches
        let mut cache = filled();
        let one = peak_of(|| m.forward(&call, &mut cache, false).unwrap().eval().unwrap());
        let mut split = filled();
        let parts = peak_of(|| {
            let mut outs = vec![]; // as the chunked call keeps its chunks' rows
            for part in call.chunks(16) {
                let y = m.forward(part, &mut split, false).unwrap();
                y.eval().unwrap();
                outs.push(y);
            }
        });
        // the saving chunks save 15, 16, 16 and 16 rows (63 = W - 1): one buffer of K and V
        // rows per layer and chunk
        let row = kv_heads * 256;
        let rounded: usize = [15, 16, 16, 16].iter().map(|n| 2 * (2 * n * row).div_ceil(PAGE) * PAGE).sum();
        let copies = one - parts;
        assert_eq!(copies, rounded, "{kv_heads} heads: chunked call peak {one}, separate calls {parts}");
        let est = m.kv_estimate(prefix.len(), prefix.len() + call.len(), &cfg, KvUse::MultiTurn);
        assert!(copies <= est.checkpoint_bytes && est.checkpoint_bytes >= 63 * 2 * 2 * row, "{kv_heads} heads: copies {copies}, {est:?}");
        assert!(cache.bytes() + copies <= est.peak_bytes - est.transient_bytes, "{est:?}");
        if kv_heads == 50 {
            assert!(copies > 63 * 2 * 2 * row, "the rounding is measured");
        }
        let decode = m.kv_estimate(prefix.len(), prefix.len() + call.len(), &cfg, KvUse::PromptThenDecode);
        assert_eq!((decode.checkpoint_bytes, decode.peak_bytes), (0, est.peak_bytes - est.checkpoint_bytes));
    }
}

/// Review finding: the prefill temporaries counted one layer, but a layer's are released only
/// at eval's next 256 MiB batch flush after its attention, so the next layer's overlap them:
/// q8 full mode at 100k tokens on the 4B dequantises 410 MB per layer, and two layers' are
/// alive together. Measured on the small analogue (3 layers of 64 KV heads, q8, 8192 tokens:
/// 256 MiB per layer): a two-token call's peak beyond a one-token call's (which reads the
/// packed rows directly) is two layers' dense K and V, not one and not three.
#[test]
fn prefill_temporaries_of_two_layers_overlap() {
    let _g = serial();
    let m4 = KvDims { layers: 36, heads: 32, kv_heads: 8, head_dim: 128, dt: Dtype::BF16, device: Device::Gpu };
    let q8 = KvCacheConfig { quant: Some(KvQuant::Q8), prefill_chunk: Some(512), ..Default::default() };
    let dense = |kv_heads: usize, n: usize| 2 * kv_heads * n * 256;
    assert_eq!(estimate(&m4, 100_000, 100_000, &q8, KvUse::PromptThenDecode).transient_bytes, 2 * dense(8, 100_000));
    // small layers: ceil(256 MiB / per layer) + 1 of them, at most every layer
    assert_eq!(estimate(&m4, 1000, 1000, &q8, KvUse::PromptThenDecode).transient_bytes, 36 * dense(8, 1000));
    assert_eq!(estimate(&m4, 20_000, 20_000, &q8, KvUse::PromptThenDecode).transient_bytes, 5 * dense(8, 20_000));

    let m = model(3, 64);
    let mut cache = m.new_cache_with(q8).unwrap();
    m.forward(&tokens(8189, 1), &mut cache, true).unwrap().eval().unwrap();
    let one = peak_of(|| m.forward(&[5], &mut cache, true).unwrap().eval().unwrap());
    let two = peak_of(|| m.forward(&[6, 7], &mut cache, true).unwrap().eval().unwrap());
    assert_eq!((cache.len(), cache.capacity()), (8192, 8192), "no growth in either call");
    let est = m.kv_estimate(8189, 8192, &q8, KvUse::PromptThenDecode);
    assert_eq!(est.transient_bytes, 2 * dense(64, 8192));
    // slack: the two-token call's other activations (a few pages)
    assert!(two - one <= est.transient_bytes && two - one + (2 << 20) >= est.transient_bytes, "measured {} beyond decode, estimated {}", two - one, est.transient_bytes);
}

/// The K and V stores of every layer as allocated (page-rounded).
fn store_bytes(cache: &KvCache, layers: usize) -> usize {
    (0..layers).filter_map(|l| cache.stores(l)).flat_map(|(k, v)| [k, v]).map(|a| (a.shape().iter().product::<usize>() * a.dtype().size()).div_ceil(PAGE) * PAGE).sum()
}

/// Review finding: on the CPU stream (which never writes in place) a chunked window-mode call
/// holds the stores it started from whole until it returns (its rollback needs no
/// allocation), and the estimate did not count them. Measured on fresh, filled (82 rows,
/// W 64) and growing (256 -> 512 rows, W 512) window caches: a chunked call's peak beyond the
/// same two equal chunks fed as separate unchunked calls is exactly the stores at its start, as
/// allocated, which is exactly the estimate's `checkpoint_bytes` for a call starting there;
/// and once the call returns, the live bytes are the new cache's only (nothing keeps the
/// old stores alive).
#[test]
fn cpu_window_call_holds_its_starting_stores_exactly() {
    let _g = serial();
    let m = model_on(2, 16, Device::Cpu);
    let w = |window| KvCacheConfig { window: Some(window), sinks: 2, prefill_chunk: Some(16), ..Default::default() };
    for (name, cfg, prefix, t) in [("fresh", w(64), 0, 32), ("filled", w(64), 250, 32), ("growing", w(512), 250, 32)] {
        let (prefix, call) = (tokens(prefix, 1), tokens(t, 2));
        let filled = || {
            let mut cache = m.new_cache_with(cfg).unwrap();
            if !prefix.is_empty() {
                m.forward(&prefix, &mut cache, true).unwrap().eval().unwrap();
            }
            cache
        };
        let mut cache = filled();
        m.forward(&call, &mut cache, false).unwrap().eval().unwrap(); // warm up
        let mut cache = filled();
        let held = store_bytes(&cache, 2);
        let live0 = alloc::live_bytes();
        let one = peak_of(|| {
            m.forward(&call, &mut cache, false).unwrap().eval().unwrap();
        });
        let released = (alloc::live_bytes() - live0) as isize;
        let grown = store_bytes(&cache, 2) as isize - held as isize;
        assert_eq!(released, grown, "{name}: live bytes after the call are not the new cache's only");
        let mut split = filled();
        let parts = peak_of(|| {
            let mut outs = vec![]; // as the chunked call keeps its chunks' rows
            for part in call.chunks(16) {
                let y = m.forward(part, &mut split, false).unwrap();
                y.eval().unwrap();
                outs.push(y);
            }
        });
        // the estimate's largest call starts `chunk + 1` tokens before the context: one there
        let est = m.kv_estimate(prefix.len().max(t), prefix.len() + if prefix.is_empty() { t } else { 17 }, &cfg, KvUse::MultiTurn);
        eprintln!("{name}: held {held}, measured {}, estimated {}", one - parts, est.checkpoint_bytes);
        assert_eq!(one - parts, held, "{name}: chunked call peak {one}, separate calls {parts}");
        assert_eq!(est.checkpoint_bytes, held, "{name}: {est:?}");
        if name == "growing" {
            assert!(grown > 0 && held == 2 * 2 * 256 * 16 * 256, "{name}: grew from 256 rows");
        }
    }
}
