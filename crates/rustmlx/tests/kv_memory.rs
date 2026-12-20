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
        language_model_prefix: false,
        layer_attn: None,
        attn_temp_scale: None,
        sliding_window: None,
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
/// when no growth happens (a 70k prompt on the 4B in full mode allocates its rows at
/// once, 14.5 GB at the former 98304 rows, estimated 24.2 GB). Growth is now counted only if the first call allocates
/// fewer rows than the context needs, and only the old stores alive until eval's next batch
/// flush (256 MiB of outputs): for the 4B growing to 73728 rows, a new store is 144 MiB, so
/// two old stores. Measured on the small analogue (2 layers of 64 KV heads growing
/// from 4096 to 8192 rows: new stores of 128 MiB, so again two old stores alive, not four).
#[test]
fn growth_overlap_is_what_eval_keeps_alive() {
    let _g = serial();
    let m4 = KvDims { layers: 36, heads: 32, kv_heads: 8, head_dim: 128, dt: Dtype::BF16, device: Device::Gpu, attn: rustmlx::AttnImpl::Exact };
    let (full, tok) = (KvCacheConfig::default(), 147_456usize);
    let store = |kv_heads: usize, rows: usize| kv_heads * rows * 256;
    let page = |b: usize| b.div_ceil(16 << 10) * (16 << 10);
    // the prompt's attention: passes of 256 query rows of [32 heads, prompt keys] bf16 scores
    // (1.1 GB, one alive: past eval's flush, counted as 512 MiB), above 36 decode rows of 70k keys (162 MB)
    let scratch = |prompt: usize| page(256 * 32 * prompt * 2) + page(1); // + the causal-skip flags
    let est = estimate(&m4, 70_000, 70_256, &full, KvUse::PromptThenDecode);
    // capacity grows in 4096-row steps past 4096 rows: 70256 tokens reserve 73728 rows
    assert_eq!((est.rows, est.growth_bytes, est.transient_bytes, est.attention_scratch_bytes), (73_728, 0, 0, scratch(70_000)));
    assert_eq!(est.peak_bytes, tok * 73_728 + scratch(70_000));
    let est = estimate(&m4, 65_000, 70_000, &full, KvUse::PromptThenDecode); // decode crosses 65536 rows
    // a new store is 151 MB, so four old stores (of the 69632-row step below) are alive at the flush (counted as 512 MiB)
    assert_eq!((est.growth_bytes, est.peak_bytes), (4 * store(8, 69_632), tok * 73_728 + 4 * store(8, 69_632) + scratch(65_000)));
    // no growth after the first allocation; small stores: every layer's old buffers together
    assert_eq!(estimate(&m4, 1000, 1024, &full, KvUse::PromptThenDecode).growth_bytes, 0);
    assert_eq!(estimate(&m4, 1, 300, &full, KvUse::PromptThenDecode).growth_bytes, tok * 256);
    // a chunked prompt grows from its first chunk
    let chunked = KvCacheConfig { prefill_chunk: Some(512), ..full };
    assert_eq!(estimate(&m4, 70_000, 70_000, &chunked, KvUse::PromptThenDecode).growth_bytes, 4 * store(8, 69_632));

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
    // counted at two flush limits (the queued command buffers): every layer's old store here, twice what
    // this graph (one command buffer's worth) actually kept
    assert_eq!(est.growth_bytes, 4 * store(64, 4096));
    // the baseline step's activations are partly released early by the growth step's flushes
    // (measured 670.4 MB for an estimate of 671.1 MB; every layer's old stores would be 805 MB)
    // (the attention scratch is in both steps' activations, so not in kv_peak)
    let kv_est = est.peak_bytes - est.attention_scratch_bytes;
    let measured_est = kv_est - 2 * store(64, 4096); // the estimate at one flush limit
    assert!(kv_peak.abs_diff(measured_est) <= 1 << 20, "measured KV peak {kv_peak}, estimated {measured_est} (stored {})", est.bytes);
    assert!(kv_peak <= kv_est, "the estimate is a bound: measured {kv_peak}, estimated {kv_est}");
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
    let m4 = KvDims { layers: 36, heads: 32, kv_heads: 8, head_dim: 128, dt: Dtype::BF16, device: Device::Gpu, attn: rustmlx::AttnImpl::Exact };
    let q8 = KvCacheConfig { quant: Some(KvQuant::Q8), prefill_chunk: Some(512), ..Default::default() };
    let dense = |kv_heads: usize, n: usize| 2 * kv_heads * n * 256;
    assert_eq!(estimate(&m4, 100_000, 100_000, &q8, KvUse::PromptThenDecode).transient_bytes, 3 * dense(8, 100_000));
    // small layers: ceil(512 MiB / per layer) + 1 of them, at most every layer
    assert_eq!(estimate(&m4, 1000, 1000, &q8, KvUse::PromptThenDecode).transient_bytes, 36 * dense(8, 1000));
    assert_eq!(estimate(&m4, 20_000, 20_000, &q8, KvUse::PromptThenDecode).transient_bytes, 8 * dense(8, 20_000));

    let m = model(3, 64);
    let mut cache = m.new_cache_with(q8).unwrap();
    m.forward(&tokens(8189, 1), &mut cache, true).unwrap().eval().unwrap();
    let one = peak_of(|| m.forward(&[5], &mut cache, true).unwrap().eval().unwrap());
    let two = peak_of(|| m.forward(&[6, 7], &mut cache, true).unwrap().eval().unwrap());
    assert_eq!((cache.len(), cache.capacity()), (8192, 8192), "no growth in either call");
    let est = m.kv_estimate(8189, 8192, &q8, KvUse::PromptThenDecode);
    assert_eq!(est.transient_bytes, 3 * dense(64, 8192)); // two flush limits: one layer more than this graph kept
    // slack: the two-token call's other activations (a few pages)
    let kept = 2 * dense(64, 8192);
    assert!(two - one <= est.transient_bytes && two - one + (2 << 20) >= kept, "measured {} beyond decode, estimated {}", two - one, est.transient_bytes);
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

/// Review findings on the attention scratch in the estimate:
/// - flash attention and the CPU stream allocate no score scratch, so it is not counted for them
///   (the 8B at 128k with flash was charged 4.3 GB and could be refused); what they do allocate
///   is: flash's split decode its segment partials (a cache mode flash refuses is counted as
///   exact, conservatively), the CPU stream one node's copies of q, k, v (bits and f32) and its output;
/// - nodes alive together, `min(ceil(256 MiB / s), layers) · s`, is not monotonic in the scratch
///   `s`, so counting it only at the largest chunk undercounted: bf16, 32 heads, chunks of 512,
///   a 12000-token prompt (about 105 MiB low). Every chunk is now covered: exactly, or below the
///   flush by `s + min(256 MiB, 35 s)` of the largest such chunk (sound, at most one flush more).
#[test]
fn attention_scratch_counts_only_exact_gpu_attention_and_every_chunk() {
    let m4 = KvDims { layers: 36, heads: 32, kv_heads: 8, head_dim: 128, dt: Dtype::BF16, device: Device::Gpu, attn: rustmlx::AttnImpl::Exact };
    let full = KvCacheConfig::default();
    let page = |b: usize| b.div_ceil(16 << 10) * (16 << 10);
    let flush = 512usize << 20; // eval's 256 MiB limit counted twice (the queued command buffers)
    let exact = estimate(&m4, 131_072, 131_088, &full, KvUse::PromptThenDecode);
    // 256 rows of [32 heads, 131072 keys] bf16 scores and the flags page, one alive
    assert_eq!(exact.attention_scratch_bytes, page(256 * 32 * 131_072 * 2) + page(1));
    // flash: the decode steps' partials, 1025 segments of 130 f32 per head (17 MB), alive until
    // the flush (prefill allocates none)
    let flash = estimate(&KvDims { attn: rustmlx::AttnImpl::Flash, ..m4 }, 131_072, 131_088, &full, KvUse::PromptThenDecode);
    assert_eq!(flash.attention_scratch_bytes, page(32 * 1025 * 130 * 4) + flush);
    // CPU: the unchunked prompt's node: q and the output rows in f32 plus q's stored bits (u32
    // and u16: 6 bytes), K and V in f32 plus a store's bits, over the 135168-row capacity
    let cpu = estimate(&KvDims { device: Device::Cpu, ..m4 }, 131_072, 131_088, &full, KvUse::PromptThenDecode);
    assert_eq!(cpu.attention_scratch_bytes, (32 * 131_072 + 8 * 135_168) * 128 * (2 * 4 + 6));
    for e in [&flash, &cpu] {
        assert_eq!(e.peak_bytes - e.attention_scratch_bytes, exact.peak_bytes - exact.attention_scratch_bytes);
    }
    // flash with q8 full reads the packed rows (docs/FP_CONTRACT_FLASH_KV.md): no dense
    // dequantised temporary and no score block, only the decode partials; combinations flash
    // refuses (4-bit, q8 + window) are counted as exact (conservative)
    let q8c = KvCacheConfig { quant: Some(KvQuant::Q8), prefill_chunk: Some(2048), ..full };
    let q8_exact = estimate(&m4, 131_072, 131_088, &q8c, KvUse::PromptThenDecode);
    let q8_flash = estimate(&KvDims { attn: rustmlx::AttnImpl::Flash, ..m4 }, 131_072, 131_088, &q8c, KvUse::PromptThenDecode);
    assert!(q8_exact.transient_bytes > 0);
    assert_eq!(q8_flash.transient_bytes, 0);
    assert_eq!(q8_flash.attention_scratch_bytes, page(32 * 1025 * 130 * 4) + flush);
    assert_eq!(q8_flash.bytes, q8_exact.bytes);
    for refused in [KvCacheConfig { quant: Some(KvQuant::Q4), ..q8c }, KvCacheConfig { window: Some(4096), ..q8c }] {
        assert_eq!(estimate(&KvDims { attn: rustmlx::AttnImpl::Flash, ..m4 }, 131_072, 131_088, &refused, KvUse::PromptThenDecode), estimate(&m4, 131_072, 131_088, &refused, KvUse::PromptThenDecode));
    }
    // flash with a chunked prompt: the 3-row last chunk of 1027 tokens (chunks of 512) runs
    // the split decode over 9 segments; small, so every layer's is alive
    let c512 = KvCacheConfig { prefill_chunk: Some(512), ..full };
    let e = estimate(&KvDims { attn: rustmlx::AttnImpl::Flash, ..m4 }, 1027, 1043, &c512, KvUse::PromptThenDecode);
    assert_eq!(e.attention_scratch_bytes, 36 * page(32 * 3 * 9 * 130 * 4));
    // flash + window (docs/FP_CONTRACT_FLASH_KV.md): one node reads the stores (no gathered
    // prefill temporaries); decode partials over at most 1 + 257 + 1 sink and window segments
    let win = KvCacheConfig { window: Some(32_768), sinks: 4, ..full };
    let exact_win = estimate(&m4, 131_072, 131_088, &win, KvUse::PromptThenDecode);
    let flash_win = estimate(&KvDims { attn: rustmlx::AttnImpl::Flash, ..m4 }, 131_072, 131_088, &win, KvUse::PromptThenDecode);
    assert!(exact_win.transient_bytes > 0 && exact_win.attention_scratch_bytes == 0);
    assert_eq!(flash_win.transient_bytes, 0);
    assert_eq!(flash_win.attention_scratch_bytes, 36 * page(32 * 259 * 130 * 4));
    assert_eq!(flash_win.bytes, exact_win.bytes);

    // chunks of 512 rows (`tq > 4`): every layer reuses the single resident prefill scratch, so
    // peak attention scratch is 1x the largest chunk (last full chunk at 23 * 512 = 11_776 keys),
    // saving the old +256 MiB multi-layer overlap below the flush threshold
    let chunked = KvCacheConfig { prefill_chunk: Some(512), ..full };
    let e = estimate(&m4, 12_000, 12_000, &chunked, KvUse::PromptThenDecode);
    assert_eq!(e.attention_scratch_bytes, page(512 * 32 * 11_776 * 2) + page(1));
    // chunks of 4 rows (`tq <= 4`, decode schedule): per-node pooled scratch still covers the
    // non-monotonic below-flush region via `alive_any`
    let chunk4 = KvCacheConfig { prefill_chunk: Some(4), ..full };
    let e4 = estimate(&m4, 240_000, 240_000, &chunk4, KvUse::PromptThenDecode);
    let alive = |s: usize| flush.div_ceil(s).min(36) * s;
    let max4 = (4..=240_000).step_by(4).map(|tk| alive(page(4 * 32 * tk * 2))).max().unwrap();
    assert!(e4.attention_scratch_bytes >= max4 && e4.attention_scratch_bytes <= max4 + flush);
}

/// Measured, for one node: the buffers one exact attention node allocates are the estimate's
/// bound. The last full chunk of 300 rows of a 32700-token prompt (chunks of 300; 8 heads,
/// f32) attends over 32700 keys: 300 rows of [8 heads, 32700 keys] scores, 314 MB, and the
/// causal-skip flags; past eval's 256 MiB flush, so one node's are alive. The evaluation's peak
/// beyond the inputs is those plus the output. (The count of nodes alive together is the
/// flush rule's, tested above by its formula.)
#[test]
fn attention_scratch_is_measured() {
    let _g = serial();
    let (h, d, tq, tk) = (8usize, 8usize, 300usize, 32_700usize);
    let dims = KvDims { layers: 1, heads: h, kv_heads: h, head_dim: d, dt: Dtype::F32, device: Device::Gpu, attn: rustmlx::AttnImpl::Exact };
    let cfg = KvCacheConfig { prefill_chunk: Some(tq), ..Default::default() };
    let est = estimate(&dims, tk, tk, &cfg, KvUse::PromptThenDecode).attention_scratch_bytes;
    let page = |b: usize| b.div_ceil(16 << 10) * (16 << 10);
    assert_eq!(est, page(tq * h * tk * 4) + page(256 * 3 * 4 + 4));
    let mut r = Rng::new(5);
    let mut data = |n: usize| -> Vec<f32> { (0..n).map(|_| r.uniform(-1.0, 1.0)).collect() };
    let q = Array::from_slice(&data(h * tq * d), &[1, h, tq, d], Device::Gpu).unwrap();
    let k = Array::from_slice(&data(h * tk * d), &[1, h, tk, d], Device::Gpu).unwrap();
    let v = Array::from_slice(&data(h * tk * d), &[1, h, tk, d], Device::Gpu).unwrap();
    for x in [&q, &k, &v] {
        x.eval().unwrap();
    }
    let mask = rustmlx::AttnMask::Causal { offset: (tk - tq) as u32, window: 0 };
    let o = Array::attention(&q, &k, &v, 1.0 / (d as f32).sqrt(), mask);
    let peak = peak_of(|| o.eval().unwrap());
    assert_eq!(peak, est + page(tq * h * d * 4), "estimated {est}");

    // 4 dependent exact-attention prefill layers, each needing 314 MB score scratch (> 256 MiB
    // batch flush) even under a 64 MiB pool cap: all 4 layers share ONE resident scratch buffer,
    // commit in ONE command buffer (no per-layer flush), match CPU bit-for-bit, and release the
    // 314 MB resident buffer immediately when a 1-row decode attention runs.
    let saved_cap = alloc::max_cached_bytes();
    alloc::clear_cache();
    alloc::set_max_cached_bytes(64 << 20);
    let dims4 = KvDims { layers: 4, ..dims };
    let est4 = estimate(&dims4, tk, tk, &cfg, KvUse::PromptThenDecode).attention_scratch_bytes;
    assert_eq!(est4, est, "multi-layer prefill shares 1x resident scratch");
    let ks: Vec<Array> = (0..4).map(|_| Array::from_slice(&data(h * tk * d), &[1, h, tk, d], Device::Gpu).unwrap()).collect();
    let vs: Vec<Array> = (0..4).map(|_| Array::from_slice(&data(h * tk * d), &[1, h, tk, d], Device::Gpu).unwrap()).collect();
    for x in ks.iter().chain(&vs) {
        x.eval().unwrap();
    }
    let scale = 1.0 / (d as f32).sqrt();
    let build = |dev: Device| {
        let mut cur = q.on(dev);
        for l in 0..4 {
            cur = Array::attention(&cur, &ks[l].on(dev), &vs[l].on(dev), scale, mask);
        }
        cur
    };
    let y_gpu = build(Device::Gpu);
    let cb0 = alloc::command_buffers();
    let peak4 = peak_of(|| y_gpu.eval().unwrap());
    let cbs = alloc::command_buffers() - cb0;
    assert_eq!(cbs, 1, "resident prefill scratch must not force per-layer flushes");
    let out_page = page(tq * h * d * 4);
    assert!(
        peak4 >= est4 + out_page && peak4 <= est4 + 4 * out_page,
        "4 layers must allocate 1x scratch ({est4}), got peak {peak4}"
    );
    assert!(alloc::cached_bytes() >= page(tq * h * tk * 4), "resident scratch parked across chunks");
    // Verify cross-layer resident scratch reuse introduces zero hazard/aliasing vs per-layer flushed GPU evaluation:
    let mut y_flushed = q.on(Device::Gpu);
    for l in 0..4 {
        y_flushed = Array::attention(&y_flushed, &ks[l], &vs[l], scale, mask);
        y_flushed.eval().unwrap();
    }
    assert_eq!(y_gpu.to_bits().unwrap(), y_flushed.to_bits().unwrap(), "resident scratch cross-layer barrier parity");
    // And verify 4-layer resident scratch GPU == CPU bit-for-bit on a tractable context window:
    let (tq_s, tk_s) = (16usize, 128usize);
    let mask_s = rustmlx::AttnMask::Causal { offset: (tk_s - tq_s) as u32, window: 0 };
    let q_s = q.slice(2, 0, tq_s).contiguous();
    let run_small = |dev: Device| {
        let mut cur = q_s.on(dev);
        for l in 0..4 {
            let kl = ks[l].slice(2, 0, tk_s).contiguous().on(dev);
            let vl = vs[l].slice(2, 0, tk_s).contiguous().on(dev);
            cur = Array::attention(&cur, &kl, &vl, scale, mask_s);
        }
        cur.to_bits().unwrap()
    };
    assert_eq!(run_small(Device::Gpu), run_small(Device::Cpu), "4-layer resident scratch GPU != CPU");

    // Transition to 1-token decode immediately releases the 314 MB resident prefill scratch.
    let q1 = q.slice(2, tq - 1, tq).contiguous();
    q1.eval().unwrap();
    let dec = Array::attention(&q1, &ks[0], &vs[0], scale, rustmlx::AttnMask::Causal { offset: (tk - 1) as u32, window: 0 });
    dec.eval().unwrap();
    assert!(alloc::cached_bytes() <= 64 << 20, "decode must release the resident prefill scratch");
    alloc::set_max_cached_bytes(saved_cap);
}

/// Flash attention over the 8-bit full cache and the window cache (docs/FP_CONTRACT_FLASH_KV.md)
/// builds one KV-attention node per layer reading the stores (no dequantise, gather or
/// multi-row softmax nodes). A 64-token call's peak is within the estimate's prefill
/// temporaries (none; exact attention: dense K and V of every row, or the gathered key range)
/// plus an allowance for the layers' activations. A one-token call allocates its decode
/// partials over the dispatched segments, which the estimate bounds.
#[test]
fn flash_cache_modes_have_no_prefill_temporaries() {
    let _g = serial();
    let q8 = KvCacheConfig { quant: Some(KvQuant::Q8), prefill_chunk: Some(512), ..Default::default() };
    let win = KvCacheConfig { window: Some(4096), sinks: 4, prefill_chunk: Some(512), ..Default::default() };
    for cfg in [q8, win] {
        let mut m = model(3, 64);
        m.attn_impl = rustmlx::AttnImpl::Flash;
        let est = m.kv_estimate(8100, 8192, &cfg, KvUse::PromptThenDecode);
        let exact = model(3, 64).kv_estimate(8100, 8192, &cfg, KvUse::PromptThenDecode);
        assert!(exact.transient_bytes > 0 && est.transient_bytes == 0, "{cfg:?}");
        let mut cache = m.new_cache_with(cfg).unwrap();
        m.forward(&tokens(8100, 1), &mut cache, true).unwrap().eval().unwrap();
        let rows = cache.capacity();
        let one = peak_of(|| m.forward(&[5], &mut cache, true).unwrap().eval().unwrap());
        let out = m.forward(&[6, 7], &mut cache, true).unwrap();
        let stats = rustmlx::graph_stats(&[&out]);
        let count = |name: &str| stats.iter().find(|s| s.0 == name).map_or(0, |s| s.1);
        assert_eq!(count("KvAttention"), 3, "{cfg:?}: {stats:?}");
        for name in ["KvDequantize", "KvSoftmaxDots", "KvPvFix", "Attention", "FlashAttention", "Concat"] {
            assert_eq!(count(name), 0, "{cfg:?}: a {name} node: {stats:?}");
        }
        let two = peak_of(|| out.eval().unwrap());
        let many = peak_of(|| m.forward(&tokens(64, 9), &mut cache, true).unwrap().eval().unwrap());
        assert_eq!(cache.capacity(), rows, "no growth during the measured calls");
        eprintln!("{cfg:?}: one {one} two {two} many {many}, estimate scratch {}", est.attention_scratch_bytes);
        // one row at position 8100: the decode partials (m, l, o[128]) of 64 heads over the
        // dispatched segments, per layer, the 3 layers' alive together (below the flush): 64
        // segments (q8, every segment up to the row) or 34 (window: 1 sink segment, then 31 ..
        // 63, `flash::kv_segments`), plus the call's other activations (< 1 MiB). The estimate
        // bounds the count (window: 35, from S and W alone).
        let segments = if cfg.window.is_some() { 34 } else { 64 };
        let partials = 3 * (64 * segments * 130 * 4usize).div_ceil(PAGE) * PAGE;
        assert!(one >= partials && one <= partials + (1 << 20), "{cfg:?}: one {one}, partials {partials}");
        assert!(est.attention_scratch_bytes >= partials, "{cfg:?}: estimated {}", est.attention_scratch_bytes);
        // two rows: twice the partials. 64 rows (the prefill schedule, no partials): the
        // estimate's prefill temporaries (none) plus the layers' activations (tensors of 64 rows
        // x 8192 bf16, 1 MiB each, alive until the flush: about 37 MiB), never a layer's dense K
        // and V (2 x 64 heads x 8192 rows x 256 B = 268 MB in q8 mode) or the gathered key range
        // (151 MB in window mode), which exact attention's estimate counts
        const ACTIVATIONS: usize = 48 << 20;
        assert!(two <= 2 * one + (1 << 20), "{cfg:?}: one {one}, two {two}");
        assert!(many <= est.transient_bytes + ACTIVATIONS && ACTIVATIONS < exact.transient_bytes / 4, "{cfg:?}: 64 rows {many}, exact transient {}", exact.transient_bytes);
    }
}
