use super::*;
use rustmlx::kvcache::{KvCacheConfig, KvDims, KvUse};
use rustmlx::nn::LlamaModel;
use rustmlx::safetensors;

// ---- models -------------------------------------------------------------------------------

const D: usize = 64;
const H: usize = 4;
const HKV: usize = 2;
const HD: usize = 64;
const F: usize = 128;
const V: usize = 96;
const L: usize = 2;

/// A Qwen3-style dense checkpoint (q/k norms, tied embeddings), bf16, `quant`: 4-bit matrices.
fn dense_model(seed: u64, quant: bool, name: &str) -> TmpPath {
    let mut r = Rng::new(seed);
    let d = TmpPath::dir("rustmlx-kv", name);
    let q = if quant { r#","quantization":{"group_size":32,"bits":4}"# } else { "" };
    std::fs::write(
        d.join("config.json"),
        format!(
            r#"{{"model_type":"qwen3","hidden_size":{D},"num_hidden_layers":{L},"num_attention_heads":{H},"num_key_value_heads":{HKV},"head_dim":{HD},
            "intermediate_size":{F},"vocab_size":{V},"rms_norm_eps":1e-06,"rope_theta":1000000.0,"tie_word_embeddings":true{q}}}"#
        ),
    )
    .unwrap();
    let mut t: Vec<(String, Array)> = vec![];
    let mut add = |name: String, shape: Vec<usize>, scale: f32, center: f32| {
        let n: usize = shape.iter().product();
        let v: Vec<f32> = (0..n).map(|_| center + r.uniform(-scale, scale)).collect();
        let a = Array::from_slice(&v, &shape, Device::Gpu).unwrap().astype(Dtype::BF16);
        if quant && shape.len() == 2 && !name.contains("embed") {
            let (wq, sc, bi) = rustmlx::quantize(&a, 32, 4).unwrap();
            let base = name.trim_end_matches(".weight").to_string();
            t.push((name, wq));
            t.push((format!("{base}.scales"), sc));
            t.push((format!("{base}.biases"), bi));
        } else {
            t.push((name, a));
        }
    };
    add("model.embed_tokens.weight".into(), vec![V, D], 1.0, 0.0);
    for i in 0..L {
        let p = format!("model.layers.{i}");
        for (n, o, k) in [("q_proj", H * HD, D), ("k_proj", HKV * HD, D), ("v_proj", HKV * HD, D), ("o_proj", D, H * HD)] {
            add(format!("{p}.self_attn.{n}.weight"), vec![o, k], 1.0 / (k as f32).sqrt(), 0.0);
        }
        add(format!("{p}.self_attn.q_norm.weight"), vec![HD], 0.3, 1.0);
        add(format!("{p}.self_attn.k_norm.weight"), vec![HD], 0.3, 1.0);
        add(format!("{p}.mlp.gate_proj.weight"), vec![F, D], 1.0 / (D as f32).sqrt(), 0.0);
        add(format!("{p}.mlp.up_proj.weight"), vec![F, D], 1.0 / (D as f32).sqrt(), 0.0);
        add(format!("{p}.mlp.down_proj.weight"), vec![D, F], 1.0 / (F as f32).sqrt(), 0.0);
        add(format!("{p}.input_layernorm.weight"), vec![D], 0.3, 1.0);
        add(format!("{p}.post_attention_layernorm.weight"), vec![D], 0.3, 1.0);
    }
    add("model.norm.weight".into(), vec![D], 0.3, 1.0);
    let refs: Vec<(&str, &Array)> = t.iter().map(|(n, a)| (n.as_str(), a)).collect();
    safetensors::save(d.join("model.safetensors"), &refs, &[("format", "mlx")]).unwrap();
    d
}

fn tokens(n: usize, seed: u32) -> Vec<u32> {
    (0..n as u32).map(|i| (i.wrapping_mul(2654435761).wrapping_add(seed) >> 7) % V as u32).collect()
}

/// Logits of every position: the prompt as one call (`chunk` None) or in calls of `chunk`
/// tokens, then `decode` single-token calls.
fn run(m: &LlamaModel, cfg: KvCacheConfig, toks: &[u32], split: Option<usize>) -> Vec<u32> {
    let mut cache = m.new_cache_with(cfg).unwrap();
    let mut out = vec![];
    match split {
        None => out.extend(m.forward(toks, &mut cache, false).unwrap().to_bits().unwrap()),
        Some(n) => {
            for part in toks.chunks(n) {
                out.extend(m.forward(part, &mut cache, false).unwrap().to_bits().unwrap());
            }
        }
    }
    assert_eq!(cache.len(), toks.len());
    out
}

fn modes() -> Vec<(&'static str, KvCacheConfig)> {
    let w = |window, sinks, chunk| KvCacheConfig { window: Some(window), sinks, prefill_chunk: Some(chunk), ..Default::default() };
    vec![
        ("full", KvCacheConfig::default()),
        ("full chunked", KvCacheConfig { prefill_chunk: Some(5), ..Default::default() }),
        ("q8 full", KvCacheConfig { quant: Some(KvQuant::Q8), ..Default::default() }),
        ("window 8", w(8, 0, 4)),
        ("window 8 + 2 sinks", w(8, 2, 4)),
        ("window 1 + 1 sink", w(1, 1, 3)),
        ("q8 window 6 + 3 sinks", KvCacheConfig { quant: Some(KvQuant::Q8), ..w(6, 3, 2) }),
        ("q4 window 6 + 3 sinks", KvCacheConfig { quant: Some(KvQuant::Q4), ..w(6, 3, 2) }),
    ]
}

/// Every mode: GPU == CPU; the prompt in one call == in chunks of every size == token by token.
#[test]
fn every_mode_agrees_across_streams_and_chunkings() {
    let _g = serial();
    for quant_w in [false, true] {
        let dir = dense_model(10 + quant_w as u64, quant_w, &format!("modes{quant_w}"));
        let (g, c) = (LlamaModel::load(&dir, Device::Gpu).unwrap(), LlamaModel::load(&dir, Device::Cpu).unwrap());
        let toks = tokens(37, 1);
        for (name, cfg) in modes() {
            let one = run(&g, cfg, &toks, None);
            assert!(one.iter().all(|&b| Dtype::BF16.load(b).is_finite()), "{name}");
            assert_eq!(one, run(&c, cfg, &toks, None), "{name}: GPU != CPU");
            for split in [1, 2, 3, 7, 16] {
                assert_eq!(run(&g, cfg, &toks, Some(split)), one, "{name}: chunks of {split} != one call");
            }
            assert_eq!(run(&c, cfg, &toks, Some(3)), one, "{name}: CPU chunks");
        }
        std::fs::remove_dir_all(&dir).ok();
    }
}

/// (a): a window covering the whole sequence (no sinks) is the full cache, decode rows and
/// prefill rows alike; the quantised window likewise equals the quantised full cache.
#[test]
fn window_covering_the_sequence_equals_the_full_cache() {
    let _g = serial();
    let dir = dense_model(12, false, "cover");
    let toks = tokens(300, 2);
    for dev in [Device::Gpu, Device::Cpu] {
        let m = LlamaModel::load(&dir, dev).unwrap();
        for quant in [None, Some(KvQuant::Q8)] {
            let full = KvCacheConfig { quant, ..Default::default() };
            let win = KvCacheConfig { window: Some(300), quant, prefill_chunk: Some(64), ..Default::default() };
            for split in [None, Some(1), Some(41)] {
                if dev == Device::Cpu && split == Some(1) {
                    continue; // (covered on the GPU; slow on the reference stream)
                }
                assert_eq!(run(&m, win, &toks, split), run(&m, full, &toks, split), "{dev:?} {quant:?} split {split:?}");
            }
        }
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// The ring wraps many times: decode far beyond the cache's rows, GPU == CPU at every step,
/// and both == a cache whose window covers everything but masks the same keys (the
/// hand-checked visible-set semantics at model level through the KV attention oracle tests).
#[test]
fn ring_wraps_many_times_with_identical_streams() {
    let _g = serial();
    let dir = dense_model(13, true, "wrap");
    let (g, c) = (LlamaModel::load(&dir, Device::Gpu).unwrap(), LlamaModel::load(&dir, Device::Cpu).unwrap());
    let toks = tokens(220, 3);
    for cfg in [
        KvCacheConfig { window: Some(6), sinks: 3, prefill_chunk: Some(2), ..Default::default() },
        KvCacheConfig { window: Some(5), sinks: 0, prefill_chunk: Some(1), quant: Some(KvQuant::Q8), ..Default::default() },
    ] {
        let rows = cfg.max_rows().unwrap();
        let a = run(&g, cfg, &toks, Some(1));
        assert_eq!(a, run(&c, cfg, &toks, Some(1)), "{cfg:?}");
        assert!(toks.len() >= 20 * rows, "wraps {} times", toks.len() / rows);
        let mut cache = g.new_cache_with(cfg).unwrap();
        for &t in &toks[..100] {
            g.forward(&[t], &mut cache, true).unwrap().eval().unwrap();
        }
        assert_eq!(cache.capacity(), rows, "the ring never grows");
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// MoE layers are unaffected by the cache mode: window and quantised modes on a synthetic
/// Qwen3-MoE agree on both streams and across chunkings.
#[test]
fn moe_models_run_in_every_mode() {
    let _g = serial();
    let s = moe_synth::synth(moe_synth::Spec::qwen3(true), 14);
    let dir = moe_synth::write(&s, "kvmodes");
    let (g, c) = (LlamaModel::load(&dir, Device::Gpu).unwrap(), LlamaModel::load(&dir, Device::Cpu).unwrap());
    let toks = tokens(29, 4);
    let cfg = KvCacheConfig { window: Some(7), sinks: 2, prefill_chunk: Some(3), ..Default::default() };
    let one = run(&g, cfg, &toks, None);
    assert_eq!(one, run(&c, cfg, &toks, None));
    assert_eq!(one, run(&g, cfg, &toks, Some(1)));
    // head_dim 16: no group divides it, so the quantised modes are refused
    assert!(g.new_cache_with(KvCacheConfig { quant: Some(KvQuant::Q8), ..Default::default() }).is_err());
    std::fs::remove_dir_all(&dir).ok();
}

/// Window mode keeps live memory bounded: after the ring fills, 10k more decode steps allocate
/// nothing that stays alive (live buffers and bytes return to the same values every step).
#[test]
fn window_mode_memory_stays_bounded_over_10k_decode_steps() {
    let _g = serial();
    let dir = dense_model(15, true, "bounded");
    let m = LlamaModel::load(&dir, Device::Gpu).unwrap();
    for cfg in [
        KvCacheConfig { window: Some(64), sinks: 4, prefill_chunk: Some(16), ..Default::default() },
        KvCacheConfig { window: Some(64), sinks: 4, prefill_chunk: Some(16), quant: Some(KvQuant::Q8), ..Default::default() },
    ] {
        let mut cache = m.new_cache_with(cfg).unwrap();
        let mut tok = 1u32;
        let mut step = |cache: &mut rustmlx::nn::KvCache| {
            let y = m.forward(&[tok], cache, true).unwrap();
            tok = y.try_argmax(-1).unwrap().to_bits().unwrap()[0];
        };
        for _ in 0..300 {
            step(&mut cache);
        }
        let (rows, bytes) = (cache.capacity(), cache.bytes());
        assert_eq!(rows, cfg.max_rows().unwrap());
        let (b0, n0) = (rustmlx::alloc::live_bytes(), rustmlx::alloc::live_buffers());
        for _ in 0..1_200 {
            step(&mut cache);
        }
        assert_eq!(cache.len(), 1_500);
        assert_eq!((cache.capacity(), cache.bytes()), (rows, bytes));
        assert_eq!((rustmlx::alloc::live_bytes(), rustmlx::alloc::live_buffers()), (b0, n0), "{cfg:?}: live memory grew");
    }
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn configs_estimates_and_bad_inputs() {
    let _g = serial();
    let dir = dense_model(16, false, "cfg");
    let m = LlamaModel::load(&dir, Device::Gpu).unwrap();
    for bad in [
        KvCacheConfig { window: Some(0), ..Default::default() },
        KvCacheConfig { sinks: 2, ..Default::default() },
        KvCacheConfig { prefill_chunk: Some(0), ..Default::default() },
        KvCacheConfig { quant: Some(KvQuant { bits: 3, group: 64 }), ..Default::default() },
        KvCacheConfig { quant: Some(KvQuant { bits: 8, group: 128 }), ..Default::default() },
    ] {
        assert!(m.new_cache_with(bad).is_err(), "{bad:?}");
    }
    // Qwen3-VL-4B (36 layers, 8 KV heads, head_dim 128, bf16) and the 30B MoE (48, 4, 128)
    let e = |layers, kv_heads, cfg: &KvCacheConfig, n| rustmlx::kvcache::estimate(&KvDims { layers, heads: 32, kv_heads, head_dim: 128, dt: Dtype::BF16, device: Device::Gpu, attn: rustmlx::AttnImpl::Exact }, n, n, cfg, KvUse::PromptThenDecode);
    let full = KvCacheConfig::default();
    let q8 = KvCacheConfig { quant: Some(KvQuant::Q8), ..Default::default() };
    assert_eq!(e(36, 8, &full, 1).bytes_per_token, 147_456);
    assert_eq!(e(36, 8, &q8, 1).bytes_per_token, 78_336);
    assert_eq!(e(48, 4, &full, 1).bytes_per_token, 98_304);
    assert_eq!(e(36, 8, &full, 32_768).bytes, 147_456 * 32_768);
    assert_eq!(e(36, 8, &full, 32_769).rows, 36_864, "growth in 4096-row steps past 4096");
    assert_eq!(full.rows_at(4096), 4096);
    assert_eq!(full.rows_at(4097), 8192);
    assert_eq!(full.rows_at(8193), 12_288);
    let win = KvCacheConfig { window: Some(32_768), sinks: 4, ..Default::default() };
    assert_eq!(e(36, 8, &win, 1 << 20).rows, 32_768 + 4 + 512);
    // a context that cannot fit is refused
    assert!(rustmlx::kvcache::check_memory(1 << 30, &e(36, 8, &full, 1 << 30)).is_err());
    assert!(rustmlx::kvcache::check_memory(1 << 30, &e(36, 8, &win, 1 << 30)).is_ok());
    // flash attention (docs/FP_CONTRACT_FLASH_KV.md): refused with a 4-bit or a quantised window
    // cache, allowed (chunked) on the full, the window and the 8-bit full cache (tests/flash_kv/)
    let mut mf = LlamaModel::load(&dir, Device::Gpu).unwrap();
    mf.attn_impl = rustmlx::AttnImpl::Flash;
    for cfg in [KvCacheConfig { quant: Some(KvQuant::Q4), ..Default::default() }, KvCacheConfig { window: Some(8), quant: Some(KvQuant::Q8), ..Default::default() }] {
        let err = mf.forward(&tokens(4, 1), &mut mf.new_cache_with(cfg).unwrap(), true).unwrap_err();
        assert!(format!("{err}").contains("flash"), "{err}");
    }
    for cfg in [KvCacheConfig { window: Some(8), ..Default::default() }, KvCacheConfig { quant: Some(KvQuant::Q8), ..Default::default() }] {
        assert_eq!(mf.forward(&tokens(10, 1), &mut mf.new_cache_with(cfg).unwrap(), true).unwrap().shape(), &[1, V]);
    }
    let chunked = KvCacheConfig { prefill_chunk: Some(3), ..Default::default() };
    assert_eq!(mf.forward(&tokens(10, 1), &mut mf.new_cache_with(chunked).unwrap(), true).unwrap().shape(), &[1, V]);
    // a window-mode call longer than the chunk is split, not refused; empty input is refused
    let mut cache = m.new_cache_with(KvCacheConfig { window: Some(4), prefill_chunk: Some(2), ..Default::default() }).unwrap();
    assert!(m.forward(&[], &mut cache, true).is_err());
    assert_eq!(m.forward(&tokens(9, 5), &mut cache, false).unwrap().shape(), &[9, V]);
    std::fs::remove_dir_all(&dir).ok();
}

/// RoPE tables at long positions (owned f64 code): within 1 ULP of f64 libm (rounded to f32) up
/// to position 1M, bit-identical however the positions are split into calls, and refused past
/// the reduction's range.
#[test]
fn rope_tables_are_accurate_and_split_invariant_at_long_positions() {
    let _g = serial();
    let (dims, base) = (128usize, 5_000_000.0f64);
    let mut worst = 0u32;
    let mut n = 0usize;
    for &p0 in &[0u32, 131_000, 262_143, 524_288, 999_000, 1_048_575] {
        let (c, s) = reference::rope::tables(p0, 64, dims, base, 1.0);
        for t in 0..64 {
            for i in 0..dims / 2 {
                let inv = (-(2.0 * i as f64 / dims as f64) * base.ln()).exp();
                let a = (p0 as f64 + t as f64) * inv;
                for (got, want) in [(c[t * dims / 2 + i], a.cos() as f32), (s[t * dims / 2 + i], a.sin() as f32)] {
                    let ulp = (got.to_bits() as i64 - want.to_bits() as i64).unsigned_abs() as u32;
                    // values near 0 have tiny ULPs: compare those absolutely
                    if want.abs() > 1e-3 {
                        worst = worst.max(ulp);
                    } else {
                        assert!((got - want).abs() < 1e-9, "p {} i {i}: {got} vs {want}", p0 as usize + t);
                    }
                    n += 1;
                }
            }
        }
        // one table of 64 positions == 64 tables of one position each
        for t in [0usize, 17, 63] {
            let (c1, s1) = reference::rope::tables(p0 + t as u32, 1, dims, base, 1.0);
            assert_eq!((&c[t * dims / 2..(t + 1) * dims / 2], &s[t * dims / 2..(t + 1) * dims / 2]), (&c1[..], &s1[..]));
        }
    }
    assert!(worst <= 1, "worst {worst} ULP over {n} entries");
    assert!(rustmlx::rope_tables(1_600_000, 1, dims, base, 1.0, Device::Cpu).is_ok());
    assert!(rustmlx::rope_tables(1_600_001, 1, dims, base, 1.0, Device::Cpu).is_err());
}

// ---- review fixes -------------------------------------------------------------------------

/// Bits of every row a query at position `cache.len()` (or later) can still read: per layer,
/// K and V of each KV head at the visible positions below `len`, in position order.
fn visible_rows(cache: &rustmlx::nn::KvCache) -> Vec<u32> {
    let lay = cache.config().layout();
    let vis = lay.visible(cache.len());
    let mut out = vec![];
    for layer in 0..L {
        let Some((k, v)) = cache.stores(layer) else { continue };
        for st in [k, v] {
            let (hkv, rows, e) = (st.shape()[1], st.shape()[2], st.shape()[3]);
            let bits = st.to_bits().unwrap();
            for h in 0..hkv {
                // the last visible position is `len` itself, not written yet
                for l in 0..vis.n.saturating_sub(1) {
                    let at = (h * rows + lay.row(vis.pos(l))) * e;
                    out.extend_from_slice(&bits[at..at + e]);
                }
            }
        }
    }
    out
}

/// Review finding: a chunked forward evaluates and commits each chunk in turn, so a failure in
/// a later chunk used to leave the cache advanced past the earlier chunks (a retry appended at
/// wrong positions). The call is atomic: after the failure the length and every row still
/// visible are unchanged (in window mode the later chunks overwrite visible ring rows, which the
/// rollback restores), and a retry gives the bits of a fresh run.
#[test]
fn failed_chunked_forward_leaves_the_cache_unchanged() {
    let _g = serial();
    let dir = dense_model(17, false, "atomic");
    let g = LlamaModel::load(&dir, Device::Gpu).unwrap();
    let c = LlamaModel::load(&dir, Device::Cpu).unwrap();
    let w = |window, sinks, chunk| KvCacheConfig { window: Some(window), sinks, prefill_chunk: Some(chunk), ..Default::default() };
    let cfgs = [
        ("full chunked", KvCacheConfig { prefill_chunk: Some(4), ..Default::default() }),
        ("q8 full chunked", KvCacheConfig { prefill_chunk: Some(4), quant: Some(KvQuant::Q8), ..Default::default() }),
        ("window 8 + 2 sinks", w(8, 2, 4)),
        ("q8 window 6 + 3 sinks", KvCacheConfig { quant: Some(KvQuant::Q8), ..w(6, 3, 2) }),
    ];
    let (prefix, good) = (tokens(20, 7), tokens(15, 8));
    let mut bad = good.clone();
    bad[14] = V as u32; // out of range: refused while building the last chunk
    for (m, dev) in [(&g, Device::Gpu), (&c, Device::Cpu)] {
        for (name, cfg) in cfgs {
            if dev == Device::Cpu && cfg.quant.is_some() {
                continue; // (covered on the GPU; the streams agree in every_mode_agrees...)
            }
            for last_only in [false, true] {
                let mut fresh = m.new_cache_with(cfg).unwrap();
                m.forward(&prefix, &mut fresh, true).unwrap().eval().unwrap();
                let want = m.forward(&good, &mut fresh, last_only).unwrap().to_bits().unwrap();
                let want_next = m.forward(&[3], &mut fresh, true).unwrap().to_bits().unwrap();

                let mut cache = m.new_cache_with(cfg).unwrap();
                m.forward(&prefix, &mut cache, true).unwrap().eval().unwrap();
                let before = visible_rows(&cache);
                let err = m.forward(&bad, &mut cache, last_only).unwrap_err();
                assert!(format!("{err}").contains("token id"), "{err}");
                assert_eq!(cache.len(), prefix.len(), "{name} {dev:?}: length advanced by a failed call");
                assert!(before == visible_rows(&cache), "{name} {dev:?}: visible rows changed by a failed call");
                let got = m.forward(&good, &mut cache, last_only).unwrap().to_bits().unwrap();
                assert!(got == want, "{name} {dev:?} last_only {last_only}: retry != fresh run");
                assert!(m.forward(&[3], &mut cache, true).unwrap().to_bits().unwrap() == want_next, "{name} {dev:?}: next step");
                assert_eq!(cache.len(), prefix.len() + good.len() + 1);
            }
            // the checkpoint keeps the in-place updates: a chunked call reuses the cache's
            // buffers exactly as the same chunks fed as separate calls do (a checkpoint holding
            // views of the buffers instead of copies would force a copy of the cache)
            if dev == Device::Gpu {
                let writes = |split: bool| {
                    let mut cache = m.new_cache_with(cfg).unwrap();
                    m.forward(&prefix, &mut cache, true).unwrap().eval().unwrap();
                    let n0 = rustmlx::alloc::in_place_writes();
                    if split {
                        for part in good.chunks(cfg.chunk().unwrap()) {
                            m.forward(part, &mut cache, false).unwrap().eval().unwrap();
                        }
                    } else {
                        m.forward(&good, &mut cache, false).unwrap().eval().unwrap();
                    }
                    rustmlx::alloc::in_place_writes() - n0
                };
                let one = writes(false);
                assert!(one > 0 && one == writes(true), "{name}: {one} in-place writes in one chunked call");
            }
        }
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// Review finding: a multi-row call through a ring needs `R >= W + Tq - 1` (every row reads the
/// store after all Tq writes); `try_kv_attention` used to check only `R >= W` and returned wrong
/// attention for smaller rings. Exactly sufficient is accepted (and matches the oracle), one
/// row short is refused.
#[test]
fn kv_attention_refuses_a_ring_too_small_for_the_query_rows() {
    let _g = serial();
    let mut r = Rng::new(9);
    for (s, w, ring) in [(0usize, 5usize, 8usize), (2, 5, 8), (3, 7, 7)] {
        for quant in [None, Some(KvQuant::Q8)] {
            let c = Case { h: 4, hkv: 2, d: 64, s, w, ring, quant, dt: Dtype::BF16 };
            let tq = ring + 1 - w; // R == W + Tq - 1
            for p0 in [0, s + ring + 3, 5 * (s + ring) + 1] {
                check_case(&c, p0, tq, &mut r, "exactly sufficient ring");
            }
            let p0 = s + ring + 3;
            let f = fill(&c, p0 + tq, &mut r);
            let q = arr(&vec![0.5; c.h * (tq + 1) * c.d], &[1, c.h, tq + 1, c.d], c.dt, Device::Gpu);
            let (k, v) = (store_array(&f.k_store, &c, &f, Device::Gpu), store_array(&f.v_store, &c, &f, Device::Gpu));
            let lay = KvLayout { sinks: s as u32, window: w as u32, ring: ring as u32 };
            let err = Array::try_kv_attention(&q, &k, &v, 0.125, p0 as u32, lay, quant).unwrap_err();
            assert!(format!("{err}").contains("window + Tq - 1"), "{err}");
        }
    }
}

/// Review finding: the window-mode multi-row schedule built its dense scores and probabilities
/// for all of a call's query rows at once (about 1.1 GB per layer per chunk at W = 32k on a 4B
/// model). The rows now run in blocks within a scratch budget; rows are independent, so any
/// blocking gives the same bits (forced here from 1 row per block up to unsplit), on both
/// streams, in every window mode.
#[test]
fn window_prefill_blocks_are_bit_identical_to_one_block() {
    let _g = serial();
    let dir = dense_model(18, false, "blocks");
    let (g, c) = (LlamaModel::load(&dir, Device::Gpu).unwrap(), LlamaModel::load(&dir, Device::Cpu).unwrap());
    let toks = tokens(41, 9);
    for (name, cfg) in modes() {
        if cfg.window.is_none() {
            continue;
        }
        let cfg = KvCacheConfig { prefill_chunk: Some(9), ..cfg };
        set_query_chunk_rows(0);
        let one = run(&g, cfg, &toks, None);
        for rows in [1, 2, 4, 8] {
            set_query_chunk_rows(rows);
            assert!(run(&g, cfg, &toks, None) == one, "{name}: blocks of {rows} rows != one block (GPU)");
            if rows == 2 {
                assert!(run(&c, cfg, &toks, None) == one, "{name}: blocks of {rows} rows != one block (CPU)");
            }
        }
        set_query_chunk_rows(0);
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// Review finding: the estimate ignored the growth overlap and the prefill temporaries.
/// Checked at the growth boundaries (small stores: every layer's old buffers are counted) and
/// against the live bytes measured across a real growth step (tests/kv_memory.rs has the
/// large-store case, where eval's batch flushes release old stores early).
#[test]
fn estimate_counts_the_growth_overlap_and_prefill_temporaries() {
    let _g = serial();
    let m4 = KvDims { layers: 36, heads: 32, kv_heads: 8, head_dim: 128, dt: Dtype::BF16, device: Device::Gpu, attn: rustmlx::AttnImpl::Exact };
    let e = |cfg: &KvCacheConfig, n| rustmlx::kvcache::estimate(&m4, 1, n, cfg, KvUse::PromptThenDecode);
    let (full, tok) = (KvCacheConfig::default(), 147_456usize);
    for (n, rows, from) in [(1, 256, 0), (256, 256, 0), (257, 512, 256), (513, 1024, 512)] {
        let est = e(&full, n);
        assert_eq!((est.rows, est.bytes, est.growth_bytes), (rows, tok * rows, tok * from), "context {n}");
        // decode steps' attention scratch: one [32 heads, n keys] bf16 row per layer (a 16 KiB
        // page), all alive
        let scratch = 36 * (32 * n * 2).div_ceil(16 << 10) * (16 << 10);
        assert_eq!((est.transient_bytes, est.attention_scratch_bytes), (0, scratch), "context {n}");
        assert_eq!(est.peak_bytes, tok * (rows + from) + scratch, "context {n}");
    }
    // window 32k + 4 sinks, chunk 512: capped at 33284 rows, grown from 32768 (new stores of
    // 65 MiB: eight old stores of 64 MiB alive until a flush, counted as 512 MiB)
    let win = KvCacheConfig { window: Some(32_768), sinks: 4, ..Default::default() };
    let est = e(&win, 1 << 20);
    assert_eq!((est.rows, est.growth_bytes), (33_284, 8 * 8 * 32_768 * 256));
    // the gathered key range of a layer (dense K + V) plus a scores and a probabilities block,
    // 404 MB: three layers' overlap before eval's flush (counted as 512 MiB)
    assert_eq!(est.transient_bytes, 3 * (2 * 8 * 33_283 * 128 * 2 + 2 * 63 * 32 * 33_283 * 2));
    assert_eq!(est.attention_scratch_bytes, 0, "window mode: its blocks are transient_bytes");
    assert_eq!(est.peak_bytes, est.bytes + est.growth_bytes + est.checkpoint_bytes + est.transient_bytes);
    // q8 full: one layer's rows dequantised for a multi-row call
    let q8 = KvCacheConfig { quant: Some(KvQuant::Q8), ..Default::default() };
    assert_eq!(e(&q8, 100_000).transient_bytes, 3 * (2 * 8 * 100_000 * 128 * 2)); // 410 MB a layer: three alive at the 512 MiB count

    // measured: the live KV bytes across a decode step that grows a full cache from 1024 to
    // 2048 rows are the estimate's peak (old + new buffers), not its stored bytes
    let dir = dense_model(19, false, "growth");
    let m = LlamaModel::load(&dir, Device::Gpu).unwrap();
    let step_peak = |cache: &mut rustmlx::nn::KvCache| -> usize {
        let live = rustmlx::alloc::live_bytes();
        rustmlx::alloc::reset_peak();
        m.forward(&[5], cache, true).unwrap().eval().unwrap();
        (rustmlx::alloc::peak_bytes() - live) as usize
    };
    let mut cache = m.new_cache();
    m.forward(&tokens(1000, 1), &mut cache, true).unwrap().eval().unwrap();
    let activations = step_peak(&mut cache); // no growth: 1000 -> 1001 within 1024 rows
    m.forward(&tokens(23, 2), &mut cache, true).unwrap().eval().unwrap();
    let (old, est) = (cache.bytes(), m.kv_estimate(1000, 1025, &full, KvUse::PromptThenDecode));
    assert_eq!((cache.len(), cache.capacity(), old), (1024, 1024, est.growth_bytes));
    let kv_peak = step_peak(&mut cache) - activations + old;
    assert_eq!(cache.capacity(), 2048);
    // slack: the zero scalar and its cast that pad each grown store (page-rounded, 2 x 4 stores).
    // The attention scratch is in both steps' activations (subtracted), so not in kv_peak.
    let (page, kv_est) = (16 << 10, est.peak_bytes - est.attention_scratch_bytes);
    assert!(kv_peak >= kv_est && kv_peak <= kv_est + 8 * page, "measured KV peak {kv_peak}, estimated {} (stored {})", est.peak_bytes, est.bytes);
    std::fs::remove_dir_all(&dir).ok();
}

/// Review finding: `--kv-quant bf16` was accepted as "no quantisation" though it only ever
/// meant the activation dtype. Only `none`, `q8` and `q4` parse; dtype names get a clear error.
#[test]
fn kv_quant_names() {
    use rustmlx::kvcache::parse_kv_quant;
    assert_eq!(parse_kv_quant("none").unwrap(), None);
    assert_eq!(parse_kv_quant("q8").unwrap(), Some(KvQuant::Q8));
    assert_eq!(parse_kv_quant("q4").unwrap(), Some(KvQuant::Q4));
    for bad in ["bf16", "f16", "f32"] {
        let err = format!("{}", parse_kv_quant(bad).unwrap_err());
        assert!(err.contains("activation dtype") && err.contains("\"none\""), "{bad}: {err}");
    }
    assert!(parse_kv_quant("q6").is_err());
    assert!(parse_kv_quant("").is_err());
}
