//! Unit tests of a hybrid model in the KV cache, needing crate internals: the allocation-fault
//! hook (`alloc::fault`) for the atomicity of chunked calls (KV rows and recurrent states
//! together), the cache's poisoned flag, and `KvCache::attend` for the full-attention layers'
//! outputs under Q8.

use crate::alloc::fault;
use crate::nn::{Config, KvCache, KvCacheConfig, LlamaModel, Weights};
use crate::{Array, Device, Dtype};

const V: usize = 50;
/// Qwen3.5's 3:1 pattern, then one more linear layer after the first full-attention layer.
const KINDS: [bool; 6] = [true, true, true, false, true, false];
const D: usize = 32;
const H: usize = 4;
const HKV: usize = 2;
const HD: usize = 64;
const F: usize = 64;
const HK: usize = 2;
const HV: usize = 4;
const DK: usize = 40;
const DV: usize = 8;
const KC: usize = 4;
const Q8: Option<crate::kvcache::KvQuant> = Some(crate::kvcache::KvQuant::Q8);

/// A small Qwen3.5-style hybrid (gated attention, zero-centred norms, tied embeddings), bf16,
/// built in memory on `dev`.
fn model(dev: Device) -> LlamaModel {
    let mut r = reference::rng::Rng::new(11);
    let mut w = std::collections::HashMap::new();
    let mut add = |name: String, shape: &[usize], scale: f32, dt: Dtype| {
        let v: Vec<f32> = (0..shape.iter().product()).map(|_| r.uniform(-scale, scale)).collect();
        w.insert(name, Array::from_slice(&v, shape, dev).unwrap().astype(dt));
    };
    let bf = Dtype::BF16;
    let c = 2 * HK * DK + HV * DV;
    let s = 1.0 / (D as f32).sqrt();
    add("model.embed_tokens.weight".into(), &[V, D], 1.0, bf);
    for (i, &lin) in KINDS.iter().enumerate() {
        let p = format!("model.layers.{i}");
        if lin {
            let l = format!("{p}.linear_attn");
            for (n, o) in [("in_proj_qkv", c), ("in_proj_z", HV * DV), ("in_proj_b", HV), ("in_proj_a", HV)] {
                add(format!("{l}.{n}.weight"), &[o, D], 2.0 * s, bf);
            }
            add(format!("{l}.conv1d.weight"), &[c, 1, KC], 0.8, bf);
            add(format!("{l}.dt_bias"), &[HV], 1.0, bf);
            add(format!("{l}.A_log"), &[HV], 2.0, Dtype::F32);
            add(format!("{l}.norm.weight"), &[DV], 1.5, Dtype::F32);
            add(format!("{l}.out_proj.weight"), &[D, HV * DV], 0.3, bf);
        } else {
            for (n, o, k) in [("q_proj", 2 * H * HD, D), ("k_proj", HKV * HD, D), ("v_proj", HKV * HD, D), ("o_proj", D, H * HD)] {
                add(format!("{p}.self_attn.{n}.weight"), &[o, k], 1.0 / (k as f32).sqrt(), bf);
            }
            for n in ["q_norm", "k_norm"] {
                add(format!("{p}.self_attn.{n}.weight"), &[HD], 0.3, bf);
            }
        }
        for (n, o, k) in [("gate_proj", F, D), ("up_proj", F, D), ("down_proj", D, F)] {
            add(format!("{p}.mlp.{n}.weight"), &[o, k], 1.0 / (k as f32).sqrt(), bf);
        }
        for n in ["input_layernorm", "post_attention_layernorm"] {
            add(format!("{p}.{n}.weight"), &[D], 0.3, bf);
        }
    }
    add("model.norm.weight".into(), &[D], 0.3, bf);
    let kinds: Vec<&str> = KINDS.iter().map(|&l| if l { "\"linear_attention\"" } else { "\"full_attention\"" }).collect();
    let json = format!(
        r#"{{"model_type":"qwen3_5_text","hidden_size":{D},"num_hidden_layers":{},"num_attention_heads":{H},"num_key_value_heads":{HKV},
        "head_dim":{HD},"intermediate_size":{F},"vocab_size":{V},"rms_norm_eps":1e-6,"tie_word_embeddings":true,"attn_output_gate":true,
        "layer_types":[{}],"linear_conv_kernel_dim":{KC},"linear_key_head_dim":{DK},"linear_num_key_heads":{HK},
        "linear_num_value_heads":{HV},"linear_value_head_dim":{DV},
        "rope_parameters":{{"rope_type":"default","rope_theta":1e7,"partial_rotary_factor":0.25}}}}"#,
        KINDS.len(),
        kinds.join(",")
    );
    let config = Config::from_json(&crate::json::parse_bytes(json.as_bytes()).unwrap()).unwrap();
    LlamaModel::from_weights(config, &Weights::from_arrays(w), dev).unwrap()
}

fn tokens(n: usize, seed: u32) -> Vec<u32> {
    (0..n as u32).map(|i| (i.wrapping_mul(2654435761).wrapping_add(seed) >> 7) % V as u32).collect()
}

/// Bits of every linear layer's conv window and S (empty before the first token).
fn states(cache: &KvCache) -> Vec<Vec<u32>> {
    (0..KINDS.len()).filter_map(|i| cache.linear_state(i)).flat_map(|s| [s.conv.to_bits().unwrap(), s.s.to_bits().unwrap()]).collect()
}

/// Bits of every row a query at `cache.len()` can still read: per attention layer, K and V
/// (packed Q8 words when quantised) of each KV head at the visible positions.
fn visible_rows(cache: &KvCache) -> Vec<u32> {
    let lay = cache.config().layout();
    let vis = lay.visible(cache.len());
    let mut out = vec![];
    for layer in 0..KINDS.len() {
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

/// One step's observables: logits bits, visible KV rows, every conv/S state.
type Obs = (Vec<u32>, Vec<u32>, Vec<Vec<u32>>);

/// No torn state. Every allocation from the n-th on fails, persistently, for n swept across a
/// whole chunked call on a hybrid: window + sinks (the chunks evict visible ring rows), Q8,
/// Q8 + window, and full; from an empty cache and after a prefix; on both streams. Each failure
/// rolls back the KV cache (length, every visible row, Q8 packed words included) and every
/// conv/S state to the start of the call, without poisoning the cache; then the retry and the
/// next decode steps equal a fresh run's bit for bit (logits, KV rows and states after each).
/// Mutants caught: a rollback that skips the linear states; one that restores them to the start
/// of the failed chunk instead of the call; one that skips the saved ring rows (dense or Q8).
#[test]
fn chunked_forward_on_a_hybrid_is_atomic_under_allocation_failures() {
    let _serial = fault::GPU_COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let win = |w, s, c| KvCacheConfig { window: Some(w), sinks: s, prefill_chunk: Some(c), ..Default::default() };
    let cfgs = [
        ("window 8 + 2 sinks", win(8, 2, 4)),
        ("q8 full chunked", KvCacheConfig { prefill_chunk: Some(4), quant: Q8, ..Default::default() }),
        ("q8 window 6 + 3 sinks", KvCacheConfig { quant: Q8, ..win(6, 3, 3) }),
        ("full chunked", KvCacheConfig { prefill_chunk: Some(4), ..Default::default() }),
    ];
    let good = tokens(15, 8);
    let steps = [3u32, 17, 41, 5];
    for dev in [Device::Gpu, Device::Cpu] {
        let m = model(dev);
        for (name, cfg) in cfgs {
            for prefix in [tokens(0, 7), tokens(9, 7)] {
                let base_cache = {
                    let mut cache = m.new_cache_with(cfg).unwrap();
                    if !prefix.is_empty() {
                        m.forward(&prefix, &mut cache, true).unwrap().eval().unwrap();
                    }
                    cache
                };
                let cache_with_prefix = || base_cache.deep_clone_for_tests().unwrap();
                // the call, then decode steps: logits, KV rows and states after each
                let run_on = |cache: &mut KvCache| -> Vec<Obs> {
                    let mut out = vec![(m.forward(&good, cache, false).unwrap().to_bits().unwrap(), visible_rows(cache), states(cache))];
                    for &t in &steps {
                        out.push((m.forward(&[t], cache, true).unwrap().to_bits().unwrap(), visible_rows(cache), states(cache)));
                    }
                    out
                };
                m.forward(&good, &mut cache_with_prefix(), false).unwrap().eval().unwrap(); // warm the plan caches
                let mut counted = cache_with_prefix();
                let n0 = fault::count();
                m.forward(&good, &mut counted, false).unwrap().eval().unwrap();
                let allocs = fault::count() - n0;
                let want = run_on(&mut cache_with_prefix());
                let mut failures = 0;
                for n in (0..allocs).step_by((allocs / 16).max(1)) {
                    let mut cache = cache_with_prefix();
                    let (len, rows, st) = (cache.len(), visible_rows(&cache), states(&cache));
                    fault::fail_after(n);
                    let r = m.forward(&good, &mut cache, false);
                    fault::clear();
                    let Err(err) = r else {
                        assert!(n + 64 > allocs, "{name}: allocation {n} of {allocs} did not fail");
                        continue;
                    };
                    assert!(format!("{err}").contains("injected"), "{name}: {err}");
                    failures += 1;
                    let at = format!("{dev:?} {name} prefix {}: allocation {n} of {allocs}", prefix.len());
                    assert!(!cache.poisoned, "{at}: rollback failed");
                    assert_eq!(cache.len(), len, "{at}: length");
                    assert!(visible_rows(&cache) == rows, "{at}: visible KV rows changed");
                    assert!(states(&cache) == st, "{at}: conv/S states changed");
                    assert!(run_on(&mut cache) == want, "{at}: resumed run != fresh run (logits, KV rows or states)");
                }
                assert!(failures >= 8, "{dev:?} {name}: {failures} failure points");
            }
        }
    }
}

/// Q8 (and Q8 + window, window) on a hybrid. GPU == CPU on each full-attention layer's attention
/// output (`KvCache::attend` of a fixed query over the cache a prompt and decode steps left), the
/// KV stores (packed rows), the logits and the states. The linear layers before the first
/// attention layer see the same residual stream in every mode, so their conv/S states after the
/// prompt and after each decode step equal the default cache's bit for bit. The linear layer
/// after it reads the attention output, which a quantised cache changes: its state differs (a
/// different model in the contract's sense, not a state bug).
#[test]
fn q8_kv_modes_leave_the_linear_layers_unaffected() {
    let _serial = fault::GPU_COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let (prompt, decode) = (tokens(13, 3), [7u32, 22, 9, 30, 2, 11]);
    let first_attn = KINDS.iter().position(|&l| !l).unwrap_or(0);
    let early = |c: &KvCache| -> Vec<Vec<u32>> { (0..first_attn).filter_map(|i| c.linear_state(i)).flat_map(|s| [s.conv.to_bits().unwrap(), s.s.to_bits().unwrap()]).collect() };
    let late = |c: &KvCache| -> Vec<u32> { c.linear_state(first_attn + 1).map(|s| s.s.to_bits().unwrap()).unwrap_or_default() };
    let modes = [
        ("q8", KvCacheConfig { quant: Q8, ..Default::default() }),
        ("q8 window 6 + 2 sinks", KvCacheConfig { quant: Q8, window: Some(6), sinks: 2, prefill_chunk: Some(4), ..Default::default() }),
        ("window 6 + 2 sinks", KvCacheConfig { window: Some(6), sinks: 2, prefill_chunk: Some(4), ..Default::default() }),
    ];
    let mut r = reference::rng::Rng::new(4);
    let mut rnd = |n: usize| -> Vec<u16> { (0..n).map(|_| (Dtype::BF16.store(r.uniform(-1.0, 1.0)) & 0xffff) as u16).collect() };
    let (q, k, v) = (rnd(H * HD), rnd(HKV * HD), rnd(HKV * HD));
    type Run = (Vec<u32>, Vec<u32>, Vec<u32>, Vec<Vec<Vec<u32>>>, Vec<Vec<u32>>);
    let mut per_dev: Vec<Vec<Run>> = vec![];
    for dev in [Device::Gpu, Device::Cpu] {
        let m = model(dev);
        let bf = |b: &[u16], heads: usize| Array::from_bits16(b, &[1, heads, 1, HD], Dtype::BF16, dev).unwrap();
        let run = |cfg: KvCacheConfig| -> Run {
            let mut c = m.new_cache_with(cfg).unwrap();
            let mut logits = m.forward(&prompt, &mut c, false).unwrap().to_bits().unwrap();
            let (mut e, mut l) = (vec![early(&c)], vec![late(&c)]);
            for &t in &decode {
                logits.extend(m.forward(&[t], &mut c, true).unwrap().to_bits().unwrap());
                e.push(early(&c));
                l.push(late(&c));
            }
            let stores: Vec<u32> = (0..KINDS.len()).filter_map(|i| c.stores(i)).flat_map(|(k, v)| [k.to_bits().unwrap(), v.to_bits().unwrap()]).flatten().collect();
            let attn: Vec<u32> = (0..KINDS.len())
                .filter(|&i| !KINDS[i])
                .flat_map(|i| c.attend(i, &bf(&q, H), &bf(&k, HKV), &bf(&v, HKV), 1.0 / (HD as f32).sqrt(), crate::AttnImpl::Exact).unwrap().0.to_bits().unwrap())
                .collect();
            (logits, stores, attn, e, l)
        };
        let base = run(KvCacheConfig::default());
        let mut runs = vec![];
        for (name, cfg) in modes {
            let got = run(cfg);
            assert!(got.3 == base.3, "{dev:?} {name}: the linear layers before the first attention layer changed with the KV mode");
            if cfg.quant.is_some() {
                assert!(got.4 != base.4, "{dev:?} {name}: the later linear layer should see the quantised attention output");
            }
            runs.push(got);
        }
        per_dev.push(runs);
    }
    for (i, (name, _)) in modes.iter().enumerate() {
        let (g, c) = (&per_dev[0][i], &per_dev[1][i]);
        assert!(g.2 == c.2, "{name}: attention outputs GPU != CPU");
        assert!(g.1 == c.1, "{name}: KV stores (packed rows) GPU != CPU");
        assert!(g.0 == c.0, "{name}: logits GPU != CPU");
        assert!(g.3 == c.3 && g.4 == c.4, "{name}: linear states GPU != CPU");
    }
}

/// The fault sweep across a chunked call whose chunks grow the KV stores (a cache 6 rows below
/// its 256-row capacity, 15 tokens in chunks of 4), on both streams: the rollback restores the
/// length, the visible rows and every conv/S state without poisoning the cache, and the retry
/// and decode steps equal a fresh run.
#[test]
fn chunked_forward_on_a_hybrid_is_atomic_across_store_growth() {
    let _serial = fault::GPU_COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let cfg = KvCacheConfig { prefill_chunk: Some(4), ..Default::default() };
    let (prefix, good) = (tokens(250, 5), tokens(15, 8));
    for dev in [Device::Gpu, Device::Cpu] {
        let m = model(dev);
        let base_cache = {
            let mut cache = m.new_cache_with(cfg).unwrap();
            m.forward(&prefix, &mut cache, true).unwrap().eval().unwrap();
            cache
        };
        let cache_with_prefix = || base_cache.deep_clone_for_tests().unwrap();
        let run_on = |cache: &mut KvCache| -> Vec<Obs> {
            let mut out = vec![(m.forward(&good, cache, false).unwrap().to_bits().unwrap(), visible_rows(cache), states(cache))];
            for t in [3u32, 17] {
                out.push((m.forward(&[t], cache, true).unwrap().to_bits().unwrap(), visible_rows(cache), states(cache)));
            }
            out
        };
        let mut counted = cache_with_prefix();
        assert_eq!(counted.capacity(), 256);
        m.forward(&good, &mut counted, false).unwrap().eval().unwrap(); // warm the plan caches
        let mut counted = cache_with_prefix();
        let n0 = fault::count();
        m.forward(&good, &mut counted, false).unwrap().eval().unwrap();
        let allocs = fault::count() - n0;
        assert!(counted.capacity() > 256, "the call should grow the stores");
        let want = run_on(&mut cache_with_prefix());
        let mut failures = 0;
        for n in (0..allocs).step_by((allocs / 16).max(1)) {
            let mut cache = cache_with_prefix();
            let (len, rows, st) = (cache.len(), visible_rows(&cache), states(&cache));
            fault::fail_after(n);
            let r = m.forward(&good, &mut cache, false);
            fault::clear();
            let Err(err) = r else { continue };
            assert!(format!("{err}").contains("injected"), "{err}");
            failures += 1;
            let at = format!("{dev:?} growth: allocation {n} of {allocs}");
            assert!(!cache.poisoned, "{at}: rollback failed");
            assert_eq!(cache.len(), len, "{at}: length");
            assert!(states(&cache) == st, "{at}: conv/S states changed");
            assert!(visible_rows(&cache) == rows, "{at}: visible KV rows changed");
            assert!(run_on(&mut cache) == want, "{at}: resumed run != fresh run");
        }
        assert!(failures >= 8, "{dev:?}: {failures} failure points");
    }
}

/// A failed evaluation leaves its nodes pending, and evaluating again recomputes them. The
/// recurrence never updates its state input in place, so a re-run after a failure (anywhere in
/// a decode step, including after the recurrence's command buffer ran) gives the bits of a clean
/// run: the same logits, the same states, the same next step. (An in-place update would apply
/// the token twice: the donation mutant fails this test.)
#[test]
fn retry_after_a_failed_decode_eval_equals_a_clean_run() {
    let _serial = fault::GPU_COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let m = model(Device::Gpu);
    let prefix = tokens(9, 7);
    let base_cache = {
        let mut cache = m.new_cache();
        m.forward(&prefix, &mut cache, true).unwrap().eval().unwrap();
        for t in [5u32, 6] {
            m.forward(&[t], &mut cache, true).unwrap().eval().unwrap(); // decode-shaped states
        }
        cache
    };
    let fresh = || base_cache.deep_clone_for_tests().unwrap();
    let mut clean = fresh();
    let y = m.forward(&[3], &mut clean, true).unwrap();
    let n0 = fault::count();
    y.eval().unwrap();
    let allocs = fault::count() - n0;
    let want = (y.to_bits().unwrap(), states(&clean), m.forward(&[17], &mut clean, true).unwrap().to_bits().unwrap());
    let mut failures = 0;
    for n in 0..allocs {
        let mut cache = fresh();
        let y = m.forward(&[3], &mut cache, true).unwrap();
        fault::fail_after(n);
        let r = y.eval();
        fault::clear();
        if r.is_ok() {
            continue;
        }
        failures += 1;
        y.eval().unwrap(); // evaluate again
        let got = (y.to_bits().unwrap(), states(&cache), m.forward(&[17], &mut cache, true).unwrap().to_bits().unwrap());
        assert!(got == want, "retry after a failure at allocation {n} of {allocs} != a clean run");
    }
    assert!(failures >= 8, "{failures} failure points");
}

/// Review finding: a hybrid's unchunked multi-token call evaluates inside `forward` (with its new
/// linear states); an evaluation error used to return Err with the cache already extended and
/// the logits dropped, so neither "evaluate again" nor a retry of `forward` was possible. It is
/// now atomic like a chunked call: every allocation from the n-th on fails, persistently, for n
/// swept across the whole call (from an empty cache and after a prefix; full, window + sinks with
/// a chunk larger than the call, and Q8; GPU and CPU); after each Err the length, the visible KV
/// rows and every conv/S state are unchanged, the cache is not poisoned, and the retry and the
/// next decode steps equal a fresh run bit for bit. (The no-rollback mutant fails this test.)
#[test]
fn unchunked_hybrid_prefill_is_atomic_under_allocation_failures() {
    let _serial = fault::GPU_COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let cfgs = [
        ("full", KvCacheConfig::default()),
        ("window 8 + 2 sinks, chunk 32", KvCacheConfig { window: Some(8), sinks: 2, prefill_chunk: Some(32), ..Default::default() }),
        ("q8", KvCacheConfig { quant: Q8, ..Default::default() }),
    ];
    let good = tokens(15, 8);
    for dev in [Device::Gpu, Device::Cpu] {
        let m = model(dev);
        for (name, cfg) in cfgs {
            assert!(cfg.chunk().is_none_or(|c| c >= good.len()), "{name}: the call must run unchunked");
            // after 40 tokens the window call wraps its ring (S + W + chunk = 42 rows; a call of at
            // most `chunk` tokens never overwrites a visible row); after 250 the full and Q8 calls
            // grow their stores past 256 rows (the rollback needs the pre-call stores)
            for prefix in [tokens(0, 7), tokens(9, 7), tokens(40, 7), tokens(250, 7)] {
                let base_cache = {
                    let mut cache = m.new_cache_with(cfg).unwrap();
                    if !prefix.is_empty() {
                        m.forward(&prefix, &mut cache, true).unwrap().eval().unwrap();
                    }
                    cache
                };
                let cache_with_prefix = || base_cache.deep_clone_for_tests().unwrap();
                let run_on = |cache: &mut KvCache| -> Vec<Obs> {
                    let mut out = vec![(m.forward(&good, cache, false).unwrap().to_bits().unwrap(), visible_rows(cache), states(cache))];
                    for t in [3u32, 17] {
                        out.push((m.forward(&[t], cache, true).unwrap().to_bits().unwrap(), visible_rows(cache), states(cache)));
                    }
                    out
                };
                m.forward(&good, &mut cache_with_prefix(), false).unwrap().eval().unwrap(); // warm the plan caches
                let mut counted = cache_with_prefix();
                let n0 = fault::count();
                m.forward(&good, &mut counted, false).unwrap().eval().unwrap();
                let allocs = fault::count() - n0;
                let want = run_on(&mut cache_with_prefix());
                let mut failures = 0;
                for n in (0..allocs).step_by((allocs / 16).max(1)) {
                    let mut cache = cache_with_prefix();
                    let (len, rows, st) = (cache.len(), visible_rows(&cache), states(&cache));
                    fault::fail_after(n);
                    let r = m.forward(&good, &mut cache, false);
                    fault::clear();
                    let Err(err) = r else { continue };
                    assert!(format!("{err}").contains("injected"), "{name}: {err}");
                    failures += 1;
                    let at = format!("{dev:?} {name} prefix {}: allocation {n} of {allocs}", prefix.len());
                    assert!(!cache.poisoned, "{at}: rollback failed");
                    assert_eq!(cache.len(), len, "{at}: length");
                    assert!(visible_rows(&cache) == rows, "{at}: visible KV rows changed");
                    assert!(states(&cache) == st, "{at}: conv/S states changed");
                    assert!(run_on(&mut cache) == want, "{at}: retry != fresh run");
                }
                assert!(failures >= 8, "{dev:?} {name}: {failures} failure points");
            }
        }
    }
}

/// Review finding: `forward` reads the cached f32 taps, while `conv_w` was a public field, so
/// replacing it kept the old taps silently. The weight is now set only through `set_conv_w`,
/// which rebuilds the taps: a new weight changes the output, and restoring it restores the bits.
#[test]
fn a_conv_weight_change_takes_effect() {
    let mut m = model(Device::Gpu);
    let toks = tokens(9, 3);
    let run = |m: &LlamaModel| m.forward(&toks, &mut KvCache::new(KINDS.len(), KvCacheConfig::default()), false).unwrap().to_bits().unwrap();
    let base = run(&m);
    let bits = |ts: &[Array]| ts.iter().map(|t| t.to_bits().unwrap()).collect::<Vec<_>>();
    let crate::nn::Mixer::Linear(la) = &mut m.layers[0].mixer else { panic!("layer 0 is linear") };
    let w0 = la.conv_w().clone();
    la.set_conv_w(w0.try_neg().unwrap()).unwrap();
    assert_eq!(bits(&la.conv_taps), bits(&crate::linear::conv_taps(&w0.try_neg().unwrap()).unwrap()), "taps rebuilt");
    assert!(la.set_conv_w(w0.try_slice(1, 0, 1).unwrap()).is_err(), "wrong shape refused");
    assert_ne!(run(&m), base, "a new conv weight changes the output");
    let crate::nn::Mixer::Linear(la) = &mut m.layers[0].mixer else { panic!("layer 0 is linear") };
    la.set_conv_w(w0).unwrap();
    assert_eq!(run(&m), base);
}

/// Review finding: `set_conv_w` checked only the shape. A non-float weight or one on another
/// device is refused, leaving the layer unchanged; a weight is stored contiguous and evaluated
/// with its taps, as `load` stores it.
#[test]
fn set_conv_w_stores_what_load_stores() {
    let mut m = model(Device::Gpu);
    let crate::nn::Mixer::Linear(la) = &mut m.layers[0].mixer else { panic!("layer 0 is linear") };
    let w0 = la.conv_w().clone();
    let (c, k) = (w0.shape()[0], w0.shape()[1]);
    let bits = |la: &crate::linear::GatedDeltaNet| (la.conv_w().to_bits().unwrap(), la.conv_taps.iter().map(|t| t.to_bits().unwrap()).collect::<Vec<_>>());
    let before = bits(la);
    let ints = Array::from_indices(&vec![1; c * k], &[c, k], Device::Gpu).unwrap();
    // refused up front by name (InvalidArgument), not by a failing op downstream
    let refused = |r: crate::Result<()>| matches!(r, Err(crate::Error::InvalidArgument(m)) if m.starts_with("conv weight"));
    assert!(refused(la.set_conv_w(ints)), "a non-float weight is refused");
    assert!(refused(la.set_conv_w(Array::from_slice(&vec![0.5; c * k], &[c, k], Device::Cpu).unwrap())), "another device is refused");
    assert_eq!(bits(la), before, "a refused weight leaves the layer unchanged");
    // a strided [C, K] view (the transpose of a [K, C] copy): stored row-major and evaluated
    let view = w0.t().try_contiguous().unwrap().t();
    assert!(!view.is_row_major());
    la.set_conv_w(view).unwrap();
    assert!(la.conv_w().is_row_major() && la.conv_w().is_evaluated(), "stored contiguous and evaluated");
    assert!(la.conv_taps.iter().all(Array::is_evaluated));
    assert_eq!(bits(la), before, "the same values give the same weight and taps");
}

/// Whether the pending graph behind `a` contains a node with a primitive matching `pred`.
fn graph_has(a: &Array, pred: impl Fn(&crate::array::Prim) -> bool) -> bool {
    let (mut stack, mut seen) = (vec![a.clone()], std::collections::HashSet::new());
    while let Some(x) = stack.pop() {
        if !seen.insert(std::sync::Arc::as_ptr(&x.0) as usize) {
            continue;
        }
        if let crate::array::State::Pending { prim, inputs } = &*x.0.state() {
            if pred(prim) {
                return true;
            }
            stack.extend(inputs.iter().cloned());
        }
    }
    false
}

/// LoRA adapters on every linear-attention projection (and the rest, PEFT all-linear; out_proj in
/// the file's and in the tiled head order) keep cached decode and short verify calls (T <= 8) on
/// the fused GDN kernels: the projections are adapted before `gdn_pre_t1`, out_proj after
/// `gdn_post_norm_t1`. Their logits, conv windows and S states equal the unfused one-shot
/// forward's bit for bit, on both streams, and GPU == CPU.
#[test]
fn lora_adapted_hybrid_decode_takes_the_fused_path_bit_exactly() {
    let toks = tokens(14, 9);
    for tiled in [false, true] {
        let mut per_dev = vec![];
        for dev in [Device::Gpu, Device::Cpu] {
            let mut m = model(dev);
            if tiled {
                for b in &mut m.layers {
                    if let crate::nn::Mixer::Linear(la) = &mut b.mixer {
                        la.out_tiled = Some(HK);
                    }
                }
            }
            let cfg = crate::lora::LoraConfig { r: 4, alpha: 8.0, target_modules: crate::lora::Targets::AllLinear, seed: 5, ..Default::default() };
            let mut ad = crate::lora::LoraAdapter::new(&m, cfg).unwrap();
            let mut r = reference::rng::Rng::new(17);
            let ps = ad.params().into_iter().map(|p| {
                let v: Vec<f32> = (0..p.size()).map(|_| r.uniform(-0.2, 0.2)).collect();
                Array::from_slice(&v, p.shape(), p.device()).unwrap().astype(p.dtype())
            });
            ad.set_params(ps.collect()).unwrap();
            m.adapter = Some(ad);
            // one-shot (T = 14 > 8: the unfused path)
            let mut c1 = KvCache::new(KINDS.len(), KvCacheConfig::default());
            let one = m.forward(&toks, &mut c1, false).unwrap().to_bits().unwrap();
            // prefill 9 (unfused), 3 decode steps (T = 1), one verify call of 2 (T = 2)
            let mut c2 = KvCache::new(KINDS.len(), KvCacheConfig::default());
            let mut got = m.forward(&toks[..9], &mut c2, false).unwrap().to_bits().unwrap();
            for part in [&toks[9..10], &toks[10..11], &toks[11..12], &toks[12..]] {
                let y = m.forward(part, &mut c2, false).unwrap();
                // (a T > 1 call is evaluated inside `forward`, atomically with the cache)
                if part.len() == 1 {
                    assert!(graph_has(&y, |p| matches!(p, crate::array::Prim::GdnPreT1 { .. })), "tiled {tiled} {dev:?}: LoRA decode left the fused GDN path");
                }
                got.extend(y.to_bits().unwrap());
            }
            assert_eq!(got, one, "tiled {tiled} {dev:?}: fused LoRA decode != unfused one-shot");
            assert_eq!(states(&c2), states(&c1), "tiled {tiled} {dev:?}: recurrent states differ");
            per_dev.push(got);
        }
        assert_eq!(per_dev[0], per_dev[1], "tiled {tiled}: GPU != CPU");
    }
}
