#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Measured memory of a hybrid model's cache (KV rows of the attention layers plus the linear
//! layers' constant-size states) against `LlamaModel::kv_estimate`, on a synthetic model whose
//! recurrent states dominate (16 value heads of 128 x 128 f32: 1 MiB of S per linear layer).
//!
//! The tests read the process-wide live-byte counters, so they run one at a time.

use reference::dtype::Dtype;
use reference::rng::Rng;
use rustmlx::kvcache::{KvCacheConfig, KvQuant, KvUse};
use rustmlx::nn::{Config, KvCache, LlamaModel, Weights};
use rustmlx::{Array, Device, alloc};
use std::sync::Mutex;

static SERIAL: Mutex<()> = Mutex::new(());
fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

const V: usize = 96;
const PAGE: usize = 16 << 10;
/// L L L F, twice (Qwen3.5's pattern).
const KINDS: [bool; 8] = [true, true, true, false, true, true, true, false];
const D: usize = 64;
const F: usize = 64;
/// attention: 8 heads (and KV heads) of 128
const H: usize = 8;
const HD: usize = 128;
/// linear: 4 key heads, 16 value heads, 128 x 128, kernel 4
const HK: usize = 4;
const HV: usize = 16;
const DK: usize = 128;
const DV: usize = 128;
const KC: usize = 4;

fn model_on(dev: Device) -> LlamaModel {
    let mut r = Rng::new(3);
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
                add(format!("{l}.{n}.weight"), &[o, D], s, bf);
            }
            add(format!("{l}.conv1d.weight"), &[c, 1, KC], 0.8, bf);
            add(format!("{l}.dt_bias"), &[HV], 1.0, bf);
            add(format!("{l}.A_log"), &[HV], 2.0, Dtype::F32);
            add(format!("{l}.norm.weight"), &[DV], 1.5, Dtype::F32);
            add(format!("{l}.out_proj.weight"), &[D, HV * DV], 0.05, bf);
        } else {
            for (n, o, k) in [("q_proj", 2 * H * HD, D), ("k_proj", H * HD, D), ("v_proj", H * HD, D), ("o_proj", D, H * HD)] {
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
        r#"{{"model_type":"qwen3_5_text","hidden_size":{D},"num_hidden_layers":{},"num_attention_heads":{H},"num_key_value_heads":{H},
        "head_dim":{HD},"intermediate_size":{F},"vocab_size":{V},"rms_norm_eps":1e-6,"tie_word_embeddings":true,"attn_output_gate":true,
        "layer_types":[{}],"linear_conv_kernel_dim":{KC},"linear_key_head_dim":{DK},"linear_num_key_heads":{HK},
        "linear_num_value_heads":{HV},"linear_value_head_dim":{DV},
        "rope_parameters":{{"rope_type":"default","rope_theta":1e7,"partial_rotary_factor":0.25}}}}"#,
        KINDS.len(),
        kinds.join(",")
    );
    let config = Config::from_json(&rustmlx::json::parse_bytes(json.as_bytes()).unwrap()).unwrap();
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

/// Evaluate `y` and everything the cache holds (as a chunked call does after each chunk).
fn eval_with_cache(y: &Array, cache: &KvCache) {
    let mut roots = vec![y];
    let states: Vec<&Array> = (0..KINDS.len()).filter_map(|i| cache.linear_state(i)).flat_map(|s| [&s.conv, &s.s]).collect();
    roots.extend(states);
    roots.extend((0..KINDS.len()).filter_map(|i| cache.stores(i)).flat_map(|(k, v)| [k, v]));
    rustmlx::eval(&roots).unwrap();
}

/// The linear layers' states, page-rounded as allocated: per layer the conv window and S. After
/// a decode step S shares its buffer with that step's output row (`decoded`); after a multi-token
/// call it is a copy of its own.
fn state_bytes(decoded: bool) -> usize {
    let page = |b: usize| b.div_ceil(PAGE) * PAGE;
    let linear = KINDS.iter().filter(|&&l| l).count();
    let s = HV * DV * DK * 4 + if decoded { HV * DV * 4 } else { 0 };
    linear * (page((KC - 1) * (2 * HK * DK + HV * DV) * 2) + page(s))
}

fn modes() -> [(&'static str, KvCacheConfig); 3] {
    [
        ("full", KvCacheConfig { prefill_chunk: Some(16), ..Default::default() }),
        ("window 64 + 2 sinks", KvCacheConfig { window: Some(64), sinks: 2, prefill_chunk: Some(16), ..Default::default() }),
        ("q8", KvCacheConfig { quant: Some(KvQuant::Q8), prefill_chunk: Some(16), ..Default::default() }),
    ]
}

/// What a cache holds after a prompt and decode steps, measured as the live bytes it keeps
/// (allocated while it filled, still alive after the outputs are dropped), equals the estimate's
/// stored bytes, under either `KvUse`: the attention layers' KV rows plus the constant-size
/// linear states (6.3 MiB here; a cache built without them would be that much smaller).
#[test]
fn stored_kv_and_states_equal_the_estimate() {
    let _g = serial();
    let m = model();
    for (name, cfg) in modes() {
        let (prompt, context) = (100, 110);
        m.forward(&tokens(prompt, 1), &mut m.new_cache_with(cfg).unwrap(), true).unwrap().eval().unwrap(); // warm up
        let live0 = alloc::live_bytes();
        let mut cache = m.new_cache_with(cfg).unwrap();
        m.forward(&tokens(prompt, 1), &mut cache, true).unwrap().eval().unwrap();
        for t in tokens(context - prompt, 2) {
            m.forward(&[t], &mut cache, true).unwrap().eval().unwrap();
        }
        let held = (alloc::live_bytes() - live0) as usize;
        assert_eq!(held, cache.bytes(), "{name}: KvCache::bytes != the buffers the cache holds");
        let states = state_bytes(true);
        assert!(states >= 6 << 20, "the states dominate: {states}");
        for usage in [KvUse::PromptThenDecode, KvUse::MultiTurn] {
            let est = m.kv_estimate(prompt, context, &cfg, usage);
            eprintln!("{name} {usage:?}: held {held}, estimated stored {} (states {states}, KV {})", est.bytes, est.bytes - states);
            assert_eq!(held, est.bytes, "{name} {usage:?}: live bytes the cache holds != estimated stored bytes");
            assert!(est.peak_bytes >= held, "{name} {usage:?}: peak estimate below the stored bytes");
        }
        drop(cache);
    }
}

/// A chunked call holds the pre-call linear states until it ends (its rollback point). The same
/// tokens as one chunked call and as separate unchunked calls (no checkpoint; their outputs kept
/// alike, and every cache array evaluated after each part, as the chunked call does) differ at
/// their peaks by that hold (plus, in window mode, the saved ring rows), within the
/// `KvUse::MultiTurn` estimate's checkpoint bytes, which count the states; `PromptThenDecode`
/// (no later chunked call: the first call starts from no states) counts none of them. Measured
/// in full and Q8 modes: exactly the states, 6.2 MiB, and the separate calls with the pre-call
/// states held by hand peak at the chunked call's bytes.
#[test]
fn chunked_call_state_copies_are_in_the_estimate() {
    let _g = serial();
    let m = model();
    for (name, cfg) in modes() {
        let (prefix, call) = (tokens(70, 1), tokens(48, 2));
        let filled = || {
            let mut cache = m.new_cache_with(cfg).unwrap();
            m.forward(&prefix, &mut cache, true).unwrap().eval().unwrap();
            cache
        };
        m.forward(&call, &mut filled(), false).unwrap().eval().unwrap(); // warm the plan caches
        let mut cache = filled();
        let one = peak_of(|| m.forward(&call, &mut cache, false).unwrap().eval().unwrap());
        // the same tokens as separate unchunked calls, optionally holding the pre-call states
        // by hand (as the chunked call's checkpoint does)
        let separate = |hold: bool| {
            let mut split: KvCache = filled();
            let held: Vec<_> = if hold { (0..KINDS.len()).filter_map(|i| split.linear_state(i).cloned()).collect() } else { vec![] };
            let p = peak_of(|| {
                let mut outs = vec![];
                for part in call.chunks(16) {
                    let y = m.forward(part, &mut split, false).unwrap();
                    eval_with_cache(&y, &split);
                    outs.push(y);
                }
            });
            drop(held);
            p
        };
        let (parts, by_hand) = (separate(false), separate(true));
        let context = prefix.len() + call.len() + 1;
        let est = m.kv_estimate(prefix.len(), context, &cfg, KvUse::MultiTurn);
        let first = m.kv_estimate(prefix.len(), context, &cfg, KvUse::PromptThenDecode);
        let states = state_bytes(false);
        assert_eq!(first.checkpoint_bytes, 0, "{name}: PromptThenDecode holds no rollback copies");
        assert!(est.checkpoint_bytes >= state_bytes(true), "{name}: MultiTurn's checkpoint must count the states");
        eprintln!(
            "{name}: chunked call peak {one}; separate calls {parts}, holding the pre-call states {by_hand}; states {states}; chunked - separate {}; estimated checkpoint {}",
            one as isize - parts as isize,
            est.checkpoint_bytes
        );
        // held states add to every moment after the first part (before it they are the cache's
        // own): exactly the states when the peak comes later, less when the first part peaks
        assert!(by_hand - parts <= states, "{name}: holding the states added more than the states");
        if cfg.window.is_none() {
            assert_eq!((one, by_hand - parts), (by_hand, states), "{name}: the chunked call holds exactly the pre-call states");
        } else {
            // and the saved ring rows on top
            assert!(one >= by_hand, "{name}: chunked call {one} below the separate calls holding the states {by_hand}");
        }
        assert!(one <= parts + est.checkpoint_bytes, "{name}: chunked call peak {one} above separate calls {parts} + estimated checkpoint {}", est.checkpoint_bytes);
    }
}

/// Review finding: after an unchunked multi-token forward the new linear states (a copy of the
/// conv input's last rows, a copy of S) were not inputs of the logits, so `forward(..).eval()`
/// left them pending, pinning every linear layer's conv input [K-1+T, C] and `[S | y]` buffer
/// until the next call (GiBs at a 32k prompt on the 9B). `forward` now evaluates them with the
/// logits: after an unchunked prefill the live bytes are exactly the cache's buffers
/// (`KvCache::bytes`, page-rounded) plus the logits.
#[test]
fn unchunked_prefill_leaves_only_the_cache_and_the_logits() {
    let _g = serial();
    let m = model();
    let prompt = tokens(300, 1);
    m.forward(&prompt, &mut m.new_cache(), true).unwrap().eval().unwrap(); // warm up
    let live0 = alloc::live_bytes();
    let mut cache = m.new_cache();
    let y = m.forward(&prompt, &mut cache, true).unwrap();
    y.eval().unwrap();
    let held = (alloc::live_bytes() - live0) as usize;
    let logits = (V * 2).div_ceil(PAGE) * PAGE;
    let states = state_bytes(false);
    eprintln!("unchunked prefill: held {held} = cache {} + logits {logits} (states {states})", cache.bytes());
    assert_eq!(held, cache.bytes() + logits, "pending state graphs pinned extra buffers");
    assert!(cache.bytes() >= states, "the states are in KvCache::bytes");
    assert!(m.kv_estimate(300, 300, &KvCacheConfig::default(), KvUse::PromptThenDecode).bytes >= cache.bytes());
}

fn model() -> LlamaModel {
    model_on(Device::Gpu)
}

/// Review findings (round 3): a chunked hybrid call took a second, nested checkpoint per chunk
/// (each chunk is a multi-token call), and the estimate did not count the checkpoint a later
/// UNCHUNKED multi-token hybrid call takes. A checkpoint holds the cache's pre-call linear states
/// and, on the CPU in window mode, its whole KV stores: those bytes, read from the cache before the
/// call (every array a page-rounded buffer), must be within the `MultiTurn` checkpoint estimate
/// and close to it, on the GPU and the CPU, full and window. Exactly one checkpoint is taken per
/// call, unchunked or chunked. And measured: a chunked call's peak above the same parts as
/// separate calls (each its own one-chunk call) is within the estimate.
#[test]
fn hybrid_call_checkpoints_are_single_and_within_the_estimate() {
    use rustmlx::kvcache::checkpoints_taken;
    let _g = serial();
    let window = KvCacheConfig { window: Some(64), sinks: 2, prefill_chunk: Some(16), ..Default::default() };
    let cases = [
        (Device::Gpu, "full", KvCacheConfig::default()),
        (Device::Cpu, "full", KvCacheConfig::default()),
        (Device::Gpu, "window 64 + 2 sinks", window),
        (Device::Cpu, "window 64 + 2 sinks", window),
    ];
    let page = |b: usize| b.div_ceil(PAGE) * PAGE;
    for (dev, name, cfg) in cases {
        let m = model_on(dev);
        let (prefix, call) = (tokens(70, 1), tokens(48, 2));
        let filled = || {
            let mut cache = m.new_cache_with(cfg).unwrap();
            m.forward(&prefix, &mut cache, true).unwrap().eval().unwrap();
            cache
        };
        // an unchunked later call (shorter than a chunk), the last of the context: no later
        // chunked call in this estimate, so only the unchunked call's checkpoint is counted
        let short = &call[..8];
        let est_short = m.kv_estimate(prefix.len(), prefix.len() + short.len() + 1, &cfg, KvUse::MultiTurn);
        let mut cache = filled();
        let kv: usize = (0..KINDS.len()).filter_map(|i| cache.stores(i)).map(|(k, v)| page(k.size() * 2) + page(v.size() * 2)).sum();
        let states = cache.bytes() - kv;
        let held = states + if dev == Device::Cpu && cfg.window.is_some() { kv } else { 0 };
        let n0 = checkpoints_taken();
        m.forward(short, &mut cache, false).unwrap().eval().unwrap();
        assert_eq!(checkpoints_taken() - n0, 1, "{dev:?} {name}: checkpoints of an unchunked call");
        let mut decode = filled();
        let n0 = checkpoints_taken();
        m.forward(&short[..1], &mut decode, true).unwrap().eval().unwrap();
        assert_eq!(checkpoints_taken() - n0, 0, "{dev:?} {name}: a decode step takes no checkpoint");
        eprintln!("{dev:?} {name}: an unchunked call's checkpoint holds {held} (states {states}), estimated {}", est_short.checkpoint_bytes);
        assert!(held <= est_short.checkpoint_bytes, "{dev:?} {name}: {held} > estimate {}", est_short.checkpoint_bytes);
        assert!(held as f64 >= 0.9 * est_short.checkpoint_bytes as f64, "{dev:?} {name}: {held} far below the estimate {}", est_short.checkpoint_bytes);
        if cfg.window.is_none() {
            continue; // (full mode's chunked call: chunked_call_state_copies_are_in_the_estimate)
        }
        let est = m.kv_estimate(prefix.len(), prefix.len() + call.len() + 1, &cfg, KvUse::MultiTurn);
        let mut cache = filled();
        let n0 = checkpoints_taken();
        let one = peak_of(|| m.forward(&call, &mut cache, false).unwrap().eval().unwrap());
        assert_eq!(checkpoints_taken() - n0, 1, "{dev:?} {name}: checkpoints of a chunked call");
        let mut split = filled();
        let parts = peak_of(|| {
            let mut outs = vec![];
            for part in call.chunks(16) {
                let y = m.forward(part, &mut split, false).unwrap();
                eval_with_cache(&y, &split);
                outs.push(y);
            }
        });
        let extra = one as isize - parts as isize;
        eprintln!("{dev:?} {name}: chunked call {one}, the same parts as separate calls {parts}: {extra} more, estimated {}", est.checkpoint_bytes);
        assert!(extra <= est.checkpoint_bytes as isize, "{dev:?} {name}: chunked call holds {extra} > estimate {}", est.checkpoint_bytes);
    }
}
