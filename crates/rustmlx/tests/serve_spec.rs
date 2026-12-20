//! Integration tests for `serve --draft-model` / `--spec-ngram` speculative decoding.
//!
//! Uses a tiny synthetic Qwen3 model as target and (a) itself, (b) a differently-seeded perturbed
//! model as the draft, and checks that greedy and seeded-sampling outputs (single-slot and 4-slot
//! batched, with and without a JSON-schema grammar) are token-identical to plain decoding, which is
//! the exactness guarantee of sample-and-match verification.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use rustmlx::gguf::{ArrayValue, Header, Value};
use rustmlx::json;
use rustmlx::kvcache::KvCacheConfig;
use rustmlx::nn::{Config, LlamaModel, Weights};
use rustmlx::serve::{
    ServeConfig, ShutdownHandle, SpecConfig, SpecCountersSnapshot, check_draft_model, fail_batched_draft_steps_for_tests,
    fail_draft_picks_after_token_for_tests, fail_next_draft_cache_resets_for_tests, fail_next_lone_draft_steps_for_tests, serve_with_listener_spec,
};
use rustmlx::tokenizer::Tokenizer;
use rustmlx::{Array, Device, Dtype};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::{Arc, Barrier, Mutex, MutexGuard, mpsc};

/// The batched-draft fault knob is process-wide: the servers of this file run one test at a time.
fn serial() -> MutexGuard<'static, ()> {
    static SERIAL: Mutex<()> = Mutex::new(());
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

const TARGET_SEED: u64 = 0x5EED_CAFE_1234_5678;
const PERTURBED_SEED: u64 = 0x0BAD_F00D_9876_5432;

const V: usize = 264;
const D: usize = 32;
const F: usize = 64;

fn gpt2_byte_char(b: u8) -> char {
    let direct = (33..=126).contains(&b) || (161..=172).contains(&b) || b >= 174;
    if direct {
        b as char
    } else {
        let mut idx = 0u32;
        for prev in 0..b {
            let p_dir = (33..=126).contains(&prev) || (161..=172).contains(&prev) || prev >= 174;
            if !p_dir {
                idx += 1;
            }
        }
        char::from_u32(256 + idx).unwrap()
    }
}

fn build_chatml_tokenizer() -> Tokenizer {
    let mut tokens: Vec<String> = (0u8..=255).map(|b| gpt2_byte_char(b).to_string()).collect();
    let mut types = vec![1i32; 256];
    for sp in ["<|im_start|>", "<|im_end|>", "<think>", "</think>", "<|endoftext|>", "<pad>", "<extra0>", "<extra1>"] {
        tokens.push(sp.into());
        types.push(3);
    }
    assert_eq!(tokens.len(), V);
    let h = Header {
        version: 3,
        alignment: 32,
        metadata: vec![
            ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
            ("tokenizer.ggml.pre".into(), Value::String("qwen2".into())),
            ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(tokens))),
            ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(types))),
            ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(vec![]))),
            ("tokenizer.ggml.eos_token_id".into(), Value::U32(257)),
        ],
        tensors: vec![],
        data_start: 32,
    };
    Tokenizer::from_gguf_header(&h).unwrap()
}

fn build_tiny_model(dev: Device, seed: u64, vocab: usize) -> LlamaModel {
    let cfg_json = format!(
        r#"{{
            "architectures": ["Qwen3ForCausalLM"],
            "model_type": "qwen3",
            "hidden_size": {D},
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "intermediate_size": {F},
            "vocab_size": {vocab},
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": false,
            "rope_theta": 10000.0
        }}"#
    );
    let cfg = Config::from_json(&json::parse(&cfg_json).unwrap()).unwrap();
    let mut state = seed;
    let mut next_f32 = |scale: f32, center: f32| -> f32 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let u = ((state >> 40) as f32) * (1.0 / ((1u32 << 24) as f32));
        center + (2.0 * u - 1.0) * scale
    };
    let mut arrays = HashMap::new();
    let mut put = |name: String, shape: &[usize], scale: f32, center: f32| {
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = (0..n).map(|_| next_f32(scale, center)).collect();
        let a = Array::from_slice(&vals, shape, dev).unwrap().try_astype(Dtype::BF16).unwrap();
        arrays.insert(name, a);
    };
    put("model.embed_tokens.weight".into(), &[vocab, D], 0.4, 0.0);
    for i in 0..2 {
        let p = format!("model.layers.{i}");
        put(format!("{p}.input_layernorm.weight"), &[D], 0.1, 1.0);
        put(format!("{p}.self_attn.q_proj.weight"), &[D, D], 0.25, 0.0);
        put(format!("{p}.self_attn.k_proj.weight"), &[D, D], 0.25, 0.0);
        put(format!("{p}.self_attn.v_proj.weight"), &[D, D], 0.25, 0.0);
        put(format!("{p}.self_attn.o_proj.weight"), &[D, D], 0.25, 0.0);
        put(format!("{p}.self_attn.q_norm.weight"), &[16], 0.1, 1.0);
        put(format!("{p}.self_attn.k_norm.weight"), &[16], 0.1, 1.0);
        put(format!("{p}.post_attention_layernorm.weight"), &[D], 0.1, 1.0);
        put(format!("{p}.mlp.gate_proj.weight"), &[F, D], 0.25, 0.0);
        put(format!("{p}.mlp.up_proj.weight"), &[F, D], 0.25, 0.0);
        put(format!("{p}.mlp.down_proj.weight"), &[D, F], 0.25, 0.0);
    }
    put("model.norm.weight".into(), &[D], 0.1, 1.0);
    let mut head_vals = vec![0.0f32; vocab * D];
    for r in 0..vocab {
        let boost = if (97..=122).contains(&r) { 0.8 } else { 0.05 };
        for c in 0..D {
            head_vals[r * D + c] =
                next_f32(boost, if (97..=122).contains(&r) { 0.15 } else { -0.4 });
        }
    }
    arrays.insert(
        "lm_head.weight".into(),
        Array::from_slice(&head_vals, &[vocab, D], dev).unwrap().try_astype(Dtype::BF16).unwrap(),
    );
    LlamaModel::from_weights(cfg, &Weights::from_parts(arrays, HashMap::new()), dev).unwrap()
}

#[derive(Clone, Copy)]
enum Draft {
    None,
    Identical,
    Perturbed,
    /// A draft whose vocabulary is too small for the prompt's token ids: every draft forward fails.
    Broken,
    /// A draft without the last two vocabulary ids: only histories holding them make it fail.
    Short,
}

fn spawn(slots: usize, draft: Draft, spec: SpecConfig) -> (ShutdownHandle, std::thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let (tx, rx) = mpsc::channel();
    let cfg = ServeConfig {
        port: 0,
        slots,
        ctx_size: 512,
        prefill_chunk: 128,
        coop_prefill_chunk: Some(128),
        default_max_tokens: 24,
        alias: "spec-test".into(),
        reasoning_split: false,
        kv_config: KvCacheConfig::default(),
        spec,
        ..ServeConfig::default()
    };
    let jh = std::thread::spawn(move || {
        let tok = build_chatml_tokenizer();
        let model = build_tiny_model(Device::Gpu, TARGET_SEED, V);
        let dm = match draft {
            Draft::None => None,
            Draft::Identical => Some(build_tiny_model(Device::Gpu, TARGET_SEED, V)),
            Draft::Perturbed => Some(build_tiny_model(Device::Gpu, PERTURBED_SEED, V)),
            Draft::Broken => Some(build_tiny_model(Device::Gpu, PERTURBED_SEED, 64)),
            Draft::Short => Some(build_tiny_model(Device::Gpu, TARGET_SEED, V - 2)),
        };
        let _ = serve_with_listener_spec(listener, &model, dm.as_ref(), &tok, cfg, Some(tx)).unwrap();
    });
    (rx.recv().unwrap(), jh)
}

fn post_chat(addr: SocketAddr, prompt: &str, max_tokens: usize, temp: f32, seed: u64, extra: &str) -> (String, String, u64) {
    let body = format!(
        r#"{{"model":"batch-decode-test","messages":[{{"role":"user","content":"{prompt}"}}],"max_tokens":{max_tokens},"temperature":{temp},"seed":{seed},"stream":false,"cache_prompt":false{extra}}}"#
    );
    let mut s = TcpStream::connect(addr).unwrap();
    write!(
        s,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    s.flush().unwrap();
    let mut resp = String::new();
    s.read_to_string(&mut resp).unwrap();
    let (head, payload) = resp.split_once("\r\n\r\n").unwrap();
    let code: u16 = head.lines().next().unwrap().split_whitespace().nth(1).unwrap().parse().unwrap();
    assert_eq!(code, 200, "unexpected HTTP {code}: {payload}");
    let v = json::parse(payload).unwrap();
    let choice = &v.get("choices").unwrap().as_array().unwrap()[0];
    let content = choice.get("message").unwrap().get("content").unwrap().as_str().unwrap().to_string();
    let finish = choice.get("finish_reason").unwrap().as_str().unwrap().to_string();
    let n_comp = v.get("usage").unwrap().get("completion_tokens").unwrap().as_u64().unwrap();
    (content, finish, n_comp)
}

const PROMPTS: [&str; 4] = [
    "alpha alpha alpha alpha",
    "bravo charlie delta bravo charlie delta",
    "echo foxtrot golf hotel india juliet",
    "kilo lima mike november oscar papa quebec romeo sierra",
];
const MAX_TOKENS: [usize; 4] = [40, 33, 37, 29];
const SCHEMA: &str = r#","response_format":{"type":"json_schema","json_schema":{"name":"rec","strict":true,"schema":{"type":"object","properties":{"a":{"type":"boolean"},"b":{"type":"integer","minimum":0,"maximum":9}},"required":["a","b"],"additionalProperties":false}}}"#;

type Outs = Vec<(String, String, u64)>;

/// (greedy, seeded t=0.8, greedy+schema, seeded t=0.7 + schema) outputs, sequential or 4 concurrent.
fn run_suite(addr: SocketAddr, concurrent: bool) -> [Outs; 4] {
    let cases: [(f32, u64, &str); 4] = [(0.0, 42, ""), (0.8, 100, ""), (0.0, 7, SCHEMA), (0.7, 300, SCHEMA)];
    cases.map(|(temp, seed, extra)| {
        if !concurrent {
            return (0..4).map(|i| post_chat(addr, PROMPTS[i], MAX_TOKENS[i], temp, seed + i as u64, extra)).collect();
        }
        let barrier = Arc::new(Barrier::new(4));
        let hs: Vec<_> = (0..4)
            .map(|i| {
                let b = Arc::clone(&barrier);
                std::thread::spawn(move || {
                    b.wait();
                    post_chat(addr, PROMPTS[i], MAX_TOKENS[i], temp, seed + i as u64, extra)
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    })
}

fn suite_on(slots: usize, draft: Draft, spec: SpecConfig) -> ([Outs; 4], SpecCountersSnapshot) {
    let (h, jh) = spawn(slots, draft, spec);
    let out = run_suite(h.local_addr(), slots > 1);
    let counters = h.spec_counters();
    h.shutdown();
    jh.join().unwrap();
    (out, counters)
}

fn no_spec() -> SpecConfig {
    SpecConfig { ngram: Some(false), ..SpecConfig::default() }
}

fn eager_draft() -> SpecConfig {
    SpecConfig { draft_p_min: 0.0, draft_max: 5, ..no_spec() }
}

#[test]
fn draft_model_outputs_are_identical_to_plain_decoding() {
    let _serial = serial();
    let (reference, none) = suite_on(1, Draft::None, no_spec());
    assert_eq!(none, SpecCountersSnapshot::default());
    for (label, slots, draft) in [
        ("self/1-slot", 1, Draft::Identical),
        ("perturbed/1-slot", 1, Draft::Perturbed),
        ("self/4-slot", 4, Draft::Identical),
        ("perturbed/4-slot", 4, Draft::Perturbed),
    ] {
        let (got, c) = suite_on(slots, draft, eager_draft());
        for (k, (g, r)) in got.iter().zip(&reference).enumerate() {
            assert_eq!(g, r, "{label}: case {k} diverged from plain decoding");
        }
        let d = c.draft_model;
        assert!(d.steps > 0 && d.drafted > 0, "{label}: no drafts verified ({d:?})");
        assert_eq!(c.ngram.drafted, 0);
        assert_eq!(c.draft_failures, 0, "{label}");
        if matches!(draft, Draft::Identical) {
            // Self-drafting must be accepted almost always (greedy cases dominate the counts).
            assert!(d.accepted * 2 >= d.drafted, "{label}: self-draft acceptance too low ({d:?})");
        }
    }
}

#[test]
fn a_failing_draft_model_costs_only_the_speculation_once_per_request() {
    let _serial = serial();
    let (reference, _) = suite_on(1, Draft::None, no_spec());
    let requests = reference.iter().map(Vec::len).sum::<usize>() as u64;
    for (label, slots) in [("1-slot", 1), ("4-slot batched", 4)] {
        let (got, c) = suite_on(slots, Draft::Broken, eager_draft());
        assert_eq!(got, reference, "{label}: a failing draft changed the output");
        assert_eq!(c.draft_model.drafted, 0, "{label}");
        // one failure per request, not one per decoded token: the request stops drafting
        assert_eq!(c.draft_failures, requests, "{label}");
        assert_eq!(c.draft_batch_failures, 0, "{label}: the failures are each lane's own");
    }
}

/// Batched draft forwards that always fail (as on an out-of-memory or kernel error) while one lane
/// at a time works: each failure opens a short solo window, outputs equal plain decoding, nobody is
/// disabled, and the failed lanes' draft KV is rolled back rather than re-prefilled.
#[test]
fn a_failing_batched_draft_step_falls_back_to_drafting_each_lane_alone() {
    let _serial = serial();
    let (reference, _) = suite_on(1, Draft::None, no_spec());
    let (_, healthy) = suite_on(4, Draft::Identical, eager_draft());
    let _fault = fail_batched_draft_steps_for_tests();
    let (got, c) = suite_on(4, Draft::Identical, eager_draft());
    assert_eq!(got, reference, "the fallback changed the output");
    assert!(c.draft_batch_failures > 0, "the batched step never ran ({c:?})");
    assert_eq!(c.draft_failures, 0, "a batch-only failure must not disable a request ({c:?})");
    assert!(c.draft_model.drafted > 0, "no per-lane drafts after the batch failure ({c:?})");
    // at most one re-prefill (prompt <= 73 + generated <= 40 tokens) per lane per batched failure,
    // never one per token; slot-to-slot prefix reuse moves the healthy count a little
    let requests = reference.iter().map(Vec::len).sum::<usize>() as u64;
    let bound = healthy.draft_catchup_tokens + requests * 8 + c.draft_batch_failures * 4 * 120;
    assert!(
        c.draft_catchup_tokens <= bound,
        "draft catch-up fed {} tokens (healthy {}, bound {bound})",
        c.draft_catchup_tokens,
        healthy.draft_catchup_tokens
    );
}

/// Batched forwards that keep failing back off exponentially: the solo window doubles each time
/// (8, 16, 32, ...), so failed batched forwards grow about logarithmically with the steps decoded.
#[test]
fn repeated_batch_only_draft_failures_back_off_exponentially() {
    let _serial = serial();
    let (reference, _) = suite_on(1, Draft::None, no_spec());
    let _fault = fail_batched_draft_steps_for_tests();
    let (h, jh) = spawn(4, Draft::Identical, eager_draft());
    let mut got: [Outs; 4] = Default::default();
    for _ in 0..3 {
        got = run_suite(h.local_addr(), true);
        assert_eq!(got, reference, "the fallback changed the output");
    }
    let c = h.spec_counters();
    h.shutdown();
    jh.join().unwrap();
    // lanes draft alone: every verify step is at most one engine step
    let steps = c.draft_model.steps.max(2);
    let log2 = 64 - u64::from(steps.leading_zeros());
    assert!(c.draft_batch_failures >= 1, "{c:?}");
    assert!(c.draft_batch_failures <= log2, "{} batched failures over {steps} draft steps ({c:?})", c.draft_batch_failures);
    assert_eq!(got.len(), 4);
}

/// A failed batched forward leaves the lanes' draft KV half-fed; rebuilding one of those caches
/// fails once. That request stops drafting (its stale cache emptied, never fed on top of), the
/// others keep drafting, outputs equal plain decoding, and no draft KV grows past its history.
#[test]
fn a_draft_cache_that_cannot_be_rebuilt_stops_only_its_request() {
    let _serial = serial();
    let (reference, _) = suite_on(1, Draft::None, no_spec());
    let (_, healthy) = suite_on(4, Draft::Identical, eager_draft());
    let _fault = fail_batched_draft_steps_for_tests();
    let cache_fault = fail_next_draft_cache_resets_for_tests(1);
    let (got, c) = suite_on(4, Draft::Identical, eager_draft());
    drop(cache_fault);
    assert_eq!(got, reference, "a failed cache rebuild changed the output");
    assert_eq!(c.draft_failures, 1, "the request whose cache could not be rebuilt stops drafting ({c:?})");
    assert!(c.draft_model.drafted > 0, "{c:?}");
    let requests = reference.iter().map(Vec::len).sum::<usize>() as u64;
    let bound = healthy.draft_catchup_tokens + requests * 8 + c.draft_batch_failures * 4 * 120;
    assert!(c.draft_catchup_tokens <= bound, "draft catch-up fed {} tokens (bound {bound})", c.draft_catchup_tokens);
}

/// One slot: the first request's draft fails twice in a row, so it stops drafting, and rebuilding its
/// draft cache fails too, leaving the stale cache poisoned. The cache is emptied and unpoisoned in
/// place, so every later request on that slot drafts again; outputs equal plain decoding.
#[test]
fn a_slot_whose_draft_cache_could_not_be_rebuilt_drafts_for_the_next_request() {
    let _serial = serial();
    let (reference, _) = suite_on(1, Draft::None, no_spec());
    fail_next_lone_draft_steps_for_tests(2);
    let cache_fault = fail_next_draft_cache_resets_for_tests(1);
    let (got, c) = suite_on(1, Draft::Identical, eager_draft());
    drop(cache_fault);
    fail_next_lone_draft_steps_for_tests(0);
    assert_eq!(got, reference);
    assert_eq!(c.draft_failures, 1, "only the first request stops drafting ({c:?})");
    let requests = reference.iter().map(Vec::len).sum::<usize>() as u64;
    assert!(c.draft_model.steps >= requests - 1, "later requests on the slot did not draft ({c:?})");
}

/// A draft step that fails once (a transient error) only costs that step: the request keeps drafting.
#[test]
fn a_draft_step_that_fails_once_keeps_the_request_drafting() {
    let _serial = serial();
    let (reference, _) = suite_on(1, Draft::None, no_spec());
    fail_next_lone_draft_steps_for_tests(1);
    let (got, c) = suite_on(1, Draft::Identical, eager_draft());
    fail_next_lone_draft_steps_for_tests(0);
    assert_eq!(got, reference);
    assert_eq!(c.draft_failures, 0, "one failure must not disable a request ({c:?})");
    assert!(c.draft_model.drafted > 0);
}

const FORCED: &str = r#","logit_bias":{"262":100}"#;

/// Three long healthy requests are decoding (and drafting) when a fourth, forced by `logit_bias` to
/// emit id 262, joins the batch. Returns all outputs and the counters when the fourth finished and
/// at the end.
fn forced_request_joins(draft: Draft) -> (Outs, SpecCountersSnapshot, SpecCountersSnapshot) {
    let (h, jh) = spawn(4, draft, eager_draft());
    let addr = h.local_addr();
    let healthy: Vec<_> = (0..3).map(|i| std::thread::spawn(move || post_chat(addr, PROMPTS[i], 160, 0.0, 1, ""))).collect();
    let t0 = std::time::Instant::now();
    while !matches!(draft, Draft::None) && h.spec_counters().draft_model.drafted == 0 {
        assert!(t0.elapsed().as_secs() < 60, "the healthy requests never drafted");
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    let forced = post_chat(addr, PROMPTS[3], 8, 0.0, 1, FORCED);
    let at_forced = h.spec_counters();
    let mut outs: Outs = healthy.into_iter().map(|t| t.join().unwrap()).collect();
    outs.push(forced);
    let c = h.spec_counters();
    h.shutdown();
    jh.join().unwrap();
    (outs, at_forced, c)
}

/// The draft lacks id 262, so the forced request's batched draft forward fails. Only that request
/// stops drafting; the others return to batched drafting, and every output equals plain decoding.
#[test]
fn a_draft_failure_in_the_batched_step_disables_only_the_failing_request() {
    let _serial = serial();
    let (reference, _, _) = forced_request_joins(Draft::None);
    let (got, at_forced, c) = forced_request_joins(Draft::Short);
    assert_eq!(got, reference, "a failing draft changed the output");
    assert_eq!(c.draft_failures, 1, "only the forced request may stop drafting ({c:?})");
    // one batched failure per strike: the lane failing alone closes the solo window at once
    assert_eq!(c.draft_batch_failures, 2, "{c:?}");
    assert!(c.draft_model.drafted > at_forced.draft_model.drafted, "the healthy requests stopped drafting ({at_forced:?} -> {c:?})");
    assert!(c.draft_batched_calls > at_forced.draft_batched_calls, "batched drafting never resumed ({at_forced:?} -> {c:?})");
}

/// A failure choosing one lane's draft token is that lane's own: no solo window for the others.
#[test]
fn a_draft_pick_failure_is_attributed_to_its_lane() {
    let _serial = serial();
    let (reference, _, _) = forced_request_joins(Draft::None);
    fail_draft_picks_after_token_for_tests(Some(262));
    let (got, at_forced, c) = forced_request_joins(Draft::Identical);
    fail_draft_picks_after_token_for_tests(None);
    assert_eq!(got, reference);
    assert_eq!(c.draft_failures, 1, "{c:?}");
    assert_eq!(c.draft_batch_failures, 0, "a lane's pick failure put the batch in solo mode ({c:?})");
    assert!(c.draft_batched_calls > at_forced.draft_batched_calls, "{at_forced:?} -> {c:?}");
}

#[test]
fn draft_p_min_and_draft_min_gate_speculation_without_changing_output() {
    let _serial = serial();
    let (reference, _) = suite_on(1, Draft::None, no_spec());
    let (got, c) = suite_on(1, Draft::Identical, SpecConfig { draft_p_min: 1.0, ..no_spec() });
    assert_eq!(got, reference);
    assert_eq!(c.draft_model.drafted, 0, "p_min = 1 must stop every draft");
    let (got, c) = suite_on(4, Draft::Perturbed, SpecConfig { draft_min: 5, ..eager_draft() });
    assert_eq!(got, reference);
    assert!(c.draft_model.steps == 0 || c.draft_model.drafted >= 5 * c.draft_model.steps);
}

#[test]
fn batched_ngram_lookup_outputs_are_identical_to_plain_decoding() {
    let _serial = serial();
    let (reference, _) = suite_on(4, Draft::None, no_spec());
    let (got, c) = suite_on(4, Draft::None, SpecConfig { ngram: Some(true), ngram_draft_max: 4, ..SpecConfig::default() });
    assert_eq!(got, reference);
    assert_eq!(c.draft_model.drafted, 0);
    assert!(c.ngram.steps > 0, "repetitive prompts should trigger n-gram drafts ({c:?})");
}

#[test]
fn incompatible_draft_models_are_refused_at_startup() {
    let _serial = serial();
    let tok = build_chatml_tokenizer();
    let target = build_tiny_model(Device::Gpu, TARGET_SEED, V);
    let ok = build_tiny_model(Device::Gpu, PERTURBED_SEED, V);
    check_draft_model(&target, &tok, &ok, Some(&tok), KvCacheConfig::default()).unwrap();
    let windowed = KvCacheConfig { window: Some(64), ..KvCacheConfig::default() };
    assert!(check_draft_model(&target, &tok, &ok, None, windowed).is_err());
    let wide = build_tiny_model(Device::Gpu, PERTURBED_SEED, V + 200);
    let err = check_draft_model(&target, &tok, &wide, None, KvCacheConfig::default()).unwrap_err();
    assert!(err.to_string().contains("vocab_size"), "{err}");
    assert!(SpecConfig { draft_max: 0, ..SpecConfig::default() }.validate().is_err());
}
