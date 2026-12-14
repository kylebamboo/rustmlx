//! Integration tests for the `llama.cpp`-order Philox sampler chain
//! (`docs/FP_CONTRACT_SAMPLING_EXT.md`):
//! - 0-ULP `GPU == CPU` parity across `F32`, `F16`, and `BF16` logits for every extended filter;
//! - 100% token-for-token backward seed identity against `random::sample` and `generate_sampled`;
//! - `dry_breakers_from_tokenizer` single-token and multi-token sequence-breaker extraction;
//! - `rustmlx serve` HTTP acceptance of extended sampler fields and HTTP `400` refusal of Mirostat v1.

#![allow(clippy::unwrap_used)]

use rustmlx::gguf::{ArrayValue, GgmlType, Gguf, Value};
use rustmlx::gguf_write::{GgufWriter, TensorSpec};
use rustmlx::json;
use rustmlx::random::{
    DryBreakers, Key, SamplerChainParams, SamplerState, SamplingParams,
    dry_breakers_from_tokenizer, sample, sample_chain,
};
use rustmlx::serve::{ServeConfig, serve_with_listener};
use rustmlx::tokenizer::Tokenizer;
use rustmlx::{Array, Device, Dtype};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::mpsc;

fn make_tiny_gguf(path: &std::path::Path) {
    let vocab = 32usize;
    let d = 64usize;
    let ff = 128usize;
    let mut tokens: Vec<String> = (0..vocab).map(|i| format!("tok{i}")).collect();
    tokens[4] = "\n".into();
    tokens[5] = "-".into();
    tokens[6] = "--".into();
    tokens[7] = "a".into();
    tokens[8] = "b".into();
    let tok_types: Vec<i32> = vec![1; vocab];
    let md = vec![
        ("general.architecture".to_string(), Value::String("qwen3".into())),
        ("general.name".into(), Value::String("tiny-sampler".into())),
        ("qwen3.block_count".into(), Value::U32(1)),
        ("qwen3.context_length".into(), Value::U32(128)),
        ("qwen3.embedding_length".into(), Value::U32(d as u32)),
        ("qwen3.feed_forward_length".into(), Value::U32(ff as u32)),
        ("qwen3.attention.head_count".into(), Value::U32(2)),
        ("qwen3.attention.head_count_kv".into(), Value::U32(2)),
        ("qwen3.attention.key_length".into(), Value::U32(32)),
        ("qwen3.attention.value_length".into(), Value::U32(32)),
        ("qwen3.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-6)),
        ("qwen3.rope.freq_base".into(), Value::F32(10000.0)),
        ("general.file_type".into(), Value::U32(0)),
        ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
        ("tokenizer.ggml.pre".into(), Value::String("qwen2".into())),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(tokens))),
        ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(tok_types))),
        ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(vec![]))),
        ("tokenizer.ggml.bos_token_id".into(), Value::U32(0)),
        ("tokenizer.ggml.eos_token_id".into(), Value::U32(1)),
    ];
    let specs = vec![
        TensorSpec { name: "token_embd.weight".into(), ty: GgmlType::F32, dims: vec![d, vocab] },
        TensorSpec { name: "output_norm.weight".into(), ty: GgmlType::F32, dims: vec![d] },
        TensorSpec { name: "blk.0.attn_norm.weight".into(), ty: GgmlType::F32, dims: vec![d] },
        TensorSpec { name: "blk.0.attn_q.weight".into(), ty: GgmlType::F32, dims: vec![d, d] },
        TensorSpec { name: "blk.0.attn_k.weight".into(), ty: GgmlType::F32, dims: vec![d, d] },
        TensorSpec { name: "blk.0.attn_v.weight".into(), ty: GgmlType::F32, dims: vec![d, d] },
        TensorSpec { name: "blk.0.attn_q_norm.weight".into(), ty: GgmlType::F32, dims: vec![32] },
        TensorSpec { name: "blk.0.attn_k_norm.weight".into(), ty: GgmlType::F32, dims: vec![32] },
        TensorSpec { name: "blk.0.attn_output.weight".into(), ty: GgmlType::F32, dims: vec![d, d] },
        TensorSpec { name: "blk.0.ffn_norm.weight".into(), ty: GgmlType::F32, dims: vec![d] },
        TensorSpec { name: "blk.0.ffn_gate.weight".into(), ty: GgmlType::F32, dims: vec![d, ff] },
        TensorSpec { name: "blk.0.ffn_up.weight".into(), ty: GgmlType::F32, dims: vec![d, ff] },
        TensorSpec { name: "blk.0.ffn_down.weight".into(), ty: GgmlType::F32, dims: vec![ff, d] },
    ];
    let mut state = 0x1234_5678_9abc_def0u64;
    let mut next_f = |lo: f32, hi: f32| -> f32 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let u = ((state >> 40) as u32) as f32 / ((1u32 << 24) as f32);
        lo + u * (hi - lo)
    };
    let mut f = std::fs::File::create(path).unwrap();
    let mut w = GgufWriter::new(&mut f, &md, specs.clone()).unwrap();
    for s in &specs {
        let n: usize = s.dims.iter().product();
        let bytes: Vec<u8> = (0..n)
            .map(|_| if s.dims.len() == 1 { next_f(0.8, 1.2) } else { next_f(-0.3, 0.3) })
            .flat_map(f32::to_le_bytes)
            .collect();
        w.write_tensor(&bytes).unwrap();
    }
    w.finish().unwrap();
}

#[test]
fn gpu_eq_cpu_and_backward_seed_identity_on_model_and_arrays() {
    let dir = std::env::temp_dir().join(format!("rustmlx-sampler-chain-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let gguf_path = dir.join("tiny.gguf");
    make_tiny_gguf(&gguf_path);

    let g_gpu = Gguf::open(&gguf_path, Device::Gpu).unwrap();
    let tok = Tokenizer::from_gguf(&g_gpu).unwrap();
    let m_gpu = g_gpu.load_model().unwrap();
    let m_cpu = Gguf::open(&gguf_path, Device::Cpu).unwrap().load_model().unwrap();

    // 1. DryBreakers precomputation detects single-token "\n" (id 4) and multi-token "---" ([5, 6] & [6, 5]) and "ab" ([7, 8])
    let br = dry_breakers_from_tokenizer(&tok, &["\n".into(), "---".into(), "ab".into()]).unwrap();
    assert!(br.is_single(4));
    assert!(br.tails_of(5).is_some() && br.tails_of(6).is_some());
    assert_eq!(br.tails_of(7), Some(&[vec![8u32]][..]));

    // 2. Exact backward seed identity: generate_with_sampler == generate_sampled on GPU & CPU!
    let base = SamplingParams { temperature: 0.75, top_k: 8, top_p: 0.9 };
    let chain_base = SamplerChainParams::from(base);
    let prompt = [2u32, 3, 7, 8];
    let key = Key::new(2026);
    let old_tokens = m_gpu.generate_sampled(&prompt, 12, &[], &base, key, |_| {}).unwrap();
    let mut st_gpu = SamplerState::new(&chain_base, DryBreakers::default(), &prompt);
    let new_gpu = m_gpu.generate_with_sampler(&prompt, 12, &[], &chain_base, &mut st_gpu, key, |_| {}).unwrap();
    let mut st_cpu = SamplerState::new(&chain_base, DryBreakers::default(), &prompt);
    let new_cpu = m_cpu.generate_with_sampler(&prompt, 12, &[], &chain_base, &mut st_cpu, key, |_| {}).unwrap();
    assert_eq!(new_gpu, old_tokens, "chain with default extended filters must match generate_sampled bit-for-bit");
    assert_eq!(new_gpu, new_cpu, "GPU != CPU on basic chain");

    // 3. Full extended chain (penalties + DRY + top_n_sigma + typical_p + top_p + min_p + XTC) GPU == CPU
    let ext = SamplerChainParams {
        temperature: 0.85,
        top_k: 16,
        top_p: 0.92,
        min_p: 0.05,
        top_n_sigma: 2.0,
        typical_p: 0.95,
        xtc_probability: 0.5,
        xtc_threshold: 0.15,
        repeat_penalty: 1.15,
        repeat_last_n: 32,
        frequency_penalty: 0.1,
        presence_penalty: 0.05,
        dry_multiplier: 0.8,
        dry_base: 1.75,
        dry_allowed_length: 2,
        dry_penalty_last_n: -1,
        ..SamplerChainParams::default()
    };
    let mut sg = SamplerState::new(&ext, br.clone(), &prompt);
    let mut sc = SamplerState::new(&ext, br.clone(), &prompt);
    let eg = m_gpu.generate_with_sampler(&prompt, 14, &[], &ext, &mut sg, Key::new(77), |_| {}).unwrap();
    let ec = m_cpu.generate_with_sampler(&prompt, 14, &[], &ext, &mut sc, Key::new(77), |_| {}).unwrap();
    assert_eq!(eg, ec, "GPU != CPU on full extended sampler chain");

    // 4. Mirostat v2 GPU == CPU across F32, F16, BF16 arrays
    let miro = SamplerChainParams {
        temperature: 0.9,
        mirostat: 2,
        mirostat_tau: 4.0,
        mirostat_eta: 0.15,
        ..SamplerChainParams::default()
    };
    let vals: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.37).sin() * 4.0).collect();
    for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
        let ag = Array::from_slice(&vals, &[1, 64], Device::Gpu).unwrap().try_astype(dt).unwrap();
        let ac = Array::from_slice(&vals, &[1, 64], Device::Cpu).unwrap().try_astype(dt).unwrap();
        let mut mg = SamplerState::new(&miro, DryBreakers::default(), &[]);
        let mut mc = SamplerState::new(&miro, DryBreakers::default(), &[]);
        for s in 0..10u32 {
            let tg = sample_chain(&ag, &miro, &mut mg, Key::new(13).fold_in(s)).unwrap();
            let tc = sample_chain(&ac, &miro, &mut mc, Key::new(13).fold_in(s)).unwrap();
            assert_eq!(tg, tc);
            assert_eq!(mg.mirostat_mu.to_bits(), mc.mirostat_mu.to_bits());
            let mut sb = SamplerState::new(&chain_base, DryBreakers::default(), &[]);
            let want = sample(&ag, &base, Key::new(13).fold_in(s)).unwrap().to_bits().unwrap()[0];
            let got = sample_chain(&ag, &chain_base, &mut sb, Key::new(13).fold_in(s)).unwrap();
            assert_eq!(got, want);
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

fn post_raw(addr: std::net::SocketAddr, path: &str, body: &str) -> (u16, String) {
    let mut s = TcpStream::connect(addr).unwrap();
    write!(
        s,
        "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    let mut resp = String::new();
    s.read_to_string(&mut resp).unwrap();
    let (head, payload) = resp.split_once("\r\n\r\n").unwrap();
    let code: u16 = head.lines().next().unwrap().split_whitespace().nth(1).unwrap().parse().unwrap();
    (code, payload.to_string())
}

#[test]
fn serve_accepts_extended_samplers_and_rejects_mirostat_v1() {
    let dir = std::env::temp_dir().join(format!("rustmlx-serve-sampler-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let gguf_path = dir.join("tiny-serve.gguf");
    make_tiny_gguf(&gguf_path);

    let g = Gguf::open(&gguf_path, Device::Gpu).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let model = g.load_model().unwrap();

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let cfg = ServeConfig {
        slots: 1,
        ctx_size: 64,
        prefill_chunk: 16,
        default_max_tokens: 4,
        alias: "tiny-sampler".into(),
        ..ServeConfig::default()
    };
    let (tx, rx) = mpsc::channel();
    let th = std::thread::spawn(move || serve_with_listener(listener, &model, &tok, cfg, Some(tx)));
    let handle = rx.recv().unwrap();

    // 1. Mirostat v1 (`"mirostat": 1`) must fail closed with HTTP 400!
    let (c1, b1) = post_raw(
        addr,
        "/v1/completions",
        r#"{"prompt":"ab","max_tokens":3,"temperature":0.8,"mirostat":1}"#,
    );
    assert_eq!(c1, 400, "expected 400 for mirostat=1, got {c1}: {b1}");
    assert!(b1.contains("Mirostat v2"));

    // 2. Extended sampler chain (`min_p`, `top_n_sigma`, `dry_multiplier`, `xtc_probability`, `seed`) is deterministic!
    let req_body = r#"{"prompt":"ab","max_tokens":5,"temperature":0.8,"min_p":0.05,"top_n_sigma":2.0,"dry_multiplier":0.8,"xtc_probability":0.5,"xtc_threshold":0.2,"seed":1234}"#;
    let (c2, b2) = post_raw(addr, "/v1/completions", req_body);
    let (c3, b3) = post_raw(addr, "/v1/completions", req_body);
    assert_eq!(c2, 200, "unexpected error: {b2}");
    assert_eq!(c3, 200, "unexpected error: {b3}");
    let j2 = json::parse(&b2).unwrap();
    let j3 = json::parse(&b3).unwrap();
    assert_eq!(
        j2.get("content").and_then(json::Json::as_str),
        j3.get("content").and_then(json::Json::as_str)
    );

    // 3. Mirostat v2 (`"mirostat": 2`) succeeds cleanly
    let (c4, b4) = post_raw(
        addr,
        "/v1/completions",
        r#"{"prompt":"ab","max_tokens":4,"temperature":0.8,"mirostat":2,"mirostat_tau":4.0,"mirostat_eta":0.1,"seed":9}"#,
    );
    assert_eq!(c4, 200, "mirostat=2 failed: {b4}");

    handle.shutdown();
    let _ = th.join().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}
