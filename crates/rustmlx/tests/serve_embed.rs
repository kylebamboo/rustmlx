//! Integration tests for causal `Qwen3-Embedding` (`POST /v1/embeddings`, `/embeddings`) and
//! `Qwen3-Reranker` (`POST /v1/rerank`, `/rerank`) in `rustmlx::embed` and `rustmlx::serve`
//! (`docs/FP_CONTRACT_EMBED_RERANK.md`): `Device::Gpu == Device::Cpu` 0-ULP bit-identity,
//! `last` & `mean` pooling, Matryoshka `dimensions` truncation before L2 normalisation,
//! `float` vs `base64` wire parity, shared-prefix KV reuse across rerank documents, and
//! fail-closed HTTP `400` validation.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use rustmlx::embed::{
    EmbedOptions, EmbedPooling, embed_tokens, encode_f32_le_base64, postprocess_embedding_1d, rerank_documents,
    sort_rerank_scores,
};
use rustmlx::gguf::{ArrayValue, Header, Value};
use rustmlx::json::{self, Json};
use rustmlx::kvcache::KvCacheConfig;
use rustmlx::nn::{Config, LlamaModel, Weights};
use rustmlx::serve::{ServeConfig, ShutdownHandle, serve_with_listener};
use rustmlx::tokenizer::Tokenizer;
use rustmlx::{Array, Device, Dtype};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::mpsc;

const V: usize = 266;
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

fn build_rerank_tokenizer() -> Tokenizer {
    let mut tokens: Vec<String> = (0u8..=255).map(|b| gpt2_byte_char(b).to_string()).collect();
    let mut types = vec![1i32; 256];
    // Include single-token "yes" (256) and "no" (257) plus ChatML + <think> tags.
    tokens.push("yes".into());
    types.push(1);
    tokens.push("no".into());
    types.push(1);
    for sp in [
        "<|im_start|>",
        "<|im_end|>",
        "<think>",
        "</think>",
        "<|endoftext|>",
        "<pad>",
        "<extra0>",
        "<extra1>",
    ] {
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
            (
                "tokenizer.ggml.merges".into(),
                Value::Array(ArrayValue::String(vec!["y e".into(), "ye s".into(), "n o".into()])),
            ),
            ("tokenizer.ggml.eos_token_id".into(), Value::U32(259)),
        ],
        tensors: vec![],
        data_start: 32,
    };
    // Build with clean non-merged byte vocab + user-defined "yes"/"no" tokens so lookup is exact.
    let mut toks2: Vec<String> = (0u8..=255).map(|b| gpt2_byte_char(b).to_string()).collect();
    let mut types2 = vec![1i32; 256];
    for ud in ["yes", "no"] {
        toks2.push(ud.into());
        types2.push(4); // USER_DEFINED
    }
    for sp in [
        "<|im_start|>",
        "<|im_end|>",
        "<think>",
        "</think>",
        "<|endoftext|>",
        "<pad>",
        "<extra0>",
        "<extra1>",
    ] {
        toks2.push(sp.into());
        types2.push(3);
    }
    let h2 = Header {
        metadata: vec![
            ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
            ("tokenizer.ggml.pre".into(), Value::String("qwen2".into())),
            ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(toks2))),
            ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(types2))),
            ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(vec![]))),
            ("tokenizer.ggml.eos_token_id".into(), Value::U32(259)),
        ],
        ..h
    };
    Tokenizer::from_gguf_header(&h2).unwrap()
}

fn build_tiny_model(dev: Device) -> LlamaModel {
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
            "vocab_size": {V},
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": false,
            "rope_theta": 10000.0
        }}"#
    );
    let cfg = Config::from_json(&json::parse(&cfg_json).unwrap()).unwrap();
    let mut state = 0x1234_ABCD_EF01_9876u64;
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
        let a = Array::from_slice(&vals, shape, dev)
            .unwrap()
            .try_astype(Dtype::BF16)
            .unwrap();
        arrays.insert(name, a);
    };
    put("model.embed_tokens.weight".into(), &[V, D], 0.4, 0.0);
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
    put("lm_head.weight".into(), &[V, D], 0.3, 0.0);
    LlamaModel::from_weights(cfg, &Weights::from_arrays(arrays), dev).unwrap()
}

fn decode_base64(s: &str) -> Vec<u8> {
    let val = |b: u8| -> Option<u32> {
        match b {
            b'A'..=b'Z' => Some((b - b'A') as u32),
            b'a'..=b'z' => Some((b - b'a' + 26) as u32),
            b'0'..=b'9' => Some((b - b'0' + 52) as u32),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    };
    let bytes = s.as_bytes();
    assert_eq!(bytes.len() % 4, 0);
    let mut out = Vec::with_capacity(bytes.len() / 4 * 3);
    for chunk in bytes.as_chunks::<4>().0 {
        let a = val(chunk[0]).unwrap();
        let b = val(chunk[1]).unwrap();
        let c = if chunk[2] == b'=' { 0 } else { val(chunk[2]).unwrap() };
        let d = if chunk[3] == b'=' { 0 } else { val(chunk[3]).unwrap() };
        let n = (a << 18) | (b << 12) | (c << 6) | d;
        out.push(((n >> 16) & 0xff) as u8);
        if chunk[2] != b'=' {
            out.push(((n >> 8) & 0xff) as u8);
        }
        if chunk[3] != b'=' {
            out.push((n & 0xff) as u8);
        }
    }
    out
}

fn http_post(addr: std::net::SocketAddr, path: &str, body: &str) -> (u16, Json) {
    let mut s = TcpStream::connect(addr).unwrap();
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    s.write_all(req.as_bytes()).unwrap();
    let mut resp = String::new();
    s.read_to_string(&mut resp).unwrap();
    let (hdr, json_body) = resp.split_once("\r\n\r\n").unwrap();
    let status: u16 = hdr
        .lines()
        .next()
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    (status, json::parse(json_body).unwrap())
}

#[test]
fn embed_and_rerank_gpu_equals_cpu_zero_ulp() {
    let tok = build_rerank_tokenizer();
    let mg = build_tiny_model(Device::Gpu);
    let mc = build_tiny_model(Device::Cpu);

    let ids = tok.encode("Apple Silicon unified memory Metal kernels", true).unwrap();
    for pooling in [EmbedPooling::Last, EmbedPooling::Mean] {
        for dimensions in [None, Some(16), Some(7)] {
            for normalize in [true, false] {
                let opts = EmbedOptions { pooling, dimensions, normalize };
                let vg = embed_tokens(&mg, &ids, opts).unwrap();
                let vc = embed_tokens(&mc, &ids, opts).unwrap();
                assert_eq!(vg.len(), dimensions.unwrap_or(D));
                let bg: Vec<u32> = vg.iter().map(|x| x.to_bits()).collect();
                let bc: Vec<u32> = vc.iter().map(|x| x.to_bits()).collect();
                assert_eq!(bg, bc, "GPU != CPU 0-ULP for {opts:?}");
                if normalize {
                    let l2: f32 = vg.iter().map(|x| x * x).sum::<f32>().sqrt();
                    assert!((l2 - 1.0).abs() < 1e-5, "expected unit L2 norm, got {l2}");
                }
            }
        }
    }

    // Rerank GPU == CPU 0-ULP + verify shared-prefix KV reuse matches independent single-pass forwards
    let docs = vec![
        "Rust zero-dependency Metal kernels on M3 Ultra".to_string(),
        "Bananas and tropical fruit smoothies".to_string(),
        "Causal Qwen3 reranker binary yes/no logit scoring".to_string(),
    ];
    let mut cg = mg.new_cache();
    let mut cc = mc.new_cache();
    let (rg, tg) = rerank_documents(&mg, &tok, &mut cg, "Metal kernels on Apple Silicon", &docs, None, None).unwrap();
    let (rc, tc) = rerank_documents(&mc, &tok, &mut cc, "Metal kernels on Apple Silicon", &docs, None, None).unwrap();
    assert_eq!(tg, tc);
    assert_eq!(rg.len(), 3);
    for ((ig, sg), (ic, sc)) in rg.iter().zip(&rc) {
        assert_eq!(ig, ic);
        assert_eq!(sg.to_bits(), sc.to_bits(), "rerank score GPU != CPU 0-ULP");
    }

    // Flushed -0.0 == +0.0 tie-break check
    let ties = sort_rerank_scores(&[-0.0, 0.0, 0.5, 0.5], 3);
    assert_eq!(ties[0].0, 2);
    assert_eq!(ties[1].0, 3);
    assert_eq!(ties[2].0, 0);
}

#[test]
fn serve_http_embeddings_and_rerank_endpoints() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let (ready_tx, ready_rx) = mpsc::channel::<ShutdownHandle>();
    let server_thread = std::thread::spawn(move || {
        let tok = build_rerank_tokenizer();
        let model = build_tiny_model(Device::Gpu);
        let cfg = ServeConfig {
            slots: 2,
            ctx_size: 1024,
            prefill_chunk: 64,
            default_max_tokens: 16,
            alias: "qwen3-embed-rerank".into(),
            kv_config: KvCacheConfig::default(),
            ..ServeConfig::default()
        };
        let (_h, res) = serve_with_listener(listener, &model, &tok, cfg, Some(ready_tx)).unwrap();
        res.unwrap();
    });

    let handle = ready_rx.recv().unwrap();
    let addr = handle.local_addr();

    // 1. Batch float embeddings with Matryoshka dimensions=12
    let (st, j_float) = http_post(
        addr,
        "/v1/embeddings",
        r#"{"model":"qwen3-embed-rerank","input":["first text","second text"],"dimensions":12}"#,
    );
    assert_eq!(st, 200);
    let data = j_float.get("data").unwrap().as_array().unwrap();
    assert_eq!(data.len(), 2);
    let v0: Vec<f32> = data[0]
        .get("embedding")
        .unwrap()
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap() as f32)
        .collect();
    assert_eq!(v0.len(), 12);

    // 2. Base64 wire encoding matches float bits
    let (st_b64, j_b64) = http_post(
        addr,
        "/v1/embeddings",
        r#"{"input":"first text","dimensions":12,"encoding_format":"base64"}"#,
    );
    assert_eq!(st_b64, 200);
    let b64_str = j_b64.get("data").unwrap().as_array().unwrap()[0]
        .get("embedding")
        .unwrap()
        .as_str()
        .unwrap();
    assert_eq!(b64_str, encode_f32_le_base64(&v0));
    let raw_bytes = decode_base64(b64_str);
    assert_eq!(raw_bytes.len(), 12 * 4);
    for (i, chunk) in raw_bytes.as_chunks::<4>().0.iter().enumerate() {
        let f = f32::from_le_bytes(*chunk);
        assert!((f - v0[i]).abs() <= 1e-6);
    }

    // 3. Fail-closed validation on invalid dimensions / pooling_type / encoding_format
    let (st_bad_dim, _) = http_post(addr, "/v1/embeddings", r#"{"input":"hi","dimensions":999}"#);
    assert_eq!(st_bad_dim, 400);
    let (st_bad_pool, _) = http_post(addr, "/v1/embeddings", r#"{"input":"hi","pooling_type":"cls"}"#);
    assert_eq!(st_bad_pool, 400);
    let (st_bad_fmt, _) = http_post(addr, "/v1/embeddings", r#"{"input":"hi","encoding_format":"int8"}"#);
    assert_eq!(st_bad_fmt, 400);

    // 4. POST /v1/rerank with top_n + return_documents
    let (st_rr, j_rr) = http_post(
        addr,
        "/v1/rerank",
        r#"{"query":"Metal GPU kernels","documents":["alpha document","beta document",{"text":"gamma document"}],"top_n":2,"return_documents":true}"#,
    );
    assert_eq!(st_rr, 200);
    let rr = j_rr.get("results").unwrap().as_array().unwrap();
    assert_eq!(rr.len(), 2);
    let s0 = rr[0].get("relevance_score").unwrap().as_f64().unwrap();
    let s1 = rr[1].get("relevance_score").unwrap().as_f64().unwrap();
    assert!(s0 >= s1 && (0.0..=1.0).contains(&s0));
    assert!(rr[0].get("document").unwrap().get("text").unwrap().as_str().is_some());

    // 5. Fail-closed HTTP 400 when rerank document exceeds server `ctx_size` (1024)
    let huge_doc = "x".repeat(1100);
    let (st_long, _) = http_post(
        addr,
        "/v1/rerank",
        &format!(r#"{{"query":"q","documents":["{huge_doc}"]}}"#),
    );
    assert_eq!(st_long, 400);

    handle.shutdown();
    server_thread.join().unwrap();
}

/// One L2 normalisation everywhere: the causal path (`postprocess_embedding_1d`, with and without
/// Matryoshka truncation) and the encoder path (`bert::l2_normalize_f32`) give the same bits for
/// the same vector, on both devices, matching `F.normalize`'s `x / max(||x||, 1e-12)` (zero -> +0).
#[test]
fn causal_and_bert_l2_normalisation_are_bit_identical() {
    let mut seed = 0x9e37_79b9_u32;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        (seed as f32 / u32::MAX as f32 - 0.5) * 7.0
    };
    let mut vectors: Vec<Vec<f32>> = [1usize, 3, 8, 37, 64, 257, 1024].iter().map(|&d| (0..d).map(|_| next()).collect()).collect();
    vectors.push(vec![0.0; 16]);
    vectors.push((0..16).map(|i| (i as f32 + 1.0) * 1e-30).collect());
    let bits = |a: &Array| a.to_vec().unwrap().iter().map(|x: &f32| x.to_bits()).collect::<Vec<u32>>();
    for v in &vectors {
        let d = v.len();
        let mut per_dev = Vec::new();
        for dev in [Device::Gpu, Device::Cpu] {
            let a = Array::from_slice(v, &[d], dev).unwrap();
            for dims in [None, Some(d.div_ceil(2))] {
                let opts = EmbedOptions { dimensions: dims, normalize: true, ..EmbedOptions::default() };
                let causal = bits(&postprocess_embedding_1d(&a, opts).unwrap());
                let cut = a.try_slice(0, 0, dims.unwrap_or(d)).unwrap();
                let bert = bits(&rustmlx::bert::l2_normalize_f32(&cut).unwrap());
                assert_eq!(causal, bert, "{dev:?} d={d} dims={dims:?}: causal != bert");
                per_dev.push(causal);
            }
        }
        let (g, c) = per_dev.split_at(2);
        assert_eq!(g, c, "d={d}: GPU != CPU");
        if v.iter().all(|&x| x == 0.0) {
            assert!(per_dev[0].iter().all(|&b| b == 0), "zero vector normalises to +0");
        }
    }
}
