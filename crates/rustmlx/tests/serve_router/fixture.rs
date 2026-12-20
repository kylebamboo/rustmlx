//! Shared fixtures for the router tests: a tiny ChatML tokenizer and Qwen3-shaped model, an
//! on-disk safetensors copy for load/unload, a raw HTTP client and a router spawner.

use rustmlx::gguf::{ArrayValue, Header, Value};
use rustmlx::json;
use rustmlx::nn::{Config, LlamaModel, Weights};
use rustmlx::serve::{
    ModelEntryConfig, PreloadedModel, RouterConfig, RouterShutdownHandle, ServeConfig,
    serve_router_preloaded,
};
use rustmlx::tokenizer::Tokenizer;
use rustmlx::{Array, Device, Dtype};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::mpsc;
use std::time::Duration;

pub const V: usize = 264;
const D: usize = 32;
const F: usize = 64;

pub fn gpt2_byte_char(b: u8) -> char {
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

pub fn build_chatml_tokenizer() -> Tokenizer {
    let mut tokens: Vec<String> = (0u8..=255).map(|b| gpt2_byte_char(b).to_string()).collect();
    let mut types = vec![1i32; 256];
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
            ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(vec![]))),
            ("tokenizer.ggml.eos_token_id".into(), Value::U32(257)),
        ],
        tensors: vec![],
        data_start: 32,
    };
    Tokenizer::from_gguf_header(&h).unwrap()
}

pub fn tiny_config_json() -> String {
    format!(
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
    )
}

pub fn build_tiny_weights(seed: u64, dev: Device) -> HashMap<String, Array> {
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
    let mut head_vals = vec![0.0f32; V * D];
    for r in 0..V {
        let boost = if (97..=122).contains(&r) { 0.8 } else { 0.05 };
        for c in 0..D {
            head_vals[r * D + c] =
                next_f32(boost, if (97..=122).contains(&r) { 0.15 } else { -0.4 });
        }
    }
    arrays.insert(
        "lm_head.weight".into(),
        Array::from_slice(&head_vals, &[V, D], dev)
            .unwrap()
            .try_astype(Dtype::BF16)
            .unwrap(),
    );
    arrays
}

pub fn build_tiny_model(seed: u64, dev: Device) -> LlamaModel {
    let cfg = Config::from_json(&json::parse(&tiny_config_json()).unwrap()).unwrap();
    let arrays = build_tiny_weights(seed, dev);
    LlamaModel::from_weights(cfg, &Weights::from_parts(arrays, HashMap::new()), dev).unwrap()
}

pub fn write_tiny_safetensors_dir(dir: &std::path::Path, seed: u64) {
    let _ = std::fs::remove_dir_all(dir);
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("config.json"), tiny_config_json()).unwrap();
    // Minimal byte-level BPE tokenizer.json with V=264 tokens.
    let mut vocab_entries = Vec::with_capacity(V);
    for b in 0u8..=255 {
        let ch = gpt2_byte_char(b).to_string();
        let esc = ch.replace('\\', "\\\\").replace('"', "\\\"");
        vocab_entries.push(format!("\"{esc}\":{b}"));
    }
    for (i, sp) in [
        "<|im_start|>",
        "<|im_end|>",
        "<think>",
        "</think>",
        "<|endoftext|>",
        "<pad>",
        "<extra0>",
        "<extra1>",
    ]
    .iter()
    .enumerate()
    {
        vocab_entries.push(format!("\"{sp}\":{}", 256 + i));
    }
    let tok_json = format!(
        r#"{{
            "version": "1.0",
            "added_tokens": [
                {{"id": 256, "content": "<|im_start|>", "special": true}},
                {{"id": 257, "content": "<|im_end|>", "special": true}}
            ],
            "normalizer": null,
            "pre_tokenizer": {{"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false}},
            "decoder": {{"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false}},
            "model": {{"type": "BPE", "vocab": {{{}}}, "merges": []}}
        }}"#,
        vocab_entries.join(",")
    );
    std::fs::write(dir.join("tokenizer.json"), tok_json).unwrap();
    let arrays = build_tiny_weights(seed, Device::Cpu);
    let pairs: Vec<(&str, &Array)> = arrays.iter().map(|(k, v)| (k.as_str(), v)).collect();
    rustmlx::safetensors::save(dir.join("model.safetensors"), &pairs, &[]).unwrap();
}

pub fn raw_http(
    addr: std::net::SocketAddr,
    method: &str,
    path: &str,
    body: &str,
) -> (u16, String, String) {
    let mut s = TcpStream::connect(addr).unwrap();
    let _ = s.set_read_timeout(Some(Duration::from_secs(30)));
    write!(
        s,
        "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    s.flush().unwrap();
    let mut resp = String::new();
    s.read_to_string(&mut resp).unwrap();
    let (head, body_part) = resp.split_once("\r\n\r\n").unwrap_or((&resp, ""));
    let code: u16 = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|c| c.parse().ok())
        .unwrap_or(0);
    (code, head.to_string(), body_part.to_string())
}

pub fn tiny_entry_cfg(alias: &str, max_queue_depth: usize, weight: u32) -> ModelEntryConfig {
    let serve = ServeConfig {
        slots: 2,
        ctx_size: 128,
        prefill_chunk: 32,
        default_max_tokens: 6,
        alias: alias.into(),
        ..ServeConfig::default()
    };
    let mut cfg = ModelEntryConfig::from_serve(alias, None, serve);
    cfg.max_queue_depth = max_queue_depth;
    cfg.weight = weight;
    cfg.device = Device::Cpu;
    cfg.exec_mode = rustmlx::ExecMode::Exact;
    cfg
}

pub fn spawn_router(
    rcfg: RouterConfig,
    preloaded: Vec<PreloadedModel>,
    extra_unloaded: Vec<ModelEntryConfig>,
) -> (RouterShutdownHandle, std::thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let (tx, rx) = mpsc::channel();
    let jh = std::thread::spawn(move || {
        let _ = serve_router_preloaded(listener, rcfg, preloaded, extra_unloaded, Some(tx)).unwrap();
    });
    let handle = rx.recv_timeout(Duration::from_secs(120)).expect("the router never reported ready");
    (handle, jh)
}

/// Join the router thread after `shutdown()`, failing (instead of hanging) if it does not return.
pub fn join_router(jh: std::thread::JoinHandle<()>) {
    wait_until("the router to return after shutdown", || jh.is_finished());
    jh.join().unwrap();
}

/// A greedy chat request that cannot stop early: every special token (the stop tokens among
/// them) is biased by -100, so it generates exactly `max_tokens` tokens.
pub fn no_stop_chat(alias: &str, content: &str, max_tokens: usize) -> String {
    let bias: Vec<String> = (256..V).map(|t| format!("\"{t}\":-100")).collect();
    format!(
        r#"{{"model":{},"messages":[{{"role":"user","content":{}}}],"max_tokens":{max_tokens},"temperature":0.0,"logit_bias":{{{}}}}}"#,
        rustmlx::serve::chat::json_quote(alias),
        rustmlx::serve::chat::json_quote(content),
        bias.join(",")
    )
}

/// The live slot table of a loaded model.
pub fn slots(h: &RouterShutdownHandle, alias: &str) -> Vec<rustmlx::serve::engine::SlotStatus> {
    h.router().get_handle(alias).unwrap().loaded().unwrap().sched.slot_snapshots()
}

/// Poll `cond` every 2 ms for up to 30 s.
pub fn wait_until(what: &str, mut cond: impl FnMut() -> bool) {
    let deadline = std::time::Instant::now() + Duration::from_secs(30);
    while !cond() {
        assert!(std::time::Instant::now() < deadline, "timed out waiting for {what}");
        std::thread::sleep(Duration::from_millis(2));
    }
}

/// A one-input embedding job and the receiver of its reply.
pub fn embed_job() -> (rustmlx::serve::embed::EmbedJob, mpsc::Receiver<rustmlx::serve::embed::EmbedReply>) {
    let (tx, rx) = mpsc::channel();
    let job = rustmlx::serve::embed::EmbedJob {
        req_id: 0,
        inputs: vec![vec![104, 105, 33]],
        opts: rustmlx::embed::EmbedOptions::default(),
        tx,
    };
    (job, rx)
}

/// A router serving `models` preloaded (distinct seeds) plus `extra_unloaded` entries.
pub fn spawn_preloaded(
    rcfg: RouterConfig,
    models: Vec<ModelEntryConfig>,
    extra_unloaded: Vec<ModelEntryConfig>,
) -> (RouterShutdownHandle, std::thread::JoinHandle<()>) {
    let pre = models
        .into_iter()
        .enumerate()
        .map(|(i, cfg)| PreloadedModel {
            cfg,
            model: build_tiny_model(0x1111_2222_3333_4444 ^ (i as u64 * 0x9E37_79B9), Device::Cpu),
            draft: None,
            tok: build_chatml_tokenizer(),
        })
        .collect::<Vec<_>>();
    let aliases: Vec<String> = pre.iter().map(|p| p.cfg.alias.clone()).collect();
    let (h, jh) = spawn_router(rcfg, pre, extra_unloaded);
    for a in aliases {
        wait_until("preloaded models attached", || h.router().get_handle(&a).unwrap().loaded().is_some());
    }
    (h, jh)
}
