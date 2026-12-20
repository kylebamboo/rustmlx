//! A stop request (the CLI's SIGINT / SIGTERM handler sets it) ends quantising and converting at
//! the next tensor with `Error::Interrupted`: the partial file is removed and an existing output
//! kept. Its own test binary: the request is process-wide.
#![allow(clippy::unwrap_used, clippy::expect_used)]

#[path = "support/tmp_path.rs"]
mod tmp_path;
use tmp_path::TmpPath;

use rustmlx::gguf::{GgmlType, Gguf, TensorInfo, Value};
use rustmlx::gguf_quantize::{QuantSource, QuantType, QuantizeOptions, quantize};
use rustmlx::gguf_write::{GgufWriter, TensorSpec, request_interrupt};
use rustmlx::hf_to_gguf::{ConvertOptions, TensorHook, convert_hf_dir};
use rustmlx::json::{self, Json};
use rustmlx::{Array, Device, Error};
use std::cell::Cell;
use std::path::{Path, PathBuf};

/// A GGUF source that requests a stop when its third tensor is read.
struct StopsMidway {
    g: Gguf,
    reads: Cell<usize>,
}

impl QuantSource for StopsMidway {
    fn metadata(&self) -> &[(String, Value)] {
        self.g.metadata()
    }
    fn tensors(&self) -> &[TensorInfo] {
        self.g.tensors()
    }
    fn tensor_bytes(&self, i: usize) -> rustmlx::Result<Vec<u8>> {
        self.reads.set(self.reads.get() + 1);
        if self.reads.get() == 3 {
            request_interrupt();
        }
        self.g.tensor_bytes(i)
    }
    fn input_files(&self) -> Vec<PathBuf> {
        self.g.input_files()
    }
}

fn listing(d: &Path) -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(d).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
    v.sort();
    v
}

/// A small dense qwen3 GGUF (F32) with `layers` layers.
fn write_model(path: &Path, layers: usize) {
    let md = vec![
        ("general.architecture".to_string(), Value::String("qwen3".into())),
        ("qwen3.block_count".into(), Value::U32(layers as u32)),
        ("qwen3.context_length".into(), Value::U32(512)),
        ("qwen3.embedding_length".into(), Value::U32(256)),
        ("qwen3.attention.head_count".into(), Value::U32(4)),
        ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
    ];
    let mut specs = vec![TensorSpec { name: "token_embd.weight".into(), ty: GgmlType::F32, dims: vec![256, 64] }];
    for l in 0..layers {
        specs.push(TensorSpec { name: format!("blk.{l}.ffn_up.weight"), ty: GgmlType::F32, dims: vec![256, 64] });
    }
    let mut f = std::fs::File::create(path).unwrap();
    let mut w = GgufWriter::new(&mut f, &md, specs.clone()).unwrap();
    for (k, s) in specs.iter().enumerate() {
        let n: usize = s.dims.iter().product();
        w.write_tensor(&(0..n).flat_map(|i| (((i * 31 + k) % 97) as f32 / 97.0 - 0.5).to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    }
    w.finish().unwrap();
}

/// A minimal Qwen3 checkpoint (1 layer) with the Qwen fixture tokenizer.
fn write_qwen3_dir(dir: &Path) {
    let (d, f, v, hd) = (64usize, 128usize, 704usize, 16usize);
    let mut t: Vec<(String, Array)> = vec![];
    let mut add = |n: &str, sh: &[usize]| {
        let k: usize = sh.iter().product();
        let x: Vec<f32> = (0..k).map(|i| ((i * 13) % 29) as f32 / 29.0 - 0.5).collect();
        t.push((n.to_string(), Array::from_slice(&x, sh, Device::Cpu).unwrap()));
    };
    add("model.embed_tokens.weight", &[v, d]);
    add("model.norm.weight", &[d]);
    let p = "model.layers.0";
    for (n, sh) in [
        ("input_layernorm.weight", vec![d]),
        ("post_attention_layernorm.weight", vec![d]),
        ("self_attn.q_proj.weight", vec![4 * hd, d]),
        ("self_attn.k_proj.weight", vec![2 * hd, d]),
        ("self_attn.v_proj.weight", vec![2 * hd, d]),
        ("self_attn.o_proj.weight", vec![d, 4 * hd]),
        ("self_attn.q_norm.weight", vec![hd]),
        ("self_attn.k_norm.weight", vec![hd]),
        ("mlp.gate_proj.weight", vec![f, d]),
        ("mlp.up_proj.weight", vec![f, d]),
        ("mlp.down_proj.weight", vec![d, f]),
    ] {
        add(&format!("{p}.{n}"), &sh);
    }
    let refs: Vec<(&str, &Array)> = t.iter().map(|(n, a)| (n.as_str(), a)).collect();
    rustmlx::safetensors::save(dir.join("model.safetensors"), &refs, &[("format", "pt")]).unwrap();
    std::fs::write(
        dir.join("config.json"),
        format!(
            r#"{{"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "hidden_size": {d}, "intermediate_size": {f}, "num_hidden_layers": 1, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": {hd}, "vocab_size": {v}, "rms_norm_eps": 1e-6, "rope_theta": 10000.0, "tie_word_embeddings": true}}"#
        ),
    )
    .unwrap();
    let fixtures = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let mut tok = json::parse_bytes(&std::fs::read(fixtures.join("tokenizer_qwen.json")).unwrap()).unwrap();
    if let Json::Object(o) = &mut tok
        && let Some((_, Json::Array(added))) = o.iter_mut().find(|(k, _)| k == "added_tokens")
    {
        added.retain(|a| a.get("content").and_then(Json::as_str) != Some("é"));
    }
    std::fs::write(dir.join("tokenizer.json"), tok.to_json()).unwrap();
    std::fs::write(dir.join("tokenizer_config.json"), r#"{"eos_token": "<|im_end|>"}"#).unwrap();
}

#[test]
fn a_stop_request_ends_the_run_and_removes_the_partial_file() {
    let d = TmpPath::dir("rustmlx-interrupt", "run");
    let src_path = d.join("src.gguf");
    write_model(&src_path, 6);
    let out_dir = d.join("out");
    std::fs::create_dir(&out_dir).unwrap();
    let out = out_dir.join("q.gguf");
    std::fs::write(&out, b"old output").unwrap();
    let src = StopsMidway { g: Gguf::open(&src_path, Device::Cpu).unwrap(), reads: Cell::new(0) };
    let e = quantize(&src, &out, QuantType::Q8_0, &QuantizeOptions { threads: 1, ..Default::default() }).unwrap_err();
    assert_eq!(e, Error::Interrupted);
    assert_eq!(src.reads.get(), 3, "the run went on after the stop request");
    assert_eq!(std::fs::read(&out).unwrap(), b"old output");
    assert_eq!(listing(&out_dir), ["q.gguf"], "the partial file was left");
    // the request does not outlive the run: the next one completes
    let ok = quantize(&Gguf::open(&src_path, Device::Cpu).unwrap(), &out, QuantType::Q8_0, &QuantizeOptions { threads: 1, ..Default::default() }).unwrap();
    assert_eq!(ok.len(), 7);
    assert!(std::fs::read(&out).unwrap().starts_with(b"GGUF"));
    let quantized = std::fs::read(&out).unwrap();
    // a stop requested before the call is honoured at its first tensor (and then forgotten)
    request_interrupt();
    let plain = Gguf::open(&src_path, Device::Cpu).unwrap();
    let e = quantize(&plain, &out, QuantType::Q8_0, &QuantizeOptions { threads: 1, ..Default::default() }).unwrap_err();
    assert_eq!(e, Error::Interrupted);
    assert_eq!(std::fs::read(&out).unwrap(), quantized);
    assert_eq!(listing(&out_dir), ["q.gguf"], "the partial file was left");
    quantize(&plain, &out, QuantType::Q8_0, &QuantizeOptions { threads: 1, ..Default::default() }).unwrap();
    // a run that fails before its first tensor also forgets the request
    request_interrupt();
    assert!(quantize(&plain, &src_path, QuantType::Q8_0, &QuantizeOptions { threads: 1, ..Default::default() }).is_err());
    quantize(&plain, &out, QuantType::Q8_0, &QuantizeOptions { threads: 1, ..Default::default() }).unwrap();
    // the directory conversion (`--type f16`) stops between tensors too: the stop is requested from
    // inside the read of its first tensor (no thread timing)
    let hf = d.join("hf");
    std::fs::create_dir(&hf).unwrap();
    write_qwen3_dir(&hf);
    let mut o = ConvertOptions::new(GgmlType::F16);
    o.pre_tokenizer = Some("qwen2".into());
    let stopper = ConvertOptions { on_tensor: Some(TensorHook(std::sync::Arc::new(|i| if i == 1 { request_interrupt() }))), ..o.clone() };
    let before = std::fs::read(&out).unwrap();
    let e = convert_hf_dir(&hf, &out, &stopper).unwrap_err();
    assert_eq!(e, Error::Interrupted);
    assert_eq!(std::fs::read(&out).unwrap(), before);
    assert_eq!(listing(&out_dir), ["q.gguf"], "the partial file was left");
    // and the next conversion completes
    convert_hf_dir(&hf, &out, &o).unwrap();
}
