#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Phase 4.3: Llama-family models loaded from a model directory.
//! Synthetic checkpoints (random weights, written with `safetensors::save`) check, bit for
//! bit: GPU == CPU; prefill + cached decode == one full prefill; a quantised model == the
//! same model with the dequantised weights stored dense; and the model == an independent
//! hand-written forward built from primitive ops (unfused attention).

use reference::dtype::Dtype;
use reference::rng::Rng;
use rustmlx::nn::LlamaModel;
use rustmlx::{Array, Device, quantize, safetensors};
use std::path::{Path, PathBuf};

const D: usize = 64;
const H: usize = 4;
const HKV: usize = 2;
const HD: usize = 32; // != D / H: head_dim is independent of hidden_size
const F: usize = 128;
const V: usize = 96;
const L: usize = 2;
const THETA: f64 = 1_000_000.0;
const EPS: f32 = 1e-6;

#[derive(Copy, Clone, PartialEq)]
enum Style {
    /// q/k RMSNorm, tied embeddings
    Qwen3,
    /// q/k/v biases, separate lm_head
    Qwen2,
}

struct Synth {
    t: Vec<(String, Vec<f32>, Vec<usize>)>,
}

fn synth(style: Style, seed: u64) -> Synth {
    let mut r = Rng::new(seed);
    let mut t = vec![];
    let mut add = |name: String, shape: Vec<usize>, scale: f32, center: f32| {
        let n = shape.iter().product();
        t.push((name, (0..n).map(|_| center + r.uniform(-scale, scale)).collect(), shape));
    };
    add("model.embed_tokens.weight".into(), vec![V, D], 1.0, 0.0);
    for i in 0..L {
        let p = format!("model.layers.{i}");
        for (n, o, k) in [("q_proj", H * HD, D), ("k_proj", HKV * HD, D), ("v_proj", HKV * HD, D), ("o_proj", D, H * HD)] {
            add(format!("{p}.self_attn.{n}.weight"), vec![o, k], 1.0 / (k as f32).sqrt(), 0.0);
            if style == Style::Qwen2 && n != "o_proj" {
                add(format!("{p}.self_attn.{n}.bias"), vec![o], 0.1, 0.0);
            }
        }
        if style == Style::Qwen3 {
            add(format!("{p}.self_attn.q_norm.weight"), vec![HD], 0.3, 1.0);
            add(format!("{p}.self_attn.k_norm.weight"), vec![HD], 0.3, 1.0);
        }
        add(format!("{p}.mlp.gate_proj.weight"), vec![F, D], 1.0 / (D as f32).sqrt(), 0.0);
        add(format!("{p}.mlp.up_proj.weight"), vec![F, D], 1.0 / (D as f32).sqrt(), 0.0);
        add(format!("{p}.mlp.down_proj.weight"), vec![D, F], 1.0 / (F as f32).sqrt(), 0.0);
        add(format!("{p}.input_layernorm.weight"), vec![D], 0.3, 1.0);
        add(format!("{p}.post_attention_layernorm.weight"), vec![D], 0.3, 1.0);
    }
    add("model.norm.weight".into(), vec![D], 0.3, 1.0);
    if style == Style::Qwen2 {
        add("lm_head.weight".into(), vec![V, D], 1.0 / (D as f32).sqrt(), 0.0);
    }
    Synth { t }
}

fn config(style: Style, quant: bool) -> String {
    let q = if quant { r#","quantization":{"group_size":32,"bits":4,"mode":"affine"}"# } else { "" };
    format!(
        r#"{{"hidden_size":{D},"num_hidden_layers":{L},"num_attention_heads":{H},"num_key_value_heads":{HKV},"head_dim":{HD},
        "intermediate_size":{F},"vocab_size":{V},"rms_norm_eps":1e-06,"rope_theta":1000000.0,"tie_word_embeddings":{}{q}}}"#,
        style == Style::Qwen3
    )
}

fn dir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("rustmlx-model-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Write the checkpoint: dense bf16, or 4-bit (matrices) with `dense_dequant` storing the
/// dequantised matrices densely instead.
fn write(s: &Synth, style: Style, quant: bool, dense_dequant: bool, name: &str) -> PathBuf {
    let d = dir(name);
    std::fs::write(d.join("config.json"), config(style, quant && !dense_dequant)).unwrap();
    let mut arrays: Vec<(String, Array)> = vec![];
    for (n, v, shape) in &s.t {
        let a = Array::from_slice(v, shape, Device::Gpu).unwrap().astype(Dtype::BF16);
        if quant && shape.len() == 2 {
            let (wq, sc, bi) = quantize(&a, 32, 4).unwrap();
            let base = n.trim_end_matches(".weight");
            if dense_dequant {
                arrays.push((n.clone(), Array::dequantize(&wq, &sc, &bi, 32, 4)));
            } else {
                arrays.push((n.clone(), wq));
                arrays.push((format!("{base}.scales"), sc));
                arrays.push((format!("{base}.biases"), bi));
            }
        } else {
            arrays.push((n.clone(), a));
        }
    }
    let refs: Vec<(&str, &Array)> = arrays.iter().map(|(n, a)| (n.as_str(), a)).collect();
    safetensors::save(d.join("model.safetensors"), &refs, &[("format", "mlx")]).unwrap();
    d
}

fn logits(dir: &Path, dev: Device, tokens: &[u32]) -> Vec<u32> {
    let m = LlamaModel::load(dir, dev).unwrap();
    let mut cache = m.new_cache();
    m.forward(tokens, &mut cache, false).unwrap().to_bits().unwrap()
}

const TOKENS: [u32; 9] = [3, 17, 95, 0, 42, 42, 7, 60, 1];

#[test]
fn streams_agree_and_cached_decode_equals_prefill() {
    for (style, quant) in [(Style::Qwen3, false), (Style::Qwen3, true), (Style::Qwen2, false), (Style::Qwen2, true)] {
        let s = synth(style, 300 + quant as u64);
        let d = write(&s, style, quant, false, &format!("a{}{}", style == Style::Qwen3, quant));
        let g = logits(&d, Device::Gpu, &TOKENS);
        assert_eq!(g.len(), TOKENS.len() * V);
        assert!(g.iter().all(|&b| Dtype::BF16.load(b).is_finite()));
        assert_eq!(g, logits(&d, Device::Cpu, &TOKENS), "GPU != CPU");
        // prefill 4, then decode the rest one token at a time, then a 2-token chunk
        for dev in [Device::Gpu, Device::Cpu] {
            let m = LlamaModel::load(&d, dev).unwrap();
            let mut cache = m.new_cache();
            let mut rows = m.forward(&TOKENS[..4], &mut cache, false).unwrap().to_bits().unwrap();
            for &t in &TOKENS[4..7] {
                rows.extend(m.forward(&[t], &mut cache, false).unwrap().to_bits().unwrap());
            }
            rows.extend(m.forward(&TOKENS[7..], &mut cache, false).unwrap().to_bits().unwrap());
            assert_eq!(cache.len(), TOKENS.len());
            assert_eq!(rows, g, "cached decode != prefill ({dev:?})");
            // last_only == last row
            let mut c2 = m.new_cache();
            assert_eq!(m.forward(&TOKENS, &mut c2, true).unwrap().to_bits().unwrap(), g[(TOKENS.len() - 1) * V..]);
        }
        std::fs::remove_dir_all(&d).ok();
    }
}

#[test]
fn quantised_model_equals_its_dequantised_dense_twin() {
    for style in [Style::Qwen3, Style::Qwen2] {
        let s = synth(style, 310);
        let q = write(&s, style, true, false, &format!("q{}", style == Style::Qwen3));
        let dd = write(&s, style, true, true, &format!("d{}", style == Style::Qwen3));
        assert_eq!(logits(&q, Device::Gpu, &TOKENS), logits(&dd, Device::Gpu, &TOKENS));
        std::fs::remove_dir_all(&q).ok();
        std::fs::remove_dir_all(&dd).ok();
    }
}

/// Independent forward (Qwen3 style, dense), written from the architecture description
/// with primitive ops and unfused attention.
fn hand_forward(s: &Synth, tokens: &[u32], dev: Device) -> Array {
    let w = |n: &str| {
        let (_, v, shape) = s.t.iter().find(|(m, _, _)| m == n).unwrap();
        Array::from_slice(v, shape, dev).unwrap().astype(Dtype::BF16)
    };
    let t = tokens.len();
    let emb = w("model.embed_tokens.weight");
    let mut x = emb.take_rows(&Array::from_indices(tokens, &[t], dev).unwrap()); // [T, D]
    let (cos, sin) = rustmlx::rope_tables(0, t, HD, THETA, 1.0, dev).unwrap();
    let mask: Vec<f32> = (0..t * t).map(|i| if i % t > i / t { f32::NEG_INFINITY } else { 0.0 }).collect();
    let mask = Array::from_slice(&mask, &[t, t], dev).unwrap().astype(Dtype::BF16);
    let scale = Array::scalar(1.0 / (HD as f32).sqrt(), dev).unwrap().astype(Dtype::BF16);
    let one = Array::scalar(1.0, dev).unwrap();
    let neg = Array::scalar(-1.0, dev).unwrap();
    for i in 0..L {
        let p = |n: &str| w(&format!("model.layers.{i}.{n}"));
        let h = x.rms_norm(&p("input_layernorm.weight"), EPS);
        let proj = |n: &str, heads: usize| h.matmul(&p(&format!("self_attn.{n}.weight")).t()).reshape(&[t, heads, HD]);
        let q = proj("q_proj", H).rms_norm(&p("self_attn.q_norm.weight"), EPS).transpose(&[1, 0, 2]).rope(&cos, &sin, false); // [H, T, HD]
        let k = proj("k_proj", HKV).rms_norm(&p("self_attn.k_norm.weight"), EPS).transpose(&[1, 0, 2]).rope(&cos, &sin, false);
        let v = proj("v_proj", HKV).transpose(&[1, 0, 2]);
        let mut heads = vec![];
        for hh in 0..H {
            let g = hh / (H / HKV);
            let (qh, kh, vh) = (q.slice(0, hh, hh + 1), k.slice(0, g, g + 1), v.slice(0, g, g + 1));
            let att = (&(&qh.matmul(&kh.transpose(&[0, 2, 1])) * &scale) + &mask).softmax(-1);
            heads.push(att.matmul(&vh)); // [1, T, HD]
        }
        let refs: Vec<&Array> = heads.iter().collect();
        let o = Array::concatenate(&refs, 0).transpose(&[1, 0, 2]).reshape(&[t, H * HD]);
        x = &x + &o.matmul(&p("self_attn.o_proj.weight").t());
        let h = x.rms_norm(&p("post_attention_layernorm.weight"), EPS);
        let g = h.matmul(&p("mlp.gate_proj.weight").t()).astype(Dtype::F32);
        let u = h.matmul(&p("mlp.up_proj.weight").t()).astype(Dtype::F32);
        let act = (&(&g / &(&one + &(&g * &neg).exp())) * &u).astype(Dtype::BF16);
        x = &x + &act.matmul(&p("mlp.down_proj.weight").t());
    }
    x.rms_norm(&w("model.norm.weight"), EPS).matmul(&emb.t())
}

#[test]
fn model_equals_hand_written_forward() {
    let s = synth(Style::Qwen3, 320);
    let d = write(&s, Style::Qwen3, false, false, "hand");
    for dev in [Device::Gpu, Device::Cpu] {
        assert_eq!(logits(&d, dev, &TOKENS), hand_forward(&s, &TOKENS, dev).to_bits().unwrap(), "{dev:?}");
    }
    std::fs::remove_dir_all(&d).ok();
}

#[test]
fn bad_inputs_are_errors() {
    let s = synth(Style::Qwen3, 330);
    let d = write(&s, Style::Qwen3, false, false, "bad");
    let m = LlamaModel::load(&d, Device::Gpu).unwrap();
    let mut c = m.new_cache();
    assert!(m.forward(&[V as u32], &mut c, false).is_err(), "token id out of range");
    assert!(m.forward(&[], &mut c, false).is_err());
    assert!(c.is_empty(), "failed forwards leave the cache untouched");
    std::fs::write(d.join("config.json"), config(Style::Qwen3, false).replace("\"vocab_size\":96", "\"vocab_size\":97")).unwrap();
    assert!(LlamaModel::load(&d, Device::Gpu).is_err(), "vocab mismatch");
    std::fs::write(d.join("config.json"), config(Style::Qwen3, false).replace("\"rope_theta\"", "\"rope_scaling\":{\"rope_type\":\"yarn\"},\"rope_theta\"")).unwrap();
    assert!(LlamaModel::load(&d, Device::Gpu).is_err(), "unsupported rope scaling");
    std::fs::remove_dir_all(&d).ok();
}

/// A real checkpoint: GPU == CPU logits on a short prompt and a pinned greedy answer.
/// `RUSTMLX_MODEL_DIR=<Qwen3-VL-4B-Instruct-4bit> cargo test --release -p rustmlx --test model -- --ignored`
#[test]
#[ignore]
fn real_model_streams_agree_and_answers() {
    let dir = PathBuf::from(std::env::var("RUSTMLX_MODEL_DIR").expect("set RUSTMLX_MODEL_DIR"));
    let tok = rustmlx::tokenizer::Tokenizer::from_file(dir.join("tokenizer.json")).unwrap();
    let short = tok.encode("<|im_start|>user\nHi<|im_end|>", false).unwrap();
    let g = LlamaModel::load(&dir, Device::Gpu).unwrap();
    let c = LlamaModel::load(&dir, Device::Cpu).unwrap();
    let lg = g.forward(&short, &mut g.new_cache(), true).unwrap().to_bits().unwrap();
    let lc = c.forward(&short, &mut c.new_cache(), true).unwrap().to_bits().unwrap();
    assert_eq!(lg, lc, "GPU and CPU logits differ");
    let prompt = tok.encode("<|im_start|>user\nWhat is the capital of France? Answer in one sentence.<|im_end|>\n<|im_start|>assistant\n", false).unwrap();
    let stop = [tok.token_to_id("<|im_end|>").unwrap()];
    let out = g.generate_greedy(&prompt, 20, &stop, |_| {}).unwrap();
    assert_eq!(tok.decode(&out, true).unwrap(), "The capital of France is Paris.");
}
