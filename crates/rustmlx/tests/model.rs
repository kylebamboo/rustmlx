#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Phase 4.3: Llama-family models loaded from a model directory.
//! Synthetic checkpoints (random weights, written with `safetensors::save`) check, bit for
//! bit: GPU == CPU; prefill + cached decode == one full prefill; a quantised model == the
//! same model with the dequantised weights stored dense; and the model == an independent
//! hand-written forward built from primitive ops (unfused attention).

#[path = "support/decode_plan.rs"]
mod decode_plan;

use reference::dtype::Dtype;
use reference::rng::Rng;
use rustmlx::nn::LlamaModel;
use rustmlx::{Array, Device, quantize, safetensors};
use std::path::{Path, PathBuf};

/// One test at a time: the decode plan-reuse test counts plan-cache misses, and the cache
/// (process-wide, bounded) clears itself when other tests' graphs fill it.
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());
fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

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
        r#"{{"model_type":"qwen3","hidden_size":{D},"num_hidden_layers":{L},"num_attention_heads":{H},"num_key_value_heads":{HKV},"head_dim":{HD},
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
    write_with(s, &Opts { quant, dense_dequant, cfg: config(style, quant && !dense_dequant), ..Opts::default() }, name)
}

#[derive(Default)]
struct Opts {
    quant: bool,
    dense_dequant: bool,
    cfg: String,
    /// tensor-name prefix replacing "model." (e.g. "model.language_model."); lm_head unchanged
    prefix: Option<&'static str>,
    /// (module, group, bits) quantised differently from the default (32, 4)
    special: Option<(&'static str, usize, u32)>,
    /// an f32 checkpoint instead of bf16: f32 scales and biases, so `dequantize` (rounded to f32,
    /// the identity) gives exactly the f32 weights of the quantised chains, and a dense twin with
    /// every K <= 256 (one segment) computes the same bits (docs/FP_CONTRACT.md "Quantised matmul
    /// family"); in bf16 the dequantised weights are rounded and no dense twin exists
    f32: bool,
}

fn write_with(s: &Synth, o: &Opts, name: &str) -> PathBuf {
    let d = dir(name);
    std::fs::write(d.join("config.json"), &o.cfg).unwrap();
    let mut arrays: Vec<(String, Array)> = vec![];
    for (n, v, shape) in &s.t {
        let a = Array::from_slice(v, shape, Device::Gpu).unwrap().astype(if o.f32 { Dtype::F32 } else { Dtype::BF16 });
        let n = match o.prefix {
            Some(p) => n.strip_prefix("model.").map_or(n.clone(), |r| format!("{p}{r}")),
            None => n.clone(),
        };
        let base = n.trim_end_matches(".weight").to_string();
        if o.quant && shape.len() == 2 {
            let (g, b) = match o.special {
                Some((m, g, b)) if m == base => (g, b),
                _ => (32, 4),
            };
            let (wq, sc, bi) = quantize(&a, g, b).unwrap();
            if o.dense_dequant {
                arrays.push((n.clone(), Array::dequantize(&wq, &sc, &bi, g, b)));
            } else {
                arrays.push((n.clone(), wq));
                arrays.push((format!("{base}.scales"), sc));
                arrays.push((format!("{base}.biases"), bi));
            }
        } else {
            arrays.push((n, a));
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
    let _g = serial();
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

/// Decoding across the cache's capacity growth (256 -> 512 tokens) still equals one full
/// prefill, and steady-state steps write the cache in place.
#[test]
fn cached_decode_across_capacity_growth() {
    let _g = serial();
    let s = synth(Style::Qwen3, 305);
    let d = write(&s, Style::Qwen3, true, false, "grow");
    let toks: Vec<u32> = (0..262).map(|i| (i * 7 + 3) % V as u32).collect();
    for dev in [Device::Gpu, Device::Cpu] {
        let m = LlamaModel::load(&d, dev).unwrap();
        let full = m.forward(&toks, &mut m.new_cache(), false).unwrap().to_bits().unwrap();
        let mut cache = m.new_cache();
        let mut rows = m.forward(&toks[..250], &mut cache, false).unwrap().to_bits().unwrap();
        assert_eq!(cache.capacity(), 256);
        let before = rustmlx::alloc::in_place_writes();
        for &t in &toks[250..] {
            rows.extend(m.forward(&[t], &mut cache, false).unwrap().to_bits().unwrap());
        }
        assert_eq!(cache.capacity(), 512);
        assert_eq!(rows, full, "{dev:?}");
        if dev == Device::Gpu {
            // 6 steps before the growth write in place (2 layers x K and V each)
            assert!(rustmlx::alloc::in_place_writes() - before >= 6 * 2 * L, "cache was copied instead of written in place");
        }
    }
    std::fs::remove_dir_all(&d).ok();
}

/// Decode steps reuse the fusion plan of the step before (only the KV write position, the
/// K/V views' length and the mask offset change, and planning reads none of them), with the
/// logits of a decode planned afresh every step. Across the capacity growth (256 -> 512) a
/// step may plan anew: at 256 keys the K/V view covers the whole buffer (an alias view, a
/// different role), and the growth changes the cache's structure.
#[test]
fn decode_steps_reuse_the_fusion_plan() {
    let _g = serial();
    for quant in [false, true] {
        let s = synth(Style::Qwen3, 306 + quant as u64);
        let d = write(&s, Style::Qwen3, quant, false, &format!("plan{quant}"));
        let toks: Vec<u32> = (0..262).map(|i| (i * 5 + 1) % V as u32).collect();
        // steps 0..12 decode keys 251..262: 256 keys at step 5, the growth at step 6
        decode_plan::check(&d, &toks[..250], &toks[250..], |k| k == 5 || k == 6);
        std::fs::remove_dir_all(&d).ok();
    }
}

/// Stacked projections: for one token their outputs are row-major views (the following
/// reshape / swiglu copy nothing); parts that cannot be stacked (bias dtypes differ) stay
/// separate instead of failing.
#[test]
fn projection_stacking() {
    let _g = serial();
    use rustmlx::nn::{Linear, Projections};
    let g = Device::Gpu;
    let lin = |n: usize, bias_dt: Option<Dtype>| Linear::Dense {
        w: Array::from_slice(&vec![0.5; n * 8], &[n, 8], g).unwrap().astype(Dtype::BF16),
        bias: bias_dt.map(|dt| Array::from_slice(&vec![0.25; n], &[n], g).unwrap().astype(dt)),
    };
    let x = Array::from_slice(&[1.0; 8], &[1, 1, 8], g).unwrap().astype(Dtype::BF16);
    let p = Projections::new(vec![lin(4, None), lin(6, None), lin(2, None)]).unwrap();
    assert!(matches!(p, Projections::Fused { .. }));
    let outs = p.forward(&x).unwrap();
    assert_eq!(outs.iter().map(|o| o.shape()[2]).collect::<Vec<_>>(), [4, 6, 2]);
    assert!(outs.iter().all(Array::is_row_major), "single-token slices must be views");
    let mixed = Projections::new(vec![lin(4, Some(Dtype::F32)), lin(4, Some(Dtype::BF16))]).unwrap();
    assert!(matches!(mixed, Projections::Separate(_)), "unstackable parts stay separate");
}

#[test]
fn quantised_model_equals_its_dequantised_dense_twin() {
    let _g = serial();
    for style in [Style::Qwen3, Style::Qwen2] {
        let s = synth(style, 310);
        let twin = |dense_dequant: bool, name: &str| write_with(&s, &Opts { quant: true, dense_dequant, cfg: config(style, !dense_dequant), f32: true, ..Opts::default() }, name);
        let q = twin(false, &format!("q{}", style == Style::Qwen3));
        let dd = twin(true, &format!("d{}", style == Style::Qwen3));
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
    let _g = serial();
    let s = synth(Style::Qwen3, 320);
    let d = write(&s, Style::Qwen3, false, false, "hand");
    for dev in [Device::Gpu, Device::Cpu] {
        assert_eq!(logits(&d, dev, &TOKENS), hand_forward(&s, &TOKENS, dev).to_bits().unwrap(), "{dev:?}");
    }
    std::fs::remove_dir_all(&d).ok();
}

#[test]
fn bad_inputs_are_errors() {
    let _g = serial();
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

#[test]
fn mixed_precision_quantisation_uses_per_module_overrides() {
    let _g = serial();
    let s = synth(Style::Qwen3, 340);
    let special = Some(("model.layers.0.mlp.down_proj", 64, 8));
    let with_override = config(Style::Qwen3, true).replace(
        r#""mode":"affine"}"#,
        r#""mode":"affine","model.layers.0.mlp.down_proj":{"group_size":64,"bits":8},"model.layers.1.mlp.up_proj":false}"#,
    );
    // up_proj of layer 1 marked unquantised in the config: store it dense
    let q = write_with(&s, &Opts { quant: true, cfg: with_override.clone(), special, f32: true, ..Opts::default() }, "mixq");
    let dd = write_with(&s, &Opts { quant: true, dense_dequant: true, cfg: config(Style::Qwen3, false), special, f32: true, ..Opts::default() }, "mixd");
    // replace layer 1 up_proj in the quantised checkpoint by its dense dequantised twin
    let st_q = safetensors::SafeTensors::open(q.join("model.safetensors"), Device::Gpu).unwrap();
    let st_d = safetensors::SafeTensors::open(dd.join("model.safetensors"), Device::Gpu).unwrap();
    let mut arrays: Vec<(String, Array)> = vec![];
    for n in st_q.names() {
        if n.starts_with("model.layers.1.mlp.up_proj") {
            continue;
        }
        arrays.push((n.to_string(), st_q.get(n).unwrap()));
    }
    arrays.push(("model.layers.1.mlp.up_proj.weight".into(), st_d.get("model.layers.1.mlp.up_proj.weight").unwrap()));
    drop((st_q, st_d));
    let refs: Vec<(&str, &Array)> = arrays.iter().map(|(n, a)| (n.as_str(), a)).collect();
    safetensors::save(q.join("model.safetensors"), &refs, &[]).unwrap();
    drop(arrays);
    assert_eq!(logits(&q, Device::Gpu, &TOKENS), logits(&dd, Device::Gpu, &TOKENS));
    // without the overrides the 8-bit layer does not match the default (32, 4): an error,
    // never a silent misread
    std::fs::write(q.join("config.json"), config(Style::Qwen3, true)).unwrap();
    assert!(LlamaModel::load(&q, Device::Gpu).is_err());
    std::fs::remove_dir_all(&q).ok();
    std::fs::remove_dir_all(&dd).ok();
}

#[test]
fn config_variants() {
    let _g = serial();
    let s = synth(Style::Qwen3, 350);
    let d = write(&s, Style::Qwen3, false, false, "cfg");
    let base = logits(&d, Device::Gpu, &TOKENS);
    let cfg = config(Style::Qwen3, false);
    let set = |c: String| std::fs::write(d.join("config.json"), c).unwrap();
    // transformers v5: rope_parameters
    set(cfg.replace(r#""rope_theta":1000000.0"#, r#""rope_parameters":{"rope_theta":1000000.0,"rope_type":"default"}"#));
    assert_eq!(logits(&d, Device::Gpu, &TOKENS), base);
    set(cfg.replace(r#""rope_theta":1000000.0"#, r#""rope_parameters":{"rope_theta":1000000.0,"rope_type":"llama3"}"#));
    assert!(LlamaModel::load(&d, Device::Gpu).is_err(), "llama3 RoPE without its parameters is refused");
    set(cfg.replace(r#""rope_theta":1000000.0"#, r#""rope_parameters":{"rope_theta":1000000.0,"rope_type":"longrope","factor":2}"#));
    assert!(matches!(LlamaModel::load(&d, Device::Gpu), Err(rustmlx::Error::Unsupported(_))), "an unknown RoPE type is refused");
    set(cfg.replace(r#","rope_theta":1000000.0"#, ""));
    assert!(LlamaModel::load(&d, Device::Gpu).is_err(), "missing rope_theta is an error, not a default");
    // tie_word_embeddings absent and no lm_head: tied
    set(cfg.replace(r#","tie_word_embeddings":true"#, ""));
    assert_eq!(logits(&d, Device::Gpu, &TOKENS), base);
    // config hidden_size disagreeing with the weights: an error, not a panic
    set(cfg.replace(r#""hidden_size":64"#, r#""hidden_size":32"#));
    assert!(LlamaModel::load(&d, Device::Gpu).is_err());
    std::fs::remove_dir_all(&d).ok();

    // untied, tie key absent, HF multimodal layout: "model.language_model." + top-level lm_head
    let s = synth(Style::Qwen2, 351);
    let plain = write(&s, Style::Qwen2, false, false, "cfg2");
    let cfg2 = config(Style::Qwen2, false).replace(r#","tie_word_embeddings":false"#, "");
    let hf = write_with(&s, &Opts { cfg: cfg2, prefix: Some("model.language_model."), ..Opts::default() }, "cfg3");
    assert_eq!(logits(&hf, Device::Gpu, &TOKENS), logits(&plain, Device::Gpu, &TOKENS));
    std::fs::remove_dir_all(&plain).ok();
    std::fs::remove_dir_all(&hf).ok();
}

/// Scaled RoPE (docs/FP_CONTRACT_ROPE.md) in a model: GPU == CPU; the scaling changes the
/// logits; a chunked prefill equals one call, also for dynamic NTK, whose frequencies read
/// the whole call's length (max_position_embeddings 4 < the 9 tokens, so it is active).
#[test]
fn scaled_rope_models() {
    let _g = serial();
    use rustmlx::kvcache::KvCacheConfig;
    let s = synth(Style::Qwen3, 352);
    let d = write(&s, Style::Qwen3, false, false, "scaled");
    let base = logits(&d, Device::Gpu, &TOKENS);
    let cfg = config(Style::Qwen3, false);
    let theta = r#""rope_theta":1000000.0"#;
    for rp in [
        r#""rope_scaling":{"type":"linear","factor":2.5}"#,
        r#""max_position_embeddings":4,"rope_scaling":{"type":"dynamic","factor":3.0}"#,
        r#""rope_scaling":{"rope_type":"llama3","factor":8,"low_freq_factor":1,"high_freq_factor":4,"original_max_position_embeddings":64}"#,
        r#""rope_scaling":{"rope_type":"yarn","factor":4,"original_max_position_embeddings":64}"#,
    ] {
        std::fs::write(d.join("config.json"), cfg.replace(theta, &format!("{rp},{theta}"))).unwrap();
        let gpu = logits(&d, Device::Gpu, &TOKENS);
        assert_eq!(gpu, logits(&d, Device::Cpu, &TOKENS), "{rp}: GPU != CPU");
        assert_ne!(gpu, base, "{rp}: no effect");
        let m = LlamaModel::load(&d, Device::Gpu).unwrap();
        let mut c = m.new_cache_with(KvCacheConfig { prefill_chunk: Some(2), ..Default::default() }).unwrap();
        assert_eq!(m.forward(&TOKENS, &mut c, false).unwrap().to_bits().unwrap(), gpu, "{rp}: chunked prefill");
    }
    std::fs::remove_dir_all(&d).ok();
}

#[test]
fn weight_files_follow_the_index() {
    let _g = serial();
    let s = synth(Style::Qwen3, 360);
    let d = write(&s, Style::Qwen3, false, false, "idx");
    let base = logits(&d, Device::Gpu, &TOKENS);
    // an extra file with a clashing tensor name, and an index that names only the model
    std::fs::rename(d.join("model.safetensors"), d.join("model-00001-of-00001.safetensors")).unwrap();
    let junk = Array::from_slice(&[0.0; 4], &[4], Device::Gpu).unwrap();
    safetensors::save(d.join("adapters.safetensors"), &[("model.norm.weight", &junk)], &[]).unwrap();
    let names: Vec<String> = safetensors::SafeTensors::open(d.join("model-00001-of-00001.safetensors"), Device::Gpu).unwrap().names().map(String::from).collect();
    let map: Vec<String> = names.iter().map(|n| format!(r#""{n}":"model-00001-of-00001.safetensors""#)).collect();
    std::fs::write(d.join("model.safetensors.index.json"), format!(r#"{{"metadata":{{}},"weight_map":{{{}}}}}"#, map.join(","))).unwrap();
    assert_eq!(logits(&d, Device::Gpu, &TOKENS), base);
    std::fs::write(d.join("model.safetensors.index.json"), r#"{"weight_map":{"a":"../x.safetensors"}}"#).unwrap();
    assert!(LlamaModel::load(&d, Device::Gpu).is_err(), "index may not point outside the directory");
    // a stale index naming missing shards (as published checkpoints sometimes ship) is
    // ignored; model*.safetensors is used, the adapter file is not
    std::fs::write(d.join("model.safetensors.index.json"), r#"{"weight_map":{"a":"model-00001-of-00002.safetensors","b":"model-00002-of-00002.safetensors"}}"#).unwrap();
    assert_eq!(logits(&d, Device::Gpu, &TOKENS), base);
    std::fs::remove_dir_all(&d).ok();
}

#[test]
fn failed_forwards_leave_the_cache_intact() {
    let _g = serial();
    let s = synth(Style::Qwen3, 370);
    let d = write(&s, Style::Qwen3, false, false, "cache");
    let full = logits(&d, Device::Cpu, &TOKENS);
    let (mg, mc) = (LlamaModel::load(&d, Device::Gpu).unwrap(), LlamaModel::load(&d, Device::Cpu).unwrap());
    let mut cache = mc.new_cache();
    let mut rows = mc.forward(&TOKENS[..5], &mut cache, false).unwrap().to_bits().unwrap();
    // a CPU cache given to the GPU model fails (device mismatch) ...
    assert!(mg.forward(&TOKENS[5..6], &mut cache, false).is_err());
    assert_eq!(cache.len(), 5);
    // ... and the cache still continues correctly on its own model
    rows.extend(mc.forward(&TOKENS[5..], &mut cache, false).unwrap().to_bits().unwrap());
    assert_eq!(rows, full);
    // a cache with the wrong number of layers is refused
    std::fs::write(d.join("config.json"), config(Style::Qwen3, false).replace(r#""num_hidden_layers":2"#, r#""num_hidden_layers":1"#)).unwrap();
    let one = LlamaModel::load(&d, Device::Cpu).unwrap();
    assert!(mc.forward(&TOKENS[..1], &mut one.new_cache(), false).is_err());
    std::fs::remove_dir_all(&d).ok();
}

/// Exit test A3: a seeded sampling loop (temperature, top-k, top-p) generates identical
/// tokens on GPU and CPU and on every run; temperature 0 is greedy decoding.
#[test]
fn seeded_sampling_is_identical_on_both_streams_and_across_runs() {
    let _g = serial();
    use rustmlx::random::{Key, SamplingParams};
    let s = synth(Style::Qwen3, 500);
    let d = write(&s, Style::Qwen3, true, false, "sampling");
    let g = LlamaModel::load(&d, Device::Gpu).unwrap();
    let c = LlamaModel::load(&d, Device::Cpu).unwrap();
    let prompt = &TOKENS[..4];
    let n = 24;
    let sp = |temperature, top_k, top_p| SamplingParams { temperature, top_k, top_p };
    let mut seqs = vec![];
    // the synthetic logits are peaked (top gap ~19), so high temperatures make the draws matter
    for (p, seed) in [(sp(12.0, 20, 0.9), 1u64), (sp(20.0, 0, 1.0), 2), (sp(16.0, 5, 1.0), 3), (sp(14.0, 0, 0.5), 4), (sp(16.0, 0, 1.0), 5)] {
        let key = Key::new(seed);
        let a = g.generate_sampled(prompt, n, &[], &p, key, |_| {}).unwrap();
        assert_eq!(a.len(), n);
        assert_eq!(a, c.generate_sampled(prompt, n, &[], &p, key, |_| {}).unwrap(), "GPU != CPU for {p:?}");
        assert_eq!(a, g.generate_sampled(prompt, n, &[], &p, key, |_| {}).unwrap(), "rerun differs for {p:?}");
        seqs.push(a);
    }
    for q in &seqs {
        let mut u = q.clone();
        u.sort_unstable();
        u.dedup();
        assert!(u.len() > 4, "degenerate draws {q:?}");
    }
    // the draws are random: other seeds give other sequences
    let p = sp(16.0, 0, 1.0);
    assert!((6..10u64).all(|s| g.generate_sampled(prompt, n, &[], &p, Key::new(s), |_| {}).unwrap() != seqs[4]));
    // temperature 0 == greedy, whatever the key; stop tokens end the loop
    let greedy = g.generate_greedy(prompt, n, &[], |_| {}).unwrap();
    assert_eq!(g.generate_sampled(prompt, n, &[], &SamplingParams::default(), Key::new(1), |_| {}).unwrap(), greedy);
    let stop = [seqs[0][3]];
    let first = seqs[0].iter().position(|t| *t == stop[0]).unwrap();
    assert_eq!(g.generate_sampled(prompt, n, &stop, &sp(12.0, 20, 0.9), Key::new(1), |_| {}).unwrap(), seqs[0][..=first]);
    std::fs::remove_dir_all(&d).ok();
}

/// A3 on a real checkpoint: seeded sampling gives the same tokens on GPU and CPU (about 8
/// minutes, almost all of it the single-threaded CPU stream).
/// `RUSTMLX_MODEL_DIR=<Qwen3-VL-4B-Instruct-4bit> cargo test --release -p rustmlx --test model -- --ignored`
#[test]
#[ignore]
fn real_model_seeded_sampling_streams_agree() {
    let _g = serial();
    use rustmlx::random::{Key, SamplingParams};
    let dir = PathBuf::from(std::env::var("RUSTMLX_MODEL_DIR").expect("set RUSTMLX_MODEL_DIR"));
    let tok = rustmlx::tokenizer::Tokenizer::from_file(dir.join("tokenizer.json")).unwrap();
    let prompt = tok.encode("<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n", false).unwrap();
    let p = SamplingParams { temperature: 0.8, top_k: 40, top_p: 0.95 };
    let g = LlamaModel::load(&dir, Device::Gpu).unwrap();
    let a = g.generate_sampled(&prompt, 4, &[], &p, Key::new(7), |_| {}).unwrap();
    assert_eq!(a, g.generate_sampled(&prompt, 4, &[], &p, Key::new(7), |_| {}).unwrap(), "rerun differs");
    drop(g);
    let c = LlamaModel::load(&dir, Device::Cpu).unwrap();
    assert_eq!(a, c.generate_sampled(&prompt, 4, &[], &p, Key::new(7), |_| {}).unwrap(), "GPU != CPU");
}

/// A real checkpoint: GPU == CPU logits on a short prompt and a pinned greedy answer.
/// `RUSTMLX_MODEL_DIR=<Qwen3-VL-4B-Instruct-4bit> cargo test --release -p rustmlx --test model -- --ignored`
#[test]
#[ignore]
fn real_model_streams_agree_and_answers() {
    let _g = serial();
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

/// Real models (any of `RUSTMLX_MODEL_DIR`, `RUSTMLX_GGUF`, `RUSTMLX_MOE_DIR` that are set), GPU:
/// a 40-token prefill equals a 24-token prefill, 9 cached single-token steps (matrix-vector
/// quantised matmuls), a 4-token and a 3-token chunk, row for row, bit for bit. Their contractions
/// span many 256-element segments (docs/FP_CONTRACT.md "Quantised matmul family").
/// `RUSTMLX_MODEL_DIR=<dir> cargo test --release -p rustmlx --test model real_model_cached -- --ignored`
#[test]
#[ignore]
fn real_model_cached_decode_equals_prefill() {
    let _g = serial();
    let mut ran = 0;
    for var in ["RUSTMLX_MODEL_DIR", "RUSTMLX_GGUF", "RUSTMLX_MOE_DIR"] {
        let Ok(path) = std::env::var(var) else { continue };
        let m = if path.ends_with(".gguf") {
            rustmlx::gguf::Gguf::open(&path, Device::Gpu).unwrap().load_model().unwrap()
        } else {
            LlamaModel::load(&path, Device::Gpu).unwrap()
        };
        let toks: Vec<u32> = (0..40u32).map(|i| 1000 + (i * 7919) % 20000).collect();
        let full = m.forward(&toks, &mut m.new_cache(), false).unwrap().to_bits().unwrap();
        let mut cache = m.new_cache();
        let mut rows = m.forward(&toks[..24], &mut cache, false).unwrap().to_bits().unwrap();
        for &t in &toks[24..33] {
            rows.extend(m.forward(&[t], &mut cache, false).unwrap().to_bits().unwrap());
        }
        rows.extend(m.forward(&toks[33..37], &mut cache, false).unwrap().to_bits().unwrap());
        rows.extend(m.forward(&toks[37..], &mut cache, false).unwrap().to_bits().unwrap());
        assert_eq!(rows.len(), full.len());
        let v = full.len() / toks.len();
        let bad: Vec<usize> = (0..toks.len()).filter(|&i| rows[i * v..(i + 1) * v] != full[i * v..(i + 1) * v]).collect();
        assert!(bad.is_empty(), "{var}: rows {bad:?} of cached decode differ from the prefill");
        eprintln!("{var}: 40 rows, cached decode == prefill");
        ran += 1;
    }
    assert!(ran > 0, "set RUSTMLX_MODEL_DIR, RUSTMLX_GGUF or RUSTMLX_MOE_DIR");
}
