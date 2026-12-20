//! DeepSeek-R1-Distill-Qwen (7B / 14B) and Qwen2.5-family dense models:
//! - verbatim config parsing (7B `rope_theta = 10000`, 14B `rope_theta = 1_000_000`, `rms_norm_eps`,
//!   untied `lm_head`, `q/k/v` biases, no `q/k` norms, fail-closed `hidden_act` and sliding-window
//!   refusals);
//! - synthetic DeepSeek-Qwen2 dense bf16 inference + LoRA (frozen bf16 base + f32 adapters) and
//!   existing MLX 4-bit / GGUF QLoRA paths, bit-exact GPU == CPU == rerun;
//! - order, rounding, and config mutation tests (FMA K-order, reduction order, intermediate bf16
//!   rounding, `-0` preservation, `rope_theta`, `q/k/v` biases, tied `lm_head`, and 4-bit fold
//!   mutants M1–M6 via `eval_with_fold_mutant`);
//! - opt-in real-model tests (`RUSTMLX_DEEPSEEK_R1_QWEN_7B` / `RUSTMLX_DEEPSEEK_R1_QWEN_14B`).

use super::*;

// ---- official config.json parsing & fail-closed checks --------------------------------------

const DEEPSEEK_R1_QWEN_7B_CFG: &str = r#"{
  "architectures": ["Qwen2ForCausalLM"],
  "attention_dropout": 0.0,
  "bos_token_id": 151643,
  "eos_token_id": 151643,
  "hidden_act": "silu",
  "hidden_size": 3584,
  "initializer_range": 0.02,
  "intermediate_size": 18944,
  "max_position_embeddings": 131072,
  "max_window_layers": 28,
  "model_type": "qwen2",
  "num_attention_heads": 28,
  "num_hidden_layers": 28,
  "num_key_value_heads": 4,
  "rms_norm_eps": 1e-06,
  "rope_theta": 10000,
  "sliding_window": 4096,
  "tie_word_embeddings": false,
  "torch_dtype": "bfloat16",
  "transformers_version": "4.44.0",
  "use_cache": true,
  "use_mrope": false,
  "use_sliding_window": false,
  "vocab_size": 152064
}"#;

const DEEPSEEK_R1_QWEN_14B_CFG: &str = r#"{
  "architectures": ["Qwen2ForCausalLM"],
  "attention_dropout": 0.0,
  "bos_token_id": 151643,
  "eos_token_id": 151643,
  "hidden_act": "silu",
  "hidden_size": 5120,
  "initializer_range": 0.02,
  "intermediate_size": 13824,
  "max_position_embeddings": 131072,
  "max_window_layers": 48,
  "model_type": "qwen2",
  "num_attention_heads": 40,
  "num_hidden_layers": 48,
  "num_key_value_heads": 8,
  "rms_norm_eps": 1e-05,
  "rope_theta": 1000000.0,
  "sliding_window": 131072,
  "tie_word_embeddings": false,
  "torch_dtype": "bfloat16",
  "transformers_version": "4.43.1",
  "use_cache": true,
  "use_sliding_window": false,
  "vocab_size": 152064
}"#;

const QWEN25_7B_CFG: &str = r#"{
  "architectures": ["Qwen2ForCausalLM"],
  "hidden_act": "silu",
  "hidden_size": 3584,
  "intermediate_size": 18944,
  "max_position_embeddings": 32768,
  "max_window_layers": 28,
  "model_type": "qwen2",
  "num_attention_heads": 28,
  "num_hidden_layers": 28,
  "num_key_value_heads": 4,
  "rms_norm_eps": 1e-06,
  "rope_theta": 1000000.0,
  "sliding_window": 131072,
  "tie_word_embeddings": false,
  "use_sliding_window": false,
  "vocab_size": 152064
}"#;

const QWEN25_1_5B_CFG: &str = r#"{
  "architectures": ["Qwen2ForCausalLM"],
  "hidden_act": "silu",
  "hidden_size": 1536,
  "intermediate_size": 8960,
  "max_position_embeddings": 32768,
  "max_window_layers": 28,
  "model_type": "qwen2",
  "num_attention_heads": 12,
  "num_hidden_layers": 28,
  "num_key_value_heads": 2,
  "rms_norm_eps": 1e-06,
  "rope_theta": 1000000.0,
  "sliding_window": 32768,
  "tie_word_embeddings": true,
  "use_sliding_window": false,
  "vocab_size": 151936
}"#;

#[test]
fn deepseek_and_qwen25_configs_parse_and_validate() {
    let parse = |s: &str| Config::from_json(&json::parse(s).unwrap());
    let c7 = parse(DEEPSEEK_R1_QWEN_7B_CFG).unwrap();
    assert_eq!((c7.hidden_size, c7.num_layers, c7.num_heads, c7.num_kv_heads, c7.head_dim), (3584, 28, 28, 4, 128));
    assert_eq!((c7.intermediate_size, c7.vocab_size, c7.rope_theta, c7.rms_norm_eps), (18944, 152064, 10_000.0, 1e-6));
    assert_eq!(c7.tie_word_embeddings, Some(false));
    assert!(!c7.language_model_prefix && c7.moe.is_none() && c7.hybrid.is_none());

    let c14 = parse(DEEPSEEK_R1_QWEN_14B_CFG).unwrap();
    assert_eq!((c14.hidden_size, c14.num_layers, c14.num_heads, c14.num_kv_heads, c14.head_dim), (5120, 48, 40, 8, 128));
    assert_eq!((c14.intermediate_size, c14.vocab_size, c14.rope_theta, c14.rms_norm_eps), (13824, 152064, 1_000_000.0, 1e-5));
    assert_eq!(c14.tie_word_embeddings, Some(false));
    assert!(!c14.language_model_prefix && c14.moe.is_none() && c14.hybrid.is_none());

    let q7 = parse(QWEN25_7B_CFG).unwrap();
    assert_eq!(q7.rope_theta, 1_000_000.0);
    assert_eq!(q7.head_dim, 128);
    let q15 = parse(QWEN25_1_5B_CFG).unwrap();
    assert_eq!((q15.hidden_size, q15.head_dim, q15.tie_word_embeddings), (1536, 128, Some(true)));

    // use_sliding_window: true when max_window_layers == num_hidden_layers -> no layer uses a window -> accepted
    let inactive_sw = DEEPSEEK_R1_QWEN_7B_CFG.replace("\"use_sliding_window\": false", "\"use_sliding_window\": true");
    assert!(parse(&inactive_sw).is_ok());
    // active sliding window on at least one layer -> Unsupported
    let active_sw = inactive_sw.replace("\"max_window_layers\": 28", "\"max_window_layers\": 21");
    assert!(matches!(parse(&active_sw), Err(Error::Unsupported(_))));
    // non-silu activation -> Unsupported
    let gelu = DEEPSEEK_R1_QWEN_7B_CFG.replace("\"hidden_act\": \"silu\"", "\"hidden_act\": \"gelu\"");
    assert!(matches!(parse(&gelu), Err(Error::Unsupported(_))));
}

/// Verifies the full DeepSeek-R1-Distill-Qwen-14B checkpoint lifecycle on disk:
/// verbatim 14B `config.json` semantics (`rope_theta = 1_000_000.0`, `rms_norm_eps = 1e-5`,
/// 5:1 GQA ratio `40:8 -> 10:2`, `sliding_window = 131072` with `use_sliding_window = false`,
/// untied `lm_head`, `q/k/v` biases, multi-shard `model.safetensors.index.json`) through
/// `LlamaModel::load`, GPU == CPU inference, `LoraTrainer` + PEFT round-trip, and
/// `FullTrainer` + `save_checkpoint` round-trip.
#[test]
fn deepseek_14b_indexed_checkpoint_load_lora_full_finetune_and_export() {
    use rustmlx::finetune::{FullTrainConfig, FullTrainer, save_checkpoint};

    let (d, h, hkv, hd, f, l) = (80usize, 10usize, 2usize, 8usize, 96usize, 2usize);
    let cfg_text = DEEPSEEK_R1_QWEN_14B_CFG
        .replace("\"hidden_size\": 5120", &format!("\"hidden_size\": {d}"))
        .replace("\"intermediate_size\": 13824", &format!("\"intermediate_size\": {f}"))
        .replace("\"max_window_layers\": 48", &format!("\"max_window_layers\": {l}"))
        .replace("\"num_attention_heads\": 40", &format!("\"num_attention_heads\": {h}"))
        .replace("\"num_hidden_layers\": 48", &format!("\"num_hidden_layers\": {l}"))
        .replace("\"num_key_value_heads\": 8", &format!("\"num_key_value_heads\": {hkv}"))
        .replace("\"vocab_size\": 152064", &format!("\"vocab_size\": {V}"));

    let dir = files::tmp_dir("deepseek-14b-indexed");
    std::fs::write(dir.join("config.json"), &cfg_text).unwrap();
    std::fs::write(dir.join("tokenizer.json"), b"{}").unwrap();

    let mut r = Rng::new(1414);
    let mut shard1: Vec<(String, Array)> = vec![];
    let mut shard2: Vec<(String, Array)> = vec![];
    let mut mk = |shape: &[usize], scale: f32, center: f32| -> Array {
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = (0..n).map(|_| center + r.uniform(-scale, scale)).collect();
        Array::from_slice(&vals, shape, Device::Cpu).unwrap().astype(Dtype::BF16)
    };
    shard1.push(("model.embed_tokens.weight".into(), mk(&[V, d], 1.0, 0.0)));
    for i in 0..l {
        let dst = if i == 0 { &mut shard1 } else { &mut shard2 };
        let p = format!("model.layers.{i}");
        for (n, o, kk) in [("q_proj", h * hd, d), ("k_proj", hkv * hd, d), ("v_proj", hkv * hd, d), ("o_proj", d, h * hd)] {
            dst.push((format!("{p}.self_attn.{n}.weight"), mk(&[o, kk], 1.0 / (kk as f32).sqrt(), 0.0)));
            if n != "o_proj" {
                dst.push((format!("{p}.self_attn.{n}.bias"), mk(&[o], 0.15, 0.0)));
            }
        }
        dst.push((format!("{p}.mlp.gate_proj.weight"), mk(&[f, d], 1.0 / (d as f32).sqrt(), 0.0)));
        dst.push((format!("{p}.mlp.up_proj.weight"), mk(&[f, d], 1.0 / (d as f32).sqrt(), 0.0)));
        dst.push((format!("{p}.mlp.down_proj.weight"), mk(&[d, f], 1.0 / (f as f32).sqrt(), 0.0)));
        dst.push((format!("{p}.input_layernorm.weight"), mk(&[d], 0.3, 1.0)));
        dst.push((format!("{p}.post_attention_layernorm.weight"), mk(&[d], 0.3, 1.0)));
    }
    shard2.push(("model.norm.weight".into(), mk(&[d], 0.3, 1.0)));
    shard2.push(("lm_head.weight".into(), mk(&[V, d], 1.0 / (d as f32).sqrt(), 0.0)));

    let s1_name = "model-00001-of-00002.safetensors";
    let s2_name = "model-00002-of-00002.safetensors";
    let s1_refs: Vec<(&str, &Array)> = shard1.iter().map(|(k, v)| (k.as_str(), v)).collect();
    let s2_refs: Vec<(&str, &Array)> = shard2.iter().map(|(k, v)| (k.as_str(), v)).collect();
    rustmlx::safetensors::save(dir.join(s1_name), &s1_refs, &[]).unwrap();
    rustmlx::safetensors::save(dir.join(s2_name), &s2_refs, &[]).unwrap();

    let mut entries: Vec<String> = shard1
        .iter()
        .map(|(k, _)| format!("\"{k}\": \"{s1_name}\""))
        .chain(shard2.iter().map(|(k, _)| format!("\"{k}\": \"{s2_name}\"")))
        .collect();
    entries.sort();
    std::fs::write(
        dir.join("model.safetensors.index.json"),
        format!("{{\"metadata\":{{\"total_size\":0}},\"weight_map\":{{{}}}}}", entries.join(",")),
    )
    .unwrap();

    // 1. Load from indexed shards: GPU == CPU bit-exact logits & 14B config parameters preserved
    let mut mg = LlamaModel::load(&dir, Device::Gpu).unwrap();
    let mc = LlamaModel::load(&dir, Device::Cpu).unwrap();
    assert_eq!((mg.config.rope_theta, mg.config.rms_norm_eps, mg.config.tie_word_embeddings), (1_000_000.0, 1e-5, Some(false)));
    let base_logits = logits(&mg, &TOKENS);
    assert_eq!(base_logits, logits(&mc, &TOKENS), "14B indexed load: GPU != CPU");

    // 2. LoRA train + PEFT save/load_into round-trip
    let mut lcfg = LoraConfig::for_model(&mg.config);
    lcfg.r = 4;
    lcfg.alpha = 8.0;
    lcfg.seed = 23;
    mg.adapter = Some(LoraAdapter::new(&mg, lcfg).unwrap());
    assert_eq!(logits(&mg, &TOKENS), base_logits, "14B B=0 adapter changed logits");
    let seq: Vec<u32> = (0..12).map(|i| ((i * 7 + 5) % V) as u32).collect();
    let mask = lora::completion_mask(4, seq.len());
    let mut ltr = LoraTrainer::new(&mg, 1e-2, 0.0).unwrap();
    let l0 = ltr.step(&mut mg, &seq, &mask).unwrap().loss;
    let mut l_last = l0;
    for _ in 1..6 {
        l_last = ltr.step(&mut mg, &seq, &mask).unwrap().loss;
    }
    assert!(l_last < l0, "14B LoRA loss did not drop ({l0} -> {l_last})");
    let peft_dir = files::tmp_dir("deepseek-14b-peft");
    mg.adapter.as_ref().unwrap().save(&peft_dir).unwrap();
    let lora_logits = logits(&mg, &TOKENS);
    LoraAdapter::detach_from(&mut mg).unwrap();
    assert_eq!(logits(&mg, &TOKENS), base_logits);
    LoraAdapter::load_into(&peft_dir, &mut mg).unwrap();
    assert_eq!(logits(&mg, &TOKENS), lora_logits, "14B PEFT reload changed logits");
    LoraAdapter::detach_from(&mut mg).unwrap();

    // 3. Full fine-tune + save_checkpoint export & reload parity
    let mut ftr = FullTrainer::new(&mg, FullTrainConfig { lr: 5e-3, weight_decay: 0.0, ..FullTrainConfig::default() }).unwrap();
    let f0 = ftr.step(&mut mg, &seq, &mask).unwrap().loss;
    let mut f_last = f0;
    for _ in 1..6 {
        f_last = ftr.step(&mut mg, &seq, &mask).unwrap().loss;
    }
    assert!(f_last < f0, "14B full fine-tune loss did not drop ({f0} -> {f_last})");
    let ft_logits = logits(&mg, &TOKENS);
    let out_dir_tmp = files::tmp_dir("deepseek-14b-export");
    let out_dir = out_dir_tmp.join("ckpt");
    save_checkpoint(&mg, &dir, &out_dir).unwrap();
    let reloaded_gpu = LlamaModel::load(&out_dir, Device::Gpu).unwrap();
    let reloaded_cpu = LlamaModel::load(&out_dir, Device::Cpu).unwrap();
    assert_eq!(logits(&reloaded_gpu, &TOKENS), ft_logits, "14B exported checkpoint GPU logits mismatch");
    assert_eq!(logits(&reloaded_cpu, &TOKENS), ft_logits, "14B exported checkpoint CPU logits mismatch");
}

// ---- synthetic DeepSeek-R1-Distill-Qwen (dense bf16 + MLX 4-bit + GGUF QLoRA) ---------------

pub(crate) const DS_THETA: f64 = 10_000.0;

#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) enum DsKind {
    Bf16,
    Mlx4,
    GgufQ8,
    GgufKQuant,
}

impl DsKind {
    fn dims(self) -> Dims {
        if self == DsKind::GgufKQuant { WIDE } else { SMALL }
    }
}

fn ds_config(k: DsKind, rope_theta: f64) -> Config {
    let Dims { d, h, hkv, hd, f } = k.dims();
    let q = if k == DsKind::Mlx4 { r#","quantization":{"group_size":32,"bits":4,"mode":"affine"}"# } else { "" };
    // implicit head_dim = d / h when d == h * hd; keep explicit when scaled SMALL has hd != d/h
    let hd_field = if d == h * hd { String::new() } else { format!(r#","head_dim":{hd}"#) };
    let text = format!(
        r#"{{"architectures":["Qwen2ForCausalLM"],"model_type":"qwen2","hidden_act":"silu",
        "hidden_size":{d},"num_hidden_layers":{L},"num_attention_heads":{h},"num_key_value_heads":{hkv}{hd_field},
        "intermediate_size":{f},"vocab_size":{V},"rms_norm_eps":1e-06,"rope_theta":{rope_theta},
        "max_position_embeddings":131072,"max_window_layers":{L},"sliding_window":4096,
        "use_sliding_window":false,"tie_word_embeddings":false{q}}}"#
    );
    Config::from_json(&json::parse(&text).unwrap()).unwrap()
}

fn ds_synth(k: DsKind, seed: u64) -> Vec<(String, Vec<f32>, Vec<usize>)> {
    let Dims { d, h, hkv, hd, f } = k.dims();
    let mut r = Rng::new(seed);
    let mut t = vec![];
    let mut add = |name: String, shape: Vec<usize>, scale: f32, center: f32| {
        let n = shape.iter().product();
        t.push((name, (0..n).map(|_| center + r.uniform(-scale, scale)).collect(), shape));
    };
    add("model.embed_tokens.weight".into(), vec![V, d], 1.0, 0.0);
    for i in 0..L {
        let p = format!("model.layers.{i}");
        for (n, o, kk) in [("q_proj", h * hd, d), ("k_proj", hkv * hd, d), ("v_proj", hkv * hd, d), ("o_proj", d, h * hd)] {
            add(format!("{p}.self_attn.{n}.weight"), vec![o, kk], 1.0 / (kk as f32).sqrt(), 0.0);
            if n != "o_proj" {
                add(format!("{p}.self_attn.{n}.bias"), vec![o], 0.15, 0.0);
            }
        }
        add(format!("{p}.mlp.gate_proj.weight"), vec![f, d], 1.0 / (d as f32).sqrt(), 0.0);
        add(format!("{p}.mlp.up_proj.weight"), vec![f, d], 1.0 / (d as f32).sqrt(), 0.0);
        add(format!("{p}.mlp.down_proj.weight"), vec![d, f], 1.0 / (f as f32).sqrt(), 0.0);
        add(format!("{p}.input_layernorm.weight"), vec![d], 0.3, 1.0);
        add(format!("{p}.post_attention_layernorm.weight"), vec![d], 0.3, 1.0);
    }
    add("model.norm.weight".into(), vec![d], 0.3, 1.0);
    add("lm_head.weight".into(), vec![V, d], 1.0 / (d as f32).sqrt(), 0.0);
    t
}

pub(crate) fn ds_build(k: DsKind, dev: Device) -> LlamaModel {
    let t = ds_synth(k, 700 + k as u64);
    let mut arrays = HashMap::new();
    let mut gguf = HashMap::new();
    let mut r = Rng::new(91);
    for (n, v, shape) in &t {
        let a = Array::from_slice(v, shape, dev).unwrap();
        let base = n.trim_end_matches(".weight").to_string();
        match k {
            DsKind::Bf16 => {
                arrays.insert(n.clone(), a.astype(Dtype::BF16));
            }
            DsKind::Mlx4 if shape.len() == 2 => {
                let (wq, sc, bi) = quantize(&a.astype(Dtype::BF16), 32, 4).unwrap();
                arrays.insert(n.clone(), wq);
                arrays.insert(format!("{base}.scales"), sc);
                arrays.insert(format!("{base}.biases"), bi);
            }
            DsKind::Mlx4 => {
                arrays.insert(n.clone(), a.astype(Dtype::BF16));
            }
            DsKind::GgufQ8 | DsKind::GgufKQuant if shape.len() == 2 => {
                let fmt = if k == DsKind::GgufQ8 {
                    GgufFormat::Q8_0
                } else if ["embed_tokens", "lm_head", "v_proj", "down_proj"].iter().any(|p| n.contains(p)) {
                    GgufFormat::Q6K
                } else if n.contains("o_proj") {
                    GgufFormat::Q8_0
                } else {
                    GgufFormat::Q4K
                };
                let raw = match fmt {
                    GgufFormat::Q8_0 => q8_0_blocks(&mut r, shape[0], shape[1]),
                    GgufFormat::Q4K => q4_k_blocks(&mut r, shape[0], shape[1]),
                    GgufFormat::Q6K => q6_k_blocks(&mut r, shape[0], shape[1]),
                    other => unreachable!("{other:?}"),
                };
                gguf.insert(n.clone(), GgufWeight::from_blocks(&raw, fmt, shape, dev).unwrap());
            }
            DsKind::GgufQ8 | DsKind::GgufKQuant => {
                arrays.insert(n.clone(), a);
            }
        }
    }
    LlamaModel::from_weights(ds_config(k, DS_THETA), &Weights::from_parts(arrays, gguf), dev).unwrap()
}

struct DsRun {
    losses: Vec<u32>,
    norms: Vec<u32>,
    params: Vec<Vec<u32>>,
}

fn ds_fine_tune(k: DsKind, dev: Device, steps: usize) -> (LlamaModel, DsRun) {
    let mut m = ds_build(k, dev);
    let before: Vec<Vec<u32>> = lora::base_arrays(&m).iter().map(bits).collect();
    m.adapter = Some(LoraAdapter::new(&m, LoraConfig { seed: 19, ..LoraConfig::default() }.with_mlp()).unwrap());
    let seq = |start: u32, len: usize| -> Vec<u32> { (0..len).scan(start, |x, _| Some(std::mem::replace(x, (5 * *x + 3) % V as u32))).collect() };
    let data = [(seq(11, 13), 4), (seq(29, 9), 3)];
    let mut tr = LoraTrainer::new(&m, 1e-2, 0.0).unwrap();
    let (mut losses, mut norms) = (vec![], vec![]);
    for s in 0..steps {
        let (toks, p) = &data[s % 2];
        let st = tr.step(&mut m, toks, &lora::completion_mask(*p, toks.len())).unwrap();
        losses.push(st.loss.to_bits());
        norms.push(st.grad_norm.to_bits());
    }
    let after: Vec<Vec<u32>> = lora::base_arrays(&m).iter().map(bits).collect();
    assert_eq!(before, after, "{k:?} {dev:?}: frozen base weight changed");
    let params = m.adapter.as_ref().unwrap().params().iter().map(bits).collect();
    (m, DsRun { losses, norms, params })
}

#[test]
fn deepseek_qwen_dense_bf16_inference_and_lora_training_bit_exact() {
    // Inference: GPU == CPU, cached decode == full prefill, B = 0 identity
    let mut base_devs = vec![];
    for dev in [Device::Gpu, Device::Cpu] {
        let mut m = ds_build(DsKind::Bf16, dev);
        let full = logits(&m, &TOKENS);
        // cached decode (prefill 5 + decode one token at a time) == full prefill
        let mut cache = m.new_cache();
        let mut rows = bits(&m.forward(&TOKENS[..5], &mut cache, false).unwrap());
        for &tok in &TOKENS[5..] {
            rows.extend(bits(&m.forward(&[tok], &mut cache, false).unwrap()));
        }
        assert_eq!(rows, full, "{dev:?}: cached decode != prefill");
        m.adapter = Some(LoraAdapter::new(&m, all_modules()).unwrap());
        assert_eq!(logits(&m, &TOKENS), full, "{dev:?}: B = 0 adapter changed logits");
        base_devs.push(full);
    }
    assert_eq!(base_devs[0], base_devs[1], "DeepSeek-Qwen2 bf16 inference: GPU != CPU");

    // Training: 12 AdamW steps, frozen bf16 base + f32 adapters, GPU == CPU == rerun + PEFT round-trip
    let steps = 12;
    let (mg, rg) = ds_fine_tune(DsKind::Bf16, Device::Gpu, steps);
    let loss = |r: &DsRun, i: usize| f32::from_bits(r.losses[i]);
    assert!(loss(&rg, steps - 2) < 0.7 * loss(&rg, 0) && loss(&rg, steps - 1) < 0.7 * loss(&rg, 1), "loss did not drop");
    assert!(rg.norms.iter().all(|&b| f32::from_bits(b).is_finite() && f32::from_bits(b) > 0.0));
    let (_, rg2) = ds_fine_tune(DsKind::Bf16, Device::Gpu, steps);
    assert_eq!((&rg.losses, &rg.norms, &rg.params), (&rg2.losses, &rg2.norms, &rg2.params), "two GPU runs differ");
    let (_, rc) = ds_fine_tune(DsKind::Bf16, Device::Cpu, steps);
    assert_eq!((&rg.losses, &rg.norms, &rg.params), (&rc.losses, &rc.norms, &rc.params), "GPU != CPU");

    // PEFT save/load round-trip preserves exact logits
    let dir = files::tmp_dir("deepseek-qwen-bf16");
    mg.adapter.as_ref().unwrap().save(&dir).unwrap();
    let mut reloaded = ds_build(DsKind::Bf16, Device::Gpu);
    reloaded.adapter = Some(LoraAdapter::load(&dir, &reloaded).unwrap());
    assert_eq!(logits(&reloaded, &TOKENS), logits(&mg, &TOKENS), "PEFT reload changed logits");
}

#[test]
fn deepseek_qwen_qlora_mlx4_and_gguf_bit_exact() {
    let gpu_steps = 8;
    let parity_steps = 4;
    for k in [DsKind::Mlx4, DsKind::GgufQ8, DsKind::GgufKQuant] {
        // B = 0 identity + GPU == CPU logits
        let mut base = vec![];
        for dev in [Device::Gpu, Device::Cpu] {
            let mut m = ds_build(k, dev);
            let b = logits(&m, &TOKENS);
            m.adapter = Some(LoraAdapter::new(&m, all_modules()).unwrap());
            assert_eq!(logits(&m, &TOKENS), b, "{k:?} {dev:?}: B = 0 changed logits");
            base.push(b);
        }
        assert_eq!(base[0], base[1], "{k:?}: GPU != CPU logits");
        // QLoRA training: 8 steps on GPU for convergence, 4 steps GPU rerun & CPU bit-exact parity
        let (_, rg) = ds_fine_tune(k, Device::Gpu, gpu_steps);
        let (_, rg2) = ds_fine_tune(k, Device::Gpu, parity_steps);
        let (_, rc) = ds_fine_tune(k, Device::Cpu, parity_steps);
        assert_eq!((&rg.losses[..parity_steps], &rg.norms[..parity_steps]), (&rg2.losses[..], &rg2.norms[..]), "{k:?}: GPU rerun differs");
        assert_eq!((&rg2.losses, &rg2.norms, &rg2.params), (&rc.losses, &rc.norms, &rc.params), "{k:?}: GPU != CPU");
        let l0 = f32::from_bits(rg.losses[0]);
        let ln = f32::from_bits(rg.losses[gpu_steps - 2]);
        assert!(ln < 0.85 * l0, "{k:?}: loss did not fall ({l0} -> {ln})");
    }
}

mod mutants_and_real;
