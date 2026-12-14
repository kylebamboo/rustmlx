use super::*;

// ---- save / load ----------------------------------------------------------------------------

type Tensors = Vec<(String, Array)>;

pub(crate) fn tmp_dir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("rustmlx-lora-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn save_load_round_trip_is_bit_identical() {
    for (k, cfg) in [
        (Kind::Mlx4, all_modules()),
        (Kind::GgufQ8, LoraConfig { use_rslora: true, r: 16, alpha: 8.0, ..LoraConfig::default() }),
        (Kind::DenseBf16, LoraConfig { target_modules: Targets::AllLinear, rank_pattern: vec![("^model.layers.1.mlp.down_proj".into(), 3)], ..LoraConfig::default() }),
        // Unsloth-style: some layers only; a full path bypasses the layer filter (PEFT)
        (Kind::Qwen2Bf16, LoraConfig { layers_to_transform: Some(vec![1]), target_modules: Targets::Modules(vec!["q_proj".into(), "v_proj".into(), "model.layers.0.mlp.down_proj".into()]), ..LoraConfig::default() }),
    ] {
        for dev in [Device::Gpu, Device::Cpu] {
            let mut m = build(k, dev);
            m.adapter = Some(LoraAdapter::new(&m, cfg.clone()).unwrap());
            randomise_b(&mut m, 8, 0.05);
            let want = logits(&m, &TOKENS);
            let dir = tmp_dir(&format!("rt-{k:?}-{dev:?}"));
            m.adapter.as_ref().unwrap().save(&dir).unwrap();
            let mut m2 = build(k, dev);
            m2.adapter = Some(LoraAdapter::load(&dir, &m2).unwrap());
            assert_eq!(logits(&m2, &TOKENS), want, "{k:?} {dev:?}: round trip changed the logits");
            let (a, b) = (m.adapter.as_ref().unwrap(), m2.adapter.as_ref().unwrap());
            assert_eq!(a.params().iter().map(bits).collect::<Vec<_>>(), b.params().iter().map(bits).collect::<Vec<_>>());
            assert_eq!(LoraConfig { seed: 0, ..a.config.clone() }, b.config);
            // PEFT layout: names, shapes, config fields
            let st = safetensors::SafeTensors::open(dir.join("adapter_model.safetensors"), Device::Cpu).unwrap();
            assert_eq!(st.metadata(), &[("format".to_string(), "pt".to_string())]);
            for name in st.names() {
                assert!(name.starts_with("base_model.model.model.layers.") && (name.ends_with(".lora_A.weight") || name.ends_with(".lora_B.weight")), "{name}");
            }
            let j = json::parse_bytes(&std::fs::read(dir.join("adapter_config.json")).unwrap()).unwrap();
            assert_eq!(j.get("peft_type").and_then(|v| v.as_str()), Some("LORA"));
            assert_eq!(j.get("task_type").and_then(|v| v.as_str()), Some("CAUSAL_LM"));
            assert_eq!(j.get("bias").and_then(|v| v.as_str()), Some("none"));
            assert_eq!(j.get("r").and_then(|v| v.as_u64()), Some(cfg.r as u64));
            assert_eq!(j.get("lora_alpha").and_then(|v| v.as_f64()), Some(cfg.alpha));
            assert_eq!(j.get("use_rslora").and_then(|v| v.as_bool()), Some(cfg.use_rslora));
        }
    }
    // the layer-0 q_proj of the first config has the PEFT names and shapes [r, in], [out, r]
    let m = build(Kind::DenseBf16, Device::Cpu);
    let mut m = m;
    m.adapter = Some(LoraAdapter::new(&m, LoraConfig::default()).unwrap());
    let dir = tmp_dir("names");
    m.adapter.as_ref().unwrap().save(&dir).unwrap();
    let st = safetensors::SafeTensors::open(dir.join("adapter_model.safetensors"), Device::Cpu).unwrap();
    let info = |n: &str| st.info(n).unwrap_or_else(|| panic!("missing {n}")).clone();
    let a = info("base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight");
    let b = info("base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight");
    assert_eq!((a.dtype.as_str(), a.shape, b.shape), ("F32", vec![8, 64], vec![128, 8]));
    assert_eq!(st.names().count(), L * 4 * 2);
}

/// Adapters stored in bf16 (as PEFT often saves them) load widened exactly.
#[test]
fn bf16_adapter_files_load() {
    let dev = Device::Gpu;
    let mut m = build(Kind::Mlx4, dev);
    m.adapter = Some(LoraAdapter::new(&m, LoraConfig::default()).unwrap());
    randomise_b(&mut m, 12, 0.05);
    // round A and B to bf16 in the model and in a bf16 file
    let rounded: Vec<Array> = m.adapter.as_ref().unwrap().params().iter().map(|p| p.astype(Dtype::BF16).astype(Dtype::F32)).collect();
    m.adapter.as_mut().unwrap().set_params(rounded).unwrap();
    let dir = tmp_dir("bf16");
    m.adapter.as_ref().unwrap().save(&dir).unwrap();
    let st = safetensors::SafeTensors::open(dir.join("adapter_model.safetensors"), dev).unwrap();
    let names: Vec<String> = st.names().map(str::to_string).collect();
    let arrays: Vec<Array> = names.iter().map(|n| st.get(n).unwrap().astype(Dtype::BF16)).collect();
    let refs: Vec<(&str, &Array)> = names.iter().map(String::as_str).zip(&arrays).collect();
    safetensors::save(dir.join("adapter_model.safetensors"), &refs, &[("format", "pt")]).unwrap();
    let mut m2 = build(Kind::Mlx4, dev);
    m2.adapter = Some(LoraAdapter::load(&dir, &m2).unwrap());
    assert_eq!(logits(&m2, &TOKENS), logits(&m, &TOKENS));
}

#[test]
fn malformed_adapters_are_rejected() {
    let dev = Device::Cpu;
    let mut m = build(Kind::DenseBf16, dev);
    m.adapter = Some(LoraAdapter::new(&m, LoraConfig::default()).unwrap());
    let good = tmp_dir("good");
    m.adapter.as_ref().unwrap().save(&good).unwrap();
    let cfg = std::fs::read_to_string(good.join("adapter_config.json")).unwrap();
    let st = safetensors::SafeTensors::open(good.join("adapter_model.safetensors"), dev).unwrap();
    let tensors: Vec<(String, Array)> = st.names().map(|n| (n.to_string(), st.get(n).unwrap())).collect();
    m.adapter = None;
    let try_load = |name: &str, cfg: &str, tensors: &[(String, Array)]| -> Error {
        let d = tmp_dir(name);
        std::fs::write(d.join("adapter_config.json"), cfg).unwrap();
        let refs: Vec<(&str, &Array)> = tensors.iter().map(|(n, a)| (n.as_str(), a)).collect();
        safetensors::save(d.join("adapter_model.safetensors"), &refs, &[]).unwrap();
        match LoraAdapter::load(&d, &m) {
            Err(e) => e,
            Ok(_) => panic!("{name}: malformed adapter accepted"),
        }
    };
    let field = |k: &str, v: &str| -> String {
        let j = json::parse(&cfg).unwrap();
        let mut o = j.as_object().unwrap().to_vec();
        o.retain(|(kk, _)| kk != k);
        o.push((k.to_string(), json::parse(v).unwrap()));
        json::Json::Object(o).to_json()
    };
    let unsupported = [
        ("peft_type", r#""LOHA""#),
        ("peft_type", r#""PREFIX_TUNING""#),
        ("use_qalora", "true"),
        ("fan_in_fan_out", "true"),
        ("bias", r#""all""#),
        ("modules_to_save", r#"["lm_head"]"#),
        ("target_modules", r#"["embed_tokens"]"#),
        ("target_modules", r#"["q_proj", "lm_head"]"#),
        ("target_modules", r#"".*(q|v)_proj""#),
        ("layers_pattern", r#""h""#),
        ("rank_pattern", r#"{"q_proj|k_proj": 4}"#),
        ("some_new_feature", "true"),
        // review fix: inits that need a modified base model (PiSSA/OLoRA/CorDA/LoftQ)
        ("init_lora_weights", r#""pissa""#),
        ("init_lora_weights", r#""pissa_niter_4""#),
        ("init_lora_weights", r#""olora""#),
        ("init_lora_weights", r#""corda""#),
        ("init_lora_weights", r#""loftq""#),
    ];
    for (k, v) in unsupported {
        let e = try_load(&format!("u-{k}"), &field(k, v), &tensors);
        assert!(matches!(e, Error::Unsupported(_)), "{k} = {v}: {e:?}");
    }
    let format_or_arg = [("use_dora", "true"), ("use_dora", r#""yes""#), ("layers_to_transform", "[0]"), ("layers_to_transform", "1"), ("layers_to_transform", "[5]"), ("target_modules", r#"["foo_proj"]"#), ("r", "16"), ("r", "0"), ("lora_alpha", "-2"), ("lora_alpha", r#""x""#), ("target_modules", r#"["q_proj"]"#)];
    for (k, v) in format_or_arg {
        let e = try_load(&format!("f-{k}-{v}"), &field(k, v), &tensors);
        assert!(matches!(e, Error::Format(_) | Error::InvalidArgument(_)), "{k} = {v}: {e:?}");
    }
    let edit = |f: &dyn Fn(&mut Tensors)| {
        let mut t = tensors.clone();
        f(&mut t);
        t
    };
    let z = |shape: &[usize]| Array::scalar(0.0, dev).unwrap().broadcast_to(shape).contiguous();
    let bad_tensors: Vec<(&str, Vec<(String, Array)>)> = vec![
        ("missing B", edit(&|t| t.retain(|(n, _)| n != "base_model.model.model.layers.1.self_attn.v_proj.lora_B.weight"))),
        ("wrong shape", edit(&|t| t[0].1 = z(&[8, 63]))),
        ("unknown module", edit(&|t| t.push(("base_model.model.model.layers.0.self_attn.x_proj.lora_A.weight".into(), z(&[8, 64]))))),
        ("layer out of range", edit(&|t| t.push(("base_model.model.model.layers.2.self_attn.q_proj.lora_A.weight".into(), z(&[8, 64]))))),
        ("untargeted module", edit(&|t| t.push(("base_model.model.model.layers.0.mlp.up_proj.lora_A.weight".into(), z(&[8, 64]))))),
        ("no prefix", edit(&|t| t[0].0 = t[0].0.trim_start_matches("base_model.model.").to_string())),
        ("u32 tensor", edit(&|t| t[0].1 = Array::from_indices(&[0; 512], &[8, 64], dev).unwrap())),
    ];
    for (what, t) in &bad_tensors {
        let e = try_load(what, &cfg, t);
        assert!(matches!(e, Error::Format(_)), "{what}: {e:?}");
    }
    let e = try_load("head", &cfg, &edit(&|t| t.push(("base_model.model.lm_head.lora_A.weight".into(), z(&[8, 64])))));
    assert!(matches!(e, Error::Unsupported(_)), "{e:?}");
    // truncated weights file, missing config
    let d = tmp_dir("trunc");
    std::fs::write(d.join("adapter_config.json"), &cfg).unwrap();
    let full = std::fs::read(good.join("adapter_model.safetensors")).unwrap();
    std::fs::write(d.join("adapter_model.safetensors"), &full[..full.len() / 2]).unwrap();
    assert!(LoraAdapter::load(&d, &m).is_err());
    std::fs::remove_file(d.join("adapter_config.json")).unwrap();
    assert!(matches!(LoraAdapter::load(&d, &m), Err(Error::Io(_))));
    // the good one loads
    assert!(LoraAdapter::load(&good, &m).is_ok());
}

#[test]
fn config_semantics_follow_peft() {
    // scale: f64 then one rounding
    assert_eq!(LoraConfig::scale(8, 16.0, false).unwrap(), 2.0);
    assert_eq!(LoraConfig::scale(8, 16.0, true).unwrap().to_bits(), ((16.0f64 / 8f64.sqrt()) as f32).to_bits());
    assert_eq!(LoraConfig::scale(3, 1.0, false).unwrap().to_bits(), ((1.0f64 / 3.0) as f32).to_bits());
    assert!(LoraConfig::scale(0, 16.0, false).is_err() && LoraConfig::scale(8, 0.0, false).is_err() && LoraConfig::scale(8, -1.0, false).is_err());
    // rank/alpha patterns: first match of (.*\.)?(key)$, '.' any character, '^' anchors
    let c = LoraConfig {
        rank_pattern: vec![("^model.layers.0.self_attn.q_proj".into(), 2), ("q_proj".into(), 4), ("layers.1.mlp.down_proj".into(), 6)],
        alpha_pattern: vec![("mlp.down_proj".into(), 3.0)],
        ..LoraConfig::default()
    };
    assert_eq!(c.rank_alpha(&Module::Q.path(0)), (2, 16.0));
    assert_eq!(c.rank_alpha(&Module::Q.path(1)), (4, 16.0));
    assert_eq!(c.rank_alpha(&Module::Down.path(1)), (6, 3.0));
    assert_eq!(c.rank_alpha(&Module::Down.path(0)), (8, 3.0));
    assert_eq!(c.rank_alpha(&Module::K.path(0)), (8, 16.0));
    let anchored = LoraConfig { rank_pattern: vec![("^layers.0.self_attn.q_proj".into(), 2), ("roj".into(), 9)], ..LoraConfig::default() };
    assert_eq!(anchored.rank_alpha(&Module::Q.path(0)), (8, 16.0), "^ anchors at the start; 'roj' is not a whole component");
    // targets: exact path or ".entry" suffix
    let t = LoraConfig { target_modules: Targets::Modules(vec!["self_attn.v_proj".into(), "model.layers.1.mlp.up_proj".into()]), ..LoraConfig::default() };
    assert!(t.targets(0, Module::V) && t.targets(1, Module::V) && t.targets(1, Module::Up));
    assert!(!t.targets(0, Module::Up) && !t.targets(0, Module::Q));
    let f = LoraConfig { layers_to_transform: Some(vec![1]), ..t.clone() };
    assert!(!f.targets(0, Module::V) && f.targets(1, Module::V) && f.targets(1, Module::Up));
    // an Unsloth-style config file
    let text = r#"{"alpha_pattern": {}, "auto_mapping": null, "base_model_name_or_path": "unsloth/qwen3-0.6b", "bias": "none",
        "corda_config": null, "eva_config": null, "exclude_modules": null, "fan_in_fan_out": false, "inference_mode": true,
        "init_lora_weights": true, "layer_replication": null, "layers_pattern": null, "layers_to_transform": null,
        "loftq_config": {}, "lora_alpha": 32, "lora_bias": false, "lora_dropout": 0.05, "megatron_config": null,
        "megatron_core": "megatron.core", "modules_to_save": null, "peft_type": "LORA", "qalora_group_size": 16, "r": 16,
        "rank_pattern": {}, "revision": null, "target_modules": ["down_proj", "o_proj", "k_proj", "q_proj", "gate_proj", "up_proj", "v_proj"],
        "task_type": "CAUSAL_LM", "trainable_token_indices": null, "use_dora": false, "use_qalora": false, "use_rslora": true}"#;
    let c = LoraConfig::from_json(&json::parse(text).unwrap()).unwrap();
    assert_eq!((c.r, c.alpha, c.use_rslora, c.base_model_name_or_path.as_deref()), (16, 32.0, true, Some("unsloth/qwen3-0.6b")));
    assert!(Module::ALL[..7].iter().all(|&m| c.targets(0, m)));
    let all = LoraConfig::from_json(&json::parse(r#"{"peft_type":"LORA","r":4,"lora_alpha":8,"target_modules":"ALL-LINEAR"}"#).unwrap()).unwrap();
    assert_eq!(all.target_modules, Targets::AllLinear);
    // the written config parses back to itself
    let back = LoraConfig::from_json(&json::parse(&c.to_json().unwrap()).unwrap()).unwrap();
    assert_eq!(back, c);
}

/// Review fixes: PEFT's `layers_to_transform` semantics (also with "all-linear"; an empty
/// list selects no block), duplicate pattern keys, out-of-vocabulary targets.
#[test]
fn config_semantics_match_peft() {
    let dev = Device::Cpu;
    let m = build(Kind::DenseF32, dev);
    let count = |cfg: LoraConfig| LoraAdapter::new(&m, cfg).map(|a| a.params().len());
    // all-linear over both blocks: 7 modules x 2 (A, B) x L blocks
    let all = LoraConfig { target_modules: Targets::AllLinear, ..LoraConfig::default() };
    assert_eq!(count(all.clone()).unwrap(), 7 * 2 * L);
    // ... restricted to block 0 by layers_to_transform, exactly as PEFT expands it
    assert_eq!(count(LoraConfig { layers_to_transform: Some(vec![0]), ..all.clone() }).unwrap(), 7 * 2);
    // an empty list selects no block (PEFT: `layer in []`), so nothing is adapted: an error
    assert!(count(LoraConfig { layers_to_transform: Some(vec![]), ..all.clone() }).is_err());
    assert!(count(LoraConfig { layers_to_transform: Some(vec![]), ..LoraConfig::default() }).is_err());
    // out-of-range indices are ignored, as PEFT does
    assert_eq!(count(LoraConfig { layers_to_transform: Some(vec![1, 9]), ..all }).unwrap(), 7 * 2);
    // a repeated pattern key could be saved but never loaded (JSON objects have unique keys)
    let dup = LoraConfig { rank_pattern: vec![("q_proj".into(), 4), ("q_proj".into(), 2)], ..LoraConfig::default() };
    assert!(matches!(LoraAdapter::new(&m, dup), Err(Error::InvalidArgument(_))));
    // a target token outside the vocabulary is an error, not a NaN loss
    let mut toks = TOKENS.to_vec();
    *toks.last_mut().unwrap() = V as u32;
    let mut mask = vec![false; toks.len()];
    *mask.last_mut().unwrap() = true;
    assert!(matches!(lora::loss(&m, &toks, &mask), Err(Error::InvalidArgument(_))));
}
