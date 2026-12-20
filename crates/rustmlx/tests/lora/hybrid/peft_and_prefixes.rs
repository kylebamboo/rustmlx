use super::*;

/// PEFT files: tensor names and full-path targets under the checkpoint's
/// `model.language_model.` prefix; reload is bit-identical; the text-only `model.layers.` form of
/// the same adapter loads to the same logits.
#[test]
fn hybrid_peft_files_round_trip_with_both_prefixes() {
    for k in [HKind::Mlx4, HKind::F32] {
        let dev = Device::Gpu;
        let mut m = hbuild(k, dev);
        let cfg = LoraConfig {
            target_modules: Targets::Modules(vec!["in_proj_qkv".into(), "out_proj".into(), "model.layers.2.linear_attn.in_proj_z".into(), "q_proj".into(), "down_proj".into()]),
            rank_pattern: vec![("^model.layers.0.linear_attn.out_proj".into(), 3)],
            ..LoraConfig::default()
        };
        m.adapter = Some(LoraAdapter::new(&m, cfg.clone()).unwrap());
        randomise_b(&mut m, 8, 0.05);
        let want = logits(&m, &HTOK);
        let dir = files::tmp_dir(&format!("hybrid-{k:?}"));
        m.adapter.as_ref().unwrap().save(&dir).unwrap();
        let st = safetensors::SafeTensors::open(dir.join("adapter_model.safetensors"), Device::Cpu).unwrap();
        let names: Vec<String> = st.names().map(str::to_string).collect();
        assert!(names.iter().all(|n| n.starts_with("base_model.model.model.language_model.layers.")), "{names:?}");
        for n in ["0.linear_attn.in_proj_qkv", "2.linear_attn.in_proj_z", "1.self_attn.q_proj", "1.mlp.down_proj", "0.linear_attn.out_proj"] {
            assert!(names.contains(&format!("base_model.model.model.language_model.layers.{n}.lora_A.weight")), "missing {n}");
        }
        assert!(!names.iter().any(|n| n.contains("layers.0.linear_attn.in_proj_z")), "layer 0's in_proj_z is not targeted");
        assert_eq!(st.info("base_model.model.model.language_model.layers.0.linear_attn.out_proj.lora_A.weight").unwrap().shape, vec![3, HV * DV]);
        let text = std::fs::read_to_string(dir.join("adapter_config.json")).unwrap();
        assert!(text.contains("\"model.language_model.layers.2.linear_attn.in_proj_z\"") && text.contains("\"^model.language_model.layers.0.linear_attn.out_proj\""), "{text}");
        let mut m2 = hbuild(k, dev);
        m2.adapter = Some(LoraAdapter::load(&dir, &m2).unwrap());
        assert_eq!(logits(&m2, &HTOK), want, "{k:?}: round trip changed the logits");
        assert_eq!(m2.adapter.as_ref().unwrap().config, cfg);
        // the same adapter as a text-only (Qwen3_5ForCausalLM) PEFT model writes it
        let dir2 = files::tmp_dir(&format!("hybrid-text-{k:?}"));
        let arrays: Vec<(String, Array)> = names.iter().map(|n| (n.replace("model.language_model.layers.", "model.layers."), st.get(n).unwrap())).collect();
        let refs: Vec<(&str, &Array)> = arrays.iter().map(|(n, a)| (n.as_str(), a)).collect();
        safetensors::save(dir2.join("adapter_model.safetensors"), &refs, &[("format", "pt")]).unwrap();
        std::fs::write(dir2.join("adapter_config.json"), text.replace("model.language_model.layers.", "model.layers.")).unwrap();
        let mut m3 = hbuild(k, dev);
        m3.adapter = Some(LoraAdapter::load(&dir2, &m3).unwrap());
        assert_eq!(logits(&m3, &HTOK), want, "{k:?}: the model.layers. form loads differently");
    }
}

#[test]
fn hybrid_refusals() {
    let m = hbuild(HKind::F32, Device::Cpu);
    let with = |t: &[&str]| LoraAdapter::new(&m, LoraConfig { target_modules: Targets::Modules(t.iter().map(|s| s.to_string()).collect()), ..LoraConfig::default() });
    let unsupported = |t: &[&str]| assert!(matches!(with(t), Err(Error::Unsupported(_))), "{t:?} should be Unsupported");
    unsupported(&["conv1d"]);
    unsupported(&["linear_attn.conv1d"]);
    unsupported(&["model.layers.1.linear_attn.in_proj_qkv"]); // layer 1 is full attention
    unsupported(&["model.layers.0.self_attn.q_proj"]); // layer 0 is linear
    unsupported(&["model.visual.blocks.0.attn.qkv"]);
    unsupported(&["mtp.layers.0.self_attn.q_proj"]);
    unsupported(&["lm_head"]);
    unsupported(&["model.language_model.embed_tokens"]);
    unsupported(&["language_model.embed_tokens"]);
    assert!(matches!(with(&["in_proj_qkvz"]), Err(Error::InvalidArgument(_))), "a Qwen3-Next name matches nothing");
    // linear-attention names on a model without linear layers match nothing
    let dense = build(Kind::DenseF32, Device::Cpu);
    let r = LoraAdapter::new(&dense, LoraConfig { target_modules: Targets::Modules(vec!["in_proj_qkv".into()]), ..LoraConfig::default() });
    assert!(matches!(r, Err(Error::InvalidArgument(_))));
    // a file with a conv1d adapter, and a regex target_modules (Unsloth's VLM form)
    let mut m = m;
    m.adapter = Some(LoraAdapter::new(&m, LoraConfig::default().with_linear_attn()).unwrap());
    let dir = files::tmp_dir("hybrid-refuse");
    m.adapter.as_ref().unwrap().save(&dir).unwrap();
    let st = safetensors::SafeTensors::open(dir.join("adapter_model.safetensors"), Device::Cpu).unwrap();
    let mut arrays: Vec<(String, Array)> = st.names().map(|n| (n.to_string(), st.get(n).unwrap())).collect();
    arrays.push(("base_model.model.model.language_model.layers.0.linear_attn.conv1d.lora_A.weight".into(), Array::from_slice(&[0.0f32; 8], &[2, 4], Device::Cpu).unwrap()));
    let refs: Vec<(&str, &Array)> = arrays.iter().map(|(n, a)| (n.as_str(), a)).collect();
    safetensors::save(dir.join("adapter_model.safetensors"), &refs, &[("format", "pt")]).unwrap();
    assert!(matches!(LoraAdapter::load(&dir, &m), Err(Error::Unsupported(_))), "a conv1d tensor should be Unsupported");
    let text = std::fs::read_to_string(dir.join("adapter_config.json")).unwrap();
    let start = text.find("\"target_modules\"").unwrap();
    let end = start + text[start..].find(']').unwrap() + 1;
    let regex = format!("{}\"target_modules\": \"(?:.*?(?:language|text).*?(?:self_attn|attention|attn|mlp).*?\\\\.(?:in_proj_qkv|out_proj))\"{}", &text[..start], &text[end..]);
    std::fs::write(dir.join("adapter_config.json"), regex).unwrap();
    assert!(matches!(LoraAdapter::load(&dir, &m), Err(Error::Unsupported(_))), "a regex target_modules should be Unsupported");
}

/// Gate projections scaled so that SiLU(z), sigmoid(b), softplus(a + dt_bias) and the attention
/// gate see inputs far beyond exp's range: every adapter gradient is finite and GPU == CPU.
#[test]
fn hybrid_gradients_are_finite_at_extreme_gates() {
    let mask = lora::completion_mask(3, HTOK.len());
    let mut per_dev = vec![];
    for dev in [Device::Gpu, Device::Cpu] {
        let mut m = hbuild_big(HKind::F32, dev, 400.0);
        m.adapter = Some(LoraAdapter::new(&m, hall()).unwrap());
        randomise_b(&mut m, 6, 0.1);
        // the gates really are extreme: |b|, |a| and |z| exceed 100 somewhere
        let Mixer::Linear(la) = &m.layers[0].mixer else { panic!() };
        let h = m.embed.forward(&HTOK, dev).unwrap().reshape(&[1, HTOK.len(), SMALL.d]);
        let ys = la.proj.forward(&m.layers[0].input_norm.forward(&h).unwrap()).unwrap();
        for (n, y) in ["z", "b", "a"].iter().zip(&ys[1..]) {
            assert!(y.to_vec().unwrap().iter().any(|v| v.abs() > 100.0), "{n} is not extreme");
        }
        let params = m.adapter.as_ref().unwrap().params();
        let (l, g) = value_and_grad(|_| lora::loss(&m, &HTOK, &mask), &params).unwrap();
        assert!(l.to_vec().unwrap()[0].is_finite());
        let gb: Vec<Vec<u32>> = g.iter().map(bits).collect();
        for (i, x) in g.iter().enumerate() {
            assert!(x.to_vec().unwrap().iter().all(|v| v.is_finite()), "{dev:?}: gradient {i} is not finite");
        }
        per_dev.push(gb);
    }
    assert_eq!(per_dev[0], per_dev[1], "GPU != CPU");
}

/// The saved prefix follows the architecture, not the weight file's naming (review): a
/// `Qwen3_5ForConditionalGeneration` saves PEFT's `model.language_model.layers.` names and a
/// text-only `Qwen3_5ForCausalLM` `model.layers.`, whether the weights are named as Hugging Face
/// (`model.language_model.` / `model.`), MLX (`language_model.model.`) or GGUF-style (`model.`)
/// files name them; each reloads.
#[test]
fn hybrid_adapters_use_the_architecture_prefix_whatever_the_weight_names() {
    for causal in [false, true] {
        let want_prefix = if causal { "base_model.model.model.layers." } else { "base_model.model.model.language_model.layers." };
        for p in ["model.language_model", "language_model.model", "model"] {
            let dev = Device::Gpu;
            let mut m = hbuild_arch(HKind::F32, dev, 1.0, p, &KINDS_H, causal);
            m.adapter = Some(LoraAdapter::new(&m, LoraConfig::default().with_linear_attn()).unwrap());
            randomise_b(&mut m, 4, 0.05);
            let want = logits(&m, &HTOK);
            let dir = files::tmp_dir(&format!("hybrid-prefix-{causal}-{}", p.replace('.', "_")));
            m.adapter.as_ref().unwrap().save(&dir).unwrap();
            let st = safetensors::SafeTensors::open(dir.join("adapter_model.safetensors"), Device::Cpu).unwrap();
            assert!(st.names().all(|n| n.starts_with(want_prefix)), "causal {causal}, {p}: {:?}", st.names().collect::<Vec<_>>());
            let mut m2 = hbuild_arch(HKind::F32, dev, 1.0, p, &KINDS_H, causal);
            m2.adapter = Some(LoraAdapter::load(&dir, &m2).unwrap());
            assert_eq!(logits(&m2, &HTOK), want, "causal {causal}, {p}: reload changed the logits");
        }
    }
    // a dense (non-hybrid) model keeps `model.layers.`
    let mut d = build(Kind::DenseF32, Device::Cpu);
    d.adapter = Some(LoraAdapter::new(&d, LoraConfig::default()).unwrap());
    let dir = files::tmp_dir("dense-prefix");
    d.adapter.as_ref().unwrap().save(&dir).unwrap();
    let st = safetensors::SafeTensors::open(dir.join("adapter_model.safetensors"), Device::Cpu).unwrap();
    assert!(st.names().all(|n| n.starts_with("base_model.model.model.layers.")));
}

/// Targets and rank/alpha keys set in code with the Qwen3.5 prefix take effect (review: they were
/// canonicalised only when read from a file), and the saved adapter reloads with the same ranks.
#[test]
fn hybrid_prefixed_keys_set_in_code_round_trip() {
    let dev = Device::Gpu;
    let cfg = LoraConfig {
        target_modules: Targets::Modules(vec!["model.language_model.layers.2.linear_attn.in_proj_z".into(), "out_proj".into(), "language_model.layers.1.self_attn.v_proj".into()]),
        rank_pattern: vec![("model.language_model.layers.0.linear_attn.out_proj".into(), 3), ("^model.language_model.layers.1.self_attn.v_proj".into(), 5)],
        alpha_pattern: vec![("model.language_model.layers.2.linear_attn.out_proj".into(), 2.0)],
        ..LoraConfig::default()
    };
    let mut m = hbuild(HKind::F32, dev);
    m.adapter = Some(LoraAdapter::new(&m, cfg).unwrap());
    let ad = m.adapter.as_ref().unwrap();
    assert_eq!(ad.get(0, Module::OutProj).unwrap().rank(), 3);
    assert_eq!(ad.get(2, Module::OutProj).unwrap().rank(), 8);
    assert_eq!(ad.get(2, Module::OutProj).unwrap().scale, 0.25);
    assert_eq!(ad.get(1, Module::V).unwrap().rank(), 5);
    assert!(ad.get(2, Module::InProjZ).is_some() && ad.get(0, Module::InProjZ).is_none());
    randomise_b(&mut m, 5, 0.05);
    let want = logits(&m, &HTOK);
    let shapes = |m: &LlamaModel| m.adapter.as_ref().unwrap().params().iter().map(|p| p.shape().to_vec()).collect::<Vec<_>>();
    let dir = files::tmp_dir("hybrid-incode");
    m.adapter.as_ref().unwrap().save(&dir).unwrap();
    let mut m2 = hbuild(HKind::F32, dev);
    m2.adapter = Some(LoraAdapter::load(&dir, &m2).unwrap());
    assert_eq!(shapes(&m2), shapes(&m), "reloaded ranks differ");
    assert_eq!(m2.adapter.as_ref().unwrap().get(2, Module::OutProj).unwrap().scale, 0.25);
    assert_eq!(logits(&m2, &HTOK), want);
    // both prefixes of one key would be one JSON key once saved: refused
    let dup = LoraConfig { rank_pattern: vec![("model.layers.0.linear_attn.out_proj".into(), 3), ("model.language_model.layers.0.linear_attn.out_proj".into(), 4)], ..LoraConfig::default().with_linear_attn() };
    assert!(matches!(LoraAdapter::new(&m, dup), Err(Error::InvalidArgument(_))));
}

/// An adapter attached to a model with another layer layout is an error, not a silent skip
/// (review). Mutant (the `exists` check in `check_model` removed): the forward succeeds.
#[test]
fn hybrid_adapter_on_another_layer_layout_is_refused() {
    let dev = Device::Cpu;
    let m = hbuild(HKind::F32, dev);
    let ad = LoraAdapter::new(&m, LoraConfig::default().with_linear_attn()).unwrap();
    // the same shapes, layers 0 and 1 swapped: full, linear, linear
    let mut other = hbuild_with(HKind::F32, dev, 1.0, "model.language_model", &[false, true, true]);
    other.adapter = Some(ad);
    let r = other.forward(&HTOK, &mut other.new_cache(), false);
    assert!(matches!(r, Err(Error::InvalidArgument(_))), "an adapter for another layer layout was accepted");
}

/// The same module stored under both decoder prefixes is a format error, not an overwrite.
#[test]
fn hybrid_module_under_both_prefixes_is_refused() {
    let mut m = hbuild(HKind::F32, Device::Cpu);
    m.adapter = Some(LoraAdapter::new(&m, LoraConfig::default().with_linear_attn()).unwrap());
    let dir = files::tmp_dir("hybrid-dup");
    m.adapter.as_ref().unwrap().save(&dir).unwrap();
    let st = safetensors::SafeTensors::open(dir.join("adapter_model.safetensors"), Device::Cpu).unwrap();
    let mut arrays: Vec<(String, Array)> = st.names().map(|n| (n.to_string(), st.get(n).unwrap())).collect();
    let n = "base_model.model.model.language_model.layers.0.linear_attn.in_proj_qkv.lora_A.weight";
    arrays.push((n.replace("model.language_model.layers.", "model.layers."), st.get(n).unwrap()));
    let refs: Vec<(&str, &Array)> = arrays.iter().map(|(n, a)| (n.as_str(), a)).collect();
    safetensors::save(dir.join("adapter_model.safetensors"), &refs, &[("format", "pt")]).unwrap();
    assert!(matches!(LoraAdapter::load(&dir, &m), Err(Error::Format(_))));
}

/// `with_mlp` and `with_linear_attn` add to each other in either order.
#[test]
fn target_builders_compose() {
    let names = |c: LoraConfig| match c.target_modules {
        Targets::Modules(mut l) => {
            l.sort();
            l
        }
        Targets::AllLinear => panic!(),
    };
    let mut all: Vec<String> = Module::ALL.iter().map(|m| m.name().to_string()).collect();
    all.sort();
    all.dedup();
    assert_eq!(names(LoraConfig::default().with_linear_attn().with_mlp()), all);
    assert_eq!(names(LoraConfig::default().with_mlp().with_linear_attn()), all);
}

/// Which architecture a config names (config only): each CausalLM detection on its own, the
/// ConditionalGeneration forms, and the default of a hybrid that says neither.
#[test]
fn config_language_model_prefix_detection() {
    let d = SMALL.d;
    let hyb = |root: &str| -> String {
        format!(
            r#"{{{root}"hidden_size":{d},"num_hidden_layers":3,"num_attention_heads":{HH},"num_key_value_heads":{HKV_},"head_dim":{HD},
            "intermediate_size":{FF},"vocab_size":{V},"rms_norm_eps":1e-06,"attn_output_gate":true,
            "layer_types":["linear_attention","full_attention","linear_attention"],"linear_conv_kernel_dim":{KC},
            "linear_key_head_dim":{DK},"linear_num_key_heads":{HK},"linear_num_value_heads":{HV},"linear_value_head_dim":{DV},
            "rope_parameters":{{"rope_type":"default","rope_theta":{THETA},"partial_rotary_factor":0.5}}}}"#
        )
    };
    let lm = |text: &str| Config::from_json(&json::parse(text).unwrap()).unwrap().language_model_prefix;
    // CausalLM by architecture only (root model_type qwen3_5), by model_type only, by both
    assert!(!lm(&hyb(r#""architectures":["Qwen3_5ForCausalLM"],"model_type":"qwen3_5","#)));
    assert!(!lm(&hyb(r#""model_type":"qwen3_5_text","#)));
    assert!(!lm(&hyb(r#""architectures":["Qwen3_5ForCausalLM"],"model_type":"qwen3_5_text","#)));
    // a hybrid that names neither: the published (ConditionalGeneration) form
    assert!(lm(&hyb(r#""model_type":"qwen3_5","#)));
    assert!(lm(&hyb(r#""architectures":["Qwen3_5ForConditionalGeneration"],"model_type":"qwen3_5","#)));
    // dense: a causal LM, unless ConditionalGeneration (nested text_config, or the architecture)
    let dense = |root: &str, nested: bool| -> String {
        let text = format!(
            r#""model_type":"qwen3","hidden_size":{d},"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":32,
            "intermediate_size":128,"vocab_size":{V},"rms_norm_eps":1e-06,"rope_theta":1000000.0,"tie_word_embeddings":true"#
        );
        if nested { format!(r#"{{{root}"text_config":{{{text}}}}}"#) } else { format!("{{{root}{text}}}") }
    };
    assert!(!lm(&dense("", false)));
    assert!(!lm(&dense(r#""architectures":["Qwen3ForCausalLM"],"#, false)));
    assert!(lm(&dense(r#""architectures":["Qwen3VLForConditionalGeneration"],"#, false)), "the architecture alone");
    assert!(lm(&dense(r#""model_type":"qwen3_vl","#, true)), "a nested text_config alone");
}

/// Non-hybrid ConditionalGeneration models (Qwen3-VL: a nested text_config, decoder under
/// `model.language_model.`, or `language_model.model.` in an MLX conversion) save PEFT's
/// `model.language_model.layers.` names (docs/lora.md: the VL prefix gap) and reload.
#[test]
fn vl_models_save_under_the_language_model_prefix() {
    let dev = Device::Cpu;
    let Dims { d, h, hkv, hd, f } = SMALL;
    let text = format!(
        r#"{{"architectures":["Qwen3VLForConditionalGeneration"],"model_type":"qwen3_vl","text_config":{{"model_type":"qwen3","hidden_size":{d},
        "num_hidden_layers":{L},"num_attention_heads":{h},"num_key_value_heads":{hkv},"head_dim":{hd},"intermediate_size":{f},"vocab_size":{V},
        "rms_norm_eps":1e-06,"rope_theta":1000000.0,"tie_word_embeddings":true}}}}"#
    );
    for p in ["model.language_model.", "language_model.model."] {
        let arrays: HashMap<String, Array> = synth(Kind::DenseF32, 400).into_iter().map(|(n, v, s)| (n.replacen("model.", p, 1), Array::from_slice(&v, &s, dev).unwrap())).collect();
        let w = Weights::from_arrays(arrays);
        let cfg = Config::from_json(&json::parse(&text).unwrap()).unwrap();
        assert!(cfg.language_model_prefix);
        let mut m = LlamaModel::from_weights(cfg.clone(), &w, dev).unwrap();
        m.adapter = Some(LoraAdapter::new(&m, all_modules()).unwrap());
        randomise_b(&mut m, 3, 0.05);
        let want = logits(&m, &TOKENS);
        let dir = files::tmp_dir(&format!("vl-{}", p.replace('.', "_")));
        m.adapter.as_ref().unwrap().save(&dir).unwrap();
        let st = safetensors::SafeTensors::open(dir.join("adapter_model.safetensors"), Device::Cpu).unwrap();
        assert!(st.names().all(|n| n.starts_with("base_model.model.model.language_model.layers.")), "{p}: {:?}", st.names().collect::<Vec<_>>());
        let mut m2 = LlamaModel::from_weights(cfg, &w, dev).unwrap();
        m2.adapter = Some(LoraAdapter::load(&dir, &m2).unwrap());
        assert_eq!(logits(&m2, &TOKENS), want, "{p}: reload changed the logits");
    }
}
