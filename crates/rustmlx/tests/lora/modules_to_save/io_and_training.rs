use super::*;
use rustmlx::lora::Batch;

fn push_lin_bits(l: &Linear, out: &mut Vec<Vec<u32>>) {
    match l {
        Linear::Dense { w, bias } => {
            out.push(bits(w));
            if let Some(b) = bias {
                out.push(bits(b));
            }
        }
        Linear::Quantized { wq, scales, biases, bias, .. } => {
            out.push(bits(wq));
            out.push(bits(scales));
            out.push(bits(biases));
            if let Some(b) = bias {
                out.push(bits(b));
            }
        }
        Linear::Gguf { w, bias } => {
            let (a, b) = w.planes();
            out.push(bits(a));
            out.push(bits(b));
            if let Some(bi) = bias {
                out.push(bits(bi));
            }
        }
    }
}

fn push_proj_bits(p: &Projections, out: &mut Vec<Vec<u32>>) {
    match p {
        Projections::Fused { layer, .. } => push_lin_bits(layer, out),
        Projections::Grouped { groups, .. } => groups.iter().for_each(|(l, _)| push_lin_bits(l, out)),
        Projections::Separate(ls) => ls.iter().for_each(|l| push_lin_bits(l, out)),
    }
}

/// Snapshot of every non-saved base weight array (excluding saved norms / `lm_head`).
fn frozen_base_bits(m: &LlamaModel, saved: &[SavedKind]) -> Vec<Vec<u32>> {
    let has = |k: SavedKind| saved.contains(&k);
    let mut out = vec![];
    push_lin_bits(m.embed.linear(), &mut out);
    for (i, b) in m.layers.iter().enumerate() {
        let a = b.attn().unwrap();
        push_proj_bits(&a.qkv, &mut out);
        push_lin_bits(&a.o, &mut out);
        if let Some(qn) = &a.q_norm
            && !has(SavedKind::QNorm(i))
        {
            out.push(bits(&qn.weight));
        }
        if let Some(kn) = &a.k_norm
            && !has(SavedKind::KNorm(i))
        {
            out.push(bits(&kn.weight));
        }
        let FeedForward::Dense(mlp) = &b.mlp else { panic!("dense mlp") };
        push_proj_bits(&mlp.gate_up, &mut out);
        push_lin_bits(&mlp.down, &mut out);
        if !has(SavedKind::InputNorm(i)) {
            out.push(bits(&b.input_norm.weight));
        }
        if !has(SavedKind::PostAttnNorm(i)) {
            out.push(bits(&b.post_attn_norm.weight));
        }
    }
    if !has(SavedKind::FinalNorm) {
        out.push(bits(&m.norm.weight));
    }
    if let Some(h) = &m.lm_head
        && !has(SavedKind::LmHead)
    {
        push_lin_bits(h, &mut out);
    }
    out
}

/// Snapshot of the model's currently installed weight bits for each `SavedKind`.
fn saved_weight_bits(m: &LlamaModel, saved: &[SavedKind]) -> Vec<Vec<u32>> {
    saved.iter().map(|&k| bits(k.model_weight(m).unwrap())).collect()
}


// ---- multi-step training (step, step_batch, step_accum) + rollback + GPU == CPU == rerun ----

#[test]
fn modules_to_save_training_batch_accum_and_rollback_bit_exact() {
    let seqs: [(&[u32], usize); 3] = [
        (&[3, 17, 95, 0, 42, 7, 60, 1], 3),
        (&[10, 22, 5, 88, 12, 33], 2),
        (&[7, 4, 19, 81, 2, 55, 9, 14, 27], 4),
    ];
    let mk_pair = |i: usize| (seqs[i].0.to_vec(), lora::completion_mask(seqs[i].1, seqs[i].0.len()));
    let b_pair = Batch::new(vec![mk_pair(0), mk_pair(1)], 0).unwrap();
    let b_single = Batch::new(vec![mk_pair(2)], 0).unwrap();

    for (kind, with_head) in [(Kind::Qwen2Bf16, true), (Kind::DenseBf16, false), (Kind::Mlx4, false)] {
        let run = |dev: Device| {
            let mut m = build(kind, dev);
            let mut cfg = LoraConfig { r: 2, alpha: 4.0, dropout: 0.1, seed: 11, ..LoraConfig::for_model(&m.config) }.with_all_norms(&m);
            if with_head {
                cfg = cfg.with_lm_head();
            }
            let ad = LoraAdapter::new(&m, cfg).unwrap();
            let saved = ad.saved_kinds();
            let frozen_before = frozen_base_bits(&m, &saved);
            let saved_before = saved_weight_bits(&m, &saved);
            m.adapter = Some(ad);

            let mut tr = LoraTrainer::new(&m, 5e-2, 0.01).unwrap();
            let mut stats = vec![];
            // step
            let (t0, m0) = mk_pair(0);
            stats.push(tr.step(&mut m, &t0, &m0).unwrap());
            // step_batch (padded B=2)
            stats.push(tr.step_batch(&mut m, &b_pair).unwrap());
            // step_accum (2 micro-batches)
            stats.push(tr.step_accum(&mut m, &[b_pair.clone(), b_single.clone()]).unwrap());

            // Non-saved base weights stay bit-identical; every saved module moved
            assert_eq!(frozen_base_bits(&m, &saved), frozen_before, "{kind:?} {dev:?}: non-saved base weight modified");
            let saved_after = saved_weight_bits(&m, &saved);
            for (k, (before, after)) in saved.iter().zip(saved_before.iter().zip(&saved_after)) {
                assert_ne!(before, after, "{kind:?} {dev:?}: saved module {k:?} did not move");
            }

            // Failed step_accum rolls back without changing adapter, saved masters, or model weights
            let snap_params: Vec<Vec<u32>> = m.adapter.as_ref().unwrap().params().iter().map(bits).collect();
            let snap_logits = logits(&m, &TOKENS);
            let bad = Batch::new(vec![(vec![3, 17, 9999], vec![false, false, true])], 0).unwrap();
            assert!(tr.step_accum(&mut m, &[b_single.clone(), bad]).is_err());
            assert_eq!(tr.pending(), (0, 0));
            assert_eq!(m.adapter.as_ref().unwrap().params().iter().map(bits).collect::<Vec<_>>(), snap_params);
            assert_eq!(saved_weight_bits(&m, &saved), saved_after);
            assert_eq!(logits(&m, &TOKENS), snap_logits);

            // Accumulate + discard leaves everything unchanged
            tr.accumulate(&m, &b_single).unwrap();
            assert_eq!(tr.pending(), (1, b_single.targets()));
            tr.discard();
            assert_eq!(tr.pending(), (0, 0));

            // One more step after failed step + discard verifies dropout_step stayed untouched
            stats.push(tr.step(&mut m, &t0, &m0).unwrap());

            let stat_bits: Vec<(u32, u32, usize)> = stats.iter().map(|s| (s.loss.to_bits(), s.grad_norm.to_bits(), s.targets)).collect();
            let params_bits: Vec<Vec<u32>> = m.adapter.as_ref().unwrap().params().iter().map(bits).collect();
            (stat_bits, params_bits, saved_weight_bits(&m, &saved), logits(&m, &TOKENS))
        };
        let gpu1 = run(Device::Gpu);
        let gpu2 = run(Device::Gpu);
        let cpu = run(Device::Cpu);
        assert_eq!(gpu1, gpu2, "{kind:?}: GPU rerun diverged");
        assert_eq!(gpu1, cpu, "{kind:?}: GPU != CPU");
    }

    // Mutating an installed model weight mid-accumulation is rejected by apply()
    let mut m = build(Kind::Qwen2Bf16, Device::Cpu);
    let cfg = LoraConfig::default().with_norms();
    m.adapter = Some(LoraAdapter::new(&m, cfg).unwrap());
    let mut tr = LoraTrainer::new(&m, 1e-2, 0.0).unwrap();
    tr.accumulate(&m, &b_single).unwrap();
    // Replace model.norm.weight with a fresh tensor of the same shape/dtype
    let z = Array::scalar(1.0, Device::Cpu).unwrap().broadcast_to(m.norm.weight.shape()).contiguous().astype(Dtype::BF16);
    m.norm.weight = z;
    assert!(matches!(tr.apply(&mut m), Err(Error::InvalidArgument(_))));
}

// ---- PEFT save / load_into round-trip and mutation tests ------------------------------------

#[test]
fn modules_to_save_peft_round_trip_and_mutations() {
    let mask = lora::completion_mask(3, TOKENS.len());

    // 1. Train Qwen2Bf16 (norms + lm_head) and DenseBf16 (norms incl. q_norm/k_norm), save, verify
    //    exact PEFT 0.22.0 tensor names, reload via load_into on GPU & CPU, and resume training
    for (kind, with_head, tag) in [(Kind::Qwen2Bf16, true, "m2s-qwen2"), (Kind::DenseBf16, false, "m2s-qwen3")] {
        let mut m = build(kind, Device::Gpu);
        let mut cfg = LoraConfig { r: 2, alpha: 4.0, dropout: 0.1, seed: 9, ..LoraConfig::all_linear() }.with_all_norms(&m);
        if with_head {
            cfg = cfg.with_lm_head();
        }
        m.adapter = Some(LoraAdapter::new(&m, cfg).unwrap());
        let mut tr = LoraTrainer::new(&m, 5e-2, 0.0).unwrap();
        for _ in 0..3 {
            tr.step(&mut m, &TOKENS, &mask).unwrap();
        }
        let want_logits = logits(&m, &TOKENS);
        let dir = files::tmp_dir(tag);
        m.adapter.as_ref().unwrap().save(&dir).unwrap();

        // Check adapter_config.json and exact PEFT 0.22.0 tensor names
        let cfg_j = json::parse_bytes(&std::fs::read(dir.join("adapter_config.json")).unwrap()).unwrap();
        let m2s = cfg_j.get("modules_to_save").and_then(|v| v.as_array()).expect("modules_to_save array");
        assert!(!m2s.is_empty());
        // Never write ambiguous bare "norm" (which PEFT's key.endswith would match on input_layernorm)
        assert!(m2s.iter().all(|v| v.as_str() != Some("norm")), "adapter_config.json wrote ambiguous bare \"norm\": {m2s:?}");
        assert!(m2s.iter().any(|v| v.as_str() == Some("model.norm")), "missing model.norm in {m2s:?}");
        let st = safetensors::SafeTensors::open(dir.join("adapter_model.safetensors"), Device::Cpu).unwrap();
        let names: Vec<String> = st.names().map(str::to_string).collect();
        for expected in [
            "base_model.model.model.layers.0.input_layernorm.weight",
            "base_model.model.model.layers.0.post_attention_layernorm.weight",
            "base_model.model.model.norm.weight",
        ] {
            assert!(names.iter().any(|n| n == expected), "{tag}: missing {expected} in {names:?}");
        }
        if with_head {
            assert!(names.iter().any(|n| n == "base_model.model.lm_head.weight"), "{tag}: missing lm_head.weight");
        } else {
            assert!(names.iter().any(|n| n == "base_model.model.model.layers.0.self_attn.q_norm.weight"), "{tag}: missing q_norm.weight");
            assert!(names.iter().any(|n| n == "base_model.model.model.layers.0.self_attn.k_norm.weight"), "{tag}: missing k_norm.weight");
        }

        // Plain LoraAdapter::load must refuse modules_to_save
        let fresh_ro = build(kind, Device::Cpu);
        assert!(matches!(LoraAdapter::load(&dir, &fresh_ro), Err(Error::InvalidArgument(_))));

        // load_into reproduces logits bit-for-bit and resumes training bit-exact GPU == CPU
        let mut resumed = vec![];
        for dev in [Device::Gpu, Device::Cpu] {
            let mut m2 = build(kind, dev);
            LoraAdapter::load_into(&dir, &mut m2).unwrap();
            assert_eq!(logits(&m2, &TOKENS), want_logits, "{tag} {dev:?}: reloaded logits differ");
            let mut tr2 = LoraTrainer::new(&m2, 2e-2, 0.0).unwrap();
            let s1 = tr2.step(&mut m2, &TOKENS, &mask).unwrap();
            let s2 = tr2.step(&mut m2, &TOKENS, &mask).unwrap();
            resumed.push((
                s1.loss.to_bits(),
                s2.loss.to_bits(),
                s2.grad_norm.to_bits(),
                m2.adapter.as_ref().unwrap().params().iter().map(bits).collect::<Vec<_>>(),
                logits(&m2, &TOKENS),
            ));
        }
        assert_eq!(resumed[0], resumed[1], "{tag}: resumed training GPU != CPU");

        // Loading a bf16-stored saved module tensor widens cleanly and produces bit-exact logits
        let bf16_dir = files::tmp_dir(&format!("{tag}-bf16"));
        std::fs::copy(dir.join("adapter_config.json"), bf16_dir.join("adapter_config.json")).unwrap();
        let bf16_tensors: Vec<(String, Array)> = st.names().map(|n| (n.to_string(), st.get(n).unwrap().astype(Dtype::BF16))).collect();
        let refs: Vec<(&str, &Array)> = bf16_tensors.iter().map(|(n, a)| (n.as_str(), a)).collect();
        safetensors::save(bf16_dir.join("adapter_model.safetensors"), &refs, &[("format", "pt")]).unwrap();
        let mut m_bf_gpu = build(kind, Device::Gpu);
        let mut m_bf_cpu = build(kind, Device::Cpu);
        LoraAdapter::load_into(&bf16_dir, &mut m_bf_gpu).unwrap();
        LoraAdapter::load_into(&bf16_dir, &mut m_bf_cpu).unwrap();
        assert_eq!(logits(&m_bf_gpu, &TOKENS), logits(&m_bf_cpu, &TOKENS), "{tag}: bf16 saved tensor GPU != CPU");

        // Corrupted / missing / untargeted saved tensors fail with Error::Format
        let all_t: Vec<(String, Array)> = st.names().map(|n| (n.to_string(), st.get(n).unwrap())).collect();
        let try_bad = |name: &str, ts: &[(String, Array)]| -> Error {
            let d = files::tmp_dir(name);
            std::fs::copy(dir.join("adapter_config.json"), d.join("adapter_config.json")).unwrap();
            let refs: Vec<(&str, &Array)> = ts.iter().map(|(n, a)| (n.as_str(), a)).collect();
            safetensors::save(d.join("adapter_model.safetensors"), &refs, &[]).unwrap();
            let mut mf = build(kind, Device::Cpu);
            LoraAdapter::load_into(&d, &mut mf).unwrap_err()
        };
        let mut missing = all_t.clone();
        missing.retain(|(n, _)| n != "base_model.model.model.norm.weight");
        assert!(matches!(try_bad(&format!("{tag}-miss"), &missing), Error::Format(_)));

        let mut wrong_shape = all_t.clone();
        for (n, a) in &mut wrong_shape {
            if n == "base_model.model.model.norm.weight" {
                *a = Array::scalar(1.0, Device::Cpu).unwrap().broadcast_to(&[SMALL.d - 1]).contiguous();
            }
        }
        assert!(matches!(try_bad(&format!("{tag}-shape"), &wrong_shape), Error::Format(_)));

        let mut wrong_dtype = all_t.clone();
        for (n, a) in &mut wrong_dtype {
            if n == "base_model.model.model.norm.weight" {
                *a = Array::from_indices(&vec![0u32; SMALL.d], &[SMALL.d], Device::Cpu).unwrap();
            }
        }
        assert!(matches!(try_bad(&format!("{tag}-dtype"), &wrong_dtype), Error::Format(_)));
    }

    // 2. Mutation test: dropping f32 master weights (re-widening bf16 weights after every step)
    //    stalls small updates and diverges from f32-master training!
    let mut m_master = build(Kind::Qwen2Bf16, Device::Gpu);
    let mut m_no_master = build(Kind::Qwen2Bf16, Device::Gpu);
    let cfg = LoraConfig { r: 2, alpha: 4.0, seed: 3, ..LoraConfig::default() }.with_norms().with_lm_head();
    m_master.adapter = Some(LoraAdapter::new(&m_master, cfg.clone()).unwrap());
    m_no_master.adapter = Some(LoraAdapter::new(&m_no_master, cfg).unwrap());
    let mut tr_master = LoraTrainer::new(&m_master, 2e-4, 0.0).unwrap();
    let mut tr_no_master = LoraTrainer::new(&m_no_master, 2e-4, 0.0).unwrap();
    for _ in 0..6 {
        tr_master.step(&mut m_master, &TOKENS, &mask).unwrap();
        tr_no_master.step(&mut m_no_master, &TOKENS, &mask).unwrap();
        // Mutant: truncate every saved f32 master back to bf16 after each step
        let mut ad = m_no_master.adapter.take().unwrap();
        let saved_n = ad.saved_kinds().len();
        let mut p = ad.params();
        let start = p.len() - saved_n;
        for w in &mut p[start..] {
            *w = w.astype(Dtype::BF16).astype(Dtype::F32);
        }
        ad.set_params_into(p, &mut m_no_master).unwrap();
        m_no_master.adapter = Some(ad);
    }
    assert_ne!(logits(&m_master, &TOKENS), logits(&m_no_master, &TOKENS), "f32 master truncation mutant was not caught");
}

// ---- F16 support, language_model prefix, duplicate/extra tensors, and P1 regression guards --

fn build_qwen2_f16(dev: Device) -> LlamaModel {
    let mut arrays = HashMap::new();
    for (n, v, shape) in synth(Kind::Qwen2Bf16, 499) {
        arrays.insert(n, Array::from_slice(&v, &shape, dev).unwrap().astype(Dtype::F16));
    }
    LlamaModel::from_weights(config(Kind::Qwen2Bf16), &Weights::from_arrays(arrays), dev).unwrap()
}

fn build_vl_prefix_model(dev: Device) -> LlamaModel {
    let Dims { d, h, hkv, hd, f } = SMALL;
    let text = format!(
        r#"{{"architectures":["Qwen3VLForConditionalGeneration"],"model_type":"qwen3_vl","tie_word_embeddings":false,
        "text_config":{{"model_type":"qwen3_vl_text","hidden_size":{d},"num_hidden_layers":{L},"num_attention_heads":{h},
        "num_key_value_heads":{hkv},"head_dim":{hd},"intermediate_size":{f},"vocab_size":{V},
        "rms_norm_eps":1e-06,"rope_theta":1000000.0,"tie_word_embeddings":false}}}}"#
    );
    let cfg = Config::from_json(&json::parse(&text).unwrap()).unwrap();
    assert!(cfg.language_model_prefix);
    let mut arrays = HashMap::new();
    for (n, v, shape) in synth(Kind::DenseBf16, 511) {
        let renamed = if let Some(rest) = n.strip_prefix("model.") { format!("model.language_model.{rest}") } else { n };
        arrays.insert(renamed, Array::from_slice(&v, &shape, dev).unwrap().astype(Dtype::BF16));
    }
    // Untied dense lm_head
    let mut r = Rng::new(512);
    let hv: Vec<f32> = (0..V * d).map(|_| r.uniform(-0.1, 0.1)).collect();
    arrays.insert("lm_head.weight".into(), Array::from_slice(&hv, &[V, d], dev).unwrap().astype(Dtype::BF16));
    LlamaModel::from_weights(cfg, &Weights::from_arrays(arrays), dev).unwrap()
}

fn build_one_layer_qwen2_bf16(dev: Device) -> LlamaModel {
    let Dims { d, h, hkv, hd, f } = SMALL;
    let text = format!(
        r#"{{"model_type":"qwen2","hidden_size":{d},"num_hidden_layers":1,"num_attention_heads":{h},
        "num_key_value_heads":{hkv},"head_dim":{hd},"intermediate_size":{f},"vocab_size":{V},
        "rms_norm_eps":1e-06,"rope_theta":1000000.0,"tie_word_embeddings":false}}"#
    );
    let cfg = Config::from_json(&json::parse(&text).unwrap()).unwrap();
    let mut arrays = HashMap::new();
    for (n, v, shape) in synth(Kind::Qwen2Bf16, 400 + Kind::Qwen2Bf16 as u64) {
        if !n.starts_with("model.layers.1.") {
            arrays.insert(n, Array::from_slice(&v, &shape, dev).unwrap().astype(Dtype::BF16));
        }
    }
    LlamaModel::from_weights(cfg, &Weights::from_arrays(arrays), dev).unwrap()
}

#[test]
fn modules_to_save_f16_prefixes_and_edge_guards() {
    let mask = lora::completion_mask(3, TOKENS.len());

    // 1. F16 storage dtype: B=0 identity + multi-step GPU == CPU training parity
    let run_f16 = |dev: Device| {
        let mut m = build_qwen2_f16(dev);
        let base = logits(&m, &TOKENS);
        let cfg = LoraConfig { r: 2, alpha: 4.0, seed: 7, ..LoraConfig::all_linear() }.with_all_norms(&m).with_lm_head();
        m.adapter = Some(LoraAdapter::new(&m, cfg).unwrap());
        assert_eq!(logits(&m, &TOKENS), base, "{dev:?}: F16 B=0 changed logits");
        let mut tr = LoraTrainer::new(&m, 5e-2, 0.0).unwrap();
        let s1 = tr.step(&mut m, &TOKENS, &mask).unwrap();
        let s2 = tr.step(&mut m, &TOKENS, &mask).unwrap();
        (s1.loss.to_bits(), s2.loss.to_bits(), s2.grad_norm.to_bits(), m.adapter.as_ref().unwrap().params().iter().map(bits).collect::<Vec<_>>(), logits(&m, &TOKENS))
    };
    assert_eq!(run_f16(Device::Gpu), run_f16(Device::Cpu), "F16 modules_to_save: GPU != CPU");

    // 2. model.language_model. prefix round-trip, language_model.norm canonicalisation,
    //    duplicate-prefix refusal, extra-tensor refusal, and fail-fast load() without weights file
    let mut mv = build_vl_prefix_model(Device::Gpu);
    let cfg_v = LoraConfig {
        r: 2,
        alpha: 4.0,
        seed: 5,
        modules_to_save: vec!["language_model.norm".into(), "model.language_model.layers.0.input_layernorm".into(), "lm_head".into()],
        ..LoraConfig::default()
    };
    mv.adapter = Some(LoraAdapter::new(&mv, cfg_v).unwrap());
    assert_eq!(mv.adapter.as_ref().unwrap().saved_kinds(), vec![SavedKind::InputNorm(0), SavedKind::FinalNorm, SavedKind::LmHead]);
    let mut tr_v = LoraTrainer::new(&mv, 5e-2, 0.0).unwrap();
    tr_v.step(&mut mv, &TOKENS, &mask).unwrap();
    let want_vl = logits(&mv, &TOKENS);
    let dir_vl = files::tmp_dir("m2s-vl-prefix");
    mv.adapter.as_ref().unwrap().save(&dir_vl).unwrap();

    let st = safetensors::SafeTensors::open(dir_vl.join("adapter_model.safetensors"), Device::Cpu).unwrap();
    let names: Vec<String> = st.names().map(str::to_string).collect();
    for want in [
        "base_model.model.model.language_model.layers.0.input_layernorm.weight",
        "base_model.model.model.language_model.norm.weight",
        "base_model.model.lm_head.weight",
    ] {
        assert!(names.iter().any(|n| n == want), "missing {want} in {names:?}");
    }
    let mut mv2 = build_vl_prefix_model(Device::Cpu);
    LoraAdapter::load_into(&dir_vl, &mut mv2).unwrap();
    assert_eq!(logits(&mv2, &TOKENS), want_vl, "VL prefix load_into GPU != CPU");

    // Fail-fast: LoraAdapter::load refuses modules_to_save before opening safetensors
    let dir_no_weights = files::tmp_dir("m2s-no-weights");
    std::fs::copy(dir_vl.join("adapter_config.json"), dir_no_weights.join("adapter_config.json")).unwrap();
    assert!(matches!(LoraAdapter::load(&dir_no_weights, &mv2), Err(Error::InvalidArgument(_))));

    // Duplicate saved tensor under both prefixes (model. and model.language_model.) -> Format error
    let base_ts: Vec<(String, Array)> = st.names().map(|n| (n.to_string(), st.get(n).unwrap())).collect();
    let try_vl = |tag: &str, ts: &[(String, Array)]| -> Error {
        let d = files::tmp_dir(tag);
        std::fs::copy(dir_vl.join("adapter_config.json"), d.join("adapter_config.json")).unwrap();
        let refs: Vec<(&str, &Array)> = ts.iter().map(|(n, a)| (n.as_str(), a)).collect();
        safetensors::save(d.join("adapter_model.safetensors"), &refs, &[]).unwrap();
        let mut mf = build_vl_prefix_model(Device::Cpu);
        LoraAdapter::load_into(&d, &mut mf).unwrap_err()
    };
    let mut dup_prefix = base_ts.clone();
    let norm_t = st.get("base_model.model.model.language_model.norm.weight").unwrap();
    dup_prefix.push(("base_model.model.model.norm.weight".into(), norm_t.clone()));
    assert!(matches!(try_vl("m2s-dup-prefix", &dup_prefix), Error::Format(_)));

    // Extra unexpected saved tensor (not in modules_to_save) -> Format error
    let mut extra_saved = base_ts.clone();
    extra_saved.push(("base_model.model.model.language_model.layers.1.input_layernorm.weight".into(), norm_t));
    assert!(matches!(try_vl("m2s-extra-saved", &extra_saved), Error::Format(_)));

    // 3. Biased lm_head and untied quantised lm_head are refused (Unsupported)
    let mut biased = build(Kind::Qwen2Bf16, Device::Cpu);
    if let Some(Linear::Dense { bias, .. }) = &mut biased.lm_head {
        *bias = Some(Array::scalar(0.0, Device::Cpu).unwrap().broadcast_to(&[V]).contiguous().astype(Dtype::BF16));
    }
    assert!(matches!(LoraAdapter::new(&biased, LoraConfig::default().with_lm_head()), Err(Error::Unsupported(_))));

    let mut qhead = build(Kind::Qwen2Bf16, Device::Cpu);
    if let Some(Linear::Dense { w, .. }) = &qhead.lm_head {
        let (wq, scales, biases) = quantize(w, 32, 4).unwrap();
        qhead.lm_head = Some(Linear::Quantized { wq, scales, biases, group: 32, bits: 4, bias: None });
    }
    assert!(matches!(LoraAdapter::new(&qhead, LoraConfig::default().with_lm_head()), Err(Error::Unsupported(_))));

    // 4. P1 guards: set_params_into rejects wrong-dtype model & install_into rejects wrong layer count
    //    without mutating the target model
    let m_bf16 = build(Kind::DenseBf16, Device::Cpu);
    let mut ad_bf16 = LoraAdapter::new(&m_bf16, LoraConfig::default().with_norms()).unwrap();
    let mut m_f32 = build(Kind::DenseF32, Device::Cpu);
    let f32_norm_before = bits(&m_f32.norm.weight);
    let lazy_p: Vec<Array> = ad_bf16.params().into_iter().map(|a| &a + &Array::scalar(0.0, Device::Cpu).unwrap()).collect();
    assert!(matches!(ad_bf16.set_params_into(lazy_p, &mut m_f32), Err(Error::InvalidArgument(_))));
    assert_eq!(bits(&m_f32.norm.weight), f32_norm_before, "failed set_params_into mutated target model");

    let m_2l = build(Kind::Qwen2Bf16, Device::Cpu);
    let ad_2l = LoraAdapter::new(&m_2l, LoraConfig { modules_to_save: vec!["norm".into()], ..LoraConfig::default() }).unwrap();
    let mut m_1l = build_one_layer_qwen2_bf16(Device::Cpu);
    let m1l_norm_before = bits(&m_1l.norm.weight);
    assert!(matches!(ad_2l.install_into(&mut m_1l), Err(Error::InvalidArgument(_))));
    assert_eq!(bits(&m_1l.norm.weight), m1l_norm_before, "failed install_into mutated target model");
}
