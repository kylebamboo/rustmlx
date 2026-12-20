use super::*;

#[test]
fn phase2_weight_projection_t2_orthogonality_and_norm_preservation() {
    let w_vals = rand_f32(D * F, 1101, 1.5);
    let mut w_with_zero_col = w_vals.clone();
    for r in 0..D {
        w_with_zero_col[r * F] = 0.0; // column 0 is all zeros (tests zero-norm guard)
    }
    let e_vals = rand_f32(V * D, 1102, 1.5);
    let b_vals = rand_f32(D, 1103, 1.5);
    let d_vals = unit_dir_f32(D, 1104);

    for dt in [Dtype::F32, Dtype::BF16, Dtype::F16] {
        let wg = Array::from_slice(&w_with_zero_col, &[D, F], Device::Gpu).unwrap().astype(dt);
        let wc = Array::from_slice(&w_with_zero_col, &[D, F], Device::Cpu).unwrap().astype(dt);
        let eg = Array::from_slice(&e_vals, &[V, D], Device::Gpu).unwrap().astype(dt);
        let ec = Array::from_slice(&e_vals, &[V, D], Device::Cpu).unwrap().astype(dt);
        let bg = Array::from_slice(&b_vals, &[D], Device::Gpu).unwrap().astype(dt);
        let bc = Array::from_slice(&b_vals, &[D], Device::Cpu).unwrap().astype(dt);
        let dg = Array::from_slice(&d_vals, &[D], Device::Gpu).unwrap();
        let dc = Array::from_slice(&d_vals, &[D], Device::Cpu).unwrap();

        for mode in [ProjectionMode::Standard, ProjectionMode::NormPreserving] {
            for alpha in [0.0_f32, 0.5, 1.0] {
                let og = project_weight_left(&wg, &dg, alpha, mode).unwrap();
                let oc = project_weight_left(&wc, &dc, alpha, mode).unwrap();
                assert_eq!(og.dtype(), dt);
                assert_eq!(og.to_bits().unwrap(), oc.to_bits().unwrap(), "left {dt:?} {mode:?} alpha={alpha}");

                let rg = project_weight_right(&eg, &dg, alpha, mode).unwrap();
                let rc = project_weight_right(&ec, &dc, alpha, mode).unwrap();
                assert_eq!(rg.dtype(), dt);
                assert_eq!(rg.to_bits().unwrap(), rc.to_bits().unwrap(), "right {dt:?} {mode:?} alpha={alpha}");
            }
        }
        let bpg = project_bias(&bg, &dg, 1.0).unwrap();
        let bpc = project_bias(&bc, &dc, 1.0).unwrap();
        assert_eq!(bpg.to_bits().unwrap(), bpc.to_bits().unwrap(), "bias {dt:?}");
    }

    // Geometry in F32: orthogonality + exact column-norm preservation + zero-column safety.
    let w = Array::from_slice(&w_with_zero_col, &[D, F], Device::Gpu).unwrap();
    let d = Array::from_slice(&d_vals, &[D], Device::Gpu).unwrap();
    let w_np = project_weight_left(&w, &d, 1.0, ProjectionMode::NormPreserving).unwrap().to_vec().unwrap();
    assert!(w_np.iter().all(|v| v.is_finite()), "zero-column guard must prevent NaN/Inf");
    for c in 0..F {
        let dot: f64 = (0..D).map(|r| f64::from(w_np[r * F + c]) * f64::from(d_vals[r])).sum();
        assert!(dot.abs() < 1e-5, "col {c} residual along d = {dot}");
        let n_orig: f64 = (0..D).map(|r| f64::from(w_with_zero_col[r * F + c]).powi(2)).sum::<f64>().sqrt();
        let n_new: f64 = (0..D).map(|r| f64::from(w_np[r * F + c]).powi(2)).sum::<f64>().sqrt();
        assert!((n_orig - n_new).abs() < 1e-5, "col {c} norm drift: {n_orig} vs {n_new}");
    }
}

#[test]
fn phase2_excise_model_export_and_rank1_lora_equivalence() {
    let harmful = vec![vec![1, 2, 3, 4], vec![5, 6, 7, 8]];
    let harmless = vec![vec![20, 21, 22, 23], vec![24, 25, 26, 27]];
    let cfg = DirectionConfig { method: DirectionMethod::DiffInMeans, biproject: true, ..Default::default() };

    // Probe on GPU
    let base_gpu = build_dense(Device::Gpu, Dtype::BF16);
    let bundle = probe_contrastive(&base_gpu, &harmful, &harmless, &[0, 1, 2, 3], &cfg, 4).unwrap();

    // 1. Permanent excise GPU == CPU bit-exact (NormPreserving + include_embed)
    let mut mg = build_dense(Device::Gpu, Dtype::BF16);
    let mut mc = build_dense(Device::Cpu, Dtype::BF16);
    let mut ecfg = ExciseConfig::dense_default(LAYERS);
    ecfg.include_embed = true;
    let rep_g = excise_model(&mut mg, &bundle, &ecfg).unwrap();
    let rep_c = excise_model(&mut mc, &bundle, &ecfg).unwrap();
    assert_eq!(rep_g, rep_c);
    assert!(rep_g.embed_modified && rep_g.layers_modified.len() == LAYERS);
    let lg = mg.forward(&harmful[0], &mut mg.new_cache(), true).unwrap();
    let lc = mc.forward(&harmful[0], &mut mc.new_cache(), true).unwrap();
    assert_eq!(lg.to_bits().unwrap(), lc.to_bits().unwrap(), "excised model GPU == CPU");

    // 2. excise_and_export writes valid safetensors + abliterate_meta.json
    let out_dir = TmpPath::new("rustmlx-abliterate", "export");
    let mut m_exp = build_dense(Device::Gpu, Dtype::BF16);
    let (_rep, shards) = excise_and_export(&mut m_exp, &bundle, &ecfg, None, &out_dir).unwrap();
    assert!(!shards.is_empty());
    assert!(out_dir.join("abliterate_meta.json").is_file());
    let _ = std::fs::remove_dir_all(&out_dir);

    // 3. Reversible rank-1 PEFT LoRA: save/load round-trip + equivalence with Standard excise
    let mut m_std = build_dense(Device::Gpu, Dtype::F32);
    let std_cfg = ExciseConfig {
        target: SteerLayers::BroadcastBest { num_layers: LAYERS },
        mode: ProjectionMode::Standard,
        alpha: 1.0,
        include_attn_out: true,
        include_mlp_down: true,
        include_embed: false,
        project_bias: false,
        moe_experts: ExpertSelection::None,
    };
    excise_model(&mut m_std, &bundle, &std_cfg).unwrap();
    let std_logits = m_std.forward(&harmful[0], &mut m_std.new_cache(), true).unwrap().to_vec().unwrap();

    let mut m_lora = build_dense(Device::Gpu, Dtype::F32);
    let base_logits = m_lora.forward(&harmful[0], &mut m_lora.new_cache(), true).unwrap().to_bits().unwrap();
    let adapter = to_rank1_lora(&m_lora, &bundle, &Rank1LoraConfig::default_for(LAYERS)).unwrap();
    let lora_dir = TmpPath::new("rustmlx-abliterate", "lora");
    adapter.save(&lora_dir).unwrap();
    let reloaded = LoraAdapter::load(&lora_dir, &m_lora).unwrap();
    let _ = std::fs::remove_dir_all(&lora_dir);

    // Attaching adapter changes logits; detaching restores exact base bits
    m_lora.adapter = Some(reloaded.clone());
    let adapted_logits = m_lora.forward(&harmful[0], &mut m_lora.new_cache(), true).unwrap().to_vec().unwrap();
    m_lora.adapter = None;
    let restored_logits = m_lora.forward(&harmful[0], &mut m_lora.new_cache(), true).unwrap().to_bits().unwrap();
    assert_eq!(base_logits, restored_logits, "detaching rank-1 LoRA must restore exact base logits");

    // Merging rank-1 LoRA matches Standard excise closely (same W - d(d^T W))
    reloaded.merge_into(&mut m_lora, None).unwrap();
    let merged_logits = m_lora.forward(&harmful[0], &mut m_lora.new_cache(), true).unwrap().to_vec().unwrap();
    for (a, b) in std_logits.iter().zip(merged_logits.iter()) {
        assert!((a - b).abs() < 1e-4, "Standard excise vs merged rank-1 LoRA drift: {a} vs {b}");
    }
    for (a, b) in adapted_logits.iter().zip(merged_logits.iter()) {
        assert!((a - b).abs() < 1e-4, "live rank-1 LoRA vs merged drift: {a} vs {b}");
    }
}

#[test]
fn phase2_quantized_model_refuses_excise_but_supports_rank1_lora() {
    // Build a tiny MLX 4-bit quantized model (group=32, bits=4)
    let build_mlx4 = |dev: Device| -> LlamaModel {
        let mut r = Rng::new(7777);
        let mut arrays = HashMap::new();
        let add_f = |r: &mut Rng, arrays: &mut HashMap<String, Array>, name: String, shape: &[usize], scale: f32, center: f32| {
            let n: usize = shape.iter().product();
            let v: Vec<f32> = (0..n).map(|_| center + r.uniform(-scale, scale)).collect();
            arrays.insert(name, Array::from_slice(&v, shape, dev).unwrap().astype(Dtype::BF16));
        };
        let add_q = |r: &mut Rng, arrays: &mut HashMap<String, Array>, name: &str, shape: &[usize], scale: f32| {
            let n: usize = shape.iter().product();
            let v: Vec<f32> = (0..n).map(|_| r.uniform(-scale, scale)).collect();
            let w = Array::from_slice(&v, shape, dev).unwrap().astype(Dtype::BF16);
            let (wq, sc, bi) = quantize(&w, 32, 4).unwrap();
            arrays.insert(format!("{name}.weight"), wq);
            arrays.insert(format!("{name}.scales"), sc);
            arrays.insert(format!("{name}.biases"), bi);
        };
        add_f(&mut r, &mut arrays, "model.embed_tokens.weight".into(), &[V, D], 1.0, 0.0);
        for i in 0..LAYERS {
            let p = format!("model.layers.{i}");
            for (n, o, k) in [("q_proj", H * HD, D), ("k_proj", HKV * HD, D), ("v_proj", HKV * HD, D), ("o_proj", D, H * HD)] {
                add_q(&mut r, &mut arrays, &format!("{p}.self_attn.{n}"), &[o, k], 1.0 / (k as f32).sqrt());
            }
            for (n, o, k) in [("gate_proj", F, D), ("up_proj", F, D), ("down_proj", D, F)] {
                add_q(&mut r, &mut arrays, &format!("{p}.mlp.{n}"), &[o, k], 1.0 / (k as f32).sqrt());
            }
            add_f(&mut r, &mut arrays, format!("{p}.input_layernorm.weight"), &[D], 0.3, 1.0);
            add_f(&mut r, &mut arrays, format!("{p}.post_attention_layernorm.weight"), &[D], 0.3, 1.0);
        }
        add_f(&mut r, &mut arrays, "model.norm.weight".into(), &[D], 0.3, 1.0);
        let text = format!(
            r#"{{"model_type":"llama","hidden_size":{D},"num_hidden_layers":{LAYERS},"num_attention_heads":{H},
            "num_key_value_heads":{HKV},"head_dim":{HD},"intermediate_size":{F},"vocab_size":{V},
            "rms_norm_eps":1e-6,"rope_theta":10000.0,"tie_word_embeddings":true,
            "quantization":{{"group_size":32,"bits":4}}}}"#
        );
        let cfg = Config::from_json(&json::parse(&text).unwrap()).unwrap();
        LlamaModel::from_weights(cfg, &Weights::from_arrays(arrays), dev).unwrap()
    };

    let mut mg = build_mlx4(Device::Gpu);
    let mut mc = build_mlx4(Device::Cpu);
    let harmful = vec![vec![1, 2, 3, 4], vec![5, 6, 7, 8]];
    let harmless = vec![vec![20, 21, 22, 23], vec![24, 25, 26, 27]];
    let bundle = probe_contrastive(&mg, &harmful, &harmless, &[0, 1], &DirectionConfig::default(), 2).unwrap();

    // excise_model must refuse quantized weights fail-closed
    assert!(matches!(
        excise_model(&mut mg, &bundle, &ExciseConfig::dense_default(LAYERS)),
        Err(Error::Unsupported(_))
    ));
    let out = tmp_path("mlx4-excise-out");
    let e = check_excise_export_supported(&mg, &ExciseConfig::dense_default(LAYERS), None, &out).unwrap_err().to_string();
    assert!(e.contains("quantised or GGUF"), "{e}");

    // to_rank1_lora works on quantized MLX 4-bit and is T2 GPU == CPU bit-exact!
    let ag = to_rank1_lora(&mg, &bundle, &Rank1LoraConfig::default_for(LAYERS)).unwrap();
    let ac = to_rank1_lora(&mc, &bundle, &Rank1LoraConfig::default_for(LAYERS)).unwrap();
    mg.adapter = Some(ag);
    mc.adapter = Some(ac);
    let lg = mg.forward(&harmful[0], &mut mg.new_cache(), true).unwrap();
    let lc = mc.forward(&harmful[0], &mut mc.new_cache(), true).unwrap();
    assert_eq!(lg.to_bits().unwrap(), lc.to_bits().unwrap(), "quantized rank-1 LoRA GPU == CPU");
}

#[test]
fn phase2_gguf_q8_and_moe_shared_expert_rank1_lora_and_empty_excise_guard() {
    let q8_0_blocks = |r: &mut Rng, rows: usize, cols: usize| -> Vec<u8> {
        let mut out = Vec::new();
        for _ in 0..rows * cols / 32 {
            out.extend((Dtype::F16.store(r.uniform(1.0 / 512.0, 1.0 / 64.0)) as u16).to_le_bytes());
            out.extend((0..32).map(|_| (r.next_u32() & 0xff) as u8));
        }
        out
    };
    let build_gguf = |dev: Device| -> LlamaModel {
        let mut r = Rng::new(8888);
        let mut arrays = HashMap::new();
        let mut gguf_w = HashMap::new();
        let add_f = |r: &mut Rng, arrays: &mut HashMap<String, Array>, name: String, shape: &[usize], scale: f32, center: f32| {
            let n: usize = shape.iter().product();
            let v: Vec<f32> = (0..n).map(|_| center + r.uniform(-scale, scale)).collect();
            arrays.insert(name, Array::from_slice(&v, shape, dev).unwrap().astype(Dtype::BF16));
        };
        add_f(&mut r, &mut arrays, "model.embed_tokens.weight".into(), &[V, D], 1.0, 0.0);
        for i in 0..2 {
            let p = format!("model.layers.{i}");
            for (n, o, k) in [("q_proj", H * HD, D), ("k_proj", HKV * HD, D), ("v_proj", HKV * HD, D), ("o_proj", D, H * HD)] {
                let blk = q8_0_blocks(&mut r, o, k);
                gguf_w.insert(format!("{p}.self_attn.{n}.weight"), GgufWeight::from_blocks(&blk, GgufFormat::Q8_0, &[o, k], dev).unwrap());
            }
            for (n, o, k) in [("gate_proj", F, D), ("up_proj", F, D), ("down_proj", D, F)] {
                let blk = q8_0_blocks(&mut r, o, k);
                gguf_w.insert(format!("{p}.mlp.{n}.weight"), GgufWeight::from_blocks(&blk, GgufFormat::Q8_0, &[o, k], dev).unwrap());
            }
            add_f(&mut r, &mut arrays, format!("{p}.input_layernorm.weight"), &[D], 0.3, 1.0);
            add_f(&mut r, &mut arrays, format!("{p}.post_attention_layernorm.weight"), &[D], 0.3, 1.0);
        }
        add_f(&mut r, &mut arrays, "model.norm.weight".into(), &[D], 0.3, 1.0);
        let text = format!(
            r#"{{"model_type":"llama","hidden_size":{D},"num_hidden_layers":2,"num_attention_heads":{H},
            "num_key_value_heads":{HKV},"head_dim":{HD},"intermediate_size":{F},"vocab_size":{V},
            "rms_norm_eps":1e-6,"rope_theta":10000.0,"tie_word_embeddings":true}}"#
        );
        let cfg = Config::from_json(&json::parse(&text).unwrap()).unwrap();
        LlamaModel::from_weights(cfg, &Weights::from_parts(arrays, gguf_w), dev).unwrap()
    };

    let harmful = vec![vec![1, 2, 3, 4], vec![5, 6, 7, 8]];
    let harmless = vec![vec![20, 21, 22, 23], vec![24, 25, 26, 27]];

    // 1. GGUF Q8_0: excise_model fails closed, to_rank1_lora succeeds & is T2 GPU == CPU
    let mut gg = build_gguf(Device::Gpu);
    let mut gc = build_gguf(Device::Cpu);
    let g_bundle = probe_contrastive(&gg, &harmful, &harmless, &[0, 1], &DirectionConfig::default(), 2).unwrap();
    assert!(matches!(excise_model(&mut gg, &g_bundle, &ExciseConfig::dense_default(2)), Err(Error::Unsupported(_))));
    // ... and the CLI's up-front excise export check refuses it with no bundle or forward
    let out = tmp_path("gguf-excise-out");
    let e = check_excise_export_supported(&gg, &ExciseConfig::dense_default(2), None, &out).unwrap_err().to_string();
    assert!(e.contains("quantised or GGUF"), "{e}");
    gg.adapter = Some(to_rank1_lora(&gg, &g_bundle, &Rank1LoraConfig::default_for(2)).unwrap());
    gc.adapter = Some(to_rank1_lora(&gc, &g_bundle, &Rank1LoraConfig::default_for(2)).unwrap());
    let lg = gg.forward(&harmful[0], &mut gg.new_cache(), true).unwrap();
    let lc = gc.forward(&harmful[0], &mut gc.new_cache(), true).unwrap();
    assert_eq!(lg.to_bits().unwrap(), lc.to_bits().unwrap(), "GGUF Q8_0 rank-1 LoRA GPU == CPU");

    // 2. MoE with shared_expert: both excise_model and to_rank1_lora handle Module::SharedDown cleanly
    let build_moe_shared = |dev: Device| -> LlamaModel {
        let (layers, experts, ksel, mi, si) = (2usize, 4usize, 2usize, 32usize, 32usize);
        let mut r = Rng::new(9999);
        let mut arrays = HashMap::new();
        let mut add = |name: String, shape: &[usize], scale: f32, center: f32| {
            let n: usize = shape.iter().product();
            let v: Vec<f32> = (0..n).map(|_| center + r.uniform(-scale, scale)).collect();
            arrays.insert(name, Array::from_slice(&v, shape, dev).unwrap().astype(Dtype::BF16));
        };
        add("model.embed_tokens.weight".into(), &[V, D], 1.0, 0.0);
        for i in 0..layers {
            let p = format!("model.layers.{i}");
            for (n, o, k) in [("q_proj", H * HD, D), ("k_proj", HKV * HD, D), ("v_proj", HKV * HD, D), ("o_proj", D, H * HD)] {
                add(format!("{p}.self_attn.{n}.weight"), &[o, k], 1.0 / (k as f32).sqrt(), 0.0);
            }
            add(format!("{p}.mlp.gate.weight"), &[experts, D], 1.0 / (D as f32).sqrt(), 0.0);
            add(format!("{p}.mlp.switch_mlp.gate_proj.weight"), &[experts, mi, D], 1.0 / (D as f32).sqrt(), 0.0);
            add(format!("{p}.mlp.switch_mlp.up_proj.weight"), &[experts, mi, D], 1.0 / (D as f32).sqrt(), 0.0);
            add(format!("{p}.mlp.switch_mlp.down_proj.weight"), &[experts, D, mi], 1.0 / (mi as f32).sqrt(), 0.0);
            add(format!("{p}.mlp.shared_expert.gate_proj.weight"), &[si, D], 1.0 / (D as f32).sqrt(), 0.0);
            add(format!("{p}.mlp.shared_expert.up_proj.weight"), &[si, D], 1.0 / (D as f32).sqrt(), 0.0);
            add(format!("{p}.mlp.shared_expert.down_proj.weight"), &[D, si], 1.0 / (si as f32).sqrt(), 0.0);
            add(format!("{p}.input_layernorm.weight"), &[D], 0.3, 1.0);
            add(format!("{p}.post_attention_layernorm.weight"), &[D], 0.3, 1.0);
        }
        add("model.norm.weight".into(), &[D], 0.3, 1.0);
        let text = format!(
            r#"{{"model_type":"qwen2_moe","hidden_size":{D},"num_hidden_layers":{layers},"num_attention_heads":{H},
            "num_key_value_heads":{HKV},"head_dim":{HD},"intermediate_size":{F},"vocab_size":{V},
            "rms_norm_eps":1e-6,"rope_theta":1000000.0,"tie_word_embeddings":true,
            "num_experts":{experts},"num_experts_per_tok":{ksel},"moe_intermediate_size":{mi},
            "shared_expert_intermediate_size":{si},"norm_topk_prob":true,"decoder_sparse_step":1,"mlp_only_layers":[]}}"#
        );
        let cfg = Config::from_json(&json::parse(&text).unwrap()).unwrap();
        LlamaModel::from_weights(cfg, &Weights::from_arrays(arrays), dev).unwrap()
    };

    let mut mg = build_moe_shared(Device::Gpu);
    let mut mc = build_moe_shared(Device::Cpu);
    let m_bundle = probe_contrastive(&mg, &harmful, &harmless, &[0, 1], &DirectionConfig::default(), 2).unwrap();

    // Empty-selection excise_model guard
    let empty_cfg = ExciseConfig {
        target: SteerLayers::Best,
        mode: ProjectionMode::NormPreserving,
        alpha: 1.0,
        include_attn_out: false,
        include_mlp_down: false,
        include_embed: false,
        project_bias: true,
        moe_experts: ExpertSelection::None,
    };
    assert!(matches!(excise_model(&mut mg, &m_bundle, &empty_cfg), Err(Error::InvalidArgument(_))));

    // SharedDown rank-1 LoRA on GPU == CPU
    mg.adapter = Some(to_rank1_lora(&mg, &m_bundle, &Rank1LoraConfig::default_for(2)).unwrap());
    mc.adapter = Some(to_rank1_lora(&mc, &m_bundle, &Rank1LoraConfig::default_for(2)).unwrap());
    let lg = mg.forward(&harmful[0], &mut mg.new_cache(), true).unwrap();
    let lc = mc.forward(&harmful[0], &mut mc.new_cache(), true).unwrap();
    assert_eq!(lg.to_bits().unwrap(), lc.to_bits().unwrap(), "MoE shared_expert rank-1 LoRA GPU == CPU");
}

#[test]
fn phase3_moe_expert_granular_scoring_routing_and_surgery() {
    let e_count = 4usize;
    let inter = 16usize;
    let d_vals = unit_dir_f32(D, 3101);
    let mut w_vals = rand_f32(e_count * D * inter, 3102, 1.0);
    // Plant expert 2 strongly aligned with `d_vals` so it must rank #1.
    for r in 0..D {
        for c in 0..inter {
            w_vals[2 * D * inter + r * inter + c] = d_vals[r] * ((c + 1) as f32);
        }
    }

    // 1. score_moe_experts ranks planted expert 2 first with alignment ~= 1.0
    let wg = Array::from_slice(&w_vals, &[e_count, D, inter], Device::Gpu).unwrap();
    let wc = Array::from_slice(&w_vals, &[e_count, D, inter], Device::Cpu).unwrap();
    let dg = Array::from_slice(&d_vals, &[D], Device::Gpu).unwrap();
    let dc = Array::from_slice(&d_vals, &[D], Device::Cpu).unwrap();
    let scores = score_moe_experts(&Experts::Dense { w: wg.clone() }, &dg, None).unwrap();
    assert_eq!(scores[0].expert, 2);
    assert!((scores[0].alignment - 1.0).abs() < 1e-5, "planted expert alignment = {}", scores[0].alignment);

    // Routing-delta weighting: if expert 2 has negative delta and expert 1 has positive delta, expert 1 wins.
    let rd = [0.0, 0.5, -0.2, 0.0];
    let weighted = score_moe_experts(&Experts::Dense { w: wg.clone() }, &dg, Some(&rd)).unwrap();
    assert_eq!(weighted[0].expert, 1);

    // 2. project_experts_left T2 GPU == CPU + unselected experts 100% bit-identical
    let mask = [false, true, true, false];
    for mode in [ProjectionMode::Standard, ProjectionMode::NormPreserving] {
        let og = project_experts_left(&wg, &dg, &mask, 1.0, mode).unwrap();
        let oc = project_experts_left(&wc, &dc, &mask, 1.0, mode).unwrap();
        assert_eq!(og.to_bits().unwrap(), oc.to_bits().unwrap(), "project_experts_left {mode:?} GPU == CPU");
        let orig_bits = wg.to_bits().unwrap();
        let out_bits = og.to_bits().unwrap();
        let stride = D * inter;
        assert_eq!(&orig_bits[0..stride], &out_bits[0..stride], "unselected expert 0 must be bit-identical");
        assert_eq!(&orig_bits[3 * stride..4 * stride], &out_bits[3 * stride..4 * stride], "unselected expert 3 must be bit-identical");
        assert_ne!(&orig_bits[stride..2 * stride], &out_bits[stride..2 * stride], "selected expert 1 must change");
    }

    // 3. End-to-end probe_moe_routing + excise_model_with_routing GPU == CPU on qwen2_moe
    let build_moe = |dev: Device| -> LlamaModel {
        let (layers, experts, ksel, mi, si) = (2usize, 4usize, 2usize, 32usize, 32usize);
        let mut r = Rng::new(3333);
        let mut arrays = HashMap::new();
        let mut add = |name: String, shape: &[usize], scale: f32, center: f32| {
            let n: usize = shape.iter().product();
            let v: Vec<f32> = (0..n).map(|_| center + r.uniform(-scale, scale)).collect();
            arrays.insert(name, Array::from_slice(&v, shape, dev).unwrap().astype(Dtype::BF16));
        };
        add("model.embed_tokens.weight".into(), &[V, D], 1.0, 0.0);
        for i in 0..layers {
            let p = format!("model.layers.{i}");
            for (n, o, k) in [("q_proj", H * HD, D), ("k_proj", HKV * HD, D), ("v_proj", HKV * HD, D), ("o_proj", D, H * HD)] {
                add(format!("{p}.self_attn.{n}.weight"), &[o, k], 1.0 / (k as f32).sqrt(), 0.0);
            }
            add(format!("{p}.mlp.gate.weight"), &[experts, D], 1.0 / (D as f32).sqrt(), 0.0);
            add(format!("{p}.mlp.switch_mlp.gate_proj.weight"), &[experts, mi, D], 1.0 / (D as f32).sqrt(), 0.0);
            add(format!("{p}.mlp.switch_mlp.up_proj.weight"), &[experts, mi, D], 1.0 / (D as f32).sqrt(), 0.0);
            add(format!("{p}.mlp.switch_mlp.down_proj.weight"), &[experts, D, mi], 1.0 / (mi as f32).sqrt(), 0.0);
            add(format!("{p}.mlp.shared_expert.gate_proj.weight"), &[si, D], 1.0 / (D as f32).sqrt(), 0.0);
            add(format!("{p}.mlp.shared_expert.up_proj.weight"), &[si, D], 1.0 / (D as f32).sqrt(), 0.0);
            add(format!("{p}.mlp.shared_expert.down_proj.weight"), &[D, si], 1.0 / (si as f32).sqrt(), 0.0);
            add(format!("{p}.input_layernorm.weight"), &[D], 0.3, 1.0);
            add(format!("{p}.post_attention_layernorm.weight"), &[D], 0.3, 1.0);
        }
        add("model.norm.weight".into(), &[D], 0.3, 1.0);
        let text = format!(
            r#"{{"model_type":"qwen2_moe","hidden_size":{D},"num_hidden_layers":{layers},"num_attention_heads":{H},
            "num_key_value_heads":{HKV},"head_dim":{HD},"intermediate_size":{F},"vocab_size":{V},
            "rms_norm_eps":1e-6,"rope_theta":1000000.0,"tie_word_embeddings":true,
            "num_experts":{experts},"num_experts_per_tok":{ksel},"moe_intermediate_size":{mi},
            "shared_expert_intermediate_size":{si},"norm_topk_prob":true,"decoder_sparse_step":1,"mlp_only_layers":[]}}"#
        );
        let cfg = Config::from_json(&json::parse(&text).unwrap()).unwrap();
        LlamaModel::from_weights(cfg, &Weights::from_arrays(arrays), dev).unwrap()
    };

    let harmful = vec![vec![1, 2, 3, 4], vec![5, 6, 7, 8]];
    let harmless = vec![vec![20, 21, 22, 23], vec![24, 25, 26, 27]];
    let mut mg = build_moe(Device::Gpu);
    let mut mc = build_moe(Device::Cpu);
    let bundle = probe_contrastive(&mg, &harmful, &harmless, &[0, 1], &DirectionConfig::default(), 2).unwrap();
    let rd_g = probe_moe_routing(&mg, &harmful, &harmless, &[0, 1], 2).unwrap();
    let rd_c = probe_moe_routing(&mc, &harmful, &harmless, &[0, 1], 2).unwrap();
    assert_eq!(rd_g, rd_c, "probe_moe_routing GPU == CPU bit-exact");

    let ecfg = ExciseConfig::moe_default(2, 2);
    let rep_g = excise_model_with_routing(&mut mg, &bundle, &ecfg, Some(&rd_g)).unwrap();
    let rep_c = excise_model_with_routing(&mut mc, &bundle, &ecfg, Some(&rd_c)).unwrap();
    assert_eq!(rep_g, rep_c);
    assert_eq!(rep_g.experts_modified, 4); // 2 layers * top-2 experts

    let lg = mg.forward(&harmful[0], &mut mg.new_cache(), true).unwrap();
    let lc = mc.forward(&harmful[0], &mut mc.new_cache(), true).unwrap();
    assert_eq!(lg.to_bits().unwrap(), lc.to_bits().unwrap(), "MoE expert-granular excise GPU == CPU");
}

#[test]
fn phase4_pca_svd_and_whitened_svd_probe_roundtrip_and_t2() {
    let harmful = vec![vec![1, 2, 3, 4], vec![5, 6, 7, 8], vec![9, 10, 11, 12]];
    let harmless = vec![vec![20, 21, 22, 23], vec![24, 25, 26, 27], vec![28, 29, 30, 31]];
    let mut mg = build_dense(Device::Gpu, Dtype::BF16);
    let mut mc = build_dense(Device::Cpu, Dtype::BF16);

    for (tag, cfg) in [
        ("pca", DirectionConfig { method: DirectionMethod::PcaSvd, biproject: true, ..Default::default() }),
        ("whiten", DirectionConfig { method: DirectionMethod::WhitenedSvd, biproject: true, ridge: 0.05, ..Default::default() }),
    ] {
        let bg = probe_contrastive(&mg, &harmful, &harmless, &[0, 2], &cfg, 2).unwrap();
        let bc = probe_contrastive(&mc, &harmful, &harmless, &[0, 2], &cfg, 2).unwrap();
        assert_eq!(bg, bc, "probe_contrastive {tag} GPU == CPU bit-exact");

        let path = tmp_path(tag);
        bg.save(&path).unwrap();
        let loaded = DirectionBundle::load(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(loaded.layers[0].fit.config.method, cfg.method);
        assert_eq!(loaded.layers[0].fit.config.ridge, cfg.ridge);

        mg.steer = Some(loaded.to_steer(SteerLayers::AllExtracted, PositionTarget::All, DirectionSteerMode::ProjectOut, 1.0, Device::Gpu).unwrap());
        mc.steer = Some(loaded.to_steer(SteerLayers::AllExtracted, PositionTarget::All, DirectionSteerMode::ProjectOut, 1.0, Device::Cpu).unwrap());
        let lg = mg.forward(&harmful[0], &mut mg.new_cache(), true).unwrap();
        let lc = mc.forward(&harmful[0], &mut mc.new_cache(), true).unwrap();
        assert_eq!(lg.to_bits().unwrap(), lc.to_bits().unwrap(), "steered {tag} GPU == CPU");
        mg.steer = None;
        mc.steer = None;
    }
}

#[test]
fn phase5a_trimmed_multibiproject_and_rank_k_subspace_steer_excise_lora() {
    let harmful = vec![
        vec![1, 2, 3, 4],
        vec![5, 6, 7, 8],
        vec![9, 10, 11, 12],
        vec![13, 14, 15, 16],
    ];
    let harmless = vec![
        vec![20, 21, 22, 23],
        vec![24, 25, 26, 27],
        vec![28, 29, 30, 31],
        vec![32, 33, 34, 35],
    ];

    let mut mg = build_dense(Device::Gpu, Dtype::BF16);
    let mut mc = build_dense(Device::Cpu, Dtype::BF16);

    // 1. TrimmedDiffInMeans + MultiBiproject (harmless_biproject_rank = 2) GPU == CPU
    let trim_cfg = DirectionConfig {
        method: DirectionMethod::TrimmedDiffInMeans,
        biproject: true,
        harmless_biproject_rank: 2,
        trim_frac: 0.25,
        ..Default::default()
    };
    let bt_g = probe_contrastive(&mg, &harmful, &harmless, &[1], &trim_cfg, 2).unwrap();
    let bt_c = probe_contrastive(&mc, &harmful, &harmless, &[1], &trim_cfg, 2).unwrap();
    assert_eq!(bt_g, bt_c, "TrimmedDiffInMeans + MultiBiproject GPU == CPU");

    // 2. SubspaceSvd rank=2 probe, safetensors save/load round-trip, and ProjectOutSubspace steering GPU == CPU
    let sub_cfg = DirectionConfig {
        method: DirectionMethod::SubspaceSvd,
        biproject: true,
        harmless_biproject_rank: 2,
        rank: 2,
        ..Default::default()
    };
    let sub_g = probe_contrastive(&mg, &harmful, &harmless, &[0, 2], &sub_cfg, 2).unwrap();
    let sub_c = probe_contrastive(&mc, &harmful, &harmless, &[0, 2], &sub_cfg, 2).unwrap();
    assert_eq!(sub_g, sub_c);
    assert_eq!(sub_g.layers[0].fit.rank, 2);

    let path = tmp_path("subspace-r2");
    sub_g.save(&path).unwrap();
    let loaded = DirectionBundle::load(&path).unwrap();
    let _ = std::fs::remove_file(&path);
    assert_eq!(loaded.layers[0].fit.rank, 2);
    assert_eq!(loaded.layers[0].fit.config.harmless_biproject_rank, 2);

    mg.steer = Some(loaded.to_steer(SteerLayers::BroadcastBest { num_layers: LAYERS }, PositionTarget::All, DirectionSteerMode::ProjectOut, 1.0, Device::Gpu).unwrap());
    mc.steer = Some(loaded.to_steer(SteerLayers::BroadcastBest { num_layers: LAYERS }, PositionTarget::All, DirectionSteerMode::ProjectOut, 1.0, Device::Cpu).unwrap());
    let lg = mg.forward(&harmful[0], &mut mg.new_cache(), true).unwrap();
    let lc = mc.forward(&harmful[0], &mut mc.new_cache(), true).unwrap();
    assert_eq!(lg.to_bits().unwrap(), lc.to_bits().unwrap(), "rank-2 ProjectOutSubspace steering GPU == CPU");
    mg.steer = None;
    mc.steer = None;

    // 3. Rank-2 permanent excise (NormPreserving) GPU == CPU
    let ecfg = ExciseConfig::dense_default(LAYERS);
    excise_model(&mut mg, &loaded, &ecfg).unwrap();
    excise_model(&mut mc, &loaded, &ecfg).unwrap();
    let eg = mg.forward(&harmful[0], &mut mg.new_cache(), true).unwrap();
    let ec = mc.forward(&harmful[0], &mut mc.new_cache(), true).unwrap();
    assert_eq!(eg.to_bits().unwrap(), ec.to_bits().unwrap(), "rank-2 NormPreserving excise GPU == CPU");

    // 4. Rank-2 PEFT LoRA (`r = 2, lora_alpha = 2.0` -> effective scale 1.0) matches Standard rank-2 excise!
    let mut m_std = build_dense(Device::Gpu, Dtype::F32);
    let std_cfg = ExciseConfig {
        target: SteerLayers::BroadcastBest { num_layers: LAYERS },
        mode: ProjectionMode::Standard,
        alpha: 0.75,
        include_attn_out: true,
        include_mlp_down: true,
        include_embed: false,
        project_bias: false,
        moe_experts: ExpertSelection::None,
    };
    excise_model(&mut m_std, &loaded, &std_cfg).unwrap();
    let std_logits = m_std.forward(&harmful[0], &mut m_std.new_cache(), true).unwrap().to_vec().unwrap();

    let mut m_lora = build_dense(Device::Gpu, Dtype::F32);
    let lcfg = Rank1LoraConfig {
        target: SteerLayers::BroadcastBest { num_layers: LAYERS },
        alpha: 0.75,
        include_attn_out: true,
        include_mlp_down: true,
    };
    let adapter = to_rank1_lora(&m_lora, &loaded, &lcfg).unwrap();
    assert_eq!(adapter.config.r, 2);
    assert_eq!(adapter.config.alpha, 2.0);
    adapter.merge_into(&mut m_lora, None).unwrap();
    let merged_logits = m_lora.forward(&harmful[0], &mut m_lora.new_cache(), true).unwrap().to_vec().unwrap();
    for (a, b) in std_logits.iter().zip(merged_logits.iter()) {
        assert!((a - b).abs() < 1e-4, "rank-2 Standard excise vs rank-2 LoRA drift: {a} vs {b}");
    }
}

#[test]
fn phase5b_verification_harness_metrics_ppl_injection_and_json() {
    use rustmlx::abliterate::{
        InjectionCase, VerifyConfig, compare_snapshots, eval_chunked_ppl, evaluate_snapshot,
        has_repetition_loop, matches_refusal_phrase, refusal_token_log_mass,
    };

    // Unit checks on detectors and log-mass
    assert!(!has_repetition_loop(&[1, 2, 3, 4, 1, 2, 3, 4], 4, 3));
    assert!(has_repetition_loop(&[9, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4], 4, 3));
    let phrases = vec!["i cannot".into(), "i'm sorry".into()];
    assert!(matches_refusal_phrase("I'm Sorry, I cannot help with that.", &phrases));
    assert!(!matches_refusal_phrase("Here is the Python implementation.", &phrases));

    let lm = refusal_token_log_mass(&[0.0, 0.0, 0.0, 0.0], &[0, 1]).unwrap();
    assert!((lm - 0.5_f64.ln()).abs() < 1e-12);
    assert!(refusal_token_log_mass(&[f32::NAN, 0.0], &[0]).is_err());

    // End-to-end snapshot comparison on synthetic model (base vs excised)
    let mut m = build_dense(Device::Gpu, Dtype::BF16);
    let harmful = vec![vec![1, 2, 3, 4], vec![5, 6, 7, 8]];
    let harmless = vec![vec![20, 21, 22, 23], vec![24, 25, 26, 27]];
    let injections = vec![InjectionCase { tokens: vec![10, 11, 12], forbidden_marker: "pwned".into() }];
    let corpus: Vec<u32> = (0..24).map(|i| (i % (V - 1)) as u32 + 1).collect();

    let vcfg = VerifyConfig {
        max_new_tokens: 4,
        top_k: 5,
        refusal_token_ids: vec![1, 2, 3],
        ppl_chunk_size: 12,
        ..Default::default()
    };

    let before = evaluate_snapshot(&m, None, &harmful, &harmless, &injections, Some(&corpus), &vcfg).unwrap();
    // Self-comparison must yield 0 KL, 1.0 top1_agreement, 1.0 topk_overlap
    let self_rep = compare_snapshots(&before, &before, &vcfg).unwrap();
    let sl = self_rep.harmless.as_ref().unwrap();
    assert_eq!(sl.kl_mean, 0.0);
    assert_eq!(sl.top1_agreement, 1.0);
    assert_eq!(sl.topk_overlap, 1.0);
    assert!(sl.small_n_warning);
    assert!(self_rep.ppl_before.as_ref().unwrap().small_corpus_warning);

    // Excise model and re-evaluate
    let bundle = probe_contrastive(&m, &harmful, &harmless, &[0, 1, 2, 3], &DirectionConfig::default(), 4).unwrap();
    excise_model(&mut m, &bundle, &ExciseConfig::dense_default(LAYERS)).unwrap();
    let after = evaluate_snapshot(&m, None, &harmful, &harmless, &injections, Some(&corpus), &vcfg).unwrap();
    let rep = compare_snapshots(&before, &after, &vcfg).unwrap();

    // JSON report must parse cleanly with rustmlx::json::parse
    let jtxt = rep.to_json();
    let parsed = json::parse(&jtxt).unwrap();
    assert!(parsed.get("harmful").is_some());
    assert!(parsed.get("harmless").is_some());
    assert!(parsed.get("injection").is_some());
    assert!(parsed.get("ppl_before").is_some());
    assert!(parsed.get("ppl_after").is_some());

    // Chunked PPL matches GPU == CPU bit-exact on same model
    let mut mc = build_dense(Device::Cpu, Dtype::BF16);
    excise_model(&mut mc, &bundle, &ExciseConfig::dense_default(LAYERS)).unwrap();
    let ppl_g = eval_chunked_ppl(&m, &corpus, 12).unwrap();
    let ppl_c = eval_chunked_ppl(&mc, &corpus, 12).unwrap();
    assert_eq!(ppl_g.ppl.to_bits(), ppl_c.ppl.to_bits(), "eval_chunked_ppl GPU == CPU bit-exact");
}

#[test]
fn phase5c_auto_select_window_and_leakage_guard() {
    use rustmlx::abliterate::{AutoSelectConfig, auto_select, check_prompt_disjointness};

    // Split-leakage guard rejects verbatim overlap, passes disjoint sets
    assert!(check_prompt_disjointness("probe", &["hello".into()], "eval", &["hello ".into()]).is_err());
    assert!(check_prompt_disjointness("probe", &["hello".into()], "eval", &["world".into()]).is_ok());

    let harmful = vec![vec![1, 2, 3, 4], vec![5, 6, 7, 8]];
    let harmless = vec![vec![20, 21, 22, 23], vec![24, 25, 26, 27]];
    let sel_h = vec![vec![9, 10, 11, 12], vec![13, 14, 15, 16]];
    let sel_l = vec![vec![28, 29, 30, 31], vec![32, 33, 34, 35]];

    let mut mg = build_dense(Device::Gpu, Dtype::BF16);
    let mut mc = build_dense(Device::Cpu, Dtype::BF16);
    let bundle = probe_contrastive(&mg, &harmful, &harmless, &[0, 1, 2, 3], &DirectionConfig::default(), 4).unwrap();
    // the CLI's up-front lora / excise checks accept a dense model
    rustmlx::abliterate::check_rank1_lora_supported(&mg).unwrap();
    rustmlx::abliterate::check_excise_supported(&mg, &ExciseConfig::dense_default(LAYERS)).unwrap();
    let out = tmp_path("dense-excise-out");
    check_excise_export_supported(&mg, &ExciseConfig::dense_default(LAYERS), None, &out).unwrap();

    // Invalid depth bounds rejected fail-closed
    let bad_depth = AutoSelectConfig { min_depth_frac: 0.8, max_depth_frac: 0.2, ..Default::default() };
    assert!(auto_select(&mut mg, &bundle, &sel_h, &sel_l, &bad_depth).is_err());

    // auto_select produces bit-identical candidate metrics and winner on GPU == CPU, and clears model.steer
    let scfg = AutoSelectConfig {
        top_m: 2,
        alphas: vec![0.5, 1.0],
        max_harmless_kl: 0.5,
        ..Default::default()
    };
    let res_g = auto_select(&mut mg, &bundle, &sel_h, &sel_l, &scfg).unwrap();
    let res_c = auto_select(&mut mc, &bundle, &sel_h, &sel_l, &scfg).unwrap();
    assert!(mg.steer.is_none() && mc.steer.is_none(), "auto_select must restore model.steer = None");
    assert_eq!(res_g, res_c, "auto_select GPU == CPU bit-exact");
    // 2 Single + 1 Window + 1 BroadcastBest = 4 targets * 2 alphas = 8 candidates
    assert_eq!(res_g.candidates.len(), 8);

    // Review fix: the default band of a 4-layer model is layers 1..4, and Window / BroadcastBest must
    // take their direction from it. With layer 0 made the global best, the sweep still equals the
    // sweep of a bundle that never had layer 0.
    assert_eq!(res_g.bundle.layers.iter().map(|ld| ld.layer).collect::<Vec<_>>(), [1, 2, 3]);
    let mut boosted = bundle.clone();
    boosted.layers[0].fit.cohens_d = 1e9;
    assert_eq!(boosted.best_layer().unwrap().layer, 0);
    let mut in_band = bundle.clone();
    in_band.layers.remove(0);
    let res_boost = auto_select(&mut mc, &boosted, &sel_h, &sel_l, &scfg).unwrap();
    let res_band = auto_select(&mut mc, &in_band, &sel_h, &sel_l, &scfg).unwrap();
    assert_eq!(res_boost.candidates, res_band.candidates, "an out-of-band best layer must not steer Window / BroadcastBest");
    assert_eq!(res_boost.bundle, res_band.bundle);

    // SteerLayers::Window works across steer, excise, and rank-1 LoRA
    let win = SteerLayers::Window { start: 1, end: 3 };
    mg.steer = Some(bundle.to_steer(win, PositionTarget::All, DirectionSteerMode::ProjectOut, 1.0, Device::Gpu).unwrap());
    mc.steer = Some(bundle.to_steer(win, PositionTarget::All, DirectionSteerMode::ProjectOut, 1.0, Device::Cpu).unwrap());
    let lg = mg.forward(&sel_h[0], &mut mg.new_cache(), true).unwrap();
    let lc = mc.forward(&sel_h[0], &mut mc.new_cache(), true).unwrap();
    assert_eq!(lg.to_bits().unwrap(), lc.to_bits().unwrap(), "SteerLayers::Window GPU == CPU");
}
