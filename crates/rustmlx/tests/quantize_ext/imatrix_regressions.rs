use super::*;

/// Byte-for-byte whole-file verification against the reference quantiser across all new
/// `QuantType`s (`Q4_0`, `Q5_1`, `Q3_K_S`, `Q3_K_M`, `Q5_K_S`, `Q5_K_M`) and 3-D MoE `--imatrix`.
#[test]
#[ignore = "needs RUSTMLX_REF_QUANTIZE (the reference quantiser binary)"]
fn extended_types_and_moe_imatrix_agree_with_llama_quantize() {
    let lq = std::env::var("RUSTMLX_REF_QUANTIZE").expect("RUSTMLX_REF_QUANTIZE");
    const D: usize = 256;
    const E: usize = 4;
    const V: usize = 32;

    let md = vec![
        ("general.architecture".to_string(), Value::String("qwen2moe".into())),
        ("general.name".into(), Value::String("moe-llama-check".into())),
        ("qwen2moe.block_count".into(), Value::U32(4)),
        ("qwen2moe.context_length".into(), Value::U32(512)),
        ("qwen2moe.embedding_length".into(), Value::U32(D as u32)),
        ("qwen2moe.feed_forward_length".into(), Value::U32(D as u32)),
        ("qwen2moe.attention.head_count".into(), Value::U32(4)),
        ("qwen2moe.attention.head_count_kv".into(), Value::U32(2)),
        ("qwen2moe.rope.freq_base".into(), Value::F32(10000.0)),
        ("qwen2moe.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-6)),
        ("qwen2moe.expert_count".into(), Value::U32(E as u32)),
        ("qwen2moe.expert_used_count".into(), Value::U32(2)),
        ("qwen2moe.expert_feed_forward_length".into(), Value::U32(D as u32)),
        ("qwen2moe.expert_shared_feed_forward_length".into(), Value::U32(D as u32)),
        ("general.file_type".into(), Value::U32(1)),
        ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
    ];
    let mut rng = Rng::new(0x1234_abcd);
    let mut items: Vec<(TensorSpec, Vec<u8>)> = Vec::new();
    let mut add = |name: String, ty: GgmlType, dims: Vec<usize>| {
        let n: usize = dims.iter().product();
        let raw: Vec<u8> = if ty == GgmlType::F32 {
            (0..n).flat_map(|_| (1.0 + rng.f32(-0.2, 0.2)).to_le_bytes()).collect()
        } else {
            (0..n).flat_map(|_| reference::fp::f32_to_f16(rng.f32(-0.2, 0.2)).to_le_bytes()).collect()
        };
        items.push((TensorSpec { name, ty, dims }, raw));
    };
    add("output.weight".into(), GgmlType::F16, vec![D, V]);
    add("output_norm.weight".into(), GgmlType::F32, vec![D]);
    add("token_embd.weight".into(), GgmlType::F16, vec![D, V]);
    for l in 0..4 {
        let b = format!("blk.{l}");
        add(format!("{b}.attn_k.weight"), GgmlType::F16, vec![D, D / 2]);
        add(format!("{b}.attn_norm.weight"), GgmlType::F32, vec![D]);
        add(format!("{b}.attn_output.weight"), GgmlType::F16, vec![D, D]);
        add(format!("{b}.attn_q.weight"), GgmlType::F16, vec![D, D]);
        add(format!("{b}.attn_v.weight"), GgmlType::F16, vec![D, D / 2]);
        add(format!("{b}.ffn_down_exps.weight"), GgmlType::F16, vec![D, D, E]);
        add(format!("{b}.ffn_down_shexp.weight"), GgmlType::F16, vec![D, D]);
        add(format!("{b}.ffn_gate_exps.weight"), GgmlType::F16, vec![D, D, E]);
        add(format!("{b}.ffn_gate_inp.weight"), GgmlType::F32, vec![D, E]);
        add(format!("{b}.ffn_gate_inp_shexp.weight"), GgmlType::F32, vec![D]);
        add(format!("{b}.ffn_gate_shexp.weight"), GgmlType::F16, vec![D, D]);
        add(format!("{b}.ffn_norm.weight"), GgmlType::F32, vec![D]);
        add(format!("{b}.ffn_up_exps.weight"), GgmlType::F16, vec![D, D, E]);
        add(format!("{b}.ffn_up_shexp.weight"), GgmlType::F16, vec![D, D]);
    }
    items.sort_by_key(|(s, _)| {
        let l = s.name.strip_prefix("blk.").and_then(|r| r.split('.').next()).and_then(|x| x.parse::<i64>().ok()).unwrap_or(-1);
        (l, s.name.clone())
    });
    let src = tmp("moe-lq-src.gguf");
    {
        let mut f = std::fs::File::create(&src).unwrap();
        let specs: Vec<_> = items.iter().map(|(s, _)| s.clone()).collect();
        let mut w = GgufWriter::new(&mut f, &md, specs).unwrap();
        for (_, raw) in &items {
            w.write_tensor(raw).unwrap();
        }
        w.finish().unwrap();
    }

    // Build 2-D + 3-D per-expert imatrix (with distinct weights per expert!)
    let mut entries = BTreeMap::new();
    for (s, _) in &items {
        if s.name == "token_embd.weight" || s.ty == GgmlType::F32 {
            continue;
        }
        let n_mat = s.dims.get(2).copied().unwrap_or(1);
        let in_sum2 = (0..n_mat * D).map(|i| rng.f32(0.1, 3.0) * 50.0 + (i % 7) as f32).collect();
        let counts = (0..n_mat).map(|m| 50 + (m * 10) as i64).collect();
        entries.insert(s.name.clone(), ImatrixEntry { in_sum2, counts, in_sum: None });
    }
    let im = Imatrix { format: ImatrixFormat::Gguf, entries, datasets: vec!["moe.txt".into()], chunk_count: 4, chunk_size: 50 };
    let im_path = tmp("moe-lq-im.gguf");
    std::fs::write(&im_path, im.to_gguf_bytes().unwrap()).unwrap();

    for (qt, cli_ty) in [
        (QuantType::Q4_0, "Q4_0"),
        (QuantType::Q5_1, "Q5_1"),
        (QuantType::Q3KS, "Q3_K_S"),
        (QuantType::Q3KM, "Q3_K_M"),
        (QuantType::Q5KS, "Q5_K_S"),
        (QuantType::Q5KM, "Q5_K_M"),
    ] {
        for use_im in [false, true] {
            let theirs = tmp(&format!("lq-{cli_ty}-{use_im}-theirs.gguf"));
            let mut cmd = std::process::Command::new(&lq);
            if use_im {
                cmd.arg("--imatrix").arg(&im_path);
            }
            let out = cmd.arg(&src).arg(&theirs).arg(cli_ty).output().unwrap();
            assert!(out.status.success(), "{cli_ty}: {}", String::from_utf8_lossy(&out.stderr));

            let ours = tmp(&format!("lq-{cli_ty}-{use_im}-ours.gguf"));
            let qopts = QuantizeOptions {
                threads: 2,
                imatrix: use_im.then(|| QuantImatrix::open(&im_path).unwrap()),
                ..Default::default()
            };
            quantize_gguf(&src, &ours, qt, &qopts).unwrap();
            assert!(
                std::fs::read(&ours).unwrap() == std::fs::read(&theirs).unwrap(),
                "{cli_ty} im={use_im}: whole GGUF file differs from the reference quantiser!"
            );
            let _ = std::fs::remove_file(&ours);
            let _ = std::fs::remove_file(&theirs);
        }
    }
    let _ = std::fs::remove_file(&src);
}


#[test]
fn review_regressions_shared_expert_f32_residual_lora_and_hf_conv_guards() {
    use rustmlx::gguf::GgufLoadOptions;
    use rustmlx::lora::{LoraAdapter, LoraConfig};
    use rustmlx::nn::Linear;

    // 1. Mixed-output Linear::forward_with widens BF16 bias cleanly when input x is F32
    let w = Array::from_slice(&[0.5f32; 16], &[4, 4], Device::Cpu).unwrap().astype(Dtype::BF16);
    let b = Array::from_slice(&[0.25f32, -0.5, 1.0, 0.0], &[4], Device::Cpu).unwrap().astype(Dtype::BF16);
    let lin = Linear::Dense { w, bias: Some(b) };
    let x = Array::from_slice(&[1.0f32; 8], &[2, 4], Device::Cpu).unwrap();
    let y = lin.forward_with(&x, rustmlx::MatmulImpl::Exact).unwrap();
    assert_eq!(y.dtype(), Dtype::F32);
    assert_eq!(y.shape(), &[2, 4]);

    // 2. SparseMoe::load fails closed when shared_expert_intermediate_size is configured without weights,
    // and populates config.moe.shared_intermediate_size when weights exist without the config key
    const D: usize = 8;
    const V: usize = 16;
    let mk_moe_weights = |with_shared: bool| {
        let mut m = HashMap::new();
        let mut put = |k: &str, sh: &[usize]| {
            let n: usize = sh.iter().product();
            m.insert(k.to_string(), Array::from_slice(&vec![0.1f32; n], sh, Device::Cpu).unwrap());
        };
        put("model.embed_tokens.weight", &[V, D]);
        put("model.norm.weight", &[D]);
        put("model.layers.0.input_layernorm.weight", &[D]);
        put("model.layers.0.post_attention_layernorm.weight", &[D]);
        put("model.layers.0.self_attn.q_proj.weight", &[D, D]);
        put("model.layers.0.self_attn.k_proj.weight", &[D, D]);
        put("model.layers.0.self_attn.v_proj.weight", &[D, D]);
        put("model.layers.0.self_attn.o_proj.weight", &[D, D]);
        put("model.layers.0.self_attn.q_norm.weight", &[4]);
        put("model.layers.0.self_attn.k_norm.weight", &[4]);
        put("model.layers.0.mlp.gate.weight", &[2, D]);
        put("model.layers.0.mlp.experts.gate_up_proj", &[2, 16, D]);
        put("model.layers.0.mlp.experts.down_proj", &[2, D, 8]);
        if with_shared {
            put("model.layers.0.mlp.shared_expert.gate_proj.weight", &[12, D]);
            put("model.layers.0.mlp.shared_expert.up_proj.weight", &[12, D]);
            put("model.layers.0.mlp.shared_expert.down_proj.weight", &[D, 12]);
        }
        Weights::from_arrays(m)
    };
    let cfg_with_key = Config::from_json(&json::parse(&format!(
        r#"{{"model_type":"qwen3_moe","hidden_size":{D},"num_hidden_layers":1,"num_attention_heads":2,
        "num_key_value_heads":2,"head_dim":4,"moe_intermediate_size":8,"shared_expert_intermediate_size":12,
        "num_experts":2,"num_experts_per_tok":1,"vocab_size":{V},"rms_norm_eps":1e-6,"rope_theta":10000.0,"tie_word_embeddings":true}}"#
    )).unwrap()).unwrap();
    assert!(matches!(LlamaModel::from_weights(cfg_with_key, &mk_moe_weights(false), Device::Cpu), Err(rustmlx::Error::Format(_))));

    let cfg_no_key = Config::from_json(&json::parse(&format!(
        r#"{{"model_type":"qwen3_moe","hidden_size":{D},"num_hidden_layers":1,"num_attention_heads":2,
        "num_key_value_heads":2,"head_dim":4,"moe_intermediate_size":8,
        "num_experts":2,"num_experts_per_tok":1,"vocab_size":{V},"rms_norm_eps":1e-6,"rope_theta":10000.0,"tie_word_embeddings":true}}"#
    )).unwrap()).unwrap();
    let loaded_moe = LlamaModel::from_weights(cfg_no_key, &mk_moe_weights(true), Device::Cpu).unwrap();
    assert_eq!(loaded_moe.config.moe.as_ref().unwrap().shared_intermediate_size, Some(12));
    let sh_cfg = LoraConfig { target_modules: LoraConfig::parse_targets("shared-expert").unwrap(), ..LoraConfig::for_model(&loaded_moe.config) };
    assert!(LoraAdapter::new(&loaded_moe, sh_cfg).is_ok());

    // 3. --f32-residual GGUF model rejects LoraAdapter::install_into and LoraAdapter::load_into
    let gg_path = tmp("f32res-lora-guard.gguf");
    let md = vec![
        ("general.architecture".to_string(), Value::String("qwen3".into())),
        ("qwen3.block_count".into(), Value::U32(1)),
        ("qwen3.context_length".into(), Value::U32(128)),
        ("qwen3.embedding_length".into(), Value::U32(D as u32)),
        ("qwen3.feed_forward_length".into(), Value::U32(16)),
        ("qwen3.attention.head_count".into(), Value::U32(2)),
        ("qwen3.attention.head_count_kv".into(), Value::U32(2)),
        ("qwen3.rope.freq_base".into(), Value::F32(10000.0)),
        ("qwen3.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-6)),
        ("general.file_type".into(), Value::U32(1)),
        ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
    ];
    let specs = vec![
        TensorSpec { name: "token_embd.weight".into(), ty: GgmlType::F16, dims: vec![D, V] },
        TensorSpec { name: "output_norm.weight".into(), ty: GgmlType::F32, dims: vec![D] },
        TensorSpec { name: "blk.0.attn_norm.weight".into(), ty: GgmlType::F32, dims: vec![D] },
        TensorSpec { name: "blk.0.attn_q.weight".into(), ty: GgmlType::F16, dims: vec![D, D] },
        TensorSpec { name: "blk.0.attn_k.weight".into(), ty: GgmlType::F16, dims: vec![D, D] },
        TensorSpec { name: "blk.0.attn_v.weight".into(), ty: GgmlType::F16, dims: vec![D, D] },
        TensorSpec { name: "blk.0.attn_output.weight".into(), ty: GgmlType::F16, dims: vec![D, D] },
        TensorSpec { name: "blk.0.attn_q_norm.weight".into(), ty: GgmlType::F32, dims: vec![4] },
        TensorSpec { name: "blk.0.attn_k_norm.weight".into(), ty: GgmlType::F32, dims: vec![4] },
        TensorSpec { name: "blk.0.ffn_norm.weight".into(), ty: GgmlType::F32, dims: vec![D] },
        TensorSpec { name: "blk.0.ffn_gate.weight".into(), ty: GgmlType::F16, dims: vec![D, 16] },
        TensorSpec { name: "blk.0.ffn_up.weight".into(), ty: GgmlType::F16, dims: vec![D, 16] },
        TensorSpec { name: "blk.0.ffn_down.weight".into(), ty: GgmlType::F16, dims: vec![16, D] },
    ];
    {
        let mut f = std::fs::File::create(&gg_path).unwrap();
        let mut w = GgufWriter::new(&mut f, &md, specs.clone()).unwrap();
        for s in &specs {
            let nb = s.dims.iter().product::<usize>() * s.ty.type_size();
            w.write_tensor(&vec![0u8; nb]).unwrap();
        }
        w.finish().unwrap();
    }
    let m_normal = Gguf::open(&gg_path, Device::Cpu).unwrap().load_model().unwrap();
    let ad = LoraAdapter::new(&m_normal, LoraConfig::for_model(&m_normal.config)).unwrap();
    let ad_dir = tmp("f32res-ad-dir");
    ad.save(&ad_dir).unwrap();
    let mut m_f32r = Gguf::open(&gg_path, Device::Cpu).unwrap().load_model_with(GgufLoadOptions { f32_residual: true, ..Default::default() }).unwrap();
    assert!(matches!(ad.install_into(&mut m_f32r), Err(rustmlx::Error::Unsupported(_))));
    assert!(matches!(LoraAdapter::load_into(&ad_dir, &mut m_f32r), Err(rustmlx::Error::Unsupported(_))));

    // 4. hf_to_gguf refuses F32 -> F16 overflow (1e5 > 65504) and incomplete layer checkpoints
    let ovf_dir = tmp("hf-f16-ovf");
    let _ = std::fs::remove_dir_all(&ovf_dir);
    std::fs::create_dir_all(&ovf_dir).unwrap();
    write_qwen_tokenizer(&ovf_dir);
    std::fs::write(
        ovf_dir.join("config.json"),
        format!(
            r#"{{"architectures":["Qwen3ForCausalLM"],"model_type":"qwen3","hidden_size":{D},"intermediate_size":16,
            "num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":4,"vocab_size":704,
            "rms_norm_eps":1e-6,"rope_theta":10000.0,"tie_word_embeddings":true}}"#
        ),
    )
    .unwrap();
    let big_emb = Array::from_slice(&vec![1.0e5f32; 704 * D], &[704, D], Device::Cpu).unwrap();
    let norm_a = Array::from_slice(&[1.0f32; D], &[D], Device::Cpu).unwrap();
    // Missing layer 0 tensors -> refused by check_layer_completeness
    rustmlx::safetensors::save(
        ovf_dir.join("model.safetensors"),
        &[("model.embed_tokens.weight", &big_emb), ("model.norm.weight", &norm_a)],
        &[],
    )
    .unwrap();
    let mut o = ConvertOptions::new(GgmlType::F16);
    o.pre_tokenizer = Some("qwen2".into());
    assert!(matches!(convert_hf_dir(&ovf_dir, &ovf_dir.join("inc.gguf"), &o), Err(rustmlx::Error::Format(_))));

    // Complete layer 0 tensors -> refused by F16 overflow check on 1e5 embed_tokens
    let mat_dd = Array::from_slice(&[0.1f32; D * D], &[D, D], Device::Cpu).unwrap();
    let mat_fd = Array::from_slice(&[0.1f32; 16 * D], &[16, D], Device::Cpu).unwrap();
    let mat_df = Array::from_slice(&[0.1f32; D * 16], &[D, 16], Device::Cpu).unwrap();
    let qkn = Array::from_slice(&[1.0f32; 4], &[4], Device::Cpu).unwrap();
    rustmlx::safetensors::save(
        ovf_dir.join("model.safetensors"),
        &[
            ("model.embed_tokens.weight", &big_emb),
            ("model.norm.weight", &norm_a),
            ("model.layers.0.input_layernorm.weight", &norm_a),
            ("model.layers.0.post_attention_layernorm.weight", &norm_a),
            ("model.layers.0.self_attn.q_proj.weight", &mat_dd),
            ("model.layers.0.self_attn.k_proj.weight", &mat_dd),
            ("model.layers.0.self_attn.v_proj.weight", &mat_dd),
            ("model.layers.0.self_attn.o_proj.weight", &mat_dd),
            ("model.layers.0.self_attn.q_norm.weight", &qkn),
            ("model.layers.0.self_attn.k_norm.weight", &qkn),
            ("model.layers.0.mlp.gate_proj.weight", &mat_fd),
            ("model.layers.0.mlp.up_proj.weight", &mat_fd),
            ("model.layers.0.mlp.down_proj.weight", &mat_df),
        ],
        &[],
    )
    .unwrap();
    assert!(matches!(convert_hf_dir(&ovf_dir, &ovf_dir.join("ovf.gguf"), &o), Err(rustmlx::Error::Unsupported(_))));
}

/// A 3-D expert tensor with one importance vector per expert splits its rows between all the
/// workers (not one worker per expert): every thread count gives the bytes of encoding each
/// expert alone with its own weights, including splits that cut an expert in the middle.
#[test]
fn moe_imatrix_encode_is_thread_count_invariant() {
    use rustmlx::gguf_quantize::encode;
    const K: usize = 256;
    const E: usize = 6;
    const ROWS: usize = 5;
    let mut rng = Rng::new(77);
    let x = rng.vec(E * ROWS * K, -1.0, 1.0);
    let w = rng.vec(E * K, 0.01, 4.0);
    for ty in [GgmlType::Q2_K, GgmlType::Q3_K, GgmlType::Q4_K, GgmlType::Q5_K, GgmlType::Q6_K, GgmlType::IQ4_XS, GgmlType::Q4_0, GgmlType::Q8_0] {
        let mut want = vec![];
        for e in 0..E {
            want.extend(encode(ty, &x[e * ROWS * K..(e + 1) * ROWS * K], K, 1, Some(&w[e * K..(e + 1) * K])).unwrap());
        }
        for threads in [1, 2, 3, 4, 7, E, 13, 64] {
            assert_eq!(encode(ty, &x, K, threads, Some(&w)).unwrap(), want, "{ty:?} threads {threads}");
        }
    }
    assert!(encode(GgmlType::Q4_K, &x, K, 4, Some(&w[..4 * K])).is_err(), "30 rows are not divisible by 4 matrices");
    assert!(encode(GgmlType::Q4_K, &x, K, 4, Some(&w[..K + 1])).is_err());
}
