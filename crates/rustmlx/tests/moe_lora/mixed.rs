use super::*;

#[test]
fn moe_expert_lora_mixed_layers_vl_prefix_taps_and_edge_cases() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let mask = lora::completion_mask(4, SEQ.len());

    // 1. P1 regression: forward_tapped works with MoE expert LoRA and matches regular forward
    let mut mt = LlamaModel::load(model_dir(Dtype::BF16), Device::Gpu).unwrap();
    mt.adapter = Some(LoraAdapter::new(&mt, LoraConfig::all_linear()).unwrap());
    let mut trt = LoraTrainer::new(&mt, 2e-2, 0.0).unwrap();
    trt.step(&mut mt, &SEQ, &mask).unwrap();
    let want_tap_logits = logits(&mt);
    let (tap_logits, tap) = mt.forward_tapped(&SEQ, &mut mt.new_cache(), false, 1).unwrap();
    assert_eq!(bits(&tap_logits), want_tap_logits, "forward_tapped diverged from forward with MoE expert LoRA");
    assert_eq!(tap.shape(), &[SEQ.len(), D]);
    let taps = mt.hidden_states_at(&SEQ, &[0, 1]).unwrap();
    assert_eq!(taps.len(), 2);

    // 2. Mixed dense + sparse MoE (`mlp_only_layers: [0]`: layer 0 dense MLP, layer 1 sparse MoE)
    let build_mixed = |dev: Device, vl_prefix: bool| -> LlamaModel {
        let p = if vl_prefix { "model.language_model." } else { "model." };
        let cfg_text = if vl_prefix {
            format!(
                r#"{{"architectures":["Qwen3VLMoeForConditionalGeneration"],"model_type":"qwen3_vl_moe","tie_word_embeddings":true,
                "text_config":{{"model_type":"qwen3_vl_moe_text","hidden_size":{D},"num_hidden_layers":2,"num_attention_heads":{H},
                "num_key_value_heads":{HKV},"head_dim":{HD},"intermediate_size":{I},"moe_intermediate_size":{I},
                "num_experts":{E},"num_experts_per_tok":{KSEL},"mlp_only_layers":[0],"vocab_size":{V},
                "rms_norm_eps":1e-6,"rope_theta":1000000.0,"tie_word_embeddings":true}}}}"#
            )
        } else {
            format!(
                r#"{{"model_type":"qwen3_moe","hidden_size":{D},"num_hidden_layers":2,"num_attention_heads":{H},
                "num_key_value_heads":{HKV},"head_dim":{HD},"intermediate_size":{I},"moe_intermediate_size":{I},
                "num_experts":{E},"num_experts_per_tok":{KSEL},"mlp_only_layers":[0],"vocab_size":{V},
                "rms_norm_eps":1e-6,"rope_theta":1000000.0,"tie_word_embeddings":true}}"#
            )
        };
        let cfg = rustmlx::nn::Config::from_json(&rustmlx::json::parse(&cfg_text).unwrap()).unwrap();
        let mut r = Rng::new(415);
        let mut arrays = std::collections::HashMap::new();
        let mut add = |name: String, shape: &[usize]| {
            let n: usize = shape.iter().product();
            let v: Vec<f32> = (0..n).map(|_| r.uniform(-0.15, 0.15)).collect();
            arrays.insert(name, Array::from_slice(&v, shape, dev).unwrap().astype(Dtype::BF16));
        };
        add(format!("{p}embed_tokens.weight"), &[V, D]);
        for i in 0..2 {
            let lp = format!("{p}layers.{i}");
            add(format!("{lp}.self_attn.q_proj.weight"), &[H * HD, D]);
            add(format!("{lp}.self_attn.k_proj.weight"), &[HKV * HD, D]);
            add(format!("{lp}.self_attn.v_proj.weight"), &[HKV * HD, D]);
            add(format!("{lp}.self_attn.o_proj.weight"), &[D, H * HD]);
            if i == 0 {
                add(format!("{lp}.mlp.gate_proj.weight"), &[I, D]);
                add(format!("{lp}.mlp.up_proj.weight"), &[I, D]);
                add(format!("{lp}.mlp.down_proj.weight"), &[D, I]);
            } else {
                add(format!("{lp}.mlp.gate.weight"), &[E, D]);
                add(format!("{lp}.mlp.switch_mlp.gate_proj.weight"), &[E, I, D]);
                add(format!("{lp}.mlp.switch_mlp.up_proj.weight"), &[E, I, D]);
                add(format!("{lp}.mlp.switch_mlp.down_proj.weight"), &[E, D, I]);
            }
            add(format!("{lp}.input_layernorm.weight"), &[D]);
            add(format!("{lp}.post_attention_layernorm.weight"), &[D]);
        }
        add(format!("{p}norm.weight"), &[D]);
        LlamaModel::from_weights(cfg, &rustmlx::nn::Weights::from_arrays(arrays), dev).unwrap()
    };

    // Test both causal mixed MoE and Qwen3-VL-MoE (`language_model_prefix == true`)
    for vl in [false, true] {
        let mut mg = build_mixed(Device::Gpu, vl);
        let mut mc = build_mixed(Device::Cpu, vl);
        // `experts` hits ONLY sparse layer 1; `mlp.gate_proj` hits ONLY dense layer 0
        let ad_ex = LoraAdapter::new(&mg, LoraConfig { target_modules: LoraConfig::parse_targets("experts").unwrap(), ..LoraConfig::default() }).unwrap();
        assert!(ad_ex.get(0, Module::Gate).is_none() && ad_ex.get(1, Module::Gate).is_some());
        let ad_dn = LoraAdapter::new(&mg, LoraConfig { target_modules: rustmlx::lora::Targets::Modules(vec!["mlp.gate_proj".into()]), ..LoraConfig::default() }).unwrap();
        assert!(ad_dn.get(0, Module::Gate).is_some() && ad_dn.get(1, Module::Gate).is_none());

        // `all-linear` adapts both 2-D dense layer 0 and 3-D expert layer 1; GPU == CPU + save/load
        let cfg = LoraConfig { r: 2, alpha: 4.0, seed: 5, ..LoraConfig::all_linear() };
        mg.adapter = Some(LoraAdapter::new(&mg, cfg.clone()).unwrap());
        mc.adapter = Some(LoraAdapter::new(&mc, cfg).unwrap());
        assert_eq!(mg.adapter.as_ref().unwrap().get(0, Module::Gate).unwrap().num_experts(), None);
        assert_eq!(mg.adapter.as_ref().unwrap().get(1, Module::Gate).unwrap().num_experts(), Some(E));
        let mut trg = LoraTrainer::new(&mg, 2e-2, 0.0).unwrap();
        let mut trc = LoraTrainer::new(&mc, 2e-2, 0.0).unwrap();
        let sg = trg.step(&mut mg, &SEQ, &mask).unwrap();
        let sc = trc.step(&mut mc, &SEQ, &mask).unwrap();
        assert_eq!((sg.loss.to_bits(), sg.grad_norm.to_bits()), (sc.loss.to_bits(), sc.grad_norm.to_bits()));
        let want_log = logits(&mg);
        assert_eq!(want_log, logits(&mc));

        let dir = TmpDir::named(&format!("rustmlx-mixed-moe-vl{vl}-{}", std::process::id()));
        mg.adapter.as_ref().unwrap().save(&dir).unwrap();
        let st = safetensors::SafeTensors::open(dir.join("adapter_model.safetensors"), Device::Cpu).unwrap();
        let want_p = if vl { "base_model.model.model.language_model." } else { "base_model.model.model." };
        assert!(st.info(&format!("{want_p}layers.0.mlp.gate_proj.lora_A.weight")).is_some());
        assert!(st.info(&format!("{want_p}layers.1.mlp.switch_mlp.gate_proj.lora_A.weight")).is_some());
        let mut mr = build_mixed(Device::Cpu, vl);
        LoraAdapter::load_into(&dir, &mut mr).unwrap();
        assert_eq!(logits(&mr), want_log, "mixed vl={vl}: reload diverged");

        if !vl {
            // Loader edge guards: wrong E, 2-D under switch_mlp, switch_mlp on dense layer 0,
            // HF per-expert experts.0.* (Unsupported), router mlp.gate (Unsupported)
            let base_ts: Vec<(String, Array)> = st.names().map(|n| (n.to_string(), st.get(n).unwrap())).collect();
            let try_load = |tag: &str, ts: &[(String, Array)]| -> Error {
                let d = TmpDir::named(&format!("rustmlx-moe-edge-{tag}-{}", std::process::id()));
                std::fs::create_dir_all(&d).unwrap();
                std::fs::copy(dir.join("adapter_config.json"), d.join("adapter_config.json")).unwrap();
                let refs: Vec<(&str, &Array)> = ts.iter().map(|(n, a)| (n.as_str(), a)).collect();
                safetensors::save(d.join("adapter_model.safetensors"), &refs, &[]).unwrap();
                let mut mf = build_mixed(Device::Cpu, false);
                LoraAdapter::load_into(&d, &mut mf).unwrap_err()
            };
            let mut wrong_e = base_ts.clone();
            for (n, a) in &mut wrong_e {
                if n.ends_with("layers.1.mlp.switch_mlp.gate_proj.lora_A.weight") {
                    *a = Array::scalar(0.0, Device::Cpu).unwrap().broadcast_to(&[E - 1, 2, D]).contiguous();
                }
            }
            assert!(matches!(try_load("wrong-e", &wrong_e), Error::Format(_)));

            let mut dense_on_sw = base_ts.clone();
            for (n, a) in &mut dense_on_sw {
                if n.ends_with("layers.1.mlp.switch_mlp.gate_proj.lora_A.weight") {
                    *a = Array::scalar(0.0, Device::Cpu).unwrap().broadcast_to(&[2, D]).contiguous();
                }
            }
            assert!(matches!(try_load("2d-sw", &dense_on_sw), Error::Format(_)));

            let mut sw_on_dense = base_ts.clone();
            for (n, _) in &mut sw_on_dense {
                if n.ends_with("layers.0.mlp.gate_proj.lora_A.weight") {
                    *n = "base_model.model.model.layers.0.mlp.switch_mlp.gate_proj.lora_A.weight".into();
                }
            }
            assert!(matches!(try_load("sw-on-dense", &sw_on_dense), Error::Format(_)));

            let mut hf_per_expert = base_ts.clone();
            hf_per_expert.push(("base_model.model.model.layers.1.mlp.experts.0.gate_proj.lora_A.weight".into(), Array::scalar(0.0, Device::Cpu).unwrap().broadcast_to(&[2, D]).contiguous()));
            assert!(matches!(try_load("hf-experts", &hf_per_expert), Error::Unsupported(_)));

            let mut router_t = base_ts.clone();
            router_t.push(("base_model.model.model.layers.1.mlp.gate.lora_A.weight".into(), Array::scalar(0.0, Device::Cpu).unwrap().broadcast_to(&[2, D]).contiguous()));
            assert!(matches!(try_load("router", &router_t), Error::Unsupported(_)));
        }
    }

    // 3. Down-only expert LoRA on GGUF MoE (exercises fused `try_gather_gguf_swiglu` + adapted down)
    let dir_f32 = write(&Spec { quant_experts: false, quant_attn: false, shared: false, norm_topk: true, experts: E, k: KSEL, dtype: Dtype::F32 }.into_synth(101), "gguf-moe-down");
    let run_down_gguf = |dev: Device| {
        let mut m = LlamaModel::load(&dir_f32, dev).unwrap();
        let mut r = Rng::new(654);
        let mk_q8 = |rows: usize, cols: usize, r: &mut Rng| -> GgufWeight {
            let mut raw = vec![];
            for _ in 0..E * rows * cols / 32 {
                raw.extend((Dtype::F16.store(r.uniform(1.0 / 512.0, 1.0 / 64.0)) as u16).to_le_bytes());
                raw.extend((0..32).map(|_| (r.next_u32() & 0xff) as u8));
            }
            GgufWeight::from_blocks(&raw, GgufFormat::Q8_0, &[E, rows, cols], dev).unwrap()
        };
        if let rustmlx::nn::FeedForward::Moe(moe) = &mut m.layers[0].mlp {
            moe.gate = rustmlx::moe::Experts::Gguf { w: mk_q8(I, D, &mut r) };
            moe.up = rustmlx::moe::Experts::Gguf { w: mk_q8(I, D, &mut r) };
            moe.down = rustmlx::moe::Experts::Gguf { w: mk_q8(D, I, &mut r) };
        }
        let cfg = LoraConfig { r: 2, alpha: 4.0, seed: 3, target_modules: rustmlx::lora::Targets::Modules(vec!["switch_mlp.down_proj".into()]), ..LoraConfig::default() };
        m.adapter = Some(LoraAdapter::new(&m, cfg).unwrap());
        let mut tr = LoraTrainer::new(&m, 1e-2, 0.0).unwrap();
        let s = tr.step(&mut m, &SEQ, &mask).unwrap();
        (s.loss.to_bits(), s.grad_norm.to_bits(), logits(&m))
    };
    assert_eq!(run_down_gguf(Device::Gpu), run_down_gguf(Device::Cpu), "GGUF down-only MoE LoRA: GPU != CPU");

    // 4. gather_matmul_dw edge cases: M == 0, broadcasted x, transposed w, active-primal pruning
    for dev in [Device::Gpu, Device::Cpu] {
        // M == 0
        let x0 = Array::from_slice(&[], &[0, 2, 4], dev).unwrap();
        let w0 = Array::from_slice(&[1.0f32; 3 * 5 * 4], &[3, 5, 4], dev).unwrap();
        let idx0 = Array::from_indices(&[], &[0, 2], dev).unwrap();
        let g0 = Array::from_slice(&[], &[0, 2, 5], dev).unwrap();
        let (_, gs0) = vjp(|p| Ok(vec![p[0].try_gather_matmul(&idx0, &p[1])?]), &[x0, w0], std::slice::from_ref(&g0)).unwrap();
        assert_eq!(gs0[1].shape(), &[3, 5, 4]);
        assert!(bits(&gs0[1]).iter().all(|&b| b == 0));

        // Broadcasted x [2, 1, 4] -> [2, 3, 4] and transposed w [3, 4, 5].transpose([0, 2, 1])
        let xb = Array::from_slice(&[1.0f32, -2.0, 0.5, 3.0, -1.0, 2.0, 1.5, -0.5], &[2, 1, 4], dev).unwrap().broadcast_to(&[2, 3, 4]);
        let wt = Array::from_slice(&[0.2f32; 3 * 4 * 5], &[3, 4, 5], dev).unwrap();
        let idxb = Array::from_indices(&[0u32, 1, 2, 1, 2, 0], &[2, 3], dev).unwrap();
        let gb = Array::from_slice(&[0.5f32; 2 * 3 * 5], &[2, 3, 5], dev).unwrap();
        let (_, g_w_only) = vjp(|p| Ok(vec![xb.try_gather_matmul(&idxb, &p[0].try_transpose(&[0, 2, 1])?)?]), std::slice::from_ref(&wt), std::slice::from_ref(&gb)).unwrap();
        let (_, g_x_only) = vjp(|p| Ok(vec![p[0].try_gather_matmul(&idxb, &wt.try_transpose(&[0, 2, 1])?)?]), std::slice::from_ref(&xb), std::slice::from_ref(&gb)).unwrap();
        // Active-primal pruning: x-only (frozen experts) builds ZERO dW nodes, while w-only builds >= 1
        let stats_x = rustmlx::graph_stats(&[&g_x_only[0]]);
        let stats_w = rustmlx::graph_stats(&[&g_w_only[0]]);
        assert!(
            !stats_x.iter().any(|(name, _)| name == "GatherMatmulDw" || name == "ScatterAddRows"),
            "{dev:?}: frozen-expert VJP built weight-grad node: {stats_x:?}"
        );
        assert!(
            stats_w.iter().any(|(name, count)| (name == "GatherMatmulDw" || name == "ScatterAddRows") && *count >= 1),
            "{dev:?}: active-w VJP missing GatherMatmulDw: {stats_w:?}"
        );
        assert_eq!(g_w_only[0].shape(), &[3, 4, 5]);
        assert_eq!(g_x_only[0].shape(), &[2, 3, 4]);
    }
}
