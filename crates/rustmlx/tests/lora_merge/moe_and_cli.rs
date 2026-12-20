use super::*;
use rustmlx::lora::save_merged_safetensors;
use rustmlx::nn::{Config, Weights};
use rustmlx::steer::{PositionTarget, ResidualSteer, SteerOp};
use rustmlx::{GgufFormat, GgufWeight, json};
use std::collections::HashMap;

/// Write a `moe_synth::Synth` in official Hugging Face per-expert 2-D layout
/// (`model.layers.{i}.mlp.experts.{0..E}.{gate,up,down}_proj.weight`).
fn write_hf_moe_dir(s: &moe_synth::Synth, tag: &str) -> TmpPath {
    let dir = tmp_dir(tag);
    std::fs::write(dir.join("config.json"), moe_synth::config(&s.spec)).unwrap();
    let mut arrays: Vec<(String, Array)> = vec![];
    for (n, v, shape) in &s.t {
        let a = Array::from_slice(v, shape, Device::Cpu).unwrap().astype(s.spec.dtype);
        if let Some((pre, rest)) = n.split_once(".mlp.switch_mlp.") {
            let e_cnt = shape[0];
            for e in 0..e_cnt {
                let plane = a
                    .try_slice(0, e, e + 1)
                    .unwrap()
                    .try_reshape(&[shape[1], shape[2]])
                    .unwrap()
                    .try_contiguous()
                    .unwrap();
                arrays.push((format!("{pre}.mlp.experts.{e}.{rest}"), plane));
            }
        } else {
            arrays.push((n.clone(), a));
        }
    }
    let refs: Vec<(&str, &Array)> = arrays.iter().map(|(n, a)| (n.as_str(), a)).collect();
    safetensors::save(dir.join("model.safetensors"), &refs, &[("format", "pt")]).unwrap();
    dir
}

#[test]
fn hf_per_expert_moe_load_peft_2d_adapter_round_trip_and_dense_moe_merge() {
    let mask = lora::completion_mask(4, TOKENS.len());
    for dt in [Dtype::F32, Dtype::BF16] {
        let spec = moe_synth::Spec {
            quant_experts: false,
            quant_attn: false,
            shared: true,
            norm_topk: true,
            experts: 4,
            k: 2,
            dtype: dt,
        };
        let syn = moe_synth::synth(spec, 515);
        let mlx_dir = moe_synth::write(&syn, &format!("merge-mlx-{dt:?}"));
        let hf_dir = write_hf_moe_dir(&syn, &format!("merge-hf-{dt:?}"));

        // 1. Official HF 2-D `mlp.experts.{0..E}.*` loads bit-identically to packed `switch_mlp.*`, GPU == CPU
        let m_mlx_g = LlamaModel::load(&mlx_dir, Device::Gpu).unwrap();
        let m_hf_g = LlamaModel::load(&hf_dir, Device::Gpu).unwrap();
        let m_hf_c = LlamaModel::load(&hf_dir, Device::Cpu).unwrap();
        assert!(m_hf_g.is_dense_float());
        let base_mlx = logits_bits(&m_mlx_g, &TOKENS);
        assert_eq!(logits_bits(&m_hf_g, &TOKENS), base_mlx, "{dt:?}: HF per-expert != mlx-lm switch_mlp");
        assert_eq!(logits_bits(&m_hf_c, &TOKENS), base_mlx, "{dt:?}: HF per-expert GPU != CPU");

        // 2. Train `attn+experts` LoRA + norms on HF dense MoE, test `save_peft` (2-D per-expert keys)
        //    vs `save` (3-D switch_mlp keys), then merge & export both HF 2-D and mlx-lm 3-D checkpoints!
        let lcfg = LoraConfig {
            r: 4,
            alpha: 8.0,
            target_modules: LoraConfig::parse_targets("attn+experts").unwrap(),
            seed: 77,
            ..LoraConfig::default()
        }
        .with_norms();

        let mut merged_per_dev = vec![];
        for (di, dev) in [Device::Gpu, Device::Cpu].into_iter().enumerate() {
            let mut m = LlamaModel::load(&hf_dir, dev).unwrap();
            m.adapter = Some(LoraAdapter::new(&m, lcfg.clone()).unwrap());
            let mut tr = LoraTrainer::new(&m, 8e-3, 0.0).unwrap();
            for _ in 0..4 {
                tr.step(&mut m, &TOKENS, &mask).unwrap();
            }
            let unmerged_f32 = logits_f32(&m, &TOKENS);
            let unmerged_bits = logits_bits(&m, &TOKENS);

            // Save as standard PEFT 2-D per-expert keys (`save_peft`) and 3-D (`save`)
            let peft_ad_dir = tmp_dir(&format!("moe-peft-ad-{dt:?}-{di}"));
            let mlx_ad_dir = tmp_dir(&format!("moe-mlx-ad-{dt:?}-{di}"));
            m.adapter.as_ref().unwrap().save_peft(&peft_ad_dir).unwrap();
            m.adapter.as_ref().unwrap().save(&mlx_ad_dir).unwrap();

            // Verify `save_peft` wrote 2-D `mlp.experts.{0..4}.*.lora_{A,B}.weight` tensors and NO `switch_mlp`
            let st_peft = safetensors::SafeTensors::open(peft_ad_dir.join("adapter_model.safetensors"), Device::Cpu).unwrap();
            assert!(st_peft.names().all(|n| !n.contains("switch_mlp")));
            for e in 0..4 {
                let ka = format!("base_model.model.model.layers.0.mlp.experts.{e}.gate_proj.lora_A.weight");
                let kb = format!("base_model.model.model.layers.0.mlp.experts.{e}.gate_proj.lora_B.weight");
                assert_eq!(st_peft.get(&ka).unwrap().shape(), &[4, moe_synth::D]);
                assert_eq!(st_peft.get(&kb).unwrap().shape(), &[moe_synth::I, 4]);
            }

            // Reload 2-D PEFT adapter into fresh model: logits and adapter arrays are bit-identical!
            let mut m_from_peft = LlamaModel::load(&hf_dir, dev).unwrap();
            LoraAdapter::load_into(&peft_ad_dir, &mut m_from_peft).unwrap();
            assert_eq!(logits_bits(&m_from_peft, &TOKENS), unmerged_bits, "{dt:?} {dev:?}: PEFT 2-D reload != trained");

            // Merge & export from HF `src_dir` -> writes 2-D `mlp.experts.{0..4}.*` safetensors!
            let out_hf = tmp_dir(&format!("moe-merged-hf-{dt:?}-{di}"));
            let ad = m_from_peft.adapter.clone().unwrap();
            save_merged_checkpoint(&mut m_from_peft, &ad, &hf_dir, &out_hf, None).unwrap();
            let st_out_hf = safetensors::SafeTensors::open(out_hf.join("model.safetensors"), Device::Cpu).unwrap();
            assert!(st_out_hf.names().any(|n| n == "model.layers.0.mlp.experts.3.down_proj.weight"));
            assert!(st_out_hf.names().all(|n| !n.contains("switch_mlp")));

            if dt == Dtype::F32 {
                let merged_f32 = logits_f32(&m_from_peft, &TOKENS);
                let g = row_gap(&merged_f32, &unmerged_f32, moe_synth::V);
                assert!(g <= 1e-5, "{dev:?}: MoE f32 merged vs unmerged gap {g:.3e} > 1e-5");
            }

            let rel_hf = LlamaModel::load(&out_hf, dev).unwrap();
            let mb = logits_bits(&rel_hf, &TOKENS);
            assert_eq!(mb, logits_bits(&m_from_peft, &TOKENS));

            // Merge & export from `mlx_dir` `src_dir` -> preserves packed 3-D `mlp.switch_mlp.*`, same logits!
            let mut m_mlx = LlamaModel::load(&mlx_dir, dev).unwrap();
            LoraAdapter::load_into(&peft_ad_dir, &mut m_mlx).unwrap();
            let out_mlx = tmp_dir(&format!("moe-merged-mlx-{dt:?}-{di}"));
            let ad_mlx = m_mlx.adapter.clone().unwrap();
            save_merged_checkpoint(&mut m_mlx, &ad_mlx, &mlx_dir, &out_mlx, None).unwrap();
            let st_out_mlx = safetensors::SafeTensors::open(out_mlx.join("model.safetensors"), Device::Cpu).unwrap();
            assert!(st_out_mlx.names().any(|n| n == "model.layers.0.mlp.switch_mlp.down_proj.weight"));
            let rel_mlx = LlamaModel::load(&out_mlx, dev).unwrap();
            assert_eq!(logits_bits(&rel_mlx, &TOKENS), mb);

            merged_per_dev.push(mb);
            for d in [peft_ad_dir, mlx_ad_dir, out_hf, out_mlx] {
                let _ = std::fs::remove_dir_all(&d);
            }
        }
        assert_eq!(merged_per_dev[0], merged_per_dev[1], "MoE {dt:?}: merged GPU != CPU");
        let _ = std::fs::remove_dir_all(&mlx_dir);
        let _ = std::fs::remove_dir_all(&hf_dir);
    }
}

#[test]
fn merge_and_hf_moe_refusals_are_fail_closed_and_preserve_model() {
    // 1. MLX 4-bit quantised model refused without mutating model
    let q_spec = moe_synth::Spec::qwen3(true);
    let q_dir = moe_synth::write(&moe_synth::synth(q_spec, 601), "refuse-q4");
    let mut q_m = LlamaModel::load(&q_dir, Device::Gpu).unwrap();
    assert!(!q_m.is_dense_float());
    assert_eq!(q_m.weight_kind_summary(), "MLX 4-bit");
    let q_before = logits_bits(&q_m, &TOKENS);
    let q_ad = LoraAdapter::new(&q_m, LoraConfig::default()).unwrap();
    assert!(matches!(q_ad.merge_into(&mut q_m, None), Err(Error::Unsupported(_))));
    let bad_out_tmp = tmp_dir("refuse-q4-out");
    let bad_out = bad_out_tmp.join("must-not-exist");
    assert!(matches!(save_merged_safetensors(&mut q_m, &q_ad, &bad_out, None), Err(Error::Unsupported(_))));
    assert!(!bad_out.exists(), "failed save_merged_safetensors must not create out_dir");
    assert_eq!(logits_bits(&q_m, &TOKENS), q_before);
    let _ = std::fs::remove_dir_all(&q_dir);

    // 2. GGUF linear weight refused
    let dense_dir = tmp_dir("refuse-base");
    write_dense_checkpoint(&dense_dir, Dtype::BF16, false, false, 602);
    let mut dm = LlamaModel::load(&dense_dir, Device::Cpu).unwrap();
    let dm_ad = LoraAdapter::new(&dm, LoraConfig::default()).unwrap();
    assert!(matches!(dm_ad.merge_into(&mut dm, Some(Dtype::U32)), Err(Error::Unsupported(_))));
    assert!(matches!(LoraAdapter::merge_attached(&mut dm, None), Err(Error::InvalidArgument(_))));

    // Competing installed modules_to_save from a different adapter is refused
    let cfg_s = LoraConfig::default().with_norms().with_lm_head();
    let ad_s1 = LoraAdapter::new(&dm, cfg_s.clone()).unwrap();
    let s1_dir = tmp_dir("refuse-s1");
    ad_s1.save(&s1_dir).unwrap();
    LoraAdapter::load_into(&s1_dir, &mut dm).unwrap();
    let ad_plain = LoraAdapter::new(&dm, LoraConfig::default()).unwrap();
    assert!(matches!(ad_plain.merge_into(&mut dm, None), Err(Error::InvalidArgument(_))));
    LoraAdapter::detach_from(&mut dm).unwrap();

    // Residual steering attached is refused by save_merged_checkpoint before mutating model
    let steer_t = Array::from_slice(&[0.0f32; D], &[D], Device::Cpu).unwrap();
    dm.steer = Some(ResidualSteer::new(0, PositionTarget::Absolute(0), SteerOp::BlendTarget { target: steer_t, alpha: 0.5 }).unwrap());
    assert!(matches!(
        save_merged_checkpoint(&mut dm, &ad_plain, &dense_dir, tmp_dir("refuse-steer"), None),
        Err(Error::InvalidArgument(_))
    ));
    dm.steer = None;

    // Replace o_proj with a GGUF weight and verify `is_dense_float() == false` and `merge_into` refuses
    let gw = GgufWeight::from_blocks(
        &vec![0u8; D * (H * HD / 32) * GgufFormat::Q8_0.block_bytes()],
        GgufFormat::Q8_0,
        &[D, H * HD],
        Device::Cpu,
    )
    .unwrap();
    dm.layers[0].attn_mut().unwrap().o = Linear::Gguf { w: gw, bias: None };
    assert!(!dm.is_dense_float());
    assert_eq!(dm.weight_kind_summary(), "GGUF");
    assert!(matches!(ad_plain.merge_into(&mut dm, None), Err(Error::Unsupported(_))));

    // 3. MoE safetensors loader refusals: mixed switch_mlp + experts.0, extra experts.E, fused gate_up_proj
    let moe_text = format!(
        r#"{{"model_type":"qwen3_moe","hidden_size":{D},"num_hidden_layers":1,"num_attention_heads":{H},
        "num_key_value_heads":{HKV},"head_dim":{HD},"intermediate_size":{F},"moe_intermediate_size":{D},
        "num_experts":2,"num_experts_per_tok":1,"vocab_size":{V},"rms_norm_eps":1e-06,"rope_theta":1000000.0,"tie_word_embeddings":true}}"#
    );
    let moe_cfg = Config::from_json(&json::parse(&moe_text).unwrap()).unwrap();
    let mk_base = || {
        let mut ma = HashMap::new();
        let mut put = |k: &str, sh: &[usize]| {
            let n: usize = sh.iter().product();
            ma.insert(k.to_string(), Array::from_slice(&vec![0.05f32; n], sh, Device::Cpu).unwrap());
        };
        put("model.embed_tokens.weight", &[V, D]);
        put("model.layers.0.self_attn.q_proj.weight", &[H * HD, D]);
        put("model.layers.0.self_attn.k_proj.weight", &[HKV * HD, D]);
        put("model.layers.0.self_attn.v_proj.weight", &[HKV * HD, D]);
        put("model.layers.0.self_attn.o_proj.weight", &[D, H * HD]);
        put("model.layers.0.self_attn.q_norm.weight", &[HD]);
        put("model.layers.0.self_attn.k_norm.weight", &[HD]);
        put("model.layers.0.mlp.gate.weight", &[2, D]);
        put("model.layers.0.input_layernorm.weight", &[D]);
        put("model.layers.0.post_attention_layernorm.weight", &[D]);
        put("model.norm.weight", &[D]);
        ma
    };
    // Ambiguous: both switch_mlp and experts.0
    let mut amb = mk_base();
    amb.insert("model.layers.0.mlp.switch_mlp.gate_proj.weight".into(), Array::from_slice(&vec![0.05f32; 2 * D * D], &[2, D, D], Device::Cpu).unwrap());
    amb.insert("model.layers.0.mlp.experts.0.gate_proj.weight".into(), Array::from_slice(&vec![0.05f32; D * D], &[D, D], Device::Cpu).unwrap());
    assert!(matches!(LlamaModel::from_weights(moe_cfg.clone(), &Weights::from_arrays(amb), Device::Cpu), Err(Error::Format(_))));

    // Fused transformers v5 experts.gate_up_proj: incomplete without down_proj is refused; complete loads
    let mut v5 = mk_base();
    v5.insert("model.layers.0.mlp.experts.gate_up_proj".into(), Array::from_slice(&vec![0.05f32; 2 * 2 * D * D], &[2, 2 * D, D], Device::Cpu).unwrap());
    assert!(matches!(LlamaModel::from_weights(moe_cfg.clone(), &Weights::from_arrays(v5.clone()), Device::Cpu), Err(Error::Format(_))));
    v5.insert("model.layers.0.mlp.experts.down_proj".into(), Array::from_slice(&vec![0.05f32; 2 * D * D], &[2, D, D], Device::Cpu).unwrap());
    assert!(LlamaModel::from_weights(moe_cfg.clone(), &Weights::from_arrays(v5), Device::Cpu).is_ok());

    // Extra expert `experts.2` when `num_experts == 2`
    let mut extra = mk_base();
    for e in 0..=2 {
        for p in ["gate_proj", "up_proj", "down_proj"] {
            extra.insert(format!("model.layers.0.mlp.experts.{e}.{p}.weight"), Array::from_slice(&vec![0.05f32; D * D], &[D, D], Device::Cpu).unwrap());
        }
    }
    assert!(matches!(LlamaModel::from_weights(moe_cfg.clone(), &Weights::from_arrays(extra), Device::Cpu), Err(Error::Format(_))));

    // Partial PEFT per-expert target (`experts.0.gate_proj` without `experts.1.gate_proj`) refused
    let mut ok_moe = mk_base();
    for e in 0..2 {
        for p in ["gate_proj", "up_proj", "down_proj"] {
            ok_moe.insert(format!("model.layers.0.mlp.experts.{e}.{p}.weight"), Array::from_slice(&vec![0.05f32; D * D], &[D, D], Device::Cpu).unwrap());
        }
    }
    let moe_m = LlamaModel::from_weights(moe_cfg, &Weights::from_arrays(ok_moe), Device::Cpu).unwrap();
    let partial_cfg = LoraConfig {
        target_modules: lora::Targets::Modules(vec!["mlp.experts.0.gate_proj".into()]),
        ..LoraConfig::default()
    };
    assert!(matches!(LoraAdapter::new(&moe_m, partial_cfg), Err(Error::Unsupported(_))));

    // Review regression #1 & #3: PEFT first-match-wins when per-expert rank/alpha patterns precede
    // a broader leaf key ("gate_proj"), AND `save_peft` on `Targets::AllLinear` + anchored/dedup
    // patterns writes clean explicit `mlp.experts.{e}.*` paths (never bare `"all-linear"` or
    // duplicate JSON keys) and reloads with the exact first-match scale (32.0 / 8 = 4.0, not 1.0)!
    let peft_order_cfg = LoraConfig {
        r: 4,
        alpha: 8.0,
        target_modules: lora::Targets::AllLinear,
        rank_pattern: vec![
            ("mlp.experts.0.gate_proj".into(), 8),
            ("mlp.experts.1.gate_proj".into(), 8),
            ("gate_proj".into(), 2),
        ],
        alpha_pattern: vec![
            ("mlp.experts.0.gate_proj".into(), 32.0),
            ("mlp.experts.1.gate_proj".into(), 32.0),
            ("gate_proj".into(), 8.0),
        ],
        ..LoraConfig::default()
    };
    let ad_order = LoraAdapter::new(&moe_m, peft_order_cfg).unwrap();
    let g_layer = ad_order.get(0, Module::Gate).unwrap();
    assert_eq!((g_layer.rank(), g_layer.scale), (8, 4.0), "first-match per-expert pattern must beat trailing leaf key");

    let dedup_cfg = LoraConfig {
        r: 4,
        alpha: 8.0,
        target_modules: lora::Targets::AllLinear,
        rank_pattern: vec![
            ("^model.layers.0.mlp.switch_mlp.up_proj".into(), 6),
            ("mlp.switch_mlp.gate_proj".into(), 8),
            ("switch_mlp.gate_proj".into(), 2),
        ],
        ..LoraConfig::default()
    };
    let ad_dedup = LoraAdapter::new(&moe_m, dedup_cfg).unwrap();
    let peft_dedup_dir = tmp_dir("peft-dedup");
    ad_dedup.save_peft(&peft_dedup_dir).unwrap();
    let cfg_json = json::parse_bytes(&std::fs::read(peft_dedup_dir.join("adapter_config.json")).unwrap()).unwrap();
    let tm = cfg_json.get("target_modules").unwrap().as_array().unwrap();
    assert!(tm.iter().all(|v| !v.as_str().unwrap().contains("switch_mlp")), "AllLinear save_peft must expand to explicit expert paths");
    assert!(tm.iter().any(|v| v.as_str() == Some("model.layers.0.mlp.experts.1.gate_proj")));
    let reloaded_dedup = LoraAdapter::load(&peft_dedup_dir, &moe_m).unwrap();
    assert_eq!(reloaded_dedup.get(0, Module::Gate).unwrap().rank(), 8);
    assert_eq!(reloaded_dedup.get(0, Module::Up).unwrap().rank(), 6);

    // Review regression #2: `save_merged_checkpoint` / `save_merged_safetensors` must fail preflight
    // BEFORE mutating `model` or clearing `model.adapter` when `out_dir` holds an unwritten tensor!
    let dirty_out = tmp_dir("dirty-out");
    let stray = Array::from_slice(&[1.0f32, 2.0], &[2], Device::Cpu).unwrap();
    safetensors::save(dirty_out.join("model.safetensors"), &[("mtp.extra.weight", &stray)], &[("format", "pt")]).unwrap();
    let mut clean_m = LlamaModel::load(&dense_dir, Device::Cpu).unwrap();
    let mut nz_ad = LoraAdapter::new(&clean_m, LoraConfig { r: 2, alpha: 4.0, ..LoraConfig::all_linear() }).unwrap();
    // Make B non-zero so any premature in-place merge would visibly change `clean_m`'s weights!
    let mut params = nz_ad.params();
    for p in &mut params {
        *p = Array::from_slice(&vec![0.25f32; p.size()], p.shape(), Device::Cpu).unwrap();
    }
    nz_ad.set_params(params).unwrap();
    clean_m.adapter = Some(nz_ad.clone());
    let adapted_before = logits_bits(&clean_m, &TOKENS);
    assert!(matches!(
        save_merged_checkpoint(&mut clean_m, &nz_ad, &dense_dir, &dirty_out, None),
        Err(Error::Unsupported(_))
    ));
    assert!(clean_m.adapter.is_some(), "failed save_merged_checkpoint must leave model.adapter attached");
    assert_eq!(logits_bits(&clean_m, &TOKENS), adapted_before, "failed save_merged_checkpoint must not mutate model");
    assert!(matches!(
        save_merged_safetensors(&mut clean_m, &nz_ad, &dirty_out, None),
        Err(Error::Unsupported(_))
    ));
    assert!(clean_m.adapter.is_some(), "failed save_merged_safetensors must leave model.adapter attached");
    assert_eq!(logits_bits(&clean_m, &TOKENS), adapted_before, "failed save_merged_safetensors must not mutate model");

    for d in [dense_dir, s1_dir, peft_dedup_dir, dirty_out] {
        let _ = std::fs::remove_dir_all(&d);
    }
}

#[test]
fn unified_rustmlx_cli_subcommands_round_trip() {
    use std::process::Command;
    let bin = env!("CARGO_BIN_EXE_rustmlx");

    let help = Command::new(bin).arg("--help").output().unwrap();
    assert!(help.status.success());
    let help_txt = String::from_utf8_lossy(&help.stdout);
    for sub in [
        "generate",
        "lora-train",
        "lora-merge",
        "full-train",
        "quantize",
        "eval-ppl",
        "long-context",
        "steer",
        "device-info",
        "bench-decode",
        "bench-prefill",
        "bench-long",
    ] {
        assert!(help_txt.contains(sub), "missing {sub} in --help");
        let sub_h = Command::new(bin).args([sub, "--help"]).output().unwrap();
        assert!(sub_h.status.success(), "{sub} --help exited non-zero: {:?}", sub_h.status);
        let sub_out = String::from_utf8_lossy(&sub_h.stdout);
        assert!(sub_out.contains("usage:"), "{sub} --help missing usage: {sub_out}");
    }
    let gen_help = Command::new(bin).args(["help", "generate"]).output().unwrap();
    assert!(gen_help.status.success() && String::from_utf8_lossy(&gen_help.stdout).contains("--kv-quant"));

    let ver = Command::new(bin).arg("--version").output().unwrap();
    assert!(ver.status.success());
    assert!(String::from_utf8_lossy(&ver.stdout).starts_with("rustmlx "));

    let info = Command::new(bin).arg("device-info").output().unwrap();
    assert!(info.status.success());
    assert!(String::from_utf8_lossy(&info.stdout).contains("DeviceInfo"));

    // End-to-end `rustmlx lora-merge` CLI subcommand on a synthetic BF16 model + saved adapter
    let base_dir = tmp_dir("cli-base");
    let ad_dir = tmp_dir("cli-ad");
    let out_dir = tmp_dir("cli-out");
    write_dense_checkpoint(&base_dir, Dtype::BF16, true, false, 707);
    let mut m = LlamaModel::load(&base_dir, Device::Gpu).unwrap();
    let ad = LoraAdapter::new(&m, LoraConfig { r: 2, alpha: 4.0, ..LoraConfig::all_linear() }).unwrap();
    ad.save(&ad_dir).unwrap();
    let before = logits_bits(&m, &TOKENS);

    let merge = Command::new(bin)
        .args(["lora-merge", "--base"])
        .arg(&base_dir)
        .arg("--adapter")
        .arg(&ad_dir)
        .arg("--out")
        .arg(&out_dir)
        .output()
        .unwrap();
    assert!(merge.status.success(), "stderr: {}", String::from_utf8_lossy(&merge.stderr));
    let m_out = LlamaModel::load(&out_dir, Device::Gpu).unwrap();
    assert_eq!(logits_bits(&m_out, &TOKENS), before);
    let _ = &mut m;
    for d in [base_dir, ad_dir, out_dir] {
        let _ = std::fs::remove_dir_all(&d);
    }
}
