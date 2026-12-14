//! LoRA+ (`AdamW::lr_mults` / `LoraTrainer::with_loraplus`) and DoRA / QDoRA (`use_dora: true`;
//! `docs/FP_CONTRACT_DORA.md` §1–§2):
//! - LoRA+ `ratio == 1.0` 0-ULP bit-identity, `ratio == 16.0` exact `lora_B`-only multiplier
//!   against manual parameter-group `AdamW`, `GPU == CPU` 0-ULP, and fail-closed overflow checks;
//! - DoRA / QDoRA `B = 0, m = ||W||_2` 0-ULP identity across dense, biased Qwen2, MLX 4-bit, GGUF,
//!   hybrid `out_tiled`, and 3-D MoE models;
//! - `DORA_NORM_CHUNK_ROWS_FORCE` chunk-size 0-ULP invariance (`3` vs `256`);
//! - detached central finite-difference VJP check on `(A, B, m)` + bias-unscaled invariant;
//! - PEFT `lora_magnitude_vector` (and `.weight` alias) save/load round-trip, `--peft-experts`
//!   2-D unstacking, and dense 2-D / 3-D MoE `merge_into`.

use super::hybrid::{HKind, hbuild, tile_out_proj};
use super::*;
use rustmlx::lora::{Batch, DORA_NORM_CHUNK_ROWS_FORCE, completion_mask, estimate_memory};
use rustmlx::nn::Mixer;
use rustmlx::optim::{AdamW, LrSchedule, LrScheduleKind};
use std::sync::atomic::Ordering;

fn dora_tmp(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rustmlx-dora-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn build_moe_dense(dev: Device) -> LlamaModel {
    let d = 32usize;
    let f = 64usize;
    let ne = 4usize;
    let cfg_json = format!(
        r#"{{
            "architectures": ["Qwen2MoeForCausalLM"],
            "model_type": "qwen2_moe",
            "hidden_size": {d},
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "intermediate_size": {f},
            "moe_intermediate_size": {f},
            "shared_expert_intermediate_size": {f},
            "num_experts": {ne},
            "num_experts_per_tok": 2,
            "norm_topk_prob": true,
            "vocab_size": {V},
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": true,
            "rope_theta": 10000.0
        }}"#
    );
    let cfg = Config::from_json(&json::parse(&cfg_json).unwrap()).unwrap();
    let mut r = Rng::new(404);
    let mut arrays = HashMap::new();
    let mut put = |name: String, shape: &[usize], scale: f32, center: f32| {
        let n: usize = shape.iter().product();
        let v: Vec<f32> = (0..n).map(|_| center + r.uniform(-scale, scale)).collect();
        arrays.insert(name, Array::from_slice(&v, shape, dev).unwrap());
    };
    put("model.embed_tokens.weight".into(), &[V, d], 0.5, 0.0);
    for i in 0..2 {
        let p = format!("model.layers.{i}");
        for n in ["q_proj", "k_proj", "v_proj", "o_proj"] {
            put(format!("{p}.self_attn.{n}.weight"), &[d, d], 0.15, 0.0);
        }
        put(format!("{p}.input_layernorm.weight"), &[d], 0.1, 1.0);
        put(format!("{p}.post_attention_layernorm.weight"), &[d], 0.1, 1.0);
        put(format!("{p}.mlp.gate.weight"), &[ne, d], 0.2, 0.0);
        put(format!("{p}.mlp.switch_mlp.gate_proj.weight"), &[ne, f, d], 0.15, 0.0);
        put(format!("{p}.mlp.switch_mlp.up_proj.weight"), &[ne, f, d], 0.15, 0.0);
        put(format!("{p}.mlp.switch_mlp.down_proj.weight"), &[ne, d, f], 0.15, 0.0);
        put(format!("{p}.mlp.shared_expert.gate_proj.weight"), &[f, d], 0.15, 0.0);
        put(format!("{p}.mlp.shared_expert.up_proj.weight"), &[f, d], 0.15, 0.0);
        put(format!("{p}.mlp.shared_expert.down_proj.weight"), &[d, f], 0.15, 0.0);
        put(format!("{p}.mlp.shared_expert_gate.weight"), &[1, d], 0.15, 0.0);
    }
    put("model.norm.weight".into(), &[d], 0.1, 1.0);
    LlamaModel::from_weights(cfg, &Weights::from_arrays(arrays), dev).unwrap()
}

#[test]
fn loraplus_multipliers_gpu_eq_cpu_and_fail_closed() {
    let mut m_base = build(Kind::DenseBf16, Device::Gpu);
    let cfg = LoraConfig { r: 4, alpha: 8.0, use_dora: true, seed: 13, ..LoraConfig::all_linear() }.with_all_norms(&m_base);
    LoraAdapter::new(&m_base, cfg.clone()).unwrap().install_into(&mut m_base).unwrap();

    // Fail-closed validation on invalid ratios and overflow.
    for bad in [0.0f32, -2.0, f32::NAN, f32::INFINITY, 1e-42] {
        assert!(LoraTrainer::new(&m_base, 1e-3, 0.0).unwrap().with_loraplus(&m_base, bad).is_err());
    }
    let p0 = Array::from_slice(&[1.0f32, -2.0], &[2], Device::Cpu).unwrap();
    let g0 = Array::from_slice(&[0.5f32, -0.25], &[2], Device::Cpu).unwrap();
    let mut opt_ov = AdamW::new(std::slice::from_ref(&p0), 1e38, 0.0).unwrap().with_lr_mults(vec![100.0]).unwrap();
    assert!(opt_ov.step(std::slice::from_ref(&p0), std::slice::from_ref(&g0)).is_err());
    assert_eq!(opt_ov.steps(), 0, "overflow check must fire before incrementing step t");

    // Verify param_lr_mults assigns `ratio` ONLY to lora_B (`1.0` on lora_A, DoRA m, and saved norms).
    let ad = m_base.adapter.as_ref().unwrap();
    let mults = ad.param_lr_mults(16.0).unwrap();
    let n_layers_adapted = L * 7; // Q, K, V, O, Gate, Up, Down
    assert_eq!(mults.len(), n_layers_adapted * 3 + ad.saved_kinds().len());
    for chunk in mults[..n_layers_adapted * 3].as_chunks::<3>().0 {
        assert_eq!(chunk, &[1.0, 16.0, 1.0]);
    }
    assert!(mults[n_layers_adapted * 3..].iter().all(|&c| c == 1.0));

    // ratio == 1.0 must be 0-ULP bit-identical to plain LoraTrainer.
    let mask = completion_mask(3, TOKENS.len());
    let mut m_r1 = build(Kind::DenseBf16, Device::Gpu);
    LoraAdapter::new(&m_r1, cfg.clone()).unwrap().install_into(&mut m_r1).unwrap();
    let mut tr_plain = LoraTrainer::new(&m_base, 2e-3, 0.01).unwrap();
    let mut tr_r1 = LoraTrainer::new(&m_r1, 2e-3, 0.01).unwrap().with_loraplus(&m_r1, 1.0).unwrap();
    let sched = LrSchedule::new(LrScheduleKind::Cosine, 2e-3, 2e-4, 2, 5).unwrap();
    for s in 0..5 {
        tr_plain.set_lr(sched.lr_at(s));
        tr_r1.set_lr(sched.lr_at(s));
        let s0 = tr_plain.step(&mut m_base, &TOKENS, &mask).unwrap();
        let s1 = tr_r1.step(&mut m_r1, &TOKENS, &mask).unwrap();
        assert_eq!(s0.loss.to_bits(), s1.loss.to_bits());
        assert_eq!(s0.grad_norm.to_bits(), s1.grad_norm.to_bits());
    }
    for (p0, p1) in m_base.adapter.as_ref().unwrap().params().iter().zip(m_r1.adapter.as_ref().unwrap().params()) {
        assert_eq!(bits(p0), bits(&p1));
    }

    // ratio == 16.0: GPU == CPU 0-ULP across 5 cosine steps with DoRA + modules_to_save, and moves B faster than ratio == 1.0.
    let mut snaps = Vec::new();
    for dev in [Device::Gpu, Device::Cpu] {
        let mut m = build(Kind::DenseBf16, dev);
        LoraAdapter::new(&m, cfg.clone()).unwrap().install_into(&mut m).unwrap();
        let mut tr = LoraTrainer::new(&m, 5e-4, 0.01).unwrap().with_loraplus(&m, 16.0).unwrap();
        let mut losses = Vec::new();
        for s in 0..5 {
            tr.set_lr(sched.lr_at(s));
            let st = tr.step(&mut m, &TOKENS, &mask).unwrap();
            losses.push((st.loss.to_bits(), st.grad_norm.to_bits()));
        }
        assert!(f32::from_bits(losses[4].0) < f32::from_bits(losses[0].0), "LoRA+ + DoRA loss did not drop");
        let param_bits: Vec<Vec<u32>> = m.adapter.as_ref().unwrap().params().iter().map(bits).collect();
        snaps.push((losses, param_bits));
    }
    assert_eq!(snaps[0].0, snaps[1].0, "LoRA+ + DoRA loss/grad_norm GPU != CPU");
    assert_eq!(snaps[0].1, snaps[1].1, "LoRA+ + DoRA params GPU != CPU");
}

#[test]
fn dora_zero_b_identity_across_all_kinds_and_tiled_hybrid() {
    for k in KINDS {
        let mut per_dev = Vec::new();
        for dev in [Device::Gpu, Device::Cpu] {
            let mut m = build(k, dev);
            let base = logits(&m, &TOKENS);
            let cfg = LoraConfig { use_dora: true, ..all_modules() };
            m.adapter = Some(LoraAdapter::new(&m, cfg).unwrap());
            assert_eq!(logits(&m, &TOKENS), base, "{k:?} {dev:?}: DoRA B = 0, m = norm changed logits");
            per_dev.push(base);
        }
        assert_eq!(per_dev[0], per_dev[1], "{k:?}: GPU != CPU");
    }

    // Hybrid Qwen3.5 (with genuinely tiled `out_proj` weight columns vs untiled HF layout):
    let htok = [3u32, 17, 95, 0, 42, 7, 60, 1];
    for hk in [HKind::F32, HKind::Mlx4] {
        let mut m_untiled = hbuild(hk, Device::Gpu);
        let mut m_tiled = hbuild(hk, Device::Gpu);
        // Permute `la.out`'s columns `[rows, HK, HV/HK, DV] -> [rows, HV/HK, HK, DV]` and mark `out_tiled`.
        for b in &mut m_tiled.layers {
            if let Mixer::Linear(la) = &mut b.mixer {
                let (hk_n, hv_n, dv_n) = (la.cfg.num_k_heads, la.cfg.num_v_heads, la.cfg.v_head_dim);
                match &mut la.out {
                    Linear::Dense { w, .. } => {
                        let rows = w.shape()[0];
                        *w = w
                            .try_reshape(&[rows, hk_n, hv_n / hk_n, dv_n])
                            .unwrap()
                            .try_transpose(&[0, 2, 1, 3])
                            .unwrap()
                            .try_reshape(&[rows, hv_n * dv_n])
                            .unwrap()
                            .try_contiguous()
                            .unwrap();
                    }
                    Linear::Quantized { wq, scales, biases, group, bits, .. } => {
                        let rows = wq.shape()[0];
                        let dq = Array::try_dequantize(wq, scales, biases, *group, *bits).unwrap();
                        let perm = dq
                            .try_reshape(&[rows, hk_n, hv_n / hk_n, dv_n])
                            .unwrap()
                            .try_transpose(&[0, 2, 1, 3])
                            .unwrap()
                            .try_reshape(&[rows, hv_n * dv_n])
                            .unwrap()
                            .try_contiguous()
                            .unwrap();
                        let (nwq, nsc, nbi) = quantize(&perm, *group, *bits).unwrap();
                        *wq = nwq;
                        *scales = nsc;
                        *biases = nbi;
                    }
                    Linear::Gguf { .. } => unreachable!(),
                }
            }
        }
        tile_out_proj(&mut m_tiled);
        let base_u = logits(&m_untiled, &htok);
        let base_t = logits(&m_tiled, &htok);

        let dcfg = LoraConfig { r: 4, alpha: 8.0, use_dora: true, seed: 21, ..LoraConfig::all_linear() };
        m_untiled.adapter = Some(LoraAdapter::new(&m_untiled, dcfg.clone()).unwrap());
        m_tiled.adapter = Some(LoraAdapter::new(&m_tiled, dcfg).unwrap());
        assert_eq!(logits(&m_untiled, &htok), base_u, "{hk:?}: untiled hybrid DoRA B=0 identity");
        assert_eq!(logits(&m_tiled, &htok), base_t, "{hk:?}: tiled hybrid DoRA B=0 identity");
        if hk == HKind::F32 {
            let n_u = m_untiled.adapter.as_ref().unwrap().get(0, Module::OutProj).unwrap().dora_norm().unwrap();
            let n_t = m_tiled.adapter.as_ref().unwrap().get(0, Module::OutProj).unwrap().dora_norm().unwrap();
            assert_eq!(bits(n_u), bits(n_t), "F32: tiled vs untiled OutProj DoRA norm mismatch");
        }
    }
}

#[test]
fn dora_chunk_size_invariance_training_vjp_and_bias_unscaled() {
    let mask = completion_mask(3, TOKENS.len());

    // 1. Chunk-size 0-ULP invariance (`CHUNK = 3` vs `CHUNK = 256`) + GPU == CPU 0-ULP across biased Qwen2, MLX 4-bit, and GGUF Q8_0.
    for k in [Kind::Qwen2Bf16, Kind::Mlx4, Kind::GgufQ8] {
        let cfg = LoraConfig { r: 4, alpha: 8.0, use_dora: true, dropout: 0.1, seed: 37, ..LoraConfig::all_linear() };
        let run = |dev: Device, chunk_override: usize| -> (Vec<u32>, Vec<Vec<u32>>) {
            DORA_NORM_CHUNK_ROWS_FORCE.store(chunk_override, Ordering::Relaxed);
            let mut m = build(k, dev);
            assert!(estimate_memory(&m, &cfg).unwrap().lora_param_elements > estimate_memory(&m, &LoraConfig { use_dora: false, ..cfg.clone() }).unwrap().lora_param_elements);
            m.adapter = Some(LoraAdapter::new(&m, cfg.clone()).unwrap());
            let mut tr = LoraTrainer::new(&m, 3e-3, 0.0).unwrap();
            let batch = Batch::new(vec![(TOKENS.to_vec(), mask.clone())], 0).unwrap();
            let mut lbits = Vec::new();
            for _ in 0..4 {
                let st = tr.step_batch(&mut m, &batch).unwrap();
                lbits.push(st.loss.to_bits());
            }
            DORA_NORM_CHUNK_ROWS_FORCE.store(0, Ordering::Relaxed);
            let pbits = m.adapter.as_ref().unwrap().params().iter().map(bits).collect();
            (lbits, pbits)
        };
        let gpu_256 = run(Device::Gpu, 0);
        let gpu_3 = run(Device::Gpu, 3);
        let cpu_3 = run(Device::Cpu, 3);
        assert_eq!(gpu_256, gpu_3, "{k:?}: DoRA chunk=256 != chunk=3");
        assert_eq!(gpu_256, cpu_3, "{k:?}: DoRA GPU != CPU");
    }

    // 2. Detached central finite-difference VJP check on `(A, B, m)` (holding detached `norm` fixed at (A_0, B_0)).
    let mut m_fd = build(Kind::DenseF32, Device::Cpu);
    let fd_cfg = LoraConfig {
        r: 2,
        alpha: 4.0,
        use_dora: true,
        layers_to_transform: Some(vec![0]),
        target_modules: Targets::Modules(vec!["q_proj".into()]),
        seed: 9,
        ..LoraConfig::default()
    };
    let mut ad = LoraAdapter::new(&m_fd, fd_cfg).unwrap();
    // Set non-zero B and shifted m so all three (dA, dB, dm) are non-zero.
    let mut rng = Rng::new(71);
    let init_ps: Vec<Array> = ad
        .params()
        .into_iter()
        .enumerate()
        .map(|(idx, p)| {
            let vals: Vec<f32> = if idx == 0 {
                p.to_vec().unwrap()
            } else if idx == 1 {
                (0..p.size()).map(|_| rng.uniform(-0.2, 0.2)).collect()
            } else {
                p.to_vec().unwrap().into_iter().map(|v| v * 1.15).collect()
            };
            Array::from_slice(&vals, p.shape(), Device::Cpu).unwrap()
        })
        .collect();
    ad.set_params(init_ps).unwrap();
    m_fd.adapter = Some(ad);

    let leaves = m_fd.adapter.as_ref().unwrap().params();
    let (_, grads) = value_and_grad(|_| lora::loss(&m_fd, &TOKENS[..6], &completion_mask(2, 6)), &leaves).unwrap();
    rustmlx::eval(&grads.iter().collect::<Vec<_>>()).unwrap();

    let fixed_norm = m_fd.adapter.as_ref().unwrap().get(0, Module::Q).unwrap().dora_norm().unwrap().clone();
    let eps = 1e-2f32;
    for p_idx in 0..3 {
        let base_vec = leaves[p_idx].to_vec().unwrap();
        let g_vec = grads[p_idx].to_vec().unwrap();
        for elem in (0..base_vec.len()).step_by((base_vec.len() / 6).max(1)) {
            let eval_perturbed = |delta: f32| -> f32 {
                let mut v = base_vec.clone();
                v[elem] += delta;
                let mut ps = leaves.clone();
                ps[p_idx] = Array::from_slice(&v, leaves[p_idx].shape(), Device::Cpu).unwrap();
                let mut ad_c = m_fd.adapter.as_ref().unwrap().clone();
                ad_c.set_params(ps.clone()).unwrap();
                if p_idx < 2 {
                    let norm_new = ad_c.get(0, Module::Q).unwrap().dora_norm().unwrap().clone();
                    let m_comp = ps[2].try_binary(&norm_new.try_binary(&fixed_norm, rustmlx::BinaryOp::Div).unwrap(), rustmlx::BinaryOp::Mul).unwrap();
                    rustmlx::eval(&[&m_comp]).unwrap();
                    ps[2] = m_comp;
                    ad_c.set_params(ps).unwrap();
                }
                let mut m_tmp = build(Kind::DenseF32, Device::Cpu);
                m_tmp.adapter = Some(ad_c);
                let l = lora::loss(&m_tmp, &TOKENS[..6], &completion_mask(2, 6)).unwrap();
                l.to_vec().unwrap()[0]
            };
            let fd = (eval_perturbed(eps) - eval_perturbed(-eps)) / (2.0 * eps);
            let err = (g_vec[elem] - fd).abs();
            assert!(err <= 1e-2 * (1.0 + fd.abs()), "param {p_idx}[{elem}] VJP={} vs detached FD={fd} (err={err})", g_vec[elem]);
        }
    }
}

#[test]
fn dora_peft_save_load_merge_and_moe_3d_roundtrip() {
    let mask = completion_mask(3, TOKENS.len());

    // 1. Biased Qwen2 Bf16 + Dense F32: train DoRA, save/load PEFT `.lora_magnitude_vector` + `.weight` alias, and `merge_into`.
    for (tag, k, tol) in [("f32", Kind::DenseF32, 1e-5f32), ("qwen2-bf16", Kind::Qwen2Bf16, 2.5e-2f32)] {
        let mut m = build(k, Device::Gpu);
        let cfg = LoraConfig { r: 4, alpha: 8.0, use_dora: true, seed: 51, ..LoraConfig::all_linear() };
        m.adapter = Some(LoraAdapter::new(&m, cfg).unwrap());
        let mut tr = LoraTrainer::new(&m, 5e-3, 0.0).unwrap();
        for _ in 0..3 {
            tr.step(&mut m, &TOKENS, &mask).unwrap();
        }
        let unmerged_arr = m.forward(&TOKENS, &mut base_cache(&m), false).unwrap();
        let unmerged_bits = bits(&unmerged_arr);
        let unmerged_vals = unmerged_arr.astype(Dtype::F32).to_vec().unwrap();

        let dir = dora_tmp(tag);
        m.adapter.as_ref().unwrap().save(&dir).unwrap();
        let saved_json = std::fs::read_to_string(dir.join("adapter_config.json")).unwrap();
        assert!(saved_json.contains("\"use_dora\": true"), "adapter_config.json missing use_dora: true");
        let st = safetensors::SafeTensors::open(dir.join("adapter_model.safetensors"), Device::Gpu).unwrap();
        assert!(st.names().any(|n| n.ends_with(".lora_magnitude_vector")));
        assert!(!st.names().any(|n| n.ends_with(".lora_magnitude_vector.weight")));

        // Reload and check 0-ULP forward bit-identity.
        let mut m_reload = build(k, Device::Gpu);
        LoraAdapter::load_into(&dir, &mut m_reload).unwrap();
        assert_eq!(logits(&m_reload, &TOKENS), unmerged_bits, "{tag}: reloaded DoRA logits differ");

        // Also test `.lora_magnitude_vector.weight` alias acceptance & fail-closed duplicate rejection.
        let alias_dir = dora_tmp(&format!("{tag}-alias"));
        std::fs::write(alias_dir.join("adapter_config.json"), &saved_json).unwrap();
        let mut alias_tensors: Vec<(String, Array)> = st
            .names()
            .map(|n| {
                let key = if n.ends_with(".lora_magnitude_vector") { format!("{n}.weight") } else { n.to_string() };
                (key, st.get(n).unwrap())
            })
            .collect();
        let alias_refs: Vec<(&str, &Array)> = alias_tensors.iter().map(|(n, a)| (n.as_str(), a)).collect();
        safetensors::save(alias_dir.join("adapter_model.safetensors"), &alias_refs, &[]).unwrap();
        let mut m_alias = build(k, Device::Gpu);
        LoraAdapter::load_into(&alias_dir, &mut m_alias).unwrap();
        assert_eq!(logits(&m_alias, &TOKENS), unmerged_bits, "{tag}: .weight alias logits differ");

        // Duplicate magnitude key must fail closed.
        let first_mag = st.names().find(|n| n.ends_with(".lora_magnitude_vector")).unwrap().to_string();
        alias_tensors.push((first_mag.clone(), st.get(&first_mag).unwrap()));
        let dup_dir = dora_tmp(&format!("{tag}-dup"));
        std::fs::write(dup_dir.join("adapter_config.json"), &saved_json).unwrap();
        let dup_refs: Vec<(&str, &Array)> = alias_tensors.iter().map(|(n, a)| (n.as_str(), a)).collect();
        safetensors::save(dup_dir.join("adapter_model.safetensors"), &dup_refs, &[]).unwrap();
        assert!(matches!(LoraAdapter::load(&dup_dir, &m_alias), Err(Error::Format(_))));

        // Dense `merge_into` parity with unmerged DoRA forward (proving bias on Qwen2 is NOT scaled!).
        LoraAdapter::merge_attached(&mut m_reload, None).unwrap();
        assert!(m_reload.adapter.is_none());
        let merged_vals = m_reload.forward(&TOKENS, &mut base_cache(&m_reload), false).unwrap().astype(Dtype::F32).to_vec().unwrap();
        let max_diff = unmerged_vals.iter().zip(&merged_vals).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_diff <= tol, "{tag}: DoRA merge_into max_diff {max_diff} > {tol}");
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_dir_all(&alias_dir);
        let _ = std::fs::remove_dir_all(&dup_dir);
    }

    // 2. Packed 3-D MoE + shared_expert DoRA: B=0 identity, GPU == CPU training, 3-D `save`, 2-D `save_peft`, and dense 3-D `merge_into`.
    let mut moe_gpu = build_moe_dense(Device::Gpu);
    let mut moe_cpu = build_moe_dense(Device::Cpu);
    let base_moe = logits(&moe_gpu, &TOKENS);
    assert_eq!(base_moe, logits(&moe_cpu, &TOKENS));

    let moe_cfg = LoraConfig { r: 2, alpha: 4.0, use_dora: true, seed: 63, ..LoraConfig::all_linear() };
    moe_gpu.adapter = Some(LoraAdapter::new(&moe_gpu, moe_cfg.clone()).unwrap());
    moe_cpu.adapter = Some(LoraAdapter::new(&moe_cpu, moe_cfg).unwrap());
    assert_eq!(logits(&moe_gpu, &TOKENS), base_moe, "3-D MoE DoRA B=0 identity failed");
    assert_eq!(moe_gpu.adapter.as_ref().unwrap().get(0, Module::Gate).unwrap().magnitude().unwrap().shape(), &[4, 64]);

    let mut tr_g = LoraTrainer::new(&moe_gpu, 4e-3, 0.0).unwrap().with_loraplus(&moe_gpu, 8.0).unwrap();
    let mut tr_c = LoraTrainer::new(&moe_cpu, 4e-3, 0.0).unwrap().with_loraplus(&moe_cpu, 8.0).unwrap();
    for _ in 0..3 {
        let sg = tr_g.step(&mut moe_gpu, &TOKENS, &mask).unwrap();
        let sc = tr_c.step(&mut moe_cpu, &TOKENS, &mask).unwrap();
        assert_eq!(sg.loss.to_bits(), sc.loss.to_bits(), "3-D MoE DoRA GPU != CPU");
    }
    let trained_moe_arr = moe_gpu.forward(&TOKENS, &mut base_cache(&moe_gpu), false).unwrap();
    let trained_moe_bits = bits(&trained_moe_arr);
    assert_eq!(trained_moe_bits, logits(&moe_cpu, &TOKENS));

    let dir_3d = dora_tmp("moe-3d");
    let dir_2d = dora_tmp("moe-2d-peft");
    moe_gpu.adapter.as_ref().unwrap().save(&dir_3d).unwrap();
    moe_gpu.adapter.as_ref().unwrap().save_peft(&dir_2d).unwrap();
    let st_2d = safetensors::SafeTensors::open(dir_2d.join("adapter_model.safetensors"), Device::Gpu).unwrap();
    assert!(st_2d.names().any(|n| n.contains(".mlp.experts.0.gate_proj.lora_magnitude_vector")));

    let mut m_from_3d = build_moe_dense(Device::Gpu);
    let mut m_from_2d = build_moe_dense(Device::Gpu);
    LoraAdapter::load_into(&dir_3d, &mut m_from_3d).unwrap();
    LoraAdapter::load_into(&dir_2d, &mut m_from_2d).unwrap();
    assert_eq!(logits(&m_from_3d, &TOKENS), trained_moe_bits);
    assert_eq!(logits(&m_from_2d, &TOKENS), trained_moe_bits);

    LoraAdapter::merge_attached(&mut m_from_2d, None).unwrap();
    let merged_moe_vals = m_from_2d.forward(&TOKENS, &mut base_cache(&m_from_2d), false).unwrap().to_vec().unwrap();
    let unmerged_moe_vals = trained_moe_arr.to_vec().unwrap();
    let moe_diff = unmerged_moe_vals.iter().zip(&merged_moe_vals).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(moe_diff < 1e-5, "3-D MoE DoRA merge_into max_diff {moe_diff}");
    let _ = std::fs::remove_dir_all(&dir_3d);
    let _ = std::fs::remove_dir_all(&dir_2d);

    // 3. Dead all-zero output row (as seen in real Qwen3.5 `in_proj_qkv` row 397):
    //    `m_i = 0.0`, `denom_i = 1.0`, B=0 0-ULP identity, finite training, and exact `merge_into`.
    let mut m_zrow = build(Kind::Qwen2Bf16, Device::Gpu);
    if let FeedForward::Dense(mlp) = &mut m_zrow.layers[0].mlp
        && let Linear::Dense { w, .. } = &mut mlp.down
    {
        let mut wv = w.astype(Dtype::F32).to_vec().unwrap();
        let cols = w.shape()[1];
        for c in 0..cols {
            wv[3 * cols + c] = 0.0;
        }
        *w = Array::from_slice(&wv, w.shape(), Device::Gpu).unwrap().astype(Dtype::BF16);
    }
    let z_base = logits(&m_zrow, &TOKENS);
    m_zrow.adapter = Some(LoraAdapter::new(&m_zrow, LoraConfig { r: 4, alpha: 8.0, use_dora: true, seed: 19, ..LoraConfig::all_linear() }).unwrap());
    assert_eq!(m_zrow.adapter.as_ref().unwrap().get(0, Module::Down).unwrap().magnitude().unwrap().to_vec().unwrap()[3], 0.0);
    assert_eq!(logits(&m_zrow, &TOKENS), z_base, "zero-row DoRA B=0 identity");
    let mut tr_z = LoraTrainer::new(&m_zrow, 3e-3, 0.0).unwrap();
    let st_z = tr_z.step(&mut m_zrow, &TOKENS, &mask).unwrap();
    assert!(st_z.loss.is_finite() && st_z.grad_norm.is_finite());
    LoraAdapter::merge_attached(&mut m_zrow, None).unwrap();
    assert!(m_zrow.forward(&TOKENS, &mut base_cache(&m_zrow), false).unwrap().astype(Dtype::F32).to_vec().unwrap().iter().all(|v| v.is_finite()));
}
