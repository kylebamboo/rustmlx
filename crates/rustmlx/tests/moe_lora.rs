#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! LoRA / QLoRA on Mixture-of-experts models (attention, packed experts, and shared_expert,
//! docs/FP_CONTRACT_MOE_LORA.md; router and shared_expert_gate stay frozen). Covers `GatherMatmul`
//! deterministic weight gradients (`dW`), B = 0 identity and `-0` preservation, GPU == CPU == rerun
//! training with dropout/batching/accumulation/modules_to_save on dense, MLX-4bit, and GGUF MoE
//! models, PEFT save/load round-trips, refusals, and order/rounding mutation checks.

#[path = "support/moe_synth.rs"]
mod moe_synth;

use moe_synth::*;
use reference::dtype::Dtype;
use reference::rng::Rng;
use rustmlx::grad::{value_and_grad, vjp};
use rustmlx::lora::{self, LoraAdapter, LoraConfig, LoraLayer, LoraTrainer, Module};
use rustmlx::nn::LlamaModel;
use rustmlx::{Array, Device, Error, GgufFormat, GgufWeight, optim, safetensors};
use std::path::PathBuf;
use std::sync::Mutex;

static SERIAL: Mutex<()> = Mutex::new(());

const SEQ: [u32; 17] = [5, 11, 23, 47, 3, 7, 15, 31, 63, 31, 15, 7, 3, 1, 2, 4, 8];

fn model_dir(dt: Dtype) -> PathBuf {
    let spec = Spec { quant_experts: true, quant_attn: false, shared: true, norm_topk: true, experts: E, k: KSEL, dtype: dt };
    write(&synth(spec, 41), &format!("lora-{dt:?}"))
}

fn bits(a: &Array) -> Vec<u32> {
    a.to_bits().unwrap()
}

fn logits(m: &LlamaModel) -> Vec<u32> {
    bits(&m.forward(&SEQ, &mut m.new_cache(), false).unwrap())
}

#[test]
fn zero_b_adapters_leave_moe_logits_unchanged() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    for dt in [Dtype::BF16, Dtype::F32] {
        let dir = model_dir(dt);
        let mut per_dev = vec![];
        for dev in [Device::Gpu, Device::Cpu] {
            let mut m = LlamaModel::load(&dir, dev).unwrap();
            let base = logits(&m);
            m.adapter = Some(LoraAdapter::new(&m, LoraConfig::default()).unwrap());
            assert_eq!(logits(&m), base, "{dt:?} {dev:?}: B = 0 adapters changed the MoE model's logits");
            per_dev.push(base);
        }
        assert_eq!(per_dev[0], per_dev[1], "{dt:?}: GPU != CPU");
    }
}

#[test]
fn zero_b_gradients_and_frozen_experts() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let mask = lora::completion_mask(4, SEQ.len());
    let mut m = LlamaModel::load(model_dir(Dtype::F32), Device::Gpu).unwrap();
    m.adapter = Some(LoraAdapter::new(&m, LoraConfig::default()).unwrap());
    let params = m.adapter.as_ref().unwrap().params();
    let (_, g) = value_and_grad(|_| lora::loss(&m, &SEQ, &mask), &params).unwrap();
    // params are ordered layer, module, then A before B
    let ga: Vec<Array> = g.iter().step_by(2).cloned().collect();
    let gb: Vec<Array> = g.iter().skip(1).step_by(2).cloned().collect();
    for a in &ga {
        assert!(bits(a).iter().all(|&b| b == 0), "dA is not exactly +0 at B = 0");
    }
    let nb = optim::grad_norm(&gb).unwrap().to_vec().unwrap()[0];
    assert!(nb.is_finite() && nb > 0.0, "dB norm {nb} through the MoE layers");
    // the frozen arrays (router, packed experts, shared expert, attention base) are untouched
    let frozen: Vec<Vec<u32>> = lora::base_arrays(&m).iter().map(bits).collect();
    let mut tr = LoraTrainer::new(&m, 1e-2, 0.0).unwrap();
    tr.step(&mut m, &SEQ, &mask).unwrap();
    assert_eq!(lora::base_arrays(&m).iter().map(bits).collect::<Vec<_>>(), frozen, "training changed a frozen array");
    let params = m.adapter.as_ref().unwrap().params();
    let g = value_and_grad(|_| lora::loss(&m, &SEQ, &mask), &params).unwrap().1;
    let ga: Vec<Array> = g.iter().step_by(2).cloned().collect();
    assert!(optim::grad_norm(&ga).unwrap().to_vec().unwrap()[0] > 0.0, "dA still 0 after a step");
}

/// (losses, grad norms, adapter bits) of `steps` LoRA steps.
fn fine_tune(dev: Device, steps: usize) -> (Vec<u32>, Vec<u32>, Vec<Vec<u32>>) {
    let mask = lora::completion_mask(4, SEQ.len());
    let mut m = LlamaModel::load(model_dir(Dtype::F32), dev).unwrap();
    m.adapter = Some(LoraAdapter::new(&m, LoraConfig { seed: 7, ..LoraConfig::default() }).unwrap());
    let mut tr = LoraTrainer::new(&m, 5e-3, 0.0).unwrap();
    let (mut losses, mut norms) = (vec![], vec![]);
    for _ in 0..steps {
        let s = tr.step(&mut m, &SEQ, &mask).unwrap();
        losses.push(s.loss.to_bits());
        norms.push(s.grad_norm.to_bits());
    }
    (losses, norms, m.adapter.as_ref().unwrap().params().iter().map(bits).collect())
}

#[test]
fn moe_lora_fine_tuning_is_bit_identical() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let steps = 10;
    let gpu = fine_tune(Device::Gpu, steps);
    assert_eq!(fine_tune(Device::Cpu, steps), gpu, "GPU != CPU");
    assert_eq!(fine_tune(Device::Gpu, steps), gpu, "rerun differs");
    let (losses, norms) = (&gpu.0, &gpu.1);
    let f = |b: u32| f32::from_bits(b);
    assert!(f(losses[steps - 1]) < f(losses[0]), "loss did not decrease: {} -> {}", f(losses[0]), f(losses[steps - 1]));
    let (n0, n9) = (f(norms[0]), f(norms[steps - 1]));
    assert!(n0.is_finite() && n0 > 0.0 && n9 < 100.0 * n0 && n9 > n0 / 100.0, "grad norm {n0} -> {n9}");
}

#[test]
fn gather_matmul_weight_grad_matches_oracle_and_fd() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let (t, s, e, n, k) = (5usize, 2usize, 6usize, 4usize, 7usize);
    let mut r = Rng::new(777);
    let xv: Vec<f32> = (0..t * s * k).map(|_| r.uniform(-1.0, 1.0)).collect();
    let wv: Vec<f32> = (0..e * n * k).map(|_| r.uniform(-1.0, 1.0)).collect();
    let gv: Vec<f32> = (0..t * s * n).map(|_| r.uniform(-1.0, 1.0)).collect();
    // Includes repeated experts (0, 2), an unused expert (4), and an out-of-range id (99)
    let idxv: [u32; 10] = [2, 0, 5, 2, 1, 99, 0, 3, 2, 5];

    for dt in [Dtype::F32, Dtype::BF16, Dtype::F16] {
        let mut per_dev = vec![];
        for dev in [Device::Gpu, Device::Cpu] {
            let x = Array::from_slice(&xv, &[t, s, k], dev).unwrap().astype(dt);
            let w = Array::from_slice(&wv, &[e, n, k], dev).unwrap().astype(dt);
            let g = Array::from_slice(&gv, &[t, s, n], dev).unwrap().astype(dt);
            let idx = Array::from_indices(&idxv, &[t, s], dev).unwrap();
            let (ys, gs) = vjp(|p| Ok(vec![p[0].try_gather_matmul(&idx, &p[1])?]), &[x.clone(), w.clone()], std::slice::from_ref(&g)).unwrap();
            assert_eq!(ys[0].shape(), &[t, s, n]);
            assert_eq!(gs[0].shape(), &[t, s, k]);
            assert_eq!(gs[1].shape(), &[e, n, k]);
            // Unused expert 4 gets exact +0 bits
            let dw_bits = bits(&gs[1]);
            assert!(dw_bits[4 * n * k..5 * n * k].iter().all(|&b| b == 0), "{dt:?} {dev:?}: unused expert non-zero");

            // Host oracle: ascending row-major (t, slot) accumulation in f32, rounded once to dt
            let xf: Vec<f32> = x.astype(Dtype::F32).to_vec().unwrap();
            let gf: Vec<f32> = g.astype(Dtype::F32).to_vec().unwrap();
            let mut want = vec![0.0f32; e * n * k];
            for (row, &ex_u) in idxv.iter().enumerate() {
                let ex = ex_u as usize;
                if ex >= e {
                    continue;
                }
                for ni in 0..n {
                    for ki in 0..k {
                        let prod = dt.load(dt.store(reference::ops::mul(gf[row * n + ni], xf[row * k + ki])));
                        let off = (ex * n + ni) * k + ki;
                        want[off] = reference::ops::add(want[off], prod);
                    }
                }
            }
            let want_bits: Vec<u32> = want.iter().map(|&v| dt.store(v)).collect();
            assert_eq!(dw_bits, want_bits, "{dt:?} {dev:?}: dW != host oracle");
            per_dev.push((bits(&gs[0]), dw_bits));
        }
        assert_eq!(per_dev[0], per_dev[1], "{dt:?}: GatherMatmul VJP GPU != CPU");
    }

    // Order mutation: permuting accumulation order for expert 2 (`(1e8 + 1.0) - 1e8 == 0.0` vs
    // `(1e8 - 1e8) + 1.0 == 1.0` in f32) changes bits -> order sensitivity proved!
    let mut big_g = vec![0.0f32; 3 * n];
    let big_x = vec![1.0f32; 3 * k];
    big_g[0] = 1e8;
    big_g[n] = 1.0;
    big_g[2 * n] = -1e8;
    let gx_a = Array::from_slice(&big_g, &[3, 1, n], Device::Gpu).unwrap();
    let xx_a = Array::from_slice(&big_x, &[3, 1, k], Device::Gpu).unwrap();
    let wa = Array::from_slice(&vec![0.0f32; e * n * k], &[e, n, k], Device::Gpu).unwrap();
    let ia = Array::from_indices(&[2u32, 2, 2], &[3, 1], Device::Gpu).unwrap();
    let (_, gs_fwd) = vjp(|p| Ok(vec![p[0].try_gather_matmul(&ia, &p[1])?]), &[xx_a, wa.clone()], &[gx_a]).unwrap();
    let mut perm_g = vec![0.0f32; 3 * n];
    perm_g[0] = 1e8;
    perm_g[n] = -1e8;
    perm_g[2 * n] = 1.0;
    let gx_r = Array::from_slice(&perm_g, &[3, 1, n], Device::Gpu).unwrap();
    let xx_r = Array::from_slice(&big_x, &[3, 1, k], Device::Gpu).unwrap();
    let (_, gs_rev) = vjp(|p| Ok(vec![p[0].try_gather_matmul(&ia, &p[1])?]), &[xx_r, wa], &[gx_r]).unwrap();
    assert_eq!(bits(&gs_fwd[1])[2 * n * k], 0.0f32.to_bits());
    assert_eq!(bits(&gs_rev[1])[2 * n * k], 1.0f32.to_bits());
    assert_ne!(bits(&gs_fwd[1])[2 * n * k], bits(&gs_rev[1])[2 * n * k], "GatherMatmul dW order mutation was not detected");

    // T3 central finite differences on F32 for both x and w (all in-range indices)
    let idx_ok: [u32; 10] = [2, 0, 5, 2, 1, 3, 0, 3, 2, 5];
    let x = Array::from_slice(&xv, &[t, s, k], Device::Gpu).unwrap();
    let w = Array::from_slice(&wv, &[e, n, k], Device::Gpu).unwrap();
    let g = Array::from_slice(&gv, &[t, s, n], Device::Gpu).unwrap();
    let idx = Array::from_indices(&idx_ok, &[t, s], Device::Gpu).unwrap();
    let (_, gs) = value_and_grad(|p| (&p[0].try_gather_matmul(&idx, &p[1])? * &g).try_sum_axes(&[0, 1, 2], false), &[x.clone(), w.clone()]).unwrap();
    let dw = gs[1].to_vec().unwrap();
    let h = 1e-3f32;
    for &(ex, ni, ki) in &[(0, 1, 2), (2, 0, 5), (5, 3, 1)] {
        let off = (ex * n + ni) * k + ki;
        let eval_at = |delta: f32| -> f32 {
            let mut w2 = wv.clone();
            w2[off] += delta;
            let wa = Array::from_slice(&w2, &[e, n, k], Device::Gpu).unwrap();
            (&x.try_gather_matmul(&idx, &wa).unwrap() * &g).try_sum_axes(&[0, 1, 2], false).unwrap().to_vec().unwrap()[0]
        };
        let fd = (eval_at(h) - eval_at(-h)) / (2.0 * h);
        let an = dw[off];
        assert!((fd - an).abs() <= 5e-3 * an.abs().max(1.0), "dW[{ex},{ni},{ki}]: an {an} vs fd {fd}");
    }
}

#[test]
fn moe_expert_lora_identity_negative_zero_and_refusals() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());

    // 1. B = 0 on all_linear (attention + packed experts) leaves logits bit-identical on GPU & CPU
    for dt in [Dtype::BF16, Dtype::F32] {
        let dir = model_dir(dt);
        let mut per_dev = vec![];
        for dev in [Device::Gpu, Device::Cpu] {
            let mut m = LlamaModel::load(&dir, dev).unwrap();
            let base = logits(&m);
            let cfg = LoraConfig::all_linear();
            let ad = LoraAdapter::new(&m, cfg).unwrap();
            for mo in [Module::Gate, Module::Up, Module::Down] {
                let l = ad.get(0, mo).expect("expert adapter missing");
                assert_eq!(l.num_experts(), Some(E));
                assert_eq!(l.rank(), 8);
            }
            m.adapter = Some(ad);
            assert_eq!(logits(&m), base, "{dt:?} {dev:?}: all-linear B=0 changed MoE logits");
            per_dev.push(base);
        }
        assert_eq!(per_dev[0], per_dev[1], "{dt:?}: GPU != CPU");
    }

    // 2. -0 preservation through LoraLayer::apply_gathered when B = +0 (plus naive `+` mutant)
    for dev in [Device::Gpu, Device::Cpu] {
        let base = Array::from_slice(&[-0.0f32, 0.0, -0.0, 1.5, -0.0, -2.0, 0.0, -0.0], &[2, 2, 2], dev).unwrap().astype(Dtype::BF16);
        let x32 = Array::from_slice(&[1.0f32, -2.0, 3.0, 4.0, -5.0, 6.0, 7.0, -8.0, 1.0, 2.0, -3.0, 4.0], &[2, 2, 3], dev).unwrap();
        let idx = Array::from_indices(&[0u32, 1, 2, 0], &[2, 2], dev).unwrap();
        let a = Array::from_slice(&[0.25f32; 3 * 2 * 3], &[3, 2, 3], dev).unwrap();
        let b = Array::from_slice(&[0.0f32; 3 * 2 * 2], &[3, 2, 2], dev).unwrap();
        let layer = LoraLayer::new(a.clone(), b.clone(), 2.0);
        let out = layer.apply_gathered(&x32, &idx, &base).unwrap();
        assert_eq!(bits(&out), bits(&base), "{dev:?}: apply_gathered broke -0 preservation");
        // Mutant: naive `base + ((x @ A) @ B) * s` flips -0 to +0!
        let naive = (&base.astype(Dtype::F32) + &(&x32.try_gather_matmul(&idx, &a).unwrap().try_gather_matmul(&idx, &b).unwrap() * &Array::scalar(2.0, dev).unwrap())).astype(Dtype::BF16);
        assert_ne!(bits(&naive), bits(&base), "naive + mutant did not break -0");
    }

    // 3. Refusals: router gate and shared_expert_gate always refused; shared_expert refused when absent
    let m = LlamaModel::load(model_dir(Dtype::F32), Device::Cpu).unwrap();
    for bad in ["shared_expert_gate", "mlp.gate", "gate"] {
        let cfg = LoraConfig { target_modules: rustmlx::lora::Targets::Modules(vec![bad.into()]), ..LoraConfig::default() };
        assert!(matches!(LoraAdapter::new(&m, cfg), Err(Error::Unsupported(_))), "{bad} should be refused");
    }
    let no_shared_dir = write(
        &synth(Spec { quant_experts: true, quant_attn: false, shared: false, norm_topk: true, experts: E, k: KSEL, dtype: Dtype::F32 }, 42),
        "lora-no-shared",
    );
    let m_no_shared = LlamaModel::load(no_shared_dir, Device::Cpu).unwrap();
    let cfg_sh = LoraConfig { target_modules: LoraConfig::parse_targets("shared-expert").unwrap(), ..LoraConfig::default() };
    assert!(matches!(LoraAdapter::new(&m_no_shared, cfg_sh), Err(Error::Unsupported(_))), "shared-expert on non-shared MoE must be refused");
}

#[test]
fn moe_expert_lora_training_dropout_peft_and_gguf_bit_exact() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let mask = lora::completion_mask(4, SEQ.len());
    let batch = lora::Batch::new(
        vec![
            (SEQ.to_vec(), lora::completion_mask(4, SEQ.len())),
            (SEQ[..10].to_vec(), lora::completion_mask(3, 10)),
        ],
        0,
    )
    .unwrap();
    let mb2 = lora::Batch::single(&SEQ[2..14], &lora::completion_mask(3, 12)).unwrap();

    // 1. Multi-step training with attention + packed experts + dropout + rank_pattern + norms
    //    on MLX 4-bit quantised MoE (BF16) and dense MoE (F32): GPU == CPU == rerun bit-exact!
    for (dt, quant_ex) in [(Dtype::BF16, true), (Dtype::F32, false)] {
        let spec = Spec { quant_experts: quant_ex, quant_attn: false, shared: true, norm_topk: true, experts: E, k: KSEL, dtype: dt };
        let dir = write(&synth(spec, 55 + quant_ex as u64), &format!("expert-lora-{dt:?}-{quant_ex}"));
        let run = |dev: Device| {
            let mut m = LlamaModel::load(&dir, dev).unwrap();
            let frozen_experts: Vec<Vec<u32>> = m.layers.iter().flat_map(|b| match &b.mlp {
                rustmlx::nn::FeedForward::Moe(moe) => moe.gate.arrays().into_iter().chain(moe.up.arrays()).chain(moe.down.arrays()).collect::<Vec<_>>(),
                _ => vec![],
            }).map(|a| bits(&a)).collect();
            let cfg = LoraConfig {
                r: 4,
                alpha: 8.0,
                dropout: 0.1,
                rank_pattern: vec![("switch_mlp.down_proj".into(), 2)],
                seed: 13,
                ..LoraConfig::all_linear()
            }
            .with_norms();
            m.adapter = Some(LoraAdapter::new(&m, cfg).unwrap());
            let before_p: Vec<Vec<u32>> = m.adapter.as_ref().unwrap().params().iter().map(bits).collect();
            let mut tr = LoraTrainer::new(&m, 2e-2, 0.01).unwrap();
            let s1 = tr.step(&mut m, &SEQ, &mask).unwrap();
            let s2 = tr.step_batch(&mut m, &batch).unwrap();
            let s3 = tr.step_accum(&mut m, &[batch.clone(), mb2.clone()]).unwrap();
            let after_p: Vec<Vec<u32>> = m.adapter.as_ref().unwrap().params().iter().map(bits).collect();
            // Frozen base experts stayed bit-identical; expert LoRA weights moved!
            let cur_experts: Vec<Vec<u32>> = m.layers.iter().flat_map(|b| match &b.mlp {
                rustmlx::nn::FeedForward::Moe(moe) => moe.gate.arrays().into_iter().chain(moe.up.arrays()).chain(moe.down.arrays()).collect::<Vec<_>>(),
                _ => vec![],
            }).map(|a| bits(&a)).collect();
            assert_eq!(cur_experts, frozen_experts, "frozen base experts changed");
            assert_ne!(after_p, before_p, "adapter params did not move");
            // Check expert down_proj has rank 2 and moved
            let dl = m.adapter.as_ref().unwrap().get(0, Module::Down).unwrap();
            assert_eq!(dl.a.shape(), &[E, 2, I]);
            assert_eq!(dl.b.shape(), &[E, D, 2]);
            assert!(bits(&dl.b).iter().any(|&x| x != 0), "expert down_proj B stayed zero");
            ([s1, s2, s3].map(|s| (s.loss.to_bits(), s.grad_norm.to_bits(), s.targets)), after_p, logits(&m), m)
        };
        let (st_g1, p_g1, log_g1, m_gpu) = run(Device::Gpu);
        let (st_g2, p_g2, log_g2, _) = run(Device::Gpu);
        let (st_c, p_c, log_c, _) = run(Device::Cpu);
        assert_eq!((&st_g1, &p_g1, &log_g1), (&st_g2, &p_g2, &log_g2), "{dt:?}: GPU rerun diverged");
        assert_eq!((&st_g1, &p_g1, &log_g1), (&st_c, &p_c, &log_c), "{dt:?}: GPU != CPU");

        // PEFT save / load_into round-trip: verify exact switch_mlp tensor names & 3-D shapes
        let ad_dir = std::env::temp_dir().join(format!("rustmlx-moe-ad-{dt:?}-{quant_ex}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&ad_dir);
        m_gpu.adapter.as_ref().unwrap().save(&ad_dir).unwrap();
        let st = safetensors::SafeTensors::open(ad_dir.join("adapter_model.safetensors"), Device::Cpu).unwrap();
        let names: Vec<String> = st.names().map(str::to_string).collect();
        for proj in ["gate_proj", "up_proj", "down_proj"] {
            let na = format!("base_model.model.model.layers.0.mlp.switch_mlp.{proj}.lora_A.weight");
            let nb = format!("base_model.model.model.layers.0.mlp.switch_mlp.{proj}.lora_B.weight");
            assert!(names.contains(&na), "missing {na}");
            assert!(names.contains(&nb), "missing {nb}");
            assert_eq!(st.get(&na).unwrap().ndim(), 3);
            assert_eq!(st.get(&nb).unwrap().ndim(), 3);
        }
        let mut resumed = vec![];
        for dev in [Device::Gpu, Device::Cpu] {
            let mut m2 = LlamaModel::load(&dir, dev).unwrap();
            LoraAdapter::load_into(&ad_dir, &mut m2).unwrap();
            assert_eq!(logits(&m2), log_g1, "{dt:?} {dev:?}: reloaded MoE expert adapter logits differ");
            let mut tr2 = LoraTrainer::new(&m2, 1e-2, 0.0).unwrap();
            let s = tr2.step(&mut m2, &SEQ, &mask).unwrap();
            resumed.push((s.loss.to_bits(), s.grad_norm.to_bits(), logits(&m2)));
        }
        assert_eq!(resumed[0], resumed[1], "{dt:?}: resumed MoE expert training GPU != CPU");

        // Fail-closed: replacing switch_mlp tensor name with dense mlp.gate_proj fails with Format
        let bad_dir = std::env::temp_dir().join(format!("rustmlx-moe-ad-bad-{dt:?}-{quant_ex}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&bad_dir);
        std::fs::create_dir_all(&bad_dir).unwrap();
        std::fs::copy(ad_dir.join("adapter_config.json"), bad_dir.join("adapter_config.json")).unwrap();
        let bad_ts: Vec<(String, Array)> = st
            .names()
            .map(|n| {
                let renamed = n.replace("mlp.switch_mlp.gate_proj", "mlp.gate_proj");
                (renamed, st.get(n).unwrap())
            })
            .collect();
        let refs: Vec<(&str, &Array)> = bad_ts.iter().map(|(n, a)| (n.as_str(), a)).collect();
        safetensors::save(bad_dir.join("adapter_model.safetensors"), &refs, &[]).unwrap();
        let mut mf = LlamaModel::load(&dir, Device::Cpu).unwrap();
        assert!(matches!(LoraAdapter::load_into(&bad_dir, &mut mf), Err(Error::Format(_))));
    }

    // 2. GGUF Q8_0 packed experts + expert LoRA: GPU == CPU bit-exact
    let dir_f32 = write(&Spec { quant_experts: false, quant_attn: false, shared: false, norm_topk: true, experts: E, k: KSEL, dtype: Dtype::F32 }.into_synth(99), "gguf-moe-lora");
    let run_gguf = |dev: Device| {
        let mut m = LlamaModel::load(&dir_f32, dev).unwrap();
        // Replace layer 0's dense experts with Q8_0 GgufWeight packed experts
        let mut r = Rng::new(321);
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
        let base = logits(&m);
        let cfg = LoraConfig { r: 2, alpha: 4.0, seed: 5, target_modules: LoraConfig::parse_targets("attn+experts").unwrap(), ..LoraConfig::default() };
        m.adapter = Some(LoraAdapter::new(&m, cfg).unwrap());
        assert_eq!(logits(&m), base, "{dev:?}: GGUF MoE expert LoRA B=0 changed logits");
        let mut tr = LoraTrainer::new(&m, 1e-2, 0.0).unwrap();
        let s1 = tr.step(&mut m, &SEQ, &mask).unwrap();
        let s2 = tr.step(&mut m, &SEQ, &mask).unwrap();
        (s1.loss.to_bits(), s2.loss.to_bits(), s2.grad_norm.to_bits(), logits(&m))
    };
    assert_eq!(run_gguf(Device::Gpu), run_gguf(Device::Cpu), "GGUF MoE expert LoRA: GPU != CPU");
}

trait SpecExt {
    fn into_synth(self, seed: u64) -> Synth;
}
impl SpecExt for Spec {
    fn into_synth(self, seed: u64) -> Synth {
        synth(self, seed)
    }
}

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

        let dir = std::env::temp_dir().join(format!("rustmlx-mixed-moe-vl{vl}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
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
                let d = std::env::temp_dir().join(format!("rustmlx-moe-edge-{tag}-{}", std::process::id()));
                let _ = std::fs::remove_dir_all(&d);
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

/// Batched LoRA training on MoE models: each sequence's hidden states in a right-padded batch
/// equal its single-sequence forward bit for bit (routing is per row), and batched steps are
/// identical on GPU and CPU.
#[test]
fn batched_forward_and_training_on_moe() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let seqs: [&[u32]; 3] = [&SEQ, &SEQ[..9], &SEQ[3..14]];
    let mut per_dev = vec![];
    for dev in [Device::Gpu, Device::Cpu] {
        let mut m = LlamaModel::load(model_dir(Dtype::F32), dev).unwrap();
        m.adapter = Some(LoraAdapter::new(&m, LoraConfig { seed: 3, ..LoraConfig::default() }).unwrap());
        // batched == single, per real row
        let w = seqs.iter().map(|s| s.len()).max().unwrap();
        let mut toks = vec![];
        for s in &seqs {
            toks.extend_from_slice(s);
            toks.extend(std::iter::repeat_n(0u32, w - s.len()));
        }
        let hb = bits(&m.hidden_states_batch(&toks, seqs.len()).unwrap());
        let d = hb.len() / (seqs.len() * w);
        for (i, s) in seqs.iter().enumerate() {
            let hs = bits(&m.hidden_states(s).unwrap());
            assert_eq!(&hb[i * w * d..(i * w + s.len()) * d], &hs[..], "{dev:?}: sequence {i} differs in the batch");
        }
        // batched training steps
        let batch = lora::Batch::new(seqs.iter().map(|s| (s.to_vec(), lora::completion_mask(2, s.len()))).collect(), 0).unwrap();
        let mut tr = LoraTrainer::new(&m, 5e-3, 0.0).unwrap();
        let stats: Vec<(u32, u32)> = (0..5).map(|_| tr.step_batch(&mut m, &batch).unwrap()).map(|s| (s.loss.to_bits(), s.grad_norm.to_bits())).collect();
        per_dev.push((stats, m.adapter.as_ref().unwrap().params().iter().map(bits).collect::<Vec<_>>()));
    }
    assert_eq!(per_dev[0], per_dev[1], "batched MoE LoRA: GPU != CPU");
}

#[test]
fn shared_expert_lora_training_peft_aliases_and_merge_bit_exact() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let mask = lora::completion_mask(4, SEQ.len());
    let dense_dir = write(
        &synth(Spec { quant_experts: false, quant_attn: false, shared: true, norm_topk: true, experts: E, k: KSEL, dtype: Dtype::F32 }, 88),
        "lora-shared-dense-f32",
    );

    // 1. Train attn+shared-expert on GPU & CPU: B=0 identity, 2-D dense shapes, loss decrease, 0-ULP GPU == CPU
    let mut trained_gpu = None;
    let mut run_bits = vec![];
    for dev in [Device::Gpu, Device::Cpu] {
        let mut m = LlamaModel::load(&dense_dir, dev).unwrap();
        let base = logits(&m);
        let cfg = LoraConfig {
            r: 4,
            alpha: 8.0,
            seed: 19,
            target_modules: LoraConfig::parse_targets("attn+shared-expert").unwrap(),
            ..LoraConfig::default()
        };
        let ad = LoraAdapter::new(&m, cfg).unwrap();
        for sm in Module::SHARED_EXPERT {
            let l = ad.get(0, sm).expect("shared_expert adapter missing");
            assert_eq!(l.num_experts(), None, "shared_expert must be 2-D dense LoRA");
            assert_eq!(l.rank(), 4);
        }
        assert!(ad.get(0, Module::Gate).is_none(), "routed experts must stay unadapted under attn+shared-expert");
        m.adapter = Some(ad);
        assert_eq!(logits(&m), base, "{dev:?}: B=0 changed shared_expert MoE logits");

        let mut tr = LoraTrainer::new(&m, 1e-2, 0.0).unwrap();
        let mut losses = vec![];
        for _ in 0..5 {
            losses.push(tr.step(&mut m, &SEQ, &mask).unwrap().loss);
        }
        assert!(losses[4] < losses[0], "{dev:?}: loss did not decrease: {} -> {}", losses[0], losses[4]);
        let after = logits(&m);
        assert_ne!(after, base);
        let pbits: Vec<Vec<u32>> = m.adapter.as_ref().unwrap().params().iter().map(bits).collect();
        run_bits.push((losses.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), after, pbits));
        if dev == Device::Gpu {
            trained_gpu = Some(m);
        }
    }
    assert_eq!(run_bits[0], run_bits[1], "shared_expert LoRA: GPU != CPU");

    // 2. PEFT save / load round-trip + Llama 4 (`feed_forward.shared_expert.*`) and plural (`mlp.shared_experts.*`) aliases
    let mut m_gpu = trained_gpu.unwrap();
    let adapted_logits = logits(&m_gpu);
    let ad_dir = std::env::temp_dir().join(format!("rustmlx-shared-exp-ad-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&ad_dir);
    m_gpu.adapter.as_ref().unwrap().save_peft(&ad_dir).unwrap();

    let mut m_reload = LlamaModel::load(&dense_dir, Device::Gpu).unwrap();
    m_reload.adapter = Some(LoraAdapter::load(&ad_dir, &m_reload).unwrap());
    assert_eq!(logits(&m_reload), adapted_logits, "save_peft -> load changed shared_expert logits");

    for alias in ["feed_forward.shared_expert.gate_proj", "mlp.shared_experts.up_proj", "model.layers.0.feed_forward.shared_expert.down_proj"] {
        let alias_cfg = LoraConfig { target_modules: lora::Targets::Modules(vec![alias.into()]), ..LoraConfig::default() };
        let alias_ad = LoraAdapter::new(&m_reload, alias_cfg).unwrap();
        assert!(
            Module::SHARED_EXPERT.iter().any(|&sm| alias_ad.get(0, sm).is_some()),
            "alias {alias} did not target shared_expert"
        );
    }

    // 3. merge_into + save_merged_checkpoint: 0-ULP GPU == CPU == reloaded HF checkpoint, and
    // within f32 associativity (< 1e-4) of unmerged adapted forward (docs/FP_CONTRACT_LORA_MERGE.md)
    let adapted_f32 = m_gpu.forward(&SEQ, &mut m_gpu.new_cache(), false).unwrap().to_vec().unwrap();
    let ad = LoraAdapter::detach_from(&mut m_gpu).unwrap().unwrap();
    let mut m_cpu_merge = LlamaModel::load(&dense_dir, Device::Cpu).unwrap();
    let ad_cpu = LoraAdapter::load(&ad_dir, &m_cpu_merge).unwrap();
    ad_cpu.merge_into(&mut m_cpu_merge, None).unwrap();

    let merged_dir = std::env::temp_dir().join(format!("rustmlx-shared-exp-merged-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&merged_dir);
    lora::save_merged_checkpoint(&mut m_gpu, &ad, &dense_dir, &merged_dir, None).unwrap();
    let merged_bits = logits(&m_gpu);
    assert_eq!(merged_bits, logits(&m_cpu_merge), "shared_expert merge_into: GPU != CPU");
    let m_exported = LlamaModel::load(&merged_dir, Device::Gpu).unwrap();
    assert_eq!(logits(&m_exported), merged_bits, "exported merged HF checkpoint != in-place merge_into");
    let merged_f32 = m_gpu.forward(&SEQ, &mut m_gpu.new_cache(), false).unwrap().to_vec().unwrap();
    let max_diff = adapted_f32.iter().zip(&merged_f32).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(max_diff < 1e-4, "merged vs unmerged f32 max diff {max_diff} >= 1e-4");
    let _ = std::fs::remove_dir_all(&ad_dir);
    let _ = std::fs::remove_dir_all(&merged_dir);
}
