#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Preference optimization (`DPO`, `SimPO`, `ORPO`) verification suite (`docs/FP_CONTRACT_DPO.md`):
//! - `log_sigmoid_f32` (`z = ±0.0` VJP == `0.5` exact, overflow-free across `[-100, +100]`) and
//!   `log1mexp_neg_f32` (`a -> 0+` cancellation-free Taylor crossover, finite VJP, `f64` oracle);
//! - `GPU == CPU` 0-ULP training across DPO, SimPO, and ORPO (composed with DoRA, LoRA+, dropout,
//!   and `modules_to_save`);
//! - `DetachedRefGuard` 0-ULP reference invariance across in-place `modules_to_save` updates;
//! - non-equivalent length-normalization and completion-mask checks.

use reference::rng::Rng;
use rustmlx::dpo::chat::parse_preference_jsonl;
use rustmlx::dpo::{
    DpoConfig, DpoTrainer, PreferenceBatch, PreferenceLossKind, PreferencePair, log_sigmoid_f32,
    log1mexp_neg_f32, preference_batch_loss, ref_pair_nll_sums,
};
use rustmlx::grad::value_and_grad;
use rustmlx::lora::{LoraAdapter, LoraConfig};
use rustmlx::nn::{Config, LlamaModel, Weights};
use rustmlx::{Array, Device, Dtype, json, quantize};
use std::collections::HashMap;

const V: usize = 64;
const D: usize = 32;

fn build_pref_model(mlx4: bool, dev: Device) -> LlamaModel {
    let q = if mlx4 { r#","quantization":{"group_size":32,"bits":4,"mode":"affine"}"# } else { "" };
    let cfg_json = format!(
        r#"{{
            "architectures": ["Qwen3ForCausalLM"],
            "model_type": "qwen3",
            "hidden_size": {D},
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "intermediate_size": 64,
            "vocab_size": {V},
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": false,
            "rope_theta": 10000.0{q}
        }}"#
    );
    let cfg = Config::from_json(&json::parse(&cfg_json).unwrap()).unwrap();
    let mut r = Rng::new(515);
    let mut arrays = HashMap::new();
    let mut put = |name: String, shape: &[usize], scale: f32, center: f32| {
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = (0..n).map(|_| center + r.uniform(-scale, scale)).collect();
        let a = Array::from_slice(&vals, shape, dev).unwrap();
        if mlx4 && shape.len() == 2 && !name.starts_with("lm_head") && !name.contains("embed_tokens") {
            let base = name.trim_end_matches(".weight").to_string();
            let (wq, sc, bi) = quantize(&a.astype(Dtype::BF16), 32, 4).unwrap();
            arrays.insert(name, wq);
            arrays.insert(format!("{base}.scales"), sc);
            arrays.insert(format!("{base}.biases"), bi);
        } else {
            arrays.insert(name, a.astype(Dtype::BF16));
        }
    };
    put("model.embed_tokens.weight".into(), &[V, D], 0.5, 0.0);
    for i in 0..2 {
        let p = format!("model.layers.{i}");
        for n in ["q_proj", "k_proj", "v_proj", "o_proj"] {
            put(format!("{p}.self_attn.{n}.weight"), &[D, D], 0.2, 0.0);
        }
        put(format!("{p}.self_attn.q_norm.weight"), &[16], 0.1, 1.0);
        put(format!("{p}.self_attn.k_norm.weight"), &[16], 0.1, 1.0);
        put(format!("{p}.input_layernorm.weight"), &[D], 0.1, 1.0);
        put(format!("{p}.post_attention_layernorm.weight"), &[D], 0.1, 1.0);
        put(format!("{p}.mlp.gate_proj.weight"), &[64, D], 0.2, 0.0);
        put(format!("{p}.mlp.up_proj.weight"), &[64, D], 0.2, 0.0);
        put(format!("{p}.mlp.down_proj.weight"), &[D, 64], 0.2, 0.0);
    }
    put("model.norm.weight".into(), &[D], 0.1, 1.0);
    put("lm_head.weight".into(), &[V, D], 0.3, 0.0);
    LlamaModel::from_weights(cfg, &Weights::from_arrays(arrays), dev).unwrap()
}

#[test]
fn log_sigmoid_and_log1mexp_boundary_exactness_and_vjp() {
    let zs: Vec<f32> = vec![-100.0, -40.0, -3.5, -1e-7, -0.0, 0.0, 1e-7, 2.25, 40.0, 100.0];
    let z_gpu = Array::from_slice(&zs, &[zs.len()], Device::Gpu).unwrap();
    let z_cpu = Array::from_slice(&zs, &[zs.len()], Device::Cpu).unwrap();
    let (yg, gg) = value_and_grad(|p| log_sigmoid_f32(&p[0])?.try_sum(-1), std::slice::from_ref(&z_gpu)).unwrap();
    let (yc, gc) = value_and_grad(|p| log_sigmoid_f32(&p[0])?.try_sum(-1), std::slice::from_ref(&z_cpu)).unwrap();
    let ls_gpu = log_sigmoid_f32(&z_gpu).unwrap();
    let ls_cpu = log_sigmoid_f32(&z_cpu).unwrap();
    assert_eq!(ls_gpu.to_bits().unwrap(), ls_cpu.to_bits().unwrap(), "log_sigmoid_f32 GPU != CPU");
    assert_eq!(yg.to_bits().unwrap(), yc.to_bits().unwrap());
    assert_eq!(gg[0].to_bits().unwrap(), gc[0].to_bits().unwrap(), "log_sigmoid_f32 VJP GPU != CPU");

    let g_vals = gg[0].to_vec().unwrap();
    // Crucial boundary invariant: at z = -0.0 (idx 4) and z = +0.0 (idx 5), VJP must be 0.5_f32 bit-for-bit!
    assert_eq!(g_vals[4].to_bits(), 0.5f32.to_bits(), "VJP at -0.0 != 0.5");
    assert_eq!(g_vals[5].to_bits(), 0.5f32.to_bits(), "VJP at +0.0 != 0.5");
    for (&z, y) in zs.iter().zip(ls_gpu.to_vec().unwrap()) {
        assert!(y.is_finite(), "log_sigmoid({z}) not finite: {y}");
        let yd = if z < -50.0 { f64::from(z) } else { -(1.0 + (-f64::from(z)).exp()).ln() };
        assert!((f64::from(y) - yd).abs() <= 1e-5 * (1.0 + yd.abs()), "z={z}: {y} vs {yd}");
    }

    let as_: Vec<f32> = vec![0.0, 1e-35, 1e-20, 1e-10, 1e-5, 9.9e-3, 1.01e-2, 0.5, 5.0, 50.0];
    let a_gpu = Array::from_slice(&as_, &[as_.len()], Device::Gpu).unwrap();
    let a_cpu = Array::from_slice(&as_, &[as_.len()], Device::Cpu).unwrap();
    let l1_gpu = log1mexp_neg_f32(&a_gpu).unwrap();
    let l1_cpu = log1mexp_neg_f32(&a_cpu).unwrap();
    assert_eq!(l1_gpu.to_bits().unwrap(), l1_cpu.to_bits().unwrap(), "log1mexp_neg_f32 GPU != CPU");
    let (_, ga_g) = value_and_grad(|p| log1mexp_neg_f32(&p[0])?.try_sum(-1), std::slice::from_ref(&a_gpu)).unwrap();
    let (_, ga_c) = value_and_grad(|p| log1mexp_neg_f32(&p[0])?.try_sum(-1), std::slice::from_ref(&a_cpu)).unwrap();
    assert_eq!(ga_g[0].to_bits().unwrap(), ga_c[0].to_bits().unwrap(), "log1mexp_neg_f32 VJP GPU != CPU");
    for (i, (&a, y)) in as_.iter().zip(l1_gpu.to_vec().unwrap()).enumerate() {
        assert!(y.is_finite() && ga_g[0].to_vec().unwrap()[i].is_finite(), "non-finite at a={a}");
        if a >= 1e-20 {
            let ad = f64::from(a);
            let oracle = if ad < 1e-4 { ad.ln() - 0.5 * ad + ad * ad / 24.0 } else { (1.0 - (-ad).exp()).ln() };
            assert!((f64::from(y) - oracle).abs() <= 2e-6 * (1.0 + oracle.abs()), "a={a}: {y} vs {oracle}");
        }
    }
}

#[test]
fn dpo_simpo_orpo_gpu_eq_cpu_margins_and_detached_ref_guard() {
    let pair1 = PreferencePair::new(3, vec![1, 5, 9, 12, 18, 22], vec![1, 5, 9, 31, 44, 50, 55, 60]).unwrap();
    let pair2 = PreferencePair::new(2, vec![2, 8, 14, 19, 25, 27, 30], vec![2, 8, 41, 49]).unwrap();
    let batch = PreferenceBatch::new(vec![pair1.clone(), pair2.clone()], 0).unwrap();

    // JSONL parser & fail-closed checks.
    assert!(PreferencePair::new(0, vec![1, 2], vec![1, 3]).is_err());
    assert!(PreferencePair::new(2, vec![1, 2, 3], vec![1, 9, 4]).is_err());
    let parsed = parse_preference_jsonl(
        "{\"prompt\":\"hi\",\"chosen\":\"good\",\"rejected\":\"bad\"}\n",
        "test.jsonl",
    )
    .unwrap();
    assert_eq!(parsed.len(), 1);
    assert!(parse_preference_jsonl("{\"prompt\":\"hi\",\"chosen\":\"only\"}\n", "bad.jsonl").is_err());

    // 1. DPO with QDoRA (MLX 4-bit) + LoRA+ (ratio=8) + dropout (0.1) + `modules_to_save` (`with_all_norms` + `with_lm_head`):
    //    verifies step-0 ln(2) loss, GPU == CPU 0-ULP, rising margin, AND `DetachedRefGuard` 0-ULP reference invariance!
    let mut dpo_snaps = Vec::new();
    for dev in [Device::Gpu, Device::Cpu] {
        let mut m = build_pref_model(true, dev);
        let lcfg = LoraConfig { r: 4, alpha: 8.0, use_dora: true, dropout: 0.1, seed: 41, ..LoraConfig::all_linear() }
            .with_all_norms(&m)
            .with_lm_head();
        LoraAdapter::new(&m, lcfg).unwrap().install_into(&mut m).unwrap();

        let (ref_w0, ref_l0) = ref_pair_nll_sums(&mut m, &batch).unwrap();
        let ref_bits0 = (ref_w0.to_bits().unwrap(), ref_l0.to_bits().unwrap());

        // Step-0 without dropout equals ln(2) bit-for-bit!
        let step0_loss = preference_batch_loss(&m, &batch, &DpoConfig::dpo(0.2), Some((&ref_w0, &ref_l0))).unwrap();
        let ln2 = reference::math::log_f32(2.0);
        assert_eq!(step0_loss.to_vec().unwrap()[0].to_bits(), ln2.to_bits(), "{dev:?}: step-0 DPO loss != ln(2)");

        let mut tr = DpoTrainer::new(&m, DpoConfig { label_smoothing: 0.05, ..DpoConfig::dpo(0.2) }, 3e-3, 0.0)
            .unwrap()
            .with_loraplus(&m, 8.0)
            .unwrap();
        let mut curve = Vec::new();
        for _ in 0..6 {
            let st = tr.step_batch(&mut m, &batch).unwrap();
            curve.push((st.loss.to_bits(), st.grad_norm.to_bits(), st.margin.to_bits()));
        }
        let first_margin = f32::from_bits(curve[0].2);
        let last_margin = f32::from_bits(curve[5].2);
        assert!(last_margin > first_margin, "{dev:?}: DPO margin did not improve ({first_margin} -> {last_margin})");
        assert!(f32::from_bits(curve[5].0) < f32::from_bits(curve[0].0), "{dev:?}: DPO loss did not drop");

        // DetachedRefGuard MUST recover the exact initial base model NLLs even after `modules_to_save` updated norms & lm_head in-place!
        let (ref_w1, ref_l1) = ref_pair_nll_sums(&mut m, &batch).unwrap();
        assert_eq!((ref_w1.to_bits().unwrap(), ref_l1.to_bits().unwrap()), ref_bits0, "{dev:?}: DetachedRefGuard leaked trained modules_to_save into pi_ref!");

        let pbits: Vec<Vec<u32>> = m.adapter.as_ref().unwrap().params().iter().map(|p| p.to_bits().unwrap()).collect();
        dpo_snaps.push((curve, pbits));
    }
    assert_eq!(dpo_snaps[0], dpo_snaps[1], "DPO + QDoRA + LoRA+ + modules_to_save GPU != CPU");

    // 2. SimPO and ORPO (reference-free) + gradient accumulation (`step_accum`) GPU == CPU 0-ULP + asymmetric length check.
    for dcfg in [
        DpoConfig::simpo(2.0, 0.5),
        DpoConfig::orpo(0.25),
    ] {
        let mut snaps = Vec::new();
        for dev in [Device::Gpu, Device::Cpu] {
            let mut m = build_pref_model(false, dev);
            let lcfg = LoraConfig { r: 4, alpha: 8.0, seed: 19, ..LoraConfig::all_linear() };
            LoraAdapter::new(&m, lcfg).unwrap().install_into(&mut m).unwrap();
            let mut tr = DpoTrainer::new(&m, dcfg, 4e-3, 0.0).unwrap();
            let mbs = [PreferenceBatch::single(pair1.clone()).unwrap(), PreferenceBatch::single(pair2.clone()).unwrap()];
            let mut curve = Vec::new();
            for _ in 0..6 {
                let st = tr.step_accum(&mut m, &mbs).unwrap();
                curve.push((st.loss.to_bits(), st.grad_norm.to_bits(), st.margin.to_bits()));
            }
            assert!(
                f32::from_bits(curve[5].2) > f32::from_bits(curve[0].2),
                "{:?} {dev:?}: margin did not improve",
                dcfg.kind
            );
            assert!(
                f32::from_bits(curve[5].0) < f32::from_bits(curve[0].0),
                "{:?} {dev:?}: loss did not decrease",
                dcfg.kind
            );
            let pbits: Vec<Vec<u32>> = m.adapter.as_ref().unwrap().params().iter().map(|p| p.to_bits().unwrap()).collect();
            snaps.push((curve, pbits));
        }
        assert_eq!(snaps[0], snaps[1], "{:?}: GPU != CPU", dcfg.kind);
    }

    // 3. Asymmetric completion length test: SimPO normalizes by `(n_w = 3, n_l = 5)` on `pair1`, whereas DPO sums unnormalized NLLs.
    let mut m_check = build_pref_model(false, Device::Cpu);
    LoraAdapter::new(&m_check, LoraConfig::all_linear()).unwrap().install_into(&mut m_check).unwrap();
    let single = PreferenceBatch::single(pair1).unwrap();
    let simpo_0 = preference_batch_loss(&m_check, &single, &DpoConfig { kind: PreferenceLossKind::Simpo, beta: 1.0, gamma: 0.0, lambda: 0.0, label_smoothing: 0.0 }, None).unwrap();
    let (rw, rl) = ref_pair_nll_sums(&mut m_check, &single).unwrap();
    let dpo_0 = preference_batch_loss(&m_check, &single, &DpoConfig::dpo(1.0), Some((&rw, &rl))).unwrap();
    // At step 0, DPO subtracts pi_ref so u = 0 => loss = ln(2); SimPO compares mean(-NLL_w/3) vs mean(-NLL_l/5) != 0 => loss != ln(2)!
    assert_ne!(simpo_0.to_vec().unwrap()[0].to_bits(), dpo_0.to_vec().unwrap()[0].to_bits());
}

#[test]
fn dpo_config_validation_trainer_guards_and_exact_scalar_loss_oracles() {
    use reference::math::{exp_f32, log_f32};
    use reference::ops::{add, div, mul, sub};
    use rustmlx::Error;

    // 1. Every DpoConfig::validate() boundary guard
    for bad in [
        DpoConfig::dpo(0.0),
        DpoConfig::dpo(-0.1),
        DpoConfig::dpo(f32::NAN),
        DpoConfig { label_smoothing: -0.01, ..DpoConfig::dpo(0.1) },
        DpoConfig { label_smoothing: 0.5, ..DpoConfig::dpo(0.1) },
        DpoConfig { label_smoothing: f32::NAN, ..DpoConfig::dpo(0.1) },
        DpoConfig::simpo(1.0, -0.1),
        DpoConfig::simpo(1.0, f32::NAN),
        DpoConfig::orpo(-0.1),
        DpoConfig::orpo(f32::NAN),
        DpoConfig { label_smoothing: 0.1, ..DpoConfig::orpo(0.25) },
    ] {
        assert!(matches!(bad.validate(), Err(Error::InvalidArgument(_))), "bad config accepted: {bad:?}");
    }

    // 2. Build model, take 1 training step so pi != pi_ref (u != 0), then check DPO+label_smoothing,
    //    SimPO+gamma, and ORPO+lambda 0-ULP against scalar reference arithmetic, plus DpoTrainer guards.
    let mut m = build_pref_model(false, Device::Gpu);
    LoraAdapter::new(&m, LoraConfig { r: 4, alpha: 8.0, seed: 23, ..LoraConfig::all_linear() })
        .unwrap()
        .install_into(&mut m)
        .unwrap();
    let pair1 = PreferencePair::new(2, vec![1, 5, 9, 13, 17], vec![1, 5, 21, 25, 29, 3, 7]).unwrap(); // n_w=3, n_l=5
    let pair2 = PreferencePair::new(2, vec![2, 6, 10, 14], vec![2, 6, 18, 22, 26]).unwrap(); // n_w=2, n_l=3
    let single = PreferenceBatch::single(pair1.clone()).unwrap();
    let batch2 = PreferenceBatch::new(vec![pair1.clone(), pair2.clone()], 0).unwrap();

    let mut tr = DpoTrainer::new(&m, DpoConfig::dpo(0.25), 5e-3, 0.0).unwrap();
    assert!(matches!(tr.step_accum(&mut m, &[]), Err(Error::InvalidArgument(_))));
    assert!(matches!(tr.apply(&mut m), Err(Error::InvalidArgument(_))));

    // Accumulate 1 micro-batch, then tamper with adapter -> accumulate & apply must reject!
    let mb1 = PreferenceBatch::single(pair1).unwrap();
    let mb2 = PreferenceBatch::single(pair2).unwrap();
    tr.accumulate(&mut m, &mb1).unwrap();
    assert!(matches!(tr.step_batch(&mut m, &batch2), Err(Error::InvalidArgument(_))), "pending accum must block step_batch");
    let saved_ad = m.adapter.clone().unwrap();
    LoraAdapter::new(&m, LoraConfig { r: 4, alpha: 8.0, seed: 99, ..LoraConfig::all_linear() })
        .unwrap()
        .install_into(&mut m)
        .unwrap();
    assert!(matches!(tr.accumulate(&mut m, &mb2), Err(Error::InvalidArgument(_))), "changed weights must fail accumulate");
    assert!(matches!(tr.apply(&mut m), Err(Error::InvalidArgument(_))), "changed weights must fail apply");
    saved_ad.install_into(&mut m).unwrap();

    // Fresh trainer: step once so u != 0, and verify DpoStepStats fields
    let mut tr_ok = DpoTrainer::new(&m, DpoConfig::dpo(0.25), 5e-3, 0.0).unwrap();
    let st0 = tr_ok.step_batch(&mut m, &single).unwrap();
    assert_eq!(st0.pairs, 1);
    assert!(st0.chosen_reward.is_finite() && st0.rejected_reward.is_finite());

    // Measure exact NLL sums (nll_w, nll_l) on current policy and reference policy
    let (rw_arr, rl_arr) = ref_pair_nll_sums(&mut m, &single).unwrap();
    let (rw, rl) = (rw_arr.to_vec().unwrap()[0], rl_arr.to_vec().unwrap()[0]);
    // Current policy NLLs: with DPO beta=1, eps=0 and ref=(0, 0), dw = -nll_w, dl = -nll_l
    let zero_s = Array::from_slice(&[0.0f32], &[1], Device::Gpu).unwrap();
    // Compute exact current nll_w and nll_l via lora::loss + completion_mask(prompt_len=2, len)
    let nll_w = mul(rustmlx::lora::loss(&m, &[1, 5, 9, 13, 17], &rustmlx::lora::completion_mask(2, 5)).unwrap().to_vec().unwrap()[0], 3.0);
    let nll_l = mul(rustmlx::lora::loss(&m, &[1, 5, 21, 25, 29, 3, 7], &rustmlx::lora::completion_mask(2, 7)).unwrap().to_vec().unwrap()[0], 5.0);
    let _ = zero_s;

    let log_sig = |z: f32| -> f32 {
        let a = -z.abs();
        let m = if z < 0.0 { z } else { 0.0 };
        sub(m, log_f32(add(1.0, exp_f32(a))))
    };

    // Oracle A: DPO with non-zero label_smoothing = 0.15 (0-ULP bit-exact; kills deleting label_smoothing!)
    let cfg_dpo_ls = DpoConfig { label_smoothing: 0.15, ..DpoConfig::dpo(0.3) };
    let got_dpo_ls = preference_batch_loss(&m, &single, &cfg_dpo_ls, Some((&rw_arr, &rl_arr))).unwrap().to_vec().unwrap()[0];
    let got_dpo_no_ls = preference_batch_loss(&m, &single, &DpoConfig::dpo(0.3), Some((&rw_arr, &rl_arr))).unwrap().to_vec().unwrap()[0];
    assert_ne!(got_dpo_ls.to_bits(), got_dpo_no_ls.to_bits(), "label_smoothing had no effect");
    let u_dpo = mul(0.3, sub(sub(rw, nll_w), sub(rl, nll_l)));
    let want_dpo_ls = -add(mul(log_sig(u_dpo), 1.0 - 0.15), mul(log_sig(-u_dpo), 0.15));
    assert_eq!(got_dpo_ls.to_bits(), want_dpo_ls.to_bits(), "DPO smoothed loss {got_dpo_ls} != {want_dpo_ls}");

    // Oracle B: SimPO with gamma = 0.7 vs gamma = 0.0 (0-ULP bit-exact; kills dropping or mis-scaling gamma!)
    let got_simpo_g = preference_batch_loss(&m, &single, &DpoConfig::simpo(2.0, 0.7), None).unwrap().to_vec().unwrap()[0];
    let got_simpo_0 = preference_batch_loss(&m, &single, &DpoConfig::simpo(2.0, 0.0), None).unwrap().to_vec().unwrap()[0];
    assert_ne!(got_simpo_g.to_bits(), got_simpo_0.to_bits(), "SimPO gamma had no effect");
    let u_simpo = sub(mul(2.0, sub(-div(nll_w, 3.0), -div(nll_l, 5.0))), 0.7);
    let want_simpo = -log_sig(u_simpo);
    assert_eq!(got_simpo_g.to_bits(), want_simpo.to_bits(), "SimPO loss {got_simpo_g} != {want_simpo}");

    // Oracle C: ORPO with lambda = 0.35 vs lambda = 1.0 (0-ULP bit-exact; kills dropping lambda!)
    let got_orpo_35 = preference_batch_loss(&m, &single, &DpoConfig::orpo(0.35), None).unwrap().to_vec().unwrap()[0];
    let got_orpo_10 = preference_batch_loss(&m, &single, &DpoConfig::orpo(1.0), None).unwrap().to_vec().unwrap()[0];
    assert_ne!(got_orpo_35.to_bits(), got_orpo_10.to_bits(), "ORPO lambda had no effect");
    let (aw, al) = (div(nll_w, 3.0), div(nll_l, 5.0));
    let l1mexp = |a: f32| -> f32 {
        let ac = a.max(1e-30);
        if ac < 1e-2 {
            add(sub(log_f32(ac), mul(ac, 0.5)), mul(mul(ac, ac), 1.0 / 24.0))
        } else {
            log_f32(sub(1.0, exp_f32(-ac)))
        }
    };
    let log_odds = add(sub(al, aw), sub(l1mexp(al), l1mexp(aw)));
    let want_orpo = sub(aw, mul(log_sig(log_odds), 0.35));
    assert_eq!(got_orpo_35.to_bits(), want_orpo.to_bits(), "ORPO loss {got_orpo_35} != {want_orpo}");
}

/// LoRA (`LoraTrainer`) and preference (`DpoTrainer`) training refuse a model with residual
/// steering attached, at construction and at every step, like full fine-tuning and imatrix.
#[test]
fn lora_and_dpo_trainers_refuse_attached_steering() {
    use rustmlx::Error;
    use rustmlx::lora::{LoraTrainer, completion_mask};
    use rustmlx::steer::{PositionTarget, ResidualSteer};
    let mut m = build_pref_model(false, Device::Cpu);
    LoraAdapter::new(&m, LoraConfig { r: 4, alpha: 8.0, seed: 5, ..LoraConfig::all_linear() }).unwrap().install_into(&mut m).unwrap();
    let mut lt = LoraTrainer::new(&m, 1e-3, 0.0).unwrap();
    let mut dt = DpoTrainer::new(&m, DpoConfig::dpo(0.25), 1e-3, 0.0).unwrap();
    let dir = Array::from_slice(&[0.25f32; D], &[D], Device::Cpu).unwrap();
    m.steer = Some(ResidualSteer::add_direction(0, PositionTarget::All, dir, 0.5).unwrap());
    let steered = |e: Option<Error>| matches!(e, Some(Error::InvalidArgument(ref s)) if s.contains("residual steering"));
    assert!(steered(LoraTrainer::new(&m, 1e-3, 0.0).err()), "LoraTrainer::new accepted a steered model");
    assert!(steered(DpoTrainer::new(&m, DpoConfig::dpo(0.25), 1e-3, 0.0).err()), "DpoTrainer::new accepted a steered model");
    let toks = [1u32, 5, 9, 13, 17];
    assert!(steered(lt.step(&mut m, &toks, &completion_mask(2, toks.len())).err()), "LoraTrainer::step trained under steering");
    let pair = PreferencePair::new(2, vec![1, 5, 9, 13, 17], vec![1, 5, 21, 25, 29]).unwrap();
    assert!(steered(dt.step_pair(&mut m, pair).err()), "DpoTrainer::step_pair trained under steering");
}
