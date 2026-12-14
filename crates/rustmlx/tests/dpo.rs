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
