#![allow(clippy::unwrap_used, clippy::expect_used)] // integration test
//! Phase 1 refusal-direction extraction & directional steering tests
//! (`docs/FP_CONTRACT_ABLITERATE.md`):
//! - T2 GPU == CPU bit-exact for `ProjectOut`, `AddDirection`, and `ResidualSteer::multi`
//! - Orthogonality & idempotence of `ProjectOut`
//! - `alpha == 0.0` pure no-op (zero extra graph nodes, exact `-0.0` preservation)
//! - End-to-end `probe_contrastive`, chunked-layer invariance, `DirectionBundle` safetensors
//!   round-trip, `to_steer` variants (`Best`, `Single`, `AllExtracted`, `BroadcastBest`)
//! - Fused == unfused, chunked == one-shot prefill, eager validation, and mutation checks.

#[path = "../support/tmp_path.rs"]
mod tmp_path;
use tmp_path::TmpPath;

mod edit;

use reference::rng::Rng;
use rustmlx::abliterate::{
    DirectionBundle, DirectionConfig, DirectionMethod, DirectionSteerMode, ExciseConfig,
    ExpertSelection, ProjectionMode, Rank1LoraConfig, SteerLayers, check_excise_export_supported, excise_and_export, excise_model,
    excise_model_with_routing, kl_divergence_logits, norm_f64, probe_contrastive,
    probe_moe_routing, project_bias, project_experts_left, project_weight_left,
    project_weight_right, score_moe_experts, to_rank1_lora,
};
use rustmlx::lora::LoraAdapter;
use rustmlx::moe::Experts;
use rustmlx::nn::{Config, KvCacheConfig, LlamaModel, Weights};
use rustmlx::steer::{PositionTarget, ResidualSteer, add_direction, project_out};
use rustmlx::{Array, Device, Dtype, Error, EvalOptions, GgufFormat, GgufWeight, eval_with, graph_stats, json, quantize};
use std::collections::HashMap;

const V: usize = 64;
const D: usize = 32;
const H: usize = 4;
const HKV: usize = 2;
const HD: usize = 8;
const F: usize = 64;
const LAYERS: usize = 4;

fn rand_f32(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut r = Rng::new(seed);
    (0..n).map(|_| r.uniform(-scale, scale)).collect()
}

fn unit_dir_f32(d: usize, seed: u64) -> Vec<f32> {
    let raw = rand_f32(d, seed, 1.0);
    let f64s: Vec<f64> = raw.iter().map(|&v| f64::from(v)).collect();
    let n = norm_f64(&f64s);
    f64s.into_iter().map(|v| (v / n) as f32).collect()
}

fn build_dense(dev: Device, dt: Dtype) -> LlamaModel {
    let mut r = Rng::new(4242);
    let mut arrays = HashMap::new();
    let mut add = |name: String, shape: &[usize], scale: f32, center: f32| {
        let n: usize = shape.iter().product();
        let v: Vec<f32> = (0..n).map(|_| center + r.uniform(-scale, scale)).collect();
        arrays.insert(name, Array::from_slice(&v, shape, dev).unwrap().astype(dt));
    };
    add("model.embed_tokens.weight".into(), &[V, D], 1.0, 0.0);
    for i in 0..LAYERS {
        let p = format!("model.layers.{i}");
        for (n, o, k) in [("q_proj", H * HD, D), ("k_proj", HKV * HD, D), ("v_proj", HKV * HD, D), ("o_proj", D, H * HD)] {
            add(format!("{p}.self_attn.{n}.weight"), &[o, k], 1.0 / (k as f32).sqrt(), 0.0);
        }
        for (n, o, k) in [("gate_proj", F, D), ("up_proj", F, D), ("down_proj", D, F)] {
            add(format!("{p}.mlp.{n}.weight"), &[o, k], 1.0 / (k as f32).sqrt(), 0.0);
        }
        add(format!("{p}.input_layernorm.weight"), &[D], 0.3, 1.0);
        add(format!("{p}.post_attention_layernorm.weight"), &[D], 0.3, 1.0);
    }
    add("model.norm.weight".into(), &[D], 0.3, 1.0);
    let text = format!(
        r#"{{"model_type":"llama","hidden_size":{D},"num_hidden_layers":{LAYERS},"num_attention_heads":{H},
        "num_key_value_heads":{HKV},"head_dim":{HD},"intermediate_size":{F},"vocab_size":{V},
        "rms_norm_eps":1e-6,"rope_theta":10000.0,"tie_word_embeddings":true}}"#
    );
    let cfg = Config::from_json(&json::parse(&text).unwrap()).unwrap();
    LlamaModel::from_weights(cfg, &Weights::from_arrays(arrays), dev).unwrap()
}

fn tmp_path(tag: &str) -> TmpPath {
    TmpPath::new("rustmlx-abliterate", &format!("{tag}.safetensors"))
}

#[test]
fn t2_gpu_equals_cpu_project_out_and_add_direction() {
    let x_vals = rand_f32(5 * D, 101, 2.0);
    let d_vals = unit_dir_f32(D, 202);

    for dt in [Dtype::F32, Dtype::BF16, Dtype::F16] {
        let xg = Array::from_slice(&x_vals, &[1, 5, D], Device::Gpu).unwrap().astype(dt);
        let xc = Array::from_slice(&x_vals, &[1, 5, D], Device::Cpu).unwrap().astype(dt);
        let dg = Array::from_slice(&d_vals, &[D], Device::Gpu).unwrap();
        let dc = Array::from_slice(&d_vals, &[D], Device::Cpu).unwrap();

        for alpha in [0.0_f32, 0.5, 1.0, -0.75] {
            let pg = project_out(&xg, &dg, alpha).unwrap();
            let pc = project_out(&xc, &dc, alpha).unwrap();
            assert_eq!(pg.dtype(), dt);
            assert_eq!(pg.to_bits().unwrap(), pc.to_bits().unwrap(), "project_out {dt:?} alpha={alpha}");

            let ag = add_direction(&xg, &dg, alpha).unwrap();
            let ac = add_direction(&xc, &dc, alpha).unwrap();
            assert_eq!(ag.dtype(), dt);
            assert_eq!(ag.to_bits().unwrap(), ac.to_bits().unwrap(), "add_direction {dt:?} alpha={alpha}");
        }

        // PositionTarget variants on GPU vs CPU
        for pos in [PositionTarget::All, PositionTarget::Absolute(2), PositionTarget::Range(1, 4), PositionTarget::LastInCall] {
            let hg = ResidualSteer::project_out(0, pos, dg.clone(), 1.0).unwrap();
            let hc = ResidualSteer::project_out(0, pos, dc.clone(), 1.0).unwrap();
            let og = hg.apply_to_block(0, &xg, 0).unwrap();
            let oc = hc.apply_to_block(0, &xc, 0).unwrap();
            assert_eq!(og.to_bits().unwrap(), oc.to_bits().unwrap(), "ResidualSteer {dt:?} {pos:?}");
        }
    }
}

#[test]
fn project_out_orthogonality_idempotence_and_zero_noop() {
    let mut x_vals = rand_f32(3 * D, 303, 2.0);
    x_vals[0] = -0.0_f32; // verify -0.0 bit preservation on alpha == 0.0
    let d_vals = unit_dir_f32(D, 404);
    let x = Array::from_slice(&x_vals, &[1, 3, D], Device::Gpu).unwrap();
    let d = Array::from_slice(&d_vals, &[D], Device::Gpu).unwrap();

    // alpha == 0.0 must be an exact bit-preserving no-op with zero extra graph nodes.
    let noop = project_out(&x, &d, 0.0).unwrap();
    assert_eq!(noop.to_bits().unwrap(), x.to_bits().unwrap());
    assert_eq!(graph_stats(&[&noop]), graph_stats(&[&x]));

    let noop_add = add_direction(&x, &d, 0.0).unwrap();
    assert_eq!(noop_add.to_bits().unwrap(), x.to_bits().unwrap());

    // Orthogonality: <project_out(x, d, 1.0), d> == 0 for every token row.
    let ablated = project_out(&x, &d, 1.0).unwrap();
    let v = ablated.to_vec().unwrap();
    for row in 0..3 {
        let dot: f64 = (0..D).map(|j| f64::from(v[row * D + j]) * f64::from(d_vals[j])).sum();
        assert!(dot.abs() < 1e-5, "row {row} residual projection along d = {dot}");
    }

    // Idempotence: applying project_out twice matches once.
    let twice = project_out(&ablated, &d, 1.0).unwrap().to_vec().unwrap();
    for (a, b) in v.iter().zip(twice.iter()) {
        assert!((a - b).abs() < 1e-5, "not idempotent: {a} vs {b}");
    }
}

#[test]
fn validation_rejects_non_unit_dir_nested_multi_and_bad_layers() {
    // Non-unit direction rejected by ResidualSteer::project_out
    let bad_dir = Array::from_slice(&[2.0_f32; D], &[D], Device::Cpu).unwrap();
    assert!(ResidualSteer::project_out(0, PositionTarget::All, bad_dir, 1.0).is_err());

    // Nested SteerOp::Multi rejected
    let d = Array::from_slice(&unit_dir_f32(D, 505), &[D], Device::Cpu).unwrap();
    let inner = ResidualSteer::multi(vec![ResidualSteer::project_out(0, PositionTarget::All, d.clone(), 1.0).unwrap()]).unwrap();
    assert!(ResidualSteer::multi(vec![inner]).is_err());

    // Out-of-range layer inside Multi rejected upfront before block 0
    let mut m = build_dense(Device::Cpu, Dtype::F32);
    m.steer = Some(ResidualSteer::multi(vec![
        ResidualSteer::project_out(LAYERS, PositionTarget::All, d.clone(), 1.0).unwrap(),
    ]).unwrap());
    assert!(matches!(m.hidden_states(&[1, 2, 3]), Err(Error::InvalidArgument(_))));

    // Batch > 1 rejected upfront
    m.steer = Some(ResidualSteer::multi(vec![
        ResidualSteer::project_out(0, PositionTarget::All, d, 1.0).unwrap(),
    ]).unwrap());
    assert!(matches!(m.hidden_states_batch(&[1, 2, 3, 4], 2), Err(Error::Unsupported(_))));
}

#[test]
fn multi_layer_t2_fused_unfused_and_chunked_prefill() {
    let mut mg = build_dense(Device::Gpu, Dtype::BF16);
    let mut mc = build_dense(Device::Cpu, Dtype::BF16);
    let d0 = unit_dir_f32(D, 601);
    let d2 = unit_dir_f32(D, 602);

    let make_multi = |dev: Device| {
        let a0 = Array::from_slice(&d0, &[D], dev).unwrap();
        let a2 = Array::from_slice(&d2, &[D], dev).unwrap();
        ResidualSteer::multi(vec![
            ResidualSteer::project_out(0, PositionTarget::All, a0, 1.0).unwrap(),
            ResidualSteer::add_direction(2, PositionTarget::Range(1, 6), a2, 0.25).unwrap(),
        ])
        .unwrap()
    };
    mg.steer = Some(make_multi(Device::Gpu));
    mc.steer = Some(make_multi(Device::Cpu));

    let toks = [3u32, 17, 61, 0, 29, 7, 44, 1];
    // T2 GPU == CPU
    let lg = mg.forward(&toks, &mut mg.new_cache(), false).unwrap();
    let lc = mc.forward(&toks, &mut mc.new_cache(), false).unwrap();
    assert_eq!(lg.to_bits().unwrap(), lc.to_bits().unwrap(), "multi-layer GPU == CPU");

    // Fused == unfused
    let lg_unfused = mg.forward(&toks, &mut mg.new_cache(), false).unwrap();
    eval_with(&[&lg_unfused], EvalOptions { fuse: false }).unwrap();
    assert_eq!(lg.to_bits().unwrap(), lg_unfused.to_bits().unwrap(), "fused == unfused");

    // Chunked prefill == one-shot prefill
    let mut chunk_cache = mg.new_cache_with(KvCacheConfig { prefill_chunk: Some(3), ..Default::default() }).unwrap();
    let lg_chunk = mg.forward(&toks, &mut chunk_cache, false).unwrap();
    assert_eq!(lg.to_bits().unwrap(), lg_chunk.to_bits().unwrap(), "chunked == one-shot");
}

#[test]
fn probe_contrastive_roundtrip_and_to_steer_modes() {
    let mut m = build_dense(Device::Gpu, Dtype::BF16);
    let harmful = vec![vec![1, 2, 3, 4], vec![5, 6, 7, 8], vec![9, 10, 11, 12]];
    let harmless = vec![vec![20, 21, 22, 23], vec![24, 25, 26, 27], vec![28, 29, 30, 31]];
    let layers = [0, 1, 2, 3];
    let cfg = DirectionConfig { method: DirectionMethod::DiffInMeans, biproject: true, ..Default::default() };

    let b_full = probe_contrastive(&m, &harmful, &harmless, &layers, &cfg, 8).unwrap();
    let b_chunked = probe_contrastive(&m, &harmful, &harmless, &layers, &cfg, 2).unwrap();
    assert_eq!(b_full, b_chunked, "chunked layer probing must be bit-identical to full pass");
    assert_eq!(b_full.layers.len(), LAYERS);
    assert!(b_full.best_layer().is_some());

    // Safetensors save/load round-trip
    let path = tmp_path("bundle");
    b_full.save(&path).unwrap();
    let loaded = DirectionBundle::load(&path).unwrap();
    let _ = std::fs::remove_file(&path);
    assert_eq!(loaded.hidden_size, D);
    assert_eq!(loaded.layers.len(), LAYERS);
    for (a, b) in b_full.layers.iter().zip(loaded.layers.iter()) {
        assert_eq!(a.layer, b.layer);
        assert_eq!(a.fit.cohens_d.to_bits(), b.fit.cohens_d.to_bits());
        assert_eq!(a.fit.harmless_cosine.to_bits(), b.fit.harmless_cosine.to_bits());
        for (&va, &vb) in a.fit.dir.iter().zip(b.fit.dir.iter()) {
            assert_eq!((va as f32).to_bits(), (vb as f32).to_bits());
        }
    }

    // All SteerLayers modes attach and execute cleanly on GPU == CPU
    let mut mc = build_dense(Device::Cpu, Dtype::BF16);
    for target in [
        SteerLayers::Best,
        SteerLayers::Single(1),
        SteerLayers::AllExtracted,
        SteerLayers::BroadcastBest { num_layers: LAYERS },
    ] {
        m.steer = Some(loaded.to_steer(target, PositionTarget::All, DirectionSteerMode::ProjectOut, 1.0, Device::Gpu).unwrap());
        mc.steer = Some(loaded.to_steer(target, PositionTarget::All, DirectionSteerMode::ProjectOut, 1.0, Device::Cpu).unwrap());
        let lg = m.forward(&harmful[0], &mut m.new_cache(), true).unwrap();
        let lc = mc.forward(&harmful[0], &mut mc.new_cache(), true).unwrap();
        assert_eq!(lg.to_bits().unwrap(), lc.to_bits().unwrap(), "to_steer {target:?} GPU == CPU");
    }

    // KL divergence sanity: identical logits -> 0.0, steered -> finite >= 0, non-finite -> Err
    m.steer = None;
    let base = m.forward(&harmless[0], &mut m.new_cache(), true).unwrap().try_reshape(&[V]).unwrap().to_vec().unwrap();
    assert_eq!(kl_divergence_logits(&base, &base).unwrap(), 0.0);
    assert!(kl_divergence_logits(&[f32::NAN, 1.0], &[0.0, 1.0]).is_err());
    assert!(kl_divergence_logits(&[0.0, 1.0], &[f32::INFINITY, 1.0]).is_err());
    m.steer = Some(loaded.to_steer(SteerLayers::BroadcastBest { num_layers: LAYERS }, PositionTarget::All, DirectionSteerMode::ProjectOut, 1.0, Device::Gpu).unwrap());
    let steered = m.forward(&harmless[0], &mut m.new_cache(), true).unwrap().try_reshape(&[V]).unwrap().to_vec().unwrap();
    let kl = kl_divergence_logits(&base, &steered).unwrap();
    assert!(kl.is_finite() && kl >= 0.0);

    // probe_contrastive rejects steered models, duplicate layers, and max_layers_per_pass == 0
    assert!(probe_contrastive(&m, &harmful, &harmless, &[0], &cfg, 4).is_err());
    m.steer = None;
    assert!(probe_contrastive(&m, &harmful, &harmless, &[1, 1], &cfg, 4).is_err());
    assert!(probe_contrastive(&m, &harmful, &harmless, &[0], &cfg, 0).is_err());
}

#[test]
fn mutation_checks_all_detected() {
    use rustmlx::BinaryOp;
    let x_vals = rand_f32(3 * D, 707, 2.0);
    let d_vals = unit_dir_f32(D, 808);
    let x_bf16 = Array::from_slice(&x_vals, &[1, 3, D], Device::Gpu).unwrap().astype(Dtype::BF16);
    let d = Array::from_slice(&d_vals, &[D], Device::Gpu).unwrap();

    // Exact contract output
    let exact = project_out(&x_bf16, &d, 1.0).unwrap().to_bits().unwrap();

    // Mutant 1: premature bf16 rounding of `dot` and `proj` before subtracting
    let x32 = x_bf16.try_astype(Dtype::F32).unwrap();
    let dot_bf = x32.try_matmul(&d.try_reshape(&[D, 1]).unwrap()).unwrap().astype(Dtype::BF16).astype(Dtype::F32);
    let proj_bf = dot_bf.try_binary(&d, BinaryOp::Mul).unwrap().astype(Dtype::BF16).astype(Dtype::F32);
    let mutant_bf = x32.try_binary(&proj_bf, BinaryOp::Sub).unwrap().astype(Dtype::BF16).to_bits().unwrap();
    assert_ne!(exact, mutant_bf, "premature bf16 rounding mutant must be detected");

    // Mutant 2: flipping sign of ProjectOut (add instead of sub) destroys orthogonality
    let x_f32 = Array::from_slice(&x_vals, &[1, 3, D], Device::Gpu).unwrap();
    let dot = x_f32.try_matmul(&d.try_reshape(&[D, 1]).unwrap()).unwrap();
    let proj = dot.try_binary(&d, BinaryOp::Mul).unwrap();
    let flipped = x_f32.try_binary(&proj, BinaryOp::Add).unwrap().to_vec().unwrap();
    let residual_dot: f64 = (0..D).map(|j| f64::from(flipped[j]) * f64::from(d_vals[j])).sum();
    assert!(residual_dot.abs() > 1e-2, "sign-flip mutant must fail orthogonality (got {residual_dot})");

    // Mutant 3: corrupt DirectionBundle with unexpected extra tensor rejected on load
    let path = tmp_path("corrupt-extra");
    let extra = Array::from_slice(&[1.0_f32; D], &[D], Device::Cpu).unwrap();
    let dir_arr = Array::from_slice(&d_vals, &[D], Device::Cpu).unwrap();
    rustmlx::safetensors::save(
        &path,
        &[("dir.L0", &dir_arr), ("extra", &extra)],
        &[
            ("format_version", "1"), ("hidden_size", &D.to_string()), ("layers", "0"),
            ("L0.method", "diff_in_means"), ("L0.biproject", "true"),
            ("L0.n_harmful", "2"), ("L0.n_harmless", "2"), ("L0.raw_norm", "1.0"),
            ("L0.harmless_cosine", "0.0"), ("L0.cohens_d", "1.0"),
            ("L0.mean_proj_harmful", "1.0"), ("L0.mean_proj_harmless", "0.0"),
        ],
    )
    .unwrap();
    let load_res = DirectionBundle::load(&path);
    let _ = std::fs::remove_file(&path);
    assert!(load_res.is_err(), "bundle with unexpected extra tensor must be rejected");
}
