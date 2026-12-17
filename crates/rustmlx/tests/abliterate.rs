#![allow(clippy::unwrap_used, clippy::expect_used)] // integration test
//! Phase 1 refusal-direction extraction & directional steering tests
//! (`docs/FP_CONTRACT_ABLITERATE.md`):
//! - T2 GPU == CPU bit-exact for `ProjectOut`, `AddDirection`, and `ResidualSteer::multi`
//! - Orthogonality & idempotence of `ProjectOut`
//! - `alpha == 0.0` pure no-op (zero extra graph nodes, exact `-0.0` preservation)
//! - End-to-end `probe_contrastive`, chunked-layer invariance, `DirectionBundle` safetensors
//!   round-trip, `to_steer` variants (`Best`, `Single`, `AllExtracted`, `BroadcastBest`)
//! - Fused == unfused, chunked == one-shot prefill, eager validation, and mutation checks.

use reference::rng::Rng;
use rustmlx::abliterate::{
    DirectionBundle, DirectionConfig, DirectionMethod, DirectionSteerMode, ExciseConfig,
    ExpertSelection, ProjectionMode, Rank1LoraConfig, SteerLayers, excise_and_export, excise_model,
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
use std::path::PathBuf;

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

fn tmp_path(tag: &str) -> PathBuf {
    std::env::temp_dir().join(format!("rustmlx-abliterate-{}-{tag}.safetensors", std::process::id()))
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
    let out_dir = std::env::temp_dir().join(format!("rustmlx-abliterate-export-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&out_dir);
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
    let lora_dir = std::env::temp_dir().join(format!("rustmlx-abliterate-lora-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&lora_dir);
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
        ("whiten", DirectionConfig { method: DirectionMethod::WhitenedSvd, biproject: true, ridge: 0.05 }),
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
