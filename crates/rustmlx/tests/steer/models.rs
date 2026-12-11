//! Synthetic model integration tests across all 5 model families + F16:
//! T2 GPU == CPU, zero-overhead, `forward_tapped == forward`, chunked == one-shot prefill
//! (including `LastInCall` and hybrid linear-attention states), batch rejection, LoRA coexistence,
//! plan-cache stability, fused == unfused, early-exit `hidden_states_at`, and T3/T2 autodiff.

use super::{
    D, Family, GPU_LOCK, TOKENS, build_model, cache_kv_bits, cache_linear_bits, fnv_bits, rand_f32,
    sample_map,
};
use rustmlx::grad::value_and_grad;
use rustmlx::lora::{LoraAdapter, LoraConfig};
use rustmlx::nn::{KvCacheConfig, LlamaModel};
use rustmlx::steer::{
    PositionTarget, ProcrustesConfig, ProcrustesMap, ResidualSteer, ScaleMode, SteerOp, inject,
};
use rustmlx::{Array, BinaryOp, Device, Dtype, Error, EvalOptions, eval_with, graph_stats};

#[test]
fn t2_gpu_equals_cpu_across_all_model_families() {
    let _g = GPU_LOCK.read().unwrap();
    let cfg = ProcrustesConfig { centered: true, scale: ScaleMode::NormRatio, ..Default::default() };
    let tgt_vals = rand_f32(D, 909, 1.0);
    let cases: &[(Family, &[usize])] = &[
        (Family::DenseF32, &[1]),
        (Family::DenseF16, &[1]),
        (Family::DenseBf16, &[1]),
        (Family::Mlx4, &[1]),
        (Family::GgufQ8, &[1]),
        (Family::Moe, &[1]),
        // Hybrid: steer BOTH a Mixer::Linear layer (1) and a Mixer::Attention layer (2)
        (Family::Hybrid, &[1, 2]),
    ];
    for &(fam, steer_layers) in cases {
        let mut mg = build_model(fam, Device::Gpu);
        let mut mc = build_model(fam, Device::Cpu);
        let map_g = sample_map(D, D, 6, &cfg, Device::Gpu, 910);
        let map_c = sample_map(D, D, 6, &cfg, Device::Cpu, 910);
        let tg = Array::from_slice(&tgt_vals, &[D], Device::Gpu).unwrap();
        let tc = Array::from_slice(&tgt_vals, &[D], Device::Cpu).unwrap();
        for &layer in steer_layers {
            for mode in 0..2 {
                mg.steer = Some(ResidualSteer::new(
                    layer,
                    PositionTarget::Absolute(4),
                    if mode == 0 { SteerOp::Transform { map: map_g.clone() } } else { SteerOp::BlendTarget { target: tg.clone(), alpha: 0.5 } },
                ).unwrap());
                mc.steer = Some(ResidualSteer::new(
                    layer,
                    PositionTarget::Absolute(4),
                    if mode == 0 { SteerOp::Transform { map: map_c.clone() } } else { SteerOp::BlendTarget { target: tc.clone(), alpha: 0.5 } },
                ).unwrap());
                let (mut cg, mut cc) = (mg.new_cache(), mc.new_cache());
                let (lg, rg) = mg.forward_tapped(&TOKENS[..7], &mut cg, false, layer).unwrap();
                let (lc, rc) = mc.forward_tapped(&TOKENS[..7], &mut cc, false, layer).unwrap();
                assert_eq!(rg.to_bits().unwrap(), rc.to_bits().unwrap(), "{fam:?} layer={layer} mode={mode} residual");
                assert_eq!(lg.to_bits().unwrap(), lc.to_bits().unwrap(), "{fam:?} layer={layer} mode={mode} logits");
                let dg = mg.forward(&[TOKENS[7]], &mut cg, true).unwrap();
                let dc = mc.forward(&[TOKENS[7]], &mut cc, true).unwrap();
                assert_eq!(dg.to_bits().unwrap(), dc.to_bits().unwrap(), "{fam:?} layer={layer} mode={mode} decode");
            }
        }
    }
}

#[test]
fn zero_overhead_across_three_model_families() {
    let _exclusive = GPU_LOCK.write().unwrap();
    for fam in [Family::DenseBf16, Family::Moe, Family::Hybrid] {
        let mut m = build_model(fam, Device::Gpu);
        let tgt = Array::from_slice(&rand_f32(D, 1001, 1.0), &[D], Device::Gpu).unwrap().astype(Dtype::BF16);
        // Warm pipelines and plan cache
        m.forward(&TOKENS[..5], &mut m.new_cache(), true).unwrap().eval().unwrap();

        let run = |model: &LlamaModel| -> (Vec<(String, usize)>, usize, Vec<u32>, u64) {
            let h = model.hidden_states(&TOKENS[..5]).unwrap();
            let stats = graph_stats(&[&h]);
            let d0 = rustmlx::alloc::dispatches();
            let mut cache = model.new_cache();
            let logits = model.forward(&TOKENS[..5], &mut cache, true).unwrap();
            logits.eval().unwrap();
            let disp = rustmlx::alloc::dispatches() - d0;
            let bits = logits.to_bits().unwrap();
            let hash = fnv_bits(&bits);
            (stats, disp, bits, hash)
        };
        let (base_stats, base_disp, base_bits, base_hash) = run(&m);
        assert!(base_disp > 0 && !base_stats.is_empty(), "{fam:?} must execute real graph and dispatches");

        // alpha == 0.0
        m.steer = Some(ResidualSteer::new(1, PositionTarget::All, SteerOp::BlendTarget { target: tgt.clone(), alpha: 0.0 }).unwrap());
        let (z_stats, z_disp, z_bits, z_hash) = run(&m);
        assert_eq!((z_hash, &z_bits), (base_hash, &base_bits), "{fam:?} alpha==0 logits");
        assert_eq!(z_stats, base_stats, "{fam:?} alpha==0 zero nodes");
        assert_eq!(z_disp, base_disp, "{fam:?} alpha==0 zero dispatches");

        // Out-of-range position
        m.steer = Some(ResidualSteer::new(1, PositionTarget::Absolute(99), SteerOp::BlendTarget { target: tgt.clone(), alpha: 0.75 }).unwrap());
        let (o_stats, o_disp, o_bits, o_hash) = run(&m);
        assert_eq!((o_hash, &o_bits, &o_stats, o_disp), (base_hash, &base_bits, &base_stats, base_disp), "{fam:?} out-of-range");

        // Active steering MUST change logits and graph (non-vacuous check)
        m.steer = Some(ResidualSteer::new(1, PositionTarget::All, SteerOp::BlendTarget { target: tgt, alpha: 0.5 }).unwrap());
        let (a_stats, a_disp, a_bits, a_hash) = run(&m);
        assert_ne!((a_hash, a_bits), (base_hash, base_bits), "{fam:?} active must change logits");
        assert_ne!(a_stats, base_stats);
        assert!(a_disp >= base_disp);
    }
}

#[test]
fn forward_tapped_matches_forward_all_families_and_chunked() {
    let _g = GPU_LOCK.read().unwrap();
    let chunk_cfg = KvCacheConfig { prefill_chunk: Some(4), ..Default::default() };
    let tgt = Array::from_slice(&rand_f32(D, 1050, 1.0), &[D], Device::Gpu).unwrap();
    for fam in [Family::DenseBf16, Family::Mlx4, Family::GgufQ8, Family::Moe, Family::Hybrid] {
        let mut m = build_model(fam, Device::Gpu);
        for steer in [
            None,
            Some(ResidualSteer::new(1, PositionTarget::LastInCall, SteerOp::BlendTarget { target: tgt.clone(), alpha: 0.5 }).unwrap()),
            Some(ResidualSteer::new(1, PositionTarget::Range(2, 9), SteerOp::BlendTarget { target: tgt.clone(), alpha: 0.4 }).unwrap()),
        ] {
            m.steer = steer;
            for chunked in [false, true] {
                for last_only in [false, true] {
                    let mut c1 = if chunked { m.new_cache_with(chunk_cfg).unwrap() } else { m.new_cache() };
                    let mut c2 = if chunked { m.new_cache_with(chunk_cfg).unwrap() } else { m.new_cache() };
                    let l_plain = m.forward(&TOKENS, &mut c1, last_only).unwrap();
                    let (l_tap, _) = m.forward_tapped(&TOKENS, &mut c2, last_only, 1).unwrap();
                    assert_eq!(l_plain.to_bits().unwrap(), l_tap.to_bits().unwrap(), "{fam:?} chunked={chunked} last={last_only}");
                }
            }
        }
    }
}

#[test]
fn chunked_prefill_equals_one_shot_including_last_in_call_and_hybrid_states() {
    let _g = GPU_LOCK.read().unwrap();
    let chunk_cfg = KvCacheConfig { prefill_chunk: Some(4), ..Default::default() };
    let tgt_vals = rand_f32(D, 1301, 1.0);
    let tgt = Array::from_slice(&tgt_vals, &[D], Device::Gpu).unwrap().astype(Dtype::BF16);

    // 1. Standard attention model: LastInCall, Absolute(4), Range(2, 9)
    let mut m = build_model(Family::DenseBf16, Device::Gpu);
    let mut c_base = m.new_cache();
    m.forward(&TOKENS, &mut c_base, false).unwrap().eval().unwrap();
    for pos in [PositionTarget::LastInCall, PositionTarget::Absolute(4), PositionTarget::Range(2, 9)] {
        m.steer = Some(ResidualSteer::new(1, pos, SteerOp::BlendTarget { target: tgt.clone(), alpha: 0.5 }).unwrap());
        let mut c_one = m.new_cache();
        let mut c_chk = m.new_cache_with(chunk_cfg).unwrap();
        let l_one = m.forward(&TOKENS, &mut c_one, false).unwrap();
        let l_chk = m.forward(&TOKENS, &mut c_chk, false).unwrap();
        assert_eq!(l_one.to_bits().unwrap(), l_chk.to_bits().unwrap(), "attn pos={pos:?} logits");
        for l in 0..m.layers.len() {
            assert_eq!(cache_kv_bits(&c_one, l), cache_kv_bits(&c_chk, l), "attn layer {l} KV");
            if l <= 1 {
                assert_eq!(cache_kv_bits(&c_one, l), cache_kv_bits(&c_base, l), "upstream KV {l} unchanged");
            } else {
                assert_ne!(cache_kv_bits(&c_one, l), cache_kv_bits(&c_base, l), "downstream KV {l} must change");
            }
        }
    }

    // 2. Qwen3.5 hybrid: steer linear layer 1 AND attention layer 2 across LastInCall, Absolute, Range
    let mut hm = build_model(Family::Hybrid, Device::Gpu);
    let mut hc_base = hm.new_cache();
    hm.forward(&TOKENS, &mut hc_base, false).unwrap().eval().unwrap();
    for &steer_layer in &[1usize, 2usize] {
        for pos in [PositionTarget::LastInCall, PositionTarget::Absolute(5), PositionTarget::Range(3, 8)] {
            hm.steer = Some(ResidualSteer::new(steer_layer, pos, SteerOp::BlendTarget { target: tgt.clone(), alpha: 0.5 }).unwrap());
            let mut hc_one = hm.new_cache();
            let mut hc_chk = hm.new_cache_with(chunk_cfg).unwrap();
            let l_one = hm.forward(&TOKENS, &mut hc_one, false).unwrap();
            let l_chk = hm.forward(&TOKENS, &mut hc_chk, false).unwrap();
            assert_eq!(l_one.to_bits().unwrap(), l_chk.to_bits().unwrap(), "hybrid l={steer_layer} pos={pos:?} logits");
            for l in 0..hm.layers.len() {
                assert_eq!(cache_kv_bits(&hc_one, l), cache_kv_bits(&hc_chk, l), "hybrid l={steer_layer} KV {l}");
                assert_eq!(cache_linear_bits(&hc_one, l), cache_linear_bits(&hc_chk, l), "hybrid l={steer_layer} lin {l}");
                if l <= steer_layer {
                    assert_eq!(cache_kv_bits(&hc_one, l), cache_kv_bits(&hc_base, l), "hybrid upstream KV {l}");
                    assert_eq!(cache_linear_bits(&hc_one, l), cache_linear_bits(&hc_base, l), "hybrid upstream lin {l}");
                }
            }
            assert_ne!(cache_linear_bits(&hc_one, 3), cache_linear_bits(&hc_base, 3), "downstream lin state 3 must change");
            assert_ne!(cache_kv_bits(&hc_one, 4), cache_kv_bits(&hc_base, 4), "downstream KV 4 must change");
        }
    }
}

#[test]
fn batched_hidden_states_rejects_steering() {
    let _g = GPU_LOCK.read().unwrap();
    let mut m = build_model(Family::DenseBf16, Device::Gpu);
    let batch_toks = [TOKENS[0], TOKENS[1], TOKENS[2], TOKENS[3], TOKENS[4], TOKENS[5], TOKENS[6], TOKENS[7]];
    assert!(m.hidden_states_batch(&batch_toks, 2).is_ok());

    let tgt = Array::from_slice(&rand_f32(D, 1320, 1.0), &[D], Device::Gpu).unwrap();
    for (layer, alpha) in [(1, 0.5), (1, 0.0), (99, 0.5)] {
        m.steer = Some(ResidualSteer::new(layer, PositionTarget::All, SteerOp::BlendTarget { target: tgt.clone(), alpha }).unwrap());
        let res = m.hidden_states_batch(&batch_toks, 2);
        assert!(matches!(res, Err(Error::Unsupported(_))), "layer={layer} alpha={alpha} must reject b=2");
    }
}

#[test]
fn out_of_range_steer_layer_rejected_upfront() {
    let _g = GPU_LOCK.read().unwrap();
    let tgt = Array::from_slice(&rand_f32(D, 1325, 1.0), &[D], Device::Gpu).unwrap();
    for fam in [Family::DenseBf16, Family::Hybrid] {
        let mut m = build_model(fam, Device::Gpu);
        let n = m.layers.len();
        for bad_layer in [n, n + 5] {
            for alpha in [0.5f32, 0.0f32] {
                m.steer = Some(ResidualSteer::new(bad_layer, PositionTarget::All, SteerOp::BlendTarget { target: tgt.clone(), alpha }).unwrap());
                assert!(matches!(m.forward(&TOKENS[..4], &mut m.new_cache(), true), Err(Error::InvalidArgument(_))), "{fam:?} forward layer={bad_layer} alpha={alpha}");
                assert!(matches!(m.forward_tapped(&TOKENS[..4], &mut m.new_cache(), true, 0), Err(Error::InvalidArgument(_))), "{fam:?} forward_tapped layer={bad_layer} alpha={alpha}");
                assert!(matches!(m.hidden_states(&TOKENS[..4]), Err(Error::InvalidArgument(_))), "{fam:?} hidden_states layer={bad_layer} alpha={alpha}");
                assert!(matches!(m.hidden_states_at(&TOKENS[..4], &[0]), Err(Error::InvalidArgument(_))), "{fam:?} hidden_states_at layer={bad_layer} alpha={alpha}");
            }
        }
    }
}

#[test]
fn plan_cache_stability_across_steered_calls() {
    let _exclusive = GPU_LOCK.write().unwrap();
    let cfg = ProcrustesConfig { centered: true, scale: ScaleMode::NormRatio, ..Default::default() };
    let mut m = build_model(Family::DenseBf16, Device::Gpu);
    let map = sample_map(D, D, 6, &cfg, Device::Gpu, 1340);
    let tgt = Array::from_slice(&rand_f32(D, 1341, 1.0), &[D], Device::Gpu).unwrap().astype(Dtype::BF16);

    for op in [SteerOp::Transform { map }, SteerOp::BlendTarget { target: tgt, alpha: 0.5 }] {
        m.steer = Some(ResidualSteer::new(1, PositionTarget::Absolute(3), op).unwrap());
        // Warm plan cache
        m.forward(&TOKENS[..6], &mut m.new_cache(), true).unwrap().eval().unwrap();
        let run = |model: &LlamaModel| -> (Vec<(String, usize)>, usize, Vec<u32>) {
            let y = model.forward(&TOKENS[..6], &mut model.new_cache(), true).unwrap();
            let stats = graph_stats(&[&y]);
            let d0 = rustmlx::alloc::dispatches();
            y.eval().unwrap();
            (stats, rustmlx::alloc::dispatches() - d0, y.to_bits().unwrap())
        };
        let (s1, d1, b1) = run(&m);
        let (s2, d2, b2) = run(&m);
        assert_eq!((s1, d1, b1), (s2, d2, b2), "repeated steered calls must share identical graph/dispatches/bits");
    }
}

#[test]
fn fused_equals_unfused() {
    let _g = GPU_LOCK.read().unwrap();
    let cfg = ProcrustesConfig { centered: true, scale: ScaleMode::LeastSquares, ..Default::default() };
    let mut m = build_model(Family::DenseBf16, Device::Gpu);
    let map = sample_map(D, D, 6, &cfg, Device::Gpu, 1101);
    let tgt = Array::from_slice(&rand_f32(D, 1102, 1.0), &[D], Device::Gpu).unwrap().astype(Dtype::BF16);
    for op in [SteerOp::Transform { map }, SteerOp::BlendTarget { target: tgt, alpha: 0.6 }] {
        m.steer = Some(ResidualSteer::new(1, PositionTarget::Range(1, 4), op).unwrap());
        let f_out = m.forward(&TOKENS[..6], &mut m.new_cache(), false).unwrap();
        let u_out = m.forward(&TOKENS[..6], &mut m.new_cache(), false).unwrap();
        eval_with(&[&f_out], EvalOptions { fuse: true }).unwrap();
        eval_with(&[&u_out], EvalOptions { fuse: false }).unwrap();
        assert_eq!(f_out.to_bits().unwrap(), u_out.to_bits().unwrap());
    }
}

#[test]
fn lora_and_steering_coexist_post_lora() {
    let _g = GPU_LOCK.read().unwrap();
    let mut mg = build_model(Family::DenseBf16, Device::Gpu);
    let mut mc = build_model(Family::DenseBf16, Device::Cpu);
    let lcfg = LoraConfig { seed: 7, ..LoraConfig::default() }.with_mlp();
    let mut ad_g = LoraAdapter::new(&mg, lcfg.clone()).unwrap();
    let mut ad_c = LoraAdapter::new(&mc, lcfg).unwrap();
    let fill = |params: Vec<Array>, dev: Device| -> Vec<Array> {
        params.into_iter().enumerate().map(|(idx, p)| {
            let v = rand_f32(p.size(), 1200 + idx as u64, 0.2);
            Array::from_slice(&v, p.shape(), dev).unwrap().astype(p.dtype())
        }).collect()
    };
    ad_g.set_params(fill(ad_g.params(), Device::Gpu)).unwrap();
    ad_c.set_params(fill(ad_c.params(), Device::Cpu)).unwrap();

    let base_r1 = mg.hidden_states_at(&TOKENS[..5], &[1]).unwrap().swap_remove(0);
    mg.adapter = Some(ad_g);
    mc.adapter = Some(ad_c);
    let lora_r1 = mg.hidden_states_at(&TOKENS[..5], &[1]).unwrap().swap_remove(0);
    assert_ne!(base_r1.to_bits().unwrap(), lora_r1.to_bits().unwrap(), "LoRA must modify residual");

    let tv = rand_f32(D, 1250, 1.0);
    let tg = Array::from_slice(&tv, &[D], Device::Gpu).unwrap().astype(Dtype::BF16);
    let tc = Array::from_slice(&tv, &[D], Device::Cpu).unwrap().astype(Dtype::BF16);
    mg.steer = Some(ResidualSteer::new(1, PositionTarget::All, SteerOp::BlendTarget { target: tg.clone(), alpha: 0.5 }).unwrap());
    mc.steer = Some(ResidualSteer::new(1, PositionTarget::All, SteerOp::BlendTarget { target: tc, alpha: 0.5 }).unwrap());

    let (lg, rg) = mg.forward_tapped(&TOKENS[..5], &mut mg.new_cache(), false, 1).unwrap();
    let (lc, rc) = mc.forward_tapped(&TOKENS[..5], &mut mc.new_cache(), false, 1).unwrap();
    assert_eq!(rg.to_bits().unwrap(), rc.to_bits().unwrap());
    assert_eq!(lg.to_bits().unwrap(), lc.to_bits().unwrap());

    let want_post_lora = inject(&lora_r1, &tg, 0.5).unwrap();
    let wrong_base = inject(&base_r1, &tg, 0.5).unwrap();
    assert_eq!(rg.to_bits().unwrap(), want_post_lora.to_bits().unwrap());
    assert_ne!(rg.to_bits().unwrap(), wrong_base.to_bits().unwrap());
}

#[test]
fn early_exit_hidden_states_at_matches_forward_tapped() {
    let _g = GPU_LOCK.read().unwrap();
    for fam in [Family::DenseBf16, Family::Hybrid] {
        for dev in [Device::Gpu, Device::Cpu] {
            let m = build_model(fam, dev);
            let n = m.layers.len();
            let req = [n - 1, 0, 1, n - 1];
            let got = m.hidden_states_at(&TOKENS[..6], &req).unwrap();
            assert_eq!(got.len(), req.len());
            assert_eq!(got[0].to_bits().unwrap(), m.hidden_states(&TOKENS[..6]).unwrap().to_bits().unwrap());
            assert_eq!(got[0].to_bits().unwrap(), got[3].to_bits().unwrap());
            for (idx, &l) in req.iter().enumerate() {
                let (logits_tap, tap) = m.forward_tapped(&TOKENS[..6], &mut m.new_cache(), false, l).unwrap();
                assert_eq!(got[idx].to_bits().unwrap(), tap.to_bits().unwrap(), "{fam:?} dev={dev:?} layer {l}");
                let logits_plain = m.forward(&TOKENS[..6], &mut m.new_cache(), false).unwrap();
                assert_eq!(logits_tap.to_bits().unwrap(), logits_plain.to_bits().unwrap());
            }
            let n0: usize = graph_stats(&[&m.hidden_states_at(&TOKENS[..4], &[0]).unwrap()[0]]).iter().map(|(_, k)| k).sum();
            let nl: usize = graph_stats(&[&m.hidden_states_at(&TOKENS[..4], &[n - 1]).unwrap()[0]]).iter().map(|(_, k)| k).sum();
            assert!(n0 < nl, "early exit at layer 0 ({n0}) must build fewer nodes than layer {} ({nl})", n - 1);
            assert!(m.hidden_states_at(&TOKENS[..4], &[n]).is_err());
            assert!(m.hidden_states_at(&[], &[0]).is_err());
            assert!(m.hidden_states_at(&TOKENS[..4], &[]).unwrap().is_empty());
        }
    }
}

#[test]
fn autodiff_value_and_grad_matches_finite_differences_and_t2() {
    let _g = GPU_LOCK.read().unwrap();
    let (b, t, d) = (1, 4, 6);
    let xv = rand_f32(b * t * d, 1401, 1.0);
    let tv = rand_f32(d, 1402, 1.0);
    let wv = rand_f32(b * t * d, 1403, 1.0);
    let cfg = ProcrustesConfig { centered: true, scale: ScaleMode::LeastSquares, ..Default::default() };

    for &(factored, pos) in &[
        (false, PositionTarget::All),
        (true, PositionTarget::Absolute(2)),
        (true, PositionTarget::Range(1, 3)),
    ] {
        let n_cal = if factored { 4 } else { 10 };
        let mg = sample_map(d, d, n_cal, &cfg, Device::Gpu, 1410);
        let mc = sample_map(d, d, n_cal, &cfg, Device::Cpu, 1410);
        let run_vg = |dev: Device, map: &ProcrustesMap| -> (Vec<u32>, Vec<u32>, Vec<u32>) {
            let x = Array::from_slice(&xv, &[b, t, d], dev).unwrap();
            let tgt = Array::from_slice(&tv, &[d], dev).unwrap();
            let w = Array::from_slice(&wv, &[b, t, d], dev).unwrap();
            let (val, grads) = value_and_grad(
                |p| {
                    let s1 = ResidualSteer::new(0, pos, SteerOp::Transform { map: map.clone() })?;
                    let s2 = ResidualSteer::new(0, pos, SteerOp::BlendTarget { target: p[1].clone(), alpha: 0.4 })?;
                    let h = s1.apply_to_block(0, &p[0], 0)?;
                    let y = s2.apply_to_block(0, &h, 0)?;
                    y.try_binary(&w, BinaryOp::Mul)?.try_sum_axes(&[0, 1, 2], false)
                },
                &[x, tgt],
            )
            .unwrap();
            (val.to_bits().unwrap(), grads[0].to_bits().unwrap(), grads[1].to_bits().unwrap())
        };
        let (vg, gxg, gtg) = run_vg(Device::Gpu, &mg);
        let (vc, gxc, gtc) = run_vg(Device::Cpu, &mc);
        assert_eq!((&vg, &gxg, &gtg), (&vc, &gxc, &gtc), "T2 GPU == CPU autodiff");

        let eval_f = |xs: &[f32], ts: &[f32]| -> f64 {
            let x = Array::from_slice(xs, &[b, t, d], Device::Cpu).unwrap();
            let tgt = Array::from_slice(ts, &[d], Device::Cpu).unwrap();
            let w = Array::from_slice(&wv, &[b, t, d], Device::Cpu).unwrap();
            let s1 = ResidualSteer::new(0, pos, SteerOp::Transform { map: mc.clone() }).unwrap();
            let s2 = ResidualSteer::new(0, pos, SteerOp::BlendTarget { target: tgt, alpha: 0.4 }).unwrap();
            let y = s2.apply_to_block(0, &s1.apply_to_block(0, &x, 0).unwrap(), 0).unwrap();
            f64::from(y.try_binary(&w, BinaryOp::Mul).unwrap().try_sum_axes(&[0, 1, 2], false).unwrap().to_vec().unwrap()[0])
        };
        let eps = 1e-3f32;
        for i in 0..xv.len() {
            let (mut xp, mut xm) = (xv.clone(), xv.clone());
            xp[i] += eps;
            xm[i] -= eps;
            let fd = (eval_f(&xp, &tv) - eval_f(&xm, &tv)) / (2.0 * f64::from(eps));
            let ad = f64::from(f32::from_bits(gxc[i]));
            assert!((ad - fd).abs() < 1e-3, "dx[{i}] ad={ad} fd={fd}");
        }
        for i in 0..tv.len() {
            let (mut tp, mut tm) = (tv.clone(), tv.clone());
            tp[i] += eps;
            tm[i] -= eps;
            let fd = (eval_f(&xv, &tp) - eval_f(&xv, &tm)) / (2.0 * f64::from(eps));
            let ad = f64::from(f32::from_bits(gtc[i]));
            assert!((ad - fd).abs() < 1e-3, "dtgt[{i}] ad={ad} fd={fd}");
        }
    }
}
