//! Unit & contract tests for `ProcrustesMap`, `FitAudit`, `ResidualSteer`, and `inject`.

use super::{GPU_LOCK, f64_to_arr, rand_f32, sample_map, tmp_path};
use rustmlx::steer::{
    FitAudit, PositionTarget, ProcrustesConfig, ProcrustesMap, ResidualSteer, ScaleMode, SteerOp,
    inject, ortho_tol_f32, random_orthogonal, use_factored_path,
};
use rustmlx::{Array, Device, Dtype, Error, graph_stats, safetensors};

#[test]
fn validator_rejections_and_ortho_tol_boundary() {
    let _g = GPU_LOCK.read().unwrap();
    let dev = Device::Cpu;
    let eye4 = ProcrustesMap::identity(4, dev).unwrap().r().unwrap().clone();
    let z4 = Array::from_slice(&[0.0f32; 4], &[4], dev).unwrap();

    // Bad scale: NaN, Inf, -Inf, 0.0, negative, AND positive subnormal (flushes to 0 under FTZ)
    for bad_s in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, -1.0, f32::from_bits(1), f32::from_bits(0x007f_ffff)] {
        assert!(ProcrustesMap::from_dense(eye4.clone(), None, None, bad_s).is_err(), "scale {bad_s:e}");
    }
    assert!(ProcrustesMap::from_dense(eye4.clone(), None, None, f32::MIN_POSITIVE).is_ok());

    // Wrong dtype (BF16 / F16 / U32)
    assert!(ProcrustesMap::from_dense(eye4.astype(Dtype::BF16), None, None, 1.0).is_err());
    assert!(ProcrustesMap::from_dense(eye4.astype(Dtype::F16), None, None, 1.0).is_err());
    assert!(ProcrustesMap::from_dense(Array::from_indices(&[1, 0, 0, 1], &[2, 2], dev).unwrap(), None, None, 1.0).is_err());
    assert!(ProcrustesMap::from_dense(eye4.clone(), Some(z4.astype(Dtype::BF16)), Some(z4.clone()), 1.0).is_err());

    // Bad shapes & partial centering
    assert!(ProcrustesMap::from_dense(z4.clone(), None, None, 1.0).is_err());
    assert!(ProcrustesMap::from_dense(eye4.reshape(&[1, 4, 4]), None, None, 1.0).is_err());
    assert!(ProcrustesMap::from_dense(eye4.clone(), Some(z4.clone()), None, 1.0).is_err());
    assert!(ProcrustesMap::from_dense(eye4.clone(), None, Some(z4.clone()), 1.0).is_err());
    assert!(ProcrustesMap::from_dense(eye4.clone(), Some(Array::from_slice(&[0.0; 3], &[3], dev).unwrap()), Some(z4.clone()), 1.0).is_err());

    // Non-finite weights and means
    let mut nan_r = vec![0.0f32; 16];
    for i in 0..4 { nan_r[i * 4 + i] = 1.0; }
    nan_r[0] = f32::NAN;
    assert!(ProcrustesMap::from_dense(Array::from_slice(&nan_r, &[4, 4], dev).unwrap(), None, None, 1.0).is_err());
    nan_r[0] = f32::INFINITY;
    assert!(ProcrustesMap::from_dense(Array::from_slice(&nan_r, &[4, 4], dev).unwrap(), None, None, 1.0).is_err());
    assert!(ProcrustesMap::from_dense(eye4.clone(), Some(Array::from_slice(&[0.0, f32::NAN, 0.0, 0.0], &[4], dev).unwrap()), Some(z4.clone()), 1.0).is_err());

    // Non-orthogonal dense: square, tall [6, 3], AND wide [3, 6]
    assert!(ProcrustesMap::from_dense(Array::from_slice(&[1.0, 0.2, 0.0, 1.0], &[2, 2], dev).unwrap(), None, None, 1.0).is_err());
    let mut tall = random_orthogonal(6, 3, 11).unwrap();
    tall[0] += 0.15;
    assert!(ProcrustesMap::from_dense(f64_to_arr(&tall, &[6, 3], dev), None, None, 1.0).is_err(), "non-ortho tall");
    let mut wide = random_orthogonal(3, 6, 12).unwrap();
    wide[0] += 0.15;
    assert!(ProcrustesMap::from_dense(f64_to_arr(&wide, &[3, 6], dev), None, None, 1.0).is_err(), "non-ortho wide");

    // Non-orthogonal factored U/V, rank mismatch, rank > min(d_in, d_out), device mismatch
    let u_ok = f64_to_arr(&random_orthogonal(6, 3, 1).unwrap(), &[6, 3], dev);
    let v_ok = f64_to_arr(&random_orthogonal(5, 3, 2).unwrap(), &[5, 3], dev);
    assert!(ProcrustesMap::from_factored(u_ok.clone(), v_ok.clone(), None, None, 1.0).is_ok());
    assert!(ProcrustesMap::from_factored(Array::from_slice(&[0.5f32; 18], &[6, 3], dev).unwrap(), v_ok.clone(), None, None, 1.0).is_err());
    assert!(ProcrustesMap::from_factored(u_ok.clone(), Array::from_slice(&[0.5f32; 15], &[5, 3], dev).unwrap(), None, None, 1.0).is_err());
    assert!(ProcrustesMap::from_factored(u_ok.clone(), f64_to_arr(&random_orthogonal(5, 2, 3).unwrap(), &[5, 2], dev), None, None, 1.0).is_err());
    // rank > min(d_in, d_out): u [3, 4], v [5, 4] — verify the rank guard itself fires (not a downstream zero-matrix ortho error)
    let Err(rank_err) = ProcrustesMap::from_factored(
        Array::from_slice(&[0.0f32; 12], &[3, 4], dev).unwrap(),
        Array::from_slice(&[0.0f32; 20], &[5, 4], dev).unwrap(),
        None,
        None,
        1.0,
    ) else {
        panic!("expected rank > min(d_in, d_out) to fail");
    };
    assert!(
        rank_err.to_string().contains("invalid factored shapes") && !rank_err.to_string().contains("orthogonality"),
        "expected upfront factored-shape/rank guard error, got: {rank_err}"
    );
    assert!(ProcrustesMap::from_factored(u_ok, f64_to_arr(&random_orthogonal(5, 3, 2).unwrap(), &[5, 3], Device::Gpu), None, None, 1.0).is_err());
    assert!(ProcrustesMap::identity(0, dev).is_err());

    // from_fit rejects mismatched fit.rank / fit.config.centered
    let xa = Array::from_slice(&rand_f32(10 * 4, 15, 1.0), &[10, 4], dev).unwrap();
    let ya = Array::from_slice(&rand_f32(10 * 4, 16, 1.0), &[10, 4], dev).unwrap();
    let (_, fit_ok) = ProcrustesMap::fit_arrays(&xa, &ya, &ProcrustesConfig::default()).unwrap();
    let mut bad_rank = fit_ok.clone();
    bad_rank.rank = 2;
    assert!(ProcrustesMap::from_fit(&bad_rank, dev).is_err());
    let mut bad_cen = fit_ok;
    bad_cen.config.centered = false;
    assert!(ProcrustesMap::from_fit(&bad_cen, dev).is_err());

    // ortho_tol_f32(k) boundary (k = 8 serial, k = 256 parallel >= 128)
    for k in [8usize, 256usize] {
        let tol = ortho_tol_f32(k);
        let make_diag = |factor: f64| -> Array {
            let d = (factor * tol) / (2.0 * (k as f64).sqrt());
            let mut m = vec![0.0f32; k * k];
            let diag = (1.0 + d) as f32;
            for i in 0..k { m[i * k + i] = diag; }
            Array::from_slice(&m, &[k, k], dev).unwrap()
        };
        assert!(ProcrustesMap::from_dense(make_diag(0.80), None, None, 1.0).is_ok(), "k={k} below tol");
        assert!(ProcrustesMap::from_dense(make_diag(1.20), None, None, 1.0).is_err(), "k={k} above tol");
    }

    // Loader rejects corrupted / tampered safetensors: bad ortho, bad version, bad d_in,
    // unexpected stray tensor, partial audit, invalid audit fields, and subnormal scale
    let p_bad = tmp_path("bad-load");
    let bad_arr = Array::from_slice(&[2.0f32, 0.0, 0.0, 1.0], &[2, 2], dev).unwrap();
    safetensors::save(&p_bad, &[("r", &bad_arr)], &[("format_version", "1"), ("repr", "dense")]).unwrap();
    assert!(ProcrustesMap::load(&p_bad, dev).is_err());
    safetensors::save(&p_bad, &[("r", &eye4)], &[("format_version", "99"), ("repr", "dense")]).unwrap();
    assert!(ProcrustesMap::load(&p_bad, dev).is_err());
    safetensors::save(&p_bad, &[("r", &eye4)], &[("format_version", "1"), ("repr", "dense"), ("d_in", "99")]).unwrap();
    assert!(ProcrustesMap::load(&p_bad, dev).is_err());
    // Extra stray tensor rejected
    safetensors::save(&p_bad, &[("r", &eye4), ("stray", &z4)], &[("format_version", "1"), ("repr", "dense")]).unwrap();
    assert!(ProcrustesMap::load(&p_bad, dev).is_err(), "extra stray tensor must fail");
    // Subnormal scale rejected
    safetensors::save(&p_bad, &[("r", &eye4)], &[("format_version", "1"), ("repr", "dense"), ("scale", "1e-42")]).unwrap();
    assert!(ProcrustesMap::load(&p_bad, dev).is_err(), "subnormal scale must fail");
    // Partial audit metadata (any audit key without full set) rejected
    safetensors::save(&p_bad, &[("r", &eye4)], &[("format_version", "1"), ("repr", "dense"), ("tol", "1e-14")]).unwrap();
    assert!(ProcrustesMap::load(&p_bad, dev).is_err(), "partial audit (tol only) must fail");
    safetensors::save(&p_bad, &[("r", &eye4)], &[("format_version", "1"), ("repr", "dense"), ("sweeps", "1")]).unwrap();
    assert!(ProcrustesMap::load(&p_bad, dev).is_err(), "partial audit (sweeps only) must fail");
    safetensors::save(&p_bad, &[("r", &eye4)], &[("format_version", "1"), ("repr", "dense"), ("rank_cap", "none")]).unwrap();
    assert!(ProcrustesMap::load(&p_bad, dev).is_err(), "partial audit (rank_cap only) must fail");
    safetensors::save(&p_bad, &[("r", &eye4)], &[("format_version", "1"), ("repr", "dense"), ("max_sweeps", "none")]).unwrap();
    assert!(ProcrustesMap::load(&p_bad, dev).is_err(), "partial audit (max_sweeps only) must fail");
    // Invalid audit values rejected; +inf fit_rel_err accepted
    fn base_meta<'a>(k_override: &str, v_override: &'a str) -> Vec<(&'static str, &'a str)> {
        let mut m = vec![
            ("format_version", "1"), ("repr", "dense"), ("d_in", "4"), ("d_out", "4"), ("rank", "4"),
            ("rank_cap", "none"), ("max_sweeps", "none"),
            ("centered", "false"), ("proper_rotation", "false"), ("scale_mode", "none"), ("scale", "1"),
            ("sweeps", "1"), ("converged", "true"), ("tol", "1e-14"), ("rank_tol", "1e-12"),
            ("fit_rel_err", "0"), ("ortho_err_u", "0"), ("ortho_err_v", "0"),
        ];
        for (k, v) in &mut m { if *k == k_override { *v = v_override; } }
        m
    }
    for (k, v) in [
        ("scale_mode", "custom"), ("tol", "0"), ("tol", "inf"), ("rank_tol", "1.0"), ("rank_tol", "0.0"),
        ("ortho_err_u", "-1e-6"), ("ortho_err_v", "inf"), ("fit_rel_err", "NaN"), ("fit_rel_err", "-0.1"),
        ("rank_cap", "0"), ("max_sweeps", "0"), ("rank_cap", "bad"), ("max_sweeps", "-1"),
    ] {
        safetensors::save(&p_bad, &[("r", &eye4)], &base_meta(k, v)).unwrap();
        assert!(ProcrustesMap::load(&p_bad, dev).is_err(), "bad audit {k}={v} must fail");
    }
    safetensors::save(&p_bad, &[("r", &eye4)], &base_meta("fit_rel_err", "inf")).unwrap();
    let inf_ok = ProcrustesMap::load(&p_bad, dev).unwrap();
    assert_eq!(inf_ok.audit().unwrap().fit_rel_err, f64::INFINITY);
    let _ = std::fs::remove_file(&p_bad);
}

#[test]
fn safetensors_round_trip_dense_and_factored() {
    let _g = GPU_LOCK.read().unwrap();
    // Dense centered + proper_rotation + LeastSquares + custom tol/rank_tol
    let cfg_d = ProcrustesConfig {
        centered: true, proper_rotation: true, scale: ScaleMode::LeastSquares,
        tol: 1e-13, rank_tol: 1e-11, ..Default::default()
    };
    let x = Array::from_slice(&rand_f32(14 * 8, 101, 1.5), &[14, 8], Device::Gpu).unwrap();
    let y = Array::from_slice(&rand_f32(14 * 8, 102, 1.5), &[14, 8], Device::Gpu).unwrap();
    let (map_d, fit_d) = ProcrustesMap::fit_arrays(&x, &y, &cfg_d).unwrap();
    // Direct from_fit preserves exact FitAudit from fit.config (never hardcoded defaults!)
    let from_fit_c = ProcrustesMap::from_fit(&fit_d, Device::Cpu).unwrap();
    assert_eq!(from_fit_c.audit(), map_d.audit());
    let a0 = from_fit_c.audit().unwrap();
    assert_eq!((a0.proper_rotation, a0.scale_mode.as_str(), a0.tol, a0.rank_tol, a0.centered), (true, "least_squares", 1e-13, 1e-11, true));

    let pd = tmp_path("dense");
    map_d.save(&pd).unwrap();
    for dev in [Device::Gpu, Device::Cpu] {
        let ld = ProcrustesMap::load(&pd, dev).unwrap();
        assert_eq!(ld.r().unwrap().to_bits().unwrap(), map_d.r().unwrap().to_bits().unwrap());
        assert_eq!(ld.mu_x().unwrap().to_bits().unwrap(), map_d.mu_x().unwrap().to_bits().unwrap());
        assert_eq!(ld.mu_y().unwrap().to_bits().unwrap(), map_d.mu_y().unwrap().to_bits().unwrap());
        assert_eq!(ld.scale().to_bits(), map_d.scale().to_bits());
        assert_eq!(ld.audit(), map_d.audit());
        let a: &FitAudit = ld.audit().unwrap();
        assert_eq!(
            (a.format_version.as_str(), a.repr.as_str(), a.d_in, a.d_out, a.rank_cap, a.max_sweeps, a.centered, a.proper_rotation, a.scale_mode.as_str()),
            ("1", "dense", 8, 8, None, None, true, true, "least_squares")
        );
        assert!(a.converged && a.sweeps >= 1 && a.ortho_err_u < 1e-12 && a.ortho_err_v < 1e-12);
    }
    let _ = std::fs::remove_file(&pd);

    // Factored centered + NormRatio with explicit rank_cap and max_sweeps
    let cfg_f = ProcrustesConfig { centered: true, scale: ScaleMode::NormRatio, rank: Some(4), max_sweeps: Some(80), ..Default::default() };
    let map_f = sample_map(12, 16, 6, &cfg_f, Device::Gpu, 202);
    assert!(map_f.is_factored() && map_f.centered() && map_f.rank() == 4);
    let pf = tmp_path("factored");
    map_f.save(&pf).unwrap();
    for dev in [Device::Gpu, Device::Cpu] {
        let lf = ProcrustesMap::load(&pf, dev).unwrap();
        assert_eq!(lf.u().unwrap().to_bits().unwrap(), map_f.u().unwrap().to_bits().unwrap());
        assert_eq!(lf.v().unwrap().to_bits().unwrap(), map_f.v().unwrap().to_bits().unwrap());
        assert_eq!(lf.mu_x().unwrap().to_bits().unwrap(), map_f.mu_x().unwrap().to_bits().unwrap());
        assert_eq!(lf.mu_y().unwrap().to_bits().unwrap(), map_f.mu_y().unwrap().to_bits().unwrap());
        assert_eq!(lf.scale().to_bits(), map_f.scale().to_bits());
        assert_eq!(lf.audit(), map_f.audit());
        let af = lf.audit().unwrap();
        assert_eq!((af.repr.as_str(), af.scale_mode.as_str(), af.rank_cap, af.max_sweeps), ("factored", "norm_ratio", Some(4), Some(80)));
    }
    let _ = std::fs::remove_file(&pf);

    // Uncentered without FitAudit (random_matched)
    let rnd = ProcrustesMap::identity(6, Device::Cpu).unwrap().random_matched(42).unwrap();
    assert!(rnd.audit().is_none() && !rnd.centered());
    let pr = tmp_path("no-audit");
    rnd.save(&pr).unwrap();
    let lr = ProcrustesMap::load(&pr, Device::Gpu).unwrap();
    assert!(lr.audit().is_none() && !lr.centered());
    assert_eq!(lr.r().unwrap().to_bits().unwrap(), rnd.r().unwrap().to_bits().unwrap());
    let _ = std::fs::remove_file(&pr);
}

#[test]
fn residual_steer_eager_validation_and_inject_broadcast() {
    let _g = GPU_LOCK.read().unwrap();
    let d = 8;
    let x = Array::from_slice(&rand_f32(6 * d, 310, 1.0), &[1, 6, d], Device::Cpu).unwrap();
    let t_ok = Array::from_slice(&rand_f32(d, 311, 1.0), &[d], Device::Cpu).unwrap();

    // ResidualSteer::new / validate rejects Range(a, b) with a >= b, non-finite alpha, bad target
    assert!(ResidualSteer::new(0, PositionTarget::Range(3, 3), SteerOp::BlendTarget { target: t_ok.clone(), alpha: 0.5 }).is_err());
    assert!(ResidualSteer::new(0, PositionTarget::Range(5, 2), SteerOp::BlendTarget { target: t_ok.clone(), alpha: 0.5 }).is_err());
    assert!(ResidualSteer::new(0, PositionTarget::All, SteerOp::BlendTarget { target: t_ok.clone(), alpha: f32::NAN }).is_err());
    assert!(ResidualSteer::new(0, PositionTarget::All, SteerOp::BlendTarget { target: Array::from_indices(&[1, 2, 3, 4], &[4], Device::Cpu).unwrap(), alpha: 0.0 }).is_err());
    assert!(ResidualSteer::new(0, PositionTarget::All, SteerOp::BlendTarget { target: Array::from_slice(&[0.0; 16], &[2, 1, 8], Device::Cpu).unwrap(), alpha: 0.0 }).is_err());
    assert!(ResidualSteer::new(0, PositionTarget::All, SteerOp::BlendTarget { target: Array::scalar(1.0, Device::Cpu).unwrap(), alpha: 0.0 }).is_err());

    // Eager validation at alpha == 0.0: wrong device, wrong D, out-of-bounds multi-pos, bad Range
    let bad_dev = ResidualSteer::new(1, PositionTarget::All, SteerOp::BlendTarget { target: t_ok.on(Device::Gpu), alpha: 0.0 }).unwrap();
    assert!(bad_dev.apply_to_block(1, &x, 0).is_err(), "device mismatch must fail at alpha=0");
    let bad_d = ResidualSteer::new(1, PositionTarget::All, SteerOp::BlendTarget { target: Array::from_slice(&[0.0; 4], &[4], Device::Cpu).unwrap(), alpha: 0.0 }).unwrap();
    assert!(bad_d.apply_to_block(1, &x, 0).is_err(), "hidden_size mismatch must fail at alpha=0");
    let bad_len = ResidualSteer::new(1, PositionTarget::All, SteerOp::BlendTarget { target: Array::from_slice(&rand_f32(4 * d, 312, 1.0), &[4, d], Device::Cpu).unwrap(), alpha: 0.0 }).unwrap();
    assert!(bad_len.apply_to_block(1, &x, 0).is_err(), "short multi-pos target must fail at alpha=0");
    let bad_range = ResidualSteer { layer: 1, position: PositionTarget::Range(4, 2), op: SteerOp::BlendTarget { target: t_ok.clone(), alpha: 0.0 } };
    assert!(bad_range.apply_to_block(1, &x, 0).is_err(), "inverted Range must fail at alpha=0");

    // b > 1 rejected with Error::Unsupported even at alpha == 0.0 or layer != self.layer
    let xb2 = Array::from_slice(&rand_f32(2 * 6 * d, 313, 1.0), &[2, 6, d], Device::Cpu).unwrap();
    let s0 = ResidualSteer::new(1, PositionTarget::All, SteerOp::BlendTarget { target: t_ok.clone(), alpha: 0.0 }).unwrap();
    assert!(matches!(s0.apply_to_block(1, &xb2, 0), Err(Error::Unsupported(_))));
    assert!(matches!(s0.apply_to_block(0, &xb2, 0), Err(Error::Unsupported(_))));

    // Public inject rejects upward broadcast, dtype/device mismatch, non-finite alpha BEFORE alpha==0
    let x1 = Array::from_slice(&rand_f32(d, 314, 1.0), &[1, 1, d], Device::Cpu).unwrap();
    let t6 = Array::from_slice(&rand_f32(6 * d, 315, 1.0), &[1, 6, d], Device::Cpu).unwrap();
    let t2 = Array::from_slice(&rand_f32(2 * 6 * d, 316, 1.0), &[2, 6, d], Device::Cpu).unwrap();
    assert!(inject(&x1, &t6, 0.0).is_err(), "inject upward broadcast along T must fail at alpha=0");
    assert!(inject(&x, &t2, 0.5).is_err(), "inject upward broadcast along B must fail");
    assert!(inject(&t_ok, &Array::from_slice(&[0.0; 8], &[1, 8], Device::Cpu).unwrap(), 0.0).is_err(), "inject rank expansion must fail at alpha=0");
    assert!(inject(&x, &t_ok.on(Device::Gpu), 0.0).is_err(), "inject device mismatch must fail at alpha=0");
    assert!(inject(&x, &Array::from_indices(&[0; 8], &[8], Device::Cpu).unwrap(), 0.0).is_err(), "inject non-float must fail at alpha=0");
    assert!(inject(&x, &t_ok, f32::INFINITY).is_err());
    assert_eq!(inject(&x, &t_ok, 0.0).unwrap().to_bits().unwrap(), x.to_bits().unwrap());
}

#[test]
fn t2_gpu_equals_cpu_apply_and_residual_steer() {
    let _g = GPU_LOCK.read().unwrap();
    for (n, di, do_, centered, scale) in [
        (12, 8, 8, true, ScaleMode::LeastSquares),
        (12, 8, 12, false, ScaleMode::None),
        (12, 12, 8, true, ScaleMode::NormRatio),
        (5, 10, 14, true, ScaleMode::LeastSquares),
        (5, 14, 10, false, ScaleMode::NormRatio),
    ] {
        let cfg = ProcrustesConfig { centered, scale, ..Default::default() };
        let mg = sample_map(di, do_, n, &cfg, Device::Gpu, 500 + (di * 17 + do_) as u64);
        let mc = sample_map(di, do_, n, &cfg, Device::Cpu, 500 + (di * 17 + do_) as u64);
        for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
            for shape in [vec![di], vec![1, di], vec![3, di], vec![7, di], vec![1, 6, di]] {
                let vals = rand_f32(shape.iter().product(), 700, 1.5);
                let xg = Array::from_slice(&vals, &shape, Device::Gpu).unwrap().astype(dt);
                let xc = Array::from_slice(&vals, &shape, Device::Cpu).unwrap().astype(dt);
                assert_eq!(mg.apply(&xg).unwrap().to_bits().unwrap(), mc.apply(&xc).unwrap().to_bits().unwrap(), "dt={dt:?} shape={shape:?}");
                assert_eq!(mg.random_matched(77).unwrap().apply(&xg).unwrap().to_bits().unwrap(), mc.random_matched(77).unwrap().apply(&xc).unwrap().to_bits().unwrap());
            }
        }
    }

    // ResidualSteer T2 across F32/F16/BF16, -0.0 preservation on alpha==0, identity alpha==1 recovery
    let (b, t, d) = (1, 6, 8);
    let mut xv = rand_f32(b * t * d, 801, 1.0);
    xv[0] = -0.0;
    let tv = rand_f32(d, 802, 1.0);
    let cfg = ProcrustesConfig { centered: true, scale: ScaleMode::NormRatio, ..Default::default() };
    let mg = sample_map(d, d, 4, &cfg, Device::Gpu, 803);
    let mc = sample_map(d, d, 4, &cfg, Device::Cpu, 803);
    let id_g = ProcrustesMap::identity(d, Device::Gpu).unwrap();
    for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
        let xg = Array::from_slice(&xv, &[b, t, d], Device::Gpu).unwrap().astype(dt);
        let xc = Array::from_slice(&xv, &[b, t, d], Device::Cpu).unwrap().astype(dt);
        let tg = Array::from_slice(&tv, &[d], Device::Gpu).unwrap().astype(dt);
        let tc = Array::from_slice(&tv, &[d], Device::Cpu).unwrap().astype(dt);
        for pos in [PositionTarget::All, PositionTarget::Absolute(2), PositionTarget::Range(1, 4), PositionTarget::LastInCall, PositionTarget::Absolute(99)] {
            for (op_g, op_c) in [
                (SteerOp::Transform { map: mg.clone() }, SteerOp::Transform { map: mc.clone() }),
                (SteerOp::BlendTarget { target: tg.clone(), alpha: 0.5 }, SteerOp::BlendTarget { target: tc.clone(), alpha: 0.5 }),
                (SteerOp::BlendTarget { target: tg.clone(), alpha: 0.0 }, SteerOp::BlendTarget { target: tc.clone(), alpha: 0.0 }),
            ] {
                let sg = ResidualSteer::new(1, pos, op_g).unwrap();
                let sc = ResidualSteer::new(1, pos, op_c).unwrap();
                assert_eq!(sg.apply_to_block(1, &xg, 0).unwrap().to_bits().unwrap(), sc.apply_to_block(1, &xc, 0).unwrap().to_bits().unwrap());
                assert_eq!(sg.apply_to_block(0, &xg, 0).unwrap().to_bits().unwrap(), xg.to_bits().unwrap());
            }
        }
        // alpha == 0.0 preserves -0.0 bit pattern with zero added graph nodes
        let base_nodes = graph_stats(&[&xg]);
        let s0 = ResidualSteer::new(0, PositionTarget::All, SteerOp::BlendTarget { target: tg.clone(), alpha: 0.0 }).unwrap();
        let out0 = s0.apply_to_block(0, &xg, 0).unwrap();
        assert_eq!(graph_stats(&[&out0]), base_nodes);
        assert_eq!(out0.to_bits().unwrap(), xg.to_bits().unwrap());

        // alpha == 1.0 on identity map recovers donor target exactly (within final cast to dt)
        let donor_mapped = id_g.apply(&tg).unwrap();
        let s1 = ResidualSteer::new(0, PositionTarget::Absolute(3), SteerOp::BlendTarget { target: donor_mapped, alpha: 1.0 }).unwrap();
        let out1 = s1.apply_to_block(0, &xg, 0).unwrap().try_slice(1, 3, 4).unwrap().try_reshape(&[d]).unwrap();
        let max_err = out1.to_vec().unwrap().iter().zip(tg.to_vec().unwrap()).map(|(&a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_err <= 1e-3, "identity alpha=1.0 dt={dt:?} max_err={max_err}");
    }
}

#[test]
fn full_rank_factored_equals_dense() {
    let _g = GPU_LOCK.read().unwrap();
    let (n, d) = (16, 8);
    let xv = rand_f32(n * d, 850, 1.5);
    let yv = rand_f32(n * d, 851, 1.5);
    let cfg_d = ProcrustesConfig { centered: true, scale: ScaleMode::LeastSquares, rank: None, ..Default::default() };
    let cfg_f = ProcrustesConfig { rank: Some(d), ..cfg_d.clone() };
    for dev in [Device::Gpu, Device::Cpu] {
        let xa = Array::from_slice(&xv, &[n, d], dev).unwrap();
        let ya = Array::from_slice(&yv, &[n, d], dev).unwrap();
        let (md, _) = ProcrustesMap::fit_arrays(&xa, &ya, &cfg_d).unwrap();
        let (mf, _) = ProcrustesMap::fit_arrays(&xa, &ya, &cfg_f).unwrap();
        assert!(!md.is_factored() && mf.is_factored() && mf.rank() == d);
        // Verify U V^T == R
        let uvt = mf.u().unwrap().try_matmul(&mf.v().unwrap().try_transpose(&[1, 0]).unwrap()).unwrap().to_vec().unwrap();
        let r = md.r().unwrap().to_vec().unwrap();
        let max_r_diff = uvt.iter().zip(&r).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_r_diff < 1e-5, "U V^T vs R diff={max_r_diff}");
    }
    let (md_g, _) = ProcrustesMap::fit_arrays(&Array::from_slice(&xv, &[n, d], Device::Gpu).unwrap(), &Array::from_slice(&yv, &[n, d], Device::Gpu).unwrap(), &cfg_d).unwrap();
    let (md_c, _) = ProcrustesMap::fit_arrays(&Array::from_slice(&xv, &[n, d], Device::Cpu).unwrap(), &Array::from_slice(&yv, &[n, d], Device::Cpu).unwrap(), &cfg_d).unwrap();
    let (mf_g, _) = ProcrustesMap::fit_arrays(&Array::from_slice(&xv, &[n, d], Device::Gpu).unwrap(), &Array::from_slice(&yv, &[n, d], Device::Gpu).unwrap(), &cfg_f).unwrap();
    let (mf_c, _) = ProcrustesMap::fit_arrays(&Array::from_slice(&xv, &[n, d], Device::Cpu).unwrap(), &Array::from_slice(&yv, &[n, d], Device::Cpu).unwrap(), &cfg_f).unwrap();
    let qv = rand_f32(5 * d, 852, 1.5);
    for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
        let qg = Array::from_slice(&qv, &[1, 5, d], Device::Gpu).unwrap().astype(dt);
        let qc = Array::from_slice(&qv, &[1, 5, d], Device::Cpu).unwrap().astype(dt);
        let yd_g = md_g.apply(&qg).unwrap();
        let yf_g = mf_g.apply(&qg).unwrap();
        assert_eq!(yd_g.to_bits().unwrap(), md_c.apply(&qc).unwrap().to_bits().unwrap());
        assert_eq!(yf_g.to_bits().unwrap(), mf_c.apply(&qc).unwrap().to_bits().unwrap());
        let tol = match dt { Dtype::F32 => 1e-5, Dtype::F16 => 5e-3, _ => 5e-2 };
        let diff = yd_g.to_vec().unwrap().iter().zip(yf_g.to_vec().unwrap()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(diff < tol, "full-rank factored vs dense dt={dt:?} diff={diff}");
    }
}

#[test]
fn multi_position_blend_target_strict_absolute_indexing() {
    let _g = GPU_LOCK.read().unwrap();
    let (t_tot, d) = (11usize, 8usize);
    let xv = rand_f32(t_tot * d, 860, 1.0);
    let tv = rand_f32(t_tot * d, 861, 1.0);
    let dev = Device::Gpu;
    let x_full = Array::from_slice(&xv, &[1, t_tot, d], dev).unwrap().astype(Dtype::BF16);

    // [T_tot, D] and [1, T_tot, D]: chunked (0..4, 4..8, 8..11) == one-shot (0..11) across all positions
    for tgt_shape in [vec![t_tot, d], vec![1, t_tot, d]] {
        let tgt = Array::from_slice(&tv, &tgt_shape, dev).unwrap().astype(Dtype::BF16);
        for pos in [PositionTarget::All, PositionTarget::Absolute(5), PositionTarget::Range(2, 9), PositionTarget::LastInCall] {
            let s = ResidualSteer::new(0, pos, SteerOp::BlendTarget { target: tgt.clone(), alpha: 0.5 }).unwrap();
            let one = s.apply_to_block_in_call(0, &x_full, 0, t_tot).unwrap();
            let mut parts = vec![];
            for (lo, hi) in [(0, 4), (4, 8), (8, 11)] {
                let chunk = x_full.try_slice(1, lo, hi).unwrap();
                parts.push(s.apply_to_block_in_call(0, &chunk, lo, t_tot).unwrap());
            }
            let refs: Vec<&Array> = parts.iter().collect();
            let chk = Array::try_concatenate(&refs, 1).unwrap();
            assert_eq!(one.to_bits().unwrap(), chk.to_bits().unwrap(), "shape={tgt_shape:?} pos={pos:?}");
        }
    }

    // Single-vector [D], [1, D], [1, 1, D] all broadcast identically
    let sv = rand_f32(d, 862, 1.0);
    let t1d = Array::from_slice(&sv, &[d], dev).unwrap();
    let t2d = Array::from_slice(&sv, &[1, d], dev).unwrap();
    let t3d = Array::from_slice(&sv, &[1, 1, d], dev).unwrap();
    let ref_bits = ResidualSteer::new(0, PositionTarget::Range(2, 9), SteerOp::BlendTarget { target: t1d, alpha: 0.4 }).unwrap().apply_to_block(0, &x_full, 0).unwrap().to_bits().unwrap();
    for t in [t2d, t3d] {
        let got = ResidualSteer::new(0, PositionTarget::Range(2, 9), SteerOp::BlendTarget { target: t, alpha: 0.4 }).unwrap().apply_to_block(0, &x_full, 0).unwrap().to_bits().unwrap();
        assert_eq!(got, ref_bits);
    }

    // Reject ambiguous local-length target: offset = 4, T = 4, target [4, D] must NOT wrap
    let x_chunk = x_full.try_slice(1, 4, 8).unwrap();
    let t4 = Array::from_slice(&rand_f32(4 * d, 863, 1.0), &[4, d], dev).unwrap();
    let s_all = ResidualSteer::new(0, PositionTarget::All, SteerOp::BlendTarget { target: t4, alpha: 0.5 }).unwrap();
    assert!(s_all.apply_to_block_in_call(0, &x_chunk, 4, 8).is_err(), "offset=4 T=4 target [4,D] must be rejected");

    // Range(2, 9) with target [7, D] or [1, 7, D] rejected consistently in one-shot AND chunked
    for sh in [vec![7, d], vec![1, 7, d]] {
        let t7 = Array::from_slice(&rand_f32(7 * d, 864, 1.0), &sh, dev).unwrap();
        let s_rng = ResidualSteer::new(0, PositionTarget::Range(2, 9), SteerOp::BlendTarget { target: t7, alpha: 0.5 }).unwrap();
        assert!(s_rng.apply_to_block_in_call(0, &x_full, 0, t_tot).is_err(), "one-shot Range(2,9) with {sh:?} must fail");
        assert!(s_rng.apply_to_block_in_call(0, &x_full.try_slice(1, 8, 11).unwrap(), 8, t_tot).is_err(), "chunk [8..11] Range(2,9) with {sh:?} must fail");
    }
}

#[test]
fn held_out_captured_variance_matches_direct_host() {
    let _g = GPU_LOCK.read().unwrap();
    let (d_in, d_out, n_cal) = (12, 10, 6);
    let cfg = ProcrustesConfig { centered: true, scale: ScaleMode::NormRatio, ..Default::default() };
    let map = sample_map(d_in, d_out, n_cal, &cfg, Device::Cpu, 870);
    assert!(map.is_factored());
    let r = map.rank();
    let v = map.v().unwrap().to_vec().unwrap();
    let mu_x = map.mu_x().unwrap().to_vec().unwrap();
    let held: Vec<Vec<f32>> = (0..5).map(|i| rand_f32(d_in, 880 + i, 1.5)).collect();

    for x in &held {
        let xc: Vec<f64> = (0..d_in).map(|j| f64::from(x[j]) - f64::from(mu_x[j])).collect();
        let denom: f64 = xc.iter().map(|a| a * a).sum();
        // Formula in steer_poc: ||xc @ V||_2^2 / ||xc||_2^2
        let coords: Vec<f64> = (0..r).map(|c| (0..d_in).map(|j| xc[j] * f64::from(v[j * r + c])).sum()).collect();
        let fast = coords.iter().map(|a| a * a).sum::<f64>() / denom;
        // Direct host projection: P_V(xc) = (xc @ V) @ V^T, ratio ||P_V(xc)||_2^2 / ||xc||_2^2
        let proj: Vec<f64> = (0..d_in).map(|j| (0..r).map(|c| coords[c] * f64::from(v[j * r + c])).sum()).collect();
        let direct = proj.iter().map(|a| a * a).sum::<f64>() / denom;
        assert!((fast - direct).abs() < 1e-6 && (0.0..=1.0 + 1e-6).contains(&fast), "fast={fast} direct={direct}");
    }
    // Vector strictly in span(V) has captured variance == 1.0
    let in_span: Vec<f64> = (0..d_in).map(|j| f64::from(v[j * r])).collect();
    let c0: f64 = (0..r).map(|c| { let d: f64 = (0..d_in).map(|j| in_span[j] * f64::from(v[j * r + c])).sum(); d * d }).sum();
    let n0: f64 = in_span.iter().map(|a| a * a).sum();
    assert!((c0 / n0 - 1.0).abs() < 1e-5);
}

#[test]
fn deterministic_dense_vs_factored_selection() {
    let _g = GPU_LOCK.read().unwrap();
    for (n, di, do_, rank, want_factored) in [
        (7, 8, 8, None, true),
        (8, 8, 8, None, false),
        (7, 8, 12, None, true),
        (8, 8, 12, None, false),
        (7, 12, 8, None, true),
        (8, 12, 8, None, false),
        (20, 8, 8, Some(4), true),
    ] {
        assert_eq!(use_factored_path(n, di, do_, rank), want_factored);
        let cfg = ProcrustesConfig { rank, ..Default::default() };
        let m = sample_map(di, do_, n, &cfg, Device::Cpu, 300 + n as u64);
        assert_eq!(m.is_factored(), want_factored, "n={n} di={di} do={do_} rank={rank:?}");
    }
}
