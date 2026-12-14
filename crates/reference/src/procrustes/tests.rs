#![allow(clippy::unwrap_used, clippy::expect_used)]

use super::*;
use crate::rng::Rng;

fn sample_mat(rows: usize, cols: usize, seed: u64) -> Vec<f64> {
    let mut rng = Rng::new(seed);
    (0..rows * cols).map(|_| rng.uniform(-2.0, 2.0) as f64).collect()
}

fn apply_lin(x: &[f64], r: &[f64], n: usize, di: usize, do_: usize, scale: f64, shift: &[f64]) -> Vec<f64> {
    let mut y = matmul_bt(x, r, n, di, do_);
    for i in 0..n {
        for o in 0..do_ {
            y[i * do_ + o] = shift[o] + scale * y[i * do_ + o];
        }
    }
    y
}

fn rel_err(a: &[f64], b: &[f64]) -> f64 {
    let (mut num, mut den) = (0.0, 0.0);
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = x - y;
        num += d * d;
        den += y * y;
    }
    sqrt_f64(num) / sqrt_f64(den)
}

fn proper_rot(d: usize, seed: u64) -> Vec<f64> {
    let mut r = random_orthogonal(d, d, seed).unwrap();
    if det_sign(&r, d) < 0.0 {
        for x in r.iter_mut().take(d) {
            *x = -*x;
        }
    }
    r
}

#[test]
fn static_selection_and_ortho_tol_pinned() {
    assert!(use_factored_path(5, 8, 8, None));
    assert!(!use_factored_path(8, 8, 8, None));
    assert!(!use_factored_path(10, 8, 12, None));
    assert!(use_factored_path(7, 8, 12, None));
    assert!(use_factored_path(20, 8, 8, Some(4)));
    assert_eq!(ortho_tol_f32(1), 1e-5);
    assert!(ortho_tol_f32(200) > 9e-5 && ortho_tol_f32(200) < 1e-4);
    assert!(ortho_tol_f32(4096) > 1.9e-3 && ortho_tol_f32(4096) < 2.0e-3);
}

#[test]
fn square_proper_and_reflected_recovery() {
    let (n, d) = (16, 6);
    let x = sample_mat(n, d, 11);
    let r_pos = proper_rot(d, 22);
    let shift = [3.0, -1.5, 0.25, 4.0, -2.0, 1.0];
    let y = apply_lin(&x, &r_pos, n, d, d, 1.0, &shift);
    let cfg_so = ProcrustesConfig { centered: true, proper_rotation: true, ..Default::default() };
    let res = fit(&x, &y, n, d, d, &cfg_so).unwrap();
    assert!(res.converged && res.fit_rel_err < 1e-12 && res.ortho_err_u < 1e-12 && res.ortho_err_v < 1e-12);
    let ProcrustesRepr::Dense(r_fit) = &res.repr else { panic!("dense") };
    assert_eq!(det_sign(r_fit, d), 1.0);
    assert!(rel_err(r_fit, &r_pos) < 1e-12);

    // Reflection det = -1: proper_rotation = false recovers exact reflection; true enforces det = +1 + Umeyama scale
    let mut r_neg = r_pos;
    for j in 0..d {
        r_neg[(d - 1) * d + j] = -r_neg[(d - 1) * d + j];
    }
    assert_eq!(det_sign(&r_neg, d), -1.0);
    let y_ref = apply_lin(&x, &r_neg, n, d, d, 2.5, &shift);
    let f_ref = fit(&x, &y_ref, n, d, d, &ProcrustesConfig { scale: ScaleMode::LeastSquares, ..Default::default() }).unwrap();
    assert!(f_ref.fit_rel_err < 1e-12 && (f_ref.scale - 2.5).abs() < 1e-12);
    let ProcrustesRepr::Dense(rf) = &f_ref.repr else { panic!("dense") };
    assert_eq!(det_sign(rf, d), -1.0);

    let f_so = fit(&x, &y_ref, n, d, d, &ProcrustesConfig { proper_rotation: true, scale: ScaleMode::LeastSquares, ..Default::default() }).unwrap();
    let ProcrustesRepr::Dense(rso) = &f_so.repr else { panic!("dense") };
    assert_eq!(det_sign(rso, d), 1.0);
    assert!(f_so.ortho_err_u < 1e-12 && f_so.ortho_err_v < 1e-12);
    // Verify Umeyama scale optimality: perturbing scale in either direction strictly worsens residual
    let base_err = rel_err(&f_so.apply(&x, n).unwrap(), &y_ref);
    for delta in [-1e-3, 1e-3] {
        let mut p = f_so.clone();
        p.scale += delta;
        assert!(rel_err(&p.apply(&x, n).unwrap(), &y_ref) > base_err);
    }
}

#[test]
fn rectangular_tall_and_wide_recovery() {
    let (n, di, do_) = (12, 4, 7);
    let x = sample_mat(n, di, 31);
    let r_tall = random_orthogonal(do_, di, 32).unwrap();
    let y = apply_lin(&x, &r_tall, n, di, do_, 1.0, &vec![0.5; do_]);
    let res = fit(&x, &y, n, di, do_, &ProcrustesConfig::default()).unwrap();
    assert!(res.converged && res.fit_rel_err < 1e-12 && res.ortho_err_u < 1e-12);
    let ProcrustesRepr::Dense(rf) = &res.repr else { panic!("dense") };
    assert!(rel_err(rf, &r_tall) < 1e-12);

    // Wide d_in = 7 > d_out = 4 (Pin 3 transpose + swap): X lies in row space of R_wide
    let (di2, do2) = (7, 4);
    let r_wide = random_orthogonal(do2, di2, 33).unwrap();
    let x2 = matmul(&sample_mat(n, do2, 34), &r_wide, n, do2, di2);
    let y2 = apply_lin(&x2, &r_wide, n, di2, do2, 1.0, &vec![-1.0; do2]);
    let res2 = fit(&x2, &y2, n, di2, do2, &ProcrustesConfig::default()).unwrap();
    assert!(res2.converged && res2.fit_rel_err < 1e-12 && res2.ortho_err_u < 1e-12 && res2.ortho_err_v < 1e-12);
}

#[test]
fn factored_subspace_and_centered_null_space() {
    // N < min(d_in, d_out) factored path with tall isometry R [16, 12]; centered drops null -> rank < N
    let (n, di, do_) = (8, 12, 16);
    let x = sample_mat(n, di, 41);
    let r = random_orthogonal(do_, di, 42).unwrap();
    let y = apply_lin(&x, &r, n, di, do_, 1.0, &vec![2.0; do_]);
    let res = fit(&x, &y, n, di, do_, &ProcrustesConfig::default()).unwrap();
    assert!(res.converged && res.rank < n && matches!(res.repr, ProcrustesRepr::Factored { .. }));
    assert!(res.fit_rel_err < 1e-12 && res.ortho_err_u < 1e-12 && res.ortho_err_v < 1e-12);

    // Square dense with N == D centered -> rank(X_c) <= D - 1 -> deterministic MGS null completion
    let d = 5;
    let x_sq = sample_mat(d, d, 43);
    let y_sq = apply_lin(&x_sq, &random_orthogonal(d, d, 44).unwrap(), d, d, d, 1.0, &vec![1.0; d]);
    let res_sq = fit(&x_sq, &y_sq, d, d, d, &ProcrustesConfig { proper_rotation: true, ..Default::default() }).unwrap();
    let ProcrustesRepr::Dense(rd) = &res_sq.repr else { panic!("dense") };
    assert!(res_sq.ortho_err_u < 1e-12 && res_sq.ortho_err_v < 1e-12 && res_sq.fit_rel_err < 1e-12);
    assert_eq!(det_sign(rd, d), 1.0);

    // Explicit rank cap on N > D forces factored path
    let res_r = fit(&sample_mat(12, 6, 45), &sample_mat(12, 6, 46), 12, 6, 6, &ProcrustesConfig { rank: Some(3), ..Default::default() }).unwrap();
    assert!(res_r.rank == 3 && matches!(res_r.repr, ProcrustesRepr::Factored { .. }));
    assert!(res_r.ortho_err_u < 1e-12 && res_r.ortho_err_v < 1e-12);

    // Constant clouds: factored errors on zero effective rank (FP_CONTRACT_STEER Pin 4); dense MGS completes
    let xc = vec![1.5; 2 * 4];
    let yc = vec![-2.0; 2 * 4];
    assert!(fit(&xc, &yc, 2, 4, 4, &ProcrustesConfig::default()).is_err());
    let d_zero = fit(&[1.5; 4 * 4], &[-2.0; 4 * 4], 4, 4, 4, &ProcrustesConfig::default()).unwrap();
    assert_eq!(d_zero.fit_rel_err, 0.0);
    assert!(d_zero.ortho_err_u < 1e-12);
}

#[test]
fn scale_modes_dense_and_factored() {
    let s_true = 2.75;
    for (n, di, do_) in [(14, 5, 5), (6, 10, 12)] {
        let x = sample_mat(n, di, 51);
        let r = random_orthogonal(do_, di, 52).unwrap();
        let y = apply_lin(&x, &r, n, di, do_, s_true, &vec![-0.75; do_]);
        for mode in [ScaleMode::NormRatio, ScaleMode::LeastSquares] {
            let res = fit(&x, &y, n, di, do_, &ProcrustesConfig { scale: mode, ..Default::default() }).unwrap();
            assert!((res.scale - s_true).abs() < 1e-12 && res.fit_rel_err < 1e-12);
        }
        let none = fit(&x, &y, n, di, do_, &ProcrustesConfig::default()).unwrap();
        assert_eq!(none.scale, 1.0);
        assert!(none.fit_rel_err > 0.5);
    }
}

#[test]
fn degenerate_tied_singular_values() {
    let d = 6;
    let mut diag = vec![0.0; d * d];
    for (i, &val) in [5.0, 5.0, 2.0, 2.0, 0.0, 0.0].iter().enumerate() {
        diag[i * d + i] = val;
    }
    let svd = jacobi_svd(&diag, d, d, &ProcrustesConfig::default(), true, None).unwrap();
    assert!(svd.converged && ortho_err_cols(&svd.u, d, d) < 1e-12 && ortho_err_cols(&svd.v, d, d) < 1e-12);
    for (g, w) in svd.sigmas.iter().zip([5.0, 5.0, 2.0, 2.0, 0.0, 0.0]) {
        assert!((g - w).abs() < 1e-12);
    }

    // Pin 4 tie-break: tied singular values keep ascending original column index order
    let tied_diag = [
        2.0, 0.0, 0.0, 0.0,
        0.0, 5.0, 0.0, 0.0,
        0.0, 0.0, 2.0, 0.0,
        0.0, 0.0, 0.0, 5.0,
    ];
    let ts = jacobi_svd(&tied_diag, 4, 4, &ProcrustesConfig::default(), true, None).unwrap();
    assert_eq!(ts.sigmas, vec![5.0, 5.0, 2.0, 2.0]);
    let want_cols = [1usize, 3, 0, 2];
    for (new_c, &orig_c) in want_cols.iter().enumerate() {
        for r in 0..4 {
            let want = if r == orig_c { 1.0 } else { 0.0 };
            assert_eq!(ts.u[r * 4 + new_c], want, "U[{r},{new_c}]");
            assert_eq!(ts.v[r * 4 + new_c], want, "V[{r},{new_c}]");
        }
    }

    let mut x = vec![0.0; d * d];
    for i in 0..d {
        x[i * d + i] = 3.0;
    }
    let res = fit(&x, &x, d, d, d, &ProcrustesConfig { centered: false, proper_rotation: true, ..Default::default() }).unwrap();
    assert!(res.converged && res.fit_rel_err < 1e-12 && res.ortho_err_u < 1e-12);
}

#[test]
fn jacobi_overflow_guard_large_zeta() {
    // alpha=1, beta=1e300, gamma=1e140 -> zeta=5e159 > 1e150 triggers 0.5/zeta guard
    let w = [1.0, 1e140, 0.0, 1e150];
    let svd = jacobi_svd(&w, 2, 2, &ProcrustesConfig::default(), true, None).unwrap();
    assert!(svd.converged && svd.u.iter().all(|v| v.is_finite()) && svd.v.iter().all(|v| v.is_finite()));
    assert!(ortho_err_cols(&svd.u, 2, 2) < 1e-12 && ortho_err_cols(&svd.v, 2, 2) < 1e-12);
    let mut us = svd.u.clone();
    for i in 0..2 {
        for j in 0..2 {
            us[i * 2 + j] *= svd.sigmas[j];
        }
    }
    assert!(rel_err(&matmul_bt(&us, &svd.v, 2, 2, 2), &w) < 1e-12);

    // alpha=1e-300, beta=1e300, gamma=1e-10 -> zeta=+Inf triggers gamma/(beta-alpha) fallback
    let w_inf = [1e-150, 1e140, 0.0, 1e150];
    let svd2 = jacobi_svd(&w_inf, 2, 2, &ProcrustesConfig::default(), true, None).unwrap();
    assert!(svd2.converged && svd2.sweeps <= 3);
    assert!(svd2.u.iter().all(|v| v.is_finite()) && svd2.v.iter().all(|v| v.is_finite()));
    assert!(ortho_err_cols(&svd2.u, 2, 2) < 1e-12 && ortho_err_cols(&svd2.v, 2, 2) < 1e-12);
    assert!((svd2.sigmas[0] / 1e150 - 1.0).abs() < 1e-12);
    assert!((svd2.sigmas[1] / 1e-150 - 1.0).abs() < 1e-12);
}

#[test]
fn rejects_invalid_inputs_and_non_finite() {
    let c = ProcrustesConfig::default();
    assert!(fit(&[], &[], 0, 2, 2, &c).is_err());
    assert!(fit(&[1.0], &[1.0], 1, 0, 1, &c).is_err());
    assert!(fit(&[1.0, 2.0], &[1.0], 1, 2, 2, &c).is_err());
    assert!(fit(&[f64::NAN, 1.0], &[1.0, 2.0], 1, 2, 2, &c).is_err());
    assert!(fit(&[1.0, 2.0], &[f64::INFINITY, 2.0], 1, 2, 2, &c).is_err());

    // Use a full-rank n=4 dataset where `c` succeeds so every config guard must fire on its own
    // (1-row centered input degenerates to [0, 0] and would fail downstream even if guards were deleted).
    let x4 = [1.0, 2.0, -1.5, 0.5, 2.5, -1.0, -0.5, -2.0];
    let y4 = [0.5, -1.0, 2.0, 1.5, -1.0, 2.5, 1.5, -0.5];
    assert!(fit(&x4, &y4, 4, 2, 2, &c).is_ok());

    for bad_tol in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let err = fit(&x4, &y4, 4, 2, 2, &ProcrustesConfig { tol: bad_tol, ..c.clone() }).unwrap_err();
        assert!(err.contains("tol"), "unexpected error for tol={bad_tol}: {err}");
    }
    for bad_rtol in [0.0, 1.0, 1.5, -0.1, f64::NAN] {
        let err = fit(&x4, &y4, 4, 2, 2, &ProcrustesConfig { rank_tol: bad_rtol, ..c.clone() }).unwrap_err();
        assert!(err.contains("rank_tol"), "unexpected error for rank_tol={bad_rtol}: {err}");
    }
    let err = fit(&x4, &y4, 4, 2, 2, &ProcrustesConfig { max_sweeps: Some(0), ..c.clone() }).unwrap_err();
    assert!(err.contains("max_sweeps"), "unexpected error: {err}");
    for bad_rank in [Some(0), Some(3)] {
        let err = fit(&x4, &y4, 4, 2, 2, &ProcrustesConfig { rank: bad_rank, ..c.clone() }).unwrap_err();
        assert!(err.contains("rank"), "unexpected error for rank={bad_rank:?}: {err}");
    }

    let sc = ProcrustesConfig { scale: ScaleMode::NormRatio, ..c.clone() };
    assert!(fit(&x4, &y4, 4, 2, 2, &sc).is_ok());
    let err_1row = fit(&[1.0, 2.0], &[1.0, 2.0], 1, 2, 2, &sc).unwrap_err();
    assert!(err_1row.contains("n >= 2") || err_1row.contains("NormRatio") || err_1row.contains("centered"), "unexpected error: {err_1row}");
    assert!(fit(&[0.0; 4], &[1.0; 4], 2, 2, 2, &sc).is_err());
    assert_eq!(det_sign(&[f64::NAN, 0.0, 0.0, 1.0], 2), 0.0);
    assert_eq!(det_sign(&[f64::INFINITY, 0.0, 0.0, 1.0], 2), 0.0);
}

#[test]
fn t0_bit_exact_determinism_and_golden() {
    let x = [1.0, 2.0, -0.5, 0.25, -1.0, 3.0, 2.5, -1.5, 0.75, 0.5, -2.0, 1.25];
    let y = [0.5, -1.0, 2.0, 1.5, 2.0, 0.25, -1.0, 3.0, -0.5, 1.25, 0.75, -2.0];
    let cfg = ProcrustesConfig { proper_rotation: true, scale: ScaleMode::LeastSquares, ..Default::default() };
    let (a, b) = (fit(&x, &y, 4, 3, 3, &cfg).unwrap(), fit(&x, &y, 4, 3, 3, &cfg).unwrap());
    assert_eq!((a.scale.to_bits(), a.sweeps), (b.scale.to_bits(), b.sweeps));
    let (ProcrustesRepr::Dense(ra), ProcrustesRepr::Dense(rb)) = (&a.repr, &b.repr) else { panic!("dense") };
    assert_eq!(ra.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), rb.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
    assert_eq!(a.singular_values.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), b.singular_values.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
    // Golden check on exact 90-degree 2D rotation (exact powers of two, bit-exact)
    let x2 = [1.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, -1.0];
    let y2 = [0.0, 1.0, -1.0, 0.0, 0.0, -1.0, 1.0, 0.0];
    let g = fit(&x2, &y2, 4, 2, 2, &ProcrustesConfig { centered: false, proper_rotation: true, ..Default::default() }).unwrap();
    let ProcrustesRepr::Dense(rg) = &g.repr else { panic!("dense") };
    let want = [0.0, -1.0, 1.0, 0.0];
    for (got, w) in rg.iter().zip(want) {
        assert!((got - w).abs() < 1e-15, "got={got} want={w}");
    }
    assert_eq!(g.sweeps, 1);
    assert!(g.converged);
}

#[test]
fn random_orthogonal_shapes_and_determinism() {
    assert!(random_orthogonal(0, 4, 1).is_err() && random_orthogonal(4, 0, 1).is_err());
    let (sq, sq2, other) = (
        random_orthogonal(6, 6, 99).unwrap(),
        random_orthogonal(6, 6, 99).unwrap(),
        random_orthogonal(6, 6, 100).unwrap(),
    );
    assert_eq!(sq.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), sq2.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
    assert_ne!(sq, other);
    assert!(ortho_err_cols(&sq, 6, 6) < 1e-12 && ortho_err_rows(&sq, 6, 6) < 1e-12);
    assert!(ortho_err_cols(&random_orthogonal(10, 5, 77).unwrap(), 10, 5) < 1e-12);
    assert!(ortho_err_rows(&random_orthogonal(5, 10, 88).unwrap(), 5, 10) < 1e-12);
}

#[test]
fn mutation_checks_fail_when_broken() {
    let (n, d) = (14, 5);
    let (x, r) = (sample_mat(n, d, 71), proper_rot(d, 72));
    let shift = [3.0, -2.5, 2.0, -1.5, 3.5];
    let y = apply_lin(&x, &r, n, d, d, 1.0, &shift);
    let good = fit(&x, &y, n, d, d, &ProcrustesConfig::default()).unwrap();
    assert!(good.fit_rel_err < 1e-12);

    // Mutation 1: transposing R breaks recovery
    let ProcrustesRepr::Dense(rg) = &good.repr else { panic!("dense") };
    let mut t = good.clone();
    t.repr = ProcrustesRepr::Dense(transpose(rg, d, d));
    assert!(rel_err(&t.apply(&x, n).unwrap(), &y) > 0.3);

    // Mutation 2: dropping centering breaks recovery on shifted cloud
    let unc = fit(&x, &y, n, d, d, &ProcrustesConfig { centered: false, ..Default::default() }).unwrap();
    assert!(unc.fit_rel_err > 0.3);

    // Mutation 3: omitting det = +1 flip leaves det = -1 on reflected cloud
    let mut r_ref = r;
    for v in r_ref.iter_mut().take(d) {
        *v = -*v;
    }
    let y_ref = apply_lin(&x, &r_ref, n, d, d, 1.0, &shift);
    let nf = fit(&x, &y_ref, n, d, d, &ProcrustesConfig { proper_rotation: false, ..Default::default() }).unwrap();
    let ProcrustesRepr::Dense(rnf) = &nf.repr else { panic!("dense") };
    assert_eq!(det_sign(rnf, d), -1.0);

    // Sweep cap respected
    let cap = fit(&x, &y, n, d, d, &ProcrustesConfig { max_sweeps: Some(1), ..Default::default() }).unwrap();
    assert_eq!(cap.sweeps, 1);
    assert!(!cap.converged);
}

#[test]
fn scale_invariance_extreme_magnitudes() {
    let (n, d) = (10, 4);
    let x0 = sample_mat(n, d, 101);
    let r = proper_rot(d, 102);
    let y0 = apply_lin(&x0, &r, n, d, d, 2.5, &[0.5, -1.0, 0.25, 1.5]);

    for mag in [1e100, 1e-120] {
        let x: Vec<f64> = x0.iter().map(|&v| v * mag).collect();
        let y: Vec<f64> = y0.iter().map(|&v| v * mag).collect();
        for mode in [ScaleMode::NormRatio, ScaleMode::LeastSquares] {
            let cfg = ProcrustesConfig { proper_rotation: true, scale: mode, ..Default::default() };
            let res = fit(&x, &y, n, d, d, &cfg).unwrap();
            assert_eq!(res.config, cfg);
            assert!(res.converged && res.fit_rel_err < 1e-12 && res.ortho_err_u < 1e-12);
            assert!((res.scale - 2.5).abs() < 1e-12);
            let ProcrustesRepr::Dense(rf) = &res.repr else { panic!("dense") };
            assert!(rel_err(rf, &r) < 1e-12);
            assert!(res.singular_values.iter().all(|&s| s.is_finite() && s > 0.0));
        }
        // Factored path at extreme magnitudes
        let xf: Vec<f64> = sample_mat(4, 7, 103).into_iter().map(|v| v * mag).collect();
        let rf = random_orthogonal(9, 7, 104).unwrap();
        let yf = apply_lin(&xf, &rf, 4, 7, 9, 1.5, &[0.25 * mag; 9]);
        let res_f = fit(&xf, &yf, 4, 7, 9, &ProcrustesConfig { scale: ScaleMode::LeastSquares, ..Default::default() }).unwrap();
        assert!(res_f.converged && res_f.fit_rel_err < 1e-12 && (res_f.scale - 1.5).abs() < 1e-12);
        assert!(res_f.ortho_err_u < 1e-12 && res_f.ortho_err_v < 1e-12);
    }

    // Singular value scale overflow (1e200 * 1e200 = Inf) rejected cleanly
    let x_ov: Vec<f64> = x0.iter().map(|&v| v * 1e200).collect();
    let y_ov: Vec<f64> = y0.iter().map(|&v| v * 1e200).collect();
    assert!(fit(&x_ov, &y_ov, n, d, d, &ProcrustesConfig::default()).is_err());
}

#[test]
fn hadamard_mgs_completion_with_large_rank_tol() {
    // 3 columns of 4x4 normalized Hadamard matrix: every e_b has projection residual norm = 0.5.
    // With rank_tol = 0.5, MGS must still use MGS_INDEP_TOL (1e-12) and complete column 3 cleanly.
    let x = [
        2.0,  2.0,  2.0,  2.0,
        1.5, -1.5,  1.5, -1.5,
        1.5,  1.5, -1.5, -1.5,
        0.0,  0.0,  0.0,  0.0,
    ];
    let cfg = ProcrustesConfig { centered: false, rank_tol: 0.5, ..Default::default() };
    let res = fit(&x, &x, 4, 4, 4, &cfg).unwrap();
    assert!(res.converged && res.fit_rel_err < 1e-12);
    assert!(res.ortho_err_u < 1e-12 && res.ortho_err_v < 1e-12);
    assert_eq!(res.config, cfg);
}

#[test]
fn non_positive_scale_rejections_and_zero_y_rel_err() {
    // 1-D reflected with proper_rotation + LeastSquares -> negative trace -> Err
    let ls_so = ProcrustesConfig { proper_rotation: true, scale: ScaleMode::LeastSquares, ..Default::default() };
    assert!(fit(&[-1.0, 1.0], &[1.0, -1.0], 2, 1, 1, &ls_so).is_err());

    // 2-D equal singular values reflected with proper_rotation + LeastSquares -> zero trace -> Err
    let x2 = [1.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, -1.0];
    let y2_ref = [1.0, 0.0, 0.0, -1.0, -1.0, 0.0, 0.0, 1.0];
    assert!(fit(&x2, &y2_ref, 4, 2, 2, &ls_so).is_err());

    // Zero centered Y with NormRatio or LeastSquares -> Err
    let y_zero = [0.0; 8];
    assert!(fit(&x2, &y_zero, 4, 2, 2, &ProcrustesConfig { scale: ScaleMode::NormRatio, ..Default::default() }).is_err());
    assert!(fit(&x2, &y_zero, 4, 2, 2, &ProcrustesConfig { scale: ScaleMode::LeastSquares, ..Default::default() }).is_err());

    // Non-constant X + zero Y with ScaleMode::None -> fit_rel_err == INFINITY (never falsely 0.0)
    let res = fit(&x2, &y_zero, 4, 2, 2, &ProcrustesConfig::default()).unwrap();
    assert_eq!(res.fit_rel_err, f64::INFINITY);
    assert!(res.ortho_err_u < 1e-12 && res.ortho_err_v < 1e-12);
}

#[test]
fn rectangular_mgs_wide_factored_rank_clamp_and_edge_dims() {
    // Tall dense with centered null completion (n == d_in < d_out)
    let (n_t, di_t, do_t) = (4, 4, 6);
    let xt = sample_mat(n_t, di_t, 111);
    let rt = random_orthogonal(do_t, di_t, 112).unwrap();
    let yt = apply_lin(&xt, &rt, n_t, di_t, do_t, 1.0, &[1.0; 6]);
    let res_t = fit(&xt, &yt, n_t, di_t, do_t, &ProcrustesConfig::default()).unwrap();
    assert!(matches!(res_t.repr, ProcrustesRepr::Dense(_)));
    assert!(res_t.converged && res_t.fit_rel_err < 1e-12 && res_t.ortho_err_u < 1e-12 && res_t.ortho_err_v < 1e-12);

    // Wide dense with centered null completion (n == d_out < d_in, Pin 3 transpose)
    let (n_w, di_w, do_w) = (4, 6, 4);
    let rw = random_orthogonal(do_w, di_w, 113).unwrap();
    let xw = matmul(&sample_mat(n_w, do_w, 114), &rw, n_w, do_w, di_w);
    let yw = apply_lin(&xw, &rw, n_w, di_w, do_w, 1.0, &[-0.5; 4]);
    let res_w = fit(&xw, &yw, n_w, di_w, do_w, &ProcrustesConfig::default()).unwrap();
    assert!(matches!(res_w.repr, ProcrustesRepr::Dense(_)));
    assert!(res_w.converged && res_w.fit_rel_err < 1e-12 && res_w.ortho_err_u < 1e-12 && res_w.ortho_err_v < 1e-12);

    // Wide factored path where r_y < r_x (Pin 3 transpose inside fit_factored)
    let (n_wf, di_wf, do_wf) = (6, 10, 4);
    let r_wf = random_orthogonal(do_wf, di_wf, 115).unwrap();
    let x_wf = matmul(&sample_mat(n_wf, do_wf, 116), &r_wf, n_wf, do_wf, di_wf);
    let y_wf = apply_lin(&x_wf, &r_wf, n_wf, di_wf, do_wf, 1.0, &[0.25; 4]);
    let res_wf = fit(&x_wf, &y_wf, n_wf, di_wf, do_wf, &ProcrustesConfig { rank: Some(3), ..Default::default() }).unwrap();
    assert!(matches!(res_wf.repr, ProcrustesRepr::Factored { .. }) && res_wf.rank == 3);
    assert!(res_wf.converged && res_wf.ortho_err_u < 1e-12 && res_wf.ortho_err_v < 1e-12);

    // Explicit rank > effective_rank clamps to effective_rank
    let xc = sample_mat(4, 6, 117);
    let yc = sample_mat(4, 6, 118);
    let cfg_cl = ProcrustesConfig { rank: Some(5), ..Default::default() };
    let res_cl = fit(&xc, &yc, 4, 6, 6, &cfg_cl).unwrap();
    assert_eq!(res_cl.rank, 3);
    assert_eq!(res_cl.singular_values.len(), 3);
    assert_eq!(res_cl.config, cfg_cl);
    assert!(res_cl.ortho_err_u < 1e-12 && res_cl.ortho_err_v < 1e-12);

    // n == 1 (factored, sweeps == 0) and d == 1 (dense, sweeps == 0)
    let r1 = random_orthogonal(3, 3, 119).unwrap();
    let x1 = [1.0, -2.0, 0.5];
    let y1 = apply_lin(&x1, &r1, 1, 3, 3, 1.0, &[0.0; 3]);
    let f_n1 = fit(&x1, &y1, 1, 3, 3, &ProcrustesConfig { centered: false, ..Default::default() }).unwrap();
    assert_eq!((f_n1.sweeps, f_n1.converged, f_n1.rank), (0, true, 1));
    assert!(f_n1.fit_rel_err < 1e-12 && f_n1.ortho_err_u < 1e-12 && f_n1.ortho_err_v < 1e-12);

    let f_d1 = fit(&[2.0], &[5.0], 1, 1, 1, &ProcrustesConfig { centered: false, scale: ScaleMode::LeastSquares, ..Default::default() }).unwrap();
    assert_eq!((f_d1.sweeps, f_d1.converged), (0, true));
    assert!((f_d1.scale - 2.5).abs() < 1e-15 && f_d1.fit_rel_err < 1e-15);

    // default_max_sweeps formula and None integration
    assert_eq!(default_max_sweeps(1), 60);
    assert_eq!(default_max_sweeps(30), 60);
    assert_eq!(default_max_sweeps(31), 62);
    assert_eq!(default_max_sweeps(usize::MAX), usize::MAX);
    let (x32, r32) = (sample_mat(36, 32, 120), random_orthogonal(32, 32, 121).unwrap());
    let y32 = apply_lin(&x32, &r32, 36, 32, 32, 1.0, &vec![0.0; 32]);
    let f32 = fit(&x32, &y32, 36, 32, 32, &ProcrustesConfig::default()).unwrap();
    assert_eq!(f32.config.max_sweeps, None);
    assert!(f32.converged && f32.fit_rel_err < 1e-12 && f32.ortho_err_u < 1e-12);
}

#[test]
fn t0_hardcoded_hex_goldens() {
    let bits = |xs: &[f64]| -> Vec<u64> { xs.iter().map(|v| v.to_bits()).collect() };

    // (a) non-trivial dense Jacobi SVD (sweeps = 5 > 1)
    let x_a = [1.0, 2.0, -0.5, 0.25, -1.0, 3.0, 2.5, -1.5, 0.75, 0.5, -2.0, 1.25];
    let y_a = [0.5, -1.0, 2.0, 1.5, 2.0, 0.25, -1.0, 3.0, -0.5, 1.25, 0.75, -2.0];
    let fa = fit(&x_a, &y_a, 4, 3, 3, &ProcrustesConfig { proper_rotation: true, scale: ScaleMode::LeastSquares, ..Default::default() }).unwrap();
    let ProcrustesRepr::Dense(ra) = &fa.repr else { panic!("dense") };
    assert_eq!(fa.sweeps, 5);
    assert!(fa.converged);
    assert_eq!(fa.scale.to_bits(), 0x3feef0dc400eccb1);
    assert_eq!(bits(&fa.singular_values), vec![0x402842cd464887f5, 0x4010feaaacd720db, 0x40004c5e52361722]);
    assert_eq!(bits(ra), vec![
        0xbfe8526ae08961dc, 0x3fc1a908f3ddf2fc, 0x3fe452389a600772,
        0x3fe20bdc96952d78, 0xbfd61d2ad715eb9f, 0x3fe800640aeaa230,
        0x3fd4aa8b9882eeff, 0x3fedb3e461717dfe, 0x3fc7a808944853ca,
    ]);

    // (b) factored QR + Jacobi SVD (n=3, d_in=4, d_out=4 -> rank=2, sweeps=3)
    let x_b = [1.0, -0.5, 2.0, 0.25, -1.5, 0.75, -0.25, 1.25, 0.5, 1.5, -1.0, -0.75];
    let y_b = [0.25, 1.0, -1.5, 0.5, 2.0, -0.5, 0.75, -1.25, -1.0, 0.5, 1.25, 1.5];
    let fb = fit(&x_b, &y_b, 3, 4, 4, &ProcrustesConfig { scale: ScaleMode::NormRatio, ..Default::default() }).unwrap();
    let ProcrustesRepr::Factored { u: ub, v: vb } = &fb.repr else { panic!("factored") };
    assert_eq!((fb.rank, fb.sweeps, fb.converged), (2, 3, true));
    assert_eq!(fb.scale.to_bits(), 0x3ff0e9dc5c31340e);
    assert_eq!(bits(&fb.singular_values), vec![0x401aa573723936b9, 0x4017b20a04b2ea84]);
    assert_eq!(bits(ub), vec![
        0x3fe24ab711cd8416, 0xbfdb0a8a0417b75b, 0xbfd902b4dbbe5739, 0xbfc0f302fa848b28,
        0x3fdd70203a724604, 0x3fea7fa78728d022, 0xbfe1c97820dad048, 0x3fd6016869c9f062,
    ]);
    assert_eq!(bits(vb), vec![
        0xbfe9711033e3abe0, 0x3fb6c29d8027a9a3, 0x3fbdb61863159069, 0x3fe09219e5224605,
        0xbfd38bd794f8a838, 0xbfe7a87dc94e593e, 0x3fe05a5316bd38c9, 0xbfdaf3d30c8e2419,
    ]);

    // (c) MGS null completion (n=3, d=3 centered -> col 2 is null and completed by MGS)
    let x_c = [1.0, 0.5, -1.5, -0.25, 2.0, 0.75, 1.5, -1.0, 0.25];
    let y_c = [-0.5, 1.5, 0.25, 1.25, -0.75, 2.0, 0.75, 0.5, -1.25];
    let fc = fit(&x_c, &y_c, 3, 3, 3, &ProcrustesConfig { proper_rotation: true, ..Default::default() }).unwrap();
    let ProcrustesRepr::Dense(rc) = &fc.repr else { panic!("dense") };
    assert_eq!((fc.sweeps, fc.converged), (5, true));
    assert!(fc.singular_values[2] <= fc.singular_values[0] * fc.config.rank_tol);
    assert_eq!(bits(&fc.singular_values), vec![0x401ab379b741e9c7, 0x4003ba4af1f63a66, 0x3c9cf6a1a5adfd37]);
    assert_eq!(bits(rc), vec![
        0x3fe0c6dffe3918b2, 0x3fd28ad64b23997c, 0x3fe99fb5cd16926a,
        0x3fe93e1a33acc604, 0x3fc82fb5d7af8f59, 0xbfe2b708fcde39a4,
        0xbfd48725fd71752f, 0x3fee065479dc3154, 0xbfc092bbc3aa60da,
    ]);

    // (d) random_orthogonal (square 3x3 and wide 2x3 fill-then-transpose)
    assert_eq!(bits(&random_orthogonal(3, 3, 99).unwrap()), vec![
        0xbfe3cf578f76f5d0, 0x3fdff4e1a0924b89, 0xbfe365bf6181de38,
        0xbfe8d280432cc683, 0xbfd12964b222034b, 0x3fe24823ad49e30a,
        0xbfbf6a91cfb5d27e, 0xbfea5d32dc8b27a7, 0xbfe1b4d36d2b3989,
    ]);
    assert_eq!(bits(&random_orthogonal(2, 3, 77).unwrap()), vec![
        0x3fcdcd7434e81c78, 0xbfe7edf78ed46b85, 0x3fe3e5764ed38770,
        0xbfe32f8a5c634bdf, 0x3fd927121b819373, 0x3fe64f6974240a5c,
    ]);
}

#[test]
fn model_width_rectangular_factored_fits() {
    let n = 8;
    for (idx, &(d_in, d_out)) in [(1024, 2560), (2560, 4096), (1024, 4096), (1024, 1024)].iter().enumerate() {
        let x = sample_mat(n, d_in, 200 + (idx as u64) * 2);
        let y = sample_mat(n, d_out, 201 + (idx as u64) * 2);
        let res = fit(&x, &y, n, d_in, d_out, &ProcrustesConfig::default()).unwrap();
        assert!(matches!(res.repr, ProcrustesRepr::Factored { .. }));
        assert!(res.converged, "({d_in}->{d_out}) did not converge");
        assert!(res.rank >= 1 && res.rank < n, "({d_in}->{d_out}) rank={}", res.rank);
        assert!(res.ortho_err_u < 1e-12 && res.ortho_err_v < 1e-12, "({d_in}->{d_out}) ortho=({}, {})", res.ortho_err_u, res.ortho_err_v);
    }
}

#[test]
fn planted_affine_recovery_and_f32_rounding_ortho_bound() {
    let round_f32 = |xs: &[f64]| -> Vec<f64> { xs.iter().map(|&v| f64::from(v as f32)).collect() };
    let s_true = 3.25;

    // Dense square planted rotation + scale + exact non-zero means mu_x, mu_y
    let (n, d) = (20, 12);
    let (_, xc) = center_rows(&sample_mat(n, d, 220), n, d);
    let mu_x: Vec<f64> = (0..d).map(|j| 1.5 - 0.3 * (j as f64)).collect();
    let mu_y: Vec<f64> = (0..d).map(|j| -2.25 + 0.4 * (j as f64)).collect();
    let mut x = vec![0.0; n * d];
    for i in 0..n { for j in 0..d { x[i * d + j] = xc[i * d + j] + mu_x[j]; } }
    let r_true = proper_rot(d, 221);
    let y = apply_lin(&xc, &r_true, n, d, d, s_true, &mu_y);
    let cfg = ProcrustesConfig { centered: true, proper_rotation: true, scale: ScaleMode::LeastSquares, ..Default::default() };
    let res = fit(&x, &y, n, d, d, &cfg).unwrap();
    assert!(res.converged && res.fit_rel_err < 1e-12 && (res.scale - s_true).abs() < 1e-12);
    assert!(rel_err(res.mu_x.as_ref().unwrap(), &mu_x) < 1e-12);
    assert!(rel_err(res.mu_y.as_ref().unwrap(), &mu_y) < 1e-12);
    let ProcrustesRepr::Dense(r_fit) = &res.repr else { panic!("dense") };
    assert!(rel_err(r_fit, &r_true) < 1e-12);
    let r32 = round_f32(r_fit);
    assert!(ortho_err_cols(&r32, d, d) < ortho_tol_f32(d));
    assert!(ortho_err_rows(&r32, d, d) < ortho_tol_f32(d));

    // Factored rectangular planted isometry + scale + means -> f32 rounding within ortho_tol_f32(r)
    let (nf, di, do_) = (8, 16, 20);
    let (_, xcf) = center_rows(&sample_mat(nf, di, 222), nf, di);
    let mu_xf: Vec<f64> = (0..di).map(|j| 0.75 + 0.1 * (j as f64)).collect();
    let mu_yf: Vec<f64> = (0..do_).map(|j| -1.25 - 0.05 * (j as f64)).collect();
    let mut xf = vec![0.0; nf * di];
    for i in 0..nf { for j in 0..di { xf[i * di + j] = xcf[i * di + j] + mu_xf[j]; } }
    let rf_true = random_orthogonal(do_, di, 223).unwrap();
    let yf = apply_lin(&xcf, &rf_true, nf, di, do_, s_true, &mu_yf);
    let res_f = fit(&xf, &yf, nf, di, do_, &ProcrustesConfig { centered: true, scale: ScaleMode::LeastSquares, ..Default::default() }).unwrap();
    assert!(res_f.converged && res_f.fit_rel_err < 1e-12 && (res_f.scale - s_true).abs() < 1e-12);
    assert!(rel_err(res_f.mu_x.as_ref().unwrap(), &mu_xf) < 1e-12);
    assert!(rel_err(res_f.mu_y.as_ref().unwrap(), &mu_yf) < 1e-12);
    let ProcrustesRepr::Factored { u, v } = &res_f.repr else { panic!("factored") };
    assert!(ortho_err_cols(&round_f32(u), do_, res_f.rank) < ortho_tol_f32(res_f.rank));
    assert!(ortho_err_cols(&round_f32(v), di, res_f.rank) < ortho_tol_f32(res_f.rank));
}

#[test]
fn near_tie_and_exact_tie_singular_value_stable_sort() {
    // Near-ties within rank_tol (1e-12): 5.0 - 5e-13, 5.0, 5.0 + 5e-13, 5.0 -> exact order [2, 1, 3, 0]
    let vals = [5.0 - 5e-13, 5.0, 5.0 + 5e-13, 5.0];
    let mut diag = vec![0.0; 16];
    for (i, &v) in vals.iter().enumerate() { diag[i * 4 + i] = v; }
    let svd = jacobi_svd(&diag, 4, 4, &ProcrustesConfig::default(), true, None).unwrap();
    assert!(svd.converged);
    let want_cols = [2usize, 1, 3, 0];
    for (new_c, &orig_c) in want_cols.iter().enumerate() {
        assert_eq!(svd.sigmas[new_c], vals[orig_c]);
        for r in 0..4 {
            let want = if r == orig_c { 1.0 } else { 0.0 };
            assert_eq!(svd.u[r * 4 + new_c], want, "U[{r},{new_c}]");
            assert_eq!(svd.v[r * 4 + new_c], want, "V[{r},{new_c}]");
        }
    }
}

#[test]
fn row_permutation_invariance_dense_and_factored() {
    let permute = |a: &[f64], cols: usize, perm: &[usize]| -> Vec<f64> {
        let mut out = vec![0.0; perm.len() * cols];
        for (dst, &src) in perm.iter().enumerate() {
            out[dst * cols..(dst + 1) * cols].copy_from_slice(&a[src * cols..(src + 1) * cols]);
        }
        out
    };
    let frob_diff = |a: &[f64], b: &[f64]| -> f64 { frobenius_norm_diff(a, b) };

    // Dense
    let (n, d) = (16, 6);
    let x = sample_mat(n, d, 240);
    let r = proper_rot(d, 241);
    let y = apply_lin(&x, &r, n, d, d, 1.75, &[0.5, -1.0, 2.0, -0.25, 1.25, -0.75]);
    let perm: Vec<usize> = (0..n).map(|i| (i * 7 + 3) % n).collect();
    let cfg = ProcrustesConfig { centered: true, proper_rotation: true, scale: ScaleMode::LeastSquares, ..Default::default() };
    let f1 = fit(&x, &y, n, d, d, &cfg).unwrap();
    let f2 = fit(&permute(&x, d, &perm), &permute(&y, d, &perm), n, d, d, &cfg).unwrap();
    let (ProcrustesRepr::Dense(r1), ProcrustesRepr::Dense(r2)) = (&f1.repr, &f2.repr) else { panic!("dense") };
    assert!(frob_diff(r1, r2) < 1e-11, "dense R diff={}", frob_diff(r1, r2));
    assert!((f1.scale - f2.scale).abs() < 1e-11);
    assert!(frob_diff(f1.mu_x.as_ref().unwrap(), f2.mu_x.as_ref().unwrap()) < 1e-11);

    // Factored (compare full operator R_sub = U V^T)
    let (nf, di, do_) = (6, 10, 12);
    let xf = sample_mat(nf, di, 242);
    let rf = random_orthogonal(do_, di, 243).unwrap();
    let yf = apply_lin(&xf, &rf, nf, di, do_, 2.0, &[0.5; 12]);
    let perm_f = [4, 1, 5, 0, 3, 2];
    let cfg_f = ProcrustesConfig { centered: true, scale: ScaleMode::NormRatio, ..Default::default() };
    let ff1 = fit(&xf, &yf, nf, di, do_, &cfg_f).unwrap();
    let ff2 = fit(&permute(&xf, di, &perm_f), &permute(&yf, do_, &perm_f), nf, di, do_, &cfg_f).unwrap();
    let (ProcrustesRepr::Factored { u: u1, v: v1 }, ProcrustesRepr::Factored { u: u2, v: v2 }) = (&ff1.repr, &ff2.repr) else { panic!("factored") };
    let op1 = matmul_bt(u1, v1, do_, ff1.rank, di);
    let op2 = matmul_bt(u2, v2, do_, ff2.rank, di);
    assert!(frob_diff(&op1, &op2) < 1e-11, "factored U V^T diff={}", frob_diff(&op1, &op2));
    assert!((ff1.scale - ff2.scale).abs() < 1e-11);
}
