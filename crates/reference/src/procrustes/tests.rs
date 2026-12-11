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
    let svd = jacobi_svd(&diag, d, d, &ProcrustesConfig::default(), true, None);
    assert!(svd.converged && ortho_err_cols(&svd.u, d, d) < 1e-12 && ortho_err_cols(&svd.v, d, d) < 1e-12);
    for (g, w) in svd.sigmas.iter().zip([5.0, 5.0, 2.0, 2.0, 0.0, 0.0]) {
        assert!((g - w).abs() < 1e-12);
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
    // alpha=1, beta=1e300, gamma=1e140 -> zeta=5e159 > 1e150 triggers overflow guard
    let w = [1.0, 1e140, 0.0, 1e150];
    let svd = jacobi_svd(&w, 2, 2, &ProcrustesConfig::default(), true, None);
    assert!(svd.converged && svd.u.iter().all(|v| v.is_finite()) && svd.v.iter().all(|v| v.is_finite()));
    assert!(ortho_err_cols(&svd.u, 2, 2) < 1e-12 && ortho_err_cols(&svd.v, 2, 2) < 1e-12);
    let mut us = svd.u.clone();
    for i in 0..2 {
        for j in 0..2 {
            us[i * 2 + j] *= svd.sigmas[j];
        }
    }
    assert!(rel_err(&matmul_bt(&us, &svd.v, 2, 2, 2), &w) < 1e-12);
}

#[test]
fn rejects_invalid_inputs_and_non_finite() {
    let c = ProcrustesConfig::default();
    assert!(fit(&[], &[], 0, 2, 2, &c).is_err());
    assert!(fit(&[1.0], &[1.0], 1, 0, 1, &c).is_err());
    assert!(fit(&[1.0, 2.0], &[1.0], 1, 2, 2, &c).is_err());
    assert!(fit(&[f64::NAN, 1.0], &[1.0, 2.0], 1, 2, 2, &c).is_err());
    assert!(fit(&[1.0, 2.0], &[f64::INFINITY, 2.0], 1, 2, 2, &c).is_err());
    assert!(fit(&[1.0, 2.0], &[1.0, 2.0], 1, 2, 2, &ProcrustesConfig { tol: 0.0, ..c.clone() }).is_err());
    assert!(fit(&[1.0, 2.0], &[1.0, 2.0], 1, 2, 2, &ProcrustesConfig { tol: -1.0, ..c.clone() }).is_err());
    assert!(fit(&[1.0, 2.0], &[1.0, 2.0], 1, 2, 2, &ProcrustesConfig { rank_tol: 0.0, ..c.clone() }).is_err());
    assert!(fit(&[1.0, 2.0], &[1.0, 2.0], 1, 2, 2, &ProcrustesConfig { rank_tol: f64::NAN, ..c.clone() }).is_err());
    assert!(fit(&[1.0, 2.0], &[1.0, 2.0], 1, 2, 2, &ProcrustesConfig { max_sweeps: 0, ..c.clone() }).is_err());
    assert!(fit(&[1.0, 2.0], &[1.0, 2.0], 1, 2, 2, &ProcrustesConfig { rank: Some(0), ..c.clone() }).is_err());
    assert!(fit(&[1.0, 2.0], &[1.0, 2.0], 1, 2, 2, &ProcrustesConfig { rank: Some(3), ..c.clone() }).is_err());
    let sc = ProcrustesConfig { scale: ScaleMode::NormRatio, ..c };
    assert!(fit(&[1.0, 2.0], &[1.0, 2.0], 1, 2, 2, &sc).is_err());
    assert!(fit(&[0.0; 4], &[1.0; 4], 2, 2, 2, &sc).is_err());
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
    let cap = fit(&x, &y, n, d, d, &ProcrustesConfig { max_sweeps: 1, ..Default::default() }).unwrap();
    assert_eq!(cap.sweeps, 1);
    assert!(!cap.converged);
}
