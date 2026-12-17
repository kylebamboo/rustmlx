use super::*;

#[test]
fn diff_in_means_and_biproject_geometry() {
    let harmless = [1.5, -0.5, 0.0, 2.5, 0.5, 0.0];
    let harmful = [2.5, 3.5, 0.0, 3.5, 4.5, 0.0];

    let raw_fit = extract_direction(
        &harmful,
        &harmless,
        2,
        2,
        3,
        &DirectionConfig { method: DirectionMethod::DiffInMeans, biproject: false, ..Default::default() },
    )
    .unwrap();
    assert!((norm_f64(&raw_fit.dir) - 1.0).abs() < 1e-15);
    assert!((raw_fit.raw_norm - sqrt_f64(17.0)).abs() < 1e-14);
    assert!((raw_fit.harmless_cosine - 1.0 / sqrt_f64(17.0)).abs() < 1e-14);

    let bip_fit = extract_direction(
        &harmful,
        &harmless,
        2,
        2,
        3,
        &DirectionConfig { method: DirectionMethod::DiffInMeans, biproject: true, ..Default::default() },
    )
    .unwrap();
    assert!((bip_fit.dir[0]).abs() < 1e-15);
    assert!((bip_fit.dir[1] - 1.0).abs() < 1e-15);
    assert!((bip_fit.dir[2]).abs() < 1e-15);
    assert!((bip_fit.cohens_d - 8.0).abs() < 1e-14);
    assert!(bip_fit.dir != raw_fit.dir);
}

#[test]
fn extreme_magnitudes_no_overflow_or_underflow() {
    for scale in [1e-120_f64, 1e100_f64] {
        let harmless = [scale, 0.0, 0.0, scale, 0.0, 0.0];
        let harmful = [scale, 2.0 * scale, 0.0, scale, 2.0 * scale, 0.0];
        let fit = extract_direction(&harmful, &harmless, 2, 2, 3, &DirectionConfig::default()).unwrap();
        assert!((norm_f64(&fit.dir) - 1.0).abs() < 1e-14);
        assert!((fit.dir[1] - 1.0).abs() < 1e-14);
    }
}

#[test]
fn rejects_invalid_inputs() {
    let cfg = DirectionConfig::default();
    assert!(extract_direction(&[], &[1.0], 0, 1, 1, &cfg).is_err());
    assert!(extract_direction(&[1.0], &[1.0], 1, 1, 1, &cfg).is_err());
    assert!(extract_direction(&[f64::NAN], &[1.0], 1, 1, 1, &cfg).is_err());
    assert!(extract_direction(&[1.0, 2.0], &[1.0], 1, 1, 1, &cfg).is_err());
    assert!(extract_direction(&[2.0, 0.0], &[1.0, 0.0], 1, 1, 2, &cfg).is_err());
    assert!(extract_direction(&[2.0, 1.0], &[1.0, 0.0], 1, 1, 2, &DirectionConfig { trim_frac: 0.5, ..Default::default() }).is_err());
    assert!(extract_direction(&[2.0, 1.0], &[1.0, 0.0], 1, 1, 2, &DirectionConfig { rank: 0, ..Default::default() }).is_err());
}

#[test]
fn t0_determinism_and_hex_golden() {
    let harmless = [1.25, -0.75, 0.5, 0.25, 0.75, -0.25, 1.0, -0.5];
    let harmful = [2.0, 1.5, -0.25, 1.75, 1.5, 2.25, 0.25, 1.25];
    let cfg = DirectionConfig { method: DirectionMethod::DiffInMeans, biproject: true, ..Default::default() };
    let a = extract_direction(&harmful, &harmless, 2, 2, 4, &cfg).unwrap();
    let b = extract_direction(&harmful, &harmless, 2, 2, 4, &cfg).unwrap();
    let dir_bits: Vec<u64> = a.dir.iter().map(|x| x.to_bits()).collect();
    assert_eq!(dir_bits, b.dir.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
    assert_eq!(
        dir_bits,
        vec![0x3fde_b46b_69b8_a36f, 0x3fe6_4e6f_0d94_ccfa, 0xbfb6_5d57_f2e1_6340, 0x3fe0_d1ef_7a66_4f6f]
    );
    assert_eq!(a.raw_norm.to_bits(), 0x4008_8922_de32_4cbe);
    assert_eq!(a.harmless_cosine.to_bits(), 0xbfd2_9190_c889_b66c);
    assert_eq!(a.cohens_d.to_bits(), 0x4039_2647_89d0_9af4);

    let pca = extract_direction(
        &harmful,
        &harmless,
        2,
        2,
        4,
        &DirectionConfig { method: DirectionMethod::PcaSvd, biproject: true, ..Default::default() },
    )
    .unwrap();
    let whiten = extract_direction(
        &harmful,
        &harmless,
        2,
        2,
        4,
        &DirectionConfig { method: DirectionMethod::WhitenedSvd, biproject: true, ridge: 0.01, ..Default::default() },
    )
    .unwrap();
    let pca_bits: Vec<u64> = pca.dir.iter().map(|x| x.to_bits()).collect();
    let whiten_bits: Vec<u64> = whiten.dir.iter().map(|x| x.to_bits()).collect();
    assert_eq!(
        pca_bits,
        vec![0x3fde_ac03_b460_bb4d, 0x3fe6_594a_fe87_3bc0, 0xbfb6_0237_697c_ee94, 0x3fe0_c939_4848_4b46]
    );
    assert_eq!(pca.cohens_d.to_bits(), 0x4039_58e0_f688_ac62);
    assert_eq!(
        whiten_bits,
        vec![0x3fdb_63c6_6e19_8073, 0x3fea_1ae6_ef81_748f, 0x3fa3_5652_16c3_4edd, 0x3fd8_c7b9_85d2_da43]
    );
    assert_eq!(whiten.cohens_d.to_bits(), 0x4041_1db1_19b0_63b9);
    let bad_ridge = DirectionConfig { method: DirectionMethod::DiffInMeans, biproject: true, ridge: 0.0, ..Default::default() };
    assert!(extract_direction(&harmful, &harmless, 2, 2, 4, &bad_ridge).is_err());
}

#[test]
fn trimmed_diff_in_means_drops_outliers_and_subspace_svd_is_orthonormal() {
    let harmful = [
        0.0, 5.0, 0.0, 0.0,
        0.0, 5.5, 0.0, 0.0,
        0.0, 4.5, 0.0, 0.0,
        0.0, 5.0, 0.0, 0.0,
        -10.0, -5.0, 0.0, 0.0,
    ];
    let harmless = [
        0.0, 0.0, 0.0, 0.0,
        0.0, 0.2, 0.0, 0.0,
        0.0, -0.2, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0,
        0.0, 4.0, 0.0, 0.0,
    ];
    let trim_cfg = DirectionConfig {
        method: DirectionMethod::TrimmedDiffInMeans,
        biproject: false,
        trim_frac: 0.2,
        ..Default::default()
    };
    let t_fit = extract_direction(&harmful, &harmless, 5, 5, 4, &trim_cfg).unwrap();
    assert!(t_fit.dir[1] > 0.9999, "TrimmedDiffInMeans should recover +e1 cleanly, got {:?}", t_fit.dir);

    let hl2 = [2.0, 0.0, 0.0, 3.0, 2.0, 0.0, 0.0, -3.0];
    let hf2 = [2.5, 4.0, 0.5, 1.0, 2.5, 0.5, 3.0, -1.0, 2.5, 3.5, 2.5, 0.5];
    let sub_cfg = DirectionConfig {
        method: DirectionMethod::SubspaceSvd,
        biproject: true,
        harmless_biproject_rank: 2,
        rank: 2,
        ..Default::default()
    };
    let s_fit = extract_direction(&hf2, &hl2, 3, 2, 4, &sub_cfg).unwrap();
    assert_eq!(s_fit.rank, 2);
    assert!(basis_ortho_err_f64(&s_fit.basis, 4, 2) < 1e-13);
    for c in 0..2 {
        assert!(s_fit.basis[c].abs() < 1e-13, "col {c} not orthogonal to e0");
        assert!(s_fit.basis[3 * 2 + c].abs() < 1e-13, "col {c} not orthogonal to e3");
    }
    // T0 bit-identity and hardcoded IEEE-754 f64 hex goldens across repeated calls
    let s_fit2 = extract_direction(&hf2, &hl2, 3, 2, 4, &sub_cfg).unwrap();
    let t_bits: Vec<u64> = t_fit.dir.iter().map(|x| x.to_bits()).collect();
    let s_bits: Vec<u64> = s_fit.basis.iter().map(|x| x.to_bits()).collect();
    assert_eq!(s_bits, s_fit2.basis.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
    assert_eq!(t_bits, vec![0x0000_0000_0000_0000, 0x3ff0_0000_0000_0000, 0x0000_0000_0000_0000, 0x0000_0000_0000_0000]);
    assert_eq!(
        s_bits,
        vec![
            0x0000_0000_0000_0000, 0x0000_0000_0000_0000,
            0x3feb_9fe7_ce18_c44c, 0xbfe0_26da_9916_14cf,
            0x3fe0_26da_9916_14cf, 0x3feb_9fe7_ce18_c44d,
            0x0000_0000_0000_0000, 0x0000_0000_0000_0000,
        ]
    );
}

#[test]
fn pca_svd_small_n_and_direct_paths_recover_dominant_direction() {
    let harmless = [0.0; 10];
    let harmful = [0.0, 3.0, 0.1, 0.0, 0.0, 0.0, 5.0, -0.1, 0.0, 0.0];
    let cfg = DirectionConfig { method: DirectionMethod::PcaSvd, biproject: false, ..Default::default() };
    let fit = extract_direction(&harmful, &harmless, 2, 2, 5, &cfg).unwrap();
    assert!((norm_f64(&fit.dir) - 1.0).abs() < 1e-14);
    assert!(fit.dir[1] > 0.999, "PcaSvd should align with +e1, got {:?}", fit.dir);

    let hl3 = [0.0; 6];
    let hf3 = [0.0, 0.0, 2.0, 0.0, 0.0, 4.0, 0.1, 0.0, 3.0, -0.1, 0.0, 5.0];
    let fit3 = extract_direction(&hf3, &hl3, 4, 2, 3, &cfg).unwrap();
    assert!(fit3.dir[2] > 0.999, "direct PcaSvd should align with +e2, got {:?}", fit3.dir);
}

#[test]
fn whitened_svd_suppresses_harmless_variance_and_converges_at_large_ridge() {
    let harmless = [10.0, 0.0, 0.0, 0.0, -10.0, 0.0, 0.0, 0.0];
    let harmful = [1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0];
    let w_cfg = DirectionConfig { method: DirectionMethod::WhitenedSvd, biproject: false, ridge: 1e-4, ..Default::default() };
    let w_fit = extract_direction(&harmful, &harmless, 2, 2, 4, &w_cfg).unwrap();
    assert!(w_fit.dir[1] > 0.999, "WhitenedSvd must suppress high-variance e0, got {:?}", w_fit.dir);

    let big_cfg = DirectionConfig { method: DirectionMethod::WhitenedSvd, biproject: false, ridge: 1e12, ..Default::default() };
    let big_fit = extract_direction(&harmful, &harmless, 2, 2, 4, &big_cfg).unwrap();
    let dim_fit = extract_direction(
        &harmful,
        &harmless,
        2,
        2,
        4,
        &DirectionConfig { method: DirectionMethod::DiffInMeans, biproject: false, ..Default::default() },
    )
    .unwrap();
    for (a, b) in big_fit.dir.iter().zip(dim_fit.dir.iter()) {
        assert!((a - b).abs() < 1e-9, "large-ridge WhitenedSvd must approach DiffInMeans: {a} vs {b}");
    }
    let bad_cfg = DirectionConfig { method: DirectionMethod::WhitenedSvd, biproject: false, ridge: 0.0, ..Default::default() };
    assert!(extract_direction(&harmful, &harmless, 2, 2, 4, &bad_cfg).is_err());
}
