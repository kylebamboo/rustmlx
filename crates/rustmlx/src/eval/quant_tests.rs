use super::quant::*;
use crate::array::Array;
use crate::Dtype;

/// Locks the static `RxMmSmall` vs `RxMmBig` crossover rule for transposed quantised matmul
/// (`docs/FP_CONTRACT_QMATMUL_T.md`).
#[test]
fn qmm_t_small_tile_rule_is_locked() {
    assert_eq!(QMM_T_SMALL_MAX_M, 192);
    for (m, want) in [(0, true), (1, true), (32, true), (192, true), (193, false), (256, false), (512, false)] {
        assert_eq!(is_qmm_t_small(m), want, "m={m}");
    }
}

/// Locks the static `GGUF_PREFILL_DEQUANT_MIN_M` / `GGUF_PREFILL_DEQUANT_CAP` crossover rule
/// and verifies 0-ULP `GPU == CPU` bit-identity across `M = 4096` (`gguf_qmatmul`) and
/// `M = 4112` (`gguf_dequantize_seg16_<fmt>_f32` + `seg_matmul_f32`).
#[test]
fn gguf_prefill_transient_dequant_rule_and_zero_ulp_parity() {
    use crate::gguf::GgmlType;
    use crate::{Device, GgufFormat, GgufWeight};
    assert_eq!(gguf_prefill_dequant_min_m(GgufFormat::Q8_0), 4096);
    assert_eq!(gguf_prefill_dequant_min_m(GgufFormat::Q4K), 1024);
    assert_eq!(gguf_prefill_dequant_min_m(GgufFormat::Q6K), 512);
    assert_eq!(GGUF_PREFILL_DEQUANT_CAP, 128 << 20);
    let (n, k) = (16usize, 256usize);
    let w_f32: Vec<f32> = (0..n * k).map(|i| ((i as f32) * 0.137).sin() * 1.25).collect();
    for (fmt, ty) in [
        (GgufFormat::Q8_0, GgmlType::Q8_0),
        (GgufFormat::Q4K, GgmlType::Q4_K),
        (GgufFormat::Q6K, GgmlType::Q6_K),
        (GgufFormat::Q2K, GgmlType::Q2_K),
        (GgufFormat::IQ4XS, GgmlType::IQ4_XS),
    ] {
        let min_m = gguf_prefill_dequant_min_m(fmt);
        let raw = crate::gguf_quantize::encode(ty, &w_f32, k, 1, None).unwrap();
        let wg = GgufWeight::from_blocks(&raw, fmt, &[n, k], Device::Gpu).unwrap();
        let wc = GgufWeight::from_blocks(&raw, fmt, &[n, k], Device::Cpu).unwrap();
        for m in [min_m, min_m + 16] {
            let x_vals: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.071).cos() * 0.9).collect();
            for shape in [vec![m, k], vec![2, m / 2, k]] {
                let xg = Array::from_slice(&x_vals, &shape, Device::Gpu).unwrap();
                let xc = Array::from_slice(&x_vals, &shape, Device::Cpu).unwrap();
                let yg = xg.try_gguf_matmul(&wg).unwrap();
                if let Some((p, ins)) = yg.pending() {
                    assert_eq!(gguf_prefill_dequant_bytes(p, &yg, &ins).is_some(), m > min_m);
                }
                let yc = xc.try_gguf_matmul(&wc).unwrap();
                assert_eq!(yg.to_bits().unwrap(), yc.to_bits().unwrap(), "0-ULP mismatch fmt={fmt:?} shape={shape:?}");
            }
        }
        let xb_vals: Vec<f32> = (0..2048 * 4 * k).map(|i| ((i as f32) * 0.053).sin() * 0.8).collect();
        let xg_b = Array::from_slice(&xb_vals, &[2048, 4, k], Device::Gpu).unwrap().try_slice(1, 0, 3).unwrap();
        let xc_b = Array::from_slice(&xb_vals, &[2048, 4, k], Device::Cpu).unwrap().try_slice(1, 0, 3).unwrap();
        let yg_b = xg_b.try_gguf_matmul(&wg).unwrap();
        if let Some((p, ins)) = yg_b.pending() {
            assert!(gguf_prefill_dequant_bytes(p, &yg_b, &ins).is_some());
        }
        let yc_b = xc_b.try_gguf_matmul(&wc).unwrap();
        assert_eq!(yg_b.to_bits().unwrap(), yc_b.to_bits().unwrap(), "0-ULP strided-batch dequant_scratch mismatch fmt={fmt:?}");
    }
}

/// Locks the M3 Ultra measured `QMV_MAX_ROWS` / `Mr1` / `Mr2` / `Mr4` / `TiledSmall` / `TiledBig`
/// forward quantised matmul dispatch rules and verifies 0-ULP `GPU == CPU` parity across every
/// schedule boundary.
#[test]
fn qmv_multi_row_schedule_rules_and_zero_ulp_parity() {
    use crate::gguf::GgmlType;
    use crate::{Device, GgufFormat, GgufWeight, quantize};
    assert_eq!(QMV_MAX_ROWS, 16);
    assert_eq!(QMV_N8_MAX_N, 1024);
    assert_eq!(QMV_MR2_MIN_COL_GROUPS_AT_M2, 160);
    assert_eq!(QMV_MR4_MIN_TGS, 576);
    assert_eq!(QMM_SMALL_MAX_M, 192);

    assert_eq!(gguf_qmm_schedule(1, 1, 260), QmmSchedule::Mr1N8);
    assert_eq!(gguf_qmm_schedule(1, 1, 1024), QmmSchedule::Mr1N8);
    assert_eq!(gguf_qmm_schedule(2, 2, 260), QmmSchedule::Mr1);
    assert_eq!(gguf_qmm_schedule(3, 3, 260), QmmSchedule::Mr2);
    assert_eq!(gguf_qmm_schedule(1, 1, 1025), QmmSchedule::Mr1);

    assert_eq!(gguf_qmm_schedule(1, 1, 2048), QmmSchedule::Mr1);
    assert_eq!(gguf_qmm_schedule(2, 2, 2048), QmmSchedule::Mr1);
    assert_eq!(gguf_qmm_schedule(3, 3, 2048), QmmSchedule::Mr2);
    assert_eq!(gguf_qmm_schedule(16, 16, 2048), QmmSchedule::Mr2);
    assert_eq!(gguf_qmm_schedule(17, 17, 2048), QmmSchedule::TiledSmall);
    assert_eq!(gguf_qmm_schedule(192, 192, 2048), QmmSchedule::TiledSmall);
    assert_eq!(gguf_qmm_schedule(193, 193, 2048), QmmSchedule::TiledBig);

    assert_eq!(gguf_qmm_schedule(1, 1, 6144), QmmSchedule::Mr1);
    assert_eq!(gguf_qmm_schedule(2, 2, 6144), QmmSchedule::Mr2);
    assert_eq!(gguf_qmm_schedule(4, 4, 6144), QmmSchedule::Mr2);
    assert_eq!(gguf_qmm_schedule(8, 8, 6144), QmmSchedule::Mr2);
    assert_eq!(gguf_qmm_schedule(9, 9, 6144), QmmSchedule::Mr4);
    assert_eq!(gguf_qmm_schedule(16, 16, 6144), QmmSchedule::Mr4);

    for n in [18432usize, 248320] {
        assert_eq!(gguf_qmm_schedule(1, 1, n), QmmSchedule::Mr1);
        assert_eq!(gguf_qmm_schedule(2, 2, n), QmmSchedule::Mr2);
        assert_eq!(gguf_qmm_schedule(3, 3, n), QmmSchedule::Mr4);
        assert_eq!(gguf_qmm_schedule(4, 4, n), QmmSchedule::Mr4);
        assert_eq!(gguf_qmm_schedule(16, 16, n), QmmSchedule::Mr4);
        assert_eq!(gguf_qmm_schedule(17, 17, n), QmmSchedule::TiledSmall);
    }

    assert_eq!(affine_qmm_schedule(2, 2, 2048), QmmSchedule::Mr1);
    assert_eq!(affine_qmm_schedule(2, 2, 6144), QmmSchedule::Mr2);
    assert_eq!(affine_qmm_schedule(4, 4, 151936), QmmSchedule::Mr2);
    assert_eq!(affine_qmm_schedule(16, 16, 6144), QmmSchedule::Mr2);
    assert_eq!(affine_qmm_schedule(17, 17, 6144), QmmSchedule::TiledSmall);

    let (n, k) = (4616usize, 288usize);
    let w_f32: Vec<f32> = (0..n * k).map(|i| ((i as f32) * 0.093).sin() * 0.75).collect();
    let raw = crate::gguf_quantize::encode(GgmlType::Q8_0, &w_f32, k, 1, None).unwrap();
    let wg = GgufWeight::from_blocks(&raw, GgufFormat::Q8_0, &[n, k], Device::Gpu).unwrap();
    let wc = GgufWeight::from_blocks(&raw, GgufFormat::Q8_0, &[n, k], Device::Cpu).unwrap();
    let x_all: Vec<f32> = (0..17 * k).map(|i| ((i as f32) * 0.057).cos() * 1.1).collect();
    let full_c = Array::from_slice(&x_all, &[17, k], Device::Cpu).unwrap().try_gguf_matmul(&wc).unwrap().to_bits().unwrap();
    for m in [1usize, 2, 13, 16, 17] {
        let yg = Array::from_slice(&x_all[..m * k], &[m, k], Device::Gpu).unwrap().try_gguf_matmul(&wg).unwrap().to_bits().unwrap();
        assert_eq!(&yg[..], &full_c[..m * n], "GGUF Q8_0 schedule parity failed at m={m}");
    }

    for (nn, kk) in [(260usize, 8192usize), (70, 288)] {
        let wn: Vec<f32> = (0..nn * kk).map(|i| ((i as f32) * 0.079).sin() * 0.85).collect();
        let rawn = crate::gguf_quantize::encode(GgmlType::Q8_0, &wn, kk, 1, None).unwrap();
        let wng = GgufWeight::from_blocks(&rawn, GgufFormat::Q8_0, &[nn, kk], Device::Gpu).unwrap();
        let wnc = GgufWeight::from_blocks(&rawn, GgufFormat::Q8_0, &[nn, kk], Device::Cpu).unwrap();
        let xn: Vec<f32> = (0..kk).map(|i| ((i as f32) * 0.051).cos() * 1.15).collect();
        for dt in [Dtype::F32, Dtype::BF16] {
            let xg = Array::from_slice(&xn, &[1, kk], Device::Gpu).unwrap().astype(dt);
            let xc = Array::from_slice(&xn, &[1, kk], Device::Cpu).unwrap().astype(dt);
            assert_eq!(
                xg.try_gguf_matmul(&wng).unwrap().to_bits().unwrap(),
                xc.try_gguf_matmul(&wnc).unwrap().to_bits().unwrap(),
                "Mr1N8 0-ULP parity failed at N={nn} K={kk} dt={dt:?}"
            );
        }
    }

    let (na, ka) = (5120usize, 320usize);
    let wa = Array::from_slice(&(0..na * ka).map(|i| ((i as f32) * 0.041).sin()).collect::<Vec<_>>(), &[na, ka], Device::Gpu)
        .unwrap()
        .astype(Dtype::BF16);
    let (wq, sc, bi) = quantize(&wa, 64, 4).unwrap();
    let (wqc, scc, bic) = (wq.on(Device::Cpu), sc.on(Device::Cpu), bi.on(Device::Cpu));
    let xa_vals: Vec<f32> = (0..17 * ka).map(|i| ((i as f32) * 0.063).cos()).collect();
    let xa_full_c = Array::from_slice(&xa_vals, &[17, ka], Device::Cpu)
        .unwrap()
        .astype(Dtype::BF16)
        .quantized_matmul(&wqc, &scc, &bic, 64, 4)
        .to_bits()
        .unwrap();
    for m in [1usize, 2, 3, 15, 16, 17] {
        let yg = Array::from_slice(&xa_vals[..m * ka], &[m, ka], Device::Gpu)
            .unwrap()
            .astype(Dtype::BF16)
            .quantized_matmul(&wq, &sc, &bi, 64, 4)
            .to_bits()
            .unwrap();
        assert_eq!(&yg[..], &xa_full_c[..m * na], "Affine BF16 schedule parity failed at m={m}");
    }
}
