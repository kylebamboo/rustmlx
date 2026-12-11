//! Mutation checks (every contract violation must be detected) and `#[ignore]` real-model test.

use super::{D, Family, GPU_LOCK, TOKENS, build_model, f64_to_arr, rand_f32, sample_map};
use rustmlx::nn::LlamaModel;
use rustmlx::steer::{
    PositionTarget, ProcrustesConfig, ProcrustesMap, ResidualSteer, ScaleMode, SteerOp, inject,
    random_orthogonal,
};
use rustmlx::tokenizer::Tokenizer;
use rustmlx::{Array, BinaryOp, Device, Dtype, Error, gguf};
use std::path::Path;

#[test]
fn mutation_checks_all_detected() {
    let _g = GPU_LOCK.read().unwrap();
    let dev = Device::Gpu;

    // 1. Transposing R AND swapping (U, V) on factored map
    let (n, d) = (16, 6);
    let x_vec = rand_f32(n * d, 1501, 1.5);
    let r_ref = random_orthogonal(d, d, 1502).unwrap();
    let r_arr_tmp = f64_to_arr(&r_ref, &[d, d], dev);
    let x_arr = Array::from_slice(&x_vec, &[n, d], dev).unwrap();
    let shift = Array::from_slice(&[3.0, -2.5, 2.0, -1.5, 3.5, -1.0], &[d], dev).unwrap();
    let y_arr = x_arr.try_matmul(&r_arr_tmp.try_transpose(&[1, 0]).unwrap()).unwrap().try_binary(&shift, BinaryOp::Add).unwrap();
    let (good_map, good_fit) = ProcrustesMap::fit_arrays(&x_arr, &y_arr, &ProcrustesConfig::default()).unwrap();
    assert!(good_fit.fit_rel_err < 1e-5);
    let y_true = y_arr.to_vec().unwrap();
    let l2 = |a: &[f32], b: &[f32]| -> f64 { a.iter().zip(b).map(|(&u, &v)| f64::from(u - v).powi(2)).sum::<f64>().sqrt() };
    assert!(l2(&good_map.apply(&x_arr).unwrap().to_vec().unwrap(), &y_true) < 1e-4);

    // Mutant 1a: transposing R
    let r_t = good_map.r().unwrap().try_transpose(&[1, 0]).unwrap().try_contiguous().unwrap();
    let mut_tr = ProcrustesMap::from_dense(r_t, good_map.mu_x().cloned(), good_map.mu_y().cloned(), good_map.scale()).unwrap();
    assert!(l2(&mut_tr.apply(&x_arr).unwrap().to_vec().unwrap(), &y_true) > 1.0, "transposing R must fail recovery");

    // Mutant 1b: swapping (U, V) on factored map
    let x_sub = x_arr.try_slice(0, 0, 5).unwrap();
    let y_sub = y_arr.try_slice(0, 0, 5).unwrap();
    let (fac_map, _) = ProcrustesMap::fit_arrays(&x_sub, &y_sub, &ProcrustesConfig::default()).unwrap();
    assert!(fac_map.is_factored());
    let y_sub_v = y_sub.to_vec().unwrap();
    assert!(l2(&fac_map.apply(&x_sub).unwrap().to_vec().unwrap(), &y_sub_v) < 1e-4);
    let swapped = ProcrustesMap::from_factored(
        fac_map.v().unwrap().clone(),
        fac_map.u().unwrap().clone(),
        fac_map.mu_x().cloned(),
        fac_map.mu_y().cloned(),
        fac_map.scale(),
    )
    .unwrap();
    assert!(l2(&swapped.apply(&x_sub).unwrap().to_vec().unwrap(), &y_sub_v) > 1.0, "swapping (U, V) must fail recovery");

    // Mutant 2: omitting det = +1 flip on reflected cloud
    let mut r_neg = r_ref.clone();
    for v in r_neg.iter_mut().take(d) { *v = -*v; }
    let y_neg = x_arr.try_matmul(&f64_to_arr(&r_neg, &[d, d], dev).try_transpose(&[1, 0]).unwrap()).unwrap();
    let (_, fit_so) = ProcrustesMap::fit_arrays(&x_arr, &y_neg, &ProcrustesConfig { centered: false, proper_rotation: true, ..Default::default() }).unwrap();
    let (_, fit_o) = ProcrustesMap::fit_arrays(&x_arr, &y_neg, &ProcrustesConfig { centered: false, proper_rotation: false, ..Default::default() }).unwrap();
    let (so_err, o_err) = if fit_so.fit_rel_err > 0.1 {
        (fit_so.fit_rel_err, fit_o.fit_rel_err)
    } else {
        let y_pos = x_arr.try_matmul(&f64_to_arr(&r_ref, &[d, d], dev).try_transpose(&[1, 0]).unwrap()).unwrap();
        let (_, fs) = ProcrustesMap::fit_arrays(&x_arr, &y_pos, &ProcrustesConfig { centered: false, proper_rotation: true, ..Default::default() }).unwrap();
        let (_, fo) = ProcrustesMap::fit_arrays(&x_arr, &y_pos, &ProcrustesConfig { centered: false, proper_rotation: false, ..Default::default() }).unwrap();
        (fs.fit_rel_err, fo.fit_rel_err)
    };
    assert!(so_err > 0.1 && o_err < 1e-5, "omitting det=+1 flip must be distinguishable (so={so_err}, o={o_err})");

    // Mutant 3: dropping centering
    let (unc_map, _) = ProcrustesMap::fit_arrays(&x_arr, &y_arr, &ProcrustesConfig { centered: false, ..Default::default() }).unwrap();
    assert!(l2(&unc_map.apply(&x_arr).unwrap().to_vec().unwrap(), &y_true) > 1.0, "dropping centering must fail recovery");

    // Mutant 4: off-by-one layer and off-by-one token position
    let mut m = build_model(Family::DenseBf16, dev);
    let tv = Array::from_slice(&rand_f32(D, 1510, 1.0), &[D], dev).unwrap().astype(Dtype::BF16);
    m.steer = Some(ResidualSteer::new(1, PositionTarget::Absolute(3), SteerOp::BlendTarget { target: tv.clone(), alpha: 0.5 }).unwrap());
    let ref_logits = m.forward(&TOKENS[..6], &mut m.new_cache(), false).unwrap().to_bits().unwrap();
    m.steer = Some(ResidualSteer::new(2, PositionTarget::Absolute(3), SteerOp::BlendTarget { target: tv.clone(), alpha: 0.5 }).unwrap());
    assert_ne!(m.forward(&TOKENS[..6], &mut m.new_cache(), false).unwrap().to_bits().unwrap(), ref_logits, "off-by-one layer");
    m.steer = Some(ResidualSteer::new(1, PositionTarget::Absolute(2), SteerOp::BlendTarget { target: tv.clone(), alpha: 0.5 }).unwrap());
    assert_ne!(m.forward(&TOKENS[..6], &mut m.new_cache(), false).unwrap().to_bits().unwrap(), ref_logits, "off-by-one position");

    // Mutant 5: mutating EACH intermediate f32 rounding point to bf16 before final astype
    let bf_round = |a: &Array| -> Array { a.try_astype(Dtype::BF16).unwrap().try_astype(Dtype::F32).unwrap() };
    let cfg_sc = ProcrustesConfig { centered: true, scale: ScaleMode::NormRatio, ..Default::default() };
    let x_bf = Array::from_slice(&rand_f32(8 * 10, 1520, 2.0), &[8, 10], dev).unwrap().astype(Dtype::BF16);
    let dm = sample_map(10, 10, 14, &cfg_sc, dev, 1521);
    let dm_ref = dm.apply(&x_bf).unwrap().to_bits().unwrap();
    let (x32, mx, my, r_t, s_arr) = (
        x_bf.try_astype(Dtype::F32).unwrap(),
        dm.mu_x().unwrap(),
        dm.mu_y().unwrap(),
        dm.r().unwrap().try_transpose(&[1, 0]).unwrap(),
        Array::scalar(dm.scale(), dev).unwrap(),
    );
    for round_stage in 0..3 {
        let mut h = x32.try_binary(mx, BinaryOp::Sub).unwrap();
        if round_stage == 0 { h = bf_round(&h); }
        h = h.try_matmul(&r_t).unwrap();
        if round_stage == 1 { h = bf_round(&h); }
        h = h.try_binary(&s_arr, BinaryOp::Mul).unwrap();
        if round_stage == 2 { h = bf_round(&h); }
        let out = h.try_binary(my, BinaryOp::Add).unwrap().try_astype(Dtype::BF16).unwrap().to_bits().unwrap();
        assert_ne!(out, dm_ref, "dense bf16 rounding mutant stage {round_stage}");
    }
    let fm = sample_map(10, 10, 5, &cfg_sc, dev, 1522);
    let fm_ref = fm.apply(&x_bf).unwrap().to_bits().unwrap();
    let z_mut = bf_round(&x32.try_binary(fm.mu_x().unwrap(), BinaryOp::Sub).unwrap().try_matmul(fm.v().unwrap()).unwrap());
    let fm_mut = z_mut
        .try_matmul(&fm.u().unwrap().try_transpose(&[1, 0]).unwrap()).unwrap()
        .try_binary(&Array::scalar(fm.scale(), dev).unwrap(), BinaryOp::Mul).unwrap()
        .try_binary(fm.mu_y().unwrap(), BinaryOp::Add).unwrap()
        .try_astype(Dtype::BF16).unwrap().to_bits().unwrap();
    assert_ne!(fm_mut, fm_ref, "factored mid-projection bf16 rounding mutant");

    let t_bf = Array::from_slice(&rand_f32(8 * 10, 1523, 2.0), &[8, 10], dev).unwrap().astype(Dtype::BF16);
    let inj_ref = inject(&x_bf, &t_bf, 0.37).unwrap().to_bits().unwrap();
    let (t32, a_arr) = (t_bf.try_astype(Dtype::F32).unwrap(), Array::scalar(0.37, dev).unwrap());
    for stage in 0..2 {
        let mut diff = t32.try_binary(&x32, BinaryOp::Sub).unwrap();
        if stage == 0 { diff = bf_round(&diff); }
        let mut delta = diff.try_binary(&a_arr, BinaryOp::Mul).unwrap();
        if stage == 1 { delta = bf_round(&delta); }
        let out = x32.try_binary(&delta, BinaryOp::Add).unwrap().try_astype(Dtype::BF16).unwrap().to_bits().unwrap();
        assert_ne!(out, inj_ref, "inject bf16 rounding mutant stage {stage}");
    }

    // Mutant 6: violating Jacobi sweep cap (max_sweeps: Some(1)) fails convergence & degrades fit
    let x12: Vec<f64> = rand_f32(20 * 12, 1530, 1.5).into_iter().map(f64::from).collect();
    let r12 = random_orthogonal(12, 12, 1531).unwrap();
    let mut y12 = vec![0.0f64; 20 * 12];
    for i in 0..20 {
        for o in 0..12 {
            y12[i * 12 + o] = (0..12).map(|j| x12[i * 12 + j] * r12[o * 12 + j]).sum();
        }
    }
    let fit_conv = reference::procrustes::fit(&x12, &y12, 20, 12, 12, &ProcrustesConfig::default()).unwrap();
    let fit_cap1 = reference::procrustes::fit(&x12, &y12, 20, 12, 12, &ProcrustesConfig { max_sweeps: Some(1), ..Default::default() }).unwrap();
    assert!(fit_conv.converged && fit_conv.fit_rel_err < 1e-12);
    assert!(!fit_cap1.converged && fit_cap1.sweeps == 1 && fit_cap1.fit_rel_err > 1e-4, "max_sweeps=1 must fail convergence");

    // Mutant 7: violating null threshold (high rank_tol drops genuine singular values and degrades fit)
    let x_sub64: Vec<f64> = x_sub.to_vec().unwrap().into_iter().map(f64::from).collect();
    let y_sub64: Vec<f64> = y_sub.to_vec().unwrap().into_iter().map(f64::from).collect();
    let fit_ok_rt = reference::procrustes::fit(&x_sub64, &y_sub64, 5, d, d, &ProcrustesConfig::default()).unwrap();
    let fit_hi_rt = reference::procrustes::fit(&x_sub64, &y_sub64, 5, d, d, &ProcrustesConfig { rank_tol: 0.5, ..Default::default() }).unwrap();
    assert!(fit_hi_rt.rank < fit_ok_rt.rank && fit_hi_rt.fit_rel_err > fit_ok_rt.fit_rel_err + 0.1, "bad rank_tol must drop rank & degrade error");

    // Mutant 8: b > 1 padded-row guard verification (unsteered matches single row; steered rejects)
    m.steer = None;
    let row0 = &TOKENS[..4];
    let padded_batch = [TOKENS[0], TOKENS[1], TOKENS[2], TOKENS[3], 0, 0, TOKENS[4], TOKENS[5], TOKENS[6], TOKENS[7], TOKENS[8], TOKENS[9]];
    let single = m.hidden_states(row0).unwrap();
    let batched = m.hidden_states_batch(&padded_batch, 2).unwrap().try_slice(0, 0, 1).unwrap().try_slice(1, 0, 4).unwrap().try_reshape(&[4, D]).unwrap();
    assert_eq!(single.to_bits().unwrap(), batched.to_bits().unwrap(), "unsteered right-padded row 0 matches single");
    m.steer = Some(ResidualSteer::new(1, PositionTarget::All, SteerOp::BlendTarget { target: tv, alpha: 0.5 }).unwrap());
    assert!(matches!(m.hidden_states_batch(&padded_batch, 2), Err(Error::Unsupported(_))), "steered b > 1 must be rejected");
}

// ---- Real-model #[ignore] test using actual Tokenizers + calib.txt / eval.tsv ----

const CALIB_TXT: &str = include_str!("../../examples/steer_data/calib.txt");
const EVAL_TSV: &str = include_str!("../../examples/steer_data/eval.tsv");

fn load_model_and_tok(path: &str, dev: Device) -> (Tokenizer, LlamaModel) {
    let p = Path::new(path);
    if path.ends_with(".gguf") {
        let g = gguf::Gguf::open(p, dev).unwrap();
        (Tokenizer::from_gguf(&g).unwrap(), g.load_model().unwrap())
    } else {
        (Tokenizer::from_file(p.join("tokenizer.json")).unwrap(), LlamaModel::load(p, dev).unwrap())
    }
}

fn log_probs_f64(lg: &[f32]) -> Vec<f64> {
    let mx = lg.iter().copied().fold(f64::NEG_INFINITY, |a, b| a.max(f64::from(b)));
    let lse = mx + lg.iter().map(|&x| (f64::from(x) - mx).exp()).sum::<f64>().ln();
    lg.iter().map(|&x| f64::from(x) - lse).collect()
}

#[test]
#[ignore = "requires local checkpoints in RUSTMLX_STEER_DONOR and RUSTMLX_STEER_RECIP"]
fn real_model_steering_gpu_equals_cpu_and_ordering() {
    let Ok(donor_path) = std::env::var("RUSTMLX_STEER_DONOR") else { return };
    let Ok(recip_path) = std::env::var("RUSTMLX_STEER_RECIP") else { return };

    let calib: Vec<&str> = CALIB_TXT.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')).collect();
    let eval: Vec<(&str, &str, &str)> = EVAL_TSV
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(|l| {
            let cols: Vec<&str> = l.split('\t').collect();
            (cols[0], cols[1], cols[2])
        })
        .collect();
    assert!(!calib.is_empty() && eval.len() >= 2);

    let tap_last = |m: &LlamaModel, tok: &Tokenizer, text: &str, layer: usize| -> Vec<f32> {
        let ids = tok.encode(text, false).unwrap();
        let t = ids.len();
        m.hidden_states_at(&ids, &[layer]).unwrap().swap_remove(0)
            .try_slice(0, t - 1, t).unwrap().try_reshape(&[m.config.hidden_size]).unwrap().to_vec().unwrap()
    };

    let pick_layer = |env_name: &str, n_layers: usize| -> usize {
        std::env::var(env_name)
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or_else(|| ((n_layers * 8) / 9).min(n_layers - 1))
    };

    // Collect donor activations first, then drop donor to keep memory bounded
    let (d_in, x_cal_vec, x_ev_vecs) = {
        let (dt, dm) = load_model_and_tok(&donor_path, Device::Gpu);
        let dl = pick_layer("RUSTMLX_STEER_DONOR_LAYER", dm.layers.len());
        let mut xc = Vec::with_capacity(calib.len() * dm.config.hidden_size);
        for &p in &calib { xc.extend_from_slice(&tap_last(&dm, &dt, p, dl)); }
        let xe: Vec<Vec<f32>> = eval.iter().map(|&(dp, _, _)| tap_last(&dm, &dt, dp, dl)).collect();
        (dm.config.hidden_size, xc, xe)
    };
    rustmlx::alloc::clear_cache();

    let (rt, mut recip_g) = load_model_and_tok(&recip_path, Device::Gpu);
    let rl = pick_layer("RUSTMLX_STEER_RECIP_LAYER", recip_g.layers.len());
    let d_out = recip_g.config.hidden_size;
    let mut y_cal_vec = Vec::with_capacity(calib.len() * d_out);
    for &p in &calib { y_cal_vec.extend_from_slice(&tap_last(&recip_g, &rt, p, rl)); }

    let cfg = ProcrustesConfig { centered: true, proper_rotation: true, scale: ScaleMode::NormRatio, ..Default::default() };
    let xa = Array::from_slice(&x_cal_vec, &[calib.len(), d_in], Device::Gpu).unwrap();
    let ya = Array::from_slice(&y_cal_vec, &[calib.len(), d_out], Device::Gpu).unwrap();
    let (map_g, fit) = ProcrustesMap::fit_arrays(&xa, &ya, &cfg).unwrap();
    let rand_g = map_g.random_matched(0).unwrap();

    let x_arrs: Vec<Array> = x_ev_vecs.iter().map(|v| Array::from_slice(v, &[d_in], Device::Gpu).unwrap()).collect();
    let matched: Vec<Array> = x_arrs.iter().map(|x| map_g.apply(x).unwrap()).collect();
    let random: Vec<Array> = x_arrs.iter().map(|x| rand_g.apply(x).unwrap()).collect();
    let eval_ids: Vec<Vec<u32>> = eval.iter().map(|&(_, rp, _)| rt.encode(rp, false).unwrap()).collect();
    let exp_ids: Vec<usize> = eval.iter().map(|&(_, _, ed)| rt.encode(ed, false).unwrap()[0] as usize).collect();

    // Evaluate median rank_d and mean p_donor for matched R vs cyclic mismatch (shift=1) vs R_rand
    let score = |m: &mut LlamaModel, tgts: &[Array], shift: usize| -> (f64, f64) {
        let n = eval.len();
        let (mut p_sum, mut ranks) = (0.0f64, Vec::with_capacity(n));
        for i in 0..n {
            let ids = &eval_ids[i];
            m.steer = Some(ResidualSteer::new(rl, PositionTarget::Absolute(ids.len() - 1), SteerOp::BlendTarget { target: tgts[(i + shift) % n].clone(), alpha: 0.75 }).unwrap());
            let lg = m.forward(ids, &mut m.new_cache(), true).unwrap().try_reshape(&[m.config.vocab_size]).unwrap().to_vec().unwrap();
            let lp = log_probs_f64(&lg);
            let eu = exp_ids[i];
            p_sum += lp[eu].exp();
            let ve = f64::from(lg[eu]);
            ranks.push(1 + lg.iter().filter(|&&x| f64::from(x) > ve).count());
        }
        m.steer = None;
        ranks.sort_unstable();
        let h = ranks.len() / 2;
        let med = if ranks.len() % 2 == 1 { ranks[h] as f64 } else { 0.5 * (ranks[h - 1] + ranks[h]) as f64 };
        (med, p_sum / n as f64)
    };
    let (med_fit, p_fit) = score(&mut recip_g, &matched, 0);
    let (med_mis, p_mis) = score(&mut recip_g, &matched, 1);
    let (med_rnd, p_rnd) = score(&mut recip_g, &random, 0);
    assert!(med_fit < med_mis && med_fit < med_rnd, "median rank_d: fit={med_fit} must beat mismatch={med_mis} and rand={med_rnd}");
    assert!(p_fit > p_mis && p_fit > p_rnd, "mean p_donor: fit={p_fit} must beat mismatch={p_mis} and rand={p_rnd}");

    // Two-point GPU == CPU bit-exact on steered residual and final logits
    let ids0 = &eval_ids[0];
    recip_g.steer = Some(ResidualSteer::new(rl, PositionTarget::Absolute(ids0.len() - 1), SteerOp::BlendTarget { target: matched[0].clone(), alpha: 0.5 }).unwrap());
    let (lg, rg) = recip_g.forward_tapped(ids0, &mut recip_g.new_cache(), true, rl).unwrap();
    let (rg_bits, lg_bits) = (rg.to_bits().unwrap(), lg.to_bits().unwrap());
    drop(recip_g);
    rustmlx::alloc::clear_cache();

    let (_, mut recip_c) = load_model_and_tok(&recip_path, Device::Cpu);
    let map_c = ProcrustesMap::from_fit(&fit, Device::Cpu).unwrap();
    let tgt_c = map_c.apply(&Array::from_slice(&x_ev_vecs[0], &[d_in], Device::Cpu).unwrap()).unwrap();
    recip_c.steer = Some(ResidualSteer::new(rl, PositionTarget::Absolute(ids0.len() - 1), SteerOp::BlendTarget { target: tgt_c, alpha: 0.5 }).unwrap());
    let (lc, rc) = recip_c.forward_tapped(ids0, &mut recip_c.new_cache(), true, rl).unwrap();
    assert_eq!(rg_bits, rc.to_bits().unwrap(), "real-model steered residual GPU == CPU");
    assert_eq!(lg_bits, lc.to_bits().unwrap(), "real-model steered logits GPU == CPU");
}
