use super::*;

#[test]
fn primitives_gpu_eq_cpu_eq_reference() {
    let specials = [
        0.0f32,
        -0.0,
        1e-20,
        -1e-20,
        0.3125,
        -0.3125,
        0.624_999_9,
        0.625,
        -0.625,
        1.5,
        -3.25,
        18.0,
        -50.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    let mut xs = specials.to_vec();
    xs.extend(synth_vals(257, 11, 12.0));

    let gpu_x = Array::from_slice(&xs, &[xs.len()], Device::Gpu).unwrap();
    let cpu_x = Array::from_slice(&xs, &[xs.len()], Device::Cpu).unwrap();
    let got_gpu = tanh_f32(&gpu_x).unwrap().to_vec().unwrap();
    let got_cpu = tanh_f32(&cpu_x).unwrap().to_vec().unwrap();
    let want_ref: Vec<f32> = xs.iter().map(|&v| reference::inkling2::tanh_f32(v)).collect();
    assert_eq!(bits(&got_gpu), bits(&got_cpu), "tanh_f32 GPU != CPU");
    assert_eq!(bits(&got_gpu), bits(&want_ref), "tanh_f32 != reference");

    // softcap_f32 & situ_f32
    let gs = synth_vals(128, 22, 9.0);
    let us = synth_vals(128, 33, 40.0);
    let g_gpu = Array::from_slice(&gs, &[16, 8], Device::Gpu).unwrap();
    let u_gpu = Array::from_slice(&us, &[16, 8], Device::Gpu).unwrap();
    let g_cpu = Array::from_slice(&gs, &[16, 8], Device::Cpu).unwrap();
    let u_cpu = Array::from_slice(&us, &[16, 8], Device::Cpu).unwrap();
    let situ_g = situ_f32(&g_gpu, &u_gpu, 4.0, 25.0).unwrap().to_vec().unwrap();
    let situ_c = situ_f32(&g_cpu, &u_cpu, 4.0, 25.0).unwrap().to_vec().unwrap();
    let situ_r: Vec<f32> = gs
        .iter()
        .zip(&us)
        .map(|(&g, &u)| reference::inkling2::situ_f32(g, u, 4.0, 25.0))
        .collect();
    assert_eq!(bits(&situ_g), bits(&situ_c), "situ_f32 GPU != CPU");
    assert_eq!(bits(&situ_g), bits(&situ_r), "situ_f32 != reference");

    let sc_g = softcap_f32(&g_gpu, 30.0).unwrap().to_vec().unwrap();
    let sc_r: Vec<f32> = gs.iter().map(|&g| reference::inkling2::softcap_f32(g, 30.0)).collect();
    assert_eq!(bits(&sc_g), bits(&sc_r), "softcap_f32 != reference");

    // l2_clip_f32 (with and without per-channel scale)
    let raw = synth_vals(2 * 3 * 4 * 16, 44, 8.0);
    let scl = synth_vals(4 * 16, 55, 2.5);
    let x_g = Array::from_slice(&raw, &[2, 3, 4, 16], Device::Gpu).unwrap();
    let s_g = Array::from_slice(&scl, &[4, 16], Device::Gpu).unwrap();
    let x_c = Array::from_slice(&raw, &[2, 3, 4, 16], Device::Cpu).unwrap();
    let s_c = Array::from_slice(&scl, &[4, 16], Device::Cpu).unwrap();
    let cl_g = l2_clip_f32(&x_g, Some(&s_g), 5.5).unwrap().to_vec().unwrap();
    let cl_c = l2_clip_f32(&x_c, Some(&s_c), 5.5).unwrap().to_vec().unwrap();
    let mut cl_r = Vec::with_capacity(raw.len());
    for (idx, row) in raw.as_chunks::<16>().0.iter().enumerate() {
        let h = idx % 4;
        cl_r.extend(reference::inkling2::l2_clip_row(row, Some(&scl[h * 16..(h + 1) * 16]), 5.5));
    }
    assert_eq!(bits(&cl_g), bits(&cl_c), "l2_clip GPU != CPU");
    assert_eq!(bits(&cl_g), bits(&cl_r), "l2_clip != reference");

    // depth_mix across 3 saved blocks + cur with Q = 3 queries
    let d = 32;
    let b0 = synth_vals(d, 61, 1.2);
    let b1 = synth_vals(d, 62, 1.2);
    let b2 = synth_vals(d, 63, 1.2);
    let cur = synth_vals(d, 64, 1.2);
    let q = synth_vals(3 * d, 65, 0.8);
    for (dt, r_dt) in [(Dtype::F32, reference::dtype::Dtype::F32), (Dtype::BF16, reference::dtype::Dtype::BF16)] {
        let mk = |dev: Device| -> Vec<f32> {
            let blks: Vec<Array> = [&b0, &b1, &b2]
                .iter()
                .map(|v| Array::from_slice(v, &[1, 1, d], dev).unwrap().try_astype(dt).unwrap())
                .collect();
            let c_a = Array::from_slice(&cur, &[1, 1, d], dev).unwrap().try_astype(dt).unwrap();
            let q_a = Array::from_slice(&q, &[3, d], dev).unwrap();
            let u_a = Array::from_slice(&vec![1.0f32; d], &[d], dev).unwrap();
            depth_mix(&blks, &c_a, &q_a, &u_a, MatmulImpl::Exact)
                .unwrap()
                .try_astype(Dtype::F32)
                .unwrap()
                .to_vec()
                .unwrap()
        };
        let mg = mk(Device::Gpu);
        let mc = mk(Device::Cpu);
        let round_vec = |v: &[f32]| -> Vec<f32> { v.iter().map(|&x| r_dt.load(r_dt.store(x))).collect() };
        let (rb0, rb1, rb2, rcur) = (round_vec(&b0), round_vec(&b1), round_vec(&b2), round_vec(&cur));
        let mr = reference::inkling2::depth_mix_token(&[&rb0, &rb1, &rb2], &rcur, &q, 3, r_dt);
        assert_eq!(bits(&mg), bits(&mc), "depth_mix {dt:?} GPU != CPU");
        assert_eq!(bits(&mg), bits(&mr), "depth_mix {dt:?} != reference");
    }

    // shortconv (static & dynamic)
    let (k_conv, c, h_kv, t) = (4, 16, 2, 5);
    let past = synth_vals((k_conv - 1) * c, 71, 0.7);
    let cur_s = synth_vals(t * c, 72, 1.1);
    let w_s = synth_vals(c * k_conv, 73, 0.5);
    let dyn_s = synth_vals(t * h_kv * k_conv, 74, 0.4);
    for with_dyn in [false, true] {
        let run_dev = |dev: Device| -> (Vec<f32>, Vec<f32>) {
            let p_a = Array::from_slice(&past, &[1, k_conv - 1, c], dev).unwrap();
            let c_a = Array::from_slice(&cur_s, &[1, t, c], dev).unwrap();
            let sw = ShortConvWeight::from_weight(&Array::from_slice(&w_s, &[c, k_conv], dev).unwrap()).unwrap();
            let d_a = with_dyn.then(|| Array::from_slice(&dyn_s, &[1, t, h_kv, k_conv], dev).unwrap());
            let (y, np) = shortconv(&p_a, &c_a, &sw, d_a.as_ref()).unwrap();
            (y.to_vec().unwrap(), np.to_vec().unwrap())
        };
        let (yg, pg) = run_dev(Device::Gpu);
        let (yc, pc) = run_dev(Device::Cpu);
        let (yr, pr) = reference::inkling2::shortconv_seq(
            &past,
            &cur_s,
            &w_s,
            with_dyn.then_some((&dyn_s[..], h_kv)),
            k_conv,
            c,
            reference::dtype::Dtype::F32,
        );
        assert_eq!(bits(&yg), bits(&yc), "shortconv dyn={with_dyn} GPU != CPU");
        assert_eq!(bits(&pg), bits(&pc), "shortconv past dyn={with_dyn} GPU != CPU");
        assert_eq!(bits(&yg), bits(&yr), "shortconv dyn={with_dyn} != reference");
        assert_eq!(bits(&pg), bits(&pr), "shortconv past dyn={with_dyn} != reference");
    }

    // loop_control
    let rank = 4;
    let lc_cur = synth_vals(2 * d, 81, 1.3);
    let lc_msg = synth_vals(2 * d, 82, 1.1);
    let w_dn = synth_vals(rank * 2 * d, 83, 0.3);
    let w_gn = synth_vals(d * rank, 84, 0.4);
    let w_fg = synth_vals(d * rank, 85, 0.4);
    let run_ctrl = |dev: Device| -> Vec<f32> {
        let ca = Array::from_slice(&lc_cur, &[1, 2, d], dev).unwrap();
        let ma = Array::from_slice(&lc_msg, &[1, 2, d], dev).unwrap();
        let ud = Array::from_slice(&vec![1.0f32; d], &[d], dev).unwrap();
        let ctrl = Inkling2Controller {
            down: Linear::Dense { w: Array::from_slice(&w_dn, &[rank, 2 * d], dev).unwrap(), bias: None },
            gain_forget: Projections::new(vec![
                Linear::Dense { w: Array::from_slice(&w_gn, &[d, rank], dev).unwrap(), bias: None },
                Linear::Dense { w: Array::from_slice(&w_fg, &[d, rank], dev).unwrap(), bias: None },
            ])
            .unwrap(),
        };
        loop_control(&ca, &ma, &ctrl, &ud, MatmulImpl::Exact).unwrap().to_vec().unwrap()
    };
    let lc_gpu = run_ctrl(Device::Gpu);
    assert_eq!(bits(&lc_gpu), bits(&run_ctrl(Device::Cpu)), "loop_control GPU != CPU");

    // Compare loop_control 0-ULP against reference::inkling2::loop_control_combine, and pin tau_pos:
    let unit_ones = vec![1.0f32; d];
    let dot_row = |a: &[f32], b: &[f32]| -> f32 {
        let mut acc = 0.0f32;
        for (&x, &y) in a.iter().zip(b) {
            acc = reference::ops::fma(x, y, acc);
        }
        acc
    };
    let mut lc_ref = Vec::with_capacity(2 * d);
    for row in 0..2 {
        let c_r = &lc_cur[row * d..(row + 1) * d];
        let m_r = &lc_msg[row * d..(row + 1) * d];
        let mut gate_in = reference::norm::rms_norm_row(c_r, &unit_ones, 1e-6);
        gate_in.extend(reference::norm::rms_norm_row(m_r, &unit_ones, 1e-6));
        let h_r: Vec<f32> = (0..rank).map(|o| dot_row(&gate_in, &w_dn[o * 2 * d..(o + 1) * 2 * d])).collect();
        let gp: Vec<f32> = (0..d).map(|o| dot_row(&h_r, &w_gn[o * rank..(o + 1) * rank])).collect();
        let fp: Vec<f32> = (0..d).map(|o| dot_row(&h_r, &w_fg[o * rank..(o + 1) * rank])).collect();
        lc_ref.extend(reference::inkling2::loop_control_combine(c_r, m_r, &gp, &fp, reference::dtype::Dtype::F32));
    }
    assert_eq!(bits(&lc_gpu), bits(&lc_ref), "loop_control != reference::inkling2::loop_control_combine");

    // Pinned tau_pos(pos, floor, alpha) = 1 + alpha * ln(max(1, (pos + 1) / floor))
    assert_eq!(reference::inkling2::tau_pos(0, 8, 0.25).to_bits(), 1.0f32.to_bits());
    assert_eq!(reference::inkling2::tau_pos(7, 8, 0.25).to_bits(), 1.0f32.to_bits());
    let want_tau15 = reference::ops::add(reference::ops::mul(reference::math::log_f32(2.0), 0.25), 1.0);
    assert_eq!(reference::inkling2::tau_pos(15, 8, 0.25).to_bits(), want_tau15.to_bits());
}
