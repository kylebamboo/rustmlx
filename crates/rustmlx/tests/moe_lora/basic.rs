use super::*;

#[test]
fn zero_b_adapters_leave_moe_logits_unchanged() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    for dt in [Dtype::BF16, Dtype::F32] {
        let dir = model_dir(dt);
        let mut per_dev = vec![];
        for dev in [Device::Gpu, Device::Cpu] {
            let mut m = LlamaModel::load(&dir, dev).unwrap();
            let base = logits(&m);
            m.adapter = Some(LoraAdapter::new(&m, LoraConfig::default()).unwrap());
            assert_eq!(logits(&m), base, "{dt:?} {dev:?}: B = 0 adapters changed the MoE model's logits");
            per_dev.push(base);
        }
        assert_eq!(per_dev[0], per_dev[1], "{dt:?}: GPU != CPU");
    }
}

#[test]
fn zero_b_gradients_and_frozen_experts() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let mask = lora::completion_mask(4, SEQ.len());
    let mut m = LlamaModel::load(model_dir(Dtype::F32), Device::Gpu).unwrap();
    m.adapter = Some(LoraAdapter::new(&m, LoraConfig::default()).unwrap());
    let params = m.adapter.as_ref().unwrap().params();
    let (_, g) = value_and_grad(|_| lora::loss(&m, &SEQ, &mask), &params).unwrap();
    // params are ordered layer, module, then A before B
    let ga: Vec<Array> = g.iter().step_by(2).cloned().collect();
    let gb: Vec<Array> = g.iter().skip(1).step_by(2).cloned().collect();
    for a in &ga {
        assert!(bits(a).iter().all(|&b| b == 0), "dA is not exactly +0 at B = 0");
    }
    let nb = optim::grad_norm(&gb).unwrap().to_vec().unwrap()[0];
    assert!(nb.is_finite() && nb > 0.0, "dB norm {nb} through the MoE layers");
    // the frozen arrays (router, packed experts, shared expert, attention base) are untouched
    let frozen: Vec<Vec<u32>> = lora::base_arrays(&m).iter().map(bits).collect();
    let mut tr = LoraTrainer::new(&m, 1e-2, 0.0).unwrap();
    tr.step(&mut m, &SEQ, &mask).unwrap();
    assert_eq!(lora::base_arrays(&m).iter().map(bits).collect::<Vec<_>>(), frozen, "training changed a frozen array");
    let params = m.adapter.as_ref().unwrap().params();
    let g = value_and_grad(|_| lora::loss(&m, &SEQ, &mask), &params).unwrap().1;
    let ga: Vec<Array> = g.iter().step_by(2).cloned().collect();
    assert!(optim::grad_norm(&ga).unwrap().to_vec().unwrap()[0] > 0.0, "dA still 0 after a step");
}

/// (losses, grad norms, adapter bits) of `steps` LoRA steps.
fn fine_tune(dev: Device, steps: usize) -> (Vec<u32>, Vec<u32>, Vec<Vec<u32>>) {
    let mask = lora::completion_mask(4, SEQ.len());
    let mut m = LlamaModel::load(model_dir(Dtype::F32), dev).unwrap();
    m.adapter = Some(LoraAdapter::new(&m, LoraConfig { seed: 7, ..LoraConfig::default() }).unwrap());
    let mut tr = LoraTrainer::new(&m, 5e-3, 0.0).unwrap();
    let (mut losses, mut norms) = (vec![], vec![]);
    for _ in 0..steps {
        let s = tr.step(&mut m, &SEQ, &mask).unwrap();
        losses.push(s.loss.to_bits());
        norms.push(s.grad_norm.to_bits());
    }
    (losses, norms, m.adapter.as_ref().unwrap().params().iter().map(bits).collect())
}

#[test]
fn moe_lora_fine_tuning_is_bit_identical() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let steps = 10;
    let gpu = fine_tune(Device::Gpu, steps);
    assert_eq!(fine_tune(Device::Cpu, steps), gpu, "GPU != CPU");
    assert_eq!(fine_tune(Device::Gpu, steps), gpu, "rerun differs");
    let (losses, norms) = (&gpu.0, &gpu.1);
    let f = |b: u32| f32::from_bits(b);
    assert!(f(losses[steps - 1]) < f(losses[0]), "loss did not decrease: {} -> {}", f(losses[0]), f(losses[steps - 1]));
    let (n0, n9) = (f(norms[0]), f(norms[steps - 1]));
    assert!(n0.is_finite() && n0 > 0.0 && n9 < 100.0 * n0 && n9 > n0 / 100.0, "grad norm {n0} -> {n9}");
}

#[test]
fn gather_matmul_weight_grad_matches_oracle_and_fd() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let (t, s, e, n, k) = (5usize, 2usize, 6usize, 4usize, 7usize);
    let mut r = Rng::new(777);
    let xv: Vec<f32> = (0..t * s * k).map(|_| r.uniform(-1.0, 1.0)).collect();
    let wv: Vec<f32> = (0..e * n * k).map(|_| r.uniform(-1.0, 1.0)).collect();
    let gv: Vec<f32> = (0..t * s * n).map(|_| r.uniform(-1.0, 1.0)).collect();
    // Includes repeated experts (0, 2), an unused expert (4), and an out-of-range id (99)
    let idxv: [u32; 10] = [2, 0, 5, 2, 1, 99, 0, 3, 2, 5];

    for dt in [Dtype::F32, Dtype::BF16, Dtype::F16] {
        let mut per_dev = vec![];
        for dev in [Device::Gpu, Device::Cpu] {
            let x = Array::from_slice(&xv, &[t, s, k], dev).unwrap().astype(dt);
            let w = Array::from_slice(&wv, &[e, n, k], dev).unwrap().astype(dt);
            let g = Array::from_slice(&gv, &[t, s, n], dev).unwrap().astype(dt);
            let idx = Array::from_indices(&idxv, &[t, s], dev).unwrap();
            let (ys, gs) = vjp(|p| Ok(vec![p[0].try_gather_matmul(&idx, &p[1])?]), &[x.clone(), w.clone()], std::slice::from_ref(&g)).unwrap();
            assert_eq!(ys[0].shape(), &[t, s, n]);
            assert_eq!(gs[0].shape(), &[t, s, k]);
            assert_eq!(gs[1].shape(), &[e, n, k]);
            // Unused expert 4 gets exact +0 bits
            let dw_bits = bits(&gs[1]);
            assert!(dw_bits[4 * n * k..5 * n * k].iter().all(|&b| b == 0), "{dt:?} {dev:?}: unused expert non-zero");

            // Host oracle: ascending row-major (t, slot) accumulation in f32, rounded once to dt
            let xf: Vec<f32> = x.astype(Dtype::F32).to_vec().unwrap();
            let gf: Vec<f32> = g.astype(Dtype::F32).to_vec().unwrap();
            let mut want = vec![0.0f32; e * n * k];
            for (row, &ex_u) in idxv.iter().enumerate() {
                let ex = ex_u as usize;
                if ex >= e {
                    continue;
                }
                for ni in 0..n {
                    for ki in 0..k {
                        let prod = dt.load(dt.store(reference::ops::mul(gf[row * n + ni], xf[row * k + ki])));
                        let off = (ex * n + ni) * k + ki;
                        want[off] = reference::ops::add(want[off], prod);
                    }
                }
            }
            let want_bits: Vec<u32> = want.iter().map(|&v| dt.store(v)).collect();
            assert_eq!(dw_bits, want_bits, "{dt:?} {dev:?}: dW != host oracle");
            per_dev.push((bits(&gs[0]), dw_bits));
        }
        assert_eq!(per_dev[0], per_dev[1], "{dt:?}: GatherMatmul VJP GPU != CPU");
    }

    // Order mutation: permuting accumulation order for expert 2 (`(1e8 + 1.0) - 1e8 == 0.0` vs
    // `(1e8 - 1e8) + 1.0 == 1.0` in f32) changes bits -> order sensitivity proved!
    let mut big_g = vec![0.0f32; 3 * n];
    let big_x = vec![1.0f32; 3 * k];
    big_g[0] = 1e8;
    big_g[n] = 1.0;
    big_g[2 * n] = -1e8;
    let gx_a = Array::from_slice(&big_g, &[3, 1, n], Device::Gpu).unwrap();
    let xx_a = Array::from_slice(&big_x, &[3, 1, k], Device::Gpu).unwrap();
    let wa = Array::from_slice(&vec![0.0f32; e * n * k], &[e, n, k], Device::Gpu).unwrap();
    let ia = Array::from_indices(&[2u32, 2, 2], &[3, 1], Device::Gpu).unwrap();
    let (_, gs_fwd) = vjp(|p| Ok(vec![p[0].try_gather_matmul(&ia, &p[1])?]), &[xx_a, wa.clone()], &[gx_a]).unwrap();
    let mut perm_g = vec![0.0f32; 3 * n];
    perm_g[0] = 1e8;
    perm_g[n] = -1e8;
    perm_g[2 * n] = 1.0;
    let gx_r = Array::from_slice(&perm_g, &[3, 1, n], Device::Gpu).unwrap();
    let xx_r = Array::from_slice(&big_x, &[3, 1, k], Device::Gpu).unwrap();
    let (_, gs_rev) = vjp(|p| Ok(vec![p[0].try_gather_matmul(&ia, &p[1])?]), &[xx_r, wa], &[gx_r]).unwrap();
    assert_eq!(bits(&gs_fwd[1])[2 * n * k], 0.0f32.to_bits());
    assert_eq!(bits(&gs_rev[1])[2 * n * k], 1.0f32.to_bits());
    assert_ne!(bits(&gs_fwd[1])[2 * n * k], bits(&gs_rev[1])[2 * n * k], "GatherMatmul dW order mutation was not detected");

    // T3 central finite differences on F32 for both x and w (all in-range indices)
    let idx_ok: [u32; 10] = [2, 0, 5, 2, 1, 3, 0, 3, 2, 5];
    let x = Array::from_slice(&xv, &[t, s, k], Device::Gpu).unwrap();
    let w = Array::from_slice(&wv, &[e, n, k], Device::Gpu).unwrap();
    let g = Array::from_slice(&gv, &[t, s, n], Device::Gpu).unwrap();
    let idx = Array::from_indices(&idx_ok, &[t, s], Device::Gpu).unwrap();
    let (_, gs) = value_and_grad(|p| (&p[0].try_gather_matmul(&idx, &p[1])? * &g).try_sum_axes(&[0, 1, 2], false), &[x.clone(), w.clone()]).unwrap();
    let dw = gs[1].to_vec().unwrap();
    let h = 1e-3f32;
    for &(ex, ni, ki) in &[(0, 1, 2), (2, 0, 5), (5, 3, 1)] {
        let off = (ex * n + ni) * k + ki;
        let eval_at = |delta: f32| -> f32 {
            let mut w2 = wv.clone();
            w2[off] += delta;
            let wa = Array::from_slice(&w2, &[e, n, k], Device::Gpu).unwrap();
            (&x.try_gather_matmul(&idx, &wa).unwrap() * &g).try_sum_axes(&[0, 1, 2], false).unwrap().to_vec().unwrap()[0]
        };
        let fd = (eval_at(h) - eval_at(-h)) / (2.0 * h);
        let an = dw[off];
        assert!((fd - an).abs() <= 5e-3 * an.abs().max(1.0), "dW[{ex},{ni},{ki}]: an {an} vs fd {fd}");
    }
}
