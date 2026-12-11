use super::*;

// ---- deterministic fine-tuning ---------------------------------------------------------------

struct Run {
    losses: Vec<u32>,
    norms: Vec<u32>,
    params: Vec<Vec<u32>>,
}

fn fine_tune(k: Kind, dev: Device, steps: usize) -> Run {
    let mut m = build(k, dev);
    let before: Vec<Vec<u32>> = lora::base_arrays(&m).iter().map(bits).collect();
    m.adapter = Some(LoraAdapter::new(&m, LoraConfig { seed: 11, ..LoraConfig::default() }.with_mlp()).unwrap());
    // two examples of different lengths, alternating: a prompt then a completion following
    // x[t+1] = (5 x[t] + 3) mod V
    let seq = |start: u32, len: usize| -> Vec<u32> { (0..len).scan(start, |x, _| Some(std::mem::replace(x, (5 * *x + 3) % V as u32))).collect() };
    let data = [(seq(7, 14), 4), (seq(30, 9), 3)];
    let mut tr = LoraTrainer::new(&m, 1e-2, 0.0).unwrap();
    // the trainer's norm is the norm of exactly the adapter gradients
    let (toks, p) = &data[0];
    let mask0 = lora::completion_mask(*p, toks.len());
    let params = m.adapter.as_ref().unwrap().params();
    let g = value_and_grad(|_| lora::loss(&m, toks, &mask0), &params).unwrap().1;
    let want_norm = bits(&optim::grad_norm(&g).unwrap());
    let (mut losses, mut norms) = (vec![], vec![]);
    for s in 0..steps {
        let (toks, p) = &data[s % 2];
        let st = tr.step(&mut m, toks, &lora::completion_mask(*p, toks.len())).unwrap();
        if s == 0 {
            assert_eq!(vec![st.grad_norm.to_bits()], want_norm, "{k:?}: the step's norm covers other arrays than the adapter gradients");
        }
        losses.push(st.loss.to_bits());
        norms.push(st.grad_norm.to_bits());
    }
    let after: Vec<Vec<u32>> = lora::base_arrays(&m).iter().map(bits).collect();
    assert_eq!(before, after, "{k:?}: a frozen base weight changed");
    Run { losses, norms, params: m.adapter.as_ref().unwrap().params().iter().map(bits).collect() }
}

#[test]
fn fine_tuning_is_bit_identical_on_gpu_cpu_and_across_runs() {
    let steps = 20;
    for k in [Kind::Mlx4, Kind::GgufQ8] {
        let g = fine_tune(k, Device::Gpu, steps);
        let loss = |r: &Run, i: usize| f32::from_bits(r.losses[i]);
        let norm = |r: &Run, i: usize| f32::from_bits(r.norms[i]);
        // the two examples alternate: compare each example's first and last loss
        assert!(loss(&g, steps - 2) < 0.7 * loss(&g, 0) && loss(&g, steps - 1) < 0.7 * loss(&g, 1), "{k:?}: loss should fall: {:?}", g.losses.iter().map(|&b| f32::from_bits(b)).collect::<Vec<_>>());
        assert!(norm(&g, 0).is_finite() && norm(&g, 0) > 0.0, "{k:?}: first gradient norm {}", norm(&g, 0));
        let n0 = norm(&g, 0);
        assert!(g.norms.iter().all(|&b| f32::from_bits(b).is_finite()));
        assert!(norm(&g, steps - 1) < 100.0 * n0 && norm(&g, steps - 1) > n0 / 100.0, "{k:?}: norm {n0} -> {}", norm(&g, steps - 1));
        let g2 = fine_tune(k, Device::Gpu, steps);
        assert_eq!((&g.losses, &g.norms, &g.params), (&g2.losses, &g2.norms, &g2.params), "{k:?}: two GPU runs differ");
        let c = fine_tune(k, Device::Cpu, steps);
        assert_eq!(g.losses, c.losses, "{k:?}: loss curves differ GPU vs CPU");
        assert_eq!(g.norms, c.norms, "{k:?}: gradient norms differ GPU vs CPU");
        assert_eq!(g.params, c.params, "{k:?}: adapter weights differ GPU vs CPU");
        println!("{k:?}: loss {:.4} -> {:.4}, grad norm {:.4} -> {:.4} over {steps} steps; GPU == CPU == rerun", loss(&g, 0), loss(&g, steps - 2), n0, norm(&g, steps - 1));
    }
}
