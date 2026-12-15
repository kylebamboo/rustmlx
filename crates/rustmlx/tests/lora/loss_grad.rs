use super::*;

// ---- loss ----------------------------------------------------------------------------------

/// The loss equals a host oracle: per-target NLL from the full cached forward's logits, then
/// `reference::reduce`'s tree sum and one `reference::ops::div` by the target count.
#[test]
fn loss_matches_host_oracle_and_mask_rules() {
    for dev in [Device::Gpu, Device::Cpu] {
        let mut m = build(Kind::Qwen2Bf16, dev);
        m.adapter = Some(LoraAdapter::new(&m, all_modules()).unwrap());
        randomise_b(&mut m, 4, 0.05);
        let t = TOKENS.len();
        let mask = lora::completion_mask(4, t);
        let mut odd = mask.clone();
        odd[6] = false; // a hole in the targets
        for mk in [&mask, &odd] {
            let got = lora::loss(&m, &TOKENS, mk).unwrap();
            assert_eq!(got.shape(), &[] as &[usize]);
            let lp = m.forward(&TOKENS[..t - 1], &mut base_cache(&m), false).unwrap().astype(Dtype::F32).try_log_softmax(-1).unwrap().to_vec().unwrap();
            let nll: Vec<f32> = (1..t).filter(|&i| mk[i]).map(|i| f32::from_bits(lp[(i - 1) * V + TOKENS[i] as usize].to_bits() ^ 0x8000_0000)).collect();
            let want = reference::ops::div(reference::reduce::sum_row_f32(&nll), nll.len() as f32);
            assert_eq!(got.to_vec().unwrap()[0].to_bits(), want.to_bits(), "{dev:?}: loss != oracle");
            // the mutants: dividing by all positions, or including a prompt position, differ
            let by_t = reference::ops::div(reference::reduce::sum_row_f32(&nll), (t - 1) as f32);
            assert_ne!(by_t.to_bits(), want.to_bits());
        }
        let mut with_prompt = mask.clone();
        with_prompt[2] = true;
        assert_ne!(bits(&lora::loss(&m, &TOKENS, &with_prompt).unwrap()), bits(&lora::loss(&m, &TOKENS, &mask).unwrap()));
        // a masked position's token is context only: changing it changes the loss through the
        // context, but its own prediction never enters (checked via the last masked target)
        let mut toks = TOKENS;
        toks[t - 1] = 50;
        let mut m2 = mask.clone();
        m2[t - 1] = false;
        assert_eq!(bits(&lora::loss(&m, &toks, &m2).unwrap()), bits(&lora::loss(&m, &TOKENS, &m2).unwrap()), "an untargeted last token entered the loss");
        // errors
        let bad = |mk: &[bool]| lora::loss(&m, &TOKENS, mk).unwrap_err();
        assert!(matches!(bad(&[true; 11]), Error::InvalidArgument(_)));
        assert!(matches!(bad(&[false; 11]), Error::InvalidArgument(_)));
        assert!(matches!(bad(&[false; 3]), Error::InvalidArgument(_)));
    }
}

// ---- gradients -------------------------------------------------------------------------------

fn dense_w(l: &Linear) -> Array {
    match l {
        Linear::Dense { w, .. } => w.clone(),
        _ => panic!("dense model expected"),
    }
}

/// An independent forward + loss written from primitive ops (docs/FP_CONTRACT.md "LoRA"),
/// using the model's (stacked, f32) weights and the adapter's arrays.
fn hand_loss(m: &LlamaModel, tokens: &[u32], mask: &[bool]) -> rustmlx::Result<Array> {
    let Dims { d, h, hkv, hd, f } = SMALL;
    let dev = m.device;
    let ad = m.adapter.as_ref().unwrap();
    let t = tokens.len() - 1;
    let emb = dense_w(m.embed.linear());
    let s = |v: f32| Array::scalar(v, dev).unwrap();
    let adapt = |y: Array, x32: &Array, i: usize, mo: Module| -> Array {
        match ad.get(i, mo) {
            None => y,
            Some(l) => {
                let u = x32.matmul(&l.a.t()).matmul(&l.b.try_neg().unwrap().t());
                &y - &(&u * &s(l.scale))
            }
        }
    };
    let mut x = emb.take_rows(&Array::from_indices(&tokens[..t], &[t], dev)?).reshape(&[1, t, d]);
    let (cos, sin) = rustmlx::rope_tables(0, t, hd, THETA, 1.0, dev)?;
    for (i, b) in m.layers.iter().enumerate() {
        let x1 = x.rms_norm(&b.input_norm.weight, EPS);
        let Projections::Fused { layer, .. } = &b.attn().unwrap().qkv else { panic!("stacked") };
        let y = x1.matmul(&dense_w(layer).t());
        let (nq, nk) = (h * hd, hkv * hd);
        let yq = adapt(y.slice(-1, 0, nq), &x1, i, Module::Q);
        let yk = adapt(y.slice(-1, nq, nq + nk), &x1, i, Module::K);
        let yv = adapt(y.slice(-1, nq + nk, nq + 2 * nk), &x1, i, Module::V);
        let heads = |y: &Array, n: usize, w: Option<&Array>| {
            let y = y.reshape(&[1, t, n, hd]);
            let y = match w {
                Some(w) => y.rms_norm(w, EPS),
                None => y,
            };
            y.transpose(&[0, 2, 1, 3])
        };
        let q = heads(&yq, h, b.attn().unwrap().q_norm.as_ref().map(|n| &n.weight)).rope(&cos, &sin, false);
        let k = heads(&yk, hkv, b.attn().unwrap().k_norm.as_ref().map(|n| &n.weight)).rope(&cos, &sin, false);
        let v = heads(&yv, hkv, None);
        let o = Array::attention(&q, &k, &v, 1.0 / (hd as f32).sqrt(), AttnMask::Causal { offset: 0, window: 0 });
        let o = o.transpose(&[0, 2, 1, 3]).reshape(&[1, t, h * hd]);
        let yo = adapt(o.matmul(&dense_w(&b.attn().unwrap().o).t()), &o, i, Module::O);
        x = &x + &yo;
        let x2 = x.rms_norm(&b.post_attn_norm.weight, EPS);
        let FeedForward::Dense(mlp) = &b.mlp else { panic!("dense MLP") };
        let Projections::Fused { layer, .. } = &mlp.gate_up else { panic!("stacked") };
        let gu = x2.matmul(&dense_w(layer).t());
        let g = adapt(gu.slice(-1, 0, f), &x2, i, Module::Gate);
        let u = adapt(gu.slice(-1, f, 2 * f), &x2, i, Module::Up);
        let sw = Array::swiglu(&g, &u);
        let yd = adapt(sw.matmul(&dense_w(&mlp.down).t()), &sw, i, Module::Down);
        x = &x + &yd;
    }
    let rows: Vec<u32> = (1..tokens.len()).filter(|&i| mask[i]).map(|i| (i - 1) as u32).collect();
    let ids: Vec<u32> = (1..tokens.len()).filter(|&i| mask[i]).map(|i| tokens[i]).collect();
    let n = rows.len();
    let xr = x.reshape(&[t, d]).take_rows(&Array::from_indices(&rows, &[n], dev)?);
    let logits = xr.rms_norm(&m.norm.weight, EPS).matmul(&emb.t());
    let lp = logits.try_log_softmax(-1)?.try_take_along_last(&Array::from_indices(&ids, &[n], dev)?)?;
    Ok(&lp.try_neg()?.sum(-1) / &s(n as f32))
}

#[test]
fn gradients_match_hand_graph_and_finite_differences() {
    let mask = lora::completion_mask(3, TOKENS.len());
    let mut per_dev = vec![];
    for dev in [Device::Gpu, Device::Cpu] {
        let mut m = build(Kind::DenseF32, dev);
        m.adapter = Some(LoraAdapter::new(&m, all_modules()).unwrap());
        randomise_b(&mut m, 6, 0.1);
        let params = m.adapter.as_ref().unwrap().params();
        let (l, g) = value_and_grad(|_| lora::loss(&m, &TOKENS, &mask), &params).unwrap();
        let (lh, gh) = value_and_grad(|_| hand_loss(&m, &TOKENS, &mask), &params).unwrap();
        assert_eq!(bits(&l), bits(&lh), "{dev:?}: loss != hand graph");
        let gb: Vec<Vec<u32>> = g.iter().map(bits).collect();
        assert_eq!(gb, gh.iter().map(bits).collect::<Vec<_>>(), "{dev:?}: gradients != hand graph");
        assert!(g.iter().all(|x| x.to_vec().unwrap().iter().any(|v| *v != 0.0)), "every adapter tensor gets a gradient");
        per_dev.push(gb);
    }
    assert_eq!(per_dev[0], per_dev[1], "GPU != CPU gradients");
    // T3: central finite differences on a few entries of every tensor of layer 1 and layer 0's q
    let dev = Device::Gpu;
    let mut m = build(Kind::DenseF32, dev);
    m.adapter = Some(LoraAdapter::new(&m, all_modules()).unwrap());
    randomise_b(&mut m, 6, 0.1);
    let params = m.adapter.as_ref().unwrap().params();
    let host: Vec<Vec<f32>> = params.iter().map(|p| p.to_vec().unwrap()).collect();
    let g = value_and_grad(|_| lora::loss(&m, &TOKENS, &mask), &params).unwrap().1;
    let gv: Vec<Vec<f32>> = g.iter().map(|x| x.to_vec().unwrap()).collect();
    let hstep = 1e-2f32;
    let mut checked = 0;
    for p in (0..2).chain(14..params.len()) {
        for e in [0, host[p].len() / 3, host[p].len() - 1] {
            let mut eval_at = |delta: f32| {
                let mut ps: Vec<Array> = params.clone();
                let mut v = host[p].clone();
                v[e] += delta;
                ps[p] = Array::from_slice(&v, params[p].shape(), dev).unwrap();
                m.adapter.as_mut().unwrap().set_params(ps).unwrap();
                lora::loss(&m, &TOKENS, &mask).unwrap().to_vec().unwrap()[0]
            };
            let fd = (eval_at(hstep) - eval_at(-hstep)) / (2.0 * hstep);
            let ad = gv[p][e];
            assert!((ad - fd).abs() <= 2e-2 * (1.0 + fd.abs()), "param {p}[{e}]: autodiff {ad} vs finite difference {fd}");
            checked += 1;
        }
    }
    assert!(checked >= 30);
}

/// Fresh adapters (B = 0): every dA is exactly +0, dB is not; the frozen quantised weights get
/// no gradient; after one AdamW step dA is nonzero.
#[test]
fn zero_b_gradients() {
    let mask = lora::completion_mask(3, TOKENS.len());
    for k in [Kind::Mlx4, Kind::GgufQ8, Kind::DenseBf16] {
        let mut m = build(k, Device::Gpu);
        m.adapter = Some(LoraAdapter::new(&m, all_modules()).unwrap());
        let params = m.adapter.as_ref().unwrap().params();
        // the frozen weights of layer 0's q projection as extra primals
        let frozen: Vec<Array> = match &m.layers[0].attn().unwrap().qkv {
            Projections::Fused { layer: Linear::Quantized { wq, scales, biases, .. }, .. } => vec![wq.clone(), scales.clone(), biases.clone()],
            Projections::Fused { layer: Linear::Gguf { w, .. }, .. } => {
                let (a, b) = w.planes();
                vec![a.clone(), b.clone()]
            }
            Projections::Separate(ls) => match &ls[0] {
                Linear::Gguf { w, .. } => {
                    let (a, b) = w.planes();
                    vec![a.clone(), b.clone()]
                }
                _ => panic!(),
            },
            Projections::Fused { layer: Linear::Dense { .. }, .. } | Projections::Grouped { .. } => vec![],
        };
        let all: Vec<Array> = params.iter().chain(&frozen).cloned().collect();
        let (_, g) = value_and_grad(|_| lora::loss(&m, &TOKENS, &mask), &all).unwrap();
        let ga: Vec<Array> = g[..params.len()].iter().step_by(2).cloned().collect();
        let gb: Vec<Array> = g[1..params.len()].iter().step_by(2).cloned().collect();
        for a in &ga {
            assert!(bits(a).iter().all(|&b| b == 0), "{k:?}: dA is not exactly +0");
        }
        assert!(optim::grad_norm(&gb).unwrap().to_vec().unwrap()[0] > 0.0, "{k:?}: dB norm is 0");
        for fz in &g[params.len()..] {
            assert!(bits(fz).iter().all(|&b| b == 0), "{k:?}: a frozen quantised weight got a gradient");
        }
        let mut tr = LoraTrainer::new(&m, 1e-2, 0.0).unwrap();
        tr.step(&mut m, &TOKENS, &mask).unwrap();
        let params = m.adapter.as_ref().unwrap().params();
        let g = value_and_grad(|_| lora::loss(&m, &TOKENS, &mask), &params).unwrap().1;
        let ga: Vec<Array> = g.iter().step_by(2).cloned().collect();
        assert!(optim::grad_norm(&ga).unwrap().to_vec().unwrap()[0] > 0.0, "{k:?}: dA still 0 after a step");
    }
}
