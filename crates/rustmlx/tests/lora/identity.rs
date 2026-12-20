use super::*;

// ---- the B = 0 identity ------------------------------------------------------------------

#[test]
fn zero_b_adapters_give_the_base_logits_bit_for_bit() {
    for k in KINDS {
        let mut per_dev = vec![];
        for dev in [Device::Gpu, Device::Cpu] {
            let mut m = build(k, dev);
            let base = logits(&m, &TOKENS);
            m.adapter = Some(LoraAdapter::new(&m, all_modules()).unwrap());
            assert_eq!(logits(&m, &TOKENS), base, "{k:?} {dev:?}: B = 0 adapters changed the logits");
            // the training path (no KV cache, rows selected after the decoder) gives the same rows
            let h = m.hidden_states(&TOKENS).unwrap();
            assert_eq!(bits(&m.logits_from_hidden(&h).unwrap()), base, "{k:?} {dev:?}: no-cache path differs");
            let rows = Array::from_indices(&[7, 2], &[2], dev).unwrap();
            let picked = bits(&m.logits_from_hidden(&h.take_rows(&rows)).unwrap());
            let vocab = base.len() / TOKENS.len();
            assert_eq!(picked, [&base[7 * vocab..8 * vocab], &base[2 * vocab..3 * vocab]].concat(), "{k:?}: gathered rows differ");
            per_dev.push(base);
        }
        assert_eq!(per_dev[0], per_dev[1], "{k:?}: GPU != CPU");
    }
}

/// One adapted layer whose base output contains -0 (each chain flushes a tiny negative
/// product): with B = 0 the output keeps every bit, -0 included. (The naive
/// `base + s * (h @ B^T)` turns -0 into +0 and fails here.)
#[test]
fn zero_b_preserves_negative_zero() {
    let (n_out, n_in, r) = (6, 16, 3);
    let mut rng = Rng::new(9);
    let mut w: Vec<f32> = (0..n_out * n_in).map(|_| rng.uniform(-1.0, 1.0)).collect();
    w[..n_in].iter_mut().for_each(|x| *x = -1e-20); // row 0: tiny negative products -> -0
    w[n_in..2 * n_in].iter_mut().for_each(|x| *x = 1e-20); // row 1: +0
    let mut x: Vec<f32> = (0..2 * n_in).map(|_| rng.uniform(-1.0, 1.0)).collect();
    x[..n_in].iter_mut().for_each(|v| *v = 1e-20);
    let a: Vec<f32> = (0..r * n_in).map(|_| rng.uniform(-1.0, 1.0)).collect();
    for dt in [Dtype::F32, Dtype::BF16, Dtype::F16] {
        let mut per_dev = vec![];
        for dev in [Device::Gpu, Device::Cpu] {
            let xa = Array::from_slice(&x, &[1, 2, n_in], dev).unwrap().astype(dt);
            let lin = Linear::Dense { w: Array::from_slice(&w, &[n_out, n_in], dev).unwrap().astype(dt), bias: None };
            let base = lin.forward(&xa).unwrap();
            let bb = bits(&base);
            if dt != Dtype::F16 {
                // f16 cannot hold 1e-20: the row is a zero input instead
                assert!(bb[0] == 0x8000_0000 || bb[0] == 0x8000, "{dt:?}: the base output has a -0: {:#x}", bb[0]);
            }
            let layer = LoraLayer::new(Array::from_slice(&a, &[r, n_in], dev).unwrap(), Array::scalar(0.0, dev).unwrap().broadcast_to(&[n_out, r]).contiguous(), 2.0);
            let y = layer.apply(&xa.astype(Dtype::F32), &base).unwrap();
            assert_eq!(y.dtype(), dt);
            assert_eq!(bits(&y), bb, "{dt:?} {dev:?}: adapted output differs from the base");
            per_dev.push(bb);
        }
        assert_eq!(per_dev[0], per_dev[1]);
    }
}

/// Adapters on stacked (fused q/k/v, gate/up) and separate projections give the same bits.
#[test]
fn stacked_and_separate_projections_agree_with_adapters() {
    for k in [Kind::DenseBf16, Kind::Mlx4] {
        let dev = Device::Gpu;
        let (w, mut fused) = build_weights(k, dev);
        assert!(matches!(fused.layers[0].attn().unwrap().qkv, Projections::Fused { .. }), "{k:?}: stacked at load");
        let (_, mut sep) = build_weights(k, dev);
        let q = sep.config.quantization.clone();
        for (i, layer) in sep.layers.iter_mut().enumerate() {
            let l = |n: &str| Linear::load(&w, &format!("model.layers.{i}.{n}"), q.as_ref()).unwrap();
            layer.attn_mut().unwrap().qkv = Projections::Separate(vec![l("self_attn.q_proj"), l("self_attn.k_proj"), l("self_attn.v_proj")]);
            let FeedForward::Dense(mlp) = &mut layer.mlp else { panic!("dense MLP") };
            mlp.gate_up = Projections::Separate(vec![l("mlp.gate_proj"), l("mlp.up_proj")]);
        }
        for m in [&mut fused, &mut sep] {
            m.adapter = Some(LoraAdapter::new(m, all_modules()).unwrap());
            randomise_b(m, 3, 0.05);
        }
        assert_eq!(logits(&fused, &TOKENS), logits(&sep, &TOKENS), "{k:?}: stacked != separate");
    }
}

/// The inference cache of `-B` follows `B` itself, never `B`'s address: replace `B` many times,
/// each new `B` built right after the previous one is dropped, so the allocator hands its
/// address straight back (a cache keyed by the bare address then served the dropped `B`'s `-B`:
/// a training step after a forward with the old `B` ran on stale weights, which made
/// moe_lora's GGUF GPU == CPU check fail under load). Every forward must use the current `B`.
#[test]
fn neg_b_cache_never_serves_a_dropped_b() {
    let (n_out, n_in, r) = (4, 8, 2);
    let mut rng = Rng::new(17);
    for dev in [Device::Cpu, Device::Gpu] {
        let mut vals = |n: usize| (0..n).map(|_| rng.uniform(-1.0, 1.0)).collect::<Vec<f32>>();
        let (a, x, b0) = (vals(r * n_in), vals(2 * n_in), vals(n_out * r));
        let xa = Array::from_slice(&x, &[2, n_in], dev).unwrap();
        let base = Array::scalar(0.0, dev).unwrap().broadcast_to(&[2, n_out]).contiguous();
        let mut layer = LoraLayer::new(Array::from_slice(&a, &[r, n_in], dev).unwrap(), Array::from_slice(&b0, &[n_out, r], dev).unwrap(), 1.0);
        for i in 0..64 {
            layer.apply(&xa, &base).unwrap().eval().unwrap(); // caches -B of the current B
            let placeholder = Array::scalar(0.0, dev).unwrap();
            drop(std::mem::replace(&mut layer.b, placeholder));
            let b_new = vals(n_out * r);
            layer.b = Array::from_slice(&b_new, &[n_out, r], dev).unwrap();
            let want = LoraLayer::new(layer.a.clone(), layer.b.clone(), 1.0).apply(&xa, &base).unwrap();
            assert_eq!(bits(&layer.apply(&xa, &base).unwrap()), bits(&want), "{dev:?} replacement {i}: the forward used a stale -B");
        }
    }
}
