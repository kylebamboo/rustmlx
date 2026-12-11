use super::*;

// ---- batches with right padding, gradient accumulation ---------------------------------------

/// `n` tokens of the stream `x[t+1] = (5 x[t] + 3) mod V` from `start` (learnable).
fn lcg_seq(start: u32, n: usize) -> Vec<u32> {
    (0..n).scan(start, |x, _| Some(std::mem::replace(x, (5 * *x + 3) % V as u32))).collect()
}

/// Sequences of several lengths (incl. 1 and 2 tokens, and one long enough for the prefill
/// attention path), each with a completion mask.
fn ragged(lens: &[usize]) -> Vec<(Vec<u32>, Vec<bool>)> {
    lens.iter().enumerate().map(|(i, &n)| (lcg_seq(3 + 11 * i as u32, n), lora::completion_mask((n / 3).max(1), n))).collect()
}

const LENS: [usize; 5] = [12, 4, 2, 9, 41];

/// Each sequence's logits at its real positions, from a right-padded batch, equal its
/// single-sequence forward bit for bit (GPU and CPU; dense, MLX 4-bit and GGUF models; trained-
/// looking adapters on every module). Pad ids do not matter; left padding is caught.
#[test]
fn batched_forward_equals_single_sequence_bit_for_bit() {
    let seqs = ragged(&LENS);
    for k in KINDS {
        for dev in [Device::Gpu, Device::Cpu] {
            let mut m = build(k, dev);
            m.adapter = Some(LoraAdapter::new(&m, all_modules()).unwrap());
            randomise_b(&mut m, 9, 0.05);
            let batch = lora::Batch::new(seqs.clone(), 5).unwrap();
            let (b, w) = (batch.len(), batch.width());
            let batched = |ids: &[u32]| -> Vec<u32> {
                let h = m.hidden_states_batch(ids, b).unwrap();
                assert_eq!(h.shape(), &[b, w, k.dims().d]);
                bits(&m.logits_from_hidden(&h.reshape(&[b * w, k.dims().d])).unwrap())
            };
            let got = batched(&batch.input_ids());
            let mut singles = vec![];
            for (i, (t, _)) in seqs.iter().enumerate() {
                let n = t.len() - 1;
                if n == 0 {
                    singles.push(vec![]);
                    continue;
                }
                let want = logits(&m, &t[..n]);
                assert_eq!(&got[i * w * V..(i * w + n) * V], &want[..], "{k:?} {dev:?}: sequence {i} ({n} tokens) differs in the batch");
                singles.push(want);
            }
            // another pad id: the real rows are unchanged
            let other = lora::Batch::new(seqs.clone(), 77).unwrap();
            let got2 = batched(&other.input_ids());
            for (i, s) in singles.iter().enumerate() {
                assert_eq!(&got2[i * w * V..i * w * V + s.len()], &s[..], "{k:?} {dev:?}: the pad id changed sequence {i}");
            }
            // the mutant: left padding shifts positions (RoPE) and exposes pads to real queries
            if dev == Device::Gpu {
                let mut left = vec![];
                for (t, _) in &seqs {
                    left.extend(std::iter::repeat_n(5u32, w + 1 - t.len()));
                    left.extend_from_slice(&t[..t.len() - 1]);
                }
                let gl = batched(&left);
                let (t, _) = &seqs[1];
                let n = t.len() - 1;
                assert_ne!(&gl[(w + w - n) * V..2 * w * V], &singles[1][..], "{k:?}: left padding not detected");
            }
        }
    }
}

/// Host oracle: per-target NLL from each sequence's own single forward, concatenated in
/// (sequence, position) order, `reference::reduce` tree sum, one `ops::div` by the count.
fn batch_oracle(m: &LlamaModel, seqs: &[(Vec<u32>, Vec<bool>)]) -> (Vec<f32>, f32, f32) {
    let mut nll = vec![];
    for (t, mk) in seqs {
        if t.len() < 2 {
            continue;
        }
        let lp = m.forward(&t[..t.len() - 1], &mut m.new_cache(), false).unwrap().astype(Dtype::F32).try_log_softmax(-1).unwrap().to_vec().unwrap();
        nll.extend((1..t.len()).filter(|&i| mk[i]).map(|i| f32::from_bits(lp[(i - 1) * V + t[i] as usize].to_bits() ^ 0x8000_0000)));
    }
    let sum = reference::reduce::sum_row_f32(&nll);
    let n = nll.len();
    (nll, sum, reference::ops::div(sum, n as f32))
}

#[test]
fn batch_loss_matches_host_oracle_and_rules() {
    let seqs = ragged(&LENS);
    for dev in [Device::Gpu, Device::Cpu] {
        for k in [Kind::Qwen2Bf16, Kind::GgufQ8] {
            let mut m = build(k, dev);
            m.adapter = Some(LoraAdapter::new(&m, all_modules()).unwrap());
            randomise_b(&mut m, 4, 0.05);
            let batch = lora::Batch::new(seqs.clone(), 0).unwrap();
            let (nll, sum, want) = batch_oracle(&m, &seqs);
            assert_eq!(batch.targets(), nll.len());
            assert_eq!(bits(&lora::batch_nll_sum(&m, &batch).unwrap()), vec![sum.to_bits()], "{k:?} {dev:?}: NLL sum != oracle");
            let got = lora::batch_loss(&m, &batch).unwrap();
            assert_eq!(got.shape(), &[] as &[usize]);
            assert_eq!(bits(&got), vec![want.to_bits()], "{k:?} {dev:?}: batch loss != oracle");
            // mutants: a pad counted as a target (label = pad id, after sequence 1's last row),
            // and the mean of per-sequence means, both differ from the pinned loss
            let w = batch.width();
            let lp_all = m.logits_from_hidden(&m.hidden_states_batch(&batch.input_ids(), batch.len()).unwrap().reshape(&[batch.len() * w, k.dims().d])).unwrap().astype(Dtype::F32).try_log_softmax(-1).unwrap().to_vec().unwrap();
            let pad_row = w + seqs[1].0.len() - 1;
            let mut with_pad = nll.clone();
            let at = nll.len() - (seqs[2..].iter().map(|(_, mk)| mk.iter().filter(|&&x| x).count()).sum::<usize>());
            with_pad.insert(at, -lp_all[pad_row * V]);
            let pad_loss = reference::ops::div(reference::reduce::sum_row_f32(&with_pad), with_pad.len() as f32);
            assert_ne!(pad_loss.to_bits(), want.to_bits(), "a pad target would not be detected");
            let per_seq: Vec<f32> = seqs
                .iter()
                .filter(|(t, _)| t.len() > 1)
                .map(|s| batch_oracle(&m, std::slice::from_ref(s)).2)
                .collect();
            let mean_of_means = reference::ops::div(reference::reduce::sum_row_f32(&per_seq), per_seq.len() as f32);
            assert_ne!(mean_of_means.to_bits(), want.to_bits());
            // a batch of one is the single-sequence loss graph
            let (t, mk) = &seqs[0];
            assert_eq!(bits(&lora::batch_loss(&m, &lora::Batch::single(t, mk).unwrap()).unwrap()), bits(&lora::loss(&m, t, mk).unwrap()));
            // errors
            let inv = |r: rustmlx::Result<lora::Batch>| assert!(matches!(r.unwrap_err(), Error::InvalidArgument(_)));
            inv(lora::Batch::new(vec![], 0));
            inv(lora::Batch::new(vec![(vec![], vec![])], 0));
            inv(lora::Batch::new(vec![(vec![1, 2, 3], vec![false; 3]), (vec![4], vec![false])], 0));
            inv(lora::Batch::new(vec![(vec![1], vec![false]), (vec![2], vec![false])], 0));
            inv(lora::Batch::new(vec![(vec![1, 2, 3], vec![true, true, true])], 0));
            inv(lora::Batch::new(vec![(vec![1, 2, 3], vec![false, true])], 0));
            let bad_pad = lora::Batch::new(seqs.clone(), V as u32).unwrap();
            assert!(matches!(lora::batch_loss(&m, &bad_pad).unwrap_err(), Error::InvalidArgument(_)), "an out-of-vocabulary pad id must be refused");
            let bad_target = lora::Batch::new(vec![(vec![1, V as u32 + 3], vec![false, true])], 0).unwrap();
            assert!(lora::batch_loss(&m, &bad_target).is_err());
        }
    }
}

/// Pad rows (and sequences without targets) contribute exactly nothing: adding a long sequence
/// with no target (it widens W, inserting pad rows into every chain) or changing the pad id
/// leaves the loss and every adapter gradient bit for bit unchanged.
#[test]
fn pad_rows_do_not_change_loss_or_gradients() {
    let seqs = ragged(&[12, 7, 5]);
    for k in [Kind::DenseF32, Kind::Mlx4, Kind::GgufQ8] {
        for dev in [Device::Gpu, Device::Cpu] {
            let mut m = build(k, dev);
            m.adapter = Some(LoraAdapter::new(&m, all_modules()).unwrap());
            randomise_b(&mut m, 2, 0.05);
            let params = m.adapter.as_ref().unwrap().params();
            let run = |b: &lora::Batch| -> (Vec<u32>, Vec<Vec<u32>>) {
                let (l, g) = value_and_grad(|_| lora::batch_loss(&m, b), &params).unwrap();
                (bits(&l), g.iter().map(bits).collect())
            };
            let base = run(&lora::Batch::new(seqs.clone(), 0).unwrap());
            assert!(base.1.iter().all(|g| g.iter().any(|&x| x != 0)));
            let mut wider = seqs.clone();
            wider.insert(1, (lcg_seq(50, 30), vec![false; 30]));
            assert_eq!(run(&lora::Batch::new(wider, 0).unwrap()), base, "{k:?} {dev:?}: an untargeted sequence changed the loss or gradients");
            assert_eq!(run(&lora::Batch::new(seqs.clone(), 61).unwrap()), base, "{k:?} {dev:?}: the pad id changed the loss or gradients");
        }
    }
}

/// `step_batch` on a batch of one equals `step` exactly over 10 steps (losses, norms, adapter
/// bits): the batch-of-one loss is the same graph, the 1/n entering as the derivative of its
/// division.
#[test]
fn batch_of_one_equals_single_step() {
    let seqs = ragged(&[14, 9]);
    for dev in [Device::Gpu, Device::Cpu] {
        let mut runs = vec![];
        for batched in [false, true] {
            let mut m = build(Kind::Mlx4, dev);
            m.adapter = Some(LoraAdapter::new(&m, LoraConfig { seed: 3, ..LoraConfig::default() }.with_mlp()).unwrap());
            let mut tr = LoraTrainer::new(&m, 1e-2, 0.01).unwrap();
            let mut stats = vec![];
            for s in 0..10 {
                let (t, mk) = &seqs[s % 2];
                let st = if batched { tr.step_batch(&mut m, &lora::Batch::new(vec![(t.clone(), mk.clone())], 7).unwrap()) } else { tr.step(&mut m, t, mk) }.unwrap();
                assert_eq!(st.targets, mk.iter().filter(|&&x| x).count());
                stats.push((st.loss.to_bits(), st.grad_norm.to_bits()));
            }
            runs.push((stats, m.adapter.as_ref().unwrap().params().iter().map(bits).collect::<Vec<_>>()));
        }
        assert_eq!(runs[0], runs[1], "{dev:?}: a batch of one differs from step");
    }
}

struct BatchRun {
    losses: Vec<u32>,
    norms: Vec<u32>,
    params: Vec<Vec<u32>>,
}

/// 10 updates of `step_batch` (3 sequences per batch) or of `step_accum` (3 micro-batches of 2).
fn batch_train(k: Kind, dev: Device, accum: bool) -> BatchRun {
    let mut m = build(k, dev);
    let before: Vec<Vec<u32>> = lora::base_arrays(&m).iter().map(bits).collect();
    m.adapter = Some(LoraAdapter::new(&m, LoraConfig { seed: 11, ..LoraConfig::default() }.with_mlp()).unwrap());
    let data = ragged(&[14, 9, 17, 6, 11, 13]);
    let mut tr = LoraTrainer::new(&m, 1e-2, 0.0).unwrap();
    let (mut losses, mut norms) = (vec![], vec![]);
    for s in 0..10 {
        let st = if accum {
            let mbs: Vec<lora::Batch> = (0..3).map(|j| lora::Batch::new(data[2 * j..2 * j + 2].to_vec(), 0).unwrap()).collect();
            let st = tr.step_accum(&mut m, &mbs).unwrap();
            assert_eq!(st.targets, mbs.iter().map(|b| b.targets()).sum::<usize>());
            st
        } else {
            let half = s % 2 * 3;
            tr.step_batch(&mut m, &lora::Batch::new(data[half..half + 3].to_vec(), 0).unwrap()).unwrap()
        };
        losses.push(st.loss.to_bits());
        norms.push(st.grad_norm.to_bits());
    }
    assert_eq!(tr.pending(), (0, 0));
    let after: Vec<Vec<u32>> = lora::base_arrays(&m).iter().map(bits).collect();
    assert_eq!(before, after, "{k:?}: a frozen base weight changed");
    BatchRun { losses, norms, params: m.adapter.as_ref().unwrap().params().iter().map(bits).collect() }
}

#[test]
fn batched_and_accumulated_training_is_bit_identical_on_gpu_cpu_and_across_runs() {
    for k in [Kind::Mlx4, Kind::GgufQ8] {
        for accum in [false, true] {
            let g = batch_train(k, Device::Gpu, accum);
            let f = |b: u32| f32::from_bits(b);
            let l: Vec<f32> = g.losses.iter().map(|&b| f(b)).collect();
            // batches alternate in the plain case: compare like with like
            let (first, last) = if accum { (l[0], l[9]) } else { (l[0] + l[1], l[8] + l[9]) };
            assert!(last < 0.7 * first, "{k:?} accum {accum}: loss should fall: {l:?}");
            let n0 = f(g.norms[0]);
            assert!(n0.is_finite() && n0 > 0.0);
            assert!(g.norms.iter().all(|&b| f(b).is_finite() && f(b) > 0.0 && f(b) < 100.0 * n0 && f(b) > n0 / 100.0), "{k:?}: norms {:?}", g.norms.iter().map(|&b| f(b)).collect::<Vec<_>>());
            let g2 = batch_train(k, Device::Gpu, accum);
            assert_eq!((&g.losses, &g.norms, &g.params), (&g2.losses, &g2.norms, &g2.params), "{k:?} accum {accum}: two GPU runs differ");
            let c = batch_train(k, Device::Cpu, accum);
            assert_eq!((&g.losses, &g.norms, &g.params), (&c.losses, &c.norms, &c.params), "{k:?} accum {accum}: GPU != CPU");
            println!("{k:?} accum {accum}: loss {:.4} -> {:.4}; GPU == CPU == rerun", l[0], l[9]);
        }
    }
}

/// The accumulated gradient, loss and update equal a hand-built graph of the pinned definition
/// bit for bit (`G_k = ∇ nll_sum(M_k)`, added in order from `G_1`, times `c = div(1, f32(n))`
/// once); the mutants (reversed order, per-micro-batch scaling, a division by n) differ.
#[test]
fn accumulation_equals_hand_built_graph() {
    let data = ragged(&[14, 9, 17, 6, 11, 13]);
    let mbs: Vec<lora::Batch> = (0..3).map(|j| lora::Batch::new(data[2 * j..2 * j + 2].to_vec(), 0).unwrap()).collect();
    let n: usize = mbs.iter().map(|b| b.targets()).sum();
    let mut per_dev = vec![];
    for dev in [Device::Gpu, Device::Cpu] {
        let mut m = build(Kind::DenseF32, dev);
        m.adapter = Some(LoraAdapter::new(&m, all_modules()).unwrap());
        randomise_b(&mut m, 8, 0.05);
        let params = m.adapter.as_ref().unwrap().params();
        let mut tr = LoraTrainer::new(&m, 1e-2, 0.0).unwrap();
        for b in &mbs {
            tr.accumulate(&m, b).unwrap();
        }
        assert_eq!(tr.pending(), (3, n));
        assert!(tr.step(&mut m, &data[0].0, &data[0].1).is_err(), "a step while an accumulation is pending");
        let (g_tr, l_tr, n_tr) = tr.accumulated().unwrap();
        assert_eq!(n_tr, n);
        // hand-built
        let parts: Vec<(Array, Vec<Array>)> = mbs.iter().map(|b| value_and_grad(|_| lora::batch_nll_sum(&m, b), &params).unwrap()).collect();
        let s = |v: f32| Array::scalar(v, dev).unwrap();
        let c = &s(1.0) / &s(n as f32);
        let sum_in = |order: &[usize]| -> Vec<Array> {
            let mut acc = parts[order[0]].1.clone();
            for &k in &order[1..] {
                acc = acc.iter().zip(&parts[k].1).map(|(a, g)| a + g).collect();
            }
            acc
        };
        let hand: Vec<Array> = sum_in(&[0, 1, 2]).iter().map(|a| a * &c).collect();
        let hand_loss = &(&(&parts[0].0 + &parts[1].0) + &parts[2].0) * &c;
        let gb = |v: &[Array]| v.iter().map(bits).collect::<Vec<_>>();
        assert_eq!(gb(&g_tr), gb(&hand), "{dev:?}: accumulated gradients != hand graph");
        assert_eq!(bits(&l_tr), bits(&hand_loss), "{dev:?}: accumulated loss != hand graph");
        // mutants
        let reversed: Vec<Array> = sum_in(&[2, 1, 0]).iter().map(|a| a * &c).collect();
        assert_ne!(gb(&reversed), gb(&hand), "accumulation order is not detected");
        let per_mb: Vec<Array> = {
            let mut acc: Vec<Array> = parts[0].1.iter().map(|g| g * &c).collect();
            for p in &parts[1..] {
                acc = acc.iter().zip(&p.1).map(|(a, g)| a + &(g * &c)).collect();
            }
            acc
        };
        assert_ne!(gb(&per_mb), gb(&hand), "a per-micro-batch scale is not detected");
        let divided: Vec<Array> = sum_in(&[0, 1, 2]).iter().map(|a| a / &s(n as f32)).collect();
        assert_ne!(gb(&divided), gb(&hand), "a division instead of the pinned multiply is not detected");
        // the update: one AdamW step on the hand gradients, and their norm
        let mut opt = optim::AdamW::new(&params, 1e-2, 0.0).unwrap();
        let want_params: Vec<Vec<u32>> = opt.step(&params, &hand).unwrap().iter().map(bits).collect();
        let want_norm = bits(&optim::grad_norm(&hand).unwrap());
        let st = tr.apply(&mut m).unwrap();
        assert_eq!(tr.pending(), (0, 0));
        assert_eq!(vec![st.grad_norm.to_bits()], want_norm, "{dev:?}: norm is not of the accumulated gradient");
        assert_eq!(vec![st.loss.to_bits()], bits(&hand_loss));
        assert_eq!(st.targets, n);
        let got_params: Vec<Vec<u32>> = m.adapter.as_ref().unwrap().params().iter().map(bits).collect();
        assert_eq!(got_params, want_params, "{dev:?}: update != AdamW on the hand gradients");
        // step_accum is accumulate (in the given order) + apply
        let mut m2 = build(Kind::DenseF32, dev);
        m2.adapter = Some(LoraAdapter::new(&m2, all_modules()).unwrap());
        randomise_b(&mut m2, 8, 0.05);
        let mut tr2 = LoraTrainer::new(&m2, 1e-2, 0.0).unwrap();
        let st2 = tr2.step_accum(&mut m2, &mbs).unwrap();
        assert_eq!((st2.loss.to_bits(), st2.grad_norm.to_bits()), (st.loss.to_bits(), st.grad_norm.to_bits()), "{dev:?}: step_accum != accumulate + apply");
        assert_eq!(m2.adapter.as_ref().unwrap().params().iter().map(bits).collect::<Vec<_>>(), got_params);
        per_dev.push((gb(&hand), got_params));
    }
    assert_eq!(per_dev[0], per_dev[1], "GPU != CPU");
}

/// A failing micro-batch leaves no trace: `accumulate` adds nothing, `step_accum` discards the
/// accumulation and keeps the optimizer and adapter, so the next steps equal a run that never
/// saw the failure.
#[test]
fn failed_steps_leave_no_trace() {
    let data = ragged(&[14, 9, 17, 6]);
    let good: Vec<lora::Batch> = (0..2).map(|j| lora::Batch::new(data[2 * j..2 * j + 2].to_vec(), 0).unwrap()).collect();
    let bad = lora::Batch::new(data[..2].to_vec(), V as u32 + 1).unwrap(); // pad id out of range
    let run = |fail: bool| {
        let mut m = build(Kind::Mlx4, Device::Gpu);
        m.adapter = Some(LoraAdapter::new(&m, LoraConfig::default()).unwrap());
        let mut tr = LoraTrainer::new(&m, 1e-2, 0.0).unwrap();
        let mut out = vec![];
        for s in 0..3 {
            if fail {
                let p0: Vec<Vec<u32>> = m.adapter.as_ref().unwrap().params().iter().map(bits).collect();
                let steps = tr.opt.steps();
                assert!(tr.step_accum(&mut m, &[good[0].clone(), bad.clone()]).is_err());
                assert_eq!(tr.pending(), (0, 0));
                assert!(tr.step_batch(&mut m, &bad).is_err());
                tr.accumulate(&m, &good[0]).unwrap();
                assert!(tr.accumulate(&m, &bad).is_err());
                assert_eq!(tr.pending(), (1, good[0].targets()), "a failed micro-batch was added");
                tr.discard();
                assert_eq!(tr.opt.steps(), steps);
                assert_eq!(m.adapter.as_ref().unwrap().params().iter().map(bits).collect::<Vec<_>>(), p0);
            }
            let st = if s == 1 { tr.step_batch(&mut m, &good[1]) } else { tr.step_accum(&mut m, &good) }.unwrap();
            out.push((st.loss.to_bits(), st.grad_norm.to_bits()));
        }
        (out, m.adapter.as_ref().unwrap().params().iter().map(bits).collect::<Vec<_>>())
    };
    assert_eq!(run(true), run(false));
}

/// Review fix: an accumulation window must use one set of adapter weights; changing them
/// between micro-batches (or before apply) is an error, not a silently mixed gradient.
#[test]
fn accumulation_rejects_changed_weights() {
    let mask = lora::completion_mask(3, TOKENS.len());
    let mut m = build(Kind::DenseF32, Device::Cpu);
    m.adapter = Some(LoraAdapter::new(&m, LoraConfig::default()).unwrap());
    let mut tr = LoraTrainer::new(&m, 1e-2, 0.0).unwrap();
    let b = lora::Batch::single(&TOKENS, &mask).unwrap();
    tr.accumulate(&m, &b).unwrap();
    randomise_b(&mut m, 5, 0.05); // new adapter weights mid-window
    assert!(matches!(tr.accumulate(&m, &b), Err(Error::InvalidArgument(_))));
    assert!(matches!(tr.apply(&mut m), Err(Error::InvalidArgument(_))));
    tr.discard();
    tr.accumulate(&m, &b).unwrap();
    tr.apply(&mut m).unwrap();
}
