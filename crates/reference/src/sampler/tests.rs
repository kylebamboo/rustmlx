use super::*;
use crate::random::{bits, fold_in, key_from_seed};
use crate::rng::Rng;
use crate::sort::{argsort_row, cumsum_row, invert_permutation};

/// Independent full-row oracle directly translating `docs/fp-contract/sampling.md` (`random::sample`).
fn base_contract_oracle(row: &[f32], temperature: f32, top_k: usize, top_p: f32, key: [u32; 2]) -> u32 {
    let x: Vec<f32> = row.iter().map(|&v| flush(v)).collect();
    if temperature == 0.0 {
        return argmax_row_f32(&x);
    }
    let v = x.len();
    let mut xs: Vec<f32> = x.iter().map(|&e| div(e, temperature)).collect();
    let k_on = top_k >= 1 && top_k < v;
    let p_on = top_p < 1.0;
    if k_on || p_on {
        let negs: Vec<f32> = xs.iter().map(|&e| f32::from_bits(e.to_bits() ^ 0x8000_0000)).collect();
        let order = argsort_row(&negs);
        let ranks = invert_permutation(&order);
        let mut sorted: Vec<f32> = order.iter().map(|&o| xs[o as usize]).collect();
        if k_on {
            for e in &mut sorted[top_k..] {
                *e = f32::NEG_INFINITY;
            }
        }
        if p_on {
            let q = softmax_row(&sorted);
            let c = cumsum_row(&q);
            for j in 1..v {
                if c[j - 1].is_nan() || c[j - 1] >= top_p {
                    sorted[j] = f32::NEG_INFINITY;
                }
            }
        }
        xs = ranks.iter().map(|&r| sorted[r as usize]).collect();
    }
    let b = bits(key, v);
    let scored: Vec<f32> = xs
        .iter()
        .zip(b)
        .map(|(&l, w)| add(l, gumbel_from_uniform(uniform_from_bits(w))))
        .collect();
    argmax_row_f32(&scored)
}

#[test]
fn backward_seed_identity_across_edge_cases() {
    let mut rng = Rng::new(0x5eed_cafe);
    let root = key_from_seed(42);
    for (step, &v) in [1usize, 7, 32, 257, 1024].iter().enumerate() {
        let mut rows: Vec<Vec<f32>> = vec![
            (0..v).map(|_| rng.uniform(-6.0, 6.0)).collect(),
            vec![0.0; v],
            vec![f32::NEG_INFINITY; v],
            (0..v).map(|i| if i % 3 == 0 { f32::NEG_INFINITY } else { rng.uniform(-2.0, 2.0) }).collect(),
        ];
        if v >= 4 {
            let mut inf_row = vec![1.0; v];
            inf_row[2] = f32::INFINITY;
            rows.push(inf_row);
            let mut nan_row = vec![1.0; v];
            nan_row[3] = f32::NAN;
            rows.push(nan_row);
        }
        for (ri, row) in rows.iter().enumerate() {
            for &temp in &[0.0f32, 0.2, 1.0, 2.5, 1e-37] {
                for &top_k in &[0usize, 1, 3, v] {
                    for &top_p in &[0.0f32, 0.5, 0.92, 1.0] {
                        let params = SamplerChainParams {
                            temperature: temp,
                            top_k,
                            top_p,
                            ..SamplerChainParams::default()
                        };
                        let mut st = SamplerState::new(&params, DryBreakers::default(), &[]);
                        let k_step = fold_in(root, (step * 100 + ri) as u32);
                        let got = sample_token(row, &params, &mut st, k_step).unwrap();
                        let want = base_contract_oracle(row, temp, top_k, top_p, k_step);
                        assert_eq!(
                            got, want,
                            "mismatch v={v} row={ri} T={temp} k={top_k} p={top_p}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn mirostat_v1_rejected_and_v2_adapts_mu() {
    let bad = SamplerChainParams {
        temperature: 0.8,
        mirostat: 1,
        ..SamplerChainParams::default()
    };
    assert!(bad.validate().is_err());

    // Subnormal strictly-positive parameters that flush to 0.0 under FTZ must fail closed:
    for bad_sub in [
        SamplerChainParams { repeat_penalty: 1e-40, ..SamplerChainParams::default() },
        SamplerChainParams { typical_p: 1e-40, ..SamplerChainParams::default() },
        SamplerChainParams { mirostat: 2, mirostat_tau: 1e-40, ..SamplerChainParams::default() },
    ] {
        assert!(bad_sub.validate().is_err());
    }

    let p = SamplerChainParams {
        temperature: 0.8,
        mirostat: 2,
        mirostat_tau: 3.0,
        mirostat_eta: 0.2,
        ..SamplerChainParams::default()
    };
    let mut st = SamplerState::new(&p, DryBreakers::default(), &[]);
    assert_eq!(st.mirostat_mu, 6.0);
    let logits = [5.0f32, 4.5, 2.0, -1.0, -3.0];
    let k0 = fold_in(key_from_seed(99), 0);
    let tok = sample_token(&logits, &p, &mut st, k0).unwrap();
    assert!((tok as usize) < logits.len());
    assert_ne!(st.mirostat_mu, 6.0);
}

#[test]
fn dry_penalizes_ngram_continuation_and_respects_breakers() {
    let mut br = DryBreakers::with_vocab_size(16);
    br.add_single(9); // e.g. "\n"
    br.add_tail(10, vec![11]); // 2-token breaker [10, 11]

    // History [1, 2, 3, 1, 2]: token 3 would extend repeated suffix [1, 2] (len 2 >= allowed 2)
    let mut logits = [1.0f32; 16];
    apply_dry(&mut logits, &[1, 2, 3, 1, 2], 0.8, 1.75, 2, -1, &br);
    assert_eq!(logits[3], sub(1.0, 0.8)); // exp_n = 2 - 2 = 0 -> penalty = 0.8 * 1.0
    assert_eq!(logits[1], 1.0);

    // Single-token breaker 9 inside repeated span [1, 9, 2] caps rep_limit = 1 < allowed 2 -> no penalty on 3
    let mut logits2 = [1.0f32; 16];
    apply_dry(&mut logits2, &[1, 9, 2, 3, 1, 9, 2], 0.8, 1.75, 2, -1, &br);
    assert_eq!(logits2[3], 1.0);

    // Multi-token breaker [10, 11] inside repeated span [1, 10, 11, 2] caps rep_limit = 1 < allowed 2 -> no penalty on 3
    let mut logits3 = [1.0f32; 16];
    apply_dry(&mut logits3, &[1, 10, 11, 2, 3, 1, 10, 11, 2], 0.8, 1.75, 2, -1, &br);
    assert_eq!(logits3[3], 1.0);
}

#[test]
fn xtc_removes_top_choices_except_lowest_above_threshold() {
    // Three tokens with probabilities [~0.45, ~0.35, ~0.20], threshold = 0.30, probability = 1.0:
    // tokens 0 and 1 are >= 0.30, so XTC must drop token 0 and keep tokens 1 and 2!
    let logits = [2.0f32, 1.75, 1.2, -50.0];
    let p = SamplerChainParams {
        temperature: 1.0,
        xtc_probability: 1.0,
        xtc_threshold: 0.30,
        ..SamplerChainParams::default()
    };
    let root = key_from_seed(7);
    for step in 0..32u32 {
        let mut st = SamplerState::new(&p, DryBreakers::default(), &[]);
        let tok = sample_token(&logits, &p, &mut st, fold_in(root, step)).unwrap();
        assert_ne!(tok, 0, "XTC with p=1.0 should always exclude highest choice when >=2 exceed threshold");
        assert!(tok == 1 || tok == 2);
    }
}

#[test]
fn large_vocab_gumbel_upper_bound_pruning_is_zero_ulp() {
    let mut rng = Rng::new(0x1234_abcd);
    let root = key_from_seed(1337);
    let v = 4096usize;
    for step in 0..24u32 {
        let mut row: Vec<f32> = (0..v).map(|_| rng.uniform(-12.0, 4.0)).collect();
        // Inject sharp realistic LLM peaks and ties near the winner
        let p0 = (step as usize * 131) % v;
        let p1 = (p0 + 7) % v;
        row[p0] = 18.5;
        row[p1] = 18.5;
        for &(temp, top_p) in &[(0.3f32, 1.0f32), (0.8, 1.0), (1.0, 0.95)] {
            let params = SamplerChainParams {
                temperature: temp,
                top_p,
                ..SamplerChainParams::default()
            };
            let mut st = SamplerState::new(&params, DryBreakers::default(), &[]);
            let k_step = fold_in(root, step);
            let got = sample_token(&row, &params, &mut st, k_step).unwrap();
            let want = base_contract_oracle(&row, temp, 0, top_p, k_step);
            assert_eq!(got, want, "step={step} temp={temp} top_p={top_p}");
        }
    }
}

#[test]
fn top_k_single_pass_heap_and_sparse_filters_are_zero_ulp() {
    let mut rng = Rng::new(0xdead_beef);
    let root = key_from_seed(4242);
    let v = 4096usize;

    // 1. Dense fused top-k vs base_contract_oracle across sharp peaks, ties, subnormals, NaNs, -0.0, -inf.
    for step in 0..24u32 {
        let mut row: Vec<f32> = (0..v).map(|_| rng.uniform(-15.0, 5.0)).collect();
        // Mask ~60% of tokens to -inf (simulating dense grammar state inside JSON string)
        for (i, slot) in row.iter_mut().enumerate() {
            if (i + step as usize) % 5 < 3 {
                *slot = f32::NEG_INFINITY;
            }
        }
        // Inject edge values: exact ties, +/-0.0, subnormal, large negative overflow, occasional NaN
        row[13] = 12.25;
        row[999] = 12.25;
        row[2001] = -0.0;
        row[2002] = 0.0;
        row[2003] = f32::from_bits(1); // smallest positive subnormal
        row[2004] = -3.0e38; // overflows to -inf when divided by temp=0.3
        if step == 5 {
            row[777] = f32::NAN;
        }
        if step == 6 {
            row.fill(f32::NEG_INFINITY);
            row[42] = 1.5;
        }
        for &(temp, top_k, top_p) in &[
            (0.3f32, 20usize, 0.95f32),
            (0.3, 1, 1.0),
            (0.7, 40, 0.9),
            (1.0, 5, 0.95),
        ] {
            let params = SamplerChainParams {
                temperature: temp,
                top_k,
                top_p,
                ..SamplerChainParams::default()
            };
            let mut st = SamplerState::new(&params, DryBreakers::default(), &[]);
            let k_step = fold_in(root, step);
            let got = sample_token(&row, &params, &mut st, k_step).unwrap();
            let want = base_contract_oracle(&row, temp, top_k, top_p, k_step);
            assert_eq!(got, want, "fused step={step} temp={temp} top_k={top_k} top_p={top_p}");
        }
    }

    // 2. Sparse grammar filter path (top_k + top_p + min_p + typical_p + xtc) vs dense sample_token_in_place.
    for step in 0..24u32 {
        let mut dense = vec![f32::NEG_INFINITY; v];
        let mut pairs: Vec<(u32, f32)> = Vec::new();
        for i in (0..v).step_by(7) {
            let val = if i == 70 || i == 140 { 9.5 } else { rng.uniform(-10.0, 6.0) };
            dense[i] = val;
            pairs.push((i as u32, val));
        }
        if step == 3 {
            // Fewer than min_keep finite pairs -> sparse returns Ok(None) and falls back cleanly
            dense.fill(f32::NEG_INFINITY);
            dense[11] = 2.0;
            pairs = vec![(11, 2.0)];
        }
        for params in [
            SamplerChainParams {
                temperature: 0.3,
                top_k: 20,
                top_p: 0.95,
                min_p: 0.05,
                ..SamplerChainParams::default()
            },
            SamplerChainParams {
                temperature: 0.6,
                top_k: 12,
                top_p: 0.9,
                min_p: 0.02,
                typical_p: 0.95,
                xtc_probability: 0.5,
                xtc_threshold: 0.1,
                min_keep: 3,
                ..SamplerChainParams::default()
            },
            SamplerChainParams {
                temperature: 0.3,
                top_k: 0,
                top_p: 0.95,
                min_p: 0.05,
                ..SamplerChainParams::default()
            },
        ] {
            let k_step = fold_in(root, step);
            let mut st_d = SamplerState::new(&params, DryBreakers::default(), &[]);
            let want = sample_token(&dense, &params, &mut st_d, k_step).unwrap();
            let st_s = SamplerState::new(&params, DryBreakers::default(), &[]);
            let mut sp = pairs.clone();
            match sample_token_sparse(&mut sp, v, &params, &st_s, k_step).unwrap() {
                Some(got) => assert_eq!(got, want, "sparse mismatch step={step} params={params:?}"),
                None => assert!(pairs.len() < params.min_keep.max(1)),
            }
            // Also verify prescaled path (when repeat_penalty is active with history)
            let mut p_pen = params.clone();
            p_pen.repeat_penalty = 1.1;
            let mut st_p = SamplerState::new(&p_pen, DryBreakers::default(), &[70, 140]);
            let tok_pen = sample_token(&dense, &p_pen, &mut st_p, k_step).unwrap();
            assert!((tok_pen as usize) < v);
        }
    }
}
