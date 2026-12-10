#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! A3 sampling (docs/FP_CONTRACT.md "Sampling"): Philox bits and uniforms, Gumbel noise,
//! argsort / ranks / sort / gather_last / cumsum, categorical and the full `sample` graph.
//! Every op: GPU == CPU bits, plus an oracle written from the contract text. The sort oracle
//! uses a comparator (not the bit key), and the `sample` oracle is a host loop (not the
//! graph), so a mistake shared by both streams cannot hide.

use reference::dtype::Dtype;
use reference::ops;
use reference::rng::Rng;
use rustmlx::random::{self, Key, SamplingParams};
use rustmlx::{Array, Device};
use std::cmp::Ordering;

fn on_both(build: impl Fn(Device) -> Array) -> Vec<u32> {
    let g = build(Device::Gpu).to_bits().unwrap();
    let c = build(Device::Cpu).to_bits().unwrap();
    assert_eq!(g, c, "GPU and CPU streams differ");
    g
}

fn arr(v: &[f32], shape: &[usize], dt: Dtype, d: Device) -> Array {
    Array::from_slice(v, shape, d).unwrap().astype(dt)
}

fn flush(x: f32) -> f32 {
    if x.to_bits() & 0x7f80_0000 == 0 { f32::from_bits(x.to_bits() & 0x8000_0000) } else { x }
}

/// The values a dtype actually stores (what the kernels see after load).
fn stored(v: &[f32], dt: Dtype) -> Vec<f32> {
    v.iter().map(|&x| dt.load(dt.store(x))).collect()
}

/// Values for sort/cumsum/sample edge cases: NaN payloads, ±inf, ±0, subnormals, ties.
fn adversarial(n: usize, seed: u64) -> Vec<f32> {
    let pool: Vec<f32> = [
        0.0,
        -0.0,
        1.0,
        -1.0,
        2.5,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::from_bits(0x7fc0_1234),
        f32::from_bits(0xffc0_0001),
        f32::from_bits(1),
        f32::from_bits(0x8000_0001),
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        3.0e38,
        -3.0e38,
    ]
    .to_vec();
    let mut r = Rng::new(seed);
    (0..n)
        .map(|_| match r.next_u32() % 4 {
            0 => pool[(r.next_u32() as usize) % pool.len()],
            1 => ((r.next_u32() % 5) as f32) - 2.0, // many exact ties
            _ => r.uniform(-8.0, 8.0),
        })
        .collect()
}

// ---- RNG ----------------------------------------------------------------------------------

#[test]
fn random_bits_and_uniform_match_reference_on_both_streams() {
    for (seed, n) in [(0u64, 0usize), (1, 1), (2, 3), (3, 4), (4, 5), (0xdead_beef_0123_4567, 1000), (u64::MAX, 4099)] {
        let key = Key::new(seed);
        let want = reference::random::bits(key.0, n);
        assert_eq!(on_both(|d| random::bits(key, &[n], d).unwrap()), want, "bits n={n}");
        let u = on_both(|d| random::uniform(key, &[n], d).unwrap());
        for (&ub, &b) in u.iter().zip(&want) {
            let v = f32::from_bits(ub);
            assert_eq!(v, ((2 * (b >> 9) + 1) as f64 / (1u64 << 24) as f64) as f32, "uniform construction");
            assert!(v > 0.0 && v < 1.0);
        }
    }
    // multi-dimensional shapes use one row-major counter stream
    let key = Key::new(7).split(3)[2];
    assert_eq!(on_both(|d| random::bits(key, &[3, 5, 7], d).unwrap()), reference::random::bits(key.0, 105));
    // split / fold_in are pure functions of the key
    assert_eq!(Key::new(9).split(4), Key::new(9).split(4));
    assert_ne!(Key::new(9).fold_in(0), Key::new(9).fold_in(1));
}

#[test]
fn gumbel_matches_reference_on_both_streams() {
    let key = Key::new(123);
    let n = 1 << 18;
    let g = on_both(|d| random::gumbel(key, &[n], d).unwrap());
    let want: Vec<u32> = reference::random::bits(key.0, n)
        .into_iter()
        .map(|b| reference::random::gumbel_from_uniform(reference::random::uniform_from_bits(b)).to_bits())
        .collect();
    assert_eq!(g, want);
}

// ---- sort, ranks, gather, cumsum ------------------------------------------------------------

/// The contract's order, as a comparator: flushed values, -0 == +0, NaN after everything.
fn contract_cmp(a: f32, b: f32) -> Ordering {
    let (a, b) = (flush(a), flush(b));
    match (a.is_nan(), b.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        _ => a.partial_cmp(&b).unwrap(),
    }
}

fn oracle_argsort(row: &[f32]) -> Vec<u32> {
    let mut idx: Vec<u32> = (0..row.len() as u32).collect();
    idx.sort_by(|&i, &j| contract_cmp(row[i as usize], row[j as usize])); // stable
    idx
}

#[test]
fn argsort_ranks_and_sort_match_oracle_on_both_streams() {
    let mut r = Rng::new(5);
    for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
        for &n in &[1usize, 2, 3, 7, 255, 256, 257, 1000, 2047, 2048, 2049, 4096, 5000] {
            for (kind, rows) in [(0, 3usize), (1, 2), (2, 1)] {
                let v: Vec<f32> = match kind {
                    0 => adversarial(rows * n, n as u64),
                    1 => (0..rows * n).map(|_| r.uniform(-1.0, 1.0)).collect(),
                    _ => vec![0.5; rows * n], // all equal
                };
                let vals = stored(&v, dt);
                let order = on_both(|d| arr(&v, &[rows, n], dt, d).argsort(-1));
                let ranks = on_both(|d| arr(&v, &[rows, n], dt, d).try_argsort_ranks().unwrap().1);
                let sorted = on_both(|d| arr(&v, &[rows, n], dt, d).sort(-1));
                let bits = arr(&v, &[rows, n], dt, Device::Cpu).to_bits().unwrap();
                for row in 0..rows {
                    let want = oracle_argsort(&vals[row * n..(row + 1) * n]);
                    assert_eq!(&order[row * n..(row + 1) * n], &want[..], "{dt:?} n={n} kind={kind} row={row}");
                    for (j, &i) in want.iter().enumerate() {
                        assert_eq!(ranks[row * n + i as usize], j as u32, "ranks");
                        assert_eq!(sorted[row * n + j], bits[row * n + i as usize], "sort is a bit move");
                    }
                }
            }
        }
    }
}

#[test]
fn argsort_long_rows_and_other_axes() {
    // rows past the threadgroup block: global bitonic steps (vocabulary-sized)
    for (n, rows, seed) in [(70_000usize, 2usize, 1u64), (151_936, 1, 2)] {
        let v = adversarial(rows * n, seed);
        let order = on_both(|d| arr(&v, &[rows, n], Dtype::F32, d).argsort(-1));
        for row in 0..rows {
            assert_eq!(&order[row * n..(row + 1) * n], &oracle_argsort(&v[row * n..(row + 1) * n])[..]);
        }
    }
    // axis 0 of a [5, 3] array: per column
    let v = adversarial(15, 9);
    let got = on_both(|d| arr(&v, &[5, 3], Dtype::F32, d).argsort(0).contiguous());
    for c in 0..3 {
        let col: Vec<f32> = (0..5).map(|i| v[i * 3 + c]).collect();
        let want = oracle_argsort(&col);
        assert_eq!((0..5).map(|i| got[i * 3 + c]).collect::<Vec<_>>(), want);
    }
    // descending = argsort(neg): ties still go to the lower index, NaN still last
    let v = [1.0, f32::NAN, 3.0, 3.0, -0.0, 0.0];
    let got = on_both(|d| arr(&v, &[6], Dtype::F32, d).try_neg().unwrap().argsort(-1));
    assert_eq!(got, vec![2, 3, 0, 4, 5, 1]);
}

#[test]
fn gather_last_matches_oracle_on_both_streams() {
    let mut r = Rng::new(17);
    for dt in [Dtype::F32, Dtype::BF16] {
        for (rows, n, m) in [(1usize, 1usize, 1usize), (3, 10, 4), (2, 300, 700), (4, 5, 0)] {
            let v = adversarial(rows * n, 3);
            let idx: Vec<u32> = (0..rows * m).map(|_| r.next_u32() % (n as u32 + 3)).collect(); // some out of range
            let got = on_both(|d| arr(&v, &[rows, n], dt, d).try_gather_last(&Array::from_indices(&idx, &[rows, m], d).unwrap()).unwrap());
            let bits = arr(&v, &[rows, n], dt, Device::Cpu).to_bits().unwrap();
            let nan = dt.canonical_nan().unwrap();
            for (i, &j) in idx.iter().enumerate() {
                let want = if (j as usize) < n { bits[(i / m) * n + j as usize] } else { nan };
                assert_eq!(got[i], want);
            }
        }
    }
}

#[test]
fn cumsum_matches_sequential_oracle_on_both_streams() {
    let mut r = Rng::new(23);
    for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
        for (rows, n) in [(1usize, 1usize), (3, 17), (2, 1000), (1, 5000)] {
            for adv in [false, true] {
                let v: Vec<f32> = if adv { adversarial(rows * n, n as u64) } else { (0..rows * n).map(|_| r.uniform(-1.0, 1.0)).collect() };
                let vals = stored(&v, dt);
                let got = on_both(|d| arr(&v, &[rows, n], dt, d).cumsum(-1));
                for row in 0..rows {
                    let mut acc = 0.0f32;
                    for j in 0..n {
                        acc = ops::add(acc, vals[row * n + j]);
                        assert_eq!(got[row * n + j], dt.store(acc), "{dt:?} rows={rows} n={n} adv={adv} at {row},{j}");
                    }
                }
            }
        }
    }
    // along axis 0; and -0 alone sums to +0
    let v: Vec<f32> = (0..12).map(|_| r.uniform(-1.0, 1.0)).collect();
    let got = on_both(|d| arr(&v, &[4, 3], Dtype::F32, d).cumsum(0).contiguous());
    for c in 0..3 {
        let mut acc = 0.0f32;
        for i in 0..4 {
            acc = ops::add(acc, v[i * 3 + c]);
            assert_eq!(got[i * 3 + c], acc.to_bits());
        }
    }
    assert_eq!(on_both(|d| arr(&[-0.0], &[1], Dtype::F32, d).cumsum(-1)), vec![0]);
}

// ---- categorical and sample -----------------------------------------------------------------

fn gumbel_host(key: Key, n: usize) -> Vec<f32> {
    reference::random::bits(key.0, n).into_iter().map(|b| reference::random::gumbel_from_uniform(reference::random::uniform_from_bits(b))).collect()
}

/// The `sample` contract as a host loop over one row (`g`: that row's Gumbel noise).
fn oracle_sample(row: &[f32], p: &SamplingParams, g: &[f32]) -> u32 {
    use reference::{elementwise, norm, reduce};
    if p.temperature == 0.0 {
        return reduce::argmax_row_f32(row);
    }
    let v = row.len();
    let x: Vec<f32> = row.iter().map(|&a| ops::div(a, p.temperature)).collect();
    let mut xm = x.clone();
    let k_on = p.top_k >= 1 && p.top_k < v;
    if k_on || p.top_p < 1.0 {
        let neg: Vec<f32> = x.iter().map(|&a| -a).collect();
        let order = oracle_argsort(&neg);
        let mut xs: Vec<f32> = order.iter().map(|&i| x[i as usize]).collect();
        if k_on {
            xs[p.top_k..].fill(f32::NEG_INFINITY);
        }
        if p.top_p < 1.0 {
            let q = norm::softmax_row(&xs);
            let mut c = 0.0f32;
            let mut keep = vec![true; v];
            for j in 1..v {
                c = ops::add(c, q[j - 1]);
                keep[j] = elementwise::compare(rustmlx::CompareOp::Lt, c, p.top_p);
            }
            for j in 0..v {
                if !keep[j] {
                    xs[j] = f32::NEG_INFINITY;
                }
            }
        }
        for (j, &i) in order.iter().enumerate() {
            xm[i as usize] = xs[j];
        }
    }
    let y: Vec<f32> = xm.iter().zip(g).map(|(&a, &b)| ops::add(a, b)).collect();
    reduce::argmax_row_f32(&y)
}

/// Rows of logits for vocabulary size v: random, small-integer ties, all equal, adversarial,
/// all -inf, one finite among -inf, several +inf.
fn logit_rows(v: usize, seed: u64) -> Vec<Vec<f32>> {
    let mut r = Rng::new(seed);
    let mut one = vec![f32::NEG_INFINITY; v];
    one[v / 2] = 0.3;
    let mut infs: Vec<f32> = (0..v).map(|_| r.uniform(-3.0, 3.0)).collect();
    for j in (v / 3..v).step_by(3) {
        infs[j] = f32::INFINITY;
    }
    vec![
        (0..v).map(|_| r.uniform(-5.0, 5.0)).collect(),
        (0..v).map(|_| (r.next_u32() % 3) as f32).collect(),
        vec![1.0; v],
        adversarial(v, seed),
        vec![f32::NEG_INFINITY; v],
        one,
        infs,
    ]
}

#[test]
fn categorical_rules_on_both_streams() {
    let key = Key::new(77);
    let ninf = f32::NEG_INFINITY;
    let cases: [(Vec<f32>, Option<u32>); 5] = [
        (vec![0.0, 1.0, 2.0, f32::INFINITY, 0.0, 0.0, 9.0, f32::INFINITY], Some(3)), // first +inf
        (vec![ninf; 6], Some(0)),                                                   // all -inf
        (vec![0.0, 1.0, f32::NAN, 0.0, 0.0, f32::NAN], Some(2)),                     // first NaN
        (vec![ninf, ninf, ninf, -1.0e30, ninf], Some(3)),                            // the only finite one
        (vec![0.25; 9], None),                                                       // all equal: by the noise
    ];
    for (row, want) in cases {
        let n = row.len();
        let got = on_both(|d| random::categorical(&arr(&row, &[n], Dtype::F32, d), key).unwrap());
        let oracle = oracle_sample(&row, &SamplingParams { temperature: 1.0, top_k: 0, top_p: 1.0 }, &gumbel_host(key, n));
        assert_eq!(got, vec![oracle], "{row:?}");
        if let Some(w) = want {
            assert_eq!(got, vec![w], "{row:?}");
        }
    }
}

#[test]
fn categorical_follows_the_softmax_distribution() {
    // T3 sanity (statistical): 20000 rows of log([0.5, 0.25, 0.125, 0.125]), one draw each
    let rows = 20_000;
    let lp: Vec<f32> = [0.5f32, 0.25, 0.125, 0.125].iter().map(|p| p.ln()).collect();
    let logits: Vec<f32> = (0..rows).flat_map(|_| lp.clone()).collect();
    let got = on_both(|d| random::categorical(&arr(&logits, &[rows, 4], Dtype::F32, d), Key::new(2024)).unwrap());
    let mut counts = [0usize; 4];
    got.iter().for_each(|&t| counts[t as usize] += 1);
    for (c, p) in counts.iter().zip([0.5, 0.25, 0.125, 0.125]) {
        let f = *c as f64 / rows as f64;
        assert!((f - p).abs() < 0.015, "frequencies {counts:?}");
    }
}

#[test]
fn sample_matches_oracle_on_both_streams() {
    for &v in &[1usize, 4, 37, 300] {
        let rows = logit_rows(v, v as u64);
        let flat: Vec<f32> = rows.concat();
        let nr = rows.len();
        for temperature in [1.0e-30f32, 0.7, 1.0e30] {
            for top_k in [0, 1, 2, v.saturating_sub(1), v, v + 5] {
                for top_p in [0.0f32, 0.05, 0.5, 0.9, 1.0] {
                    for seed in [1u64, 2] {
                        let p = SamplingParams { temperature, top_k, top_p };
                        let key = Key::new(seed).fold_in(v as u32);
                        let got = on_both(|d| random::sample(&arr(&flat, &[nr, v], Dtype::F32, d), &p, key).unwrap());
                        let g = gumbel_host(key, nr * v);
                        for (i, row) in rows.iter().enumerate() {
                            let want = oracle_sample(row, &p, &g[i * v..(i + 1) * v]);
                            assert_eq!(got[i], want, "v={v} row={i} {p:?} seed={seed}");
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn sample_identities_and_validation() {
    let v = 50;
    let rows = logit_rows(v, 99);
    let nr = rows.len();
    let flat: Vec<f32> = rows.concat();
    let run = |p: SamplingParams, key: Key| on_both(|d| random::sample(&arr(&flat, &[nr, v], Dtype::BF16, d), &p, key).unwrap());
    let key = Key::new(5);
    let base = SamplingParams { temperature: 0.9, top_k: 0, top_p: 1.0 };
    // filters off == plain categorical of x / T; k = vocab and p = 1 are off
    let plain = on_both(|d| {
        let x = arr(&flat, &[nr, v], Dtype::BF16, d).astype(Dtype::F32);
        random::categorical(&x.binary(&Array::scalar(0.9, d).unwrap(), rustmlx::BinaryOp::Div), key).unwrap()
    });
    assert_eq!(run(base, key), plain);
    assert_eq!(run(SamplingParams { top_k: v, ..base }, key), plain);
    // p = 0 keeps exactly the top token, as k = 1 does
    assert_eq!(run(SamplingParams { top_p: 0.0, ..base }, key), run(SamplingParams { top_k: 1, ..base }, key));
    // temperature 0 is greedy argmax, whatever the key
    let greedy = on_both(|d| arr(&flat, &[nr, v], Dtype::BF16, d).astype(Dtype::F32).argmax(-1));
    assert_eq!(run(SamplingParams::default(), key), greedy);
    assert_eq!(run(SamplingParams { top_k: 3, top_p: 0.5, ..SamplingParams::default() }, Key::new(6)), greedy);
    // the same key gives the same tokens; different keys differ somewhere
    let p = SamplingParams { temperature: 1.0, top_k: 20, top_p: 0.95 };
    assert_eq!(run(p, key), run(p, key));
    assert!((0..8).any(|s| run(p, Key::new(s)) != run(p, key)));
    // invalid parameters are errors
    let x = arr(&flat, &[nr, v], Dtype::F32, Device::Cpu);
    for bad in [
        SamplingParams { temperature: -1.0, ..base },
        SamplingParams { temperature: f32::NAN, ..base },
        SamplingParams { temperature: f32::INFINITY, ..base },
        SamplingParams { top_p: 1.5, ..base },
        SamplingParams { top_p: f32::NAN, ..base },
        SamplingParams { top_p: -0.1, ..base },
    ] {
        assert!(random::sample(&x, &bad, key).is_err(), "{bad:?}");
    }
    assert!(random::sample(&Array::from_slice(&[], &[0], Device::Cpu).unwrap(), &base, key).is_err());
}
