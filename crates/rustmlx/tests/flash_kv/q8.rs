use super::*;

// ---- flash + 8-bit quantised cache --------------------------------------------------------

/// Dequantisation mutations (the oracle's own dequantiser, written from the contract text).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Deq {
    Exact,
    /// Scale and bias swapped.
    SwapScaleBias,
    /// s * q + b with two roundings instead of one fma.
    MulAdd,
    /// The fma kept in f32 (no rounding to the dtype).
    NoDtypeRound,
    /// Group index of a 32-value group for a 64-value one.
    Group32,
}

/// Value k of a packed 8-bit row: R(fma(s, q, b)), the group's (s, b) as dtype values.
fn dequant(row: &[u32], k: usize, d: usize, group: usize, dt: Dtype, mu: Deq) -> f32 {
    let q = ((row[k / 4] >> (8 * (k % 4))) & 255) as f32;
    let g = if mu == Deq::Group32 { k / 32 % (d / group) } else { k / group };
    let vw = d / 4;
    let (s, b) = if dt.size() == 4 { (dt.load(row[vw + 2 * g]), dt.load(row[vw + 2 * g + 1])) } else { (dt.load(row[vw + g] & 0xffff), dt.load(row[vw + g] >> 16)) };
    let (s, b) = if mu == Deq::SwapScaleBias { (b, s) } else { (s, b) };
    match mu {
        Deq::MulAdd => r_(dt, add(mul(s, q), b)),
        Deq::NoDtypeRound => fma(s, q, b),
        _ => r_(dt, fma(s, q, b)),
    }
}

/// A full 8-bit cache: random rows of positions 0..=last quantised (`reference::kvcache`, the
/// cache's writer), the packed stores (with 5 spare rows of garbage), and the oracle's
/// dequantised rows under `mu`.
pub(super) struct Q8 {
    pub(super) k: Vec<Vec<Vec<u32>>>, // [hkv][row][words]
    pub(super) v: Vec<Vec<Vec<u32>>>,
    pub(super) q: Vec<f32>,
}

pub(super) fn fill_q8(c: &Case, group: u32, p0: usize, tq: usize, seed: u64, edit: impl Fn(usize, usize, &mut [f32])) -> Q8 {
    let mut r = Rng::new(seed);
    let qz = KvQuant { bits: 8, group };
    let rows = p0 + tq + 5;
    let mut store = |which: usize| -> Vec<Vec<Vec<u32>>> {
        (0..c.hkv)
            .map(|hk| {
                (0..rows)
                    .map(|j| {
                        let mut x: Vec<f32> = (0..c.d).map(|_| r_(c.dt, r.uniform(-1.5, 1.5))).collect();
                        edit(which * 1000 + hk, j, &mut x);
                        reference::kvcache::quantize_row(&x, qz, c.dt)
                    })
                    .collect()
            })
            .collect()
    };
    let (k, v) = (store(0), store(1));
    let q = (0..c.h * tq * c.d).map(|_| r_(c.dt, r.uniform(-1.5, 1.5))).collect();
    Q8 { k, v, q }
}

pub(super) fn q8_store(x: &[Vec<Vec<u32>>], dev: Device) -> Array {
    let flat: Vec<u32> = x.iter().flatten().flatten().copied().collect();
    Array::from_indices(&flat, &[1, x.len(), x[0].len(), x[0][0].len()], dev).unwrap()
}

pub(super) fn q8_oracle(c: &Case, group: u32, x: &Q8, p0: usize, tq: usize, deq: Deq, mu: Mutant) -> Vec<u32> {
    let dq = |st: &Vec<Vec<u32>>| -> Vec<Vec<f32>> { st.iter().map(|row| (0..c.d).map(|k| dequant(row, k, c.d, group as usize, c.dt, deq)).collect()).collect() };
    let (kd, vd): (Vec<_>, Vec<_>) = (x.k.iter().map(dq).collect(), x.v.iter().map(dq).collect());
    let mut y = vec![];
    for hh in 0..c.h {
        let hk = hh / (c.h / c.hkv);
        for i in 0..tq {
            let o = oracle_row(&x.q[(hh * tq + i) * c.d..][..c.d], &kd[hk], &vd[hk], p0 + i, p0 + tq, c.lay, scale_of(c), c.dt, mu);
            y.extend(o.into_iter().map(|v| c.dt.store(v)));
        }
    }
    y
}

pub(super) fn q8_flash(c: &Case, group: u32, x: &Q8, p0: usize, tq: usize, dev: Device) -> Vec<u32> {
    let q = Array::from_slice(&x.q, &[1, c.h, tq, c.d], dev).unwrap().astype(c.dt);
    let qz = Some(KvQuant { bits: 8, group });
    Array::try_kv_attention_with(&q, &q8_store(&x.k, dev), &q8_store(&x.v, dev), scale_of(c), p0 as u32, c.lay, qz, AttnImpl::Flash).unwrap().to_bits().unwrap()
}

/// Flash over the 8-bit cache == the oracle over its dequantised rows == "dequantise, then
/// flash" (`kv_dequantize`, then `flash_attention` with the causal mask), both streams, decode
/// and prefill schedules, every dtype, groups 32 and 64, D 64 .. 256, GQA/MQA.
#[test]
fn flash_q8_is_flash_over_the_dequantised_rows() {
    let _g = serial();
    let cases = [(0usize, 1usize), (31, 3), (127, 4), (200, 17), (1000, 1), (1000, 40), (2000, 4)];
    let heads = [(8usize, 2usize, 64usize), (4, 4, 128), (8, 1, 256), (2, 1, 32)];
    for (ci, &(p0, tq)) in cases.iter().enumerate() {
        let (h, hkv, d) = heads[ci % heads.len()];
        for dt in [Dtype::BF16, Dtype::F16, Dtype::F32] {
            for group in [32u32, 64] {
                if d % group as usize != 0 {
                    continue;
                }
                let c = Case { h, hkv, d, lay: KvLayout::FULL, dt };
                let x = fill_q8(&c, group, p0, tq, (ci * 10 + group as usize) as u64, |_, _, _| {});
                let want = q8_oracle(&c, group, &x, p0, tq, Deq::Exact, Mutant::None);
                for dev in [Device::Gpu, Device::Cpu] {
                    let got = q8_flash(&c, group, &x, p0, tq, dev);
                    assert!(got == want, "{dev:?} != oracle: {c:?} G {group} p0 {p0} tq {tq}");
                    let qz = KvQuant { bits: 8, group };
                    let deq = |st: &[Vec<Vec<u32>>]| Array::try_kv_dequantize(&q8_store(st, dev), d, qz, dt).unwrap().try_slice(2, 0, p0 + tq).unwrap();
                    let q = Array::from_slice(&x.q, &[1, h, tq, d], dev).unwrap().astype(dt);
                    let then = Array::flash_attention(&q, &deq(&x.k), &deq(&x.v), scale_of(&c), AttnMask::Causal { offset: p0 as u32, window: 0 });
                    assert!(then.to_bits().unwrap() == got, "{dev:?}: != dequantise then flash: {c:?} G {group} p0 {p0} tq {tq}");
                }
            }
        }
    }
}

/// Visible keys only: a poisoned group (NaN parameters) in the call's last token reaches only
/// the last row (prefill and decode schedules); a poisoned visible key makes its rows NaN; a
/// multi-row call's rows == single-row calls; the dequantisation mutants and chained trailing
/// keys are detected.
#[test]
fn flash_q8_visible_keys_poison_and_mutants() {
    let _g = serial();
    let c = Case { h: 4, hkv: 2, d: 128, lay: KvLayout::FULL, dt: Dtype::BF16 };
    for (p0, tq) in [(296, 24), (316, 4)] {
        let last = p0 + tq - 1;
        let clean = fill_q8(&c, 64, p0, tq, 5, |_, _, _| {});
        let want = q8_oracle(&c, 64, &clean, p0, tq, Deq::Exact, Mutant::None);
        // the last token's v: NaN in dims 0..63 (its group is poisoned)
        let x = fill_q8(&c, 64, p0, tq, 5, |w, j, row| {
            if w >= 1000 && j == last {
                row[3] = f32::NAN;
            }
        });
        let got = q8_flash(&c, 64, &x, p0, tq, Device::Gpu);
        assert_eq!(got, q8_oracle(&c, 64, &x, p0, tq, Deq::Exact, Mutant::None));
        assert_eq!(got, q8_flash(&c, 64, &x, p0, tq, Device::Cpu));
        for hh in 0..c.h {
            for i in 0..tq {
                let (row, base) = (&got[(hh * tq + i) * c.d..][..c.d], &want[(hh * tq + i) * c.d..][..c.d]);
                if i + 1 < tq {
                    assert_eq!(row, base, "row {i} sees a later key");
                } else {
                    assert!(row[..64].iter().all(|&b| Dtype::BF16.load(b).is_nan()) && row[64..] == base[64..], "the last row");
                }
            }
        }
        assert_ne!(got, q8_oracle(&c, 64, &x, p0, tq, Deq::Exact, Mutant::ChainGap), "chained trailing keys not detected");
        // decode rows == prefill rows
        for i in [0, tq / 2, tq - 1] {
            let q1: Vec<f32> = (0..c.h).flat_map(|hh| x.q[(hh * tq + i) * c.d..][..c.d].to_vec()).collect();
            let one = Q8 { q: q1, k: x.k.clone(), v: x.v.clone() };
            let r1 = q8_flash(&c, 64, &one, p0 + i, 1, Device::Gpu);
            for hh in 0..c.h {
                assert_eq!(r1[hh * c.d..][..c.d], got[(hh * tq + i) * c.d..][..c.d], "row {i} head {hh}");
            }
        }
    }
    // a poisoned key in position 7 (every row sees it): KV head 0's rows NaN
    let x = fill_q8(&c, 64, 100, 4, 6, |w, j, row| {
        if w == 0 && j == 7 {
            row[70] = f32::INFINITY;
        }
    });
    let got = q8_flash(&c, 64, &x, 100, 4, Device::Gpu);
    assert!(got[..2 * 4 * c.d].iter().all(|&b| Dtype::BF16.load(b).is_nan()) && got[2 * 4 * c.d..].iter().all(|&b| Dtype::BF16.load(b).is_finite()));
    // the flash tile mutants over the 8-bit cache (f32 rows): each changes the bits of each call
    // (decode of 1 and 4 rows, prefill of 17 rows, over many segments)
    let c32 = Case { dt: Dtype::F32, ..c };
    let tiles = [Mutant::ReverseBlocks, Mutant::Block(16), Mutant::Block(64), Mutant::Segment(256), Mutant::RescaleAfterChain, Mutant::UnfusedRescale];
    let mut missed = vec![];
    for (p0, tq) in [(1000, 1), (1000, 17), (700, 4)] {
        let x = fill_q8(&c32, 64, p0, tq, 9, |_, _, _| {});
        let got = q8_flash(&c32, 64, &x, p0, tq, Device::Gpu);
        assert_eq!(got, q8_oracle(&c32, 64, &x, p0, tq, Deq::Exact, Mutant::None));
        for &mu in &tiles {
            if got == q8_oracle(&c32, 64, &x, p0, tq, Deq::Exact, mu) {
                missed.push(format!("{mu:?} on p0 {p0} tq {tq}"));
            }
        }
    }
    assert!(missed.is_empty(), "q8 tile mutants not detected: {missed:?}");
    // dequantisation mutants (bf16 and f32 rows, group 64)
    for dt in [Dtype::BF16, Dtype::F32] {
        let c = Case { dt, ..c };
        let x = fill_q8(&c, 64, 300, 1, 8, |_, _, _| {});
        let got = q8_flash(&c, 64, &x, 300, 1, Device::Gpu);
        assert_eq!(got, q8_oracle(&c, 64, &x, 300, 1, Deq::Exact, Mutant::None));
        for mu in [Deq::SwapScaleBias, Deq::MulAdd, Deq::NoDtypeRound, Deq::Group32] {
            // equivalent mutants: the f32 rounding is the identity; a 16-bit scale times an
            // 8-bit code is exact in f32 (at most 19 significant bits), so mul + add == fma
            if (dt == Dtype::F32 && mu == Deq::NoDtypeRound) || (dt != Dtype::F32 && mu == Deq::MulAdd) {
                continue;
            }
            assert_ne!(got, q8_oracle(&c, 64, &x, 300, 1, mu, Mutant::None), "{dt:?} {mu:?} not detected");
        }
    }
}
