use super::*;
use super::q8::q8_store;

// ---- head dims above 256 (docs/FP_CONTRACT_FLASH_KV.md "Head dims above 256") -------------

/// Flash + window (+ sinks) at D 300, 384 and 512: GPU == CPU == the oracle, decode (DC 4,
/// up to 8 rows per GQA group) and prefill (8-row tiles of one 128-key chunk per segment),
/// rings wrapped many times, every dtype; the S = 0 cross-oracle (`flash_attention` with a
/// window mask over the unevicted keys) at D 512.
#[test]
fn wide_flash_window_equals_the_oracle_on_both_streams() {
    let _g = serial();
    let cases = [
        (lay(0, 37, 53), 1000, 1, (8usize, 1usize, 512usize)),
        (lay(5, 37, 53), 700, 17, (4, 2, 512)),
        (lay(33, 127, 160), 640, 4, (4, 1, 384)),
        (lay(133, 129, 170), 2000, 40, (2, 1, 512)),
        (lay(31, 33, 0), 300, 20, (4, 4, 300)),
        (lay(3, 1, 9), 500, 9, (8, 2, 512)),
    ];
    for (i, &(l, p0, tq, (h, hkv, d))) in cases.iter().enumerate() {
        for dt in [Dtype::BF16, Dtype::F16, Dtype::F32] {
            let c = Case { h, hkv, d, lay: l, dt };
            check(&c, &fill(&c, p0, tq, 1.5, 3000 + i as u64), p0, tq);
        }
    }
    for (l, p0, tq) in [(lay(0, 37, 53), 1000, 1), (lay(0, 100, 0), 260, 19)] {
        let c = Case { h: 4, hkv: 2, d: 512, lay: l, dt: Dtype::BF16 };
        let x = fill(&c, p0, tq, 1.5, 31);
        let got = check(&c, &x, p0, tq);
        for dev in [Device::Gpu, Device::Cpu] {
            let q = Array::from_slice(&x.q, &[1, c.h, tq, c.d], dev).unwrap().astype(c.dt);
            let want = Array::flash_attention(&q, &arr(&x.hist_k, &c, dev), &arr(&x.hist_v, &c, dev), scale_of(&c), AttnMask::Causal { offset: p0 as u32, window: l.window });
            assert!(want.to_bits().unwrap() == got, "{dev:?} {l:?} p0 {p0} tq {tq}");
        }
    }
}

/// The oracle's tile and window mutants each differ from the GPU at D 512 (decode and prefill).
#[test]
fn wide_window_mutants_are_detected() {
    let _g = serial();
    let mutants = [
        Mutant::LogicalBlocks,
        Mutant::DropSink,
        Mutant::ExtraSink,
        Mutant::WindowOffByOne,
        Mutant::WindowShort,
        Mutant::ReverseBlocks,
        Mutant::Block(16),
        Mutant::Block(64),
        Mutant::Segment(256),
        Mutant::RescaleAfterChain,
        Mutant::UnfusedRescale,
        Mutant::WindowFirst,
        Mutant::RingNoSinkOffset,
    ];
    let mut caught = vec![false; mutants.len()];
    for (l, p0, tq) in [(lay(5, 300, 330), 1000, 1), (lay(33, 200, 260), 700, 17), (lay(3, 37, 53), 400, 4)] {
        let c = Case { h: 4, hkv: 1, d: 512, lay: l, dt: Dtype::F32 };
        let x = fill(&c, p0, tq, 1.5, 41);
        let got = check(&c, &x, p0, tq);
        for (k, &mu) in mutants.iter().enumerate() {
            caught[k] |= oracle(&c, &x, p0, tq, mu) != got;
        }
    }
    let missed: Vec<_> = mutants.iter().zip(&caught).filter(|(_, hit)| !**hit).map(|(mu, _)| mu).collect();
    assert!(missed.is_empty(), "not detected at D 512: {missed:?}");
}

/// Flash over an 8-bit cache at D 512: == the oracle over the dequantised rows == "dequantise,
/// then flash", both streams, decode and prefill, every dtype, groups 32 and 64; the
/// dequantisation mutants detected.
#[test]
fn wide_flash_q8_is_flash_over_the_dequantised_rows() {
    let _g = serial();
    for (ci, &(p0, tq, h, hkv)) in [(0usize, 1usize, 4usize, 1usize), (300, 4, 8, 2), (500, 17, 4, 2), (130, 33, 2, 1)].iter().enumerate() {
        let d = 512;
        for dt in [Dtype::BF16, Dtype::F16, Dtype::F32] {
            for group in [32u32, 64] {
                let c = Case { h, hkv, d, lay: KvLayout::FULL, dt };
                let x = fill_q8(&c, group, p0, tq, 3100 + (ci * 10) as u64 + u64::from(group), |_, _, _| {});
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
                // (p0 0: one key, whose output is v rounded at the store: NoDtypeRound equivalent)
                if dt == Dtype::BF16 && group == 64 && p0 > 0 {
                    for mu in [Deq::SwapScaleBias, Deq::NoDtypeRound, Deq::Group32] {
                        assert_ne!(want, q8_oracle(&c, group, &x, p0, tq, mu, Mutant::None), "{mu:?} not detected at D 512");
                    }
                }
            }
        }
    }
}
