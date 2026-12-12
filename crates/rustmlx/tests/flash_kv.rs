#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Flash attention over the KV cache modes (docs/FP_CONTRACT_FLASH_KV.md).
//! - flash + window (+ sinks): GPU == CPU == an independent hand-written oracle of the pinned
//!   definition (blocks and segments over absolute positions, key j visible iff j in V(p)),
//!   reading keys through the ring with the ring wrapped many times, at sink/window/gap
//!   boundaries that straddle blocks and segments, decode and prefill schedules, GQA/MQA,
//!   f32/f16/bf16; cross-oracles: S = 0 == `flash_attention` with a window mask over the
//!   unevicted keys, a window covering every position == flash over the full cache; decode rows
//!   == prefill rows; inf/NaN in gap, evicted and later keys never reach a row; mutants of the
//!   oracle (block layout, sinks, window edge, combine order, gap chains, ring map) detected;
//! - models: GPU == CPU and chunked == one-shot == token-by-token decode in flash window mode.
//!
//! One test turns on a process-wide schedule knob (`flash_every_segment_for_tests`), so the
//! tests here run one at a time.

use reference::dtype::Dtype;
use reference::math::exp_f32;
use reference::ops::{add, div, fma, mul, sub};
use reference::rng::Rng;
use rustmlx::kvcache::{KvCacheConfig, KvLayout, KvQuant};
use rustmlx::{Array, AttnImpl, AttnMask, Device};
use std::sync::Mutex;

static SERIAL: Mutex<()> = Mutex::new(());
fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

fn r_(dt: Dtype, x: f32) -> f32 {
    dt.load(dt.store(x))
}

/// Oracle mutations: each must be detected.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Mutant {
    None,
    /// Blocks and segments laid over the logical sequence of visible keys.
    LogicalBlocks,
    /// A block holding sink and non-sink positions processed as two blocks.
    SplitGap,
    /// The last sink dropped.
    DropSink,
    /// One sink too many (j <= S).
    ExtraSink,
    /// Window edge off by one: p - j <= W.
    WindowOffByOne,
    /// Window one key short: p - j < W - 1.
    WindowShort,
    /// Blocks and segments processed in descending order.
    ReverseBlocks,
    /// Block size 16 / 64 instead of 32.
    Block(usize),
    /// Segment size 256 instead of 128.
    Segment(usize),
    /// o = fma(o, a, chain from +0) instead of the chain starting at o * a.
    RescaleAfterChain,
    /// l = l * a + sum (two roundings) instead of fma(l, a, sum).
    UnfusedRescale,
    /// Segments without sinks combined before the sink segments.
    WindowFirst,
    /// Chain steps for the invisible keys of a processed block (fma(+0, v, acc)).
    ChainGap,
    /// Ring rows without the sink offset: position j at row j mod R.
    RingNoSinkOffset,
}

/// A layout's map, or the mutated one.
fn row_of(lay: KvLayout, j: usize, mu: Mutant) -> usize {
    let (s, r) = (lay.sinks as usize, lay.ring as usize);
    match () {
        _ if r == 0 || j < s => j,
        _ if mu == Mutant::RingNoSinkOffset => j % r,
        _ => s + (j - s) % r,
    }
}

/// Independent oracle of docs/FP_CONTRACT_FLASH_KV.md "Flash + window", written from the text:
/// straight loops over positions, the butterflies as halving pairwise reductions. `k`, `v`:
/// one KV head's store rows ([rows][d], dequantised for a quantised cache), read through the
/// layout's map. Blocks run over positions `0 .. tk` (the call's keys, tk > p): the positions
/// after p are masked keys, so any tk gives the same bits (the contract's "trailing keys").
#[allow(clippy::too_many_arguments)]
fn oracle_row(q: &[f32], k: &[Vec<f32>], v: &[Vec<f32>], p: usize, tk: usize, lay: KvLayout, scale: f32, dt: Dtype, mu: Mutant) -> Vec<f32> {
    let d = q.len();
    let (s, w) = (lay.sinks as usize, lay.window as usize);
    let s_eff = match mu {
        Mutant::DropSink => s.saturating_sub(1),
        Mutant::ExtraSink => s + 1,
        _ => s,
    };
    let w_eff = match mu {
        Mutant::WindowOffByOne => w + 1,
        Mutant::WindowShort => w.saturating_sub(1).max(1),
        _ => w,
    };
    let vis = |j: usize| j <= p && (j < s_eff || w == 0 || p - j < w_eff);
    let bsz = if let Mutant::Block(b) = mu { b } else { 32 };
    let ssz = if let Mutant::Segment(g) = mu { g } else { 128 };
    let flush = |x: f32| if x.is_subnormal() { 0.0f32.copysign(x) } else { x };
    let max = |a: f32, b: f32| -> f32 {
        if a.is_nan() || b.is_nan() {
            f32::NAN
        } else if b > a || (b == a && a.is_sign_negative()) {
            b
        } else {
            a
        }
    };
    let pairwise = |mut x: Vec<f32>, f: &dyn Fn(f32, f32) -> f32| -> f32 {
        let mut off = x.len() / 2;
        while off >= 1 {
            for l in 0..off {
                x[l] = f(x[l], x[l + off]);
            }
            off /= 2;
        }
        x[0]
    };
    let scale_t = r_(dt, scale);
    let kr = |j: usize| &k[row_of(lay, j, mu)];
    let vr = |j: usize| &v[row_of(lay, j, mu)];
    let score = |j: usize| -> f32 {
        let mut acc = 0.0f32;
        for (&qd, &kd) in q.iter().zip(kr(j)) {
            acc = fma(qd, kd, acc);
        }
        flush(r_(dt, add(r_(dt, mul(r_(dt, acc), scale_t)), 0.0)))
    };
    // slots: positions 0..=p (the pinned layout), or the visible positions only (mutant)
    let slots: Vec<usize> = if mu == Mutant::LogicalBlocks { (0..=p).filter(|&j| vis(j)).collect() } else { (0..tk.max(p + 1)).collect() };
    let sc: Vec<f32> = slots.iter().map(|&j| if vis(j) { score(j) } else { f32::NEG_INFINITY }).collect();
    let mut segs: Vec<Vec<usize>> = (0..slots.len().div_ceil(ssz)).map(|g| (g * ssz..((g + 1) * ssz).min(slots.len())).collect()).collect();
    if mu == Mutant::ReverseBlocks {
        segs.reverse();
    }
    if mu == Mutant::WindowFirst {
        let (a, b): (Vec<_>, Vec<_>) = segs.into_iter().partition(|sg| sg.iter().all(|&i| slots[i] >= s));
        segs = a.into_iter().chain(b).collect();
    }
    let (mut big_m, mut big_l, mut big_o) = (f32::NEG_INFINITY, 0.0f32, vec![0.0f32; d]);
    for sg in segs {
        let (mut m, mut l, mut o) = (f32::NEG_INFINITY, 0.0f32, vec![0.0f32; d]);
        let mut blocks: Vec<Vec<usize>> = sg.chunks(bsz).map(|c| c.to_vec()).collect();
        if mu == Mutant::ReverseBlocks {
            blocks.reverse();
        }
        if mu == Mutant::SplitGap {
            blocks = blocks
                .into_iter()
                .flat_map(|b| {
                    let (lo, hi): (Vec<_>, Vec<_>) = b.into_iter().partition(|&i| slots[i] < s);
                    [lo, hi].into_iter().filter(|x| !x.is_empty())
                })
                .collect();
        }
        for blk in blocks {
            let mut lanes: Vec<f32> = blk.iter().map(|&i| sc[i]).collect();
            lanes.resize(bsz, f32::NEG_INFINITY);
            let mb = pairwise(lanes, &max);
            if mb == f32::NEG_INFINITY {
                continue;
            }
            let mn = max(m, mb);
            let a = exp_f32(sub(m, mn));
            let pj: Vec<f32> = blk.iter().map(|&i| exp_f32(sub(sc[i], mn))).collect();
            let mut lanes = pj.clone();
            lanes.resize(bsz, 0.0);
            let sum = pairwise(lanes, &add);
            l = if mu == Mutant::UnfusedRescale { add(mul(l, a), sum) } else { fma(l, a, sum) };
            for (dd, od) in o.iter_mut().enumerate() {
                let mut c = if mu == Mutant::RescaleAfterChain { 0.0 } else { mul(*od, a) };
                for (n, &i) in blk.iter().enumerate() {
                    if vis(slots[i]) || mu == Mutant::ChainGap {
                        c = fma(pj[n], vr(slots[i])[dd], c);
                    }
                }
                *od = if mu == Mutant::RescaleAfterChain { fma(*od, a, c) } else { c };
            }
            m = mn;
        }
        if m == f32::NEG_INFINITY {
            continue;
        }
        let mn = max(big_m, m);
        let (a, cf) = (exp_f32(sub(big_m, mn)), exp_f32(sub(m, mn)));
        big_l = fma(big_l, a, mul(l, cf));
        for (bo, &x) in big_o.iter_mut().zip(&o) {
            *bo = fma(*bo, a, mul(x, cf));
        }
        big_m = mn;
    }
    big_o.iter().map(|&x| div(x, big_l)).collect()
}

#[derive(Clone, Copy, Debug)]
struct Case {
    h: usize,
    hkv: usize,
    d: usize,
    lay: KvLayout,
    dt: Dtype,
}

const fn lay(sinks: u32, window: u32, ring: u32) -> KvLayout {
    KvLayout { sinks, window, ring }
}

/// History of positions 0..=last (random, `amp`), and the stores after writing every position
/// through the map (the ring keeps the latest): [hkv][rows][d] values of the dtype.
struct Data {
    hist_k: Vec<Vec<Vec<f32>>>,
    hist_v: Vec<Vec<Vec<f32>>>,
    k: Vec<Vec<Vec<f32>>>,
    v: Vec<Vec<Vec<f32>>>,
    q: Vec<f32>,
}

fn rows(c: &Case, last: usize) -> usize {
    let (s, r) = (c.lay.sinks as usize, c.lay.ring as usize);
    if r == 0 { last + 1 } else { (last + 1).min(s + r) }
}

fn fill(c: &Case, p0: usize, tq: usize, amp: f32, seed: u64) -> Data {
    let mut r = Rng::new(seed);
    let last = p0 + tq - 1;
    let n = rows(c, last);
    let mut rand = |len: usize| -> Vec<f32> { (0..len).map(|_| r_(c.dt, r.uniform(-amp, amp))).collect() };
    let hist_k: Vec<Vec<Vec<f32>>> = (0..c.hkv).map(|_| (0..=last).map(|_| rand(c.d)).collect()).collect();
    let hist_v: Vec<Vec<Vec<f32>>> = (0..c.hkv).map(|_| (0..=last).map(|_| rand(c.d)).collect()).collect();
    let q = rand(c.h * tq * c.d);
    let write = |hist: &Vec<Vec<Vec<f32>>>| -> Vec<Vec<Vec<f32>>> {
        hist.iter()
            .map(|hh| {
                let mut st = vec![vec![0.0f32; c.d]; n];
                for (j, x) in hh.iter().enumerate() {
                    st[c.lay.row(j)] = x.clone();
                }
                st
            })
            .collect()
    };
    let (k, v) = (write(&hist_k), write(&hist_v));
    Data { hist_k, hist_v, k, v, q }
}

fn arr(x: &[Vec<Vec<f32>>], c: &Case, dev: Device) -> Array {
    let flat: Vec<f32> = x.iter().flatten().flatten().copied().collect();
    Array::from_slice(&flat, &[1, c.hkv, x[0].len(), c.d], dev).unwrap().astype(c.dt)
}

fn scale_of(c: &Case) -> f32 {
    1.0 / (c.d as f32).sqrt()
}

/// The oracle's stored bits for query rows p0 .. p0 + tq (all heads), output [1, H, tq, D].
fn oracle(c: &Case, x: &Data, p0: usize, tq: usize, mu: Mutant) -> Vec<u32> {
    let mut y = vec![];
    for hh in 0..c.h {
        let hk = hh / (c.h / c.hkv);
        for i in 0..tq {
            let o = oracle_row(&x.q[(hh * tq + i) * c.d..][..c.d], &x.k[hk], &x.v[hk], p0 + i, p0 + tq, c.lay, scale_of(c), c.dt, mu);
            y.extend(o.into_iter().map(|v| c.dt.store(v)));
        }
    }
    y
}

fn flash_kv(c: &Case, x: &Data, p0: usize, tq: usize, dev: Device) -> Vec<u32> {
    let q = Array::from_slice(&x.q, &[1, c.h, tq, c.d], dev).unwrap().astype(c.dt);
    Array::try_kv_attention_with(&q, &arr(&x.k, c, dev), &arr(&x.v, c, dev), scale_of(c), p0 as u32, c.lay, None, AttnImpl::Flash).unwrap().to_bits().unwrap()
}

/// GPU == CPU == oracle; returns the bits.
fn check(c: &Case, x: &Data, p0: usize, tq: usize) -> Vec<u32> {
    let want = oracle(c, x, p0, tq, Mutant::None);
    for dev in [Device::Gpu, Device::Cpu] {
        let got = flash_kv(c, x, p0, tq, dev);
        assert!(got == want, "{dev:?} != oracle: {c:?} p0 {p0} tq {tq}");
    }
    want
}

/// (layout, p0, query-row counts): rings wrapped many times, gaps straddling blocks and
/// segments, sinks on and off the 32/128 grid, windows of 1 .. 129 keys.
fn layouts() -> Vec<(KvLayout, usize, Vec<usize>)> {
    vec![
        (lay(0, 37, 53), 1000, vec![1, 3, 17]),
        (lay(5, 37, 53), 700, vec![1, 4, 17]),
        (lay(5, 30, 0), 40, vec![1, 2, 6]), // block 0 holds sinks, gap and window keys
        (lay(31, 33, 0), 300, vec![2, 20]),
        (lay(32, 128, 200), 5000, vec![1, 8]),
        (lay(33, 127, 160), 640, vec![1, 33]),
        (lay(133, 129, 170), 2000, vec![1, 4, 40]), // sink segments 0..1, the window from 14
        (lay(1, 1, 1), 77, vec![1]),
        (lay(3, 1, 9), 500, vec![1, 9]),
        (lay(0, 500, 0), 100, vec![1, 30]), // window covers every position
    ]
}

#[test]
fn flash_window_equals_the_oracle_on_both_streams() {
    let _g = serial();
    let heads = [(8usize, 2usize, 64usize), (4, 4, 128), (8, 1, 256), (2, 1, 32)];
    let mut n = 0;
    for (li, (l, p0, tqs)) in layouts().into_iter().enumerate() {
        for &tq in &tqs {
            let (h, hkv, d) = heads[(li + tq) % heads.len()];
            for dt in [Dtype::BF16, Dtype::F16, Dtype::F32] {
                let c = Case { h, hkv, d, lay: l, dt };
                let x = fill(&c, p0, tq, 1.5, (li * 100 + tq) as u64);
                check(&c, &x, p0, tq);
                n += 1;
            }
        }
    }
    assert!(n > 60);
}

/// S = 0: flash + window over the ring cache == `flash_attention` with a window mask over the
/// unevicted keys (absolute-position blocks); a window covering every position == flash over
/// the full cache. Bit for bit, decode and prefill rows, both streams.
#[test]
fn cross_oracles_flash_with_a_window_mask_and_the_full_cache() {
    let _g = serial();
    for (l, p0, tq) in [(lay(0, 37, 53), 1000, 1), (lay(0, 37, 53), 1000, 17), (lay(0, 100, 0), 260, 9), (lay(0, 1000, 0), 300, 1), (lay(0, 1000, 0), 300, 40)] {
        let c = Case { h: 8, hkv: 2, d: 64, lay: l, dt: Dtype::BF16 };
        let x = fill(&c, p0, tq, 1.5, 7);
        let got = check(&c, &x, p0, tq);
        let w = if l.window as usize >= p0 + tq { 0 } else { l.window };
        for dev in [Device::Gpu, Device::Cpu] {
            let q = Array::from_slice(&x.q, &[1, c.h, tq, c.d], dev).unwrap().astype(c.dt);
            let want = Array::flash_attention(&q, &arr(&x.hist_k, &c, dev), &arr(&x.hist_v, &c, dev), scale_of(&c), AttnMask::Causal { offset: p0 as u32, window: w });
            assert!(want.to_bits().unwrap() == got, "{dev:?} {l:?} p0 {p0} tq {tq}");
        }
    }
}

/// The ring wrapped many times: 2500 decode steps (S 5, W 37, R 53: the ring wraps every 53
/// positions), the store written one position per step through the map, every step's row
/// GPU == CPU == the oracle over the positions it sees.
#[test]
fn long_ring_wrap_every_decode_step() {
    let _g = serial();
    let c = Case { h: 2, hkv: 1, d: 32, lay: lay(5, 37, 53), dt: Dtype::BF16 };
    let mut r = Rng::new(31);
    let rows = 5 + 53;
    let mut rand = |n: usize| -> Vec<f32> { (0..n).map(|_| r_(c.dt, r.uniform(-1.5, 1.5))).collect() };
    let mut x = Data { hist_k: vec![], hist_v: vec![], k: vec![vec![vec![0.0; c.d]; rows]], v: vec![vec![vec![0.0; c.d]; rows]], q: vec![] };
    for p in 0..2500 {
        let row = c.lay.row(p);
        x.k[0][row] = rand(c.d);
        x.v[0][row] = rand(c.d);
        x.q = rand(c.h * c.d);
        let want = oracle(&c, &x, p, 1, Mutant::None);
        assert!(flash_kv(&c, &x, p, 1, Device::Gpu) == want, "GPU, position {p}");
        if p % 5 == 0 {
            assert!(flash_kv(&c, &x, p, 1, Device::Cpu) == want, "CPU, position {p}");
        }
    }
}

/// The segment rule: running every key segment (`flash_every_segment_for_tests`) instead of
/// only those holding a key some row sees gives the same bits. Window mode: decode (the sink
/// and window segments) and prefill. 8-bit full cache: prefill tiles whose rows end before the
/// call's last segment (decode over a full cache sees every segment up to its row: nothing to
/// skip).
#[test]
fn skipping_segments_equals_running_every_segment() {
    let _g = serial();
    let run = |every: bool, f: &dyn Fn() -> Vec<u32>| {
        let _guard = every.then(rustmlx::kvcache::flash_every_segment_for_tests);
        f()
    };
    for (l, p0, tq) in [(lay(5, 37, 53), 700, 1), (lay(5, 37, 53), 700, 4), (lay(5, 37, 53), 700, 17), (lay(133, 129, 170), 2000, 2), (lay(133, 129, 170), 2000, 40)] {
        let c = Case { h: 8, hkv: 2, d: 64, lay: l, dt: Dtype::BF16 };
        let x = fill(&c, p0, tq, 1.5, 3);
        let f = || flash_kv(&c, &x, p0, tq, Device::Gpu);
        assert_eq!(run(true, &f), run(false, &f), "{l:?} p0 {p0} tq {tq}");
        assert_eq!(run(false, &f), oracle(&c, &x, p0, tq, Mutant::None));
    }
    // 16-row prefill tiles: rows 0..15 of a call at offset 0 see only segment 0 of 3
    let c = Case { h: 4, hkv: 2, d: 128, lay: KvLayout::FULL, dt: Dtype::BF16 };
    for (p0, tq) in [(0, 300), (100, 200)] {
        let x = fill_q8(&c, 64, p0, tq, 4, |_, _, _| {});
        let f = || q8_flash(&c, 64, &x, p0, tq, Device::Gpu);
        let skipped = run(false, &f);
        assert_eq!(run(true, &f), skipped, "q8 p0 {p0} tq {tq}");
        assert_eq!(skipped, q8_oracle(&c, 64, &x, p0, tq, Deq::Exact, Mutant::None));
    }
}

/// A multi-row call's rows == single-row calls at the same positions (decode == prefill).
#[test]
fn decode_rows_equal_prefill_rows() {
    let _g = serial();
    for (l, p0, tq) in [(lay(5, 37, 53), 700, 17), (lay(133, 129, 170), 2000, 40), (lay(31, 33, 0), 300, 20)] {
        let c = Case { h: 4, hkv: 2, d: 64, lay: l, dt: Dtype::BF16 };
        let x = fill(&c, p0, tq, 1.5, 9);
        let all = flash_kv(&c, &x, p0, tq, Device::Gpu);
        for i in 0..tq {
            let q1: Vec<f32> = (0..c.h).flat_map(|hh| x.q[(hh * tq + i) * c.d..][..c.d].to_vec()).collect();
            let one = Data { q: q1, hist_k: vec![], hist_v: vec![], k: x.k.clone(), v: x.v.clone() };
            let got = flash_kv(&c, &one, p0 + i, 1, Device::Gpu);
            for hh in 0..c.h {
                assert_eq!(got[hh * c.d..][..c.d], all[(hh * tq + i) * c.d..][..c.d], "{l:?} row {i} head {hh}");
            }
        }
    }
}

/// inf / NaN in gap keys (inside processed blocks), in keys of later positions, and large
/// scores: gap values never reach a row; a later key's NaN only reaches rows that see it (the
/// last block is a whole one: no "every key visible" shortcut over it); a visible NaN key makes
/// its rows NaN; scores up to ~1e30 never overflow. Prefill and decode schedules.
#[test]
fn non_finite_and_large_values() {
    let _g = serial();
    for (p0, tq) in [(296, 24), (316, 4)] {
        non_finite_case(p0, tq);
    }
}

fn non_finite_case(p0: usize, tq: usize) {
    let l = lay(5, 37, 0);
    let c = Case { h: 4, hkv: 2, d: 64, lay: l, dt: Dtype::F32 };
    let clean = fill(&c, p0, tq, 1.5, 11);
    let want = check(&c, &clean, p0, tq);
    let mut x = fill(&c, p0, tq, 1.5, 11);
    // gap positions in processed blocks: block 0 (sinks 0..4) and the first window block of row 0
    // (w0 = 260 or 280: block 256..287); later position: the last row's own key (319)
    for hk in 0..c.hkv {
        for j in [6usize, 31, 256, 259] {
            x.k[hk][j][3] = f32::NAN;
            x.v[hk][j][5] = f32::INFINITY;
        }
    }
    assert_eq!(check(&c, &x, p0, tq), want, "gap values reached a row");
    let last = p0 + tq - 1;
    for hk in 0..c.hkv {
        x.v[hk][last][7] = f32::NAN;
    }
    let got = check(&c, &x, p0, tq);
    for hh in 0..c.h {
        for i in 0..tq {
            let row = &got[(hh * tq + i) * c.d..][..c.d];
            let base = &want[(hh * tq + i) * c.d..][..c.d];
            if i + 1 < tq {
                assert_eq!(row, base, "row {i} sees a later key");
            } else {
                assert!(f32::from_bits(row[7]).is_nan() && row[..7] == base[..7], "the last row's own NaN value");
            }
        }
    }
    // a NaN key in a sink: every row NaN; large scores: finite outputs
    let mut y = fill(&c, p0, tq, 1.5, 12);
    y.k[0][2][0] = f32::NAN;
    let got = check(&c, &y, p0, tq);
    assert!(got[..(c.h / c.hkv) * tq * c.d].iter().all(|&b| f32::from_bits(b).is_nan()));
    let big = fill(&c, p0, tq, 1e15, 13);
    assert!(check(&c, &big, p0, tq).iter().all(|&b| f32::from_bits(b).is_finite()));
}

/// Each oracle mutant differs from the GPU result on a case built to expose it.
#[test]
fn oracle_mutants_are_detected() {
    let _g = serial();
    let cases = [
        (Mutant::LogicalBlocks, lay(0, 37, 53), 1000),
        (Mutant::LogicalBlocks, lay(5, 37, 0), 300),
        (Mutant::SplitGap, lay(5, 30, 0), 40),
        (Mutant::DropSink, lay(5, 37, 53), 700),
        (Mutant::WindowOffByOne, lay(0, 37, 53), 1000),
        (Mutant::WindowFirst, lay(133, 129, 170), 2000),
        (Mutant::ChainGap, lay(5, 37, 0), 300),
        (Mutant::RingNoSinkOffset, lay(5, 37, 53), 700),
        (Mutant::ExtraSink, lay(5, 37, 53), 700),
        (Mutant::WindowShort, lay(0, 37, 53), 1000),
        (Mutant::WindowShort, lay(5, 37, 53), 700),
    ];
    // the flash tile mutants, in window mode: sinks and window over several segments
    let tiles = [Mutant::ReverseBlocks, Mutant::Block(16), Mutant::Block(64), Mutant::Segment(256), Mutant::RescaleAfterChain, Mutant::UnfusedRescale];
    let tile_cases = tiles.iter().flat_map(|&mu| [(mu, lay(133, 129, 170), 2000), (mu, lay(5, 300, 320), 1000)]);
    // each mutant must change the bits of each of its cases (in the case's one-row or 17-row call)
    let mut missed = vec![];
    for (mu, l, p0) in cases.into_iter().chain(tile_cases) {
        let mut hit = false;
        for tq in [1, 17] {
            let c = Case { h: 4, hkv: 2, d: 64, lay: l, dt: Dtype::F32 };
            let mut x = fill(&c, p0, tq, 1.5, 21);
            if mu == Mutant::ChainGap {
                for hk in 0..c.hkv {
                    x.v[hk][6][0] = f32::INFINITY; // a gap key of block 0
                }
            }
            let got = flash_kv(&c, &x, p0, tq, Device::Gpu);
            assert_eq!(got, oracle(&c, &x, p0, tq, Mutant::None), "{mu:?}: the unmutated oracle");
            hit |= got != oracle(&c, &x, p0, tq, mu);
        }
        if !hit {
            missed.push(format!("{mu:?} on {l:?} p0 {p0}"));
        }
    }
    assert!(missed.is_empty(), "not detected: {missed:?}");
}

// ---- flash + 8-bit quantised cache --------------------------------------------------------

/// Dequantisation mutations (the oracle's own dequantiser, written from the contract text).
#[derive(Clone, Copy, Debug, PartialEq)]
enum Deq {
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
struct Q8 {
    k: Vec<Vec<Vec<u32>>>, // [hkv][row][words]
    v: Vec<Vec<Vec<u32>>>,
    q: Vec<f32>,
}

fn fill_q8(c: &Case, group: u32, p0: usize, tq: usize, seed: u64, edit: impl Fn(usize, usize, &mut [f32])) -> Q8 {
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

fn q8_store(x: &[Vec<Vec<u32>>], dev: Device) -> Array {
    let flat: Vec<u32> = x.iter().flatten().flatten().copied().collect();
    Array::from_indices(&flat, &[1, x.len(), x[0].len(), x[0][0].len()], dev).unwrap()
}

fn q8_oracle(c: &Case, group: u32, x: &Q8, p0: usize, tq: usize, deq: Deq, mu: Mutant) -> Vec<u32> {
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

fn q8_flash(c: &Case, group: u32, x: &Q8, p0: usize, tq: usize, dev: Device) -> Vec<u32> {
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

/// Flash + window and flash + 8-bit through a model's KV cache: GPU == CPU; one call == chunks
/// == token by token; a window covering the sequence == flash over the full cache; 4-bit and
/// window + quantised refused with flash.
#[test]
fn model_in_flash_cache_modes() {
    let _g = serial();
    let toks: Vec<u32> = (0..300).map(|i| (i * 13 + 5) % 80).collect();
    let w = |window, sinks, chunk| KvCacheConfig { window: Some(window), sinks, prefill_chunk: Some(chunk), ..Default::default() };
    let run = |m: &rustmlx::nn::LlamaModel, cfg: KvCacheConfig, n: usize, split: Option<usize>| -> Vec<u32> {
        let mut cache = m.new_cache_with(cfg).unwrap();
        let mut out = vec![];
        for part in toks[..n].chunks(split.unwrap_or(n)) {
            out.extend(m.forward(part, &mut cache, false).unwrap().to_bits().unwrap());
        }
        out
    };
    let g = tiny_model(Device::Gpu);
    let cpu = tiny_model(Device::Cpu);
    let q8 = |chunk| KvCacheConfig { quant: Some(KvQuant { bits: 8, group: 32 }), prefill_chunk: chunk, ..Default::default() };
    // every config runs more tokens (160 or 300) than the largest split (128), so each split is
    // a real multi-call prefill
    for (cfg, n) in [(w(8, 2, 4), 160), (w(1, 1, 3), 160), (w(40, 3, 16), 300), (w(129, 33, 64), 300), (q8(None), 300), (q8(Some(16)), 160)] {
        let one = run(&g, cfg, n, None);
        assert!(one.iter().all(|&b| Dtype::BF16.load(b).is_finite()), "{cfg:?}");
        assert_eq!(run(&cpu, cfg, n, Some(7)), one, "{cfg:?}: GPU != CPU");
        for split in [1, 5, 7, 32, 33, 128] {
            assert_eq!(run(&g, cfg, n, Some(split)), one, "{cfg:?}: chunks of {split} != one call");
        }
    }
    let full = run(&g, KvCacheConfig::default(), 200, None);
    assert_eq!(run(&g, w(200, 0, 64), 200, None), full, "a covering window != the full cache");
    assert_eq!(run(&g, w(150, 60, 64), 200, Some(1)), full, "covering sinks + window != the full cache");
    // refused (in `KvCache::attend`, before any schedule runs): window + 8-bit; 4-bit in 1-, 4-
    // and 9-token calls, unchunked and in chunks of 4
    let q4 = |chunk| KvCacheConfig { quant: Some(KvQuant { bits: 4, group: 32 }), prefill_chunk: chunk, ..Default::default() };
    for (bad, why) in [(KvCacheConfig { window: Some(8), ..q8(Some(4)) }, "window"), (q4(None), "8-bit"), (q4(Some(4)), "8-bit")] {
        for n in [1, 4, 9] {
            let err = g.forward(&toks[..n], &mut g.new_cache_with(bad).unwrap(), true).unwrap_err();
            assert!(format!("{err}").contains("flash") && format!("{err}").contains(why), "{err}");
        }
    }
}

/// A tiny random Qwen3-style model in flash mode.
fn tiny_model(dev: Device) -> rustmlx::nn::LlamaModel {
    let (d, h, hkv, hd, f, vocab, layers) = (64usize, 4usize, 2usize, 32usize, 96usize, 80usize, 2usize);
    let cfg = format!(
        r#"{{"model_type":"qwen3","hidden_size":{d},"num_hidden_layers":{layers},"num_attention_heads":{h},"num_key_value_heads":{hkv},"head_dim":{hd},
        "intermediate_size":{f},"vocab_size":{vocab},"rms_norm_eps":1e-06,"rope_theta":1000000.0,"tie_word_embeddings":true}}"#
    );
    let config = rustmlx::nn::Config::from_json(&rustmlx::json::parse(&cfg).unwrap()).unwrap();
    let mut r = Rng::new(78);
    let mut wts = std::collections::HashMap::new();
    let mut add = |name: String, shape: Vec<usize>, scale: f32, center: f32| {
        let n: usize = shape.iter().product();
        let v: Vec<f32> = (0..n).map(|_| center + r.uniform(-scale, scale)).collect();
        wts.insert(name, Array::from_slice(&v, &shape, dev).unwrap().astype(Dtype::BF16));
    };
    add("model.embed_tokens.weight".into(), vec![vocab, d], 1.0, 0.0);
    for i in 0..layers {
        let p = format!("model.layers.{i}");
        for (n, o, k) in [("q_proj", h * hd, d), ("k_proj", hkv * hd, d), ("v_proj", hkv * hd, d), ("o_proj", d, h * hd)] {
            add(format!("{p}.self_attn.{n}.weight"), vec![o, k], 1.0 / (k as f32).sqrt(), 0.0);
        }
        add(format!("{p}.self_attn.q_norm.weight"), vec![hd], 0.3, 1.0);
        add(format!("{p}.self_attn.k_norm.weight"), vec![hd], 0.3, 1.0);
        add(format!("{p}.mlp.gate_proj.weight"), vec![f, d], 1.0 / (d as f32).sqrt(), 0.0);
        add(format!("{p}.mlp.up_proj.weight"), vec![f, d], 1.0 / (d as f32).sqrt(), 0.0);
        add(format!("{p}.mlp.down_proj.weight"), vec![d, f], 1.0 / (f as f32).sqrt(), 0.0);
        add(format!("{p}.input_layernorm.weight"), vec![d], 0.3, 1.0);
        add(format!("{p}.post_attention_layernorm.weight"), vec![d], 0.3, 1.0);
    }
    add("model.norm.weight".into(), vec![d], 0.3, 1.0);
    let mut m = rustmlx::nn::LlamaModel::from_weights(config, &rustmlx::nn::Weights::from_arrays(wts), dev).unwrap();
    m.attn_impl = AttnImpl::Flash;
    m
}
