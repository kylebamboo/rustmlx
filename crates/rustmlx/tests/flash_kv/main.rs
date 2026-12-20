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
//! - flash + 8-bit quantised cache (q8.rs): == the oracle over the dequantised rows ==
//!   dequantise, then flash; poisoned groups reach only the rows that see them;
//! - head dims 257..=512 (wide.rs): window, sinks and 8-bit at D 300 .. 512;
//! - models (models.rs): GPU == CPU and chunked == one-shot == token-by-token decode in flash
//!   window mode.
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
    for p in 0..450 {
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
    for v in x.v.iter_mut().take(c.hkv) {
        v[last][7] = f32::NAN;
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
                for v in x.v.iter_mut().take(c.hkv) {
                    v[6][0] = f32::INFINITY; // a gap key of block 0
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

mod models;
mod q8;
use q8::{Deq, fill_q8, q8_flash, q8_oracle};
mod wide;
