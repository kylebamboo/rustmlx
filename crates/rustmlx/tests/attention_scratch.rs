#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! The decode attention scratch cap (docs/FP_CONTRACT_ATTENTION_SCRATCH.md), under a forced small
//! cap so that every tier runs at small shapes:
//! - exact decode (Tq <= 4): head-row passes just below, at and above one row and all rows of
//!   the cap, and the scratch-free fused kernel past it (several 256-key blocks and a partial
//!   one), in f32, f16, bf16 and over f16/bf16 stores under f32; GQA/MQA, masks and windows,
//!   fully masked rows, NaN and ±inf keys and values, a P·V chain ending at -0: GPU == CPU == the
//!   unsplit schedule, with the dispatch count proving which schedule ran;
//! - KV-cache attention (dense, 16-bit and q8 stores; full and window layouts): the same passes,
//!   and past the cap a refusal naming flash attention, which then runs;
//! - the measured scratch per pass.
//!
//! Mutants these tests detect (each applied by hand to the source, the tests run, reverted):
//! in `attention` (attention.metal): the P·V blocks in reverse order, the key stride 255
//! instead of 256, the sum partial reset per block, the P·V accumulator restarted per block,
//! `KV::load` replaced by `T::load` in `rx_attn_score` and in the P·V loop; in the passes:
//! `r0 - 1` for the first row of a pass (eval/attention.rs and kvcache/encode.rs), a forced
//! partial query chunk's pass starts taken over `heads * c` rows instead of `heads * cc`
//! (kvcache/encode.rs), the
//! global row for the scratch row in `attn_pv` and `kv_pv`. (The same swap in a pass's row
//! count only adds rows past the call's, which the KV kernels skip: neutralised, not detected
//! here; the unguarded version is caught by `kvcache::tests::kv_attention_never_writes_past_its_rows`.)
//!
//! The cap is a process-wide knob, so the tests here run one at a time.

use reference::dtype::Dtype;
use reference::rng::Rng;
use rustmlx::kvcache::{KvLayout, KvQuant, set_query_chunk_rows};
use rustmlx::{Array, AttnImpl, AttnMask, Device, alloc};
use std::sync::Mutex;

static SERIAL: Mutex<()> = Mutex::new(());

/// Holds the lock and restores the default cap and query chunking when dropped (also when a
/// check panics).
struct Knob(#[allow(dead_code)] std::sync::MutexGuard<'static, ()>);
impl Drop for Knob {
    fn drop(&mut self) {
        alloc::set_attention_scratch_cap(0);
        set_query_chunk_rows(0);
    }
}
fn knob() -> Knob {
    Knob(SERIAL.lock().unwrap_or_else(|e| e.into_inner()))
}

const PAGE: usize = 16384;
fn bucket(n: usize) -> usize {
    n.max(1).div_ceil(PAGE) * PAGE
}

/// Activation dtype and K/V store dtype.
const DTYPES: [(Dtype, Dtype); 5] = [(Dtype::F32, Dtype::F32), (Dtype::F16, Dtype::F16), (Dtype::BF16, Dtype::BF16), (Dtype::F32, Dtype::F16), (Dtype::F32, Dtype::BF16)];

#[derive(Copy, Clone, Debug)]
struct Case {
    b: usize,
    h: usize,
    hkv: usize,
    tq: usize,
    tk: usize,
    d: usize,
    mask: AttnMask,
}

/// Inputs as f32 values, plus the specials of a case.
struct Data {
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
}

fn data(c: &Case, seed: u64) -> Data {
    let mut r = Rng::new(seed);
    let mut f = |n: usize| -> Vec<f32> { (0..n).map(|_| r.uniform(-2.0, 2.0)).collect() };
    Data { q: f(c.b * c.h * c.tq * c.d), k: f(c.b * c.hkv * c.tk * c.d), v: f(c.b * c.hkv * c.tk * c.d) }
}

/// The caps around one head row (`row` bytes) and all `rows` of a call: below, at and above.
fn caps(row: usize, rows: usize) -> Vec<usize> {
    let mut v = vec![1, row - 1, row, row + 1, 2 * row, 3 * row - 1, (rows - 1) * row, rows * row - 1, rows * row, rows * row + 1];
    v.retain(|&x| x > 0);
    v.sort_unstable();
    v.dedup();
    v
}

/// Dispatches of a decode node under `cap`: 1 (fused) past it, else 3 per pass.
fn expected_dispatches(rows: usize, row: usize, cap: usize) -> usize {
    if row > cap { 1 } else { 3 * rows.div_ceil((cap / row).clamp(1, rows)) }
}

/// (GPU bits, dispatches) of `f` over inputs already evaluated. The pool is emptied first, so the
/// output is a fresh (zeroed) buffer: a row no pass writes cannot keep an earlier run's bits.
fn gpu_run(f: impl Fn() -> Array) -> (Vec<u32>, usize) {
    alloc::clear_cache();
    let o = f();
    let before = alloc::dispatches();
    o.eval().unwrap();
    let n = alloc::dispatches() - before;
    (o.to_bits().unwrap(), n)
}

/// Exact attention of `c` over `x`: GPU at the default cap and at every cap of [`caps`] ==
/// the CPU stream, with the dispatch count of the rule. Returns the GPU bits.
fn check_exact(c: &Case, (dt, st): (Dtype, Dtype), x: &Data) -> Vec<u32> {
    let scale = 1.0 / (c.d as f32).sqrt();
    let mk = |v: &[f32], s: &[usize], t: Dtype, dev| {
        let a = Array::from_slice(v, s, dev).unwrap().astype(t);
        a.eval().unwrap();
        a
    };
    let ins = |dev| (mk(&x.q, &[c.b, c.h, c.tq, c.d], dt, dev), mk(&x.k, &[c.b, c.hkv, c.tk, c.d], st, dev), mk(&x.v, &[c.b, c.hkv, c.tk, c.d], st, dev));
    let (q, k, v) = ins(Device::Cpu);
    let want = Array::try_attention(&q, &k, &v, scale, c.mask).unwrap().to_bits().unwrap();
    let (q, k, v) = ins(Device::Gpu);
    let at = || Array::try_attention(&q, &k, &v, scale, c.mask).unwrap();
    let (rows, row) = (c.b * c.h * c.tq, c.tk * dt.size());
    alloc::set_attention_scratch_cap(0);
    let (base, n) = gpu_run(at);
    assert_eq!(base, want, "{c:?} {dt:?}/{st:?}: default cap: GPU != CPU");
    assert_eq!(n, 3, "{c:?}: the default cap runs one pass");
    for cap in caps(row, rows) {
        alloc::set_attention_scratch_cap(cap);
        let (got, n) = gpu_run(at);
        assert_eq!(n, expected_dispatches(rows, row, cap), "{c:?} cap {cap}: dispatches");
        assert!(got == want, "{c:?} {dt:?}/{st:?} cap {cap} (row {row} bytes, {rows} rows): GPU != CPU");
    }
    alloc::set_attention_scratch_cap(0);
    base
}

const fn case(b: usize, h: usize, hkv: usize, tq: usize, tk: usize, d: usize, mask: AttnMask) -> Case {
    Case { b, h, hkv, tq, tk, d, mask }
}
const fn causal(offset: u32, window: u32) -> AttnMask {
    AttnMask::Causal { offset, window }
}

/// Decode shapes: several 256-key blocks and a partial one, GQA/MQA, masks and windows,
/// batch 2, d = 256, one key, most keys masked, fully masked rows (NaN).
const CASES: [Case; 8] = [
    case(1, 8, 2, 1, 3 * 256 + 17, 64, causal(784, 0)),
    case(2, 4, 4, 3, 600, 32, causal(597, 100)),
    case(1, 2, 1, 4, 300, 128, AttnMask::None),
    case(1, 4, 2, 2, 513, 256, causal(511, 0)),
    case(1, 1, 1, 1, 1, 8, causal(0, 0)),
    case(1, 2, 2, 2, 520, 16, causal(10, 0)),
    case(1, 2, 1, 2, 10, 8, causal(50, 4)),
    case(1, 4, 1, 1, 256, 8, causal(255, 0)),
];

#[test]
fn exact_decode_passes_and_fused_kernel_equal_the_cpu() {
    let _k = knob();
    for (n, c) in CASES.iter().enumerate() {
        for dts in DTYPES {
            check_exact(c, dts, &data(c, 300 + n as u64));
        }
    }
}

/// NaN and ±inf in keys and values (each in its own KV head), through every tier.
#[test]
fn exact_decode_non_finite_inputs() {
    let _k = knob();
    let c = case(1, 8, 4, 2, 700, 32, causal(698, 0));
    let mut x = data(&c, 41);
    let at = |hk: usize, j: usize, dd: usize| (hk * c.tk + j) * c.d + dd;
    x.k[at(0, 300, 3)] = f32::NAN;
    x.k[at(1, 5, 0)] = f32::INFINITY;
    x.k[at(2, 650, 7)] = f32::NEG_INFINITY;
    x.v[at(3, 260, 1)] = f32::INFINITY;
    x.v[at(3, 600, 2)] = f32::NAN;
    for dts in DTYPES {
        let bits = check_exact(&c, dts, &x);
        let nan = |b: u32| match dts.0 {
            Dtype::F32 => f32::from_bits(b).is_nan(),
            Dtype::F16 => b & 0x7fff > 0x7c00,
            _ => b & 0x7fff > 0x7f80, // bf16
        };
        assert!(bits.iter().any(|&b| nan(b)), "{dts:?}: no NaN reached the output");
    }
}

/// Production-shaped inputs: Q, K and V are views at odd element offsets, K and V head-strided
/// rows of a larger store (kv_hs > Tk·D), so the fused kernel's per-input offsets and head
/// stride are exercised; every tier against the CPU over the same views.
#[test]
fn exact_decode_over_head_strided_views_at_odd_offsets() {
    let _k = knob();
    let (h, hkv, tq, d, rows, off, tk) = (8, 2, 2, 40, 1000, 37, 700);
    let mask = causal(698, 0);
    let mut r = Rng::new(53);
    let mut f = |n: usize| -> Vec<f32> { (0..n).map(|_| r.uniform(-2.0, 2.0)).collect() };
    let (qv, kv, vv) = (f(1 + h * tq * d), f(1 + hkv * rows * d), f(1 + hkv * rows * d));
    for (dt, st) in DTYPES {
        let ins = |dev| {
            // flat in the dtype, evaluated; then views: 1 element in, and rows off .. off + tk
            let flat = |x: &[f32], t: Dtype| {
                let a = Array::from_slice(x, &[x.len()], dev).unwrap().astype(t);
                a.eval().unwrap();
                a.slice(0, 1, x.len())
            };
            let store = |x: &[f32]| flat(x, st).reshape(&[1, hkv, rows, d]).slice(2, off, off + tk);
            (flat(&qv, dt).reshape(&[1, h, tq, d]), store(&kv), store(&vv))
        };
        let (q, k, v) = ins(Device::Cpu);
        let want = Array::try_attention(&q, &k, &v, 0.125, mask).unwrap().to_bits().unwrap();
        let (q, k, v) = ins(Device::Gpu);
        assert!(k.offset() % 2 == 1 && q.offset() == 1, "odd element offsets");
        let at = || Array::try_attention(&q, &k, &v, 0.125, mask).unwrap();
        let (n, row) = (h * tq, tk * dt.size());
        for cap in [0, 1, row - 1, row, 3 * row, n * row] {
            alloc::set_attention_scratch_cap(cap);
            let (got, disp) = gpu_run(at);
            assert_eq!(disp, if cap == 0 { 3 } else { expected_dispatches(n, row, cap) }, "{dt:?}/{st:?} cap {cap}: dispatches");
            assert!(got == want, "{dt:?}/{st:?} cap {cap}: GPU != CPU over views");
        }
    }
}

/// A P·V chain whose every product flushes to -0 (v = -2e-38, p < 1) ends at -0, and stays so
/// across the fused kernel's 256-key blocks and the passes (f32 and bf16 values: f16 has no
/// such normal).
#[test]
fn exact_decode_negative_zero_chain() {
    let _k = knob();
    let c = case(1, 4, 2, 1, 600, 16, causal(599, 0));
    let mut x = data(&c, 43);
    for hk in 0..c.hkv {
        for j in 0..c.tk {
            x.v[(hk * c.tk + j) * c.d] = -2e-38;
        }
    }
    for dts in [(Dtype::F32, Dtype::F32), (Dtype::BF16, Dtype::BF16), (Dtype::F32, Dtype::BF16)] {
        let bits = check_exact(&c, dts, &x);
        let neg0 = if dts.0 == Dtype::F32 { 0x8000_0000 } else { 0x8000 };
        assert!((0..c.h).all(|h| bits[h * c.d] == neg0), "{dts:?}: column 0 is not -0: {:x?}", (0..c.h).map(|h| bits[h * c.d]).collect::<Vec<_>>());
    }
}

/// KV-cache attention: (q, store, layout, offset, quant), with the visible keys `tk` of the
/// call's last row.
struct KvCase {
    h: usize,
    hkv: usize,
    tq: usize,
    d: usize,
    rows: usize,
    offset: u32,
    layout: KvLayout,
}

fn check_kv(c: &KvCase, (dt, st): (Dtype, Dtype), quant: Option<KvQuant>, seed: u64) {
    let mut r = Rng::new(seed);
    let mut f = |n: usize| -> Vec<f32> { (0..n).map(|_| r.uniform(-2.0, 2.0)).collect() };
    let (qv, kv, vv) = (f(c.h * c.tq * c.d), f(c.hkv * c.rows * c.d), f(c.hkv * c.rows * c.d));
    let mk = |v: &[f32], s: &[usize], t: Dtype, dev, qz: Option<KvQuant>| {
        let a = Array::from_slice(v, s, dev).unwrap().astype(t);
        let a = match qz {
            Some(qz) => a.try_kv_quantize(qz).unwrap(),
            None => a,
        };
        a.eval().unwrap();
        a
    };
    let ins = |dev| (mk(&qv, &[1, c.h, c.tq, c.d], dt, dev, None), mk(&kv, &[1, c.hkv, c.rows, c.d], st, dev, quant), mk(&vv, &[1, c.hkv, c.rows, c.d], st, dev, quant));
    let (q, k, v) = ins(Device::Cpu);
    let want = Array::try_kv_attention(&q, &k, &v, 0.125, c.offset, c.layout, quant).unwrap().to_bits().unwrap();
    let (q, k, v) = ins(Device::Gpu);
    let at = || Array::try_kv_attention(&q, &k, &v, 0.125, c.offset, c.layout, quant).unwrap();
    let tk = c.layout.visible(c.offset as usize + c.tq - 1).n;
    let (rows, row) = (c.h * c.tq, tk * dt.size());
    let what = format!("kv {:?} {quant:?} {dt:?}/{st:?} offset {} tq {}", c.layout, c.offset, c.tq);
    let (heads, tq, c_offset, c_layout) = (c.h, c.tq, c.offset, c.layout);
    alloc::set_attention_scratch_cap(0);
    let (base, n) = gpu_run(at);
    assert_eq!((base == want, n), (true, 3), "{what}: default cap");
    // forced query chunks of c rows (a partial last one when c does not divide tq) under each cap
    for c in 1..=c.tq {
        set_query_chunk_rows(c);
        for cap in caps(row, rows) {
            alloc::set_attention_scratch_cap(cap);
            if row > cap {
                let err = at().eval().unwrap_err().to_string();
                assert!(err.contains("--attn flash") && err.contains(&format!("{tk} visible keys")), "{what} cap {cap}: {err}");
                let flash = |q: &Array, k: &Array, v: &Array| Array::try_kv_attention_with(q, k, v, 0.125, c_offset, c_layout, quant, AttnImpl::Flash);
                match (quant, c_layout.window != 0) {
                    // not covered by flash (FP_CONTRACT_FLASH_KV.md): the refusal says what is
                    (Some(_), true) => assert!(err.contains("does not cover a quantised window cache") && flash(&q, &k, &v).is_err(), "{what}: {err}"),
                    (Some(qz), false) if qz.bits != 8 => assert!(err.contains("needs an 8-bit cache") && flash(&q, &k, &v).is_err(), "{what}: {err}"),
                    _ => {
                        // flash attention runs there (no score scratch): its own definition, GPU == CPU
                        let (qc, kc, vc) = ins(Device::Cpu);
                        let bits = |o: Array| o.to_bits().unwrap();
                        assert!(bits(flash(&q, &k, &v).unwrap()) == bits(flash(&qc, &kc, &vc).unwrap()), "{what} cap {cap}: flash GPU != CPU");
                    }
                }
                continue;
            }
            let (got, n) = gpu_run(at);
            let per = (cap / row).clamp(1, heads * c); // rows per pass
            let want_n: usize = (0..tq).step_by(c).map(|i0| 3 * (heads * c.min(tq - i0)).div_ceil(per)).sum();
            assert_eq!(n, want_n, "{what} chunk {c} cap {cap}: dispatches");
            assert!(got == want, "{what} chunk {c} cap {cap} (row {row} bytes, {rows} rows): GPU != CPU");
        }
    }
    set_query_chunk_rows(0);
    alloc::set_attention_scratch_cap(0);
}

#[test]
fn kv_attention_passes_equal_the_cpu_and_refuse_past_the_cap() {
    let _k = knob();
    let full = KvLayout { sinks: 0, window: 0, ring: 0 };
    let ring = KvLayout { sinks: 2, window: 300, ring: 317 };
    let cases = [
        KvCase { h: 8, hkv: 2, tq: 1, d: 64, rows: 600, offset: 599, layout: full },
        KvCase { h: 4, hkv: 1, tq: 3, d: 64, rows: 319, offset: 1000, layout: ring }, // ring wrapped
        KvCase { h: 4, hkv: 4, tq: 1, d: 64, rows: 319, offset: 2000, layout: ring },
        KvCase { h: 4, hkv: 2, tq: 3, d: 64, rows: 603, offset: 600, layout: full },
    ];
    for (n, c) in cases.iter().enumerate() {
        for dts in DTYPES {
            check_kv(c, dts, None, 500 + n as u64);
        }
        for dt in [Dtype::F32, Dtype::BF16] {
            check_kv(c, (dt, dt), Some(KvQuant::Q8), 600 + n as u64);
        }
    }
    // q4 (an experiment): flash needs 8 bits, so the refusal suggests q8 or a window instead
    check_kv(&cases[0], (Dtype::F32, Dtype::F32), Some(KvQuant::Q4), 700);
}

/// The scratch one decode node allocates (its peak beyond its output): one buffer of the
/// pass's rows, at most the cap (page-rounded); none for the fused kernel.
#[test]
fn measured_scratch_is_one_pass_under_the_cap() {
    let _k = knob();
    let c = case(1, 8, 2, 2, 1000, 64, causal(998, 0));
    let x = data(&c, 47);
    let mk = |v: &[f32], s: &[usize]| {
        let a = Array::from_slice(v, s, Device::Gpu).unwrap();
        a.eval().unwrap();
        a
    };
    let (q, k, v) = (mk(&x.q, &[c.b, c.h, c.tq, c.d]), mk(&x.k, &[c.b, c.hkv, c.tk, c.d]), mk(&x.v, &[c.b, c.hkv, c.tk, c.d]));
    let (rows, row) = (c.b * c.h * c.tq, c.tk * 4);
    let out = bucket(rows * c.d * 4);
    for cap in [0, 1, row - 1, row, 3 * row, 5 * row + 7, rows * row, PAGE, 4 * PAGE] {
        alloc::set_attention_scratch_cap(cap);
        alloc::clear_cache();
        let live = alloc::live_bytes();
        alloc::reset_peak();
        let o = Array::try_attention(&q, &k, &v, 0.125, c.mask).unwrap();
        o.eval().unwrap();
        let scratch = (alloc::peak_bytes() - live) as usize - out;
        let want = match cap {
            0 => bucket(rows * row),
            _ if row > cap => 0,
            _ => bucket((cap / row).min(rows) * row),
        };
        assert_eq!(scratch, want, "cap {cap}: measured scratch");
        assert!(cap == 0 || scratch <= bucket(cap), "cap {cap}: scratch {scratch} past the cap");
        drop(o);
    }
}
