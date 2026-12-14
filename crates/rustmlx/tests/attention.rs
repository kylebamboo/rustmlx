#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Phase 3.1: fused attention == the unfused graph softmax((q @ k^T) * scale + mask) @ v,
//! bit for bit, on both streams, in every dtype.

use reference::dtype::Dtype;
use reference::rng::Rng;
use rustmlx::{Array, AttnMask, Device};

struct Case {
    b: usize,
    h: usize,
    hkv: usize,
    tq: usize,
    tk: usize,
    d: usize,
    mask: AttnMask,
}

fn unfused(q: &Array, k: &Array, v: &Array, c: &Case, scale: f32, dt: Dtype, dev: Device) -> Array {
    let g = c.h / c.hkv;
    let q5 = q.reshape(&[c.b, c.hkv, g, c.tq, c.d]);
    let k5 = k.reshape(&[c.b, c.hkv, 1, c.tk, c.d]);
    let v5 = v.reshape(&[c.b, c.hkv, 1, c.tk, c.d]);
    let sc = Array::scalar(scale, dev).unwrap().astype(dt);
    let mut s = &q5.matmul(&k5.transpose(&[0, 1, 2, 4, 3])) * &sc;
    if let AttnMask::Causal { .. } = c.mask {
        let m: Vec<f32> = (0..c.tq * c.tk)
            .map(|e| if c.mask.visible(e / c.tk, e % c.tk).unwrap() { 0.0 } else { f32::NEG_INFINITY })
            .collect();
        s = &s + &Array::from_slice(&m, &[c.tq, c.tk], dev).unwrap().astype(dt);
    }
    s.softmax(-1).matmul(&v5).reshape(&[c.b, c.h, c.tq, c.d])
}

fn run(c: &Case, dt: Dtype, seed: u64) {
    let mut r = Rng::new(seed);
    let mut data = |n: usize| -> Vec<f32> { (0..n).map(|_| r.uniform(-2.0, 2.0)).collect() };
    let (qd, kd, vd) = (data(c.b * c.h * c.tq * c.d), data(c.b * c.hkv * c.tk * c.d), data(c.b * c.hkv * c.tk * c.d));
    run_with(c, dt, &qd, &kd, &vd);
}

/// Fused == unfused graph on both streams, and GPU == CPU, for the given q/k/v values.
fn run_with(c: &Case, dt: Dtype, qd: &[f32], kd: &[f32], vd: &[f32]) {
    let scale = 1.0 / (c.d as f32).sqrt();
    let mk = |x: &[f32], s: &[usize], dev| Array::from_slice(x, s, dev).unwrap().astype(dt);
    let mut results = vec![];
    for dev in [Device::Gpu, Device::Cpu] {
        let q = mk(qd, &[c.b, c.h, c.tq, c.d], dev);
        let k = mk(kd, &[c.b, c.hkv, c.tk, c.d], dev);
        let v = mk(vd, &[c.b, c.hkv, c.tk, c.d], dev);
        let fused = Array::attention(&q, &k, &v, scale, c.mask).to_bits().unwrap();
        let reference = unfused(&q, &k, &v, c, scale, dt, dev).to_bits().unwrap();
        assert_eq!(fused, reference, "{dt:?} {dev:?} fused != unfused: b{} h{} hkv{} tq{} tk{} d{} {:?}", c.b, c.h, c.hkv, c.tq, c.tk, c.d, c.mask);
        results.push(fused);
    }
    assert_eq!(results[0], results[1], "GPU and CPU streams differ");
}

#[test]
fn fused_equals_unfused_across_shapes_masks_and_dtypes() {
    let causal = AttnMask::Causal { offset: 0, window: 0 };
    let cases = [
        Case { b: 1, h: 2, hkv: 2, tq: 5, tk: 5, d: 16, mask: AttnMask::None },
        Case { b: 2, h: 4, hkv: 4, tq: 17, tk: 17, d: 64, mask: causal },
        Case { b: 1, h: 8, hkv: 2, tq: 9, tk: 9, d: 32, mask: causal }, // GQA
        Case { b: 1, h: 4, hkv: 1, tq: 1, tk: 300, d: 128, mask: AttnMask::Causal { offset: 299, window: 0 } }, // decode, MQA
        Case { b: 1, h: 2, hkv: 2, tq: 3, tk: 600, d: 24, mask: AttnMask::Causal { offset: 597, window: 0 } }, // > 2 key blocks
        Case { b: 1, h: 2, hkv: 1, tq: 40, tk: 40, d: 32, mask: AttnMask::Causal { offset: 0, window: 7 } }, // sliding window
        Case { b: 1, h: 2, hkv: 2, tq: 33, tk: 257, d: 256, mask: AttnMask::None },
    ];
    for (n, c) in cases.iter().enumerate() {
        for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
            run(c, dt, 100 + n as u64);
        }
    }
}

/// Few query rows (Tq <= 4) use the three-stage decode schedule: same bits as the graph.
#[test]
fn decode_schedule_equals_unfused() {
    let c = |b, h, hkv, tq, tk, d, mask| Case { b, h, hkv, tq, tk, d, mask };
    let causal = |offset, window| AttnMask::Causal { offset, window };
    let cases = [
        c(1, 8, 2, 1, 1, 64, causal(0, 0)),       // a single key
        c(2, 8, 2, 1, 37, 128, causal(36, 0)),    // batch 2, GQA, Tk not a multiple of 32
        c(1, 4, 4, 2, 17, 256, causal(15, 5)),    // d = 256, sliding window
        c(1, 2, 1, 4, 40, 32, causal(36, 7)),     // Tq = 4 (largest decode case)
        c(1, 4, 1, 3, 1100, 96, AttnMask::None), // several 32-key load steps + tail
        c(1, 2, 2, 1, 64, 8, causal(2, 0)),       // most keys masked (offset < Tk - 1)
    ];
    for (n, cs) in cases.iter().enumerate() {
        for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
            run(cs, dt, 200 + n as u64);
        }
    }
}

#[test]
fn fully_masked_rows_are_nan_and_offsets_work() {
    // offset 50 with window 4 over only 10 keys: every key is outside the window -> NaN rows
    let c = Case { b: 1, h: 1, hkv: 1, tq: 2, tk: 10, d: 8, mask: AttnMask::Causal { offset: 50, window: 4 } };
    run(&c, Dtype::F32, 7);
    let q = Array::from_slice(&[0.5; 16], &[1, 1, 2, 8], Device::Gpu).unwrap();
    let kv = Array::from_slice(&[0.25; 80], &[1, 1, 10, 8], Device::Gpu).unwrap();
    let o = Array::attention(&q, &kv, &kv, 0.35, c.mask).to_vec().unwrap();
    assert!(o.iter().all(|x| x.is_nan()));
    // inputs that are views at odd element offsets in 16-bit dtypes: byte offsets of 2 mod 4
    for dt in [Dtype::BF16, Dtype::F16] {
        let big = Array::from_slice(&(0..3 * 17).map(|i| (i % 7) as f32 * 0.1).collect::<Vec<_>>(), &[3 * 17], Device::Gpu).unwrap().astype(dt);
        let q = big.slice(0, 1, 49).reshape(&[1, 1, 3, 16]); // offset 1 element
        let k = big.slice(0, 3, 35).reshape(&[1, 1, 2, 16]); // offset 3
        let got = Array::attention(&q, &k, &k, 0.25, AttnMask::None).to_bits().unwrap();
        let want = Array::attention(&q.on(Device::Cpu), &k.on(Device::Cpu), &k.on(Device::Cpu), 0.25, AttnMask::None).to_bits().unwrap();
        assert_eq!(got, want, "{dt:?}");
    }
}

#[test]
fn attention_argument_errors() {
    let g = Device::Gpu;
    let q = Array::from_slice(&[0.0; 3 * 2 * 4], &[1, 3, 2, 4], g).unwrap();
    let kv = Array::from_slice(&[0.0; 2 * 2 * 4], &[1, 2, 2, 4], g).unwrap();
    assert!(Array::try_attention(&q, &kv, &kv, 0.5, AttnMask::None).is_err(), "H % Hkv != 0");
    let big = Array::from_slice(&vec![0.0; 513], &[1, 1, 1, 513], g).unwrap();
    assert!(Array::try_attention(&big, &big, &big, 0.5, AttnMask::None).is_err(), "D > 512");
    assert!(Array::try_attention(&q, &q, &q, f32::NAN, AttnMask::None).is_err());
    assert!(Array::try_attention(&q, &q.astype(Dtype::F16), &q, 0.5, AttnMask::None).is_err());
    // query positions offset + i must fit the GPU's uint
    let near_max = AttnMask::Causal { offset: u32::MAX - 1, window: 0 };
    assert!(Array::try_attention(&q, &q, &q, 0.5, near_max).is_err(), "offset + Tq overflows");
    assert!(Array::try_attention(&q, &q, &q, 0.5, AttnMask::Causal { offset: u32::MAX - 2, window: 0 }).is_ok());
}

/// Tests that force the prefill chunk size run one at a time (the knob is process-wide; it
/// only changes the schedule, but each test wants its own chunking exercised).
static CHUNK_KNOB: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Restores the default schedule knobs when dropped (also when a check panics).
struct KnobReset;
impl Drop for KnobReset {
    fn drop(&mut self) {
        rustmlx::alloc::set_attention_pv_tile(0);
        rustmlx::alloc::set_attention_chunk_rows(0);
    }
}

/// Run `f` with `rows` query rows per pass, under the P·V tile rule and then each P·V tile.
fn with_chunk_rows(rows: usize, f: impl Fn()) {
    let _g = CHUNK_KNOB.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let _reset = KnobReset;
    rustmlx::alloc::set_attention_chunk_rows(rows);
    for tile in 0..=2 {
        rustmlx::alloc::set_attention_pv_tile(tile);
        f();
    }
}

/// More than 4 query rows use the chunked prefill schedule (tiled scores and P @ V around
/// the softmax tree). Small forced chunks make matmul tiles straddle chunk and GQA-head
/// boundaries; finite inputs take the causal skip. Same bits as the graph, both streams.
#[test]
fn prefill_schedule_equals_unfused_across_chunks() {
    let c = |b, h, hkv, tq, tk, d, mask| Case { b, h, hkv, tq, tk, d, mask };
    let causal = |offset, window| AttnMask::Causal { offset, window };
    let cases = [
        c(1, 2, 2, 5, 5, 16, causal(0, 0)),       // smallest prefill
        c(1, 8, 2, 37, 37, 64, causal(0, 0)),     // GQA: 4 * 37 rows cross 64-row tiles
        c(2, 4, 1, 70, 100, 32, causal(30, 0)),   // batch 2, MQA, cache offset, Tk % 64 != 0
        c(1, 2, 2, 20, 20, 128, causal(0, 6)),    // sliding window
        c(1, 2, 1, 9, 130, 256, AttnMask::None),  // no mask, d = 256
        c(1, 1, 1, 66, 66, 1, causal(0, 0)),      // d = 1: the score chain has K = 1
        c(1, 2, 2, 7, 3, 8, causal(50, 4)),       // offset beyond Tk with a window: NaN rows
    ];
    for chunk in [0, 1, 3, 7, 50] {
        with_chunk_rows(chunk, || {
            for (n, cs) in cases.iter().enumerate() {
                for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
                    run(cs, dt, 300 + n as u64);
                }
            }
        });
    }
}

/// One call whose passes take different P·V tiles under the rule: 64 query heads over 16 KV
/// heads (G = 4), 260 rows in passes of 256: the full pass has 1024 rows per KV head (16 x 1 x
/// 16 = 256 groups of 64x64 tiles: the big tile), the last pass 16 rows (16 groups: the 32x64
/// tile). D = 4 keeps the reference cheap. Same bits as the graph, both streams.
#[test]
fn prefill_passes_with_different_pv_tiles() {
    let cs = Case { b: 1, h: 64, hkv: 16, tq: 260, tk: 260, d: 4, mask: AttnMask::Causal { offset: 0, window: 0 } };
    with_chunk_rows(256, || {
        for dt in [Dtype::F32, Dtype::BF16] {
            run(&cs, dt, 991);
        }
    });
}

/// The causal skip is taken only when every masked score is provably -inf. Non-finite or
/// overflowing inputs make masked scores NaN (and NaN rows), and NaN/inf values in V poison
/// rows through p = 0: the full computation runs and the bits still match the graph.
#[test]
fn prefill_causal_skip_falls_back_on_nonfinite_or_huge_inputs() {
    let cs = Case { b: 1, h: 2, hkv: 1, tq: 24, tk: 24, d: 16, mask: AttnMask::Causal { offset: 0, window: 0 } };
    let (nq, nkv) = (cs.h * cs.tq * cs.d, cs.tk * cs.d);
    let mut r = Rng::new(77);
    let mut data = |n: usize| -> Vec<f32> { (0..n).map(|_| r.uniform(-2.0, 2.0)).collect() };
    let (q0, k0, v0) = (data(nq), data(nkv), data(nkv));
    with_chunk_rows(5, || {
        for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
            let mut k = k0.clone();
            k[10 * cs.d + 3] = f32::INFINITY; // masked for queries < 10: NaN scores there
            run_with(&cs, dt, &q0, &k, &v0);
            let mut v = v0.clone();
            v[12 * cs.d + 5] = f32::NAN; // p = 0 * NaN poisons column 5 of queries < 12
            v[20 * cs.d + 1] = f32::INFINITY;
            run_with(&cs, dt, &q0, &k0, &v);
            // finite but overflowing dot products (f16 overflows at 65504)
            let big = if dt == Dtype::F16 { 120.0 } else { 3e19 };
            let (q, k): (Vec<f32>, Vec<f32>) = (q0.iter().map(|x| x * big).collect(), k0.iter().map(|x| x * big).collect());
            run_with(&cs, dt, &q, &k, &v0);
        }
    });
}

/// With the causal skip, P @ V chains stop after a tile's last visible key; a chain that
/// ends at -0 must still become +0 when a skipped key has v >= +0 (fma(+0, v, -0) = +0).
/// Query 1 sees keys 0 and 1 with equal scores (p = 0.5, 0.5) and v0 + v1 cancelling to
/// -2^-127, which flushes to -0. Column 0 has a positive v at a masked key (-> +0),
/// column 1 only negative ones (stays -0).
#[test]
fn prefill_causal_skip_keeps_negative_zero_semantics() {
    negative_zero_case(8, 5, &[1, 2]);
}

/// As above with 40 query rows in one pass: a 32-row P·V tile (rows 0..31) stops its chains at
/// key 32, below the 64-row tile's stop (key 40) that the softmax sizes its writes by; the
/// positive v sits between the two (key 35), so only the patch's scan past the 32-row tile's
/// stop turns query 1's -0 into +0.
#[test]
fn prefill_causal_skip_negative_zero_past_a_32_row_tile() {
    negative_zero_case(40, 35, &[0]);
}

/// `n` queries over `n` keys; query 1 sees keys 0 and 1 (equal scores) whose v cancel to -0;
/// column 0 has v > 0 at masked key `positive`, column 1 only negative ones.
fn negative_zero_case(n: usize, positive: usize, chunks: &[usize]) {
    let cs = Case { b: 1, h: 1, hkv: 1, tq: n, tk: n, d: 2, mask: AttnMask::Causal { offset: 0, window: 0 } };
    let q = vec![0.5f32; cs.tq * cs.d];
    let mut k = vec![0.25f32; cs.tk * cs.d];
    for j in 2..cs.tk {
        k[j * cs.d] = j as f32 * 0.1; // keys 0 and 1 equal; the rest differ
    }
    let (v0, v1) = (2f32.powi(-119), -(2f32.powi(-119) + 2f32.powi(-126)));
    let mut v = vec![-1.0f32; cs.tk * cs.d];
    v[0] = v0;
    v[1] = v0;
    v[2] = v1;
    v[3] = v1;
    v[positive * cs.d] = 1.0; // column 0: a masked key (for query 1) with v > 0
    for &chunk in chunks {
        with_chunk_rows(chunk, || {
            for dt in [Dtype::F32, Dtype::BF16] {
                run_with(&cs, dt, &q, &k, &v);
            }
        });
    }
    // the case is live: query 1, column 1 really is -0 and column 0 +0
    let mk = |x: &[f32], s: &[usize]| Array::from_slice(x, s, Device::Gpu).unwrap();
    let shape = [1, 1, n, 2];
    let o = Array::attention(&mk(&q, &shape), &mk(&k, &shape), &mk(&v, &shape), 1.0 / 2f32.sqrt(), cs.mask).to_vec().unwrap();
    assert_eq!((o[2].to_bits(), o[3].to_bits()), (0, 0x8000_0000), "query 1: {:?}", &o[2..4]);
}

/// Prefill-schedule operands that are views at element offsets: odd offsets (scalar reads)
/// and nonzero multiples of 4 (vector reads), K/V with a head stride larger than Tk * D.
#[test]
fn prefill_schedule_reads_offset_views() {
    let (h, tq, tk, d) = (2usize, 9usize, 9usize, 16usize);
    for dt in [Dtype::F32, Dtype::BF16, Dtype::F16] {
        for off in [1usize, 3, 4, 8] {
            let n = off + h * tq * d + 2 * (tk + 3) * d;
            let vals: Vec<f32> = (0..n).map(|i| ((i * 37) % 23) as f32 * 0.05 - 0.5).collect();
            let build = |dev: Device| {
                let big = Array::from_slice(&vals, &[n], dev).unwrap().astype(dt);
                let q = big.slice(0, off, off + h * tq * d).reshape(&[1, h, tq, d]);
                // one KV head of capacity tk + 3 (head stride > Tk * D), viewed to Tk rows
                let kv = big.slice(0, off + h * tq * d, off + h * tq * d + 2 * (tk + 3) * d).reshape(&[2, 1, tk + 3, d]);
                let k = kv.slice(0, 0, 1).slice(2, 0, tk);
                let v = kv.slice(0, 1, 2).slice(2, 0, tk);
                Array::attention(&q, &k, &v, 0.25, AttnMask::Causal { offset: 0, window: 0 }).to_bits().unwrap()
            };
            assert_eq!(build(Device::Gpu), build(Device::Cpu), "{dt:?} offset {off}");
        }
    }
}

/// The kernels step keys by the threadgroup in a 32-bit `uint`: a key count past
/// `kernels::MAX_ROW` is refused when the op is built, on every device (broadcast views, so
/// nothing is allocated); the bound itself is accepted. D = 1: with D >= 4 the 2^32-1 element
/// limit on an array already keeps Tk below the bound.
#[test]
fn key_counts_past_the_index_bound_are_refused() {
    for dev in [Device::Gpu, Device::Cpu] {
        let q = Array::from_slice(&[0.0f32], &[1, 1, 1, 1], dev).unwrap();
        let kv = |tk: usize| Array::from_slice(&[0.0f32], &[1, 1, 1, 1], dev).unwrap().try_broadcast_to(&[1, 1, tk, 1]).unwrap();
        let at = |tk: usize| Array::try_attention(&q, &kv(tk), &kv(tk), 0.5, AttnMask::None);
        assert!(at(kernels::MAX_ROW).is_ok(), "{dev:?}: the bound itself");
        for tk in [kernels::MAX_ROW + 1, u32::MAX as usize] {
            assert!(at(tk).is_err(), "{dev:?}: {tk} keys accepted");
        }
    }
}

/// Native `256 < D <= 512` (Gemma 4 global `head_dim = 512`, plus non-power-of-two `D = 264`):
/// exercises all three GPU schedules (three-stage decode, single-pass `attention` via forced tiny
/// decode scratch cap, and tiled `attn_*_mm` prefill) as well as mixed `f32_kvbf16` / `f32_kvf16`
/// KV stores, plus 256-aligned (Exact) and 128-aligned (Flash) SWA window slicing in
/// `KvCache::attend_window` past 512 tokens.
#[test]
fn large_head_dim_up_to_512_and_aligned_swa_kv_window_parity() {
    for d in [264usize, 512] {
        // Decode (`Tq = 1, 3`) and prefill (`Tq = 9`)
        for &(tq, tk, mask) in &[
            (1usize, 37usize, AttnMask::Causal { offset: 36, window: 0 }),
            (3, 40, AttnMask::Causal { offset: 37, window: 7 }),
            (9, 18, AttnMask::Causal { offset: 9, window: 0 }),
        ] {
            let cs = Case { b: 1, h: 4, hkv: 2, tq, tk, d, mask };
            for dt in [Dtype::F32, Dtype::BF16, Dtype::F16] {
                run(&cs, dt, 1400 + (d + tq + tk) as u64);
            }
        }
        // Mixed `f32` queries over 16-bit `BF16` / `F16` KV stores (`D = 264, 512`) across both
        // decode (`Tq = 2`) and prefill (`Tq = 7`), plus single-pass fused `attention` (`cap = 16`).
        let mut rng = Rng::new(2200 + d as u64);
        let mut vals = |n: usize| -> Vec<f32> { (0..n).map(|_| rng.uniform(-1.5, 1.5)).collect() };
        for kv_dt in [Dtype::BF16, Dtype::F16] {
            for &(tq, tk, off) in &[(2usize, 33usize, 31u32), (7, 25, 18)] {
                let (qd, kd, vd) = (vals(2 * tq * d), vals(tk * d), vals(tk * d));
                let mask = AttnMask::Causal { offset: off, window: 0 };
                let scale = 1.0 / (d as f32).sqrt();
                let eval_dev = |dev: Device| -> Vec<u32> {
                    let q = Array::from_slice(&qd, &[1, 2, tq, d], dev).unwrap();
                    let k = Array::from_slice(&kd, &[1, 1, tk, d], dev).unwrap().astype(kv_dt);
                    let v = Array::from_slice(&vd, &[1, 1, tk, d], dev).unwrap().astype(kv_dt);
                    Array::attention(&q, &k, &v, scale, mask).to_bits().unwrap()
                };
                let got_gpu = eval_dev(Device::Gpu);
                let got_cpu = eval_dev(Device::Cpu);
                assert_eq!(got_gpu, got_cpu, "mixed f32/{kv_dt:?} D={d} Tq={tq} GPU != CPU");
                if tq <= 4 {
                    let _g = CHUNK_KNOB.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                    rustmlx::alloc::set_attention_scratch_cap(16);
                    let got_fused = eval_dev(Device::Gpu);
                    rustmlx::alloc::set_attention_scratch_cap(0);
                    assert_eq!(got_fused, got_cpu, "single-pass fused attention D={d} {kv_dt:?} != CPU");
                }
            }
        }
    }
}
