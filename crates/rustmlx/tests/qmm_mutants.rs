#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! The kill matrix of the quantised matmul family's merge step (docs/MUTATION.md).
//!
//! Each fold mutant is compiled into the shared kernels (`rx_qmv_row`, the matrix-vector
//! schedule, and `rx_mm_tiles`, the tiled one) by a test-only context
//! (`kernels::Context::new_fold_mutant`, `#define RX_MUTANT n`), and run through every consumer of
//! those kernels (MLX affine `quantized_matmul`, `gguf_matmul` in Q8_0 / Q4_K / Q6_K, MoE
//! `gather_qmatmul` and `gather_gguf_matmul`) in the decode and prefill schedules. On every input, the CPU stream (the
//! reference) == a host model of the definition, and the GPU == the CPU. Each cell of [`MATRIX`]
//! then proves:
//! - (a) **the input is order-sensitive**: the host model *with the mutated fold* gives different
//!   bits from the definition on at least one input (else the inputs are too weak and the test
//!   fails: the equivalent-mutant filter);
//! - (b) **the injected GPU mutant computes the mutated function**: its bits == that model's;
//! - (c) **the consumer suites' own comparisons catch it**: on every order-sensitive input, each
//!   check `tests/quant.rs`, `gguf_quant` and `moe_ops` apply to a fused output (GPU == the CPU
//!   stream; == `support/qmm.rs`'s host oracle; == its unfused graph, evaluated on the CPU) is
//!   run on the mutant's bits and must report a mismatch. All three pass on the definition's GPU
//!   bits first, so a mismatch is the mutant's doing.
//!
//! (a) and (b) already imply (c) for the CPU stream; the oracle and the unfused graph are separate
//! implementations, so for them (c) is a real check.
//!
//! The reference side is not mutated here: a `seg_dot` that folds in another order fails the
//! `reference == host model` assertion above on every order-sensitive input, and
//! `reference::linalg`'s unit test (verified once with a reversed `seg_dot`: docs/MUTATION.md).
//! Equivalent (never live) mutants, not listed: commuting the operands of one fold `add`, a fold
//! started at `-0` instead of `p_0`, and any reordering of exactly 2 segments, or of the first
//! two (`(-0 + p1) + p0 == p0 + p1`).
//!
//! Inputs force order sensitivity: K = 1024 and 2560 (4 and 10 segments; 10 needs two
//! matrix-vector rounds) and, where the format allows, 800 (a 32-element tail segment). Segment
//! s of every row has magnitude 2^20, 1, -2^20 (exactly the negation of segment s - 2: the same
//! weights, negated x) or 2^-8 by s mod 4: the left fold cancels the large partials exactly and
//! keeps the 2^-8 one, which is lost if added next to a large one; so any other order, a dropped
//! segment or an intermediate bf16 rounding changes the result by far more than one ulp.

#[path = "support/qmm.rs"]
mod qmm;

use kernels::Context;
use reference::dtype::Dtype;
use reference::ops::{add, fma};
use reference::quant::{QuantSpec, dequant_f32};
use reference::rng::Rng;
use rustmlx::gguf::GgmlType;
use rustmlx::{Array, Device, GgufFormat, GgufWeight, quantize};
use std::sync::OnceLock;

/// The pinned segment size, written out here.
const SEG: usize = 256;
/// Segments per matrix-vector round (`RX_QMV_SG_MAX`): the schedule the decode mutants act within.
const QMV_SG_MAX: usize = 8;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Mutant {
    /// M1: fold in descending segment order (the matrix-vector kernel: within each round).
    Reversed,
    /// M2: pairwise, `tot + (p_2i + p_2i+1)` (the balanced tree for 4 segments).
    Pairwise,
    /// M3: segment 1 dropped.
    Dropped,
    /// M4: segments 1 and 2 swapped.
    Swapped,
    /// M5: the running fold rounded to the activation dtype after every add.
    Rounded,
    /// M6: a segment chain not restarted at +0 (continues the previous chain of its accumulator).
    NoRestart,
}

impl Mutant {
    /// Its `RX_MUTANT`.
    fn define(self) -> u32 {
        match self {
            Reversed => 1,
            Pairwise => 2,
            Dropped => 3,
            Swapped => 4,
            Rounded => 5,
            NoRestart => 6,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Consumer {
    Affine,
    Q8_0,
    Q4K,
    Q6K,
    Moe,
    /// GGUF (Q8_0) packed experts: `gather_gguf_matmul`
    GgufMoe,
    /// Opt-in dense split-K (`seg_matmul` / `seg_matvec*`, `docs/FP_CONTRACT_DENSE_SPLIT_K.md`)
    DenseSeg,
    /// Opt-in dense split-K MoE (`gather_seg_matmul` / `gather_seg_matvec`)
    DenseSegMoe,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Sched {
    /// rows <= 16 (MoE: <= 32): `rx_qmv_row` / `rx_qmv_mr`
    Decode,
    /// more rows: `rx_mm_tiles` with segments
    Prefill,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Expect {
    /// Live: (a) to (c) of the module docs must hold.
    Killed,
    /// No form on this schedule (a streaming left fold cannot be reversed without buffering
    /// every partial): the mutant build must give the definition's bits.
    NoForm,
}

use Consumer::*;
use Expect::*;
use Mutant::*;
use Sched::*;

/// The kill matrix: (mutant, consumer, decode, prefill). Every consumer path of the family
/// needs its rows (`matrix_covers_the_family_and_every_cell`).
const MATRIX: &[(Mutant, Consumer, Expect, Expect)] = &[
    (Reversed, Affine, Killed, NoForm),
    (Reversed, Q8_0, Killed, NoForm),
    (Reversed, Q4K, Killed, NoForm),
    (Reversed, Q6K, Killed, NoForm),
    (Reversed, Moe, Killed, NoForm),
    (Reversed, GgufMoe, Killed, NoForm),
    (Reversed, DenseSeg, Killed, NoForm),
    (Reversed, DenseSegMoe, Killed, NoForm),
    (Pairwise, Affine, Killed, Killed),
    (Pairwise, Q8_0, Killed, Killed),
    (Pairwise, Q4K, Killed, Killed),
    (Pairwise, Q6K, Killed, Killed),
    (Pairwise, Moe, Killed, Killed),
    (Pairwise, GgufMoe, Killed, Killed),
    (Pairwise, DenseSeg, Killed, Killed),
    (Pairwise, DenseSegMoe, Killed, Killed),
    (Dropped, Affine, Killed, Killed),
    (Dropped, Q8_0, Killed, Killed),
    (Dropped, Q4K, Killed, Killed),
    (Dropped, Q6K, Killed, Killed),
    (Dropped, Moe, Killed, Killed),
    (Dropped, GgufMoe, Killed, Killed),
    (Dropped, DenseSeg, Killed, Killed),
    (Dropped, DenseSegMoe, Killed, Killed),
    (Swapped, Affine, Killed, Killed),
    (Swapped, Q8_0, Killed, Killed),
    (Swapped, Q4K, Killed, Killed),
    (Swapped, Q6K, Killed, Killed),
    (Swapped, Moe, Killed, Killed),
    (Swapped, GgufMoe, Killed, Killed),
    (Swapped, DenseSeg, Killed, Killed),
    (Swapped, DenseSegMoe, Killed, Killed),
    (Rounded, Affine, Killed, Killed),
    (Rounded, Q8_0, Killed, Killed),
    (Rounded, Q4K, Killed, Killed),
    (Rounded, Q6K, Killed, Killed),
    (Rounded, Moe, Killed, Killed),
    (Rounded, GgufMoe, Killed, Killed),
    (Rounded, DenseSeg, Killed, Killed),
    (Rounded, DenseSegMoe, Killed, Killed),
    (NoRestart, Affine, Killed, Killed),
    (NoRestart, Q8_0, Killed, Killed),
    (NoRestart, Q4K, Killed, Killed),
    (NoRestart, Q6K, Killed, Killed),
    (NoRestart, Moe, Killed, Killed),
    (NoRestart, GgufMoe, Killed, Killed),
    (NoRestart, DenseSeg, Killed, Killed),
    (NoRestart, DenseSegMoe, Killed, Killed),
];

const MUTANTS: [Mutant; 6] = [Reversed, Pairwise, Dropped, Swapped, Rounded, NoRestart];
const CONSUMERS: [Consumer; 8] = [Affine, Q8_0, Q4K, Q6K, Moe, GgufMoe, DenseSeg, DenseSegMoe];

/// One fold-mutant context per `RX_MUTANT`, built once per process (each compiles the library).
fn mutant_ctx(n: u32) -> &'static Context {
    static CTX: [OnceLock<Context>; kernels::FOLD_MUTANTS as usize] = [const { OnceLock::new() }; kernels::FOLD_MUTANTS as usize];
    CTX[n as usize - 1].get_or_init(|| Context::new_fold_mutant(n).unwrap())
}

// ---- inputs ------------------------------------------------------------------------------

/// Segment class of k: magnitude 2^20, 1, -(segment s - 2), 2^-8.
fn class(k: usize) -> usize {
    (k / SEG) % 4
}

/// Weight rows [rows, k] in U(-1, 1); segment s ≡ 2 (mod 4) repeats segment s - 2, so it
/// quantises to the same blocks.
fn weights(r: &mut Rng, rows: usize, k: usize) -> Vec<f32> {
    let mut w = vec![0.0f32; rows * k];
    for row in 0..rows {
        for kk in 0..k {
            w[row * k + kk] = if class(kk) == 2 { w[row * k + kk - 2 * SEG] } else { r.uniform(-1.0, 1.0) };
        }
    }
    w
}

/// Activation rows [rows, k]: segment classes scaled 2^20, 1, negated copy, 2^-8.
fn activations(r: &mut Rng, rows: usize, k: usize) -> Vec<f32> {
    let mut x = vec![0.0f32; rows * k];
    for row in 0..rows {
        for kk in 0..k {
            let u = r.uniform(-1.0, 1.0);
            x[row * k + kk] = match class(kk) {
                0 => u * 1_048_576.0,
                1 => u,
                2 => -x[row * k + kk - 2 * SEG],
                _ => u / 256.0,
            };
        }
    }
    x
}

/// One input of one consumer: its graph on either device and the host model's operands.
struct Case {
    tag: String,
    dt: Dtype,
    k: usize,
    n: usize,
    /// `true` when single-row GGUF `gguf_qmatvec_n8` (`rx_qmv_row_n8`: `4 * nsg` segments/round) is selected.
    is_n8: bool,
    /// x values as loaded from `dt`, [rows, k]
    x: Vec<f32>,
    /// f32 dequantised weights, [experts * n, k]
    w: Vec<f32>,
    /// weight matrix (expert) of each x row
    expert: Vec<usize>,
    build: Box<dyn Fn(Device) -> Array>,
}

fn affine_planes(w: &[f32], rows: usize, k: usize, dt: Dtype, group: usize, bits: u32) -> ([Array; 3], [Array; 3], Vec<f32>) {
    let wa = Array::from_slice(w, &[rows, k], Device::Cpu).unwrap().astype(dt);
    let (wq, sc, bi) = quantize(&wa, group, bits).unwrap();
    let (p, s, b) = (wq.to_bits().unwrap(), sc.to_bits().unwrap(), bi.to_bits().unwrap());
    let spec = QuantSpec { k, group, bits, dt };
    let w32 = (0..rows * k).map(|e| dequant_f32(&spec, &p, &s, &b, e / k, e % k)).collect();
    let on = |d| [wq.on(d), sc.on(d), bi.on(d)];
    (on(Device::Gpu), on(Device::Cpu), w32)
}

fn x_array(x: &[f32], shape: &[usize], dt: Dtype, d: Device) -> Array {
    Array::from_slice(x, shape, d).unwrap().astype(dt)
}

fn cases(consumer: Consumer, sched: Sched) -> Vec<Case> {
    let mut r = Rng::new(0x5eed + consumer as u64 * 16 + sched as u64);
    let n = 40; // two 32-column blocks, the second partial
    let ks: &[usize] = match consumer {
        Affine | Q8_0 | Moe | GgufMoe | DenseSeg | DenseSegMoe => &[1024, 800, 2560],
        Q4K | Q6K => &[1024, 2560],
    };
    let mut v = vec![];
    for &k in ks {
        for dt in [Dtype::F32, Dtype::BF16] {
            // decode: 1 row (`rx_qmv_row`) and 3 rows (`rx_qmv_mr` MR=2 with partial tail) for
            // dense quantised consumers (2 rows for MoE/DenseSeg); prefill: 40 rows (32x64 tiles),
            // plus at K = 1024 in f32 200 rows (64x64 tiles; MoE: 320 rows)
            let row_counts: &[usize] = match sched {
                Decode if matches!(consumer, Affine | Q8_0 | Q4K | Q6K) => &[1, 3],
                Decode => &[2],
                Prefill if k == 1024 && dt == Dtype::F32 => {
                    if matches!(consumer, Moe | GgufMoe | DenseSegMoe) {
                        &[40, 320]
                    } else {
                        &[40, 200]
                    }
                }
                Prefill => &[40],
            };
            for &m in row_counts {
                v.push(case(consumer, &mut r, m, n, k, dt));
            }
            // Wide-N GGUF decode cases so `gguf_qmatvec` (`m = 1, n = 2048`), `gguf_qmatvec_mr4`
            // (`m = 13, n = 4616`), and 2-round `gguf_qmatvec_n8` (`m = 1, n = 40, k = 8704 > 32 * 256`)
            // are all exercised across all 6 mutants.
            if sched == Decode && consumer == Q8_0 && k == 2560 && dt == Dtype::BF16 {
                v.push(case(consumer, &mut r, 1, 2048, k, dt));
                v.push(case(consumer, &mut r, 1, n, 8704, dt));
                v.push(case(consumer, &mut r, 13, 4616, k, dt));
            }
        }
    }
    v
}

fn case(consumer: Consumer, r: &mut Rng, m: usize, n: usize, k: usize, dt: Dtype) -> Case {
    let load = |x: &[f32]| -> Vec<f32> { x.iter().map(|&v| dt.load(dt.store(v))).collect() };
    let tag = format!("{consumer:?} m={m} n={n} k={k} {dt:?}");
    let (group, bits) = (if k.is_multiple_of(64) { 64 } else { 32 }, 4);
    let is_n8 = matches!(consumer, Q8_0 | Q4K | Q6K) && m == 1 && n <= 1024;
    match consumer {
        Affine => {
            let (x, w) = (activations(r, m, k), weights(r, n, k));
            let (g, c, w32) = affine_planes(&w, n, k, dt, group, bits);
            let xc = x.clone();
            let build = Box::new(move |d: Device| {
                let p = if d == Device::Gpu { &g } else { &c };
                x_array(&xc, &[m, k], dt, d).quantized_matmul(&p[0], &p[1], &p[2], group, bits)
            });
            Case { tag, dt, k, n, is_n8, x: load(&x), w: w32, expert: vec![0; m], build }
        }
        Q8_0 | Q4K | Q6K => {
            let (fmt, ty) = match consumer {
                Q8_0 => (GgufFormat::Q8_0, GgmlType::Q8_0),
                Q4K => (GgufFormat::Q4K, GgmlType::Q4_K),
                _ => (GgufFormat::Q6K, GgmlType::Q6_K),
            };
            let (x, w) = (activations(r, m, k), weights(r, n, k));
            let raw = rustmlx::gguf_quantize::encode(ty, &w, k, 1, None).unwrap();
            let (g, c) = (GgufWeight::from_blocks(&raw, fmt, &[n, k], Device::Gpu).unwrap(), GgufWeight::from_blocks(&raw, fmt, &[n, k], Device::Cpu).unwrap());
            let w32 = c.dequantize(Dtype::F32).to_vec().unwrap(); // f32: the unrounded values
            let xc = x.clone();
            let build = Box::new(move |d: Device| x_array(&xc, &[m, k], dt, d).gguf_matmul(if d == Device::Gpu { &g } else { &c }));
            Case { tag, dt, k, n, is_n8, x: load(&x), w: w32, expert: vec![0; m], build }
        }
        GgufMoe => {
            // as Moe, over Q8_0 experts [E, N, K] (expert e = stored rows e*N ..)
            let (e, slots, t) = (3usize, 2usize, if m <= 4 { 2 } else { m / 2 });
            let (x, w) = (activations(r, t * slots, k), weights(r, e * n, k));
            let raw = rustmlx::gguf_quantize::encode(GgmlType::Q8_0, &w, k, 1, None).unwrap();
            let on = |d| GgufWeight::from_blocks(&raw, GgufFormat::Q8_0, &[e, n, k], d).unwrap();
            let (g, c) = (on(Device::Gpu), on(Device::Cpu));
            let w32 = c.dequantize(Dtype::F32).to_vec().unwrap();
            let idx: Vec<u32> = (0..t).flat_map(|tt| [(tt % e) as u32, ((tt + 1) % e) as u32]).collect();
            let idx: Vec<u32> = idx.chunks(2).flat_map(|p| [p[0].min(p[1]), p[0].max(p[1])]).collect();
            let expert = idx.iter().map(|&i| i as usize).collect();
            let xc = x.clone();
            let build = Box::new(move |d: Device| {
                let ix = Array::from_indices(&idx, &[t, slots], d).unwrap();
                x_array(&xc, &[t, slots, k], dt, d).try_gather_gguf_matmul(&ix, if d == Device::Gpu { &g } else { &c }).unwrap()
            });
            Case { tag: format!("{tag} E={e} T={t}"), dt, k, n, is_n8, x: load(&x), w: w32, expert, build }
        }
        Moe => {
            // decode: 2 tokens x 2 slots (4 rows, matrix-vector); prefill: 20 x 2 (bucketed 32-row
            // tiles) and 160 x 2 (about 213 rows per expert: 64-row tiles)
            let (e, slots, t) = (3usize, 2usize, if m <= 4 { 2 } else { m / 2 });
            let (x, w) = (activations(r, t * slots, k), weights(r, e * n, k));
            let (g, c, w32) = affine_planes(&w, e * n, k, dt, group, bits);
            let r3 = |a: &Array| a.reshape(&[e, n, a.shape()[1]]);
            let (g, c) = (g.each_ref().map(r3), c.each_ref().map(r3));
            let idx: Vec<u32> = (0..t).flat_map(|tt| [(tt % e) as u32, ((tt + 1) % e) as u32]).collect();
            let idx: Vec<u32> = idx.chunks(2).flat_map(|p| [p[0].min(p[1]), p[0].max(p[1])]).collect();
            let expert = idx.iter().map(|&i| i as usize).collect();
            let xc = x.clone();
            let build = Box::new(move |d: Device| {
                let p = if d == Device::Gpu { &g } else { &c };
                let ix = Array::from_indices(&idx, &[t, slots], d).unwrap();
                x_array(&xc, &[t, slots, k], dt, d).try_gather_qmatmul(&ix, &p[0], &p[1], &p[2], group, bits).unwrap()
            });
            Case { tag: format!("{tag} E={e} T={t}"), dt, k, n, is_n8, x: load(&x), w: w32, expert, build }
        }
        DenseSeg => {
            let (x, w) = (activations(r, m, k), weights(r, n, k));
            let w32 = load(&w);
            let (xc, wc) = (x.clone(), w.clone());
            let build = Box::new(move |d: Device| {
                let wt = x_array(&wc, &[n, k], dt, d).t();
                x_array(&xc, &[m, k], dt, d).seg_matmul(&wt)
            });
            Case { tag, dt, k, n, is_n8, x: load(&x), w: w32, expert: vec![0; m], build }
        }
        DenseSegMoe => {
            let (e, slots, t) = (3usize, 2usize, if m <= 4 { 2 } else { m / 2 });
            let (x, w) = (activations(r, t * slots, k), weights(r, e * n, k));
            let w32 = load(&w);
            let idx: Vec<u32> = (0..t).flat_map(|tt| [(tt % e) as u32, ((tt + 1) % e) as u32]).collect();
            let idx: Vec<u32> = idx.chunks(2).flat_map(|p| [p[0].min(p[1]), p[0].max(p[1])]).collect();
            let expert = idx.iter().map(|&i| i as usize).collect();
            let (xc, wc) = (x.clone(), w.clone());
            let build = Box::new(move |d: Device| {
                let ix = Array::from_indices(&idx, &[t, slots], d).unwrap();
                let we = x_array(&wc, &[e, n, k], dt, d);
                x_array(&xc, &[t, slots, k], dt, d).try_gather_seg_matmul(&ix, &we).unwrap()
            });
            Case { tag: format!("{tag} E={e} T={t}"), dt, k, n, is_n8, x: load(&x), w: w32, expert, build }
        }
    }
}

// ---- host model: the definition and each mutant ------------------------------------------

/// Segment partials: FMA chains from +0, or (`carry` > 0) each chain from the one `carry`
/// segments earlier, as an accumulator that is not restarted.
fn partials(x: &[f32], w: &[f32], carry: usize) -> Vec<f32> {
    let k = x.len();
    let mut p: Vec<f32> = vec![];
    for (s, lo) in (0..k).step_by(SEG).enumerate() {
        let mut acc = if carry > 0 && s >= carry { p[s - carry] } else { 0.0 };
        for kk in lo..k.min(lo + SEG) {
            acc = fma(x[kk], w[kk], acc);
        }
        p.push(acc);
    }
    p
}

/// The fold of `p` from -0 (the definition: ascending s, one add each), or a mutant's.
/// `round`: segments per matrix-vector round (where a decode reversal acts).
fn fold(p: &[f32], m: Option<Mutant>, round: usize, dt: Dtype) -> f32 {
    let n = p.len();
    let mut tot = -0.0f32;
    if m == Some(Pairwise) {
        for s in (0..n).step_by(2) {
            tot = add(tot, if s + 1 < n { add(p[s], p[s + 1]) } else { p[s] });
        }
        return tot;
    }
    let mut order: Vec<usize> = (0..n).collect();
    match m {
        Some(Reversed) => order = (0..n).step_by(round).flat_map(|s0| (s0..n.min(s0 + round)).rev()).collect(),
        Some(Dropped) => order.retain(|&s| s != 1),
        Some(Swapped) if n >= 3 => order.swap(1, 2),
        _ => {}
    }
    for s in order {
        tot = add(tot, p[s]);
        if m == Some(Rounded) {
            tot = dt.load(dt.store(tot));
        }
    }
    tot
}

/// Stored bits of every output under the definition (`None`) or mutant `m` on schedule `sched`.
fn model(c: &Case, m: Option<Mutant>, sched: Sched) -> Vec<u32> {
    let nseg = c.k.div_ceil(SEG);
    let round = match sched {
        Decode if c.is_n8 => 4 * nseg.div_ceil(4).clamp(1, QMV_SG_MAX),
        Decode => nseg.clamp(1, QMV_SG_MAX), // a matrix-vector round; a lane's accumulator
        Prefill => 1,                        // a tiled thread's accumulator
    };
    let carry = if m == Some(NoRestart) { round } else { 0 };
    let mut y = vec![];
    for (row, &e) in c.expert.iter().enumerate() {
        let x = &c.x[row * c.k..(row + 1) * c.k];
        for j in 0..c.n {
            let w = &c.w[(e * c.n + j) * c.k..(e * c.n + j + 1) * c.k];
            y.push(c.dt.store(fold(&partials(x, w, carry), m, round, c.dt)));
        }
    }
    y
}

// ---- the matrix --------------------------------------------------------------------------

/// `f(x rows, weight matrix)` applied per weight matrix (expert) to the rows that use it, the
/// outputs put back in row order.
fn by_expert(c: &Case, f: impl Fn(&[f32], &[f32]) -> Vec<u32>) -> Vec<u32> {
    let (k, n) = (c.k, c.n);
    let mut y = vec![0u32; c.expert.len() * n];
    for e in 0..=c.expert.iter().copied().max().unwrap_or(0) {
        let rows: Vec<usize> = (0..c.expert.len()).filter(|&r| c.expert[r] == e).collect();
        if rows.is_empty() {
            continue;
        }
        let xs: Vec<f32> = rows.iter().flat_map(|&r| c.x[r * k..(r + 1) * k].iter().copied()).collect();
        let out = f(&xs, &c.w[e * n * k..(e + 1) * n * k]);
        for (i, &r) in rows.iter().enumerate() {
            y[r * n..(r + 1) * n].copy_from_slice(&out[i * n..(i + 1) * n]);
        }
    }
    y
}

/// What the consumer suites compare a fused output with: the CPU stream (`on_both`), and
/// `support/qmm.rs`'s host oracle and unfused graph (`check_def`; the MoE suite's per-row
/// reference is the same function per expert). Names and expected bits.
fn suite_comparisons(c: &Case, cpu: &[u32]) -> Vec<(&'static str, Vec<u32>)> {
    let (k, n, dt) = (c.k, c.n, c.dt);
    let oracle = by_expert(c, |x, w| qmm::oracle(x, w, k, dt));
    let unfused = by_expert(c, |x, w| {
        let xa = x_array(x, &[x.len() / k, k], dt, Device::Cpu);
        qmm::unfused(&xa, &Array::from_slice(w, &[n, k], Device::Cpu).unwrap(), dt).to_bits().unwrap()
    });
    vec![("GPU == CPU stream", cpu.to_vec()), ("== support/qmm.rs oracle", oracle), ("== support/qmm.rs unfused graph", unfused)]
}

/// Runs every cell of `consumer`; returns one line per cell: (mutant, schedule, inputs on which
/// the suite comparisons caught it / order-sensitive inputs / inputs).
fn run_consumer(consumer: Consumer) -> Vec<String> {
    let mut report = vec![];
    for sched in [Decode, Prefill] {
        let cases = cases(consumer, sched);
        let mut tally: Vec<(Mutant, Expect, usize, usize)> = vec![];
        for (m, _, dec, pre) in MATRIX.iter().filter(|row| row.1 == consumer) {
            tally.push((*m, if sched == Decode { *dec } else { *pre }, 0, 0));
        }
        for c in &cases {
            let cpu = (c.build)(Device::Cpu).to_bits().unwrap();
            let truth = model(c, None, sched);
            assert_eq!(cpu, truth, "the reference != the host model of the definition: {}", c.tag);
            let gpu = (c.build)(Device::Gpu).to_bits().unwrap();
            let suite = suite_comparisons(c, &cpu);
            for (name, bits) in &suite {
                assert_eq!(&gpu, bits, "the definition fails `{name}`: {}", c.tag);
            }
            for (m, expect, caught, sensitive) in tally.iter_mut() {
                let want = model(c, Some(*m), sched);
                let cell = format!("{m:?} x {consumer:?} x {sched:?}: {}", c.tag);
                let y = (c.build)(Device::Gpu);
                rustmlx::eval_with_fold_mutant(mutant_ctx(m.define()), &[&y]).unwrap();
                let got = y.to_bits().unwrap();
                if *expect == NoForm {
                    assert_eq!(got, cpu, "a mutant without a form changed the bits ({cell})");
                    continue;
                }
                // (b) the injected kernel computes the mutated function
                assert_eq!(got, want, "the kernel mutant != its host model ({cell})");
                // (a) on an order-sensitive input, (c) every suite comparison reports a mismatch
                if want != truth {
                    *sensitive += 1;
                    for (name, bits) in &suite {
                        assert_ne!(&got, bits, "`{name}` did not catch the mutant ({cell})");
                    }
                    *caught += 1;
                }
            }
        }
        for (m, expect, caught, sensitive) in tally {
            if expect == Killed {
                assert!(
                    sensitive > 0,
                    "{m:?} x {consumer:?} x {sched:?}: the test data is too weak (the mutated fold equals the definition on every input)"
                );
            }
            report.push(format!("{m:?} x {consumer:?} x {sched:?}: {expect:?}, caught on {caught}/{sensitive} order-sensitive of {} inputs", cases.len()));
        }
    }
    eprintln!("{}", report.join("\n"));
    report
}

#[test]
fn fold_mutants_killed_affine() {
    run_consumer(Affine);
}

#[test]
fn fold_mutants_killed_gguf_q8_0() {
    run_consumer(Q8_0);
}

#[test]
fn fold_mutants_killed_gguf_q4_k() {
    run_consumer(Q4K);
}

#[test]
fn fold_mutants_killed_gguf_q6_k() {
    run_consumer(Q6K);
}

#[test]
fn fold_mutants_killed_moe() {
    run_consumer(Moe);
}

#[test]
fn fold_mutants_killed_gguf_moe() {
    run_consumer(GgufMoe);
}

#[test]
fn fold_mutants_killed_dense_seg() {
    run_consumer(DenseSeg);
}

#[test]
fn fold_mutants_killed_dense_seg_moe() {
    run_consumer(DenseSegMoe);
}

/// The MoE decode gate + up kernel (`gather_gguf_qmatvec_swiglu`: two folds through
/// `rx_qmv_rows`) inherits the `GgufMoe x Decode` cells: under every mutant its bits equal
/// swiglu of the mutated `gather_gguf_qmatvec` outputs (same build), and on the order-sensitive
/// inputs below every mutant changes them (bf16, so M5 is live; K = 3072: 12 segments, two
/// rounds, for M6).
#[test]
fn fold_mutants_reach_the_fused_gate_up() {
    let mut r = Rng::new(0x5eed_f00d);
    let (e, n, t, s, dt) = (3usize, 40usize, 2usize, 2usize, Dtype::BF16);
    for k in [1024, 3072] {
        let x = activations(&mut r, t, k);
        let raw: Vec<Vec<u8>> = (0..2).map(|_| rustmlx::gguf_quantize::encode(GgmlType::Q8_0, &weights(&mut r, e * n, k), k, 1, None).unwrap()).collect();
        let w: Vec<GgufWeight> = raw.iter().map(|b| GgufWeight::from_blocks(b, GgufFormat::Q8_0, &[e, n, k], Device::Gpu).unwrap()).collect();
        let ix = Array::from_indices(&[2, 0, 1, 2], &[t, s], Device::Gpu).unwrap();
        let hb = || x_array(&x, &[t, 1, k], dt, Device::Gpu).broadcast_to(&[t, s, k]);
        let fused = || hb().try_gather_gguf_swiglu(&ix, &w[0], &w[1]).unwrap();
        let separate = || Array::swiglu(&hb().try_gather_gguf_matmul(&ix, &w[0]).unwrap(), &hb().try_gather_gguf_matmul(&ix, &w[1]).unwrap());
        let def = fused().to_bits().unwrap();
        assert_eq!(def, separate().to_bits().unwrap(), "the definition: fused != separate (K {k})");
        for m in MUTANTS {
            let (y, z) = (fused(), separate());
            rustmlx::eval_with_fold_mutant(mutant_ctx(m.define()), &[&y, &z]).unwrap();
            let got = y.to_bits().unwrap();
            assert_eq!(got, z.to_bits().unwrap(), "{m:?}: the fused kernel does not run the family's fold (K {k})");
            if m != NoRestart || k > QMV_SG_MAX * SEG {
                assert_ne!(got, def, "{m:?} x fused gate+up: not caught (K {k})");
            }
        }
        // MLX-affine `gather_qmatvec_swiglu` inherits `Moe x Decode` identically
        let r3 = |a: &Array| a.reshape(&[e, n, a.shape()[1]]);
        let [gw, gs, gb] = affine_planes(&weights(&mut r, e * n, k), e * n, k, dt, 64, 4).0.each_ref().map(r3);
        let [uw, us, ub] = affine_planes(&weights(&mut r, e * n, k), e * n, k, dt, 64, 4).0.each_ref().map(r3);
        let qfused = || hb().try_gather_q_swiglu(&ix, (&gw, &gs, &gb, 64, 4), (&uw, &us, &ub, 64, 4)).unwrap();
        let qsep = || {
            Array::swiglu(
                &hb().try_gather_qmatmul(&ix, &gw, &gs, &gb, 64, 4).unwrap(),
                &hb().try_gather_qmatmul(&ix, &uw, &us, &ub, 64, 4).unwrap(),
            )
        };
        let qdef = qfused().to_bits().unwrap();
        assert_eq!(qdef, qsep().to_bits().unwrap(), "MLX definition: fused != separate (K {k})");
        for m in MUTANTS {
            let (y, z) = (qfused(), qsep());
            rustmlx::eval_with_fold_mutant(mutant_ctx(m.define()), &[&y, &z]).unwrap();
            let got = y.to_bits().unwrap();
            assert_eq!(got, z.to_bits().unwrap(), "{m:?}: gather_qmatvec_swiglu does not run the family's fold (K {k})");
            if m != NoRestart || k > QMV_SG_MAX * SEG {
                assert_ne!(got, qdef, "{m:?} x MLX fused gate+up: not caught (K {k})");
            }
        }
    }
}

/// The matrix has exactly one row per (mutant, consumer), and every consumer of the family named
/// in docs/fp-contract/quant.md "Quantised matmul family" maps to rows here: a new consumer path
/// (a new op or kernel name in that section) fails this test until it is added.
#[test]
fn matrix_covers_the_family_and_every_cell() {
    for m in MUTANTS {
        for c in CONSUMERS {
            let n = MATRIX.iter().filter(|row| row.0 == m && row.1 == c).count();
            assert_eq!(n, 1, "{m:?} x {c:?}: {n} rows in MATRIX");
        }
    }
    assert_eq!(MATRIX.len(), MUTANTS.len() * CONSUMERS.len());
    // the names of the family in the contract's section: (name, consumers, schedules)
    let known: &[(&str, &[Consumer], &[Sched])] = &[
        ("quantized_matmul", &[Affine], &[Decode, Prefill]),
        ("qmatvec", &[Affine], &[Decode]),
        ("qmatvec_mr2", &[Affine], &[Decode]),
        ("qmatmul", &[Affine], &[Prefill]),
        ("gguf_matmul", &[Q8_0, Q4K, Q6K], &[Decode, Prefill]),
        ("gguf_qmatvec", &[Q8_0, Q4K, Q6K], &[Decode]),
        ("gguf_qmatvec_n8", &[Q8_0, Q4K, Q6K], &[Decode]),
        ("gguf_qmatvec_mr2", &[Q8_0, Q4K, Q6K], &[Decode]),
        ("gguf_qmatvec_mr4", &[Q8_0, Q4K, Q6K], &[Decode]),
        ("gguf_qmatmul", &[Q8_0, Q4K, Q6K], &[Prefill]),
        ("gather_qmatmul", &[Moe], &[Decode, Prefill]),
        ("gather_qmatvec", &[Moe], &[Decode]),
        ("gather_qmatvec_swiglu", &[Moe], &[Decode]),
        ("gather_gguf_matmul", &[GgufMoe], &[Decode, Prefill]),
        ("gather_gguf_qmatvec", &[GgufMoe], &[Decode]),
        ("gather_gguf_qmatmul", &[GgufMoe], &[Prefill]),
        ("gather_gguf_qmatvec_swiglu", &[GgufMoe], &[Decode]),
        ("rx_qmv_row", &[Affine, Q8_0, Q4K, Q6K, Moe, GgufMoe], &[Decode]),
        ("rx_qmv_row_n8", &[Q8_0, Q4K, Q6K], &[Decode]),
        ("rx_qmv_mr", &[Affine, Q8_0, Q4K, Q6K], &[Decode]),
        ("rx_mm_tiles", &[Affine, Q8_0, Q4K, Q6K, Moe, GgufMoe], &[Prefill]),
    ];
    let doc = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../docs/fp-contract/quant.md")).unwrap();
    let start = doc.find("## Quantised matmul family").expect("the section");
    // the consumers paragraph (what follows "Nothing else changes" is outside the family)
    let end = start + doc[start..].find("Nothing else changes").expect("the section's consumers paragraph");
    let mut seen = 0;
    for name in doc[start..end].split('`').skip(1).step_by(2) {
        if !(name.contains("matmul") || name.contains("matvec")) || name.contains(' ') || name.contains('(') {
            continue;
        }
        let (_, consumers, scheds) = known.iter().find(|(k, ..)| *k == name).unwrap_or_else(|| {
            panic!("FP_CONTRACT names `{name}` in the quantised matmul family: add its consumer and schedules to the kill matrix")
        });
        for c in *consumers {
            for s in *scheds {
                assert!(MATRIX.iter().any(|row| row.1 == *c && (if *s == Decode { row.2 } else { row.3 }) == Killed), "{name}: no killed cell for {c:?} x {s:?}");
            }
        }
        seen += 1;
    }
    assert!(seen >= 8, "found only {seen} family names in FP_CONTRACT's section: the scan is stale");
}

/// The hook is a test-only path: the process context is never a mutant, and the hidden eval
/// entry refuses it.
#[test]
fn fold_mutant_hook_is_isolated() {
    assert_eq!(rustmlx::context().unwrap().fold_mutant(), 0);
    let y = Array::from_slice(&[1.0f32], &[1], Device::Gpu).unwrap();
    assert!(rustmlx::eval_with_fold_mutant(rustmlx::context().unwrap(), &[&y]).is_err());
    assert!(Context::new_fold_mutant(0).is_err() && Context::new_fold_mutant(kernels::FOLD_MUTANTS + 1).is_err());
}
