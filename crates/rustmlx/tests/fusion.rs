#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Eval-time fusion: fused == unfused, bit for bit (eval_with fuse on/off), on random
//! elementwise graphs with broadcasting, casts, comparisons, where, strided copies and
//! adversarial values; unwritten region members re-evaluate identically; regions never
//! form across a non-fusible dependency (no cycles).

use reference::dtype::Dtype;
use reference::rng::Rng;
use rustmlx::{Array, BinaryOp, CompareOp, Device, EvalOptions, eval_with};

/// These tests count process-wide dispatches: run them one at a time.
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());
fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

fn special(r: &mut Rng) -> f32 {
    match r.next_u32() % 10 {
        0 => f32::NAN,
        1 => f32::INFINITY * if r.next_u32().is_multiple_of(2) { 1.0 } else { -1.0 },
        2 => f32::from_bits(r.next_u32() % 0x0080_0000), // subnormal
        3 => -0.0,
        4 => 0.0,
        _ => r.uniform(-3.0, 3.0),
    }
}

/// A random DAG of fusible ops over a few leaves; returns the roots to evaluate.
fn random_graph(r: &mut Rng, dt: Dtype) -> Vec<Array> {
    let g = Device::Gpu;
    let shape = [3usize, 4, 5];
    let mut leaf = |s: &[usize]| {
        let n: usize = s.iter().product();
        Array::from_slice(&(0..n).map(|_| special(r)).collect::<Vec<_>>(), s, g).unwrap().astype(dt)
    };
    let mut pool: Vec<Array> = vec![leaf(&shape), leaf(&shape), leaf(&[4, 5]), leaf(&[5]), leaf(&[1, 4, 1])];
    // a strided view as an input (copy of a transposed array)
    pool.push(leaf(&[5, 4, 3]).transpose(&[2, 1, 0]));
    let mut r2 = Rng::new(r.next_u64());
    for _ in 0..30 {
        let pick = |r: &mut Rng, p: &[Array]| p[r.next_u32() as usize % p.len()].clone();
        let a = pick(&mut r2, &pool);
        let b = pick(&mut r2, &pool);
        let y = match r2.next_u32() % 10 {
            0 => a.try_binary(&b, BinaryOp::Add),
            1 => a.try_binary(&b, BinaryOp::Mul),
            2 => a.try_binary(&b, BinaryOp::Div),
            3 => a.try_binary(&b, BinaryOp::Sub),
            4 => a.try_maximum(&b),
            5 => a.try_exp(),
            6 => a.try_neg().and_then(|x| x.try_abs()),
            7 => a.try_compare(&b, CompareOp::Lt).and_then(|c| Array::try_where(&c, &a, &b)),
            8 => a.try_astype(if dt == Dtype::F32 { Dtype::BF16 } else { Dtype::F32 }).and_then(|x| x.try_astype(dt)),
            _ => a.try_contiguous().and_then(|x| x.try_relu()),
        };
        if let Ok(y) = y {
            pool.push(y);
        }
    }
    pool.split_off(pool.len() - 4)
}

fn bits_with(roots: &[Array], fuse: bool) -> Vec<Vec<u32>> {
    // callers build a fresh graph for each run (random_graph called twice), so the second
    // evaluation never reads already-evaluated bits
    let refs: Vec<&Array> = roots.iter().collect();
    eval_with(&refs, EvalOptions { fuse }).unwrap();
    roots.iter().map(|a| a.to_bits().unwrap()).collect()
}

#[test]
fn fused_equals_unfused_on_random_graphs() {
    let _s = serial();
    // each new random pattern compiles once (~0.4 s): coverage comes from structure, not volume
    for seed in 0..12u64 {
        for dt in [Dtype::F32, Dtype::BF16, Dtype::F16] {
            let unfused = bits_with(&random_graph(&mut Rng::new(seed), dt), false);
            let fused = bits_with(&random_graph(&mut Rng::new(seed), dt), true);
            assert_eq!(fused, unfused, "seed {seed} {dt:?}");
        }
    }
}

/// A chain whose intermediates nobody else holds is one dispatch that writes only its
/// result (an unwritten member cannot be observed: holding it is what makes it written;
/// see `externally_held_members_are_materialised`).
#[test]
fn fusion_reduces_dispatches() {
    let _s = serial();
    let g = Device::Gpu;
    let x = Array::from_slice(&[0.5, -1.25, 3.0, f32::NAN], &[4], g).unwrap();
    x.eval().unwrap();
    let build = || (&(&x + &x) * &x).exp();
    let c = build();
    let d0 = rustmlx::alloc::dispatches();
    eval_with(&[&c], EvalOptions { fuse: true }).unwrap();
    assert_eq!(rustmlx::alloc::dispatches() - d0, 1, "a 3-op chain is one dispatch");
    let u = build();
    eval_with(&[&u], EvalOptions { fuse: false }).unwrap();
    assert_eq!(c.to_bits().unwrap(), u.to_bits().unwrap());
}

#[test]
fn no_region_across_a_non_fusible_dependency() {
    let _s = serial();
    let g = Device::Gpu;
    let mut r = Rng::new(9);
    let v: Vec<f32> = (0..16).map(|_| r.uniform(-1.0, 1.0)).collect();
    let build = || {
        let x = Array::from_slice(&v, &[4, 4], g).unwrap();
        let a = (&x + &x).exp(); // fusible
        let m = a.matmul(&x); // not fusible, depends on a
        let b = &(&a * &m) + &a; // fusible, depends on a and m: cannot join a's region before m
        b.try_sum_axes(&[0, 1], false).unwrap()
    };
    let f = build();
    let u = build();
    eval_with(&[&f], EvalOptions { fuse: true }).unwrap();
    eval_with(&[&u], EvalOptions { fuse: false }).unwrap();
    assert_eq!(f.to_bits().unwrap(), u.to_bits().unwrap());
}

#[test]
fn kernel_cache_counts_hits_and_clears() {
    let _s = serial();
    let g = Device::Gpu;
    let run = || {
        let x = Array::from_slice(&[1.0, 2.0], &[2], g).unwrap();
        let y = (&(&x * &x) + &x).exp();
        eval_with(&[&y], EvalOptions { fuse: true }).unwrap();
        y.to_bits().unwrap()
    };
    let first = run();
    let (k0, p0) = (rustmlx::fusion_cache_stats().unwrap(), rustmlx::plan_cache_stats());
    assert_eq!(run(), first);
    let (k1, p1) = (rustmlx::fusion_cache_stats().unwrap(), rustmlx::plan_cache_stats());
    assert_eq!((p1.0 - p0.0, p1.1 - p0.1), (1, 0), "the same graph structure is a plan hit");
    assert_eq!(k1.misses, k0.misses, "nothing recompiled");
    rustmlx::clear_kernel_cache().unwrap();
    assert_eq!(rustmlx::fusion_cache_stats().unwrap().entries, 0);
    assert_eq!(rustmlx::plan_cache_stats().2, 0, "plans (holding pipelines) are dropped too");
    // a clear racing an eval: every eval still gives the same bits, and nothing planned
    // before the clear is stored after it (checked by the generation guard)
    assert_eq!(run(), first, "recompiled after a clear: same bits");
    let k2 = rustmlx::fusion_cache_stats().unwrap();
    assert_eq!(k2.misses - k1.misses, 1);
}

/// A cached name whose stored key differs (a 64-bit hash collision) is an error, never a
/// silently wrong kernel.
#[test]
fn generated_kernel_name_collision_is_an_error() {
    let _s = serial();
    let ctx = rustmlx::context().unwrap();
    let src = "kernel void rx_collision_probe(device uint* y [[buffer(0)]]) { y[0] = 1u; }".to_string();
    ctx.compile_generated(&[("rx_collision_probe".into(), vec![1, 2, 3], src)]).unwrap();
    assert!(ctx.generated_lookup("rx_collision_probe", &[1, 2, 3]).unwrap(), "same key: hit");
    assert!(ctx.generated_lookup("rx_collision_probe", &[9, 9, 9]).is_err(), "same name, different key: error");
}

/// Review fix: a member held outside the graph (like optimizer state) is materialised by
/// the eval even though only its own region consumes it in this graph.
#[test]
fn externally_held_members_are_materialised() {
    let _s = serial();
    let g = Device::Gpu;
    let a = Array::from_slice(&[1.0, 2.0, 3.0], &[3], g).unwrap();
    let held = &a * &a; // like AdamW's m: held by the caller, consumed only inside the region
    let y = (&held + &a).exp();
    eval_with(&[&y], EvalOptions { fuse: true }).unwrap();
    assert!(held.is_evaluated(), "a held member must be written");
    assert_eq!(held.to_vec().unwrap(), vec![1.0, 4.0, 9.0]);
}

/// Review fix: concurrent evals keep working (same bits) while another thread clears the
/// generated-kernel cache.
#[test]
fn evals_survive_concurrent_cache_clears() {
    let _s = serial();
    let g = Device::Gpu;
    let reference = {
        let x = Array::from_slice(&[0.5, 1.5, -2.0, 3.25], &[4], g).unwrap();
        let y = (&(&x * &x) - &x).exp();
        eval_with(&[&y], EvalOptions { fuse: false }).unwrap();
        y.to_bits().unwrap()
    };
    let stop = std::sync::atomic::AtomicBool::new(false);
    let stop = &stop;
    std::thread::scope(|s| {
        s.spawn(move || {
            while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                rustmlx::clear_kernel_cache().unwrap();
            }
        });
        let workers: Vec<_> = (0..4)
            .map(|_| {
                s.spawn(|| {
                    for _ in 0..30 {
                        let x = Array::from_slice(&[0.5, 1.5, -2.0, 3.25], &[4], g).unwrap();
                        let y = (&(&x * &x) - &x).exp();
                        y.eval().unwrap();
                        assert_eq!(y.to_bits().unwrap(), reference);
                    }
                })
            })
            .collect();
        for w in workers {
            w.join().unwrap();
        }
        stop.store(true, std::sync::atomic::Ordering::Relaxed);
    });
}

/// Epilogues: a matmul or sum/mean/max reduction heads a region; its kernel hands each
/// stored output to the elementwise chain (through reshape aliases, broadcast externals,
/// casts). Fused == unfused bits in three dtypes, with fewer dispatches.
#[test]
fn epilogue_regions_equal_unfused() {
    let _s = serial();
    let g = Device::Gpu;
    for (seed, dt) in [(1u64, Dtype::F32), (2, Dtype::BF16), (3, Dtype::F16)] {
        let build = || -> Vec<Array> {
            let mut r = Rng::new(seed);
            let mut r2 = Rng::new(seed ^ 0x5eed);
            let mut leaf = |s: &[usize]| {
                let n: usize = s.iter().product();
                Array::from_slice(&(0..n).map(|_| special(&mut r2)).collect::<Vec<_>>(), s, g).unwrap().astype(dt)
            };
            let (a, b, bias) = (leaf(&[2, 5, 7]), leaf(&[7, 6]), leaf(&[6]));
            // finite rows for the reductions (specials would make every row NaN or inf)
            let x = Array::from_slice(&(0..132).map(|_| r.uniform(-3.0, 3.0)).collect::<Vec<_>>(), &[3, 4, 11], g).unwrap().astype(dt);
            // matmul head (strided operand) -> bias add -> relu -> cast round trip
            let mm = a.try_matmul(&b).unwrap();
            let y1 = mm.try_binary(&bias, BinaryOp::Add).unwrap().try_relu().unwrap();
            let y1 = y1.try_astype(Dtype::F32).unwrap().try_exp().unwrap();
            // a transposed operand
            let mm2 = a.try_matmul(&leaf(&[6, 7]).transpose(&[1, 0])).unwrap().try_neg().unwrap();
            // reduction heads -> reshape alias -> elementwise (with a broadcast external)
            let s = x.try_sum_axes(&[-1], false).unwrap();
            let y2 = s.try_reshape(&[12]).unwrap().try_binary(&leaf(&[12]), BinaryOp::Mul).unwrap();
            let m = x.try_mean_axes(&[-1], true).unwrap().try_binary(&leaf(&[1, 4, 1]), BinaryOp::Sub).unwrap();
            let mx = x.try_max_axes(&[-1], false).unwrap().try_abs().unwrap().try_sqrt().unwrap();
            // the head is also consumed outside the region (must be written)
            let shared = x.try_sum_axes(&[-1], false).unwrap();
            let z = shared.try_exp().unwrap();
            let w = shared.try_matmul(&leaf(&[4, 2])).unwrap();
            // a transposed (non-alias) view of a head feeds an elementwise op: not an alias
            let tv = mm.try_transpose(&[0, 2, 1]).unwrap().try_binary(&leaf(&[2, 6, 5]), BinaryOp::Add).unwrap();
            vec![y1, mm2, y2, m, mx, z, w, tv]
        };
        let unfused = build();
        eval_with(&unfused.iter().collect::<Vec<_>>(), EvalOptions { fuse: false }).unwrap();
        let d0 = rustmlx::alloc::dispatches();
        let fused = build();
        eval_with(&fused.iter().collect::<Vec<_>>(), EvalOptions { fuse: true }).unwrap();
        let d_fused = rustmlx::alloc::dispatches() - d0;
        let d1 = rustmlx::alloc::dispatches();
        let again = build();
        eval_with(&again.iter().collect::<Vec<_>>(), EvalOptions { fuse: false }).unwrap();
        let d_unfused = rustmlx::alloc::dispatches() - d1;
        for (k, (f, u)) in fused.iter().zip(&unfused).enumerate() {
            assert_eq!(f.to_bits().unwrap(), u.to_bits().unwrap(), "{dt:?} output {k}");
        }
        assert!(d_fused + 6 <= d_unfused, "{dt:?}: {d_fused} fused vs {d_unfused} unfused dispatches");
    }
}

/// The plan cache keys on structure, including metadata that changes codegen: the same ops
/// over a transposed (strided) external, a different dtype, or a shared vs distinct input
/// are different plans, and each gives the unfused bits.
#[test]
fn plan_cache_distinguishes_structure() {
    let _s = serial();
    let g = Device::Gpu;
    let v: Vec<f32> = (0..12).map(|i| i as f32 * 0.7 - 3.0).collect();
    let graphs: Vec<Box<dyn Fn() -> Array>> = vec![
        Box::new(|| {
            let x = Array::from_slice(&v, &[3, 4], g).unwrap();
            let y = Array::from_slice(&v, &[3, 4], g).unwrap();
            (&(&x * &y) + &x).exp()
        }),
        Box::new(|| {
            let x = Array::from_slice(&v, &[3, 4], g).unwrap();
            (&(&x * &x) + &x).exp() // x shared: one external instead of two
        }),
        Box::new(|| {
            let x = Array::from_slice(&v, &[3, 4], g).unwrap();
            let y = Array::from_slice(&v, &[4, 3], g).unwrap().transpose(&[1, 0]);
            y.eval().unwrap(); // an evaluated strided [3, 4]: differs from graph 0 only in strides
            (&(&x * &y) + &x).exp()
        }),
        Box::new(|| {
            let x = Array::from_slice(&v, &[3, 4], g).unwrap().astype(Dtype::BF16);
            let y = Array::from_slice(&v, &[3, 4], g).unwrap().astype(Dtype::BF16);
            (&(&x * &y) + &x).exp()
        }),
    ];
    for _ in 0..2 {
        for (k, build) in graphs.iter().enumerate() {
            let f = build();
            eval_with(&[&f], EvalOptions { fuse: true }).unwrap();
            let u = build();
            eval_with(&[&u], EvalOptions { fuse: false }).unwrap();
            assert_eq!(f.to_bits().unwrap(), u.to_bits().unwrap(), "graph {k}");
        }
    }
}

/// The plan-cache key holds exactly what planning reads. A value varying per eval that reaches
/// a region (here an external's offset, bound in the region's layout) is in the key: a changed
/// value plans afresh, a repeated one hits. A varying value no region reads (an opaque node's
/// shape: a K/V view's length, through attention; the mask offset) is not: the plan is reused.
/// Bits equal the unfused graph every time.
#[test]
fn plan_cache_keys_exactly_what_regions_read() {
    let _s = serial();
    let g = Device::Gpu;
    let leaf = |n: usize, shape: &[usize], seed: f32| {
        let a = Array::from_slice(&(0..n).map(|i| ((i as f32 + seed) * 0.37).sin()).collect::<Vec<_>>(), shape, g).unwrap();
        a.eval().unwrap();
        a
    };
    let (big, c) = (leaf(64 * 32, &[64, 32], 0.5), leaf(32, &[1, 32], 1.5));
    let (q, kv, w) = (leaf(32, &[1, 2, 1, 16], 2.5), leaf(1024, &[1, 2, 32, 16], 3.5), leaf(32, &[1, 2, 1, 16], 4.5));
    // (plan-cache hits, misses) of the fused eval; asserts fused == unfused
    let run = |build: &dyn Fn() -> Array| {
        let y = build();
        let s0 = rustmlx::plan_cache_thread_stats();
        eval_with(&[&y], EvalOptions { fuse: true }).unwrap();
        let s1 = rustmlx::plan_cache_thread_stats();
        let u = build();
        eval_with(&[&u], EvalOptions { fuse: false }).unwrap();
        assert_eq!(y.to_bits().unwrap(), u.to_bits().unwrap());
        if cfg!(debug_assertions) {
            assert_eq!(s1.2 - s0.2, s1.0 - s0.0, "every hit verified");
        }
        (s1.0 - s0.0, s1.1 - s0.1)
    };
    let (big, c, q, kv, w) = (&big, &c, &q, &kv, &w);
    let row = |t: usize| move || (&(&big.slice(0, t, t + 1) + c) * c).exp();
    assert_eq!(run(&row(3)), (0, 1));
    assert_eq!(run(&row(7)), (0, 1), "another offset of a region's external: planned afresh");
    assert_eq!(run(&row(3)), (1, 0), "a repeated offset: the cached plan");
    // a member's own shape (an alias view's: not implied by its inputs') changes the layout
    let resh = |s: &'static [usize]| move || (&big.slice(0, 0, 1) + c).reshape(s).exp();
    assert_eq!(run(&resh(&[2, 16])), (0, 1));
    assert_eq!(run(&resh(&[4, 8])), (0, 1), "another member shape: planned afresh");
    // a member held outside the graph is written: another write mask, another plan; the
    // dispatches equal a fresh plan's (the held member is not computed again)
    let held = |hold: bool| {
        let a = &big.slice(0, 1, 2) + c;
        let y = (&a * c).exp();
        let a = hold.then_some(a); // (dropped when not held)
        let s0 = (rustmlx::plan_cache_thread_stats(), rustmlx::alloc::dispatches());
        eval_with(&[&y], EvalOptions { fuse: true }).unwrap();
        let s1 = rustmlx::plan_cache_thread_stats();
        if let Some(a) = a {
            a.eval().unwrap(); // written by the region: no dispatch
        }
        (s1.0 - s0.0.0, s1.1 - s0.0.1, rustmlx::alloc::dispatches() - s0.1)
    };
    assert_eq!(held(false).1, 1);
    assert_eq!(held(true), (0, 1, 1), "a held member: planned afresh, written by the one dispatch");
    assert_eq!(held(false), (1, 0, 1));
    assert_eq!(held(true), (1, 0, 1));
    let attn = |n: usize| {
        move || {
            let k = kv.slice(2, 0, n); // [1, 2, n, 16] of a [.., 32, 16] buffer
            let o = Array::attention(q, &k, &k, 0.25, rustmlx::AttnMask::Causal { offset: n as u32 - 1, window: 0 });
            (&(&o * w) + w).exp()
        }
    };
    assert_eq!(run(&attn(5)).0, 0);
    assert_eq!(run(&attn(9)), (1, 0), "a K/V view's length and the mask offset are not planning inputs");
    assert_eq!(run(&attn(17)), (1, 0));
}

/// Review fix: the transformer residual `x + x @ W` (square W, x elementwise) must not put
/// the matmul head and its own operand in one region.
#[test]
fn residual_after_square_matmul() {
    let _s = serial();
    let g = Device::Gpu;
    let mut r = Rng::new(21);
    let va: Vec<f32> = (0..24).map(|_| r.uniform(-1.0, 1.0)).collect();
    let vw: Vec<f32> = (0..16).map(|_| r.uniform(-1.0, 1.0)).collect();
    let build = || {
        let a = Array::from_slice(&va, &[2, 4, 3], g).unwrap();
        // W @ x: the weight's operand view precedes x in evaluation order, so only the
        // head-operand rule keeps x out of the matmul's region
        let w = Array::from_slice(&[vw.clone(), vw.clone()].concat(), &[2, 4, 4], g).unwrap();
        let x = &a + &a;
        let mm = w.try_matmul(&x).unwrap();
        (&mm + &x).exp()
    };
    let f = build();
    eval_with(&[&f], EvalOptions { fuse: true }).unwrap();
    let u = build();
    eval_with(&[&u], EvalOptions { fuse: false }).unwrap();
    assert_eq!(f.to_bits().unwrap(), u.to_bits().unwrap());
}

/// Review fix: an alias view and its source both needed outside the region (each feeding a
/// matmul) share one buffer and both read back correctly.
#[test]
fn alias_and_source_both_needed() {
    let _s = serial();
    let g = Device::Gpu;
    let v: Vec<f32> = (0..24).map(|i| i as f32 * 0.25 - 2.0).collect();
    let w: Vec<f32> = (0..24).map(|i| 1.0 - i as f32 * 0.125).collect();
    let build = || {
        let a = Array::from_slice(&v, &[4, 6], g).unwrap();
        let e = (&a * &a).exp();
        let r = e.try_reshape(&[2, 12]).unwrap();
        let m1 = e.try_matmul(&Array::from_slice(&w, &[6, 4], g).unwrap()).unwrap();
        let m2 = r.try_matmul(&Array::from_slice(&w, &[12, 2], g).unwrap()).unwrap();
        vec![m1, m2, r]
    };
    let f = build();
    eval_with(&f.iter().collect::<Vec<_>>(), EvalOptions { fuse: true }).unwrap();
    let u = build();
    eval_with(&u.iter().collect::<Vec<_>>(), EvalOptions { fuse: false }).unwrap();
    for (a, b) in f.iter().zip(&u) {
        assert_eq!(a.to_bits().unwrap(), b.to_bits().unwrap());
    }
}

/// Review fix: threads racing to evaluate graphs that share a matmul head (one commits it
/// while another has planned a region around it) all succeed with the unfused bits.
#[test]
fn concurrent_evals_sharing_a_head() {
    let _s = serial();
    let g = Device::Gpu;
    let data = |round: usize| (0..64).map(|i| (i as f32 * 0.37 + round as f32).sin()).collect::<Vec<_>>();
    let tail = |mm: &Array, t: usize| if t.is_multiple_of(2) { mm.try_relu().unwrap() } else { mm.try_neg().unwrap().try_exp().unwrap() };
    for round in 0..20 {
        let want: Vec<Vec<u32>> = (0..2)
            .map(|t| {
                let a = Array::from_slice(&data(round), &[8, 8], g).unwrap();
                let y = tail(&a.try_matmul(&a).unwrap(), t);
                eval_with(&[&y], EvalOptions { fuse: false }).unwrap();
                y.to_bits().unwrap()
            })
            .collect();
        let a = Array::from_slice(&data(round), &[8, 8], g).unwrap();
        let mm = a.try_matmul(&a).unwrap(); // shared head, pending
        std::thread::scope(|s| {
            let hs: Vec<_> = (0..4)
                .map(|t| {
                    let mm = mm.clone();
                    s.spawn(move || {
                        let y = tail(&mm, t);
                        y.eval().unwrap();
                        (t, y.to_bits().unwrap())
                    })
                })
                .collect();
            for h in hs {
                let (t, bits) = h.join().unwrap();
                assert_eq!(bits, want[t % 2], "round {round} thread {t}");
            }
        });
    }
}

/// Exercises every `ExtAddr` fast path (`Const`, `Contig` with leading size-1 axes, `Periodic`,
/// `Block`, `BlockPeriodic`, and fallback `Strided` separated/transposed axes) in both prologue
/// and epilogue of a 4-D `RmsNorm` region, asserting 0-ULP parity across fused GPU, unfused GPU,
/// and CPU.
#[test]
fn external_addressing_modes_match_unfused_and_cpu_zero_ulp() {
    let _s = serial();
    let vals = |n: usize, k: f32| -> Vec<f32> { (0..n).map(|i| ((i as f32 + 1.0) * k).sin() * 1.3).collect() };
    for (b, t) in [(1usize, 1usize), (2, 3)] {
        let shape = [b, t, 4, 8];
        let tot = b * t * 4 * 8;
        let (xv, wv, pv, bv, bpv, sv, tv) = (
            vals(tot, 0.11),
            vals(8, 0.17),
            vals(32, 0.23),
            vals(b * t * 4, 0.29),
            vals(4, 0.31),
            vals(b * 8, 0.37),
            vals(32, 0.41),
        );
        let build = |dev: Device| -> Array {
            let x = Array::from_slice(&xv, &shape, dev).unwrap();
            let w_unit = Array::from_slice(&wv, &[8], dev).unwrap();
            let c_scalar = Array::scalar(0.75, dev).unwrap(); // Const
            let p_ext = Array::from_slice(&pv, &[4, 8], dev).unwrap(); // Contig at (1,1), Periodic at (2,3)
            let blk = Array::from_slice(&bv, &[b, t, 4, 1], dev).unwrap(); // Block(8)
            let bper = Array::from_slice(&bpv, &[1, 4, 1], dev).unwrap(); // Block(8) at (1,1), BlockPeriodic(8,4) at (2,3)
            let sep = Array::from_slice(&sv, &[b, 1, 1, 8], dev).unwrap(); // Strided (at b=2)
            let tr = Array::from_slice(&tv, &[8, 4], dev).unwrap().t(); // Strided (transposed)
            if dev == Device::Gpu {
                rustmlx::eval(&[&x, &w_unit, &c_scalar, &p_ext, &blk, &bper, &sep, &tr]).unwrap();
            }
            let pre = x
                .try_binary(&blk, BinaryOp::Mul)
                .unwrap()
                .try_binary(&bper, BinaryOp::Add)
                .unwrap()
                .try_binary(&c_scalar, BinaryOp::Mul)
                .unwrap();
            pre.try_rms_norm(&w_unit, 1e-5)
                .unwrap()
                .try_binary(&p_ext, BinaryOp::Mul)
                .unwrap()
                .try_binary(&sep, BinaryOp::Add)
                .unwrap()
                .try_binary(&tr, BinaryOp::Add)
                .unwrap()
        };
        let cpu = build(Device::Cpu).to_bits().unwrap();
        let unfused = build(Device::Gpu);
        eval_with(&[&unfused], EvalOptions { fuse: false }).unwrap();
        let fused = build(Device::Gpu).to_bits().unwrap();
        assert_eq!(fused, cpu, "fused GPU != CPU at b={b} t={t}");
        assert_eq!(unfused.to_bits().unwrap(), cpu, "unfused GPU != CPU at b={b} t={t}");
    }
}
