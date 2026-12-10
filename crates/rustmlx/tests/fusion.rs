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
    let s0 = rustmlx::fusion_cache_stats().unwrap();
    assert_eq!(run(), first);
    let s1 = rustmlx::fusion_cache_stats().unwrap();
    assert_eq!((s1.hits - s0.hits, s1.misses - s0.misses), (1, 0), "the same pattern is a hit");
    rustmlx::clear_kernel_cache().unwrap();
    assert_eq!(rustmlx::fusion_cache_stats().unwrap().entries, 0);
    assert_eq!(run(), first, "recompiled after a clear: same bits");
    let s2 = rustmlx::fusion_cache_stats().unwrap();
    assert_eq!(s2.misses - s1.misses, 1);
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
