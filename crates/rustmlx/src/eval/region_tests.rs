//! Fused-region dispatch under a concurrent commit and under a pipeline's threadgroup limit
//! (review findings): both fall back to the unfused bits instead of failing the eval.

use super::*;
use crate::fuse::HeadKind;
use std::cell::{Cell, RefCell};
use std::rc::Rc;

type Hook = Box<dyn FnOnce(&[Option<RegionRun>])>;

thread_local! {
    /// Runs once (taken) on this thread between instantiating an eval's regions and
    /// dispatching them: where another thread's commit can land.
    static BEFORE_DISPATCH: RefCell<Option<Hook>> = const { RefCell::new(None) };
}

pub(super) fn before_dispatch(regions: &[Option<RegionRun>]) {
    if let Some(f) = BEFORE_DISPATCH.with(|h| h.borrow_mut().take()) {
        f(regions);
    }
}

fn leaf(n: usize, shape: &[usize], seed: f32, dev: Device) -> Array {
    let v: Vec<f32> = (0..n).map(|i| ((i as f32 + seed) * 0.61).sin() * 3.0).collect();
    let a = Array::from_slice(&v, shape, dev).unwrap();
    a.eval().unwrap();
    a
}

/// Dispatches this thread encodes while `f` runs.
fn dispatches(f: impl FnOnce()) -> usize {
    let d0 = LOCAL_COUNTS.with(|c| c.get().0);
    f();
    LOCAL_COUNTS.with(|c| c.get().0) - d0
}

/// The fused RMSNorm dispatch read eps from the head's pending state, so a head committed
/// (by another thread) between instantiation and dispatch failed the eval with Internal
/// "fused RMSNorm head without its weight". The hook commits the head at exactly that point:
/// the region still runs (recomputing the head) and gives the unfused bits.
#[test]
fn rms_norm_head_committed_before_dispatch() {
    let n = 37; // a structure of its own (plan cache)
    let build = || {
        let y = leaf(3 * n, &[3, n], 0.0, Device::Gpu).try_rms_norm(&leaf(n, &[n], 5.0, Device::Gpu), 1e-5).unwrap();
        y.try_binary(&y, BinaryOp::Mul).unwrap().try_neg().unwrap()
    };
    let want = build();
    eval_with(&[&want], EvalOptions { fuse: false }).unwrap();
    let z = build();
    let committed = Rc::new(Cell::new(false));
    let c = committed.clone();
    BEFORE_DISPATCH.with(|h| {
        *h.borrow_mut() = Some(Box::new(move |regions: &[Option<RegionRun>]| {
            for r in regions.iter().flatten() {
                if let Some((j, HeadKind::RmsNorm)) = r.spec.head {
                    eval_with(&[&r.members[j]], EvalOptions { fuse: false }).unwrap();
                    c.set(r.members[j].is_evaluated());
                }
            }
        }))
    });
    eval(&[&z]).unwrap();
    assert!(committed.get(), "no fused RMSNorm region: the test no longer covers the race");
    assert_eq!(z.to_bits().unwrap(), want.to_bits().unwrap());
}

/// A matvec-headed region whose generated pipeline allows fewer than `MV_THREADS` threads
/// failed the whole eval with Unsupported (and again on every eval: the plan is cached)
/// instead of running per node. With the limit lowered to 256 on this thread: per node, at
/// planning and from the cached plan, with the unfused (and CPU) bits; unlimited, it fuses.
#[test]
fn matvec_head_over_the_pipeline_limit_runs_per_node() {
    let (k, n) = (52, 76); // a structure of its own (plan cache)
    let build = |dev: Device| {
        let y = leaf(k, &[1, k], 1.0, dev).try_matmul(&leaf(k * n, &[k, n], 2.0, dev)).unwrap();
        y.try_binary(&leaf(n, &[n], 3.0, dev), BinaryOp::Add).unwrap().try_relu().unwrap()
    };
    let run = |dev: Device, fuse: bool| {
        let y = build(dev);
        let d = dispatches(|| eval_with(&[&y], EvalOptions { fuse }).unwrap());
        (y.to_bits().unwrap(), d)
    };
    let (want, unfused) = run(Device::Gpu, false);
    assert_eq!(want, run(Device::Cpu, false).0);
    matmul::GENERATED_LIMIT.with(|l| l.set(Some(kernels::THREADGROUP)));
    let limited = [run(Device::Gpu, true), run(Device::Gpu, true)]; // planned, then cached
    matmul::GENERATED_LIMIT.with(|l| l.set(None));
    for (bits, d) in limited {
        assert_eq!((bits == want, d), (true, unfused), "per node, unfused bits");
    }
    clear_plan_cache();
    let (bits, d) = run(Device::Gpu, true);
    assert_eq!((bits == want, d), (true, 1), "without the limit the region fuses: the test covers it");
}

/// Review fix: a matvec head whose kernel with a prologue allows fewer than MV_THREADS threads
/// is planned again without the prologue (the prologue's members still fuse among themselves),
/// instead of running the whole region per node; below THREADGROUP no generated kernel runs
/// (per node, no failed eval). Same bits throughout; the plan is cached.
#[test]
fn matvec_prologue_over_the_pipeline_limit_is_replanned() {
    let (k, n) = (36, 44); // a structure of its own (plan cache)
    // as a model's: a computed projection, its slices g and u, f(g, u) @ Wᵀ + bias, relu
    let build = |dev: Device| {
        let gu = leaf(2 * k, &[1, 2 * k], 1.0, dev).try_neg().unwrap();
        let (g, u) = (gu.try_slice(-1, 0, k).unwrap(), gu.try_slice(-1, k, 2 * k).unwrap());
        let x = g.try_binary(&u, BinaryOp::Mul).unwrap().try_binary(&g, BinaryOp::Add).unwrap();
        let y = x.try_matmul(&leaf(k * n, &[n, k], 2.0, dev).t()).unwrap();
        y.try_binary(&leaf(n, &[n], 3.0, dev), BinaryOp::Add).unwrap().try_relu().unwrap()
    };
    let run = |dev: Device, fuse: bool| {
        let y = build(dev);
        let d = dispatches(|| eval_with(&[&y], EvalOptions { fuse }).unwrap());
        (y.to_bits().unwrap(), d)
    };
    let (want, unfused) = run(Device::Gpu, false);
    assert_eq!((want == run(Device::Cpu, false).0, unfused), (true, 6));
    clear_plan_cache();
    assert_eq!(run(Device::Gpu, true), (want.clone(), 2), "without a limit: the sign flip, then one region (the test covers it)");
    // planned, then cached: the prologue (mul, add) fuses; the matvec and its epilogue, whose
    // kernel does not fit either, run per node (before the fix: all 6 per node)
    for (limit, d) in [(kernels::THREADGROUP, 5), (kernels::THREADGROUP / 2, unfused)] {
        clear_plan_cache();
        matmul::GENERATED_LIMIT.with(|l| l.set(Some(limit)));
        let got = [run(Device::Gpu, true), run(Device::Gpu, true)];
        matmul::GENERATED_LIMIT.with(|l| l.set(None));
        assert_eq!(got, [(want.clone(), d), (want.clone(), d)], "limit {limit}");
    }
}

/// The planned regions of one eval on this thread: (kernel name, member positions, head) each,
/// and the eval's dispatches.
type Region = (String, Vec<usize>, Option<(usize, HeadKind)>);
type Planned = (Vec<Region>, usize);
fn planned(y: &Array) -> Planned {
    let got: Rc<RefCell<Vec<Region>>> = Rc::default();
    let g = got.clone();
    BEFORE_DISPATCH.with(|h| {
        *h.borrow_mut() = Some(Box::new(move |regions: &[Option<RegionRun>]| {
            g.borrow_mut().extend(regions.iter().flatten().map(|r| (r.spec.name.clone(), r.spec.members.clone(), r.spec.head)));
        }))
    });
    let d = dispatches(|| eval(&[y]).unwrap());
    BEFORE_DISPATCH.with(|h| h.borrow_mut().take());
    let v = got.borrow().clone();
    (v, d)
}

/// Review fix: a matvec prologue kernel that failed in an earlier eval (marked failed, as
/// `compile_generated` marks one that breaks the dispatch contract) is re-planned exactly as when
/// it failed: the prologue fuses on its own and the matvec region runs without it, on every
/// fresh plan and on a cached hit (verified against a fresh plan in debug builds). Before, a
/// later fresh plan ran the whole region per node: the schedule depended on history.
#[test]
fn a_failed_prologue_kernel_replans_the_same_way_every_time() {
    let (k, n) = (40, 28); // a structure of its own (its kernel is marked failed for good)
    let build = || {
        let dev = Device::Gpu;
        let gu = leaf(2 * k, &[1, 2 * k], 1.0, dev).try_neg().unwrap();
        let (g, u) = (gu.try_slice(-1, 0, k).unwrap(), gu.try_slice(-1, k, 2 * k).unwrap());
        let x = g.try_binary(&u, BinaryOp::Mul).unwrap().try_binary(&g, BinaryOp::Add).unwrap();
        let y = x.try_matmul(&leaf(k * n, &[n, k], 2.0, dev).t()).unwrap();
        y.try_binary(&leaf(n, &[n], 3.0, dev), BinaryOp::Add).unwrap().try_relu().unwrap()
    };
    let unfused = build();
    eval_with(&[&unfused], EvalOptions { fuse: false }).unwrap();
    let want = unfused.to_bits().unwrap();
    clear_plan_cache();
    let y = build();
    let (whole, d) = planned(&y);
    assert_eq!((y.to_bits().unwrap() == want, d), (true, 2));
    let pro = whole.iter().find(|(_, _, h)| matches!(h, Some((j, HeadKind::Matvec1)) if *j > 0)).map(|r| r.0.clone()).unwrap();
    crate::context().unwrap().mark_generated_failed([pro]);
    let mut plans = vec![];
    for fresh in [true, false, true] {
        if fresh {
            clear_plan_cache();
        }
        let y = build();
        let s0 = plan::plan_cache_thread_stats();
        plans.push(planned(&y));
        let s1 = plan::plan_cache_thread_stats();
        assert_eq!(y.to_bits().unwrap(), want);
        if cfg!(debug_assertions) {
            assert_eq!(s1.2 - s0.2, s1.0 - s0.0, "a hit verified against a fresh plan");
        }
    }
    assert_eq!(plans[0].1, 3, "the sign flip, the prologue region, the matvec region: {plans:?}");
    assert!(plans.iter().all(|p| *p == plans[0]), "{plans:?}");
}

/// A row past `kernels::MAX_ROW` (32-bit row indices would wrap) never heads a fused region
/// (the plain dispatch refuses it through the same `kernels::row_len`); one at the bound does.
/// Broadcast views: nothing is allocated.
#[test]
fn rows_past_the_index_bound_head_no_region() {
    let heads = |n: usize| {
        let x = Array::scalar(1.0, Device::Gpu).unwrap().try_broadcast_to(&[1, n]).unwrap();
        let w = Array::scalar(1.0, Device::Gpu).unwrap().try_broadcast_to(&[n]).unwrap();
        [crate::fuse::head_kind(&x.try_rms_norm(&w, 1e-5).unwrap()), crate::fuse::head_kind(&x.try_sum(-1).unwrap())]
    };
    assert_eq!(heads(kernels::MAX_ROW), [Some(HeadKind::RmsNorm), Some(HeadKind::Sum)]);
    assert_eq!(heads(kernels::MAX_ROW + 1), [None, None]);
}
