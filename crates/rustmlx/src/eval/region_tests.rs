//! Fused-region dispatch under a concurrent commit and under a pipeline's threadgroup limit
//! (review findings): both fall back to the unfused bits instead of failing the eval.

use super::*;
use crate::fuse::HeadKind;
use std::cell::{Cell, RefCell};
use std::rc::Rc;

type Hook = Box<dyn FnOnce(&[Option<RegionRun>])>;

/// One test here at a time: they clear the plan and kernel caches, mark kernels failed and
/// count cache hits.
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());
pub(super) fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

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

thread_local! {
    /// Runs once (taken) on this thread between generating a plan's kernels and compiling
    /// them: where another thread can store a kernel of the same name.
    static BEFORE_COMPILE: RefCell<Option<Box<dyn FnOnce()>>> = const { RefCell::new(None) };
    /// The layout of every region with a head after its first member fails (test only).
    pub(super) static LAYOUT_FAILS_WITH_PROLOGUE: Cell<bool> = const { Cell::new(false) };
}

pub(super) fn before_compile() {
    if let Some(f) = BEFORE_COMPILE.with(|h| h.borrow_mut().take()) {
        f();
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
    let _g = serial();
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
    let _g = serial();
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
    let _g = serial();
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
type Region = ((String, Vec<u8>), Vec<usize>, Option<(usize, HeadKind)>);
type Planned = (Vec<Region>, usize);
fn planned(y: &Array) -> Planned {
    let got: Rc<RefCell<Vec<Region>>> = Rc::default();
    let g = got.clone();
    BEFORE_DISPATCH.with(|h| {
        *h.borrow_mut() = Some(Box::new(move |regions: &[Option<RegionRun>]| {
            g.borrow_mut().extend(regions.iter().flatten().map(|r| ((r.spec.name.clone(), r.spec.key.clone()), r.spec.members.clone(), r.spec.head)));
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
    let _g = serial();
    let (k, n) = (40, 28); // its kernel (the Sub prologue, shared by no other test) is marked failed for good
    let build = || {
        let dev = Device::Gpu;
        let gu = leaf(2 * k, &[1, 2 * k], 1.0, dev).try_neg().unwrap();
        let (g, u) = (gu.try_slice(-1, 0, k).unwrap(), gu.try_slice(-1, k, 2 * k).unwrap());
        let x = g.try_binary(&u, BinaryOp::Mul).unwrap().try_binary(&g, BinaryOp::Sub).unwrap();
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
    mark_failed(pro);
    let plans = fresh_hit_fresh(&build, &want);
    assert_eq!(plans[0].1, 3, "the sign flip, the prologue region, the matvec region: {plans:?}");
    assert!(plans.iter().all(|p| *p == plans[0]), "{plans:?}");
}

/// Plan `build()` fresh, then from the cache (the hit asserted unless the process-wide cache
/// was emptied meanwhile, and verified against a fresh plan in debug builds), then fresh again:
/// each plan, with the bits checked against `want`.
fn fresh_hit_fresh(build: &dyn Fn() -> Array, want: &[u32]) -> Vec<Planned> {
    let mut plans = vec![];
    // the cache's epoch before the fresh plan: while it holds, that plan is still cached
    let mut token = (0, 0);
    for fresh in [true, false, true] {
        if fresh {
            token = clear_plan_cache();
        }
        let y = build();
        let s0 = plan::plan_cache_thread_stats();
        plans.push(planned(&y));
        let s1 = plan::plan_cache_thread_stats();
        assert_eq!(y.to_bits().unwrap(), want);
        if !fresh && plan::plan_epoch() == token {
            assert!(s1.0 - s0.0 >= 1, "the second plan comes from the cache: {s0:?} {s1:?} {plans:?}");
        }
        if cfg!(debug_assertions) {
            assert_eq!(s1.2 - s0.2, s1.0 - s0.0, "a hit verified against a fresh plan");
        }
    }
    plans
}

/// Review fix: the layout is checked before a failed kernel's re-plan, as in the pass that
/// first failed it: a region with a prologue whose layout fails runs per node, whether or not
/// its kernel was marked failed by an earlier eval (before, a mark sent it to the prologue
/// re-plan first, so the schedule depended on history). Layouts refused by a test hook.
#[test]
fn a_failed_kernel_whose_layout_fails_plans_as_if_never_built() {
    let _g = serial();
    let (k, n) = (44, 20); // its kernel (the Maximum prologue, shared by no other test) is marked failed for good
    let build = || {
        let dev = Device::Gpu;
        let gu = leaf(2 * k, &[1, 2 * k], 1.5, dev).try_neg().unwrap();
        let (g, u) = (gu.try_slice(-1, 0, k).unwrap(), gu.try_slice(-1, k, 2 * k).unwrap());
        let x = g.try_binary(&u, BinaryOp::Mul).unwrap().try_binary(&g, BinaryOp::Maximum).unwrap();
        let y = x.try_matmul(&leaf(k * n, &[n, k], 2.5, dev).t()).unwrap();
        y.try_binary(&leaf(n, &[n], 3.5, dev), BinaryOp::Add).unwrap().try_relu().unwrap()
    };
    let unfused = build();
    eval_with(&[&unfused], EvalOptions { fuse: false }).unwrap();
    let want = unfused.to_bits().unwrap();
    clear_plan_cache();
    let y = build();
    let pro = planned(&y).0.into_iter().find(|(_, _, h)| matches!(h, Some((j, HeadKind::Matvec1)) if *j > 0)).map(|r| r.0).unwrap();
    LAYOUT_FAILS_WITH_PROLOGUE.with(|f| f.set(true));
    let never_failed = fresh_hit_fresh(&build, &want);
    mark_failed(pro);
    let marked = fresh_hit_fresh(&build, &want);
    LAYOUT_FAILS_WITH_PROLOGUE.with(|f| f.set(false));
    assert_eq!(never_failed[0].1, 6, "the region with a prologue runs per node: {never_failed:?}");
    assert_eq!(marked, never_failed);
}

/// Review fix: a generated kernel's identity is its full key. Another kernel stored under the
/// same name (here forced by a test name override; in a race, another thread stores a colliding
/// name between this plan's lookup and its compile) is never dispatched: the pipeline is
/// fetched by name and key, the collision is an error and the region runs per node.
#[test]
fn a_name_collision_never_dispatches_the_other_kernel() {
    let _g = serial();
    let dev = Device::Gpu;
    let (x, y) = (leaf(21, &[3, 7], 0.5, dev), leaf(21, &[3, 7], 1.5, dev));
    let a = move || x.try_binary(&y, BinaryOp::Add).unwrap().try_exp().unwrap();
    let b = |x: &Array, y: &Array| x.try_binary(y, BinaryOp::Mul).unwrap().try_exp().unwrap();
    let bits = |z: Array, fuse: bool| {
        eval_with(&[&z], EvalOptions { fuse }).unwrap();
        z.to_bits().unwrap()
    };
    let (x2, y2) = (leaf(21, &[3, 7], 0.5, dev), leaf(21, &[3, 7], 1.5, dev));
    let (want_a, want_b) = (bits(a(), false), bits(b(&x2, &y2), false));
    clear_plan_cache();
    crate::fuse::NAME_OVERRIDE.with(|o| *o.borrow_mut() = Some("rx_fused_test_forced_collision".into()));
    // while B's region is planned (looked up: absent), A's kernel is stored under its name
    let got_a: Rc<RefCell<Vec<u32>>> = Rc::default();
    let g = got_a.clone();
    BEFORE_COMPILE.with(|h| {
        *h.borrow_mut() = Some(Box::new(move || {
            let z = a();
            eval_with(&[&z], EvalOptions { fuse: true }).unwrap();
            *g.borrow_mut() = z.to_bits().unwrap();
        }))
    });
    let epoch = plan::plan_epoch();
    let got_b = bits(b(&x2, &y2), true);
    BEFORE_COMPILE.with(|h| h.borrow_mut().take()); // (ran, or never leaks into later evals)
    // the collision is deterministic: B's per-node plan is cached and reused
    let s0 = plan::plan_cache_thread_stats();
    let again = bits(b(&x2, &y2), true);
    let s1 = plan::plan_cache_thread_stats();
    crate::fuse::NAME_OVERRIDE.with(|o| *o.borrow_mut() = None);
    assert_eq!(*got_a.borrow(), want_a, "A ran its own kernel");
    assert_eq!((got_b, again), (want_b.clone(), want_b), "B never ran A's kernel");
    if plan::plan_epoch() == epoch {
        assert_eq!(s1.0 - s0.0, 1, "the per-node plan of a collision is cached");
    }
}

/// Review fix: an unhealthy kernel environment (a compiler failure injected into a context of
/// this test's own) runs regions per node with a cacheable plan, and fusion resumes exactly at
/// the ENV_RETRY_EVALS-th fused evaluation after the failure (a count, never a clock), once the
/// compiler works again. Same bits throughout.
#[test]
fn an_unhealthy_environment_recovers_after_env_retry_evals() {
    let _g = serial();
    let ctx = kernels::Context::new().unwrap();
    let dev = Device::Gpu;
    let (x, y) = (leaf(26, &[2, 13], 0.25, dev), leaf(26, &[2, 13], 2.25, dev));
    // a structure of its own: x * y + x, then max(., y)
    let build = || x.try_binary(&y, BinaryOp::Mul).unwrap().try_binary(&x, BinaryOp::Add).unwrap().try_binary(&y, BinaryOp::Maximum).unwrap();
    let run = |fuse: bool| {
        let z = build();
        let d = dispatches(|| eval_in(Some(&ctx), &[&z], EvalOptions { fuse }).unwrap());
        (z.to_bits().unwrap(), d)
    };
    let (want, unfused) = run(false);
    assert_eq!(unfused, 3);
    ctx.set_generated_fault(true);
    assert_eq!(run(true), (want.clone(), unfused), "the failing eval runs per node");
    assert!(matches!(ctx.generated_environment(), kernels::Environment::Unhealthy { .. }));
    ctx.set_generated_fault(false); // the compiler works again; nothing notices until the retry
    let mut stored_epoch = None;
    for i in 1..kernels::ENV_RETRY_EVALS {
        let before = plan::plan_epoch();
        let s0 = plan::plan_cache_thread_stats();
        assert_eq!(run(true), (want.clone(), unfused), "eval {i}: still per node");
        let after = plan::plan_epoch();
        if stored_epoch == Some(before) && after == before {
            assert_eq!(plan::plan_cache_thread_stats().0 - s0.0, 1, "eval {i}: the per-node plan is cached");
        }
        stored_epoch = (after == before).then_some(after);
    }
    assert_eq!(run(true), (want, 1), "the retry at ENV_RETRY_EVALS: fused again");
    assert_eq!(ctx.generated_environment(), kernels::Environment::Healthy);
}

/// Review fix: plans are per `kernels::Context` (their kernels, failures and health are). With
/// one context unhealthy, the same graph runs per node there and fused on the process context,
/// in either order, each from its own cached plan (verified in debug builds); and the unhealthy
/// context fuses again after any route back to health: a clear, or a new base source.
#[test]
fn plans_are_per_context_and_replanned_when_its_health_changes() {
    let _g = serial();
    let b = kernels::Context::new().unwrap();
    let dev = Device::Gpu;
    let (x, y) = (leaf(30, &[5, 6], 0.75, dev), leaf(30, &[5, 6], 1.75, dev));
    // a structure of its own: (x - y) * x, then min(., y)
    let build = || x.try_binary(&y, BinaryOp::Sub).unwrap().try_binary(&x, BinaryOp::Mul).unwrap().try_binary(&y, BinaryOp::Minimum).unwrap();
    let run = |ctx: Option<&kernels::Context>, fuse: bool| {
        let z = build();
        let d = dispatches(|| eval_in(ctx, &[&z], EvalOptions { fuse }).unwrap());
        (z.to_bits().unwrap(), d)
    };
    let (want, unfused) = run(None, false);
    assert_eq!(unfused, 3);
    let (fused, per_node) = ((want.clone(), 1), (want.clone(), unfused));
    b.set_generated_fault(true); // b's compiler fails
    for round in 0..2 {
        assert_eq!(run(Some(&b), true), per_node, "round {round}: b runs per node");
        assert_eq!(run(None, true), fused, "round {round}: the process context fuses (never b's plan)");
    }
    b.set_generated_fault(false);
    assert_eq!(run(Some(&b), true), per_node, "still unhealthy until a route back");
    b.clear_generated(); // route: a clear
    assert_eq!(run(Some(&b), true), fused, "after a clear");
    b.clear_generated();
    b.set_generated_base(Some("this is not metal {".into()));
    assert_eq!(run(Some(&b), true), per_node, "a broken base source");
    assert_eq!(run(None, true), fused);
    b.set_generated_base(None); // route: the base source changes back
    assert_eq!(run(Some(&b), true), fused, "after the base source changed");
    assert_eq!(run(None, true), fused);
}

/// The cached plans owned by context `id`: their epochs.
fn plans_of(id: u64) -> Vec<u64> {
    let guard = plan::PLAN_CACHE.lock().unwrap_or_else(|e| e.into_inner());
    guard.as_ref().map_or(vec![], |m| m.values().flatten().filter_map(|(_, _, o)| o.filter(|(i, _)| *i == id).map(|(_, e)| e)).collect())
}

/// Review fix: plans that can never hit again are evicted (a context's older epochs by its next
/// put, a context's plans when it drops), so short-lived contexts and epoch changes never fill
/// the cache and empty it under the process context's live plans. Retried if another test
/// empties the cache meanwhile (the process context's own plans can), failing if it never holds.
#[test]
fn dead_plans_never_push_out_live_ones() {
    let _g = serial();
    let dev = Device::Gpu;
    let (x, y) = (leaf(22, &[2, 11], 0.3, dev), leaf(22, &[2, 11], 1.3, dev));
    // a structure of its own: exp(x + y) * y
    let build = || x.try_binary(&y, BinaryOp::Add).unwrap().try_exp().unwrap().try_binary(&y, BinaryOp::Mul).unwrap();
    let run = |ctx: Option<&kernels::Context>| {
        let z = build();
        eval_in(ctx, &[&z], EvalOptions { fuse: true }).unwrap();
    };
    let b = kernels::Context::new().unwrap();
    let mut held = false;
    for _attempt in 0..5 {
        let start = plan::plan_epoch();
        run(None); // the process context's plan
        for _ in 0..2 * plan::PLAN_CACHE_MAX {
            b.set_generated_base(None); // a new epoch of b
            run(Some(&b));
            assert!(plans_of(b.id()).len() <= 1, "b's older epochs are evicted");
        }
        let c_id = {
            let c = kernels::Context::new().unwrap();
            run(Some(&c));
            assert_eq!(plans_of(c.id()).len(), 1, "c's plan is stored");
            c.id()
        };
        assert!(plans_of(c_id).is_empty(), "a dropped context's plans go when it drops");
        let s0 = plan::plan_cache_thread_stats();
        run(None);
        let hit = plan::plan_cache_thread_stats().0 - s0.0 == 1;
        if plan::plan_epoch() == start {
            assert!(hit, "the process context's plan survived");
            held = true;
            break;
        }
    }
    assert!(held, "another test emptied the plan cache in every attempt");
}

/// Review fix: epochs only grow, and a plan is stored only if its context's epoch is unchanged
/// when the cache's lock is held. A hook bumps the epoch mid-plan and plans the same graph at
/// the new epoch (a nested eval); the first plan, at the old epoch, is then neither stored nor
/// evicts the newer one.
#[test]
fn an_old_epoch_plan_neither_stores_nor_evicts_newer_ones() {
    let _g = serial();
    let dev = Device::Gpu;
    let b = std::sync::Arc::new(kernels::Context::new().unwrap());
    let (x, y) = (leaf(18, &[3, 6], 0.4, dev), leaf(18, &[3, 6], 1.4, dev));
    let build = move || x.try_binary(&y, BinaryOp::Sub).unwrap().try_abs().unwrap().try_binary(&y, BinaryOp::Add).unwrap();
    let before = b.generated_epoch();
    let (hooked, nested) = (b.clone(), build.clone());
    BEFORE_COMPILE.with(|h| {
        *h.borrow_mut() = Some(Box::new(move || {
            hooked.set_generated_base(None);
            let z = nested();
            eval_in(Some(&hooked), &[&z], EvalOptions { fuse: true }).unwrap();
        }))
    });
    let z = build();
    let r = eval_in(Some(&b), &[&z], EvalOptions { fuse: true });
    BEFORE_COMPILE.with(|h| h.borrow_mut().take());
    r.unwrap();
    let after = b.generated_epoch();
    assert!(after > before, "the hook ran");
    assert_eq!(plans_of(b.id()), vec![after], "only the newer plan is cached");
}

/// A row past `kernels::MAX_ROW` (32-bit row indices would wrap) never heads a fused region
/// (the plain dispatch refuses it through the same `kernels::row_len`); one at the bound does.
/// Broadcast views: nothing is allocated.
#[test]
fn rows_past_the_index_bound_head_no_region() {
    let _g = serial();
    let heads = |n: usize| {
        let x = Array::scalar(1.0, Device::Gpu).unwrap().try_broadcast_to(&[1, n]).unwrap();
        let w = Array::scalar(1.0, Device::Gpu).unwrap().try_broadcast_to(&[n]).unwrap();
        [crate::fuse::head_kind(&x.try_rms_norm(&w, 1e-5).unwrap()), crate::fuse::head_kind(&x.try_sum(-1).unwrap())]
    };
    assert_eq!(heads(kernels::MAX_ROW), [Some(HeadKind::RmsNorm), Some(HeadKind::Sum)]);
    assert_eq!(heads(kernels::MAX_ROW + 1), [None, None]);
}

/// Mark kernel `name` failed, as `compile_generated` marks one that cannot be built: dropped
/// from the generated-kernel cache first (a stored kernel is never marked).
fn mark_failed((name, key): (String, Vec<u8>)) {
    let ctx = crate::context().unwrap();
    ctx.clear_generated();
    ctx.mark_generated_failed([(name.clone(), key.clone())], "marked by a test");
    assert!(ctx.generated_failed(&name, &key));
}
