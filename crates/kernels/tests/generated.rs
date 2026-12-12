#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Generated (fused) kernels: one test per rule of `kernels::generated` (isolated kernel
//! fault, collision and atomic writes, environmental failure, bisection, diagnostics). Whether a
//! kernel is built depends only on its source and the environment's health, never on the batch
//! or on history.

use kernels::{Context, ENV_RETRY_EVALS, Environment};

fn kernel(name: &str) -> (String, Vec<u8>, String) {
    let src = format!("kernel void {name}(device uint* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {{ o[i] = i; }}");
    (name.to_string(), name.as_bytes().to_vec(), src)
}

fn broken(name: &str) -> (String, Vec<u8>, String) {
    (name.to_string(), name.as_bytes().to_vec(), format!("kernel void {name}( {{"))
}

/// Rules 2 and 5: a kernel is its key. A name stored under another key, and a second key for one
/// name within a batch, are collisions: skipped, never marked, never dispatched in its place.
#[test]
fn rules_2_and_5_collisions_skip_never_mark_never_overwrite() {
    let ctx = Context::new().unwrap();
    let k = kernel("rx_test_gen_keyed");
    ctx.compile_generated(std::slice::from_ref(&k)).unwrap();
    let mut other = k.clone();
    other.1 = b"another key".to_vec();
    ctx.compile_generated(std::slice::from_ref(&other)).unwrap();
    assert!(ctx.generated_pipeline(&k.0, &k.1).is_ok(), "the stored kernel stays");
    assert!(ctx.generated_pipeline(&k.0, &other.1).is_err(), "the other key gets an error, not the kernel");
    assert!(ctx.generated_lookup(&k.0, &other.1).is_err());
    assert!(!ctx.generated_failed(&k.0, &k.1) && !ctx.generated_failed(&k.0, &other.1), "nothing marked");
    // within one batch: the first key is compiled, the second skipped (not marked)
    let a = kernel("rx_test_gen_twice");
    let mut b = a.clone();
    b.1.push(1);
    ctx.compile_generated(&[a.clone(), b.clone()]).unwrap();
    assert!(ctx.generated_pipeline(&a.0, &a.1).is_ok() && ctx.generated_pipeline(&b.0, &b.1).is_err());
    assert!(!ctx.generated_failed(&a.0, &a.1) && !ctx.generated_failed(&b.0, &b.1));
    // a stored kernel is never marked failed
    ctx.mark_generated_failed([(k.0.clone(), k.1.clone())], "test");
    assert!(!ctx.generated_failed(&k.0, &k.1));
}

/// Rule 1: a kernel that fails alone while the base library builds is marked failed (for its
/// key), with its first cause; the rest of its batch is built.
#[test]
fn rule_1_an_isolated_kernel_fault_is_marked_with_its_first_cause() {
    let ctx = Context::new().unwrap();
    let (bad, good) = (broken("rx_test_gen_bad"), kernel("rx_test_gen_fine"));
    let mut missing = kernel("rx_test_gen_missing"); // builds, but no function of its name
    missing.2 = "kernel void rx_test_gen_other(device uint* o [[buffer(0)]]) { o[0] = 1; }".into();
    ctx.compile_generated(&[good.clone(), bad.clone(), missing.clone()]).unwrap();
    assert!(ctx.generated_failed(&bad.0, &bad.1) && ctx.generated_failed(&missing.0, &missing.1));
    assert!(!ctx.generated_failed(&bad.0, b"another key"), "the mark is for its key");
    assert!(ctx.generated_pipeline(&good.0, &good.1).is_ok());
    let cause = ctx.generated_last_error().unwrap();
    ctx.mark_generated_failed([(bad.0.clone(), bad.1.clone())], "a later cause");
    ctx.compile_generated(std::slice::from_ref(&bad)).unwrap(); // not compiled again
    let later = broken("rx_test_gen_bad_later");
    ctx.compile_generated(std::slice::from_ref(&later)).unwrap();
    assert!(ctx.generated_failed(&later.0, &later.1));
    assert_eq!(ctx.generated_last_error().unwrap(), cause, "the first cause stays");
}

/// Rule 3: when the base library itself does not build, the environment is unhealthy for that
/// source: no kernel is marked or unmarked, the cause is reported, and every later compile is
/// refused without building (no time or count ends it), until `clear_generated` or a change of
/// the base source.
#[test]
fn rule_3_an_environmental_failure_is_process_wide_and_marks_nothing() {
    let ctx = Context::new().unwrap();
    let marked = broken("rx_test_gen_env_marked");
    ctx.compile_generated(std::slice::from_ref(&marked)).unwrap(); // an isolated failure
    ctx.set_generated_base(Some("this is not metal {".into()));
    let k = kernel("rx_test_gen_env");
    assert!(ctx.compile_generated(std::slice::from_ref(&k)).is_err());
    assert!(matches!(ctx.generated_environment(), Environment::Unhealthy { .. }));
    assert!(!ctx.generated_failed(&k.0, &k.1), "an environmental failure marks nothing");
    assert!(ctx.generated_failed(&marked.0, &marked.1), "nor unmarks anything");
    let built = ctx.generated_stats().libraries;
    for _ in 0..100 {
        assert!(ctx.compile_generated(std::slice::from_ref(&k)).is_err());
    }
    assert_eq!(ctx.generated_stats().libraries, built, "refused without compiling");
    ctx.clear_generated(); // retried after a clear (still broken: unhealthy again)
    assert!(ctx.compile_generated(std::slice::from_ref(&k)).is_err());
    assert!(ctx.generated_stats().libraries > built);
    ctx.set_generated_base(None); // the base source changes: healthy again
    ctx.compile_generated(std::slice::from_ref(&k)).unwrap();
    assert!(ctx.generated_pipeline(&k.0, &k.1).is_ok());
    assert_eq!(ctx.generated_environment(), Environment::Healthy);
}

/// Rule 4: a batch that does not build is bisected: a fault among 16 kernels costs about
/// 2 log2 16 libraries, not one per kernel; the other kernels are built.
#[test]
fn rule_4_a_broken_batch_is_bisected() {
    let ctx = Context::new().unwrap();
    let mut batch: Vec<_> = (0..16).map(|i| kernel(&format!("rx_test_gen_b{i}"))).collect();
    batch[11] = broken("rx_test_gen_b11");
    let before = ctx.generated_stats().libraries;
    ctx.compile_generated(&batch).unwrap();
    let used = ctx.generated_stats().libraries - before;
    assert!(used <= 2 * 4 + 2, "{used} libraries for one fault among 16");
    for (i, k) in batch.iter().enumerate() {
        assert_eq!(ctx.generated_failed(&k.0, &k.1), i == 11);
        assert_eq!(ctx.generated_pipeline(&k.0, &k.1).is_ok(), i != 11);
    }
}

/// Rule 6: `clear_generated` clears the last error (and the stored kernels); kernel faults stay.
#[test]
fn rule_6_clear_resets_the_diagnostics() {
    let ctx = Context::new().unwrap();
    let bad = broken("rx_test_gen_cleared");
    ctx.compile_generated(std::slice::from_ref(&bad)).unwrap();
    assert!(ctx.generated_last_error().is_some());
    ctx.clear_generated();
    assert!(ctx.generated_last_error().is_none() && ctx.generated_stats().entries == 0);
    assert!(ctx.generated_failed(&bad.0, &bad.1), "a kernel fault follows from its source");
    ctx.reset_generated_failures(); // (tests only)
    assert!(!ctx.generated_failed(&bad.0, &bad.1));
}

/// Rule 3, recovery: an unhealthy environment refuses every compile and is retried with one
/// base-library compile every ENV_RETRY_EVALS evaluations (`generated_tick`), never on time:
/// still failing restarts the count; healthy again resumes.
#[test]
fn rule_3_recovery_every_env_retry_evals() {
    let ctx = Context::new().unwrap();
    let k = kernel("rx_test_gen_recover");
    ctx.set_generated_fault(true); // the compiler fails, the source is unchanged
    assert!(ctx.compile_generated(std::slice::from_ref(&k)).is_err());
    assert!(matches!(ctx.generated_environment(), Environment::Unhealthy { .. }));
    let libraries = || ctx.generated_stats().libraries;
    for round in 0..2 {
        let before = libraries();
        for _ in 1..ENV_RETRY_EVALS {
            assert!(!ctx.generated_tick());
            assert!(ctx.compile_generated(std::slice::from_ref(&k)).is_err(), "refused");
        }
        assert_eq!(libraries(), before, "round {round}: nothing compiled before the retry");
        if round == 1 {
            ctx.set_generated_fault(false);
        }
        assert_eq!(ctx.generated_tick(), round == 1, "round {round}: the retry");
        assert_eq!(libraries(), before + 1, "one base-library compile");
    }
    assert_eq!(ctx.generated_environment(), Environment::Healthy);
    ctx.compile_generated(std::slice::from_ref(&k)).unwrap();
    assert!(ctx.generated_pipeline(&k.0, &k.1).is_ok());
}

/// Rule 5: a `clear_generated` while a compile is in flight is not undone: that compile
/// records nothing (no kernel, no environmental state, no error).
#[test]
fn rule_5_a_clear_during_a_compile_wins() {
    let ctx = Context::new().unwrap();
    let clear_once = || -> std::sync::Arc<dyn Fn(&Context) + Send + Sync> {
        let done = std::sync::atomic::AtomicBool::new(false);
        std::sync::Arc::new(move |c: &Context| {
            if !done.swap(true, std::sync::atomic::Ordering::SeqCst) {
                c.clear_generated();
            }
        })
    };
    ctx.set_generated_build_hook(Some(clear_once()));
    let k = kernel("rx_test_gen_raced");
    ctx.compile_generated(std::slice::from_ref(&k)).unwrap();
    assert!(ctx.generated_pipeline(&k.0, &k.1).is_err(), "built before the clear: not stored");
    ctx.set_generated_fault(true);
    ctx.set_generated_build_hook(Some(clear_once()));
    let _ = ctx.compile_generated(std::slice::from_ref(&k));
    assert_eq!(ctx.generated_environment(), Environment::Healthy, "failed before the clear: not recorded");
    assert!(ctx.generated_last_error().is_none());
}

/// Rule 1: a kernel whose library built but whose function or pipeline cannot be made is
/// marked only if the base library builds in the same attempt; otherwise the environment is
/// unhealthy and nothing is marked.
#[test]
fn rule_1_a_pipeline_failure_is_isolated_only_in_a_healthy_environment() {
    let ctx = Context::new().unwrap();
    let mut missing = kernel("rx_test_gen_nofn");
    missing.2 = "kernel void rx_test_gen_nofn_other(device uint* o [[buffer(0)]]) { o[0] = 1; }".into();
    // the compiler fails right after the kernel's own library built
    ctx.set_generated_build_hook(Some(std::sync::Arc::new(|c: &Context| c.set_generated_fault(true))));
    assert!(ctx.compile_generated(std::slice::from_ref(&missing)).is_err());
    assert!(!ctx.generated_failed(&missing.0, &missing.1), "not isolated: not marked");
    assert!(matches!(ctx.generated_environment(), Environment::Unhealthy { .. }));
    ctx.set_generated_build_hook(None);
    ctx.set_generated_fault(false);
    ctx.clear_generated();
    ctx.compile_generated(std::slice::from_ref(&missing)).unwrap();
    assert!(ctx.generated_failed(&missing.0, &missing.1), "isolated in a healthy environment");
}
