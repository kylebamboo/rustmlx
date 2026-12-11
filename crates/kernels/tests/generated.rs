#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Generated (fused) kernels (`kernels::generated`): a kernel's identity is its full key, and
//! whether it is built depends on its own source only, never on the batch it was compiled in
//! or on history. A kernel that fails on its own is marked failed and the rest of its batch is
//! kept; a stored kernel is never marked failed.

use kernels::Context;

fn kernel(name: &str) -> (String, Vec<u8>, String) {
    let src = format!("kernel void {name}(device uint* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {{ o[i] = i; }}");
    (name.to_string(), name.as_bytes().to_vec(), src)
}

#[test]
fn failures_are_per_kernel() {
    let ctx = Context::new().unwrap();
    let good = kernel("rx_test_gen_good");
    // builds as part of the library, but defines no function of its name
    let mut missing = kernel("rx_test_gen_missing");
    missing.2 = "kernel void rx_test_gen_other(device uint* o [[buffer(0)]]) { o[0] = 1; }".into();
    ctx.compile_generated(&[good.clone(), missing.clone()]).unwrap();
    assert!(ctx.generated_pipeline(&good.0, &good.1).is_ok() && !ctx.generated_failed(&good.0), "a good kernel of the batch is kept");
    assert!(ctx.generated_failed(&missing.0), "the kernel without a function is marked");
    assert!(ctx.generated_last_error().is_some_and(|e| e.contains(&missing.0)), "and reported");

    // two kernels of one name with different keys: that name is marked, the others are built
    let (a, mut b, c) = (kernel("rx_test_gen_twice"), kernel("rx_test_gen_twice"), kernel("rx_test_gen_third"));
    b.1.push(1);
    ctx.compile_generated(&[a.clone(), b, c.clone()]).unwrap();
    assert!(ctx.generated_failed(&a.0) && ctx.generated_pipeline(&a.0, &a.1).is_err());
    assert!(ctx.generated_pipeline(&c.0, &c.1).is_ok() && !ctx.generated_failed(&c.0));

    // a batch whose library does not build is rebuilt kernel by kernel: only the kernel that
    // fails alone is marked; the innocent one is built and usable
    let mut broken = kernel("rx_test_gen_broken");
    broken.2 = "kernel void rx_test_gen_broken( {".into();
    let innocent = kernel("rx_test_gen_innocent");
    ctx.compile_generated(&[good.clone(), innocent.clone(), broken.clone()]).unwrap();
    assert!(ctx.generated_failed(&broken.0));
    assert!(!ctx.generated_failed(&innocent.0) && ctx.generated_pipeline(&innocent.0, &innocent.1).is_ok(), "the innocent kernel is built");
    assert!(!ctx.generated_failed(&good.0) && ctx.generated_pipeline(&good.0, &good.1).is_ok());
}

/// A kernel's identity is its full key: a stored name fetched or looked up with another key
/// is a collision error, never that kernel; and a stored kernel is never marked failed.
#[test]
fn a_kernel_is_its_key() {
    let ctx = Context::new().unwrap();
    let k = kernel("rx_test_gen_keyed");
    ctx.compile_generated(std::slice::from_ref(&k)).unwrap();
    assert!(ctx.generated_pipeline(&k.0, &k.1).is_ok());
    assert!(ctx.generated_pipeline(&k.0, b"another key").is_err(), "a colliding key gets an error, not the kernel");
    assert!(ctx.generated_lookup(&k.0, b"another key").is_err());
    // a batch with the colliding key: skipped (the stored kernel stays), never marked
    let mut other = kernel("rx_test_gen_keyed");
    other.1 = b"another key".to_vec();
    ctx.compile_generated(&[other]).unwrap();
    assert!(ctx.generated_pipeline(&k.0, &k.1).is_ok() && !ctx.generated_failed(&k.0));
    ctx.mark_generated_failed([k.0.clone()]);
    assert!(!ctx.generated_failed(&k.0), "a stored kernel is never marked failed");
}
