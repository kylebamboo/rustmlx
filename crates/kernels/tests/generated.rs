#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Generated (fused) kernels: `compile_generated` remembers failures per kernel. A kernel that
//! cannot be built is marked failed and the rest of its batch is kept; a kernel another call
//! already stored (which a cached plan may hold) is never marked; only a library that does not
//! build fails the call.

use kernels::Context;

fn kernel(name: &str) -> (String, Vec<u8>, String) {
    let src = format!("kernel void {name}(device uint* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {{ o[i] = i; }}");
    (name.to_string(), name.as_bytes().to_vec(), src)
}

#[test]
fn failures_are_marked_per_kernel() {
    let ctx = Context::new().unwrap();
    let good = kernel("rx_test_gen_good");
    // compiles as part of the library, but defines no function of its name
    let mut missing = kernel("rx_test_gen_missing");
    missing.2 = "kernel void rx_test_gen_other(device uint* o [[buffer(0)]]) { o[0] = 1; }".into();
    ctx.compile_generated(&[good.clone(), missing.clone()]).unwrap();
    assert!(ctx.generated_pipeline(&good.0).is_ok() && !ctx.generated_failed(&good.0), "a good kernel of the batch is kept");
    assert!(ctx.generated_failed(&missing.0), "the kernel without a function is marked");

    // two kernels of one name with different keys: that name is marked, the others are built
    let (a, mut b, c) = (kernel("rx_test_gen_twice"), kernel("rx_test_gen_twice"), kernel("rx_test_gen_third"));
    b.1.push(1);
    ctx.compile_generated(&[a.clone(), b, c.clone()]).unwrap();
    assert!(ctx.generated_failed(&a.0) && ctx.generated_pipeline(&a.0).is_err());
    assert!(ctx.generated_pipeline(&c.0).is_ok() && !ctx.generated_failed(&c.0));

    // a library that does not build fails the call and marks its unstored kernels, never one
    // already stored (another plan may hold it)
    let mut broken = kernel("rx_test_gen_broken");
    broken.2 = "kernel void rx_test_gen_broken( {".into();
    let fresh = kernel("rx_test_gen_fresh");
    assert!(ctx.compile_generated(&[good.clone(), fresh.clone(), broken.clone()]).is_err());
    assert!(ctx.generated_failed(&fresh.0) && ctx.generated_failed(&broken.0));
    assert!(!ctx.generated_failed(&good.0) && ctx.generated_pipeline(&good.0).is_ok(), "a stored kernel is never marked");
}
