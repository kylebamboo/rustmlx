#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Own binary: uses the process-wide live/peak buffer counters.

use rustmlx::{Array, Device, alloc};

/// Review finding (nit): one eval held every intermediate until the end, so a 20k-node chain
/// needed 20k buffers at once. Batches now flush at BATCH_MAX_DISPATCHES (4096) and free
/// intermediates as they go, so the peak stays near two batches' worth.
#[test]
fn long_chain_evaluates_in_bounded_memory() {
    let one = Array::from_slice(&[1.0; 4096], &[4096], Device::Gpu).unwrap();
    let mut x = one.clone();
    for _ in 0..20_000 {
        x = &x * &one; // stays exactly 1.0
    }
    alloc::reset_peak();
    let v = x.to_vec().unwrap();
    assert!(v.iter().all(|&e| e == 1.0));
    let peak = alloc::peak_buffers();
    assert!(peak < 2 * 4096 + 64, "peak live buffers {peak}: intermediates are not being freed");
    drop((x, one));
    assert_eq!(alloc::live_buffers(), 0);
}
