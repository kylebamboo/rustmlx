#![allow(clippy::unwrap_used, clippy::expect_used)] // tests/examples/tools may unwrap
#![deny(unsafe_code)]
//! Leak accounting (own test binary: the counters are process-wide).

use rustmlx::{Array, Device, alloc, live_nodes};

#[test]
fn graphs_buffers_and_host_memory_are_released() {
    for round in 0..50 {
        for dev in [Device::Gpu, Device::Cpu] {
            {
                let x: Vec<f32> = (0..10_000).map(|i| i as f32 * 0.001).collect();
                let a = Array::from_slice(&x, &[100, 100], dev).unwrap();
                let mut mem = kernels::metal::HostMem::zeroed(400).unwrap();
                mem.as_mut_slice::<f32>()[..100].copy_from_slice(&x[..100]);
                let b = Array::from_host_mem(mem, &[100], dev).unwrap();
                let c = ((&a.t() + &b) * a.clone()).exp().sum(-1);
                let v = c.to_vec().unwrap();
                assert_eq!(v.len(), 100);
                // an unevaluated graph must also free cleanly
                let _dangling = (&c + &c).sum(0);
                // device moves (view nodes) must not leak either
                let _moved = c.on(Device::Cpu).on(Device::Gpu);
            }
        }
        if round == 0 {
            assert!(alloc::cached_bytes() > 0, "pool should be reusing buffers");
        }
    }
    // A deep chain must drop without stack overflow.
    {
        let mut x = Array::from_slice(&[1.0], &[1], Device::Gpu).unwrap();
        for _ in 0..200_000 {
            x = &x + &x;
        }
    }
    assert_eq!(live_nodes(), 0, "graph nodes leaked");
    assert_eq!(alloc::live_buffers(), 0, "array storage leaked");
    alloc::clear_cache();
    assert_eq!(alloc::cached_bytes(), 0);
    assert_eq!(kernels::metal::HOSTMEM_LIVE.load(std::sync::atomic::Ordering::Relaxed), 0, "zero-copy host memory leaked");
}
