#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Regression tests for code-review findings on the eval path and shape validation.

use rustmlx::{Array, Device};

/// Review finding: wrapped element counts let huge shapes through in release builds.
#[test]
fn huge_shapes_are_errors_not_wraps() {
    let g = Device::Gpu;
    assert!(Array::from_slice(&[], &[1 << 63, 2], g).is_err());
    assert!(Array::from_slice(&[], &[0, 1 << 40], g).is_err());
    let a = Array::from_slice(&[1.0], &[1], g).unwrap();
    assert!(a.try_broadcast_to(&[1 << 40, 1 << 40]).is_err());
    assert!(a.try_reshape(&[1 << 63, 2]).is_err());
    let r = Array::from_slice(&[0.0; 1 << 16], &[1 << 16, 1], g).unwrap();
    let c = Array::from_slice(&[0.0; 1 << 16], &[1, 1 << 16], g).unwrap();
    assert!(r.try_binary(&c, rustmlx::BinaryOp::Add).is_err(), "2^32-element broadcast result");
}

/// Review finding: two threads evaluating the same graph could recycle a buffer that the
/// other's in-flight command buffer still reads. Stress it: every thread must see the same
/// (deterministic) bits.
#[test]
fn concurrent_evals_of_a_shared_graph_agree() {
    for round in 0..20 {
        let x: Vec<f32> = (0..64 * 1024).map(|i| ((i * 7 + round) % 1000) as f32 * 1e-3).collect();
        let y = {
            let a = Array::from_slice(&x, &[64, 1024], Device::Gpu).unwrap();
            let b = Array::from_slice(&x[..1024], &[1024], Device::Gpu).unwrap();
            ((&a + &b) * a.clone()).exp().sum(-1) // `a`, `b` owned only by the graph now
        };
        let results: Vec<Vec<u32>> = std::thread::scope(|s| {
            let hs: Vec<_> = (0..8).map(|_| s.spawn(|| y.to_bits().unwrap())).collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let want = {
            let a = Array::from_slice(&x, &[64, 1024], Device::Cpu).unwrap();
            let b = Array::from_slice(&x[..1024], &[1024], Device::Cpu).unwrap();
            ((&a + &b) * a.clone()).exp().sum(-1).to_bits().unwrap()
        };
        for r in &results {
            assert_eq!(r, &want, "round {round}");
        }
    }
}
