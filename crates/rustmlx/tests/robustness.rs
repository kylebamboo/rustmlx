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

/// Review finding: a slice that is non-empty on its own axis but has another 0-length dim
/// moved the offset past the (minimal) storage, and the CPU stream panicked.
#[test]
fn zero_element_views_never_point_past_storage() {
    for d in [Device::Cpu, Device::Gpu] {
        let e = Array::from_slice(&[], &[0, 100_000], d).unwrap().slice(1, 5000, 6000);
        assert_eq!(e.shape(), [0, 1000]);
        assert!(e.sum(-1).to_vec().unwrap().is_empty());
        assert!(e.take_rows(&Array::from_indices(&[], &[0], d).unwrap()).to_vec().unwrap().is_empty());
        assert!(e.t().contiguous().to_vec().unwrap().is_empty());
    }
}

/// Review finding: rope_tables accepted a large negative scale and base = inf (NaN tables).
#[test]
fn rope_tables_reject_out_of_range_arguments() {
    let g = Device::Gpu;
    assert!(rustmlx::rope_tables(0, 4096, 128, 10_000.0, -1000.0, g).is_err(), "large negative scale");
    assert!(rustmlx::rope_tables(0, 8, 64, f64::INFINITY, 1.0, g).is_err(), "infinite base");
    assert!(rustmlx::rope_tables(0, 8, 64, 10_000.0, f64::NAN, g).is_err(), "NaN scale");
    assert!(rustmlx::rope_tables(0, 8, 64, 10_000.0, -1.0, g).is_ok(), "small negative scale is fine");
    assert!(rustmlx::rope_tables(1_599_999, 2, 64, 10_000.0, 1.0, g).is_ok(), "last angle exactly in range");
}

/// Review finding: a view over a node pending in this eval could be committed Ready on a
/// buffer not yet written if another thread committed the source in between. Stress views
/// (transposes, slices) over pending nodes under concurrent evals.
#[test]
fn concurrent_evals_with_views_over_pending_nodes() {
    for round in 0..20 {
        let x: Vec<f32> = (0..96 * 128).map(|i| ((i * 13 + round) % 997) as f32 * 1e-3).collect();
        let build = |d: Device| {
            let a = Array::from_slice(&x, &[96, 128], d).unwrap();
            let h = &a * &a; // pending
            let v = h.t().slice(0, 7, 100); // views over the pending node
            (&v.contiguous().exp() + &h.slice(1, 7, 100).t()).sum(-1) // both [93, 96]
        };
        let y = build(Device::Gpu);
        let results: Vec<Vec<u32>> = std::thread::scope(|s| {
            let hs: Vec<_> = (0..8).map(|_| s.spawn(|| y.to_bits().unwrap())).collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let want = build(Device::Cpu).to_bits().unwrap();
        for r in &results {
            assert_eq!(r, &want, "round {round}");
        }
    }
}
