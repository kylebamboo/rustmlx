#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Regression tests for code-review findings on the eval path and shape validation.

use rustmlx::{Array, Device};

type Consumer = dyn Fn(&Array) -> Option<Array>;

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

/// Invariant (from review): a view with zero elements keeps its source offset, so no view
/// ever points past its storage. (The review's crash scenario did not reproduce: consumers
/// copy such non-row-major views before reading by offset. The rule is kept as a cheap
/// invariant and asserted directly here.)
#[test]
fn zero_element_views_never_point_past_storage() {
    for d in [Device::Cpu, Device::Gpu] {
        let e = Array::from_slice(&[], &[0, 100_000], d).unwrap().slice(1, 5000, 6000);
        assert_eq!(e.shape(), [0, 1000]);
        assert_eq!(e.offset(), 0, "empty view must keep the source offset");
        let b = Array::from_slice(&[], &[100_000, 0], d).unwrap().slice(0, 5000, 6000);
        assert_eq!(b.offset(), 0);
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
    assert!(rustmlx::rope_tables(0, 8, 64, 10_000.0, -1.0, g).is_err(), "non-positive scale");
    assert!(rustmlx::rope_tables(0, 8, 64, 10_000.0, 0.0, g).is_err(), "zero scale");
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

/// Property test: random chains of views (slice, transpose, broadcast, reshape) over arrays
/// that may have 0-length dims evaluate on both streams without panicking and agree bit for
/// bit, through a copy + binary op, a row reduction and a softmax.
#[test]
fn random_view_chains_including_empty_dims() {
    let mut r = reference::rng::Rng::new(77);
    for case in 0..300 {
        let shape: Vec<usize> = (0..3).map(|_| (r.next_u32() % 4) as usize).collect(); // dims 0..3
        let n: usize = shape.iter().product();
        let data: Vec<f32> = (0..n).map(|i| i as f32 + 0.5).collect();
        let ops: Vec<u32> = (0..4).map(|_| r.next_u32()).collect();
        let build = |d: Device| -> Array {
            let mut a = Array::from_slice(&data, &shape, d).unwrap();
            for &o in &ops {
                let nd = a.ndim();
                a = match o % 4 {
                    0 if nd > 0 => {
                        let ax = (o / 4) as usize % nd;
                        let len = a.shape()[ax];
                        let start = if len == 0 { 0 } else { (o / 16) as usize % (len + 1) };
                        let stop = start + if len == start { 0 } else { (o / 64) as usize % (len - start + 1) };
                        a.slice(ax as isize, start, stop)
                    }
                    1 => a.t(),
                    2 => {
                        let mut s = a.shape().to_vec();
                        s.insert(0, 2);
                        a.broadcast_to(&s)
                    }
                    _ => {
                        let m = a.size();
                        a.reshape(&[m])
                    }
                };
            }
            a
        };
        // consumers: a copy + strided binary op, and (rank >= 1) row ops that read the view's
        // buffer by offset, which is where a past-the-end offset would be dereferenced
        let consumers: [&Consumer; 3] = [
            &|a| Some(&a.contiguous() + a),
            &|a| (a.ndim() > 0).then(|| a.sum(-1)),
            &|a| (a.ndim() > 0).then(|| a.reshape(&[1, a.size()]).softmax(-1)),
        ];
        for (k, f) in consumers.iter().enumerate() {
            let (Some(g), Some(c)) = (f(&build(Device::Gpu)), f(&build(Device::Cpu))) else { continue };
            assert_eq!(g.to_bits().unwrap(), c.to_bits().unwrap(), "case {case} consumer {k}: shape {shape:?} ops {ops:?}");
        }
    }
}

/// Failure paths return `Err` (never a panic, never a Metal abort, which would kill this
/// process): bad shapes on every `try_` op, allocations the system must refuse, and
/// missing or malformed files.
#[test]
fn failures_are_results_not_panics_or_aborts() {
    use rustmlx::{Array, AttnMask, Device, Dtype, Error};
    let g = Device::Gpu;
    let a = Array::from_slice(&[1.0; 6], &[2, 3], g).unwrap();
    let b = Array::from_slice(&[1.0; 6], &[3, 2], g).unwrap();
    let bad = |r: rustmlx::Result<Array>| matches!(r, Err(Error::InvalidArgument(_)));
    // bad shapes
    assert!(bad(Array::from_slice(&[1.0; 5], &[2, 3], g)), "data length");
    assert!(bad(Array::from_slice(&[], &[1; 9], g)), "rank > 8");
    assert!(bad(Array::from_slice(&[], &[usize::MAX, 2, 0], g)), "element count overflow");
    assert!(bad(a.try_matmul(&a)), "matmul inner dims");
    assert!(bad(a.try_reshape(&[4, 2])), "reshape count");
    assert!(bad(a.try_broadcast_to(&[3, 3])), "broadcast");
    assert!(bad(a.try_binary(&b, rustmlx::BinaryOp::Add)), "elementwise shapes");
    assert!(bad(a.try_slice(1, 2, 5)), "slice range");
    assert!(bad(a.try_sum(5)), "axis");
    assert!(bad(Array::try_concatenate(&[&a, &b], 0)), "concatenate");
    assert!(bad(a.try_take_rows(&a)), "take_rows index dtype");
    assert!(bad(a.try_rms_norm(&a, 1e-5)), "norm weight shape");
    assert!(bad(Array::try_attention(&a, &a, &a, 0.5, AttnMask::None)), "attention rank");
    assert!(bad(Array::try_write_slice(&a, &b, 0, 1)), "write_slice");
    assert!(bad(Array::try_swiglu(&a, &b)), "swiglu shapes");
    assert!(bad(a.astype(Dtype::BF16).try_matmul(&b)), "mixed dtypes");
    // allocations the system must refuse: Err, not abort
    let ctx = rustmlx::context().unwrap();
    let too_big = ctx.device.max_buffer_length().saturating_add(1 << 20);
    assert!(matches!(ctx.device.new_buffer(too_big, kernels::metal::ResourceOptions::SHARED), Err(Error::ObjectCreation(_))));
    assert!(matches!(kernels::metal::HostMem::zeroed(usize::MAX / 2), Err(Error::Allocation { .. })));
    assert!(matches!(kernels::metal::HostMem::zeroed(usize::MAX), Err(Error::Allocation { .. })));
    // the library keeps working afterwards
    assert_eq!((&a + &a).sum(-1).to_vec().unwrap(), vec![6.0, 6.0]);
    // missing / malformed files
    let missing = std::env::temp_dir().join(format!("rustmlx-missing-{}", std::process::id()));
    assert!(matches!(rustmlx::safetensors::SafeTensors::open(missing.join("x.safetensors"), g), Err(Error::Io(_))));
    assert!(rustmlx::nn::LlamaModel::load(&missing, g).is_err());
    assert!(matches!(rustmlx::tokenizer::Tokenizer::from_file(missing.join("tokenizer.json")), Err(Error::Io(_))));
    assert!(rustmlx::json::parse("{\"a\":").is_err());
}

/// The contract check measures this machine and reports, never panics.
#[test]
fn fp_contract_verifies_on_this_machine() {
    let r = rustmlx::verify_fp_contract().expect("the FP contract holds on the development machine");
    assert!(r.checks >= 10 && !r.gpu.is_empty());
}
