#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! The eval timeline (`alloc::set_timeline`, diagnostics): one record per command buffer, host
//! marks in phase order, and every timestamp on one clock (each command buffer ran between
//! eval's start and the end of its flush). Recording must not change results.
//! (One test in this binary: the timeline is process-wide.)

use rustmlx::{Array, Device, EvalOptions, alloc, eval_with};

#[test]
fn timeline_records_every_command_buffer_on_one_clock() {
    let n = 1 << 16;
    let one = Array::from_slice(&vec![1.0f32; n], &[n], Device::Gpu).unwrap();
    let mut x = Array::from_slice(&vec![0.0f32; n], &[n], Device::Gpu).unwrap();
    let steps = 150; // > 2 command buffers of 64 dispatches
    for _ in 0..steps {
        x = &x + &one;
    }
    alloc::set_timeline(true);
    let _ = alloc::timeline();
    eval_with(&[&x], EvalOptions { fuse: false }).unwrap();
    alloc::set_timeline(false);
    let (marks, bufs) = alloc::timeline();
    assert!(x.to_vec().unwrap().iter().all(|&v| v == steps as f32));

    let tags: Vec<&str> = marks.iter().map(|m| m.0).collect();
    assert_eq!(tags, ["eval", "ordered", "planned", "encoded", "flushed"], "unfused eval: no plan marks");
    assert!(marks.windows(2).all(|w| w[0].1 <= w[1].1), "marks out of order: {marks:?}");
    assert_eq!(bufs.len(), 3);
    assert_eq!(bufs.iter().map(|b| b.dispatches).sum::<usize>(), steps);
    let (start, end) = (marks[0].1, marks[4].1);
    for b in &bufs {
        let t = b.times;
        assert!(start <= b.committed && b.committed <= b.wait_end && b.wait_end <= end, "{b:?}");
        assert!(start <= t.gpu_start && t.gpu_start <= t.gpu_end && t.gpu_end <= b.wait_end, "{b:?}");
        assert!(start <= t.kernel_start && t.kernel_start <= t.kernel_end, "{b:?}");
    }
    assert!(bufs.windows(2).all(|w| w[0].times.gpu_end <= w[1].times.gpu_start), "command buffers overlap");

    // off: nothing recorded
    let y = &x + &one;
    y.eval().unwrap();
    let (marks, bufs) = alloc::timeline();
    assert!(marks.is_empty() && bufs.is_empty());
}
