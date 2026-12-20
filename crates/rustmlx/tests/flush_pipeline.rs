#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Eval's byte-limit backpressure never drains the GPU: when a graph's outputs pass the batch byte
//! limit, the host waits for the oldest command buffer only while a newer one is already committed
//! behind it. (Waiting for the only one in flight cost its successor 15 to 50 ms of driver
//! scheduling latency per command buffer on a 4096-token Qwen4 prefill.)
//! (The timeline and the allocation peak are process-wide: the tests take `SERIAL`.)

use rustmlx::{Array, Device, EvalOptions, alloc, eval_with};
use std::sync::Mutex;

static SERIAL: Mutex<()> = Mutex::new(());

#[test]
fn byte_limit_flush_keeps_a_newer_command_buffer_committed() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let n = 10 << 20; // 40 MiB per step: the 256 MiB byte limit is passed every 7 steps
    let one = Array::from_slice(&vec![1.0f32; n], &[n], Device::Gpu).unwrap();
    let mut x = Array::from_slice(&vec![0.0f32; n], &[n], Device::Gpu).unwrap();
    let steps = 40;
    let mut mid = None;
    for i in 0..steps {
        x = &x + &one;
        if i == 14 {
            mid = Some(x.clone()); // read after the graph: its buffer is waited for mid-graph
        }
    }
    let mid = mid.unwrap();
    let mid_view = mid.reshape(&[10, n / 10]); // a view of a mid-graph output, no dispatch of its own
    alloc::set_timeline(true);
    let _ = alloc::timeline();
    eval_with(&[&x, &mid_view], EvalOptions { fuse: false }).unwrap();
    alloc::set_timeline(false);
    let (_, bufs) = alloc::timeline();
    assert!(x.to_vec().unwrap().iter().all(|&v| v == steps as f32));
    assert!(mid_view.to_vec().unwrap().iter().all(|&v| v == 15.0), "a mid-graph output read after the flush");
    assert!(bufs.len() >= 3, "the byte limit never split the graph: {} command buffers", bufs.len());
    for (k, w) in bufs.windows(2).enumerate() {
        assert!(w[1].committed <= w[0].wait_start, "the host waited for command buffer {k} before committing {}", k + 1);
    }
}

/// The memory the policy may hold: a chain of node-sized outputs (96 MiB each) keeps the waited-for,
/// the queued and the open command buffer's outputs alive, about twice the 256 MiB limit but not
/// more; `kvcache::estimate` counts that (`EVAL_FLUSH_BYTES`).
#[test]
fn node_sized_outputs_stay_within_twice_the_byte_limit() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let n = 24 << 20; // 96 MiB per step
    let node = 4 * n as isize;
    let limit = 256isize << 20;
    let one = Array::from_slice(&vec![1.0f32; n], &[n], Device::Gpu).unwrap();
    let mut x = Array::from_slice(&vec![0.0f32; n], &[n], Device::Gpu).unwrap();
    let steps = 24;
    for _ in 0..steps {
        x = &x + &one;
    }
    alloc::reset_peak();
    let base = alloc::owned_bytes();
    eval_with(&[&x], EvalOptions { fuse: false }).unwrap();
    let peak = alloc::peak_owned_bytes() - base;
    assert!(x.to_vec().unwrap().iter().all(|&v| v == steps as f32));
    assert!(peak <= 2 * limit + 2 * node, "peak {} MiB: the flush holds more than twice its limit", peak >> 20);
    assert!(peak >= limit, "peak {} MiB: the chain never reached the byte limit", peak >> 20);
}
