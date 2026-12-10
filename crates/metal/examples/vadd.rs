#![allow(clippy::unwrap_used, clippy::expect_used)] // tests/examples/tools may unwrap
#![deny(unsafe_code)]
//! Week-1 exit criterion: c = a + b on the GPU, zero external dependencies.
//! Exercises: device, queue, library-from-source, pipeline, shared + no-copy buffers,
//! encoder, commit/wait, autorelease pools. Loop it under `leaks --atExit` to check RAII.

use metal::*;

const SRC: &str = r#"
#include <metal_stdlib>
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
using namespace metal;
kernel void vadd_f32(device const float* a [[buffer(0)]],
                     device const float* b [[buffer(1)]],
                     device float*       c [[buffer(2)]],
                     constant uint&      n [[buffer(3)]],
                     uint i [[thread_position_in_grid]]) {
    if (i < n) c[i] = a[i] + b[i];
}
"#;

fn main() -> Result<()> {
    let iters: usize = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(1);
    let dev = Device::system_default()?;
    println!("device: {}", dev.name());
    let queue = dev.new_command_queue()?;
    let lib = dev.new_library_with_source(SRC, &CompileOptions::bit_exact()?)?;
    let pso = dev.new_compute_pipeline(&lib.function("vadd_f32")?)?;

    let n: u32 = 1_000_003; // deliberately not a multiple of the threadgroup size
    for it in 0..iters {
        autorelease_pool(|| -> Result<()> {
            let a: Vec<f32> = (0..n).map(|i| i as f32 * 0.5).collect();
            let b = dev.new_buffer_with_data(&a, ResourceOptions::SHARED)?;

            // `a` operand via zero-copy host memory
            let mut host = HostMem::zeroed(n as usize * 4)?;
            for (i, x) in host.as_mut_slice::<f32>()[..n as usize].iter_mut().enumerate() {
                *x = 1.0 / (i as f32 + 1.0);
            }
            let a_vals: Vec<f32> = host.as_slice::<f32>()[..n as usize].to_vec();
            let a_buf = dev.new_buffer_no_copy(host)?;
            let c = dev.new_buffer(n as usize * 4, ResourceOptions::SHARED)?;

            let cb = queue.command_buffer()?;
            let enc = cb.compute_encoder()?;
            enc.set_pipeline(&pso);
            enc.set_buffer(0, &a_buf, 0);
            enc.set_buffer(1, &b, 0);
            enc.set_buffer(2, &c, 0);
            enc.set_value(3, n);
            let tg = pso.max_total_threads_per_threadgroup().min(256);
            enc.dispatch_threads(MTLSize::x(n as usize), MTLSize::x(tg));
            enc.end_encoding();
            cb.commit_and_wait()?;

            let out: Vec<f32> = c.to_vec(0, n as usize)?;
            let mismatches = (0..n as usize).filter(|&i| (a_vals[i] + a[i]).to_bits() != out[i].to_bits()).count();
            assert_eq!(mismatches, 0, "GPU result differs from CPU in {mismatches} elements");
            if it == 0 {
                println!("vadd: {n} elements, bit-identical to CPU ✓");
            }
            Ok(())
        })?;
    }
    drop((pso, lib, queue, dev));
    let live = HOSTMEM_LIVE.load(std::sync::atomic::Ordering::Relaxed);
    println!("host allocations still live: {live}");
    assert_eq!(live, 0, "no-copy deallocator block did not free host memory");
    Ok(())
}
