#![allow(clippy::unwrap_used, clippy::expect_used)] // tests/examples/tools may unwrap
#![deny(unsafe_code)]
//! Phase-1 smoke test: lazy graph on both streams, bit-identical. Loop it under `leaks`.
use rustmlx::{Array, Device};

fn main() -> rustmlx::Result<()> {
    let iters: usize = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(1);
    let a: Vec<f32> = (0..256 * 1024).map(|i| ((i * 7919) % 1000) as f32 * 1e-3 - 0.5).collect();
    let b: Vec<f32> = (0..1024).map(|i| i as f32 * 1e-4).collect();
    for it in 0..iters {
        let run = |d| -> rustmlx::Result<Vec<f32>> {
            let x = Array::from_slice(&a, &[1024, 256], d)?.t(); // non-contiguous [256, 1024]
            let y = Array::from_slice(&b, &[1024], d)?;           // broadcast
            (&x + &y).exp().sum(-1).to_vec()
        };
        let (g, c) = (run(Device::Gpu)?, run(Device::Cpu)?);
        assert!(g.iter().zip(&c).all(|(p, q)| p.to_bits() == q.to_bits()));
        if it == 0 {
            println!("(&a.t() + &b).exp().sum(-1): {} rows, GPU == CPU bit-for-bit ✓", g.len());
        }
    }
    rustmlx::alloc::clear_cache();
    println!("live nodes {}, live buffers {}", rustmlx::live_nodes(), rustmlx::alloc::live_buffers());
    Ok(())
}
