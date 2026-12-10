//! Decode throughput of a model directory: a prefill of `context` tokens (default 20), then single-token steps
//! (forward + argmax, evaluated), reporting the median step.
//!
//! cargo run --release -p rustmlx --example bench_decode -- <model-dir> [steps] [context]

use rustmlx::nn::LlamaModel;
use rustmlx::{Device, Result};
use std::time::Instant;

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let Some(dir) = args.next() else {
        eprintln!("usage: bench_decode <model-dir> [steps] [context]");
        std::process::exit(2);
    };
    let steps: usize = args.next().and_then(|s| s.parse().ok()).unwrap_or(50).max(1);
    let m = LlamaModel::load(&dir, Device::Gpu)?;
    let mut cache = m.new_cache();
    let context: u32 = args.next().and_then(|s| s.parse().ok()).unwrap_or(20).max(1);
    let prompt: Vec<u32> = (0..context).map(|i| 1000 + i % 5000).collect();
    let t = Instant::now();
    m.forward(&prompt, &mut cache, true)?.try_argmax(-1)?.to_bits()?;
    println!("prefill {} tokens: {:.2?}", prompt.len(), t.elapsed());
    let mut ts = vec![];
    for _ in 0..steps {
        let t = Instant::now();
        m.forward(&[1234], &mut cache, true)?.try_argmax(-1)?.to_bits()?;
        ts.push(t.elapsed());
    }
    ts.sort();
    let med = ts[ts.len() / 2];
    println!("decode: median {med:.2?}/token ({:.1} tok/s), best {:.2?}", 1.0 / med.as_secs_f64(), ts[0]);
    Ok(())
}
