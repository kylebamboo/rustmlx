//! Decode steps reuse the fusion plan (eval's plan cache): a GPU decode loop whose steps hit
//! the plan of the step before, with logits equal bit for bit to the same loop planned
//! afresh on every step (shared by the dense, hybrid and MoE model tests).
#![allow(dead_code, clippy::unwrap_used, clippy::expect_used)]

use rustmlx::Device;
use rustmlx::nn::LlamaModel;
use std::path::Path;

/// Per step: this thread's plan-cache (hits, misses, hits verified against a fresh plan).
type Stats = (usize, usize, usize);

fn delta(a: Stats, b: Stats) -> Stats {
    (b.0 - a.0, b.1 - a.1, b.2 - a.2)
}

/// Prefill `prompt`, then decode `toks` one at a time (each step evaluated): every step's
/// logits bits and plan-cache counts. `fresh`: drop every cached plan (and kernel) before each
/// step, so each step plans from scratch.
fn decode(m: &LlamaModel, prompt: &[u32], toks: &[u32], fresh: bool) -> (Vec<Vec<u32>>, Vec<Stats>) {
    let mut cache = m.new_cache();
    m.forward(prompt, &mut cache, true).unwrap().eval().unwrap();
    let (mut rows, mut stats) = (vec![], vec![]);
    for &t in toks {
        if fresh {
            rustmlx::clear_kernel_cache().unwrap();
        }
        let s0 = rustmlx::plan_cache_thread_stats();
        let l = m.forward(&[t], &mut cache, true).unwrap();
        l.eval().unwrap();
        stats.push(delta(s0, rustmlx::plan_cache_thread_stats()));
        rows.push(l.to_bits().unwrap());
    }
    (rows, stats)
}

/// Decoding `toks` after `prompt` on the GPU: from the third step on, every eval of a step
/// hits the plan cache (debug builds: each hit verified against a fresh plan), and the logits
/// equal those of the same decode planned afresh on every step. Steps where `misses_at` holds
/// (a structural change, e.g. the KV view's length reaching the cache's capacity) may miss.
/// Returns the steps' stats. Callers serialise tests that clear the kernel cache.
pub fn check(dir: &Path, prompt: &[u32], toks: &[u32], misses_at: impl Fn(usize) -> bool) -> Vec<Stats> {
    let m = LlamaModel::load(dir, Device::Gpu).unwrap();
    let (cached, stats) = decode(&m, prompt, toks, false);
    let (fresh, fresh_stats) = decode(&m, prompt, toks, true);
    assert!(fresh_stats.iter().all(|s| s.0 == 0), "a step after a clear hit: {fresh_stats:?}");
    assert_eq!(cached, fresh, "cached plans changed the logits");
    for (k, s) in stats.iter().enumerate().skip(2) {
        if misses_at(k) {
            continue;
        }
        assert!(s.0 >= 1 && s.1 == 0, "step {k} missed the plan cache: {stats:?}");
        if cfg!(debug_assertions) {
            assert_eq!(s.2, s.0, "step {k}: a hit was not verified against a fresh plan");
        }
    }
    stats
}
