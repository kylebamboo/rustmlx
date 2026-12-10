#![allow(clippy::unwrap_used, clippy::expect_used)] // tests/examples/tools may unwrap
//! Exhaustive 2^32 sweeps (release + --ignored):
//!   cargo test --release -p kernels --test fp_exhaustive -- --ignored --nocapture

use kernels::{Context, probe};

#[test]
#[ignore]
fn exhaustive_sweeps() {
    let checks = probe::exhaustive(&Context::new().unwrap()).unwrap();
    for c in &checks {
        println!("{:<34} {:>10} checked {:>6} mismatches {}", c.name, c.checked, c.mismatches, c.example.as_deref().unwrap_or(""));
    }
    assert!(checks.iter().all(|c| c.ok()));
}
