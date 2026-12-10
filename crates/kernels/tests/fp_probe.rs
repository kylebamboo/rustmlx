#![allow(clippy::unwrap_used, clippy::expect_used)] // tests/examples/tools may unwrap
#![deny(unsafe_code)]
//! Fast FP-contract probes (see kernels::probe and docs/FP_CONTRACT.md).

use kernels::{Context, probe};

fn assert_all(checks: &[probe::Check]) {
    for c in checks {
        println!("{:<34} {:>9} checked {:>7} mismatches {}", c.name, c.checked, c.mismatches, c.example.as_deref().unwrap_or(""));
    }
    let bad: Vec<&str> = checks.iter().filter(|c| !c.ok()).map(|c| c.name.as_str()).collect();
    assert!(bad.is_empty(), "FP contract violated: {bad:?}");
}

#[test]
fn arithmetic_matches_reference_ops() {
    assert_all(&probe::arithmetic(&Context::new().unwrap()).unwrap());
}

#[test]
fn ftz_tininess_is_detected_before_rounding() {
    assert_all(&probe::underflow_boundary(&Context::new().unwrap()).unwrap());
}

#[test]
fn contraction_is_off() {
    let ctx = Context::new().unwrap();
    assert_all(&[probe::contraction(&ctx).unwrap()]);
    println!("without pragma: {} contracted (informational)", probe::contraction_without_pragma(&ctx).unwrap());
}

#[test]
fn hardware_conversions_match_measured_models() {
    assert_all(&probe::conversions(&Context::new().unwrap()).unwrap());
}
