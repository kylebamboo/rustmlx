#![allow(clippy::unwrap_used, clippy::expect_used)] // tests/examples/tools may unwrap
#![deny(unsafe_code)]
//! Fast FP-contract probes (see kernels::probe and docs/FP_CONTRACT.md).
//!
//! Stricter than `rustmlx::verify_fp_contract`, on purpose: every contract check must pass, and
//! every informational check must match the result recorded below. An informational change is
//! not a contract break, but it fails here so a new chip or OS gets a deliberate look.

use kernels::{Context, probe};

/// Every check `probe::fast` runs that the contract relies on (`breaks_contract` fails on it).
const CONTRACT: &[&str] = &[
    "add (mixed)",
    "sub (mixed)",
    "mul (mixed)",
    "div (mixed)",
    "sqrt (mixed)",
    "rsqrt (mixed)",
    "fma (mixed)",
    "moe top-k selection (flushed compares, ties, NaN)",
    "boundary inputs discriminate",
    "mul (2^-126 boundary)",
    "div (2^-126 boundary)",
    "fma boundary inputs discriminate",
    "fma (2^-126 boundary)",
    "x*z+x not contracted",
    "half() == RNE",
    "exp f16 (all 2^16)",
    "exp bf16 (all 2^16)",
    "log f16 (all 2^16)",
    "log bf16 (all 2^16)",
];

/// The informational checks (`probe::INFORMATIONAL`): (name, measured result `ok()`, why the
/// contract does not depend on it). Measured on Apple M3 Ultra (macOS 27.2) & Apple M4 Pro (macOS 27.0).
const INFORMATIONAL_EXPECTED: &[(&str, bool, &str)] = &[
    (
        "bfloat() == RNE(DAZ)",
        true,
        "kernels never call hardware bfloat(); f32 -> bf16 is bit manipulation (rx_f32_to_bf16, dtype.metal)",
    ),
    (
        "compare flushes subnormal operands",
        true,
        "comparison kernels flush operands by bit manipulation first (FP_CONTRACT.md, Comparisons); \
         the contract check is the moe top-k selection",
    ),
];

/// Contract checks must pass; informational ones must match their recorded result.
fn assert_all(checks: &[probe::Check]) {
    for c in checks {
        println!("{:<34} {:>9} checked {:>7} mismatches {}", c.name, c.checked, c.mismatches, c.example.as_deref().unwrap_or(""));
    }
    let bad: Vec<&str> = checks.iter().filter(|c| c.breaks_contract()).map(|c| c.name.as_str()).collect();
    assert!(bad.is_empty(), "FP contract violated: {bad:?}");
    for c in checks.iter().filter(|c| c.informational()) {
        let (_, want, why) = INFORMATIONAL_EXPECTED.iter().find(|(n, ..)| *n == c.name).expect("informational check without a recorded expectation");
        assert_eq!(
            c.ok(),
            *want,
            "informational check {:?} changed (ok: expected {want}, got {}; {} of {} mismatched; first: {:?}). \
             Not a contract break ({why}), but re-examine it: should the contract depend on it now?",
            c.name,
            c.ok(),
            c.mismatches,
            c.checked,
            c.example
        );
    }
}

fn shared_ctx() -> &'static Context {
    static CTX: std::sync::OnceLock<Context> = std::sync::OnceLock::new();
    CTX.get_or_init(|| Context::new().unwrap())
}

fn fast_checks() -> &'static [probe::Check] {
    static CHECKS: std::sync::OnceLock<Vec<probe::Check>> = std::sync::OnceLock::new();
    CHECKS.get_or_init(|| probe::fast(shared_ctx()).unwrap())
}

#[test]
fn arithmetic_matches_reference_ops() {
    let _ = fast_checks();
    assert_all(&probe::arithmetic(shared_ctx()).unwrap());
}

#[test]
fn ftz_tininess_is_detected_before_rounding() {
    assert_all(fast_checks());
}

#[test]
fn contraction_is_off() {
    let ctx = shared_ctx();
    assert_all(&[probe::contraction(ctx).unwrap()]);
    // The probe discriminates only if the compiler contracts x*z+x without the pragma.
    let contracted = probe::contraction_without_pragma(ctx).unwrap();
    println!("without pragma: {contracted} contracted (informational)");
    assert!(contracted > 0, "informational: without the pragma nothing was contracted, so `x*z+x not contracted` no longer discriminates");
}

#[test]
fn hardware_conversions_match_measured_models() {
    assert_all(fast_checks());
}

#[test]
fn compares_match_measured_model() {
    assert_all(&[probe::compare_daz(shared_ctx()).unwrap()]);
}

/// Every probe is classified: a contract check or a listed informational one (never both), and
/// the informational list here matches `probe::INFORMATIONAL`. So a new probe cannot be added
/// without deciding whether the contract rests on it.
#[test]
fn every_check_is_classified() {
    let names: Vec<&str> = INFORMATIONAL_EXPECTED.iter().map(|(n, ..)| *n).collect();
    assert_eq!(names, probe::INFORMATIONAL, "INFORMATIONAL_EXPECTED must list exactly probe::INFORMATIONAL");
    let checks = fast_checks();
    for c in checks {
        let (contract, info) = (CONTRACT.contains(&c.name.as_str()), c.informational());
        assert!(contract != info, "check {:?} must be exactly one of CONTRACT or probe::INFORMATIONAL", c.name);
    }
    let ran: Vec<&str> = checks.iter().map(|c| c.name.as_str()).collect();
    for n in CONTRACT.iter().chain(probe::INFORMATIONAL) {
        assert!(ran.contains(n), "{n:?} is classified but probe::fast no longer runs it");
    }
    assert_all(checks);
}
