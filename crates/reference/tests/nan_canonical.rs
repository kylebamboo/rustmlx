#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Every elementwise reference result that is a NaN is the canonical NaN, in every build profile.
//!
//! Regression: `canon(flush(a).sqrt())` returned the input payload (`sqrt(0x7fc01234) =
//! 0x7fc01234`) in debug builds. After inlining, LLVM rewrote `isnan(sqrt(x))` to `x < 0`, and
//! SelectionDAG folded `select(x < 0, NaN, fsqrt x)` to `fsqrt x`, while AArch64 `fsqrt` keeps
//! the payload. Whether the fold fired depended on the codegen-unit split (incremental debug
//! builds: yes; release: no), so this file is an integration test (cross-crate inlining, as in
//! the runtime's CPU stream) with the op chosen at run time, the shape that exposed it.
//! `make test-debug` runs it in the profile where it failed.

use reference::elementwise::{BinaryOp, UnaryOp, binary, unary};
use reference::fp::CANONICAL_NAN_F32;
use reference::rng::Rng;

/// Specials (±0, ±1, ±inf, subnormals, NaNs with payloads and both signs) plus random bits.
fn inputs() -> Vec<f32> {
    let mut v: Vec<u32> = vec![
        0, 0x8000_0000, 0x3f80_0000, 0xbf80_0000, 0x7f80_0000, 0xff80_0000, 1, 0x8000_0001, 0x007f_ffff, 0x807f_ffff, 0x7fc0_0000, 0xffc0_0000, 0x7fc0_1234, 0xffc0_0001, 0x7f80_0001,
        0xff80_0001, 0x7fff_ffff, 0xffff_ffff, 0x7fa0_0000,
    ];
    let mut r = Rng::new(0x4e41);
    v.extend((0..1 << 14).map(|_| r.next_u32()));
    std::hint::black_box(v).into_iter().map(f32::from_bits).collect()
}

#[inline(always)]
fn check_unary(op: UnaryOp, x: &[f32]) {
    for &v in x {
        let y = unary(op, v);
        assert!(!y.is_nan() || y.to_bits() == CANONICAL_NAN_F32, "{op:?}({:#010x}) = {:#010x}", v.to_bits(), y.to_bits());
    }
}

#[test]
fn unary_nan_results_are_canonical() {
    let x = inputs();
    // One loop per op with the op a constant (the match folds, the op inlines into the loop),
    // then all ops through a runtime value.
    check_unary(UnaryOp::Sqrt, &x);
    check_unary(UnaryOp::Rsqrt, &x);
    check_unary(UnaryOp::Exp, &x);
    check_unary(UnaryOp::Log, &x);
    for op in std::hint::black_box([UnaryOp::Exp, UnaryOp::Neg, UnaryOp::Abs, UnaryOp::Relu, UnaryOp::Log, UnaryOp::Sqrt, UnaryOp::Rsqrt]) {
        check_unary(op, &x);
    }
}

#[test]
fn sqrt_rsqrt_nan_cases_and_values() {
    let x = inputs();
    for &v in &x {
        let b = v.to_bits();
        // NaN or negative nonzero (after flushing subnormals) -> canonical NaN.
        let neg = b > 0x8000_0000 && (b & 0x7f80_0000) != 0;
        let nan = (b & 0x7fff_ffff) > 0x7f80_0000;
        for (name, y) in [("sqrt", reference::ops::sqrt(v)), ("rsqrt", reference::ops::rsqrt(v))] {
            if nan || neg {
                assert_eq!(y.to_bits(), CANONICAL_NAN_F32, "{name}({b:#010x})");
            } else {
                assert!(!y.is_nan(), "{name}({b:#010x}) = NaN");
            }
        }
    }
    assert_eq!(reference::ops::sqrt(-0.0).to_bits(), 0x8000_0000);
    assert_eq!(reference::ops::sqrt(f32::from_bits(0x8000_0001)).to_bits(), 0x8000_0000, "DAZ: -subnormal -> -0");
    assert_eq!(reference::ops::rsqrt(-0.0), f32::NEG_INFINITY);
    assert_eq!(reference::ops::sqrt(4.0), 2.0);
    assert_eq!(reference::ops::rsqrt(4.0), 0.5);
    assert_eq!(reference::ops::sqrt(f32::INFINITY), f32::INFINITY);
    assert_eq!(reference::ops::rsqrt(f32::INFINITY), 0.0);
}

#[test]
fn binary_nan_results_are_canonical() {
    let x = inputs();
    let ops = std::hint::black_box([BinaryOp::Add, BinaryOp::Sub, BinaryOp::Mul, BinaryOp::Div, BinaryOp::Maximum, BinaryOp::Minimum]);
    for op in ops {
        for (i, &a) in x.iter().enumerate() {
            let b = x[(i * 7 + 3) % x.len()];
            for (p, q) in [(a, b), (b, a), (a, a)] {
                let y = binary(op, p, q);
                assert!(!y.is_nan() || y.to_bits() == CANONICAL_NAN_F32, "{op:?}({:#010x}, {:#010x}) = {:#010x}", p.to_bits(), q.to_bits(), y.to_bits());
            }
        }
    }
}
