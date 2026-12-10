#![allow(clippy::unwrap_used, clippy::expect_used)] // tests/examples/tools may unwrap
//! GPU kernel == reference, bit for bit. (Contract tier T2.)
//! Exhaustive 2^32 sweeps (incl. exp f32) live in fp_exhaustive.rs / the fpcheck binary.

use kernels::Context;
use reference::math::exp_f32;
use reference::reduce::sum_row_f32;
use reference::rng::Rng;

#[test]
fn owned_f16_bf16_exhaustive() {
    for c in kernels::probe::owned_half_exhaustive(&Context::new().unwrap()).unwrap() {
        assert!(c.ok(), "{}: {} mismatches, first {:?}", c.name, c.mismatches, c.example);
    }
}

#[test]
fn exp_f32_sampled() {
    let ctx = Context::new().unwrap();
    let mut r = Rng::new(42);
    let mut x: Vec<f32> = (0..1 << 22)
        .map(|i| if i % 2 == 0 { r.any_f32() } else { r.uniform(-110.0, 95.0) })
        .collect();
    x.extend([0.0, -0.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 88.72283, 88.72284, -87.33655, -103.97, -104.0, 89.0]);
    let y = ctx.map_f32("exp_f32", &[&x]).unwrap();
    let bad: Vec<usize> = (0..x.len()).filter(|&i| y[i].to_bits() != exp_f32(x[i]).to_bits()).collect();
    for &i in bad.iter().take(5) {
        println!("x={:#010x} gpu={:#010x} ref={:#010x}", x[i].to_bits(), y[i].to_bits(), exp_f32(x[i]).to_bits());
    }
    assert!(bad.is_empty(), "{} mismatches", bad.len());
}

/// Adversarial rows: huge cancellations make every summation order give different bits.
fn adversarial_row(r: &mut Rng, n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| match i % 5 {
            0 => r.uniform(-1e7, 1e7),
            1 => r.uniform(-1.0, 1.0),
            2 => r.uniform(-1e-3, 1e-3) * 1e-30,
            3 => -r.uniform(0.0, 1e7),
            _ => f32::from_bits(r.next_u32() & 0x807f_ffff), // subnormals (flushed by contract)
        })
        .collect()
}

#[test]
fn sum_rows_matches_reference_tree() {
    let ctx = Context::new().unwrap();
    let mut r = Rng::new(9);
    for &n in &[1usize, 7, 31, 32, 33, 255, 256, 257, 1000, 4096, 65_537, 1 << 20] {
        let rows = if n > 100_000 { 3 } else { 17 };
        let x: Vec<f32> = (0..rows).flat_map(|_| adversarial_row(&mut r, n)).collect();
        let g = ctx.sum_rows_f32(&x, rows).unwrap();
        for row in 0..rows {
            let want = sum_row_f32(&x[row * n..(row + 1) * n]);
            assert_eq!(g[row].to_bits(), want.to_bits(), "n={n} row={row} gpu={} ref={want}", g[row]);
        }
        // order sensitivity sanity check: naive sequential sum differs for big n
        if n >= 4096 {
            let naive = x[..n].iter().fold(0.0f32, |a, &b| a + b);
            println!("n={n}: tree={} naive-sequential={naive}", g[0]);
        }
    }
}

#[test]
fn sum_rows_specials() {
    let ctx = Context::new().unwrap();
    let cases: Vec<Vec<f32>> = vec![
        vec![-0.0; 300],
        vec![f32::MAX, f32::MAX, -f32::MAX],
        vec![f32::INFINITY, f32::NEG_INFINITY],
        vec![1.0, f32::NAN, 2.0],
        vec![f32::from_bits(0x7fa0_0001); 5], // signalling-ish NaN payload -> canonical
    ];
    for x in cases {
        let g = ctx.sum_rows_f32(&x, 1).unwrap()[0];
        let want = sum_row_f32(&x);
        assert_eq!(g.to_bits(), want.to_bits(), "{x:?}: gpu={g:?} ref={want:?}");
    }
}

#[test]
fn sum_rows_run_to_run_deterministic() {
    let ctx = Context::new().unwrap();
    let mut r = Rng::new(11);
    let x = adversarial_row(&mut r, 1 << 22);
    let first = ctx.sum_rows_f32(&x, 4).unwrap();
    for _ in 0..50 {
        let again = ctx.sum_rows_f32(&x, 4).unwrap();
        assert!(first.iter().zip(&again).all(|(a, b)| a.to_bits() == b.to_bits()));
    }
}
