//! `Array::try_fast_matmul` with one activation row per batch entry (`M == 1`): the Fast decode matvec
//! (`t1_dense_mv_nc_*` for N-contiguous weights, `t1_dense_mv_kc_*` for narrow K-contiguous ones, f16 / bf16 / f32: the absorbed MLA `W_uk` / `W_uv` shapes) against the exact
//! matvec within an accumulation-order tolerance, including strided activation views (a slice of the
//! query), f16 / bf16 operands with f16 / bf16 / f32 outputs, and shapes that fall back to the exact path.

use reference::rng::Rng;
use rustmlx::{Array, Device, Dtype, Result};

fn rand(r: &mut Rng, shape: &[usize], dt: Dtype, scale: f32) -> Result<Array> {
    let n: usize = shape.iter().product();
    let v: Vec<f32> = (0..n).map(|_| r.uniform(-scale, scale)).collect();
    Array::from_slice(&v, shape, Device::Gpu)?.try_astype(dt)?.try_contiguous()
}

fn check(name: &str, x: &Array, w: &Array, tol: f32) -> Result<()> {
    let fast = x.try_fast_matmul(w)?.try_astype(Dtype::F32)?.to_vec()?;
    let exact = x.try_matmul(w)?.try_astype(Dtype::F32)?.to_vec()?;
    assert_eq!(fast.len(), exact.len(), "{name}");
    let max_d = fast.iter().zip(&exact).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(fast.iter().all(|v| v.is_finite()), "{name}: non-finite output");
    assert!(max_d <= tol, "{name}: max diff {max_d} > {tol}");
    Ok(())
}

#[test]
fn fast_decode_matvec_matches_exact_matvec() -> Result<()> {
    let mut r = Rng::new(31);
    for dt in [Dtype::F16, Dtype::BF16, Dtype::F32] {
        let tol = match dt {
            Dtype::F16 => 4e-3,
            Dtype::BF16 => 5e-2,
            _ => 1e-4,
        };
        // GLM-4.7-Flash absorbed shapes, batch = 20 heads
        check("w_uk", &rand(&mut r, &[1, 20, 1, 192], dt, 1.0)?, &rand(&mut r, &[1, 20, 192, 512], dt, 0.05)?, tol)?;
        check("w_uv", &rand(&mut r, &[1, 20, 1, 512], dt, 1.0)?, &rand(&mut r, &[1, 20, 512, 256], dt, 0.05)?, tol)?;
        // one batch entry, K not a multiple of the unroll, N = 4 (one vector), N not a multiple of 128
        check("k=37", &rand(&mut r, &[1, 37], dt, 1.0)?, &rand(&mut r, &[37, 52], dt, 0.1)?, tol)?;
        check("n=4", &rand(&mut r, &[3, 1, 100], dt, 1.0)?, &rand(&mut r, &[3, 100, 4], dt, 0.1)?, tol)?;
        check("n=300", &rand(&mut r, &[2, 1, 64], dt, 1.0)?, &rand(&mut r, &[2, 64, 300], dt, 0.1)?, tol)?;
        // activation row is a slice of a wider query (batch stride 256, row length 192), as in the model
        let q = rand(&mut r, &[1, 20, 1, 256], dt, 1.0)?;
        check("sliced q", &q.try_slice(3, 0, 192)?, &rand(&mut r, &[1, 20, 192, 512], dt, 0.05)?, tol)?;
        // a weight view with an odd offset takes the exact path (vector loads would be misaligned)
        let big = rand(&mut r, &[1, 20, 192 * 512 + 1], dt, 0.05)?;
        let w_odd = big.try_slice(2, 1, 1 + 192 * 512)?.try_reshape(&[1, 20, 192, 512])?;
        check("odd offset", &rand(&mut r, &[1, 20, 1, 192], dt, 1.0)?, &w_odd, tol)?;
        // K-contiguous weights (a checkpoint [N, K] Linear viewed transposed): the MoE router shapes use the
        // kc kernel; N over 640 or K not a multiple of 8 keep the exact matvec
        for &(n, k) in &[(64usize, 2048usize), (128, 2048), (5, 72), (1, 8), (700, 256), (64, 100)] {
            let w = rand(&mut r, &[n, k], dt, 0.05)?;
            check(&format!("router {n}x{k}"), &rand(&mut r, &[1, k], dt, 1.0)?, &w.try_transpose(&[1, 0])?, tol)?;
        }
        // batched K-contiguous weights [B, N, K] viewed transposed, and an activation row that is a slice
        // (batch stride 80, offset 8) of a wider tensor: the alignment gates on a_bs, a_off, b_bs, b_off, b_cs
        let wb = rand(&mut r, &[3, 24, 64], dt, 0.1)?;
        check("batched kc", &rand(&mut r, &[3, 1, 64], dt, 1.0)?, &wb.try_transpose(&[0, 2, 1])?, tol)?;
        let xw = rand(&mut r, &[3, 1, 80], dt, 1.0)?;
        check("batched kc sliced a", &xw.try_slice(2, 8, 72)?, &wb.try_transpose(&[0, 2, 1])?, tol)?;
        let xo = rand(&mut r, &[3, 1, 71], dt, 1.0)?; // odd offset 7: takes the exact path
        check("batched kc odd a", &xo.try_slice(2, 7, 71)?, &wb.try_transpose(&[0, 2, 1])?, tol)?;
        let wp = rand(&mut r, &[2, 24, 72], dt, 0.1)?; // padded rows (b_cs 72, k 64)
        check("kc padded rows", &rand(&mut r, &[2, 1, 64], dt, 1.0)?, &wp.try_slice(2, 0, 64)?.try_transpose(&[0, 2, 1])?, tol)?;
        // N not a multiple of 4 takes the exact path
        check("n=10", &rand(&mut r, &[2, 1, 64], dt, 1.0)?, &rand(&mut r, &[2, 64, 10], dt, 0.1)?, tol)?;
    }
    // f32 output of f16 operands
    let x = rand(&mut r, &[1, 20, 1, 192], Dtype::F16, 1.0)?;
    let w = rand(&mut r, &[1, 20, 192, 512], Dtype::F16, 0.05)?;
    let fast = x.try_fast_matmul_f32(&w)?.to_vec()?;
    let exact = x.try_matmul_f32(&w)?.to_vec()?;
    let max_d = fast.iter().zip(&exact).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(max_d <= 1e-4, "f16 -> f32: max diff {max_d}");
    Ok(())
}
