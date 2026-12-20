//! Narrow-N / large-K prefill GEMMs (few 64x64 tiles, Qwen4's hyper-connection mixers) take the
//! split-K kernel plus its reduce (two dispatches); wide ones keep the single tiled dispatch.
//! Both match the T2 Exact reference. Own test binary whose tests share one lock: the dispatch counter is global.

use rustmlx::gguf::GgmlType;
use rustmlx::{Array, Device, GgufFormat, GgufWeight};
use std::sync::Mutex;

static COUNTER: Mutex<()> = Mutex::new(());

#[test]
fn t1_fused_gguf_narrow_prefill_gemm_splits_k() {
    let _guard = COUNTER.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let k = 4096usize;
    for (n, m, splits) in [(65usize, 100usize, true), (65, 129, true), (260, 512, true), (1024, 512, false)] {
        let w_f32: Vec<f32> = (0..n * k).map(|i| ((i as f32) * 0.0137).sin() * 0.8).collect();
        let raw = rustmlx::gguf_quantize::encode(GgmlType::Q8_0, &w_f32, k, 1, None).unwrap();
        let wg = GgufWeight::from_blocks(&raw, GgufFormat::Q8_0, &[n, k], Device::Gpu).unwrap();
        let x_vals: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.071 + 0.3).cos() * 0.5).collect();
        let x = Array::from_slice(&x_vals, &[1, m, k], Device::Gpu).unwrap();
        x.eval().unwrap();
        let y = x.try_fast_gguf_matmul(&wg).unwrap();
        let d0 = rustmlx::alloc::dispatches();
        y.eval().unwrap();
        let used = rustmlx::alloc::dispatches() - d0;
        assert_eq!(used, if splits { 2 } else { 1 }, "N={n} M={m}: dispatches");
        let exact = x.try_gguf_matmul(&wg).unwrap().to_vec().unwrap();
        let got = y.to_vec().unwrap();
        assert_eq!(got.len(), exact.len());
        for (i, (g, w)) in got.iter().zip(&exact).enumerate() {
            assert!((g - w).abs() <= 2e-2 + 5e-3 * w.abs(), "N={n} M={m} [{i}]: got {g} want {w}");
        }
    }
}

/// The same for dense prefill GEMMs: `[512, 2048] @ [2048, 1 | 256]` (shared-expert gate, router)
/// fill too few 64x64 tiles and run split-K plus its reduce; a wide one keeps one dispatch.
#[test]
fn t1_dense_narrow_prefill_gemm_splits_k() {
    let _guard = COUNTER.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let (m, k) = (512usize, 2048usize);
    for (n, splits) in [(1usize, true), (256, true), (1024, false)] {
        let wv: Vec<f32> = (0..k * n).map(|i| ((i as f32) * 0.0137).sin() * 0.05).collect();
        let w = Array::from_slice(&wv, &[k, n], Device::Gpu).unwrap();
        let xv: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.071 + 0.3).cos() * 0.5).collect();
        let x = Array::from_slice(&xv, &[m, k], Device::Gpu).unwrap();
        x.eval().unwrap();
        w.eval().unwrap();
        let y = x.try_fast_matmul(&w).unwrap();
        let d0 = rustmlx::alloc::dispatches();
        y.eval().unwrap();
        assert_eq!(rustmlx::alloc::dispatches() - d0, if splits { 2 } else { 1 }, "N={n}: dispatches");
        let exact = x.try_matmul(&w).unwrap().to_vec().unwrap();
        let got = y.to_vec().unwrap();
        for (i, (g, e)) in got.iter().zip(&exact).enumerate() {
            assert!((g - e).abs() <= 2e-2 + 5e-3 * e.abs(), "N={n} [{i}]: got {g} want {e}");
        }
    }
}
