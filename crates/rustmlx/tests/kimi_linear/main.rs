//! Kimi-Linear (`kimi-linear`; docs/FP_CONTRACT_KIMI_LINEAR.md): a tiny random model against a
//! float64 PyTorch reference, the loader's fail-closed contract, GPU == CPU.
#![allow(clippy::unwrap_used, clippy::expect_used)]

mod contract;
mod ref_files;
mod refusals;
mod template;
mod tokenizer;

/// One test at a time: the plan cache is process-wide and bounded.
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());
fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

/// The committed tiny model (`scripts/gen_kimi_linear_fixture.py`, `KL_SMALL=1`).
fn fixture(name: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/kimi_linear_tiny").join(name)
}
