//! Helpers shared by the integration tests that use local model files.

use std::path::PathBuf;

/// The directory holding local models: `$RUSTMLX_MODELS_DIR`, else `$HOME/models`; `None` when neither is set.
pub fn models_dir() -> Option<PathBuf> {
    std::env::var_os("RUSTMLX_MODELS_DIR")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join("models")))
}

/// A file below [`models_dir`], or `None` after printing `skipped: ...` when the directory is unknown or the
/// file is absent, so a green run that skipped its real-model checks says so in the test output.
pub fn local_model(rel: &str) -> Option<PathBuf> {
    let Some(root) = models_dir() else {
        eprintln!("skipped: {rel} (neither RUSTMLX_MODELS_DIR nor HOME is set)");
        return None;
    };
    let p = root.join(rel);
    if p.exists() {
        Some(p)
    } else {
        eprintln!("skipped: {} not found (set RUSTMLX_MODELS_DIR to the models directory)", p.display());
        None
    }
}
