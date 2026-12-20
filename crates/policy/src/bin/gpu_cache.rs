//! `make lint` step: keep the macOS GPU shader archive cache bounded (see `policy::gpu_cache`).
//! An explicit binary, not a test, so plain `cargo test` never deletes anything.

use policy::gpu_cache::{config_for, locate, prune};
use std::process::ExitCode;

fn main() -> ExitCode {
    let Some(dir) = locate() else { return ExitCode::SUCCESS };
    let r = prune(&config_for(dir));
    if r.removed > 0 || !r.errors.is_empty() {
        println!(
            "gpu_cache: pruned {} folders, freed {:.1} GB (cache was {:.1} GB, now {:.1} GB, {:.1} GB of it never deleted)",
            r.removed,
            r.freed as f64 / 1e9,
            r.before as f64 / 1e9,
            r.after as f64 / 1e9,
            r.other as f64 / 1e9
        );
    }
    for e in &r.errors {
        eprintln!("gpu_cache: could not remove {e}");
    }
    match r.failure {
        Some(msg) => {
            eprintln!("gpu_cache: {msg}");
            ExitCode::FAILURE
        }
        None => ExitCode::SUCCESS,
    }
}
