//! Workspace policy checks that the compiler and clippy cannot express.
//! The checks live in `tests/policy.rs` (file sizes: `tests/size_caps.rs`); run them with `cargo test -p policy`.
//! `gpu_cache` prunes the macOS GPU shader archive folder; `make lint` runs it through `src/bin/gpu_cache.rs`.
pub mod gpu_cache;
