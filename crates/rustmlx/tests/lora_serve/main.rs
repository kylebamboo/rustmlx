#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Runtime multi-adapter LoRA (llama.cpp `--lora` parity): per-call adapter overrides and
//! adapter-set combination, GGUF LoRA adapters and control vectors, and the server's per-request
//! `lora` selection, `/lora-adapters` and adapter-keyed prefix caches on a tiny synthetic model.

mod batch;
#[path = "../support/tmp_path.rs"]
mod tmp_path;

mod common;
mod runtime;
mod server;
