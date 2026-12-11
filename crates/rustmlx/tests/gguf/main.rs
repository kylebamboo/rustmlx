#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! GGUF: the header parser (every value type, malformed files: truncation at every byte,
//! random corruption, absurd counts), tensors as arrays and raw blocks, and Llama/Qwen2/Qwen3
//! checkpoints written as GGUF == the same weights as safetensors (logits bit for bit, GPU
//! and CPU).

#[path = "../support/gguf_writer.rs"]
mod gguf_writer;

use gguf_writer::{Md, T, build, put_str, strs, tmp};
use reference::dtype::Dtype;
use reference::rng::Rng;
use rustmlx::gguf::{self, ArrayValue, Gguf, GgmlType, Value};
use rustmlx::nn::LlamaModel;
use rustmlx::{Array, Device, Error, safetensors};
use std::path::{Path, PathBuf};

mod header;
mod models;
mod quantised;
