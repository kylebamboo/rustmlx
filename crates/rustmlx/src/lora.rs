//! LoRA / QLoRA fine-tuning: low-rank adapters on the frozen linear layers of a
//! [`LlamaModel`] (dense, MLX-quantised or GGUF base weights), trained with AdamW, saved and
//! loaded in Hugging Face PEFT's layout.
//!
//! The adapted layer, its initialisation, scale and the training loss are pinned in
//! docs/FP_CONTRACT.md "LoRA": everything is a graph of bit-exact ops, so the loss curve and
//! every adapter weight are identical on the GPU and the CPU and on every run. A freshly
//! initialised adapter (B = 0) leaves every logit unchanged, bit for bit.
//!
//! Training takes one sequence ([`LoraTrainer::step`]), a right-padded [`Batch`]
//! ([`LoraTrainer::step_batch`]) or several accumulated micro-batches
//! ([`LoraTrainer::step_accum`]) per update. The GPU is needed for real models; the CPU stream
//! is the bit-exact reference for tests on small ones.
//!
//! ```no_run
//! use rustmlx::lora::{completion_mask, LoraAdapter, LoraConfig, LoraTrainer};
//! # fn f(mut model: rustmlx::nn::LlamaModel, tokens: Vec<u32>, prompt_len: usize) -> rustmlx::Result<()> {
//! model.adapter = Some(LoraAdapter::new(&model, LoraConfig::default())?);
//! let mut trainer = LoraTrainer::new(&model, 1e-4, 0.0)?;
//! let mask = completion_mask(prompt_len, tokens.len());
//! for _ in 0..100 {
//!     let stats = trainer.step(&mut model, &tokens, &mask)?; // loss, grad_norm
//! }
//! if let Some(a) = &model.adapter {
//!     a.save("my-adapter")?;
//! }
//! # Ok(()) }
//! ```


/// PEFT's weights file name inside an adapter directory.
pub const WEIGHTS_FILE: &str = "adapter_model.safetensors";
/// PEFT's config file name inside an adapter directory.
pub const CONFIG_FILE: &str = "adapter_config.json";
/// Prefix of every tensor name: `PeftModel.base_model` (a `LoraModel`) `.model` (the
/// Hugging Face model), as PEFT's `get_peft_model_state_dict` writes it.
pub(crate) const PEFT_PREFIX: &str = "base_model.model.";

mod active;
mod adapter;
mod config;
mod dora;
mod ffn;
mod gguf;
mod ia3;
mod io;
mod merge;
mod saved;
mod train;
pub use active::{ActiveAdapter, AdapterOverrideGuard, clear_adapter_override, override_adapter};
pub use adapter::*;
pub use config::*;
pub use dora::{DORA_NORM_CHUNK_ROWS, DORA_NORM_CHUNK_ROWS_FORCE};
pub(crate) use ffn::{feed_forward, linear_adapted};
pub use ia3::{Ia3Config, check_ia3_cli_flags};
pub(crate) use ia3::{scale_input, scale_input_gathered};
pub use merge::*;
pub use saved::{SavedKind, base_arrays};
pub use train::*;
