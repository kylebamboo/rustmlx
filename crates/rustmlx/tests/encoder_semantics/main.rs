//! Encoder semantics against the published model definitions (not only `GPU == CPU`):
//! host `f64` references for Jina-BERT v2 and NeoBERT, the EmbeddingGemma window,
//! the `nomic_bert` activation gate, and the opt-in flash attentions' mask contract.

// index loops mirror the reference formulas
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::needless_range_loop)]

#[path = "../support/tmp_path.rs"]
mod tmp_path;

mod attention;
mod bert_family;
mod gemma;
mod gguf;
mod host;
