//! What the quantiser reads: [`QuantSource`], implemented by an opened GGUF file ([`Gguf`]) and by
//! a Hugging Face safetensors directory converted on the fly ([`HfSource`]).
//!
//! An [`HfSource`] presents exactly what [`crate::hf_to_gguf::convert_hf_dir`] would write (the
//! same metadata, tensor directory and tensor bytes), one tensor at a time from the memory-mapped
//! shards, so quantising it gives the same bytes as converting to a GGUF file and quantising that,
//! without the intermediate file.

use crate::gguf::{DEFAULT_ALIGNMENT, Gguf, TensorInfo, Value};
use crate::gguf_write::TensorSpec;
use crate::hf_to_gguf::{Conversion, ConvertOptions, input_files};
use crate::Result;
use std::path::{Path, PathBuf};

/// A model to quantise: metadata, a tensor directory, and each tensor's bytes on demand.
pub trait QuantSource {
    /// Key/value metadata in file order.
    fn metadata(&self) -> &[(String, Value)];

    /// Metadata value of `key`.
    fn get(&self, key: &str) -> Option<&Value> {
        self.metadata().iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    /// The tensors in file order (the quantiser writes them in [`super::reference_order`]).
    fn tensors(&self) -> &[TensorInfo];

    /// The bytes of `tensors()[i]` in its type, as a GGUF file stores them. The quantiser reads
    /// each tensor once; a file-backed source may drop its resident pages afterwards.
    fn tensor_bytes(&self, i: usize) -> Result<Vec<u8>>;

    /// The files the source reads from: the output must not be one of them.
    fn input_files(&self) -> Vec<PathBuf>;
}

impl QuantSource for Gguf {
    fn metadata(&self) -> &[(String, Value)] {
        &self.header().metadata
    }

    fn get(&self, key: &str) -> Option<&Value> {
        Gguf::get(self, key)
    }

    fn tensors(&self) -> &[TensorInfo] {
        Gguf::tensors(self)
    }

    fn tensor_bytes(&self, i: usize) -> Result<Vec<u8>> {
        let t = Gguf::tensors(self).get(i).ok_or_else(|| crate::Error::InvalidArgument(format!("no tensor {i}")))?;
        let raw = self.raw_bytes(&t.name)?;
        // read once: drop the resident file pages so the resident set does not grow with the model
        self.release_tensor_bytes(&t.name, t.offset, t.offset + t.nbytes)?;
        Ok(raw)
    }

    fn input_files(&self) -> Vec<PathBuf> {
        self.shard_paths().map(Path::to_path_buf).collect()
    }
}

/// A Hugging Face safetensors directory as the GGUF [`crate::hf_to_gguf::convert_hf_dir`] would
/// write with the same [`ConvertOptions`], converted one tensor at a time when read.
pub struct HfSource {
    conversion: Conversion,
    tensors: Vec<TensorInfo>,
    inputs: Vec<PathBuf>,
}

impl HfSource {
    /// Plan the conversion of `dir` (config, tokenizer and tensor directory; no tensor data is
    /// read yet). Refuses what the converter refuses.
    pub fn open(dir: &Path, opts: &ConvertOptions) -> Result<HfSource> {
        let conversion = Conversion::plan(dir, opts)?;
        let mut offset = 0;
        let mut tensors = Vec::with_capacity(conversion.tensors.len());
        for t in &conversion.tensors {
            let nbytes = TensorSpec { name: t.name.clone(), ty: t.ty, dims: t.dims.clone() }.nbytes()?;
            tensors.push(TensorInfo { name: t.name.clone(), ty: t.ty, dims: t.dims.clone(), offset, nbytes });
            offset += nbytes.next_multiple_of(DEFAULT_ALIGNMENT);
        }
        Ok(HfSource { conversion, tensors, inputs: input_files(dir)? })
    }
}

impl QuantSource for HfSource {
    fn metadata(&self) -> &[(String, Value)] {
        &self.conversion.metadata
    }

    fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }

    fn tensor_bytes(&self, i: usize) -> Result<Vec<u8>> {
        self.conversion.tensor_bytes(i)
    }

    fn input_files(&self) -> Vec<PathBuf> {
        self.inputs.clone()
    }
}
