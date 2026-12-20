use crate::json::{self, Json};
use crate::safetensors::SafeTensors;
use crate::{Array, Device, Error, GgufWeight, Result};
use std::collections::HashMap;
use std::path::Path;

/// All tensors of a model directory (one or more safetensors files).
pub struct Weights {
    files: Vec<SafeTensors>,
    index: HashMap<String, usize>,
    arrays: HashMap<String, Array>,
    /// GGUF block-quantised weights (Q8_0, Q4_K, Q6_K) by name.
    gguf: HashMap<String, GgufWeight>,
}

impl Weights {
    /// Which files: those named by `model.safetensors.index.json` (its `weight_map`) if it
    /// exists and every file it names exists (published indexes can be stale); else
    /// `model.safetensors`; else every `model*.safetensors` (as mlx-lm). Other files
    /// (adapters, consolidated copies) are never mixed in.
    pub fn open_dir(dir: &Path, device: Device) -> Result<Weights> {
        let index_path = dir.join("model.safetensors.index.json");
        let mut from_index = None;
        if index_path.exists() {
            let text = std::fs::read(&index_path).map_err(|e| Error::Io(format!("{}: {e}", index_path.display())))?;
            let j = json::parse_bytes(&text)?;
            let map = j.get("weight_map").and_then(Json::as_object).ok_or_else(|| Error::Format("index without weight_map".into()))?;
            let mut names: Vec<&str> = map.iter().map(|(_, f)| f.as_str().ok_or_else(|| Error::Format("weight_map value".into()))).collect::<Result<_>>()?;
            names.sort_unstable();
            names.dedup();
            if let Some(bad) = names.iter().find(|n| n.contains('/') || n.contains('\\') || n.starts_with('.')) {
                return Err(Error::Format(format!("weight_map file name {bad:?}")));
            }
            let paths: Vec<_> = names.into_iter().map(|n| dir.join(n)).collect();
            if paths.iter().all(|p| p.exists()) {
                from_index = Some(paths);
            }
        }
        let mut paths = match from_index {
            Some(p) => p,
            None if dir.join("model.safetensors").exists() => vec![dir.join("model.safetensors")],
            None => std::fs::read_dir(dir)
                .map_err(|e| Error::Io(format!("{}: {e}", dir.display())))?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| {
                    let n = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
                    n.starts_with("model") && n.ends_with(".safetensors")
                })
                .collect(),
        };
        paths.sort();
        if paths.is_empty() {
            return Err(Error::InvalidArgument(format!("no .safetensors files in {}", dir.display())));
        }
        let mut files = vec![];
        let mut index = HashMap::new();
        for p in paths {
            let st = SafeTensors::open(&p, device)?;
            for name in st.names() {
                if index.insert(name.to_string(), files.len()).is_some() {
                    return Err(Error::Format(format!("tensor {name:?} appears in more than one file")));
                }
            }
            files.push(st);
        }
        Ok(Weights { files, index, arrays: HashMap::new(), gguf: HashMap::new() })
    }

    /// Weights given as arrays by name (e.g. a GGUF file's tensors under Hugging Face names).
    pub fn from_arrays(arrays: HashMap<String, Array>) -> Weights {
        Weights { files: vec![], index: HashMap::new(), arrays, gguf: HashMap::new() }
    }

    /// Arrays plus GGUF block-quantised weights, by name.
    pub fn from_parts(arrays: HashMap<String, Array>, gguf: HashMap<String, GgufWeight>) -> Weights {
        Weights { files: vec![], index: HashMap::new(), arrays, gguf }
    }

    /// A GGUF block-quantised weight by name, if `name` is one.
    pub fn gguf(&self, name: &str) -> Option<&GgufWeight> {
        self.gguf.get(name)
    }

    /// Drop the in-memory arrays and GGUF weights whose names start with `prefix` (file-backed
    /// safetensors entries stay: they are views of a mapping shared by the whole file).
    pub(crate) fn release_prefix(&mut self, prefix: &str) {
        self.arrays.retain(|k, _| !k.starts_with(prefix));
        self.gguf.retain(|k, _| !k.starts_with(prefix));
    }

    pub fn contains(&self, name: &str) -> bool {
        self.index.contains_key(name) || self.arrays.contains_key(name) || self.gguf.contains_key(name)
    }

    pub fn get(&self, name: &str) -> Result<Array> {
        if let Some(a) = self.arrays.get(name) {
            return Ok(a.clone());
        }
        let &f = self.index.get(name).ok_or_else(|| Error::Format(format!("missing tensor {name:?}")))?;
        self.files[f].get(name)
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.index.keys().chain(self.arrays.keys()).chain(self.gguf.keys()).map(String::as_str)
    }

    /// Header metadata for a file-backed safetensors entry (`None` for in-memory or GGUF weights).
    pub(crate) fn file_entry(&self, name: &str) -> Option<&crate::safetensors::TensorInfo> {
        let &f = self.index.get(name)?;
        self.files[f].info(name)
    }

    /// Raw little-endian bytes of a file-backed safetensors entry (any safetensors dtype or rank).
    pub(crate) fn raw_file_bytes(&self, name: &str) -> Result<Vec<u8>> {
        let &f = self.index.get(name).ok_or_else(|| Error::Format(format!("missing safetensors entry {name:?}")))?;
        self.files[f].raw_bytes(name)
    }
}
