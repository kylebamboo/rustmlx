//! A stop request ends every quantise run in progress, not only the first to notice it: the
//! request is forgotten when the last overlapping run ends. Its own test binary: the request is
//! process-wide.
#![allow(clippy::unwrap_used, clippy::expect_used)]

#[path = "support/tmp_path.rs"]
mod tmp_path;
use tmp_path::TmpPath;

use rustmlx::gguf::{GgmlType, Gguf, TensorInfo, Value};
use rustmlx::gguf_quantize::{QuantSource, QuantType, QuantizeOptions, quantize};
use rustmlx::gguf_write::{GgufWriter, TensorSpec, request_interrupt};
use rustmlx::{Device, Error};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::mpsc::{Receiver, Sender};

/// Reads of tensor `at` run `hook` first.
struct Hooked<'a> {
    g: Gguf,
    at: usize,
    hook: Box<dyn Fn() + Send + Sync + 'a>,
}

impl QuantSource for Hooked<'_> {
    fn metadata(&self) -> &[(String, Value)] {
        self.g.metadata()
    }
    fn tensors(&self) -> &[TensorInfo] {
        self.g.tensors()
    }
    fn tensor_bytes(&self, i: usize) -> rustmlx::Result<Vec<u8>> {
        if i == self.at {
            (self.hook)();
        }
        self.g.tensor_bytes(i)
    }
    fn input_files(&self) -> Vec<PathBuf> {
        self.g.input_files()
    }
}

fn write_model(path: &Path) {
    let md = vec![
        ("general.architecture".to_string(), Value::String("qwen3".into())),
        ("qwen3.block_count".into(), Value::U32(3)),
        ("qwen3.context_length".into(), Value::U32(512)),
        ("qwen3.embedding_length".into(), Value::U32(256)),
        ("qwen3.attention.head_count".into(), Value::U32(4)),
        ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
    ];
    let specs: Vec<TensorSpec> = (0..4).map(|l| TensorSpec { name: format!("blk.{l}.ffn_up.weight"), ty: GgmlType::F32, dims: vec![256, 8] }).collect();
    let mut f = std::fs::File::create(path).unwrap();
    let mut w = GgufWriter::new(&mut f, &md, specs.clone()).unwrap();
    for _ in &specs {
        w.write_tensor(&vec![0u8; 256 * 8 * 4]).unwrap();
    }
    w.finish().unwrap();
}

#[test]
fn one_stop_request_ends_overlapping_runs() {
    let d = TmpPath::dir("rustmlx-interrupt", "concurrent");
    let src = d.join("src.gguf");
    write_model(&src);
    let opts = QuantizeOptions { threads: 1, ..Default::default() };
    let (started_tx, started_rx): (Sender<()>, Receiver<()>) = std::sync::mpsc::channel();
    let (go_tx, go_rx): (Sender<()>, Receiver<()>) = std::sync::mpsc::channel();
    let go_rx = Mutex::new(go_rx);
    std::thread::scope(|s| {
        // run B parks inside its second tensor read until run A has ended
        let b = s.spawn(|| {
            let b_src = Hooked {
                g: Gguf::open(&src, Device::Cpu).unwrap(),
                at: 1,
                hook: Box::new(|| {
                    started_tx.send(()).unwrap();
                    go_rx.lock().unwrap().recv().unwrap();
                }),
            };
            quantize(&b_src, &d.join("b.gguf"), QuantType::Q8_0, &opts)
        });
        started_rx.recv().unwrap();
        // run A asks for the stop from inside its own read and ends with it
        let a_src = Hooked { g: Gguf::open(&src, Device::Cpu).unwrap(), at: 1, hook: Box::new(request_interrupt) };
        assert_eq!(quantize(&a_src, &d.join("a.gguf"), QuantType::Q8_0, &opts).unwrap_err(), Error::Interrupted);
        go_tx.send(()).unwrap();
        assert_eq!(b.join().unwrap().unwrap_err(), Error::Interrupted, "run B went on after the stop request");
    });
    // the request is gone once both ended
    quantize(&Gguf::open(&src, Device::Cpu).unwrap(), &d.join("c.gguf"), QuantType::Q8_0, &opts).unwrap();
}
