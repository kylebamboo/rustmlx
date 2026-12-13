//! Print a model's logits for a token sequence as JSON, in the format of
//! `scripts/peft_reference.py logits`, so rustmlx can be compared with the PyTorch/PEFT
//! reference (`peft_reference.py compare`).
//!
//! cargo run --release -p rustmlx --example peft_logits -- [--cpu] <model-dir> <tok,tok,...> [out.json]
//!
//! Output: {"tokens": [...], "shape": [T, V], "logits": [[...], ...]}, each value printed as
//! the shortest decimal of its exact f64 widening (so it parses back to the same f32).

use rustmlx::nn::LlamaModel;
use rustmlx::{Device, Error, Result};
use std::fmt::Write as _;

fn main() -> Result<()> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let device = match args.iter().position(|a| a == "--cpu") {
        Some(i) => {
            args.remove(i);
            Device::Cpu
        }
        None => Device::Gpu,
    };
    let (dir, toks, out) = match args.as_slice() {
        [d, t] => (d, t, None),
        [d, t, o] => (d, t, Some(o)),
        _ => {
            eprintln!("usage: peft_logits [--cpu] <model-dir> <tok,tok,...> [out.json]");
            std::process::exit(2)
        }
    };
    let tokens = toks
        .split(',')
        .filter(|s| !s.trim().is_empty())
        .map(|s| s.trim().parse::<u32>().map_err(|e| Error::InvalidArgument(format!("token {s:?}: {e}"))))
        .collect::<Result<Vec<u32>>>()?;
    let model = LlamaModel::load(dir, device)?;
    // the activation dtype's K/V store (f32 for an f32 model, as PyTorch keeps K/V), not the
    // bf16 default of f32 models (docs/FP_CONTRACT_KV_DTYPE.md): the documented interop numbers
    let cfg = rustmlx::kvcache::KvCacheConfig { store_dtype: Some(model.activation_dtype()), ..Default::default() };
    let logits = model.forward(&tokens, &mut model.new_cache_with(cfg)?, false)?;
    let (t, v) = (tokens.len(), model.config.vocab_size);
    let vals = logits.to_vec()?;
    let mut s = String::from("{\"tokens\": [");
    for (i, tok) in tokens.iter().enumerate() {
        let _ = write!(s, "{}{tok}", if i > 0 { ", " } else { "" });
    }
    let _ = write!(s, "], \"shape\": [{t}, {v}], \"logits\": [");
    for (r, row) in vals.chunks(v).enumerate() {
        s.push_str(if r > 0 { ", [" } else { "[" });
        for (i, x) in row.iter().enumerate() {
            let _ = write!(s, "{}{:?}", if i > 0 { ", " } else { "" }, f64::from(*x));
        }
        s.push(']');
    }
    s.push_str("]}\n");
    match out {
        Some(p) => std::fs::write(p, s).map_err(|e| Error::Io(format!("{p}: {e}")))?,
        None => print!("{s}"),
    }
    Ok(())
}
