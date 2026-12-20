#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! GGUF mixture-of-experts and Qwen3.5 hybrid GGUF files: the gathered GGUF matmul (GPU == CPU
//! == per-row `gguf_matmul`), synthetic `qwen3moe` / `qwen2moe` / `qwen35` files written with
//! `rustmlx::gguf_write` (GPU == CPU == the same weights loaded from safetensors-style names,
//! bit for bit), loader errors, and mutation checks of the mapping (docs/moe.md,
//! docs/LINEAR_ATTENTION.md).

#[path = "../support/tmp_path.rs"]
mod tmp_path;
use tmp_path::TmpPath;

use reference::dtype::Dtype;
use reference::rng::Rng;
use rustmlx::nn::LlamaModel;
use rustmlx::{Array, Device, GgufFormat, GgufWeight};
use std::path::PathBuf;

mod errors;
mod hybrid_models;
mod moe_models;
mod ops;
mod real;
mod synth;

/// A random finite, moderate f16 (|x| in about [2^-14, 2^2]).
fn rand_half(r: &mut Rng) -> u16 {
    let e = 1 + r.next_u32() % 17;
    ((r.next_u32() & 1) << 15) as u16 | (e << 10) as u16 | (r.next_u32() & 0x3ff) as u16
}

/// Byte offsets of a block's f16 fields (d, dmin / m).
fn f16_fields(fmt: GgufFormat) -> &'static [usize] {
    match fmt {
        GgufFormat::Q4K | GgufFormat::Q5K | GgufFormat::Q4_1 | GgufFormat::Q5_1 => &[0, 2],
        GgufFormat::Q2K => &[80, 82],
        GgufFormat::Q3K => &[108],
        GgufFormat::Q6K => &[208],
        GgufFormat::MXFP4 | GgufFormat::NVFP4 | GgufFormat::IQ1M => &[],
        GgufFormat::PTQ1_0 => &[26],
        GgufFormat::TQ1_0 => &[52],
        GgufFormat::TQ2_0 => &[64],
        _ => &[0],
    }
}

/// `n` random blocks of `fmt` with finite f16 scales.
pub(crate) fn blocks(fmt: GgufFormat, r: &mut Rng, n: usize) -> Vec<u8> {
    let mut raw = vec![];
    for _ in 0..n {
        let mut b: Vec<u8> = (0..fmt.block_bytes()).map(|_| r.next_u32() as u8).collect();
        for &o in f16_fields(fmt) {
            b[o..o + 2].copy_from_slice(&rand_half(r).to_le_bytes());
        }
        if fmt == GgufFormat::MXFP4 {
            b[0] = 112 + (r.next_u32() % 16) as u8; // E8M0 scale 2^-16 .. 2^-1
        }
        if fmt == GgufFormat::NVFP4 {
            (0..4).for_each(|i| b[i] = 0x34 + (r.next_u32() % 12) as u8); // UE4M3 scales 2^-3 .. 2^0
        }
        if fmt == GgufFormat::IQ1M {
            // IQ1_M's f16 d lives in the top nibbles of its four scale u16s (bytes 49, 51, 53, 55)
            let d = rand_half(r);
            for i in 0..4 {
                b[49 + 2 * i] = (b[49 + 2 * i] & 0x0f) | ((((d >> (4 * i)) & 0xf) as u8) << 4);
            }
        }
        raw.extend(b);
    }
    raw
}
