//! Image tokens in Gemma 4 (docs/VISION.md §5.3) on the synthetic model (SWA window 3):
//! - a 1-token image whose row is a text row times `sqrt(d)` equals that text token (image rows
//!   are not scaled again; positions stay 1-D);
//! - the image block is decoded non-causally: its first row depends on its last, text before it
//!   does not, GPU == CPU 0 ULP, and a chunked prefill whose chunk size would split the image
//!   equals the one-shot prefill (the chunker keeps images whole).

use super::{SynthGemma4Opts, write_synth_gemma4_gguf};
use crate::tmp_path::TmpPath;
use rustmlx::gguf::Gguf;
use rustmlx::kvcache::KvCacheConfig;
use rustmlx::nn::LlamaModel;
use rustmlx::vision::media::MediaStore;
use rustmlx::vision::ImageEmbedding;
use rustmlx::{Array, Device, Dtype};
use std::sync::Arc;

const D: usize = 32;

fn model(path: &std::path::Path, dev: Device) -> LlamaModel {
    let mut m = Gguf::open(path, dev).unwrap().load_model().unwrap();
    m.media = Some(Arc::new(MediaStore::new(5, 1 << 24)));
    m
}

fn image(m: &LlamaModel, key: u8, rows: &[f32], n: usize) -> Vec<u32> {
    let embeds = Array::from_slice(rows, &[n, D], m.device).unwrap();
    let e = m.media.as_ref().unwrap().get_or_encode([key; 32], || Ok(ImageEmbedding { embeds, nx: n, ny: 1 })).unwrap();
    e.token_ids()
}

fn logits(m: &LlamaModel, toks: &[u32], chunk: Option<usize>) -> Vec<f32> {
    let mut c = m.new_cache_with(KvCacheConfig { prefill_chunk: chunk, ..Default::default() }).unwrap();
    m.forward(toks, &mut c, false).unwrap().to_vec().unwrap()
}

fn path(name: &str) -> TmpPath {
    let p = TmpPath::new("rustmlx_gemma4_vision", name);
    write_synth_gemma4_gguf(&p, &SynthGemma4Opts::default());
    p
}

#[test]
fn one_token_image_of_a_scaled_text_row_equals_the_text_token() {
    let p = path("one.gguf");
    let m = model(&p, Device::Gpu);
    let sqrt_d = (D as f32).sqrt();
    let row: Vec<f32> = m.embed.forward(&[17], Device::Gpu).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap().iter().map(|x| x * sqrt_d).collect();
    let img = image(&m, 1, &row, 1);
    let a = logits(&m, &[[9u32, 11].as_slice(), &img, &[13, 15]].concat(), None);
    let b = logits(&m, &[9, 11, 17, 13, 15], None);
    assert_eq!(a.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), b.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
}

#[test]
fn image_block_is_non_causal_gpu_equals_cpu_and_chunking_keeps_it_whole() {
    let p = path("nc.gguf");
    let rows = super::synth_vals(4 * D, 77, 2.0);
    let mut rows2 = rows.clone();
    for x in &mut rows2[3 * D..] {
        *x = -*x;
    }
    let v = 64; // vocab
    let mut per_dev = Vec::new();
    for dev in [Device::Gpu, Device::Cpu] {
        let m = model(&p, dev);
        let a_ids = image(&m, 2, &rows, 4);
        let b_ids = image(&m, 3, &rows2, 4);
        let pre = [9u32, 11, 13];
        let a = logits(&m, &[pre.as_slice(), &a_ids, &[15, 19]].concat(), None);
        let b = logits(&m, &[pre.as_slice(), &b_ids, &[15, 19]].concat(), None);
        // rows 0..3 are text before the image: untouched by the image's last row
        assert_eq!(a[..3 * v], b[..3 * v], "{dev:?}: text before the image changed");
        // row 3 is the image's first token: it sees the image's last token (non-causal)
        assert_ne!(a[3 * v..4 * v], b[3 * v..4 * v], "{dev:?}: the image block is causal");
        // chunks of 5 would cut the image (rows 3..7): the chunker moves the boundary
        let chunked = logits(&m, &[pre.as_slice(), &a_ids, &[15, 19]].concat(), Some(5));
        assert_eq!(
            a.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            chunked.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            "{dev:?}: chunked != one shot"
        );
        per_dev.push(a.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
    }
    assert_eq!(per_dev[0], per_dev[1], "GPU != CPU");
}
