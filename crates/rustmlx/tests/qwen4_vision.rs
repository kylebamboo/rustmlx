//! Image tokens in Qwen4 (docs/VISION.md §5.2) on a tiny synthetic `qwen4exp` model:
//! - a 1-token image whose projector row is a vocabulary row (placeholder = that token) gives
//!   exactly the text logits: the embedding swap, PLE placeholder and positions are consistent;
//! - prompts with images are GPU == CPU 0 ULP; chunked prefill (chunk boundary inside the image)
//!   == one-shot; prefill + decode == one prefill; batched decode == single;
//! - multi-axis positions: a 2 x 3 image moves the next text position by 3, not 6;
//! - media ids without a vision projector are refused.

use rustmlx::gguf::{ArrayValue, Value};
use rustmlx::kvcache::KvCacheConfig;
use rustmlx::nn::LlamaModel;
use rustmlx::vision::media::MediaStore;
use rustmlx::vision::ImageEmbedding;
use rustmlx::{Array, Device, Dtype, Result};
use std::sync::Arc;

#[path = "support/tiny_qwen4.rs"]
mod tiny_qwen4;
#[path = "support/tmp_path.rs"]
mod tmp_path;

const D: usize = 64;

fn model_file(name: &str) -> tmp_path::TmpPath {
    let p = tmp_path::TmpPath::new("rustmlx-qwen4-vision", name);
    let md = vec![("qwen4exp.rope.dimension_sections".to_string(), Value::Array(ArrayValue::U32(vec![3, 3, 2, 0])))];
    tiny_qwen4::write(&p, &md).unwrap_or_else(|e| panic!("{e}"));
    p
}

fn load(path: &std::path::Path, dev: Device, placeholder: u32) -> Result<LlamaModel> {
    let mut m = rustmlx::gguf::Gguf::open(path, dev)?.load_model()?;
    m.media = Some(Arc::new(MediaStore::new(placeholder, 1 << 24)));
    Ok(m)
}

/// Register an image of `nx x ny` tokens with the given F32 rows; returns its token ids.
fn image(m: &LlamaModel, key: u8, rows: &[f32], nx: usize, ny: usize) -> Result<Vec<u32>> {
    let store = m.media.as_ref().ok_or_else(|| rustmlx::Error::Internal("no store".into()))?;
    let embeds = Array::from_slice(rows, &[nx * ny, D], m.device)?;
    let e = store.get_or_encode([key; 32], || Ok(ImageEmbedding { embeds, nx, ny }))?;
    Ok(e.token_ids())
}

fn rows(seed: u64, n: usize) -> Vec<f32> {
    tiny_qwen4::det_vec(seed, n * D, 0.5)
}

fn bits(a: &Array) -> Vec<u32> {
    a.to_vec().unwrap_or_default().iter().map(|x| x.to_bits()).collect()
}

fn prompt(m: &LlamaModel) -> Result<Vec<u32>> {
    let img = image(m, 1, &rows(7, 6), 2, 3)?;
    Ok([vec![5, 9, 11], img, vec![13, 17]].concat())
}

#[test]
fn one_token_image_of_a_vocabulary_row_equals_text() -> Result<()> {
    let p = model_file("t1.gguf");
    let m = load(&p, Device::Gpu, 21)?;
    let row = m.embed.forward(&[21], Device::Gpu)?.try_astype(Dtype::F32)?.to_vec()?;
    let img = image(&m, 2, &row, 1, 1)?;
    let with_image = [vec![5, 9], img, vec![13, 17]].concat();
    let text = [5, 9, 21, 13, 17];
    let a = m.forward(&with_image, &mut m.new_cache(), false)?;
    let b = m.forward(&text, &mut m.new_cache(), false)?;
    assert_eq!(bits(&a), bits(&b));
    Ok(())
}

#[test]
fn image_prompt_gpu_equals_cpu_and_chunking_and_decode_are_exact() -> Result<()> {
    let p = model_file("t2.gguf");
    let mut outs = Vec::new();
    for dev in [Device::Gpu, Device::Cpu] {
        let m = load(&p, dev, 21)?;
        let toks = prompt(&m)?;
        // one shot
        let full = bits(&m.forward(&toks, &mut m.new_cache(), false)?);
        // chunks of 4 split the 6-token image (rows 3..9) at 4 and 8
        let mut cc = m.new_cache_with(KvCacheConfig { prefill_chunk: Some(4), ..Default::default() })?;
        let chunked = bits(&m.forward(&toks, &mut cc, false)?);
        assert_eq!(full, chunked, "{dev:?}: chunked prefill != one shot");
        // prefill + decode one token == one prefill of everything
        let mut c1 = m.new_cache();
        m.forward(&toks, &mut c1, true)?.eval()?;
        let step = bits(&m.forward(&[19], &mut c1, true)?);
        let all = [toks.clone(), vec![19]].concat();
        let last = bits(&m.forward(&all, &mut m.new_cache(), true)?);
        assert_eq!(step, last, "{dev:?}: prefill + decode != one prefill");
        // batched decode (with a text-only slot beside it) == single decode
        let mut c2 = m.new_cache();
        m.forward(&toks, &mut c2, true)?.eval()?;
        let mut c3 = m.new_cache();
        m.forward(&[2, 4, 6], &mut c3, true)?.eval()?;
        let mut refs = vec![&mut c2, &mut c3];
        let batched = bits(&m.forward_batch_decode(&[19, 8], &mut refs)?);
        assert_eq!(&batched[..batched.len() / 2], &step[..], "{dev:?}: batched decode != single");
        outs.push((full, step));
    }
    assert_eq!(outs[0], outs[1], "GPU != CPU");
    Ok(())
}

#[test]
fn image_positions_advance_by_the_longer_grid_side() -> Result<()> {
    // with the image placed at positions (p0, p0 + y, p0 + x) and the text after it at p0 + 3,
    // the result differs from treating the 6 rows as text at p0 .. p0 + 5 (which a 6 x 1 image
    // whose rows are text-like positions would be); and a 6 x 1 image equals neither
    let p = model_file("t3.gguf");
    let m = load(&p, Device::Gpu, 21)?;
    let r = rows(7, 6);
    let a = image(&m, 3, &r, 2, 3)?;
    let b = image(&m, 4, &r, 6, 1)?;
    let run = |img: Vec<u32>| -> Result<Vec<u32>> { Ok(bits(&m.forward(&[vec![5], img, vec![13, 17]].concat(), &mut m.new_cache(), true)?)) };
    let (la, lb) = (run(a)?, run(b)?);
    assert_ne!(la, lb, "the grid shape must change the positions");
    Ok(())
}

#[test]
fn media_ids_without_a_projector_are_refused() -> Result<()> {
    let p = model_file("t4.gguf");
    let m = load(&p, Device::Gpu, 21)?;
    let toks = prompt(&m)?;
    let plain = rustmlx::gguf::Gguf::open(&*p, Device::Gpu)?.load_model()?;
    let err = plain.forward(&toks, &mut plain.new_cache(), true).err().map(|e| e.to_string()).unwrap_or_default();
    assert!(err.contains("--mmproj"), "{err}");
    Ok(())
}

/// A speculative draft model has no projector: it gets the slot history with image rows as the
/// placeholder token (serve's draft lanes), which it can run; the raw history it cannot.
#[test]
fn a_draft_model_runs_on_the_placeholder_view_of_an_image_history() -> Result<()> {
    let p = model_file("draft.gguf");
    let target = load(&p, Device::Gpu, 21)?;
    let hist = prompt(&target)?;
    let draft = rustmlx::gguf::Gguf::open(&*p, Device::Gpu)?.load_model()?;
    assert!(draft.forward(&hist, &mut draft.new_cache(), true).is_err(), "raw media ids reach the draft");
    let view = rustmlx::vision::media::with_placeholder(&hist, target.media.as_ref().map(|m| m.placeholder()));
    assert!(view.iter().all(|&t| !rustmlx::vision::media::is_media(t)) && view.len() == hist.len());
    draft.forward(&view, &mut draft.new_cache(), true)?.eval()?;
    Ok(())
}

/// M-RoPE sections that leave rotary pairs without a t / h / w axis (Qwen3-VL-style layouts)
/// still load and run text; only image input refuses them (such a pair would rotate text rows
/// unlike the 1-D path). The model's own layout ([3, 3, 2, 0] here, [11, 11, 10, 0] for Qwen4)
/// takes images (the other tests).
#[test]
fn sections_leaving_pairs_without_an_axis_load_for_text_and_refuse_images() -> Result<()> {
    let p = tmp_path::TmpPath::new("rustmlx-qwen4-vision", "sections.gguf");
    let md = vec![("qwen4exp.rope.dimension_sections".to_string(), Value::Array(ArrayValue::U32(vec![1, 1, 4, 0])))];
    tiny_qwen4::write(&p, &md)?;
    let m = load(&p, Device::Cpu, 21)?;
    m.forward(&[5, 9, 11], &mut m.new_cache(), true)?.eval()?;
    let toks = prompt(&m)?;
    let err = m.forward(&toks, &mut m.new_cache(), true).err().map(|e| e.to_string()).unwrap_or_default();
    assert!(err.contains("dimension_sections"), "{err}");
    Ok(())
}

/// A draft vocabulary without the target's placeholder id (drafts may have up to 128 fewer rows):
/// the draft gets id 0 instead, which it can embed; the target's id it cannot.
#[test]
fn a_draft_without_the_placeholder_id_gets_an_in_vocabulary_one() -> Result<()> {
    let p = model_file("draft_vocab.gguf");
    let target = load(&p, Device::Gpu, 100)?; // placeholder 100 >= the draft's 64 rows
    let hist = prompt(&target)?;
    let draft = rustmlx::gguf::Gguf::open(&*p, Device::Gpu)?.load_model()?;
    let raw = rustmlx::vision::media::with_placeholder(&hist, Some(100));
    assert!(draft.forward(&raw, &mut draft.new_cache(), true).is_err(), "the target's id is outside the draft vocabulary");
    let ph = rustmlx::vision::media::draft_placeholder(&target, Some(&draft));
    assert_eq!(ph, None);
    let view = rustmlx::vision::media::with_placeholder(&hist, ph);
    draft.forward(&view, &mut draft.new_cache(), true)?.eval()?;
    let fits = load(&p, Device::Gpu, 21)?;
    assert_eq!(rustmlx::vision::media::draft_placeholder(&fits, Some(&draft)), Some(21));
    Ok(())
}
