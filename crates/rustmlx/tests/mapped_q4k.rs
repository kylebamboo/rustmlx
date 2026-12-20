#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Q4_K GGUF tensors are used in place from the mapped file (no repack, docs/QUANT_LAYOUT.md): the
//! model built that way is the model built from a copy of the weights, bit for bit on both streams;
//! the mapping is counted as viewed weight bytes, apart from owned buffers; a tensor the kernels
//! cannot load in place (16-byte alignment) falls back to the copy; the file is never modified.
//!
//! Its own test binary: it reads the process-wide allocator counters (every test takes `SERIAL`).

#[path = "support/gguf_writer.rs"]
mod gguf_writer;

use gguf_writer::{Md, T, build, build_sparse, tmp};
use reference::rng::Rng;
use rustmlx::Device;
use rustmlx::alloc;
use rustmlx::gguf::{GgmlType, Gguf};
use rustmlx::nn::LlamaModel;

static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

const D: usize = 256;
const H: usize = 4;
const HKV: usize = 2;
const HD: usize = 64;
const F: usize = 512;
const V: usize = 256;
const L: usize = 3;

/// Random Q4_K blocks for a row-major [rows, k] weight with moderate finite f16 `d` / `dmin`.
fn q4k(r: &mut Rng, rows: usize, k: usize) -> Vec<u8> {
    let mut raw = Vec::with_capacity(rows * k / 256 * 144);
    for _ in 0..rows * k / 256 {
        let mut b: Vec<u8> = (0..144).map(|_| r.next_u32() as u8).collect();
        for o in [0usize, 2] {
            let h = (r.next_u32() & 1) << 15 | (6 + r.next_u32() % 6) << 10 | (r.next_u32() & 0x3ff);
            b[o..o + 2].copy_from_slice(&(h as u16).to_le_bytes());
        }
        raw.extend(b);
    }
    raw
}

fn f32s(r: &mut Rng, n: usize) -> Vec<u8> {
    (0..n).flat_map(|_| r.uniform(0.9, 1.1).to_le_bytes()).collect()
}

/// A Qwen3-shaped GGUF whose matrices are all Q4_K. `align` is the data alignment, `pad` extra metadata bytes
/// (moves where the data section starts, so a tensor can sit off a 16-byte boundary).
fn write_model(align: usize, pad: usize) -> gguf_writer::TmpPath {
    write_model_at(align, pad, 0)
}

/// [`write_model`] with every tensor `base` bytes into the data section (a sparse file).
fn write_model_at(align: usize, pad: usize, base: usize) -> gguf_writer::TmpPath {
    let mut r = Rng::new(4242);
    let k = |s: &str| format!("qwen3.{s}");
    let kvs: Vec<(String, Md)> = vec![
        ("general.architecture".into(), Md::Str("qwen3".into())),
        ("general.alignment".into(), Md::U32(align as u32)),
        ("general.name".into(), Md::Str("x".repeat(pad))),
        (k("block_count"), Md::U32(L as u32)),
        (k("context_length"), Md::U32(4096)),
        (k("embedding_length"), Md::U32(D as u32)),
        (k("feed_forward_length"), Md::U32(F as u32)),
        (k("attention.head_count"), Md::U32(H as u32)),
        (k("attention.head_count_kv"), Md::U32(HKV as u32)),
        (k("attention.key_length"), Md::U32(HD as u32)),
        (k("attention.value_length"), Md::U32(HD as u32)),
        (k("rope.freq_base"), Md::F32(1_000_000.0)),
        (k("attention.layer_norm_rms_epsilon"), Md::F32(1e-6)),
        (k("vocab_size"), Md::U32(V as u32)),
    ];
    let q = |name: String, rows: usize, cols: usize, r: &mut Rng| T { name, ty: GgmlType::Q4_K, dims: vec![cols as u64, rows as u64], data: q4k(r, rows, cols) };
    let norm = |name: String, n: usize, r: &mut Rng| T { name, ty: GgmlType::F32, dims: vec![n as u64], data: f32s(r, n) };
    let mut t = vec![q("token_embd.weight".into(), V, D, &mut r), norm("output_norm.weight".into(), D, &mut r)];
    for i in 0..L {
        for (m, rows, cols) in [("attn_q", H * HD, D), ("attn_k", HKV * HD, D), ("attn_v", HKV * HD, D), ("attn_output", D, H * HD), ("ffn_gate", F, D), ("ffn_up", F, D), ("ffn_down", D, F)] {
            t.push(q(format!("blk.{i}.{m}.weight"), rows, cols, &mut r));
        }
        for (m, n) in [("attn_norm", D), ("ffn_norm", D), ("attn_q_norm", HD), ("attn_k_norm", HD)] {
            t.push(norm(format!("blk.{i}.{m}.weight"), n, &mut r));
        }
    }
    let kv_refs: Vec<(&str, Md)> = kvs.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
    let p = tmp("mapped-q4k.gguf");
    if base == 0 {
        std::fs::write(&p, build(&kv_refs, &t, align)).unwrap();
    } else {
        use std::io::{Seek, SeekFrom, Write};
        let (head, chunks) = build_sparse(&kv_refs, &t, align, base);
        let mut f = std::fs::File::create(&p).unwrap();
        f.write_all(&head).unwrap();
        let ds = head.len();
        for (off, bytes) in &chunks {
            f.seek(SeekFrom::Start((ds + off) as u64)).unwrap();
            f.write_all(bytes).unwrap();
        }
    }
    p
}

fn logits(m: &LlamaModel) -> Vec<u32> {
    m.forward(&[3u32, 17, 95, 0, 42, 7, 200], &mut m.new_cache(), false).unwrap().to_bits().unwrap()
}

fn fnv(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3))
}

/// The in-place model equals the repacked-copy model (a file split into more than one Metal buffer is read into
/// a host image and copied tensor by tensor), on the GPU and the CPU stream; its weights are mostly viewed from
/// the mapping and the copy's all owned; the file is byte for byte what it was.
#[test]
fn in_place_q4k_equals_the_repacked_copy_and_leaves_the_file_alone() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let path = write_model(32, 3);
    let before = fnv(&std::fs::read(&path).unwrap());
    let len = std::fs::metadata(&path).unwrap().len() as usize;
    for dev in [Device::Gpu, Device::Cpu] {
        alloc::clear_cache();
        let g = Gguf::open(&path, dev).unwrap();
        assert!(g.is_mapped());
        let m = g.load_model().unwrap();
        let (owned, mapped) = m.weight_bytes_split();
        let copy = Gguf::open_with_buffer_limit(&path, dev, len - 1).unwrap();
        let c = copy.load_model().unwrap();
        let (c_owned, c_mapped) = c.weight_bytes_split();
        eprintln!("{dev:?}: in place owned {owned} + mapped {mapped}; copy owned {c_owned} + mapped {c_mapped}");
        assert_eq!(c_mapped, 0, "{dev:?}: a split file is copied tensor by tensor");
        assert!(mapped > 0 && owned < c_owned, "{dev:?}: the unstacked matrices (embedding, o_proj, down_proj) are viewed");
        // everything that is a matrix of the file is a weight either way
        assert!(owned + mapped >= c_owned * 9 / 10 && owned + mapped <= c_owned * 11 / 10, "{dev:?}: same weights, accounted either way");
        assert_eq!(logits(&m), logits(&c), "{dev:?}: logits differ between the view and the copy");
        drop((m, g));
    }
    assert_eq!(fnv(&std::fs::read(&path).unwrap()), before, "the weight file was modified");
}

/// A tensor that does not start on a 16-byte boundary cannot be loaded in place (the kernels read a header as
/// one 16-byte vector): it is copied, and the model is the same one.
#[test]
fn a_misaligned_q4k_tensor_falls_back_to_the_copy() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    // alignment 8: the data section starts on an 8 or a 16 byte boundary depending on the header length
    let mut owned_by_pad = vec![];
    for pad in [0usize, 8] {
        let path = write_model(8, pad);
        let g = Gguf::open(&path, Device::Gpu).unwrap();
        let m = g.load_model().unwrap();
        let (owned, mapped) = m.weight_bytes_split();
        let len = std::fs::metadata(&path).unwrap().len() as usize;
        let c = Gguf::open_with_buffer_limit(&path, Device::Gpu, len - 1).unwrap().load_model().unwrap();
        assert_eq!(logits(&m), logits(&c), "pad {pad}: logits differ");
        owned_by_pad.push((owned, mapped));
    }
    assert!(
        owned_by_pad.iter().any(|&(_, mapped)| mapped > 0) && owned_by_pad.iter().any(|&(_, mapped)| mapped == 0),
        "one header length keeps the tensors on 16 bytes, the other does not: {owned_by_pad:?}"
    );
}

/// `set_map_weight_files(false)` (`--no-mmap`): the file is read into memory, nothing is mapped, every tensor
/// is copied (the image is freed with the `Gguf`), and the model is the same one.
#[test]
fn no_mmap_reads_the_file_and_gives_the_same_model() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let path = write_model(32, 3);
    let g = Gguf::open(&path, Device::Gpu).unwrap();
    let mapped_model = g.load_model().unwrap();
    assert!(mapped_model.weight_bytes_split().1 > 0);
    let want = logits(&mapped_model);
    rustmlx::set_map_weight_files(false);
    alloc::clear_cache();
    let mapped0 = alloc::mapped_bytes();
    let opened = Gguf::open(&path, Device::Gpu);
    rustmlx::set_map_weight_files(true);
    let g = opened.unwrap();
    assert!(!g.is_mapped());
    assert_eq!(alloc::mapped_bytes(), mapped0, "nothing was mapped");
    let m = g.load_model().unwrap();
    drop(g);
    assert_eq!(m.weight_bytes_split().1, 0, "no tensor views the file");
    assert_eq!(alloc::mapped_bytes(), mapped0);
    assert_eq!(logits(&m), want, "the model read into memory is the mapped model");
    assert!(rustmlx::map_weight_files());
}

/// A tensor that ends past 2^32 words (16 GiB) into the file cannot be an array view (element indices are 32-bit:
/// concatenating, slicing or copying it would address the wrong words): it is copied. A file whose weights all sit
/// there loads with nothing viewed, and equals the same model near the start of its file.
#[test]
fn q4k_tensors_beyond_the_32_bit_element_range_are_copied() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let near = write_model(32, 3);
    let far = write_model_at(32, 3, 17 << 30);
    let (g_near, g_far) = (Gguf::open(&near, Device::Gpu).unwrap(), Gguf::open(&far, Device::Gpu).unwrap());
    let (m_near, m_far) = (g_near.load_model().unwrap(), g_far.load_model().unwrap());
    assert!(m_near.weight_bytes_split().1 > 0);
    assert_eq!(m_far.weight_bytes_split().1, 0, "nothing past 2^32 words is viewed");
    assert_eq!(logits(&m_near), logits(&m_far));
}

/// Header-only opens (router memory estimates, architecture sniffing) never read or prefetch the weights, whatever
/// `--no-mmap` / `--prefetch` say; a full open under `--no-mmap` reads the file into memory once and maps nothing.
#[test]
fn header_only_opens_leave_the_weights_alone() {
    use kernels::metal::{HOSTMEM_LIVE, HOSTMEM_MAPPED_LIVE};
    use std::sync::atomic::Ordering::Relaxed;
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let path = write_model(32, 3);
    rustmlx::set_map_weight_files(false);
    rustmlx::set_prefetch_weight_files(true);
    let (live0, mapped0) = (HOSTMEM_LIVE.load(Relaxed), HOSTMEM_MAPPED_LIVE.load(Relaxed));
    let header = Gguf::open_header_only(&path, Device::Cpu);
    let (live1, mapped1) = (HOSTMEM_LIVE.load(Relaxed), HOSTMEM_MAPPED_LIVE.load(Relaxed));
    let full = Gguf::open(&path, Device::Cpu);
    let (live2, mapped2) = (HOSTMEM_LIVE.load(Relaxed), HOSTMEM_MAPPED_LIVE.load(Relaxed));
    rustmlx::set_map_weight_files(true);
    rustmlx::set_prefetch_weight_files(false);
    let (header, full) = (header.unwrap(), full.unwrap());
    assert_eq!((live1 - live0, mapped1 - mapped0), (1, 1), "a header-only open maps the file, reads nothing");
    assert_eq!((live2 - live1, mapped2 - mapped1), (1, 0), "a full open under --no-mmap reads the file into memory");
    assert!(header.is_mapped() && !full.is_mapped());
    assert_eq!(header.header().tensors.len(), full.header().tensors.len());
    // the in-memory image still loads the same model
    assert_eq!(logits(&full.load_model().unwrap()), logits(&Gguf::open(&path, Device::Cpu).unwrap().load_model().unwrap()));
}

/// The process-wide count of weights viewed in place (what the prefill-chunk ceiling uses) adds up over every loaded
/// model and returns to its start when they are dropped.
#[test]
fn mapped_view_bytes_add_up_over_models_and_return_on_drop() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let (a, b) = (write_model(32, 3), write_model(32, 5));
    let base = alloc::mapped_view_bytes();
    let (ga, gb) = (Gguf::open(&a, Device::Gpu).unwrap(), Gguf::open(&b, Device::Gpu).unwrap());
    let ma = ga.load_model().unwrap();
    let one = alloc::mapped_view_bytes() - base;
    assert!(one > 0);
    let mb = gb.load_model().unwrap();
    assert_eq!(alloc::mapped_view_bytes() - base, 2 * one, "two models of one shape");
    assert!(ma.weight_bytes_split().1 as isize >= one.min(1));
    drop(ma);
    assert_eq!(alloc::mapped_view_bytes() - base, one);
    drop(mb);
    assert_eq!(alloc::mapped_view_bytes(), base);
}
