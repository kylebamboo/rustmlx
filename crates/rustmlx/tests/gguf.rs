#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! GGUF: the header parser (every value type, malformed files: truncation at every byte,
//! random corruption, absurd counts), tensors as arrays and raw blocks, and Llama/Qwen2/Qwen3
//! checkpoints written as GGUF == the same weights as safetensors (logits bit for bit, GPU
//! and CPU).

#[path = "support/gguf_writer.rs"]
mod gguf_writer;

use gguf_writer::{Md, T, build, put_str, strs, tmp};
use reference::dtype::Dtype;
use reference::rng::Rng;
use rustmlx::gguf::{self, ArrayValue, Gguf, GgmlType, Value};
use rustmlx::nn::LlamaModel;
use rustmlx::{Array, Device, Error, safetensors};
use std::path::{Path, PathBuf};

/// A small file with every metadata type and three tensors (F32, F16, Q8_0).
fn sample() -> (Vec<(&'static str, Md)>, Vec<T>) {
    let kvs = vec![
        ("general.architecture", Md::Str("test".into())),
        ("u8", Md::U8(200)),
        ("i8", Md::I8(-5)),
        ("u16", Md::U16(65000)),
        ("i16", Md::I16(-300)),
        ("u32", Md::U32(4_000_000_000)),
        ("i32", Md::I32(-7)),
        ("f32", Md::F32(1.5)),
        ("bool", Md::Bool(true)),
        ("str", Md::Str("héllo".into())),
        ("u64", Md::U64(1 << 40)),
        ("i64", Md::I64(-(1 << 40))),
        ("f64", Md::F64(-0.25)),
        ("arr.u8", Md::Arr(0, vec![Md::U8(1), Md::U8(2)])),
        ("arr.i32", Md::Arr(5, vec![Md::I32(-1), Md::I32(3)])),
        ("arr.bool", Md::Arr(7, vec![Md::Bool(false), Md::Bool(true)])),
        ("arr.str", strs(&["a", "", "ç"])),
        ("arr.f64", Md::Arr(12, vec![Md::F64(2.5)])),
        ("arr.empty", Md::Arr(4, vec![])),
        ("arr.nested", Md::Arr(9, vec![Md::Arr(8, vec![Md::Str("x".into())]), Md::Arr(6, vec![Md::F32(0.5), Md::F32(-1.0)])])),
    ];
    let f32s: Vec<u8> = [1.0f32, -2.0, 0.5, 3.25, 7.0, 8.0].iter().flat_map(|x| x.to_le_bytes()).collect();
    let f16s: Vec<u8> = [0x3c00u16, 0xc000, 0x3800, 0x0001].iter().flat_map(|x| x.to_le_bytes()).collect();
    let q8: Vec<u8> = (0..68u8).collect(); // two Q8_0 blocks
    let tensors = vec![
        T { name: "a".into(), ty: GgmlType::F32, dims: vec![3, 2], data: f32s },
        T { name: "b".into(), ty: GgmlType::F16, dims: vec![4], data: f16s },
        T { name: "q".into(), ty: GgmlType::Q8_0, dims: vec![32, 2], data: q8 },
    ];
    (kvs, tensors)
}

#[test]
fn parses_every_value_type() {
    let (kvs, tensors) = sample();
    let bytes = build(&kvs, &tensors, 32);
    let h = gguf::parse_header(&bytes).unwrap();
    assert_eq!((h.version, h.alignment, h.data_start % 32), (3, 32, 0));
    let get = |k: &str| h.metadata.iter().find(|(key, _)| key == k).map(|(_, v)| v.clone()).unwrap();
    assert_eq!(get("u8"), Value::U8(200));
    assert_eq!(get("i8"), Value::I8(-5));
    assert_eq!(get("u16"), Value::U16(65000));
    assert_eq!(get("i16"), Value::I16(-300));
    assert_eq!(get("u32"), Value::U32(4_000_000_000));
    assert_eq!(get("i32"), Value::I32(-7));
    assert_eq!(get("f32"), Value::F32(1.5));
    assert_eq!(get("bool"), Value::Bool(true));
    assert_eq!(get("str"), Value::String("héllo".into()));
    assert_eq!(get("u64"), Value::U64(1 << 40));
    assert_eq!(get("i64"), Value::I64(-(1 << 40)));
    assert_eq!(get("f64"), Value::F64(-0.25));
    assert_eq!(get("arr.u8"), Value::Array(ArrayValue::U8(vec![1, 2])));
    assert_eq!(get("arr.i32"), Value::Array(ArrayValue::I32(vec![-1, 3])));
    assert_eq!(get("arr.bool"), Value::Array(ArrayValue::Bool(vec![false, true])));
    assert_eq!(get("arr.str"), Value::Array(ArrayValue::String(vec!["a".into(), "".into(), "ç".into()])));
    assert_eq!(get("arr.f64"), Value::Array(ArrayValue::F64(vec![2.5])));
    assert_eq!(get("arr.empty"), Value::Array(ArrayValue::U32(vec![])));
    assert_eq!(get("arr.nested"), Value::Array(ArrayValue::Array(vec![ArrayValue::String(vec!["x".into()]), ArrayValue::F32(vec![0.5, -1.0])])));
    assert_eq!(get("i8").as_u64(), None);
    assert_eq!(get("u16").as_u64(), Some(65000));
    let names: Vec<(&str, GgmlType, Vec<usize>, usize)> = h.tensors.iter().map(|t| (t.name.as_str(), t.ty, t.shape(), t.nbytes)).collect();
    assert_eq!(names, [("a", GgmlType::F32, vec![2, 3], 24), ("b", GgmlType::F16, vec![4], 8), ("q", GgmlType::Q8_0, vec![2, 32], 68)]);
    assert_eq!(h.tensors[2].row_bytes(), 34);
    // version 2 has the same layout
    let mut v2 = bytes.clone();
    v2[4..8].copy_from_slice(&2u32.to_le_bytes());
    assert_eq!(gguf::parse_header(&v2).unwrap().version, 2);
}

#[test]
fn tensors_as_arrays_and_raw_blocks() {
    let (kvs, tensors) = sample();
    // alignment 1: an odd-sized tensor first puts "a" (F32) at offset 34, so it is copied
    let mut odd = vec![T { name: "q1".into(), ty: GgmlType::Q8_0, dims: vec![32], data: (100..134u8).collect() }];
    odd.extend(sample().1);
    for (align, tensors) in [(32, &tensors), (64, &tensors), (1, &odd)] {
        let mut kvs = kvs.clone();
        if align != 32 {
            kvs.push(("general.alignment", Md::U32(align as u32)));
        }
        let path = tmp(&format!("sample{align}.gguf"));
        std::fs::write(&path, build(&kvs, tensors, align)).unwrap();
        for dev in [Device::Gpu, Device::Cpu] {
            let g = Gguf::open(&path, dev).unwrap();
            // the mapping itself serves when the data section starts on 8 bytes
            assert_eq!(g.is_mapped(), g.header().data_start.is_multiple_of(8), "alignment {align}");
            assert!(align == 1 || g.is_mapped());
            assert_eq!(g.header().alignment, align);
            let a = g.array("a").unwrap();
            assert_eq!((a.shape(), a.dtype()), (&[2usize, 3][..], Dtype::F32));
            assert_eq!(a.to_vec().unwrap(), [1.0, -2.0, 0.5, 3.25, 7.0, 8.0]);
            assert_eq!(g.array("b").unwrap().to_bits().unwrap(), [0x3c00, 0xc000, 0x3800, 0x0001]);
            assert_eq!(g.is_shared("a"), align != 1, "alignment {align}");
            assert!(matches!(g.array("q"), Err(Error::Unsupported(_))));
            assert_eq!(g.raw_bytes("q").unwrap(), (0..68u8).collect::<Vec<_>>());
            let words = g.raw_words("q").unwrap();
            assert_eq!(words.shape(), &[17]);
            assert_eq!(words.to_bits().unwrap()[0], u32::from_le_bytes([0, 1, 2, 3]));
            assert!(g.array("nope").is_err());
            if align == 1 {
                // 34 bytes: not a whole number of words, so a zero-padded copy
                let w = g.raw_words("q1").unwrap().to_bits().unwrap();
                assert_eq!((w.len(), w[0], w[8]), (9, u32::from_le_bytes([100, 101, 102, 103]), u32::from_le_bytes([132, 133, 0, 0])));
            }
        }
    }
}

#[test]
fn malformed_headers_are_errors() {
    let (kvs, tensors) = sample();
    let good = build(&kvs, &tensors, 32);
    let bad = |b: &[u8]| gguf::parse_header(b).is_err();
    // every truncation (the last tensor ends at the end of the file)
    for n in 0..good.len() {
        assert!(bad(&good[..n]), "truncated to {n} bytes accepted");
    }
    assert!(!bad(&good));
    let set = |at: usize, v: &[u8]| {
        let mut b = good.clone();
        b[at..at + v.len()].copy_from_slice(v);
        b
    };
    assert!(bad(&set(0, b"GGUG")));
    assert!(bad(&set(4, &1u32.to_le_bytes())), "version 1");
    assert!(bad(&set(4, &4u32.to_le_bytes())));
    assert!(bad(&set(4, &3u32.to_be_bytes())), "big-endian");
    // absurd counts fail fast without allocating
    for count in [u64::MAX, 1 << 62, 1 << 40, 4] {
        assert!(bad(&set(8, &count.to_le_bytes())), "tensor count {count}");
        assert!(bad(&set(16, &count.to_le_bytes())), "kv count {count}");
    }
    // structural errors
    let file = |kvs: &[(&str, Md)], tensors: &[T]| build(kvs, tensors, 32);
    // an array count far beyond the file (a string array of 2^40 would ask for 24 TiB)
    for (ty, items) in [(8u32, vec![Md::Str("a".into())]), (9, vec![Md::Arr(0, vec![])]), (4, vec![Md::U32(1)])] {
        let mut f = file(&[("arr", Md::Arr(ty, items))], &[]);
        let at = 24 + 8 + 3 + 4 + 4; // header, key "arr", value type, element type
        for count in [1u64 << 40, 1 << 55, 1 << 58, 1 << 61, u64::MAX] {
            f[at..at + 8].copy_from_slice(&count.to_le_bytes());
            assert!(bad(&f), "array of {count} elements of type {ty}");
        }
    }
    let t = |name: &str, ty, dims: Vec<u64>, n: usize| T { name: name.into(), ty, dims, data: vec![0; n] };
    assert!(bad(&file(&[("k", Md::U8(1)), ("k", Md::U8(2))], &[])), "duplicate key");
    assert!(bad(&file(&[], &[t("x", GgmlType::F32, vec![1], 4), t("x", GgmlType::F32, vec![1], 4)])), "duplicate tensor");
    assert!(bad(&file(&[], &[t("x", GgmlType::Q8_0, vec![31], 34)])), "row not a whole block");
    assert!(bad(&file(&[], &[t("x", GgmlType::F32, vec![1, 1, 1, 1, 1], 4)])), "5 dims");
    assert!(bad(&file(&[], &[t("x", GgmlType::F32, vec![1 << 62, 1 << 62], 4)])), "size overflow");
    assert!(bad(&file(&[("general.alignment", Md::U32(24))], &[])), "alignment not a power of two");
    assert!(bad(&file(&[("general.alignment", Md::U64(32))], &[])), "alignment not u32");
    assert!(bad(&file(&[("general.alignment", Md::U32(0))], &[])));
    let mut bool2 = file(&[("b", Md::Bool(true))], &[]);
    let at = bool2.len() - 1;
    bool2[at] = 2;
    assert!(bad(&bool2), "bool byte 2");
    let mut utf8 = file(&[("s", Md::Str("ab".into()))], &[]);
    let at = utf8.len() - 1;
    utf8[at] = 0xff;
    assert!(bad(&utf8), "invalid UTF-8");
    assert!(bad(&file(&[("t", Md::Arr(13, vec![]))], &[])), "unknown array type");
    // nesting: MAX_DEPTH levels are fine, one more is refused (no stack exhaustion)
    let nest = |depth: usize| (1..depth).fold(Md::Arr(0, vec![Md::U8(1)]), |inner, _| Md::Arr(9, vec![inner]));
    assert!(!bad(&file(&[("n", nest(gguf::MAX_DEPTH))], &[])));
    assert!(bad(&file(&[("n", nest(gguf::MAX_DEPTH + 1))], &[])));
    let mut deep = b"GGUF".to_vec();
    deep.extend(3u32.to_le_bytes());
    deep.extend(0u64.to_le_bytes());
    deep.extend(1u64.to_le_bytes());
    put_str(&mut deep, "deep");
    deep.extend(9u32.to_le_bytes());
    for _ in 0..100_000 {
        deep.extend(9u32.to_le_bytes());
        deep.extend(1u64.to_le_bytes());
    }
    assert!(bad(&deep), "100k-deep nesting");
    // tensors outside the data section or overlapping; misaligned offsets
    let mut two = file(&[], &[t("x", GgmlType::F32, vec![8], 32), t("y", GgmlType::F32, vec![8], 32)]);
    let pos = two.windows(8).rposition(|w| w == 32u64.to_le_bytes()).unwrap(); // y's offset field
    two[pos..pos + 8].copy_from_slice(&0u64.to_le_bytes());
    assert!(bad(&two), "overlap");
    two[pos..pos + 8].copy_from_slice(&16u64.to_le_bytes());
    assert!(bad(&two), "misaligned offset");
    two[pos..pos + 8].copy_from_slice(&64u64.to_le_bytes());
    assert!(bad(&two), "past the data section");
    two[pos..pos + 8].copy_from_slice(&(u64::MAX - 31).to_le_bytes());
    assert!(bad(&two), "offset overflow");
}

/// Random corruption: overwrite bytes with random values, or u64 fields with large ones.
/// Every result is Ok or Err; nothing panics or allocates beyond the file's size.
#[test]
fn random_corruptions_never_panic() {
    let (kvs, tensors) = sample();
    let good = build(&kvs, &tensors, 32);
    let mut r = Rng::new(77);
    let mut errs = 0;
    for i in 0..30_000 {
        let mut b = good.clone();
        for _ in 0..1 + (r.next_u32() % 4) {
            let at = (r.next_u32() as usize) % b.len();
            match i % 3 {
                0 => b[at] = r.next_u32() as u8,
                1 if at + 8 <= b.len() => b[at..at + 8].copy_from_slice(&(r.next_u64() >> (r.next_u32() % 64)).to_le_bytes()),
                _ => b[at] ^= 1 << (r.next_u32() % 8),
            }
        }
        if r.next_u32().is_multiple_of(8) {
            b.truncate((r.next_u32() as usize) % b.len());
        }
        errs += gguf::parse_header(&b).is_err() as usize;
    }
    assert!(errs > 10_000, "{errs} errors: corruption should usually be caught");
}

#[test]
fn malformed_file_on_disk_is_an_error() {
    let (kvs, tensors) = sample();
    let good = build(&kvs, &tensors, 32);
    let p = tmp("trunc.gguf");
    std::fs::write(&p, &good[..good.len() - 1]).unwrap();
    assert!(matches!(Gguf::open(&p, Device::Gpu), Err(Error::Format(_))));
    std::fs::write(&p, []).unwrap();
    assert!(Gguf::open(&p, Device::Gpu).is_err());
}

// ---- models: GGUF == safetensors ------------------------------------------------------

const D: usize = 64;
const H: usize = 4;
const HKV: usize = 2;
const HD: usize = 32;
const F: usize = 128;
const V: usize = 96;
const L: usize = 2;
const TOKENS: [u32; 9] = [3, 17, 95, 0, 42, 42, 7, 60, 1];

/// Model dimensions: the small default (above) and a wide one whose every matmul K is a
/// multiple of 256, for the k-quants.
#[derive(Copy, Clone, Debug)]
struct Dims {
    d: usize,
    h: usize,
    hkv: usize,
    hd: usize,
    f: usize,
}
const SMALL: Dims = Dims { d: D, h: H, hkv: HKV, hd: HD, f: F };
// f = 256: every contraction is at most one 256-element segment, so a quantised layer is one
// chain over the f32 weights and the dequantised dense twin computes the same bits
// (docs/FP_CONTRACT.md "Quantised matmul family"). Longer K is covered by the op tests and by
// `quantised_model_decode_equals_prefill_across_segments`.
const WIDE: Dims = Dims { d: 256, h: 4, hkv: 2, hd: 64, f: 256 };

#[derive(Copy, Clone, PartialEq, Debug)]
enum Arch {
    Qwen3,
    Qwen2,
    Llama,
}

/// Random weights by Hugging Face name (row-major shapes), rounded to `dt`: (name, bits, shape).
fn synth(arch: Arch, seed: u64, dt: Dtype) -> Vec<(String, Vec<u32>, Vec<usize>)> {
    synth_dims(arch, seed, dt, SMALL)
}

fn synth_dims(arch: Arch, seed: u64, dt: Dtype, Dims { d, h, hkv, hd, f }: Dims) -> Vec<(String, Vec<u32>, Vec<usize>)> {
    let mut r = Rng::new(seed);
    let mut t = vec![];
    let mut add = |name: String, shape: Vec<usize>, scale: f32, center: f32| {
        let n: usize = shape.iter().product();
        let v: Vec<f32> = (0..n).map(|_| center + r.uniform(-scale, scale)).collect();
        let bits = Array::from_slice(&v, &shape, Device::Cpu).unwrap().astype(dt).to_bits().unwrap();
        t.push((name, bits, shape));
    };
    add("model.embed_tokens.weight".into(), vec![V, d], 1.0, 0.0);
    for i in 0..L {
        let p = format!("model.layers.{i}");
        for (n, o, k) in [("q_proj", h * hd, d), ("k_proj", hkv * hd, d), ("v_proj", hkv * hd, d), ("o_proj", d, h * hd)] {
            add(format!("{p}.self_attn.{n}.weight"), vec![o, k], 1.0 / (k as f32).sqrt(), 0.0);
            if arch == Arch::Qwen2 && n != "o_proj" {
                add(format!("{p}.self_attn.{n}.bias"), vec![o], 0.1, 0.0);
            }
        }
        if arch == Arch::Qwen3 {
            add(format!("{p}.self_attn.q_norm.weight"), vec![hd], 0.3, 1.0);
            add(format!("{p}.self_attn.k_norm.weight"), vec![hd], 0.3, 1.0);
        }
        add(format!("{p}.mlp.gate_proj.weight"), vec![f, d], 1.0 / (d as f32).sqrt(), 0.0);
        add(format!("{p}.mlp.up_proj.weight"), vec![f, d], 1.0 / (d as f32).sqrt(), 0.0);
        add(format!("{p}.mlp.down_proj.weight"), vec![d, f], 1.0 / (f as f32).sqrt(), 0.0);
        add(format!("{p}.input_layernorm.weight"), vec![d], 0.3, 1.0);
        add(format!("{p}.post_attention_layernorm.weight"), vec![d], 0.3, 1.0);
    }
    add("model.norm.weight".into(), vec![d], 0.3, 1.0);
    if arch != Arch::Qwen3 {
        add("lm_head.weight".into(), vec![V, d], 1.0 / (d as f32).sqrt(), 0.0);
    }
    t
}

fn arrays(t: &[(String, Vec<u32>, Vec<usize>)], dt: Dtype) -> Vec<(String, Array)> {
    t.iter()
        .map(|(n, bits, shape)| {
            let a = match dt {
                Dtype::F32 => Array::from_slice(&bits.iter().map(|&b| f32::from_bits(b)).collect::<Vec<_>>(), shape, Device::Cpu),
                _ => Array::from_bits16(&bits.iter().map(|&b| b as u16).collect::<Vec<_>>(), shape, dt, Device::Cpu),
            };
            (n.clone(), a.unwrap())
        })
        .collect()
}

/// The safetensors model directory.
fn write_safetensors(t: &[(String, Vec<u32>, Vec<usize>)], arch: Arch, dt: Dtype, name: &str) -> PathBuf {
    let d = tmp(name);
    std::fs::create_dir_all(&d).unwrap();
    let cfg = format!(
        r#"{{"hidden_size":{D},"num_hidden_layers":{L},"num_attention_heads":{H},"num_key_value_heads":{HKV},"head_dim":{HD},
        "intermediate_size":{F},"vocab_size":{V},"rms_norm_eps":1e-06,"rope_theta":1000000.0,"tie_word_embeddings":{}}}"#,
        arch == Arch::Qwen3
    );
    std::fs::write(d.join("config.json"), cfg).unwrap();
    let a = arrays(t, dt);
    let refs: Vec<(&str, &Array)> = a.iter().map(|(n, x)| (n.as_str(), x)).collect();
    safetensors::save(d.join("model.safetensors"), &refs, &[]).unwrap();
    d
}

/// llama.cpp's converter permutation of Q/K rows for `llama` (inverse of `unpermute_rows`):
/// Hugging Face row h*hd + j*hd/2 + i is stored at h*hd + 2i + j.
fn permute_rows(bits: &[u32], shape: &[usize], heads: usize) -> Vec<u32> {
    let cols: usize = shape[1..].iter().product();
    let hd = shape[0] / heads;
    let mut out = vec![0; bits.len()];
    for h in 0..heads {
        for j in 0..2 {
            for i in 0..hd / 2 {
                let (src, dst) = (h * hd + j * hd / 2 + i, h * hd + 2 * i + j);
                out[dst * cols..(dst + 1) * cols].copy_from_slice(&bits[src * cols..(src + 1) * cols]);
            }
        }
    }
    out
}

/// The same weights as a GGUF file: llama.cpp names, ggml dims, `norm_dt` for 1-D tensors.
fn write_gguf(t: &[(String, Vec<u32>, Vec<usize>)], arch: Arch, dt: Dtype, norm_dt: Dtype, align: usize, name: &str) -> PathBuf {
    write_gguf_with(t, arch, dt, norm_dt, align, name, SMALL, &|_, _| None)
}

/// [`write_gguf`], with `quant(hf_name, shape)` giving (type, raw blocks in Hugging Face row
/// order) for tensors stored quantised (Q/K rows are permuted for `llama` like the rest).
type Quant<'a> = &'a dyn Fn(&str, &[usize]) -> Option<(GgmlType, Vec<u8>)>;
#[allow(clippy::too_many_arguments)] // test helper
fn write_gguf_with(t: &[(String, Vec<u32>, Vec<usize>)], arch: Arch, dt: Dtype, norm_dt: Dtype, align: usize, name: &str, dims: Dims, quant: Quant) -> PathBuf {
    let Dims { d, h, hkv, hd, f } = dims;
    let a = match arch {
        Arch::Qwen3 => "qwen3",
        Arch::Qwen2 => "qwen2",
        Arch::Llama => "llama",
    };
    let k = |s: &str| format!("{a}.{s}");
    let mut kvs: Vec<(String, Md)> = vec![
        ("general.architecture".into(), Md::Str(a.into())),
        (k("block_count"), Md::U32(L as u32)),
        (k("context_length"), Md::U32(4096)),
        (k("embedding_length"), Md::U32(d as u32)),
        (k("feed_forward_length"), Md::U32(f as u32)),
        (k("attention.head_count"), Md::U32(h as u32)),
        (k("attention.head_count_kv"), Md::U32(hkv as u32)),
        (k("attention.key_length"), Md::U32(hd as u32)),
        (k("attention.value_length"), Md::U32(hd as u32)),
        (k("rope.freq_base"), Md::F32(1_000_000.0)),
        (k("attention.layer_norm_rms_epsilon"), Md::F32(1e-6)),
        (k("vocab_size"), Md::U32(V as u32)),
    ];
    if align != 32 {
        kvs.push(("general.alignment".into(), Md::U32(align as u32)));
    }
    let gname = |hf: &str| -> String {
        let (base, suffix) = hf.rsplit_once('.').unwrap();
        let top = [("model.embed_tokens", "token_embd"), ("model.norm", "output_norm"), ("lm_head", "output")];
        if let Some((_, g)) = top.iter().find(|(h, _)| *h == base) {
            return format!("{g}.{suffix}");
        }
        let rest = base.strip_prefix("model.layers.").unwrap();
        let (i, module) = rest.split_once('.').unwrap();
        let map = [
            ("input_layernorm", "attn_norm"),
            ("self_attn.q_proj", "attn_q"),
            ("self_attn.k_proj", "attn_k"),
            ("self_attn.v_proj", "attn_v"),
            ("self_attn.o_proj", "attn_output"),
            ("self_attn.q_norm", "attn_q_norm"),
            ("self_attn.k_norm", "attn_k_norm"),
            ("post_attention_layernorm", "ffn_norm"),
            ("mlp.gate_proj", "ffn_gate"),
            ("mlp.up_proj", "ffn_up"),
            ("mlp.down_proj", "ffn_down"),
        ];
        let g = map.iter().find(|(h, _)| *h == module).unwrap().1;
        format!("blk.{i}.{g}.{suffix}")
    };
    let mut tensors = vec![];
    for (n, bits, shape) in t {
        if let Some((ty, mut raw)) = quant(n, shape) {
            if arch == Arch::Llama && (n.contains("q_proj") || n.contains("k_proj")) {
                raw = permute_raw(&raw, shape[0], if n.contains("q_proj") { h } else { hkv });
            }
            tensors.push(T { name: gname(n), ty, dims: shape.iter().rev().map(|&d| d as u64).collect(), data: raw });
            continue;
        }
        let mut bits = bits.clone();
        if arch == Arch::Llama && (n.contains("q_proj") || n.contains("k_proj")) {
            bits = permute_rows(&bits, shape, if n.contains("q_proj") { h } else { hkv });
        }
        let this_dt = if shape.len() == 1 { norm_dt } else { dt };
        let data: Vec<u8> = match (dt, this_dt) {
            (Dtype::F32, _) => bits.iter().flat_map(|b| b.to_le_bytes()).collect(),
            (_, Dtype::F32) => bits.iter().flat_map(|&b| Dtype::F32.store(dt.load(b)).to_le_bytes()).collect(), // exact widening
            _ => bits.iter().flat_map(|&b| (b as u16).to_le_bytes()).collect(),
        };
        let ty = match this_dt {
            Dtype::F32 => GgmlType::F32,
            Dtype::F16 => GgmlType::F16,
            _ => GgmlType::BF16,
        };
        tensors.push(T { name: gname(n), ty, dims: shape.iter().rev().map(|&d| d as u64).collect(), data });
    }
    let kv_refs: Vec<(&str, Md)> = kvs.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
    let p = tmp(&format!("{name}.gguf"));
    std::fs::write(&p, build(&kv_refs, &tensors, align)).unwrap();
    p
}

fn st_logits(dir: &Path, dev: Device) -> Vec<u32> {
    let m = LlamaModel::load(dir, dev).unwrap();
    m.forward(&TOKENS, &mut m.new_cache(), false).unwrap().to_bits().unwrap()
}

fn gguf_logits(path: &Path, dev: Device) -> Vec<u32> {
    let m = Gguf::open(path, dev).unwrap().load_model().unwrap();
    m.forward(&TOKENS, &mut m.new_cache(), false).unwrap().to_bits().unwrap()
}

#[test]
fn gguf_models_equal_safetensors_models() {
    let cases = [
        (Arch::Qwen3, Dtype::F32, Dtype::F32, 32),
        (Arch::Qwen3, Dtype::F16, Dtype::F16, 32),
        (Arch::Qwen3, Dtype::F16, Dtype::F32, 32), // llama.cpp's F32 norms in an F16 file
        (Arch::Qwen3, Dtype::BF16, Dtype::BF16, 1), // unaligned: copied, same bits
        (Arch::Qwen2, Dtype::F32, Dtype::F32, 64),
        (Arch::Qwen2, Dtype::F16, Dtype::F32, 32),
        (Arch::Llama, Dtype::F32, Dtype::F32, 32),
        (Arch::Llama, Dtype::F16, Dtype::F16, 32),
    ];
    for (k, (arch, dt, norm_dt, align)) in cases.into_iter().enumerate() {
        let t = synth(arch, 900 + k as u64, dt);
        let st = write_safetensors(&t, arch, dt, &format!("st{k}"));
        let gg = write_gguf(&t, arch, dt, norm_dt, align, &format!("m{k}"));
        let g = Gguf::open(&gg, Device::Gpu).unwrap();
        let mc = g.model_config().unwrap();
        assert_eq!(mc.config, rustmlx::nn::Config { tie_word_embeddings: Some(arch == Arch::Qwen3), ..LlamaModel::load(&st, Device::Cpu).unwrap().config });
        assert_eq!(mc.context_length, Some(4096));
        let want = st_logits(&st, Device::Gpu);
        assert_eq!(want.len(), TOKENS.len() * V);
        for dev in [Device::Gpu, Device::Cpu] {
            assert_eq!(gguf_logits(&gg, dev), want, "{arch:?} {dt:?}/{norm_dt:?} align {align} on {dev:?}");
        }
        std::fs::remove_dir_all(&st).ok();
        std::fs::remove_file(&gg).ok();
    }
}

/// Loading the permuted `llama` Q/K rows without un-permuting would change the logits: the
/// equality above depends on the un-permutation.
#[test]
fn llama_qk_permutation_matters() {
    let t = synth(Arch::Llama, 950, Dtype::F32);
    let st = write_safetensors(&t, Arch::Llama, Dtype::F32, "perm_st");
    let gg = write_gguf(&t, Arch::Llama, Dtype::F32, Dtype::F32, 32, "perm");
    // the same file declared as qwen2 (no un-permutation; same tensors otherwise)
    let bytes = std::fs::read(&gg).unwrap();
    let as_qwen2 = replace_all(&bytes, b"llama", b"qwen2");
    let q2 = tmp("perm_q2.gguf");
    std::fs::write(&q2, as_qwen2).unwrap();
    assert_ne!(gguf_logits(&q2, Device::Gpu), st_logits(&st, Device::Gpu));
    assert_eq!(gguf_logits(&gg, Device::Gpu), st_logits(&st, Device::Gpu));
    // unpermute_rows inverts the converter's permutation
    let x: Vec<f32> = (0..(H * HD * 3)).map(|i| i as f32).collect();
    let p = permute_rows(&x.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), &[H * HD, 3], H);
    let pa = Array::from_slice(&p.iter().map(|&b| f32::from_bits(b)).collect::<Vec<_>>(), &[H * HD, 3], Device::Cpu).unwrap();
    assert_eq!(gguf::unpermute_rows(&pa, H, HD).unwrap().to_vec().unwrap(), x);
    std::fs::remove_dir_all(&st).ok();
}

fn replace_all(hay: &[u8], from: &[u8], to: &[u8]) -> Vec<u8> {
    assert_eq!(from.len(), to.len());
    let mut out = hay.to_vec();
    let mut i = 0;
    while i + from.len() <= out.len() {
        if &out[i..i + from.len()] == from {
            out[i..i + from.len()].copy_from_slice(to);
            i += from.len();
        } else {
            i += 1;
        }
    }
    out
}

#[test]
fn unsupported_models_are_clear_errors() {
    let t = synth(Arch::Qwen3, 960, Dtype::F32);
    let gg = write_gguf(&t, Arch::Qwen3, Dtype::F32, Dtype::F32, 32, "unsup");
    let bytes = std::fs::read(&gg).unwrap();
    let with = |extra: &[(&str, Md)], name: &str| {
        // re-write the header with extra metadata, keeping the tensors
        let g = gguf::parse_header(&bytes).unwrap();
        let mut kvs: Vec<(String, Md)> = vec![];
        for (k, v) in &g.metadata {
            let md = match v {
                Value::String(s) => Md::Str(s.clone()),
                Value::U32(x) => Md::U32(*x),
                Value::F32(x) => Md::F32(*x),
                _ => unreachable!(),
            };
            if !extra.iter().any(|(e, _)| e == k) {
                kvs.push((k.clone(), md));
            }
        }
        kvs.extend(extra.iter().map(|(k, v)| (k.to_string(), v.clone())));
        let tensors: Vec<T> = g
            .tensors
            .iter()
            .map(|ti| T { name: ti.name.clone(), ty: ti.ty, dims: ti.dims.iter().map(|&d| d as u64).collect(), data: bytes[g.data_start + ti.offset..g.data_start + ti.offset + ti.nbytes].to_vec() })
            .collect();
        let refs: Vec<(&str, Md)> = kvs.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
        let p = tmp(&format!("{name}.gguf"));
        std::fs::write(&p, build(&refs, &tensors, 32)).unwrap();
        Gguf::open(&p, Device::Gpu).unwrap()
    };
    let unsupported = |g: &Gguf| matches!(g.load_model(), Err(Error::Unsupported(_)));
    assert!(with(&[], "plain").load_model().is_ok());
    let yarn = with(&[("qwen3.rope.scaling.type", Md::Str("yarn".into())), ("qwen3.rope.scaling.factor", Md::F32(4.0)), ("qwen3.rope.scaling.original_context_length", Md::U32(32768))], "yarn");
    let rs = yarn.model_config().unwrap().rope_scaling;
    assert_eq!((rs.kind.as_deref(), rs.factor, rs.original_context_length), (Some("yarn"), Some(4.0), Some(32768)));
    assert!(unsupported(&yarn), "yarn scaling");
    assert!(with(&[("qwen3.rope.scaling.type", Md::Str("none".into()))], "none").load_model().is_ok());
    assert!(with(&[("qwen3.rope.scaling.type", Md::Str("linear".into())), ("qwen3.rope.scaling.factor", Md::F32(1.0))], "lin1").load_model().is_ok());
    assert!(unsupported(&with(&[("qwen3.rope.scaling.type", Md::Str("linear".into())), ("qwen3.rope.scaling.factor", Md::F32(2.0))], "lin2")));
    assert!(unsupported(&with(&[("qwen3.rope.scale_linear", Md::F32(2.0))], "scale_linear")));
    assert!(unsupported(&with(&[("general.architecture", Md::Str("gemma".into()))], "gemma")));
    assert!(unsupported(&with(&[("qwen3.rope.dimension_count", Md::U32(16))], "partial")));
    assert!(unsupported(&with(&[("qwen3.attention.head_count", Md::Arr(4, vec![Md::U32(4), Md::U32(4)]))], "perlayer")));
    assert!(matches!(with(&[("qwen3.embedding_length", Md::Str("x".into()))], "badtype").model_config(), Err(Error::Format(_))));
    // head counts that could never run are load-time Format errors (review fix)
    assert!(matches!(with(&[("qwen3.attention.head_count_kv", Md::U32(0))], "kv0").model_config(), Err(Error::Format(_))));
    assert!(matches!(with(&[("qwen3.attention.head_count_kv", Md::U32(3))], "kv3").model_config(), Err(Error::Format(_))));
    assert!(with(&[("qwen3.block_count", Md::U32(3))], "layers").load_model().is_err(), "missing layer");
    assert!(with(&[("qwen3.block_count", Md::U32(1))], "extra").load_model().is_err(), "tensors of an unknown layer");
    // an unsupported quantised type (IQ2_XXS): a clear Unsupported naming it, not a misread
    let g = gguf::parse_header(&bytes).unwrap();
    let mut tensors: Vec<T> = g
        .tensors
        .iter()
        .map(|ti| T { name: ti.name.clone(), ty: ti.ty, dims: ti.dims.iter().map(|&d| d as u64).collect(), data: bytes[g.data_start + ti.offset..g.data_start + ti.offset + ti.nbytes].to_vec() })
        .collect();
    let q = tensors.iter_mut().find(|t| t.name == "blk.0.ffn_up.weight").unwrap();
    q.ty = GgmlType::IQ2_XXS;
    q.dims = vec![256, 1];
    q.data = vec![0; 66];
    let p = tmp("iq2_xxs.gguf");
    let refs: Vec<(String, Md)> = g
        .metadata
        .iter()
        .map(|(k, v)| {
            let md = match v {
                Value::String(s) => Md::Str(s.clone()),
                Value::U32(x) => Md::U32(*x),
                Value::F32(x) => Md::F32(*x),
                _ => unreachable!(),
            };
            (k.clone(), md)
        })
        .collect();
    let refs: Vec<(&str, Md)> = refs.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
    std::fs::write(&p, build(&refs, &tensors, 32)).unwrap();
    match Gguf::open(&p, Device::Gpu).unwrap().load_model() {
        Err(Error::Unsupported(m)) => assert!(m.contains("blk.0.ffn_up.weight") && m.contains("IQ2_XXS") && m.contains("Q5_K"), "{m}"),
        Err(e) => panic!("{e}"),
        Ok(_) => panic!("quantised tensor accepted"),
    }
}

// ---- quantised GGUF models == their dequantised dense twins ------------------------------

/// Random Q8_0 blocks for a row-major [rows, k] weight: f16 scale in [2^-9, 2^-6], i8 quants.
fn q8_0_blocks(r: &mut Rng, rows: usize, k: usize) -> Vec<u8> {
    let mut out = vec![];
    for _ in 0..rows * k / 32 {
        let d = reference::dtype::Dtype::F16.store(r.uniform(1.0 / 512.0, 1.0 / 64.0)) as u16;
        out.extend(d.to_le_bytes());
        out.extend((0..32).map(|_| (r.next_u32() & 0xff) as u8));
    }
    out
}

/// llama.cpp's Q/K row permutation (inverse of the loader's) on raw rows.
fn permute_raw(raw: &[u8], rows: usize, heads: usize) -> Vec<u8> {
    let rb = raw.len() / rows;
    let hd = rows / heads;
    let mut out = vec![0u8; raw.len()];
    for h in 0..heads {
        for j in 0..2 {
            for i in 0..hd / 2 {
                let (src, dst) = (h * hd + j * hd / 2 + i, h * hd + 2 * i + j);
                out[dst * rb..(dst + 1) * rb].copy_from_slice(&raw[src * rb..(src + 1) * rb]);
            }
        }
    }
    out
}

/// Random Q4_K super-blocks for [rows, k]: f16 d and dmin in [2^-12, 2^-10], random 6-bit
/// scales/mins and quants.
fn q4_k_blocks(r: &mut Rng, rows: usize, k: usize) -> Vec<u8> {
    let mut out = vec![];
    for _ in 0..rows * k / 256 {
        for _ in 0..2 {
            out.extend((Dtype::F16.store(r.uniform(1.0 / 4096.0, 1.0 / 1024.0)) as u16).to_le_bytes());
        }
        out.extend((0..140).map(|_| (r.next_u32() & 0xff) as u8));
    }
    out
}

/// Random Q6_K super-blocks for [rows, k]: random 6-bit quants, int8 scales in [-16, 16]
/// (negative ones included), f16 d in [2^-12, 2^-10].
fn q6_k_blocks(r: &mut Rng, rows: usize, k: usize) -> Vec<u8> {
    let mut out = vec![];
    for _ in 0..rows * k / 256 {
        out.extend((0..192).map(|_| (r.next_u32() & 0xff) as u8));
        out.extend((0..16).map(|_| ((r.next_u32() % 33) as i32 - 16) as i8 as u8));
        out.extend((Dtype::F16.store(r.uniform(1.0 / 4096.0, 1.0 / 1024.0)) as u16).to_le_bytes());
    }
    out
}

/// Random blocks of the other formats for [rows, k]: random bytes, with every f16 field set
/// to a moderate value (d, dmin in [2^-12, 2^-10]; the Q4_1/Q5_1 min in [-2^-4, -2^-6]).
fn other_blocks(fmt: rustmlx::GgufFormat, r: &mut Rng, rows: usize, k: usize) -> Vec<u8> {
    use rustmlx::GgufFormat as G;
    // (byte offset, is a min) of each f16 field
    let fields: &[(usize, bool)] = match fmt {
        G::Q5K => &[(0, false), (2, false)],
        G::Q3K => &[(108, false)],
        G::Q2K => &[(80, false), (82, false)],
        G::Q4_0 | G::Q5_0 | G::IQ4NL | G::IQ4XS => &[(0, false)],
        G::Q4_1 | G::Q5_1 => &[(0, false), (2, true)],
        other => unreachable!("{other:?}"),
    };
    let mut out = vec![];
    for _ in 0..rows * k / fmt.block_elems() {
        let mut b: Vec<u8> = (0..fmt.block_bytes()).map(|_| (r.next_u32() & 0xff) as u8).collect();
        for &(o, min) in fields {
            let v = if min { -r.uniform(1.0 / 64.0, 1.0 / 16.0) } else { r.uniform(1.0 / 4096.0, 1.0 / 1024.0) };
            b[o..o + 2].copy_from_slice(&(Dtype::F16.store(v) as u16).to_le_bytes());
        }
        out.extend(b);
    }
    out
}

/// Builds models whose 2-D weights are stored quantised as `fmt(name)` says, and checks them
/// against the same weights dequantised to dense f32 arrays: identical logits on both
/// streams. Llama also exercises the un-permutation of quantised Q/K rows.
type QBlocks = Vec<Option<(rustmlx::GgufFormat, Vec<u8>)>>;
type Tensors = Vec<(String, Vec<u32>, Vec<usize>)>;
type FmtOf<'a> = &'a dyn Fn(&str) -> rustmlx::GgufFormat;

/// The synthetic tensors of `arch`/`dims`, every 2-D weight stored as `fmt(name)` with random
/// blocks: (tensors, the blocks, the GGUF file).
fn write_quantised(arch: Arch, dims: Dims, tag: &str, fmt: &dyn Fn(&str) -> rustmlx::GgufFormat) -> (Tensors, QBlocks, PathBuf) {
    use rustmlx::GgufFormat;
    let t = synth_dims(arch, 11, Dtype::F32, dims);
    let mut r = Rng::new(99);
    // HF-order raw blocks for every 2-D weight
    let blocks: Vec<Option<(GgufFormat, Vec<u8>)>> = t
        .iter()
        .map(|(n, _, s)| {
            (s.len() == 2).then(|| {
                let f = fmt(n);
                let raw = match f {
                    GgufFormat::Q8_0 => q8_0_blocks(&mut r, s[0], s[1]),
                    GgufFormat::Q4K => q4_k_blocks(&mut r, s[0], s[1]),
                    GgufFormat::Q6K => q6_k_blocks(&mut r, s[0], s[1]),
                    other => other_blocks(other, &mut r, s[0], s[1]),
                };
                (f, raw)
            })
        })
        .collect();
    let ggml = |f: GgufFormat| GgmlType::from_id(f.ggml_type()).unwrap();
    let by_name: std::collections::HashMap<&str, &(GgufFormat, Vec<u8>)> = t.iter().zip(&blocks).filter_map(|((n, _, _), b)| b.as_ref().map(|b| (n.as_str(), b))).collect();
    let qpath = write_gguf_with(&t, arch, Dtype::F32, Dtype::F32, 32, &format!("{tag}-{arch:?}"), dims, &|n, _| by_name.get(n).map(|(f, b)| (ggml(*f), b.clone())));
    (t, blocks, qpath)
}

fn quantised_model_case(dims: Dims, tag: &str, fmt: &dyn Fn(&str) -> rustmlx::GgufFormat) {
    for arch in [Arch::Qwen3, Arch::Llama] {
        let (t, blocks, qpath) = write_quantised(arch, dims, tag, fmt);
        let g = Gguf::open(&qpath, Device::Cpu).unwrap();
        let config = g.model_config().unwrap().config;
        let mut per_dev = vec![];
        for dev in [Device::Gpu, Device::Cpu] {
            // dense twin: HF-order blocks dequantised to f32
            let mut map = std::collections::HashMap::new();
            for ((n, bits, shape), b) in t.iter().zip(&blocks) {
                let a = match b {
                    Some((f, raw)) => rustmlx::GgufWeight::from_blocks(raw, *f, shape, dev).unwrap().dequantize(Dtype::F32),
                    None => Array::from_slice(&bits.iter().map(|&x| f32::from_bits(x)).collect::<Vec<_>>(), shape, dev).unwrap(),
                };
                map.insert(n.clone(), a);
            }
            let dense = LlamaModel::from_weights(config.clone(), &rustmlx::nn::Weights::from_arrays(map), dev).unwrap();
            let want = dense.forward(&TOKENS, &mut dense.new_cache(), false).unwrap().to_bits().unwrap();
            assert!(want.iter().all(|&b| f32::from_bits(b).is_finite()), "{tag} {arch:?}: finite logits");
            let got = gguf_logits(&qpath, dev);
            assert_eq!(got, want, "{tag} {arch:?} {dev:?}: quantised GGUF != dequantised dense");
            per_dev.push(got);
        }
        assert_eq!(per_dev[0], per_dev[1], "{tag} {arch:?}: GPU != CPU");
    }
}

/// Quantised models whose contractions span several 256-element segments (f = 768: three;
/// Q8_0 with f = 800: a short last segment of 32): GPU == CPU, and a prefill followed by
/// cached single-token decode steps (matrix-vector kernels), a 5-token chunk (tiled, M = 5) and
/// a 4-token chunk (matrix-vector, M = 4) gives the one-prefill logits bit for bit.
#[test]
fn quantised_model_decode_equals_prefill_across_segments() {
    use rustmlx::GgufFormat;
    let q4km = |n: &str| {
        if ["embed_tokens", "v_proj", "down_proj", "lm_head"].iter().any(|p| n.contains(p)) {
            GgufFormat::Q6K
        } else if n.contains("o_proj") {
            GgufFormat::Q8_0
        } else {
            GgufFormat::Q4K
        }
    };
    let toks: Vec<u32> = (0..30).map(|i| (i * 13 + 5) % 80).collect();
    let cases: [(Dims, &str, FmtOf); 2] =
        [(Dims { f: 768, ..WIDE }, "seg-q4km", &q4km), (Dims { f: 800, ..WIDE }, "seg-q8", &|_| GgufFormat::Q8_0)];
    for (dims, tag, fmt) in cases {
        let (_, _, qpath) = write_quantised(Arch::Qwen3, dims, tag, fmt);
        let mut full = vec![];
        for dev in [Device::Gpu, Device::Cpu] {
            let m = Gguf::open(&qpath, dev).unwrap().load_model().unwrap();
            let g = m.forward(&toks, &mut m.new_cache(), false).unwrap().to_bits().unwrap();
            let mut cache = m.new_cache();
            let mut rows = m.forward(&toks[..12], &mut cache, false).unwrap().to_bits().unwrap();
            for &t in &toks[12..21] {
                rows.extend(m.forward(&[t], &mut cache, false).unwrap().to_bits().unwrap());
            }
            rows.extend(m.forward(&toks[21..26], &mut cache, false).unwrap().to_bits().unwrap());
            rows.extend(m.forward(&toks[26..], &mut cache, false).unwrap().to_bits().unwrap());
            assert_eq!(rows, g, "{tag} {dev:?}: cached decode != prefill");
            assert!(g.iter().all(|&b| f32::from_bits(b).is_finite()), "{tag}: finite logits");
            full.push(g);
        }
        assert_eq!(full[0], full[1], "{tag}: GPU != CPU");
    }
}

/// Every 2-D weight (embedding included) Q8_0.
#[test]
fn quantised_gguf_model_equals_dequantised_dense() {
    quantised_model_case(SMALL, "q8", &|_| rustmlx::GgufFormat::Q8_0);
}

/// A Q4_K_M-like mix at D = 256: Q6_K embedding, `attn_v`, `ffn_down` and `lm_head`; Q8_0
/// `attn_output`; Q4_K elsewhere.
#[test]
fn k_quant_gguf_model_equals_dequantised_dense() {
    use rustmlx::GgufFormat;
    quantised_model_case(WIDE, "q4km", &|n| {
        if ["embed_tokens", "v_proj", "down_proj", "lm_head"].iter().any(|p| n.contains(p)) {
            GgufFormat::Q6K
        } else if n.contains("o_proj") {
            GgufFormat::Q8_0
        } else {
            GgufFormat::Q4K
        }
    });
}

/// Every supported format in one D = 256 model (Qwen3 and Llama): the embedding, the 7
/// projections of each layer and `lm_head` take `GgufFormat::ALL` in turn, so each of the 12
/// formats is used at least once, the new ones (Q5_K first) for the embedding and layer 0.
#[test]
fn all_types_gguf_model_equals_dequantised_dense() {
    use rustmlx::GgufFormat;
    const KINDS: [&str; 7] = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"];
    quantised_model_case(WIDE, "mix", &|n| {
        let i = if n.contains("embed_tokens") {
            0
        } else if n.contains("lm_head") {
            1 + 7 * L
        } else {
            let layer: usize = n.split('.').nth(2).unwrap().parse().unwrap();
            1 + 7 * layer + KINDS.iter().position(|k| n.contains(k)).unwrap()
        };
        GgufFormat::ALL[(i + 3) % GgufFormat::ALL.len()]
    });
}
