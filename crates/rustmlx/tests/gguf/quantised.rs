use super::*;
use crate::models::{Arch, Dims, L, SMALL, TOKENS, WIDE, gguf_logits, synth_dims, write_gguf_with};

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

/// The GGUF reference's Q/K row permutation (inverse of the loader's) on raw rows.
pub(crate) fn permute_raw(raw: &[u8], rows: usize, heads: usize) -> Vec<u8> {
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
        G::Q4_0 | G::Q5_0 | G::IQ4NL | G::IQ4XS | G::IQ3XXS | G::IQ3S | G::IQ2XXS | G::IQ2XS | G::IQ2S => &[(0, false)],
        G::Q4_1 | G::Q5_1 => &[(0, false), (2, true)],
        G::MXFP4 | G::NVFP4 | G::IQ1M => &[],
        G::Q1_0 | G::Q2_0 => &[(0, false)],
        G::PTQ1_0 => &[(26, false)],
        G::IQ1S => &[(0, false)],
        G::TQ1_0 => &[(52, false)],
        G::TQ2_0 => &[(64, false)],
        other => unreachable!("{other:?}"),
    };
    let mut out = vec![];
    for _ in 0..rows * k / fmt.block_elems() {
        let mut b: Vec<u8> = (0..fmt.block_bytes()).map(|_| (r.next_u32() & 0xff) as u8).collect();
        for &(o, min) in fields {
            let v = if min { -r.uniform(1.0 / 64.0, 1.0 / 16.0) } else { r.uniform(1.0 / 4096.0, 1.0 / 1024.0) };
            b[o..o + 2].copy_from_slice(&(Dtype::F16.store(v) as u16).to_le_bytes());
        }
        if fmt == G::MXFP4 {
            b[0] = 118 + (r.next_u32() % 4) as u8; // E8M0 scale 2^-10 .. 2^-7
        }
        if fmt == G::NVFP4 {
            (0..4).for_each(|i| b[i] = 0x34 + (r.next_u32() % 12) as u8); // UE4M3 scales 2^-3 .. 2^0
        }
        if fmt == G::IQ1M {
            // IQ1_M's f16 d lives in the top nibbles of its four scale u16s (bytes 49, 51, 53, 55)
            let d = Dtype::F16.store(r.uniform(1.0 / 4096.0, 1.0 / 1024.0)) as u16;
            for i in 0..4 {
                b[49 + 2 * i] = (b[49 + 2 * i] & 0x0f) | ((((d >> (4 * i)) & 0xf) as u8) << 4);
            }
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
fn write_quantised(arch: Arch, dims: Dims, tag: &str, fmt: &dyn Fn(&str) -> rustmlx::GgufFormat) -> (Tensors, QBlocks, TmpPath) {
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
    let qpath = if blocks.iter().flatten().any(|(f, _)| *f == GgufFormat::NVFP4) { with_scales(&qpath, &[], &format!("{tag}-{arch:?}-scaled.gguf")) } else { qpath };
    (t, blocks, qpath)
}

/// The tensors of the GGUF file at `path`, with F32 `<base>.scale` tensors added: `extra` (name, values), and 1.0 for
/// every NVFP4 weight not named there (the loader refuses an NVFP4 tensor without its scale). Returns the new file.
fn with_scales(path: &Path, extra: &[(&str, Vec<f32>)], tag: &str) -> TmpPath {
    let bytes = std::fs::read(path).unwrap();
    let g = gguf::parse_header(&bytes).unwrap();
    let mut tensors: Vec<T> = g
        .tensors
        .iter()
        .map(|ti| T { name: ti.name.clone(), ty: ti.ty, dims: ti.dims.iter().map(|&d| d as u64).collect(), data: bytes[g.data_start + ti.offset..g.data_start + ti.offset + ti.nbytes].to_vec() })
        .collect();
    let f32s = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let mut scales: Vec<(String, Vec<f32>)> = extra.iter().map(|(n, v)| (n.to_string(), v.clone())).collect();
    tensors.retain(|t| !scales.iter().any(|(n, _)| *n == t.name)); // `extra` replaces a scale the file has
    let have: Vec<String> = tensors.iter().map(|t| t.name.clone()).collect();
    for t in tensors.iter().filter(|t| t.ty == GgmlType::NVFP4) {
        let name = format!("{}.scale", t.name.strip_suffix(".weight").unwrap());
        if !have.contains(&name) && !scales.iter().any(|(n, _)| *n == name) {
            scales.push((name, vec![1.0]));
        }
    }
    tensors.extend(scales.iter().map(|(n, v)| T { name: n.clone(), ty: GgmlType::F32, dims: vec![v.len() as u64], data: f32s(v) }));
    let md: Vec<(String, Md)> = g.metadata.iter().map(|(k, v)| (k.clone(), match v { Value::String(s) => Md::Str(s.clone()), Value::U32(x) => Md::U32(*x), Value::F32(x) => Md::F32(*x), _ => unreachable!() })).collect();
    let md: Vec<(&str, Md)> = md.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
    let p = tmp(tag);
    std::fs::write(&p, build(&md, &tensors, 32)).unwrap();
    p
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

/// `<name>.scale` tensors of NVFP4 weights are folded into the weight: a scalar (`attn_output`), one value per row
/// (`output`); `.input_scale` is ignored; a scale of any other length, or none, is refused.
#[test]
fn nvfp4_scale_tensors_are_applied_when_loading() {
    use rustmlx::GgufFormat;
    let (t, blocks, qpath) = write_quantised(Arch::Llama, WIDE, "nvfp4-scale", &|_| GgufFormat::NVFP4);
    let g = gguf::parse_header(&std::fs::read(&qpath).unwrap()).unwrap();
    let rows = g.tensors.iter().find(|t| t.name == "output.weight").unwrap().dims[1];
    let row_scales: Vec<f32> = (0..rows).map(|i| 0.25 + i as f32 / 64.0).collect();
    let p = with_scales(&qpath, &[("blk.0.attn_output.scale", vec![0.375]), ("blk.0.attn_output.input_scale", vec![7.0]), ("output.scale", row_scales.clone())], "nvfp4-scale-applied.gguf");
    for dev in [Device::Gpu, Device::Cpu] {
        let m = Gguf::open(&p, dev).unwrap().load_model().unwrap();
        let blk = |name: &str| blocks.iter().zip(&t).find(|(_, (n, _, _))| n == name).map(|(b, (_, _, s))| (b.as_ref().unwrap().1.clone(), s.clone())).unwrap();
        let (raw, shape) = blk("lm_head.weight");
        let want = rustmlx::GgufWeight::from_blocks_scaled(&raw, GgufFormat::NVFP4, &shape, dev, &row_scales).unwrap().dequantize(Dtype::F32).to_bits().unwrap();
        let Some(rustmlx::nn::Linear::Gguf { w, .. }) = &m.lm_head else { panic!("lm_head not a GGUF weight") };
        assert_eq!(w.dequantize(Dtype::F32).to_bits().unwrap(), want, "{dev:?}: per-row scale");
        let (raw, shape) = blk("model.layers.0.self_attn.o_proj.weight");
        let want = rustmlx::GgufWeight::from_blocks_scaled(&raw, GgufFormat::NVFP4, &shape, dev, &[0.375]).unwrap().dequantize(Dtype::F32).to_bits().unwrap();
        let rustmlx::nn::Mixer::Attention(a) = &m.layers[0].mixer else { panic!("not attention") };
        let rustmlx::nn::Linear::Gguf { w, .. } = &a.o else { panic!("o_proj not a GGUF weight") };
        assert_eq!(w.dequantize(Dtype::F32).to_bits().unwrap(), want, "{dev:?}: scalar scale");
        assert!(gguf_logits(&p, dev).iter().all(|&b| f32::from_bits(b).is_finite()));
    }
    let bad = with_scales(&qpath, &[("output.scale", vec![1.0; 3])], "nvfp4-scale-bad.gguf");
    assert!(matches!(Gguf::open(&bad, Device::Cpu).unwrap().load_model(), Err(Error::Unsupported(m)) if m.contains("output.scale")));
    // a per-row scale on rows the loader reorders (Llama's un-permuted attn_q) is refused, a scalar one is not
    let q_rows = g.tensors.iter().find(|t| t.name == "blk.0.attn_q.weight").unwrap().dims[1] as usize;
    let q_vec = with_scales(&qpath, &[("blk.0.attn_q.scale", vec![0.5; q_rows])], "nvfp4-scale-qrows.gguf");
    assert!(matches!(Gguf::open(&q_vec, Device::Cpu).unwrap().load_model(), Err(Error::Unsupported(m)) if m.contains("reordered")));
    let q_one = with_scales(&qpath, &[("blk.0.attn_q.scale", vec![0.5])], "nvfp4-scale-q1.gguf");
    assert!(Gguf::open(&q_one, Device::Cpu).unwrap().load_model().is_ok());
    // no scale tensor at all: refused, naming the tensor
    let raw_file = std::fs::read(&qpath).unwrap();
    let g = gguf::parse_header(&raw_file).unwrap();
    let tensors: Vec<T> = g
        .tensors
        .iter()
        .filter(|ti| !ti.name.ends_with(".scale"))
        .map(|ti| T { name: ti.name.clone(), ty: ti.ty, dims: ti.dims.iter().map(|&d| d as u64).collect(), data: raw_file[g.data_start + ti.offset..g.data_start + ti.offset + ti.nbytes].to_vec() })
        .collect();
    let md: Vec<(String, Md)> = g.metadata.iter().map(|(k, v)| (k.clone(), match v { Value::String(s) => Md::Str(s.clone()), Value::U32(x) => Md::U32(*x), Value::F32(x) => Md::F32(*x), _ => unreachable!() })).collect();
    let md: Vec<(&str, Md)> = md.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
    let none = tmp("nvfp4-scale-none.gguf");
    std::fs::write(&none, build(&md, &tensors, 32)).unwrap();
    assert!(matches!(Gguf::open(&none, Device::Cpu).unwrap().load_model(), Err(Error::Unsupported(m)) if m.contains("needs its weight scale")));
}
