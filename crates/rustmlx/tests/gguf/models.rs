use super::*;
use crate::quantised::permute_raw;

// ---- models: GGUF == safetensors ------------------------------------------------------

const D: usize = 64;
const H: usize = 4;
const HKV: usize = 2;
const HD: usize = 32;
const F: usize = 128;
const V: usize = 96;
pub(crate) const L: usize = 2;
pub(crate) const TOKENS: [u32; 9] = [3, 17, 95, 0, 42, 42, 7, 60, 1];

/// Model dimensions: the small default (above) and a wide one whose every matmul K is a
/// multiple of 256, for the k-quants.
#[derive(Copy, Clone, Debug)]
pub(crate) struct Dims {
    pub(crate) d: usize,
    pub(crate) h: usize,
    pub(crate) hkv: usize,
    pub(crate) hd: usize,
    pub(crate) f: usize,
}
pub(crate) const SMALL: Dims = Dims { d: D, h: H, hkv: HKV, hd: HD, f: F };
// f = 256: every contraction is at most one 256-element segment, so a quantised layer is one
// chain over the f32 weights and the dequantised dense twin computes the same bits
// (docs/FP_CONTRACT.md "Quantised matmul family"). Longer K is covered by the op tests and by
// `quantised_model_decode_equals_prefill_across_segments`.
pub(crate) const WIDE: Dims = Dims { d: 256, h: 4, hkv: 2, hd: 64, f: 256 };

#[derive(Copy, Clone, PartialEq, Debug)]
pub(crate) enum Arch {
    Qwen3,
    Qwen2,
    Llama,
}

/// Random weights by Hugging Face name (row-major shapes), rounded to `dt`: (name, bits, shape).
fn synth(arch: Arch, seed: u64, dt: Dtype) -> Vec<(String, Vec<u32>, Vec<usize>)> {
    synth_dims(arch, seed, dt, SMALL)
}

pub(crate) fn synth_dims(arch: Arch, seed: u64, dt: Dtype, Dims { d, h, hkv, hd, f }: Dims) -> Vec<(String, Vec<u32>, Vec<usize>)> {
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
fn write_safetensors(t: &[(String, Vec<u32>, Vec<usize>)], arch: Arch, dt: Dtype, name: &str) -> TmpPath {
    let d = tmp(name);
    std::fs::create_dir_all(&d).unwrap();
    let cfg = format!(
        r#"{{"model_type":"qwen3","hidden_size":{D},"num_hidden_layers":{L},"num_attention_heads":{H},"num_key_value_heads":{HKV},"head_dim":{HD},
        "intermediate_size":{F},"vocab_size":{V},"rms_norm_eps":1e-06,"rope_theta":1000000.0,"tie_word_embeddings":{}}}"#,
        arch == Arch::Qwen3
    );
    std::fs::write(d.join("config.json"), cfg).unwrap();
    let a = arrays(t, dt);
    let refs: Vec<(&str, &Array)> = a.iter().map(|(n, x)| (n.as_str(), x)).collect();
    safetensors::save(d.join("model.safetensors"), &refs, &[]).unwrap();
    d
}

/// The GGUF reference's converter permutation of Q/K rows for `llama` (inverse of `unpermute_rows`):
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

/// The same weights as a GGUF file: GGUF reference names, ggml dims, `norm_dt` for 1-D tensors.
fn write_gguf(t: &[(String, Vec<u32>, Vec<usize>)], arch: Arch, dt: Dtype, norm_dt: Dtype, align: usize, name: &str) -> TmpPath {
    write_gguf_with(t, arch, dt, norm_dt, align, name, SMALL, &|_, _| None)
}

/// [`write_gguf`], with `quant(hf_name, shape)` giving (type, raw blocks in Hugging Face row
/// order) for tensors stored quantised (Q/K rows are permuted for `llama` like the rest).
type Quant<'a> = &'a dyn Fn(&str, &[usize]) -> Option<(GgmlType, Vec<u8>)>;
#[allow(clippy::too_many_arguments)] // test helper
pub(crate) fn write_gguf_with(t: &[(String, Vec<u32>, Vec<usize>)], arch: Arch, dt: Dtype, norm_dt: Dtype, align: usize, name: &str, dims: Dims, quant: Quant) -> TmpPath {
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

pub(crate) fn gguf_logits(path: &Path, dev: Device) -> Vec<u32> {
    let m = Gguf::open(path, dev).unwrap().load_model().unwrap();
    m.forward(&TOKENS, &mut m.new_cache(), false).unwrap().to_bits().unwrap()
}

#[test]
fn gguf_models_equal_safetensors_models() {
    let cases = [
        (Arch::Qwen3, Dtype::F32, Dtype::F32, 32),
        (Arch::Qwen3, Dtype::F16, Dtype::F16, 32),
        (Arch::Qwen3, Dtype::F16, Dtype::F32, 32), // the GGUF reference's F32 norms in an F16 file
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
    assert!(unsupported(&with(&[("prism.hadamard.version", Md::U32(1))], "hadamard")), "Hadamard-folded weights");
    assert!(unsupported(&with(&[("general.architecture", Md::Str("gemma".into()))], "gemma")));
    assert!(unsupported(&with(&[("qwen3.rope.dimension_count", Md::U32(16))], "partial")));
    assert!(unsupported(&with(&[("qwen3.attention.head_count", Md::Arr(4, vec![Md::U32(4), Md::U32(4)]))], "perlayer")));
    assert!(matches!(with(&[("qwen3.embedding_length", Md::Str("x".into()))], "badtype").model_config(), Err(Error::Format(_))));
    // head counts that could never run are load-time Format errors (review fix)
    assert!(matches!(with(&[("qwen3.attention.head_count_kv", Md::U32(0))], "kv0").model_config(), Err(Error::Format(_))));
    assert!(matches!(with(&[("qwen3.attention.head_count_kv", Md::U32(3))], "kv3").model_config(), Err(Error::Format(_))));
    assert!(with(&[("qwen3.block_count", Md::U32(3))], "layers").load_model().is_err(), "missing layer");
    assert!(with(&[("qwen3.block_count", Md::U32(1))], "extra").load_model().is_err(), "tensors of an unknown layer");
    // an unsupported quantised type (Q8_1): a clear Unsupported naming it, not a misread
    let g = gguf::parse_header(&bytes).unwrap();
    let mut tensors: Vec<T> = g
        .tensors
        .iter()
        .map(|ti| T { name: ti.name.clone(), ty: ti.ty, dims: ti.dims.iter().map(|&d| d as u64).collect(), data: bytes[g.data_start + ti.offset..g.data_start + ti.offset + ti.nbytes].to_vec() })
        .collect();
    let q = tensors.iter_mut().find(|t| t.name == "blk.0.ffn_up.weight").unwrap();
    q.ty = GgmlType::Q8_1;
    q.dims = vec![32, 1];
    q.data = vec![0; 36];
    let p = tmp("q8_1.gguf");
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
        Err(Error::Unsupported(m)) => assert!(m.contains("blk.0.ffn_up.weight") && m.contains("Q8_1") && m.contains("NVFP4"), "{m}"),
        Err(e) => panic!("{e}"),
        Ok(_) => panic!("quantised tensor accepted"),
    }
}
