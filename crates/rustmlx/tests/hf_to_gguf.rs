//! Hugging Face safetensors directory -> GGUF (`rustmlx::hf_to_gguf`) on tiny synthetic
//! llama / qwen2 / qwen3 checkpoints generated here (no committed weights): the converted file
//! loads with logits bit-identical to loading the directory, its tokenizer encodes as the
//! directory's, and the metadata, names, types and permutation are the GGUF reference's. Ignored: the
//! comparison with the reference converter's output on a real directory. docs/QUANTIZE_SAFETENSORS.md.
#![allow(clippy::unwrap_used, clippy::expect_used)]

#[path = "support/tmp_path.rs"]
mod tmp_path;
use tmp_path::TmpPath;

use reference::rng::Rng;
use rustmlx::gguf::{ArrayValue, GgmlType, Gguf, Value};
use rustmlx::hf_to_gguf::{ConvertOptions, HfArch, convert_hf_dir, dir_pre_tokenizer_hash, lossless_outtype, pre_tokenizer_hash};
use rustmlx::json::{self, Json};
use rustmlx::nn::LlamaModel;
use rustmlx::tokenizer::Tokenizer;
use rustmlx::{Array, Device, Dtype, Error};
use std::path::{Path, PathBuf};

const L: usize = 2;
const D: usize = 64;
const F: usize = 128;
const H: usize = 4;
const HKV: usize = 2;
const HD: usize = 16;
const V: usize = 704;

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn tmp(name: &str) -> TmpPath {
    TmpPath::dir("rustmlx-hf2gguf", name)
}

/// A synthetic checkpoint directory of `arch` with weights of safetensors dtype `dt`, its
/// tokenizer from the fixtures (llama: the Llama 3 one; qwen: the Qwen one without the added
/// token that reuses a vocabulary id). `tied`: no lm_head.weight.
fn make_dir(name: &str, arch: HfArch, dt: Dtype, tied: bool) -> TmpPath {
    let dir = tmp(name);
    let mut r = Rng::new(name.len() as u64 * 7 + 1);
    let mut tensors: Vec<(String, Array)> = vec![];
    let mut add = |n: String, shape: &[usize], scale: f32, center: f32| {
        let k: usize = shape.iter().product();
        let v: Vec<f32> = (0..k).map(|_| center + r.uniform(-scale, scale)).collect();
        tensors.push((n, Array::from_slice(&v, shape, Device::Cpu).unwrap().try_astype(dt).unwrap()));
    };
    add("model.embed_tokens.weight".into(), &[V, D], 1.0, 0.0);
    if !tied {
        add("lm_head.weight".into(), &[V, D], 0.2, 0.0);
    }
    add("model.norm.weight".into(), &[D], 0.3, 1.0);
    for i in 0..L {
        let p = format!("model.layers.{i}");
        add(format!("{p}.input_layernorm.weight"), &[D], 0.3, 1.0);
        add(format!("{p}.post_attention_layernorm.weight"), &[D], 0.3, 1.0);
        add(format!("{p}.self_attn.q_proj.weight"), &[H * HD, D], 0.2, 0.0);
        add(format!("{p}.self_attn.k_proj.weight"), &[HKV * HD, D], 0.2, 0.0);
        add(format!("{p}.self_attn.v_proj.weight"), &[HKV * HD, D], 0.2, 0.0);
        add(format!("{p}.self_attn.o_proj.weight"), &[D, H * HD], 0.2, 0.0);
        add(format!("{p}.mlp.gate_proj.weight"), &[F, D], 0.2, 0.0);
        add(format!("{p}.mlp.up_proj.weight"), &[F, D], 0.2, 0.0);
        add(format!("{p}.mlp.down_proj.weight"), &[D, F], 0.2, 0.0);
        if arch == HfArch::Qwen2 {
            add(format!("{p}.self_attn.q_proj.bias"), &[H * HD], 0.5, 0.0);
            add(format!("{p}.self_attn.k_proj.bias"), &[HKV * HD], 0.5, 0.0);
            add(format!("{p}.self_attn.v_proj.bias"), &[HKV * HD], 0.5, 0.0);
        }
        if arch == HfArch::Qwen3 {
            add(format!("{p}.self_attn.q_norm.weight"), &[HD], 0.3, 1.0);
            add(format!("{p}.self_attn.k_norm.weight"), &[HD], 0.3, 1.0);
        }
    }
    // two shards, the second named first in tensor order, with an index
    let (a, b) = tensors.split_at(tensors.len() / 2);
    let refs = |t: &[(String, Array)]| t.iter().map(|(n, a)| (n.clone(), a.clone())).collect::<Vec<_>>();
    let (a, b) = (refs(a), refs(b));
    let save = |file: &str, t: &[(String, Array)]| {
        let v: Vec<(&str, &Array)> = t.iter().map(|(n, a)| (n.as_str(), a)).collect();
        rustmlx::safetensors::save(dir.join(file), &v, &[("format", "pt")]).unwrap();
    };
    save("model-00001-of-00002.safetensors", &b);
    save("model-00002-of-00002.safetensors", &a);
    let wm: Vec<String> = b.iter().map(|(n, _)| format!("{n:?}: \"model-00001-of-00002.safetensors\"")).chain(a.iter().map(|(n, _)| format!("{n:?}: \"model-00002-of-00002.safetensors\""))).collect();
    std::fs::write(dir.join("model.safetensors.index.json"), format!("{{\"metadata\": {{}}, \"weight_map\": {{{}}}}}", wm.join(", "))).unwrap();
    let (archs, mt) = match arch {
        HfArch::Llama => ("LlamaForCausalLM", "llama"),
        HfArch::Qwen2 => ("Qwen2ForCausalLM", "qwen2"),
        HfArch::Qwen3 => ("Qwen3ForCausalLM", "qwen3"),
        _ => unreachable!(),
    };
    let head_dim = if arch == HfArch::Qwen2 { String::new() } else { format!("\"head_dim\": {HD}, ") };
    let ids = if arch == HfArch::Llama { "\"bos_token_id\": 0, \"eos_token_id\": [1, 0]" } else { "\"bos_token_id\": 0, \"eos_token_id\": 2" };
    std::fs::write(
        dir.join("config.json"),
        format!(
            "{{\"architectures\": [\"{archs}\"], \"model_type\": \"{mt}\", \"hidden_size\": {D}, \"intermediate_size\": {F}, \"num_hidden_layers\": {L}, \
             \"num_attention_heads\": {H}, \"num_key_value_heads\": {HKV}, {head_dim}\"max_position_embeddings\": 4096, \"rms_norm_eps\": 1e-05, \
             \"rope_theta\": 500000.0, \"vocab_size\": {V}, \"tie_word_embeddings\": {tied}, \"torch_dtype\": \"bfloat16\", {ids}}}"
        ),
    )
    .unwrap();
    if arch == HfArch::Llama {
        std::fs::copy(fixtures().join("tokenizer_llama3.json"), dir.join("tokenizer.json")).unwrap();
        std::fs::write(
            dir.join("tokenizer_config.json"),
            r#"{"tokenizer_class": "PreTrainedTokenizerFast", "bos_token": "<|begin_of_text|>", "eos_token": "<|eot_id|>", "clean_up_tokenization_spaces": true, "chat_template": "{{ bos_token }}{% for m in messages %}{{ m['content'] }}{% endfor %}"}"#,
        )
        .unwrap();
        std::fs::write(dir.join("generation_config.json"), r#"{"do_sample": true, "temperature": 0.6, "top_p": 0.9, "top_k": 40}"#).unwrap();
    } else {
        let mut t = json::parse_bytes(&std::fs::read(fixtures().join("tokenizer_qwen.json")).unwrap()).unwrap();
        if let Json::Object(o) = &mut t
            && let Some((_, Json::Array(added))) = o.iter_mut().find(|(k, _)| k == "added_tokens")
        {
            added.retain(|a| a.get("content").and_then(Json::as_str) != Some("é"));
        }
        std::fs::write(dir.join("tokenizer.json"), t.to_json()).unwrap();
        std::fs::write(
            dir.join("tokenizer_config.json"),
            r#"{"add_bos_token": false, "bos_token": null, "eos_token": "<|im_end|>", "pad_token": "<|endoftext|>", "clean_up_tokenization_spaces": false}"#,
        )
        .unwrap();
        std::fs::write(dir.join("chat_template.jinja"), "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}").unwrap();
    }
    dir
}

fn opts(outtype: GgmlType, arch: HfArch) -> ConvertOptions {
    let mut o = ConvertOptions::new(outtype);
    o.pre_tokenizer = Some(if arch == HfArch::Llama { "llama-bpe" } else { "qwen2" }.into());
    o
}

const TOKENS: [u32; 6] = [3, 17, 250, 9, 600, 41];

fn logits_dir(dir: &Path, dev: Device) -> Vec<f32> {
    let m = LlamaModel::load(dir, dev).unwrap();
    m.forward(&TOKENS, &mut m.new_cache(), false).unwrap().to_vec().unwrap()
}

fn logits_gguf(path: &Path, dev: Device) -> Vec<f32> {
    let m = Gguf::open(path, dev).unwrap().load_model().unwrap();
    m.forward(&TOKENS, &mut m.new_cache(), false).unwrap().to_vec().unwrap()
}

fn same_bits(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

#[test]
fn converted_models_load_with_bit_identical_logits() {
    for (arch, dt, tied, want_ot) in [
        (HfArch::Llama, Dtype::F16, false, GgmlType::F16),
        (HfArch::Qwen2, Dtype::BF16, true, GgmlType::BF16),
        (HfArch::Qwen3, Dtype::F32, true, GgmlType::F32),
        (HfArch::Qwen3, Dtype::BF16, false, GgmlType::BF16),
    ] {
        // no dashes: the keys checked below assume no basename/finetune from the directory name
        let tag = format!("{arch:?}{dt:?}{}", if tied { "tied" } else { "" }).to_lowercase();
        let dir = make_dir(&tag, arch, dt, tied);
        let ot = lossless_outtype(&dir).unwrap();
        assert_eq!(ot, want_ot, "{tag}");
        let out = dir.join("out.gguf");
        let plan = convert_hf_dir(&dir, &out, &opts(ot, arch)).unwrap();
        // lossless: logits bit-identical to the directory's, on both devices
        for dev in [Device::Cpu, Device::Gpu] {
            let (a, b) = (logits_dir(&dir, dev), logits_gguf(&out, dev));
            assert!(same_bits(&a, &b), "{tag} {dev:?}: logits differ");
        }
        let g = Gguf::open(&out, Device::Cpu).unwrap();
        // tensors: shard order then name order; norms and biases F32, matrices the outtype
        let names: Vec<&str> = g.tensors().iter().map(|t| t.name.as_str()).collect();
        assert_eq!(names.len(), plan.len());
        for t in g.tensors() {
            let want = if t.dims.len() == 1 { GgmlType::F32 } else { ot };
            assert_eq!(t.ty, want, "{tag} {}", t.name);
        }
        assert_eq!(names.contains(&"output.weight"), !tied, "{tag}");
        let hf_sorted = plan.windows(2).filter(|w| w[0].hf_name > w[1].hf_name).count();
        assert_eq!(hf_sorted, 1, "{tag}: sorted within each of the two shards");
        // metadata keys in the converter's order
        let keys: Vec<&str> = g.header().metadata.iter().map(|(k, _)| k.as_str()).collect();
        let a = arch.gguf_name();
        let mut want = vec!["general.architecture".to_string(), "general.type".into()];
        if arch == HfArch::Llama {
            for k in ["top_k", "top_p", "temp"] {
                want.push(format!("general.sampling.{k}"));
            }
        }
        want.extend(["general.name".into(), "general.size_label".into()]);
        for k in ["block_count", "context_length", "embedding_length", "feed_forward_length", "attention.head_count", "attention.head_count_kv", "rope.freq_base", "attention.layer_norm_rms_epsilon"] {
            want.push(format!("{a}.{k}"));
        }
        if arch != HfArch::Qwen2 {
            want.extend([format!("{a}.attention.key_length"), format!("{a}.attention.value_length")]);
        }
        want.push("general.file_type".into());
        if arch == HfArch::Llama {
            want.extend(["llama.vocab_size".into(), "llama.rope.dimension_count".into()]);
        }
        want.push("general.quantization_version".into());
        for k in ["model", "pre", "tokens", "token_type", "merges"] {
            want.push(format!("tokenizer.ggml.{k}"));
        }
        if arch == HfArch::Llama {
            want.extend(["tokenizer.ggml.bos_token_id", "tokenizer.ggml.eos_token_id", "tokenizer.ggml.add_bos_token", "tokenizer.chat_template", "tokenizer.ggml.clean_spaces"].map(String::from));
        } else {
            want.extend(
                ["eos_token_id", "padding_token_id", "bos_token_id", "add_bos_token", "add_eos_token"]
                    .map(|k| format!("tokenizer.ggml.{k}"))
                    .into_iter()
                    .chain(["tokenizer.chat_template".into(), "tokenizer.ggml.normalizer.nfc".into(), "tokenizer.ggml.clean_spaces".into()]),
            );
        }
        assert_eq!(keys, want, "{tag}");
        assert_eq!(g.get("general.file_type"), Some(&Value::U32(match ot {
            GgmlType::F32 => 0,
            GgmlType::F16 => 1,
            _ => 32,
        })));
        assert_eq!(g.get(&format!("{a}.rope.freq_base")), Some(&Value::F32(500000.0)));
        assert_eq!(g.get(&format!("{a}.attention.layer_norm_rms_epsilon")), Some(&Value::F32(1e-5)));
        // tokens: the vocabulary, padded to vocab_size with [PADi] (type 5); added special
        // tokens control (3), added plain ones user-defined (4)
        let toks = g.get("tokenizer.ggml.tokens").and_then(Value::as_array).and_then(ArrayValue::as_strings).unwrap();
        let types = g.get("tokenizer.ggml.token_type").and_then(Value::as_array).and_then(ArrayValue::as_i32s).unwrap();
        assert_eq!((toks.len(), types.len()), (V, V));
        assert_eq!((toks[V - 1].as_str(), types[V - 1]), ("[PAD703]", 5));
        assert_eq!(types[0], 3);
        if arch != HfArch::Llama {
            assert_eq!((toks[700].as_str(), types[700]), ("Ġfoo", 4));
            assert_eq!(g.get("tokenizer.ggml.eos_token_id"), Some(&Value::U32(2)));
            assert_eq!(g.get("tokenizer.ggml.normalizer.nfc"), Some(&Value::Bool(true)));
        } else {
            // the config's eos list is ignored, tokenizer_config's eos is used
            assert_eq!(g.get("tokenizer.ggml.eos_token_id"), Some(&Value::U32(1)));
            assert_eq!(g.get("tokenizer.ggml.add_bos_token"), Some(&Value::Bool(true)));
        }
        // the GGUF tokenizer (GGUF reference semantics) encodes plain text as tokenizer.json does
        let tj = Tokenizer::from_file(dir.join("tokenizer.json")).unwrap();
        let tg = Tokenizer::from_gguf(&g).unwrap();
        for s in ["Hello world, it's 2024!", "  the quick\tbrown fox\n\njumps"] {
            assert_eq!(tj.encode(s, false).unwrap(), tg.encode(s, false).unwrap(), "{tag}: {s:?}");
        }
        // other outtypes: rounding only; F32 is exact
        if dt != Dtype::F32 {
            let o32 = dir.join("out32.gguf");
            convert_hf_dir(&dir, &o32, &opts(GgmlType::F32, arch)).unwrap();
            let g32 = Gguf::open(&o32, Device::Cpu).unwrap();
            let a = g.array("blk.0.ffn_up.weight").unwrap().to_vec().unwrap();
            let b = g32.array("blk.0.ffn_up.weight").unwrap().to_vec().unwrap();
            assert!(same_bits(&a, &b), "{tag}: F32 conversion is not exact");
        }
    }
}

/// llama Q/K rows are stored permuted (`LlamaModel.permute`): stored row h*hd + 2i + j is
/// Hugging Face row h*hd + j*hd/2 + i, with the KV head count for k.
#[test]
fn llama_q_k_are_permuted() {
    let dir = make_dir("perm", HfArch::Llama, Dtype::F32, true);
    let out = dir.join("out.gguf");
    convert_hf_dir(&dir, &out, &opts(GgmlType::F32, HfArch::Llama)).unwrap();
    let g = Gguf::open(&out, Device::Cpu).unwrap();
    let w = rustmlx::nn::Weights::open_dir(&dir, Device::Cpu).unwrap();
    for (hf, gg, heads) in [("q_proj", "attn_q", H), ("k_proj", "attn_k", HKV), ("v_proj", "attn_v", 0)] {
        let a = w.get(&format!("model.layers.1.self_attn.{hf}.weight")).unwrap().to_vec().unwrap();
        let b = g.array(&format!("blk.1.{gg}.weight")).unwrap().to_vec().unwrap();
        let rows = a.len() / D;
        for r in 0..rows {
            let src = if heads == 0 {
                r
            } else {
                let (h, rem) = (r / HD, r % HD);
                h * HD + (rem % 2) * (HD / 2) + rem / 2
            };
            assert!(same_bits(&b[r * D..(r + 1) * D], &a[src * D..(src + 1) * D]), "{gg} row {r}");
        }
    }
}

#[test]
fn refusals() {
    let base = make_dir("refuse", HfArch::Qwen3, Dtype::F16, true);
    let try_cfg = |edit: &dyn Fn(&str) -> String, tag: &str| {
        let dir = tmp(tag);
        for e in std::fs::read_dir(&base).unwrap() {
            let p = e.unwrap().path();
            std::fs::copy(&p, dir.join(p.file_name().unwrap())).unwrap();
        }
        let cfg = std::fs::read_to_string(base.join("config.json")).unwrap();
        std::fs::write(dir.join("config.json"), edit(&cfg)).unwrap();
        let out = dir.join("out.gguf");
        let r = convert_hf_dir(&dir, &out, &opts(GgmlType::F16, HfArch::Qwen3));
        if r.is_err() {
            assert!(!out.exists(), "{tag}: partial output");
        }
        r.map(|_| ())
    };
    assert!(try_cfg(&|c| c.to_string(), "ok").is_ok());
    let e = try_cfg(&|c| c.replace("Qwen3ForCausalLM", "GemmaForCausalLM"), "arch").unwrap_err();
    assert!(matches!(e, Error::Unsupported(_)), "{e}");
    let e = try_cfg(&|c| c.replace("\"rope_theta\"", "\"rope_scaling\": {\"rope_type\": \"yarn\", \"factor\": 4.0}, \"rope_theta\""), "rope").unwrap_err();
    assert!(e.to_string().contains("RoPE scaling"), "{e}");
    let e = try_cfg(&|c| c.replace("\"head_dim\": 16, ", ""), "headdim").unwrap_err();
    assert!(e.to_string().contains("head_dim"), "{e}");
    let e = try_cfg(&|c| c.replace("\"num_key_value_heads\": 2, ", ""), "kvheads").unwrap_err();
    assert!(e.to_string().contains("num_key_value_heads"), "{e}");
    let e = try_cfg(&|c| c.replace("\"vocab_size\"", "\"num_experts\": 8, \"vocab_size\""), "moe").unwrap_err();
    assert!(e.to_string().contains("num_experts"), "{e}");
    // the fixture tokenizer's fingerprint is not the GGUF reference's: refused without an explicit pre
    let out = base.join("nopre.gguf");
    let e = convert_hf_dir(&base, &out, &ConvertOptions::new(GgmlType::F16)).unwrap_err();
    assert!(e.to_string().contains("fingerprint"), "{e}");
    let mut o = ConvertOptions::new(GgmlType::F16);
    o.pre_tokenizer = Some("gpt2".into());
    assert!(convert_hf_dir(&base, &out, &o).is_err());
    // an unknown tensor
    let dir = tmp("extra");
    for e in std::fs::read_dir(&base).unwrap() {
        let p = e.unwrap().path();
        if !p.to_string_lossy().contains("index") {
            std::fs::copy(&p, dir.join(p.file_name().unwrap())).unwrap();
        }
    }
    let x = Array::from_slice(&[1.0, 2.0], &[2], Device::Cpu).unwrap();
    rustmlx::safetensors::save(dir.join("model-extra.safetensors"), &[("model.visual.proj.weight", &x)], &[]).unwrap();
    let e = convert_hf_dir(&dir, &dir.join("o.gguf"), &opts(GgmlType::F16, HfArch::Qwen3)).unwrap_err();
    assert!(e.to_string().contains("model.visual.proj.weight"), "{e}");
}

/// Llama 3.1 `rope_scaling` `rope_type: "llama3"`: the file is the one without scaling plus the
/// reference's generated `rope_freqs.weight` (F32 `[head_dim / 2]`, first), whose bytes are
/// torch's (`tests/fixtures/llama3_rope_freqs.json`, head_dim 16); no RoPE key is added.
/// Incomplete, unknown or contradictory llama3 parameters, and llama3 on qwen, are refused.
#[test]
fn llama3_rope_scaling_writes_the_reference_rope_freqs() {
    let base = make_dir("llamathree", HfArch::Llama, Dtype::F16, false);
    let cfg = std::fs::read_to_string(base.join("config.json")).unwrap();
    // a fixed name: general.name otherwise comes from each directory's name
    let o = || ConvertOptions { name: Some("Llama31".into()), ..opts(GgmlType::F16, HfArch::Llama) };
    let scaling = r#""rope_scaling": {"factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0, "original_max_position_embeddings": 8192, "rope_type": "llama3"}, "rope_theta""#;
    let with = |rs: &str, tag: &str| {
        let dir = tmp(tag);
        for e in std::fs::read_dir(&base).unwrap() {
            let p = e.unwrap().path();
            if p.extension().is_some_and(|x| x != "gguf") {
                std::fs::copy(&p, dir.join(p.file_name().unwrap())).unwrap();
            }
        }
        std::fs::write(dir.join("config.json"), cfg.replace("\"rope_theta\"", rs)).unwrap();
        let out = dir.join("out.gguf");
        convert_hf_dir(&dir, &out, &o()).map(|_| (out, dir))
    };
    let plain = base.join("plain.gguf");
    convert_hf_dir(&base, &plain, &o()).unwrap();
    let (out, _out_dir) = with(scaling, "llamathree-scaled").unwrap();
    let (a, b) = (Gguf::open(&plain, Device::Cpu).unwrap(), Gguf::open(&out, Device::Cpu).unwrap());
    let rf = &b.tensors()[0];
    assert_eq!((rf.name.as_str(), rf.ty, rf.dims.as_slice()), ("rope_freqs.weight", GgmlType::F32, &[HD / 2][..]));
    let hex: String = b.raw_bytes("rope_freqs.weight").unwrap().iter().map(|x| format!("{x:02x}")).collect();
    assert_eq!(hex, "0000803f0000803f0000803f0000803f2e732c40000000410000004100000041");
    assert_eq!(b.tensors().len(), a.tensors().len() + 1);
    for t in a.tensors() {
        assert_eq!(a.raw_bytes(&t.name).unwrap(), b.raw_bytes(&t.name).unwrap(), "{}", t.name);
    }
    // only general.size_label can change (one more parameter count): here it does not
    assert_eq!(format!("{:?}", a.header().metadata), format!("{:?}", b.header().metadata));
    // `type` alone, as older configs write it, is the same
    let (legacy, _legacy_dir) = with(&scaling.replace("\"rope_type\"", "\"type\""), "llamathree-type").unwrap();
    assert_eq!(std::fs::read(&legacy).unwrap(), std::fs::read(&out).unwrap());
    for (tag, rs) in [
        ("nolow", scaling.replace("\"low_freq_factor\": 1.0, ", "")),
        ("extra", scaling.replace("\"factor\": 8.0", "\"factor\": 8.0, \"beta_fast\": 32")),
        ("inverted", scaling.replace("\"high_freq_factor\": 4.0", "\"high_freq_factor\": 0.5")),
        ("negative", scaling.replace("\"factor\": 8.0", "\"factor\": -8.0")),
        ("mixed", scaling.replace("\"rope_type\": \"llama3\"", "\"rope_type\": \"llama3\", \"type\": \"linear\"")),
        ("theta", scaling.replace("\"rope_type\"", "\"rope_theta\": 10000.0, \"rope_type\"")),
        ("both", scaling.replace("\"rope_scaling\"", "\"rope_parameters\": {\"rope_type\": \"default\"}, \"rope_scaling\"")),
    ] {
        let e = with(&rs, &format!("llamathree-{tag}")).unwrap_err();
        assert!(matches!(e, Error::Unsupported(_)), "{tag}: {e}");
    }
    let q = make_dir("qwenllamathree", HfArch::Qwen3, Dtype::F16, true);
    let qcfg = std::fs::read_to_string(q.join("config.json")).unwrap();
    std::fs::write(q.join("config.json"), qcfg.replace("\"rope_theta\"", scaling)).unwrap();
    let e = convert_hf_dir(&q, &q.join("o.gguf"), &opts(GgmlType::F16, HfArch::Qwen3)).unwrap_err();
    assert!(e.to_string().contains("RoPE scaling"), "{e}");
}

/// A converted Llama 3.1 GGUF loads: `rope_freqs.weight` becomes llama.cpp's per-frequency
/// divisors (`Scaling::FreqDivisors`). Its logits are bit-identical, on CPU and GPU, to the
/// directory's model with the same divisors, and GPU == CPU. Against the directory's own llama3
/// scaling (HF's formula in f64) they are not bit-exact in general: the converter rounds each
/// smoothed-band factor to f32 (torch), so those inverse frequencies differ by up to ~5e-7
/// relative. Over 300 positions here most logits differ in their low bits, by at most 2.3e-5 with
/// the largest |logit| 4.05; the test bounds it at 1e-4 of the largest |logit|.
#[test]
fn llama31_gguf_loads_with_rope_freqs() {
    let dir = make_dir("llamathreeload", HfArch::Llama, Dtype::F32, false);
    let cfg = std::fs::read_to_string(dir.join("config.json")).unwrap();
    let scaling = r#""rope_scaling": {"factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0, "original_max_position_embeddings": 8192, "rope_type": "llama3"}, "rope_theta""#;
    std::fs::write(dir.join("config.json"), cfg.replace("\"rope_theta\"", scaling)).unwrap();
    let out = dir.join("out.gguf");
    convert_hf_dir(&dir, &out, &opts(GgmlType::F32, HfArch::Llama)).unwrap();
    let divisors: Vec<f32> = Gguf::open(&out, Device::Cpu).unwrap().array("rope_freqs.weight").unwrap().to_vec().unwrap();
    let tokens: Vec<u32> = (0..300u32).map(|i| (i * 37 + 11) % V as u32).collect();
    let run = |m: &LlamaModel| -> Vec<f32> { m.forward(&tokens, &mut m.new_cache(), false).unwrap().to_vec().unwrap() };
    let mut gguf_logits = vec![];
    for dev in [Device::Cpu, Device::Gpu] {
        let g = Gguf::open(&out, dev).unwrap().load_model().unwrap();
        assert_eq!(g.config.rope_scaling, rustmlx::rope::Scaling::FreqDivisors { divisors: divisors.clone() });
        let lg = run(&g);
        let mut d = LlamaModel::load(&dir, dev).unwrap();
        let hf = run(&d);
        d.config.rope_scaling = rustmlx::rope::Scaling::FreqDivisors { divisors: divisors.clone() };
        assert!(same_bits(&run(&d), &lg), "{dev:?}: GGUF logits differ from the directory's with the same divisors");
        let maxa = hf.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
        let maxd = hf.iter().zip(&lg).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        assert!(maxd <= 1e-4 * maxa, "{dev:?}: max |diff| {maxd} vs llama3 scaling (max |logit| {maxa})");
        gguf_logits.push(lg);
    }
    assert!(same_bits(&gguf_logits[0], &gguf_logits[1]), "GGUF CPU != GPU");
    // another scaling on top of rope_freqs stays refused
    let g = Gguf::open(&out, Device::Cpu).unwrap();
    let mut md = g.header().metadata.clone();
    md.push(("llama.rope.scaling.type".into(), Value::String("linear".into())));
    md.push(("llama.rope.scaling.factor".into(), Value::F32(2.0)));
    let specs: Vec<_> = g.tensors().iter().map(|t| rustmlx::gguf_write::TensorSpec { name: t.name.clone(), ty: t.ty, dims: t.dims.clone() }).collect();
    let bad = dir.join("bad.gguf");
    let mut w = rustmlx::gguf_write::GgufWriter::new(std::fs::File::create(&bad).unwrap(), &md, specs).unwrap();
    for t in g.tensors() {
        w.write_tensor(&g.raw_bytes(&t.name).unwrap()).unwrap();
    }
    w.finish().unwrap();
    let e = Gguf::open(&bad, Device::Cpu).unwrap().load_model().err().unwrap();
    assert!(e.to_string().contains("RoPE scaling"), "{e}");
}

/// The fingerprint the reference converter computes (`get_vocab_base_pre`: SHA-256 of the ids
/// of its check text) on the fixture tokenizers, as Hugging Face `tokenizers` gives it
/// (measured with transformers 4.57.6): our tokenizer.json implementation reproduces it.
#[test]
fn pre_tokenizer_fingerprints_match_hugging_face() {
    for (f, want) in [
        ("tokenizer_llama3.json", "dfc6d2b9202037a5b1a49d746d34f5475c0148a4d9aa3fa8320a394c96daa449"),
        ("tokenizer_qwen.json", "4f1f70d45dc1949d03e707f9881f36be1b8b444f8a7567021449a0b9757476dc"),
    ] {
        let t = Tokenizer::from_file(fixtures().join(f)).unwrap();
        assert_eq!(pre_tokenizer_hash(&t).unwrap(), want, "{f}");
    }
}

/// The converter fingerprints the tokenizer as transformers 4.57.6 loads it (`AutoTokenizer`),
/// which rebuilds a top-level ByteLevel with tokenizer_config.json's `add_prefix_space` (default
/// false). So on the GPT-2-style fixture (top-level ByteLevel, `add_prefix_space: true`) the
/// check text's leading newline gets no prefix space unless the config also sets it. The hashes
/// are transformers 4.57.6's; `tokenizers` alone (and `Tokenizer::from_file`) gives the `true` one.
#[test]
fn converter_fingerprint_follows_transformers_add_prefix_space() {
    let (no_prefix, prefix) = (
        "6896732e34dbd48d39d81e93b4c8978b8f090a9277b6a2e5c675dfdf3cb6cd1f",
        "97993cc923bf05c01b831356d502eac2d7bcb9c6821425bdfe4320def9f375bc",
    );
    let gpt2 = Tokenizer::from_file(fixtures().join("tokenizer_gpt2.json")).unwrap();
    assert_eq!(pre_tokenizer_hash(&gpt2).unwrap(), prefix, "tokenizers keeps the tokenizer.json flag");
    for (i, (tok, config, want)) in [
        ("tokenizer_gpt2.json", None, no_prefix),
        ("tokenizer_gpt2.json", Some(r#"{"add_prefix_space": false}"#), no_prefix),
        ("tokenizer_gpt2.json", Some(r#"{"add_prefix_space": true}"#), prefix),
        ("tokenizer_gpt2.json", Some(r#"{"add_prefix_space": null}"#), prefix), // the rebuild fails: unchanged
        ("tokenizer_gpt2.json", Some(r#"{"tokenizer_class": "GPT2TokenizerFast"}"#), no_prefix),
        // a Sequence has no top-level flag: its nested ByteLevel keeps add_prefix_space true
        ("tokenizer_llama3_prefix.json", None, "e3339e62db1a7e34a1966b92d4150fccce3f4b6ed3e72a6d7058d8e1a158e54a"),
        ("tokenizer_qwen.json", Some(r#"{"add_prefix_space": true}"#), "4f1f70d45dc1949d03e707f9881f36be1b8b444f8a7567021449a0b9757476dc"),
    ]
    .into_iter()
    .enumerate()
    {
        let dir = tmp(&format!("fingerprint{i}"));
        std::fs::copy(fixtures().join(tok), dir.join("tokenizer.json")).unwrap();
        if let Some(c) = config {
            std::fs::write(dir.join("tokenizer_config.json"), c).unwrap();
        }
        assert_eq!(dir_pre_tokenizer_hash(&dir).unwrap(), want, "{tok} {config:?}");
    }
}

/// A `LlamaTokenizerFast` config (DeepSeek-R1-Distill-Qwen) makes transformers replace the
/// post-processor with a bos/eos template, so the converter's fingerprint covers the bos: the
/// hash equals that of the same tokenizer.json carrying the template explicitly. The class's
/// default `"<unk>"` token (not in the vocabulary) is refused.
#[test]
fn converter_fingerprint_follows_llama_tokenizer_fast_bos() {
    let tj = rustmlx::json::parse(&std::fs::read_to_string(fixtures().join("tokenizer_qwen.json")).unwrap()).unwrap();
    let tmpl = |single: &str, specials: &str| {
        let mut t = tj.clone();
        if let rustmlx::json::Json::Object(o) = &mut t {
            let pp = format!(r#"{{"type":"TemplateProcessing","single":[{single}],"pair":[],"special_tokens":{{{specials}}}}}"#);
            o.iter_mut().find(|(k, _)| k == "post_processor").unwrap().1 = rustmlx::json::parse(&pp).unwrap();
        }
        t.to_json()
    };
    let (a, bos, eos) = (
        r#"{"Sequence":{"id":"A","type_id":0}}"#,
        r#"{"SpecialToken":{"id":"<|im_start|>","type_id":0}}"#,
        r#"{"SpecialToken":{"id":"<|im_end|>","type_id":0}}"#,
    );
    let (sb, se) = (r#""<|im_start|>":{"id":"<|im_start|>","ids":[1],"tokens":["<|im_start|>"]}"#, r#""<|im_end|>":{"id":"<|im_end|>","ids":[2],"tokens":["<|im_end|>"]}"#);
    let cfg = |extra: &str| format!(r#"{{"tokenizer_class":"LlamaTokenizerFast","bos_token":"<|im_start|>","eos_token":{{"content":"<|im_end|>"}}{extra}}}"#);
    let hash = |i: usize, tok: String, config: Option<String>| {
        let dir = tmp(&format!("llamafast{i}"));
        std::fs::write(dir.join("tokenizer.json"), tok).unwrap();
        if let Some(c) = config {
            std::fs::write(dir.join("tokenizer_config.json"), c).unwrap();
        }
        dir_pre_tokenizer_hash(&dir)
    };
    let plain = hash(0, tj.to_json(), None).unwrap();
    for (i, (extra, single, specials)) in [
        (r#","unk_token":null"#, format!("{bos},{a}"), sb.to_string()),
        (r#","unk_token":"<|endoftext|>","add_bos_token":true"#, format!("{bos},{a}"), sb.to_string()),
        (r#","unk_token":null,"add_eos_token":true"#, format!("{bos},{a},{eos}"), format!("{sb},{se}")),
        (r#","unk_token":null,"add_bos_token":false,"add_eos_token":true"#, format!("{a},{eos}"), se.to_string()),
    ]
    .into_iter()
    .enumerate()
    {
        let want = hash(10 + i, tmpl(&single, &specials), None).unwrap();
        assert_ne!(want, plain);
        assert_eq!(hash(20 + i, tj.to_json(), Some(cfg(extra))).unwrap(), want, "{extra}");
    }
    // nothing to add: the tokenizer.json encoding
    assert_eq!(hash(30, tj.to_json(), Some(cfg(r#","unk_token":null,"add_bos_token":false"#))).unwrap(), plain);
    for (i, extra) in ["", r#","unk_token":"<unk>""#].into_iter().enumerate() {
        let e = hash(40 + i, tj.to_json(), Some(cfg(extra))).unwrap_err();
        assert!(e.to_string().contains("unk_token"), "{e}");
    }
}

/// The DeepSeek-R1-Distill-Qwen tokenizer (`RUSTMLX_DEEPSEEK_R1_QWEN_DIR`, any size) gets the
/// reference converter's `deepseek-r1-qwen` fingerprint (its table's hash, bos included).
#[test]
#[ignore = "needs RUSTMLX_DEEPSEEK_R1_QWEN_DIR (a DeepSeek-R1-Distill-Qwen checkpoint directory)"]
fn deepseek_r1_qwen_fingerprint_matches_the_reference_table() {
    let dir = PathBuf::from(std::env::var("RUSTMLX_DEEPSEEK_R1_QWEN_DIR").expect("RUSTMLX_DEEPSEEK_R1_QWEN_DIR"));
    assert_eq!(dir_pre_tokenizer_hash(&dir).unwrap(), "b3f499bb4255f8ca19fccd664443283318f2fd2414d5e0b040fbdd0cc195d6c5");
}

/// A real directory against the reference converter: `RUSTMLX_HF_DIR` (a supported checkpoint)
/// and `RUSTMLX_HF_GGUF_{F16,BF16,F32}` (any subset): the converter's outputs of it with that
/// `--outtype`, run on the same directory path (the name keys come from its last component, its
/// README.md model card and config.json's `_name_or_path`). Whole files must be byte-identical.
/// Also checks the
/// F16/BF16/F32-lossless one loads with logits bit-identical to the directory.
#[test]
#[ignore = "needs RUSTMLX_HF_DIR and RUSTMLX_HF_GGUF_* (reference converter outputs)"]
fn agrees_with_reference_converter() {
    let dir = PathBuf::from(std::env::var("RUSTMLX_HF_DIR").expect("RUSTMLX_HF_DIR"));
    let mut any = false;
    for (ot, env) in [(GgmlType::F16, "F16"), (GgmlType::BF16, "BF16"), (GgmlType::F32, "F32")] {
        let Ok(theirs) = std::env::var(format!("RUSTMLX_HF_GGUF_{env}")) else { continue };
        any = true;
        let out = TmpPath::new("rustmlx-hf2gguf-real", &format!("{env}.gguf"));
        convert_hf_dir(&dir, &out, &ConvertOptions::new(ot)).unwrap();
        let same = std::fs::read(&out).unwrap() == std::fs::read(&theirs).unwrap();
        println!("{env}: whole file identical to the reference converter: {same}");
        if !same {
            let (a, b) = (Gguf::open(&out, Device::Cpu).unwrap(), Gguf::open(&theirs, Device::Cpu).unwrap());
            for (k, v) in &a.header().metadata {
                if b.get(k) != Some(v) {
                    let line = format!("  key {k}: ours {v:?}");
                    println!("{}", line.chars().take(160).collect::<String>());
                }
            }
            for t in a.tensors() {
                if a.raw_bytes(&t.name).unwrap() != b.raw_bytes(&t.name).unwrap_or_default() {
                    println!("  tensor {} differs", t.name);
                }
            }
        }
        if ot == lossless_outtype(&dir).unwrap() {
            let (x, y) = (logits_dir(&dir, Device::Gpu), logits_gguf(&out, Device::Gpu));
            println!("{env}: logits bit-identical to the directory: {}", same_bits(&x, &y));
            assert!(same_bits(&x, &y));
        }
        let _ = std::fs::remove_file(&out);
        assert!(same, "{env}");
    }
    assert!(any, "set at least one RUSTMLX_HF_GGUF_*");
}

/// Review fix: converting into one of the input files (a memory-mapped shard) is refused and
/// leaves it intact.
#[test]
fn conversion_never_overwrites_an_input() {
    let dir = make_dir("self-out", HfArch::Qwen3, Dtype::F32, true);
    let shard = std::fs::read_dir(&dir).unwrap().filter_map(|e| e.ok().map(|e| e.path())).find(|p| p.extension().is_some_and(|e| e == "safetensors")).unwrap();
    let before = std::fs::read(&shard).unwrap();
    let r = convert_hf_dir(&dir, &shard, &opts(GgmlType::F16, HfArch::Qwen3));
    assert!(matches!(r, Err(Error::InvalidArgument(_))), "{:?}", r.err());
    assert_eq!(std::fs::read(&shard).unwrap(), before, "the shard was modified");
}
