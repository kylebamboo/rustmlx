//! Quantising a Hugging Face safetensors directory straight from its shards
//! (`gguf_quantize::HfSource`, what `rustmlx quantize` does for a directory input) gives the same
//! file, byte for byte, as converting it losslessly to a GGUF file first and quantising that:
//! on synthetic dense llama (Q/K permutation; F16), Llama 3.1 (`rope_freqs.weight`), qwen2
//! (biases; BF16), qwen3 (mixed dtypes: F32), a Qwen3-MoE with transformers v5 fused 3-D experts,
//! Qwen3.5 hybrid and hybrid-MoE checkpoints, for K-quant mixes, pure and legacy types, imatrix
//! types and per-tensor overrides, at several thread counts. Also: the output may not be an
//! input shard, a conversion error midway removes the partial file and keeps an existing
//! output, and the CLI leaves no other file. docs/QUANTIZE_SAFETENSORS.md.
#![allow(clippy::unwrap_used, clippy::expect_used)]

#[path = "support/tmp_path.rs"]
mod tmp_path;
use tmp_path::TmpPath;

use reference::rng::Rng;
use rustmlx::gguf::GgmlType;
use rustmlx::gguf_quantize::{HfSource, PlanOverrides, QuantImatrix, QuantSource, QuantType, QuantizeOptions, quantize, quantize_gguf};
use rustmlx::hf_to_gguf::{ConvertOptions, convert_hf_dir, lossless_outtype};
use rustmlx::imatrix::{Imatrix, ImatrixEntry, ImatrixFormat};
use rustmlx::json::{self, Json};
use rustmlx::{Array, Device, Dtype, Error};
use std::path::{Path, PathBuf};

const D: usize = 256;
const V: usize = 704;

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn tmp(name: &str) -> TmpPath {
    TmpPath::dir("rustmlx-hfstream", name)
}

/// Tensors to save: name, shape, dtype, centre, half-width.
struct Tensors(Vec<(String, Vec<usize>, Dtype, f32, f32)>);

impl Tensors {
    fn add(&mut self, name: impl Into<String>, shape: &[usize], dt: Dtype, centre: f32, scale: f32) {
        self.0.push((name.into(), shape.to_vec(), dt, centre, scale));
    }

    /// Two shards (the second one first in tensor order) with an index, as the hub writes them.
    fn save(&self, dir: &Path, seed: u64) {
        let mut r = Rng::new(seed);
        let arrays: Vec<(String, Array)> = self
            .0
            .iter()
            .map(|(n, sh, dt, c, s)| {
                let v: Vec<f32> = (0..sh.iter().product()).map(|_| c + r.uniform(-s, *s)).collect();
                (n.clone(), Array::from_slice(&v, sh, Device::Cpu).unwrap().try_astype(*dt).unwrap())
            })
            .collect();
        let (a, b) = arrays.split_at(arrays.len() / 2);
        let save = |file: &str, t: &[(String, Array)]| {
            let v: Vec<(&str, &Array)> = t.iter().map(|(n, a)| (n.as_str(), a)).collect();
            rustmlx::safetensors::save(dir.join(file), &v, &[("format", "pt")]).unwrap();
        };
        save("model-00001-of-00002.safetensors", b);
        save("model-00002-of-00002.safetensors", a);
        let entry = |t: &[(String, Array)], f: &str| t.iter().map(|(n, _)| format!("{n:?}: \"{f}\"")).collect::<Vec<_>>();
        let mut wm = entry(b, "model-00001-of-00002.safetensors");
        wm.extend(entry(a, "model-00002-of-00002.safetensors"));
        std::fs::write(dir.join("model.safetensors.index.json"), format!("{{\"metadata\": {{}}, \"weight_map\": {{{}}}}}", wm.join(", "))).unwrap();
    }
}

fn write_tokenizer(dir: &Path, llama: bool) {
    if llama {
        std::fs::copy(fixtures().join("tokenizer_llama3.json"), dir.join("tokenizer.json")).unwrap();
        std::fs::write(dir.join("tokenizer_config.json"), r#"{"tokenizer_class": "PreTrainedTokenizerFast", "bos_token": "<|begin_of_text|>", "eos_token": "<|eot_id|>", "clean_up_tokenization_spaces": true}"#).unwrap();
        return;
    }
    let mut t = json::parse_bytes(&std::fs::read(fixtures().join("tokenizer_qwen.json")).unwrap()).unwrap();
    if let Json::Object(o) = &mut t
        && let Some((_, Json::Array(added))) = o.iter_mut().find(|(k, _)| k == "added_tokens")
    {
        added.retain(|a| a.get("content").and_then(Json::as_str) != Some("é"));
    }
    std::fs::write(dir.join("tokenizer.json"), t.to_json()).unwrap();
    std::fs::write(dir.join("tokenizer_config.json"), r#"{"add_bos_token": false, "bos_token": null, "eos_token": "<|im_end|>", "clean_up_tokenization_spaces": false}"#).unwrap();
}

/// The synthetic checkpoints.
#[derive(Copy, Clone, Debug, PartialEq)]
enum Kind {
    /// Llama, F16, untied: Q/K rows permuted.
    Llama,
    /// Llama 3.1 `rope_scaling` (`rope_freqs.weight` generated), BF16, tied.
    Llama31,
    /// Qwen2 with q/k/v biases, BF16, tied.
    Qwen2,
    /// Qwen3 with an F32 embedding among BF16 matrices: converted as F32.
    Qwen3Mixed,
    /// Qwen3-MoE, transformers v5 fused 3-D experts, BF16.
    Qwen3Moe,
    /// Qwen3.5 Gated DeltaNet hybrid, BF16 (with visual / MTP tensors to skip).
    Qwen35,
    /// Qwen3.5 hybrid MoE with a shared expert, BF16.
    Qwen35Moe,
}

impl Kind {
    fn pre(self) -> &'static str {
        match self {
            Kind::Llama | Kind::Llama31 => "llama-bpe",
            Kind::Qwen35 | Kind::Qwen35Moe => "qwen35",
            _ => "qwen2",
        }
    }

    fn is_moe(self) -> bool {
        matches!(self, Kind::Qwen3Moe | Kind::Qwen35Moe)
    }
}

/// Dense llama / qwen2 / qwen3: 2 layers, `D` wide, 4 heads of 64 (2 KV heads), FFN 256.
fn dense_dir(kind: Kind) -> TmpPath {
    dense_dir_with(kind, false)
}

/// [`dense_dir`], with `blk.1.ffn_down` all infinite when `poison`.
fn dense_dir_with(kind: Kind, poison: bool) -> TmpPath {
    let dir = tmp(&format!("{kind:?}").to_lowercase());
    let (f, h, hkv, hd) = (256, 4, 2, 64);
    let dt = if kind == Kind::Llama { Dtype::F16 } else { Dtype::BF16 };
    let mut t = Tensors(vec![]);
    t.add("model.embed_tokens.weight", &[V, D], if kind == Kind::Qwen3Mixed { Dtype::F32 } else { dt }, 0.0, 1.0);
    if kind == Kind::Llama {
        t.add("lm_head.weight", &[V, D], dt, 0.0, 0.2);
    }
    t.add("model.norm.weight", &[D], dt, 1.0, 0.3);
    for i in 0..2 {
        let p = format!("model.layers.{i}");
        t.add(format!("{p}.input_layernorm.weight"), &[D], dt, 1.0, 0.3);
        t.add(format!("{p}.post_attention_layernorm.weight"), &[D], dt, 1.0, 0.3);
        t.add(format!("{p}.self_attn.q_proj.weight"), &[h * hd, D], dt, 0.0, 0.2);
        t.add(format!("{p}.self_attn.k_proj.weight"), &[hkv * hd, D], dt, 0.0, 0.2);
        t.add(format!("{p}.self_attn.v_proj.weight"), &[hkv * hd, D], dt, 0.0, 0.2);
        t.add(format!("{p}.self_attn.o_proj.weight"), &[D, h * hd], dt, 0.0, 0.2);
        t.add(format!("{p}.mlp.gate_proj.weight"), &[f, D], dt, 0.0, 0.2);
        t.add(format!("{p}.mlp.up_proj.weight"), &[f, D], dt, 0.0, 0.2);
        t.add(format!("{p}.mlp.down_proj.weight"), &[D, f], dt, if poison && i == 1 { f32::INFINITY } else { 0.0 }, 0.2);
        if kind == Kind::Qwen2 {
            for (n, rows) in [("q", h * hd), ("k", hkv * hd), ("v", hkv * hd)] {
                t.add(format!("{p}.self_attn.{n}_proj.bias"), &[rows], dt, 0.0, 0.5);
            }
        }
        if kind == Kind::Qwen3Mixed {
            t.add(format!("{p}.self_attn.q_norm.weight"), &[hd], dt, 1.0, 0.3);
            t.add(format!("{p}.self_attn.k_norm.weight"), &[hd], dt, 1.0, 0.3);
        }
    }
    t.save(&dir, kind as u64 + 3);
    let (arch, mt) = match kind {
        Kind::Llama | Kind::Llama31 => ("LlamaForCausalLM", "llama"),
        Kind::Qwen2 => ("Qwen2ForCausalLM", "qwen2"),
        _ => ("Qwen3ForCausalLM", "qwen3"),
    };
    let head_dim = if kind == Kind::Qwen2 { String::new() } else { format!("\"head_dim\": {hd}, ") };
    let rope = if kind == Kind::Llama31 {
        r#""rope_scaling": {"factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0, "original_max_position_embeddings": 8192, "rope_type": "llama3"}, "#
    } else {
        ""
    };
    std::fs::write(
        dir.join("config.json"),
        format!(
            "{{\"architectures\": [\"{arch}\"], \"model_type\": \"{mt}\", \"hidden_size\": {D}, \"intermediate_size\": {f}, \"num_hidden_layers\": 2, \
             \"num_attention_heads\": {h}, \"num_key_value_heads\": {hkv}, {head_dim}\"max_position_embeddings\": 4096, \"rms_norm_eps\": 1e-05, \
             {rope}\"rope_theta\": 500000.0, \"vocab_size\": {V}, \"tie_word_embeddings\": {}, \"bos_token_id\": 0, \"eos_token_id\": 2}}",
            kind != Kind::Llama
        ),
    )
    .unwrap();
    write_tokenizer(&dir, matches!(kind, Kind::Llama | Kind::Llama31));
    std::fs::write(dir.join("generation_config.json"), r#"{"temperature": 0.6, "top_p": 0.9, "top_k": 40}"#).unwrap();
    dir
}

/// Qwen3-MoE / Qwen3.5 / Qwen3.5-MoE, BF16: 2 layers, `D` wide, 2 heads of 16 (1 KV head),
/// 4 experts of 256, a Gated DeltaNet layer 0 on the hybrids.
fn moe_hybrid_dir(kind: Kind) -> TmpPath {
    let dir = tmp(&format!("{kind:?}").to_lowercase());
    let (h, hkv, hd, e, im, f) = (2, 1, 16, 4, 256, 256);
    let (hk, hv, dk, dv, k) = (2, 4, 4, 4, 4);
    let c = 2 * hk * dk + hv * dv;
    let bf = Dtype::BF16;
    let hyb = matches!(kind, Kind::Qwen35 | Kind::Qwen35Moe);
    let pfx = if hyb { "model.language_model" } else { "model" };
    let norm_c = if hyb { 0.0 } else { 1.0 };
    let mut t = Tensors(vec![]);
    t.add(format!("{pfx}.embed_tokens.weight"), &[V, D], bf, 0.0, 0.2);
    t.add(format!("{pfx}.norm.weight"), &[D], bf, norm_c, 0.15);
    if hyb {
        t.add("model.visual.patch_embed.proj.weight", &[4, 3, 2, 2, 2], bf, 0.0, 0.1);
        t.add("mtp.fc.weight", &[D, D], bf, 0.0, 0.1);
    }
    for l in 0..2 {
        let lp = format!("{pfx}.layers.{l}");
        t.add(format!("{lp}.input_layernorm.weight"), &[D], bf, norm_c, 0.15);
        t.add(format!("{lp}.post_attention_layernorm.weight"), &[D], bf, norm_c, 0.15);
        if hyb && l == 0 {
            let la = format!("{lp}.linear_attn");
            t.add(format!("{la}.in_proj_qkv.weight"), &[c, D], bf, 0.0, 0.2);
            t.add(format!("{la}.in_proj_z.weight"), &[hv * dv, D], bf, 0.0, 0.2);
            t.add(format!("{la}.in_proj_b.weight"), &[hv, D], bf, 0.0, 0.2);
            t.add(format!("{la}.in_proj_a.weight"), &[hv, D], bf, 0.0, 0.2);
            t.add(format!("{la}.A_log"), &[hv], Dtype::F32, -0.6, 0.5);
            t.add(format!("{la}.dt_bias"), &[hv], bf, 0.0, 0.2);
            t.add(format!("{la}.conv1d.weight"), &[c, 1, k], bf, 0.0, 0.2);
            t.add(format!("{la}.norm.weight"), &[dv], Dtype::F32, 1.0, 0.15);
            t.add(format!("{la}.out_proj.weight"), &[D, hv * dv], bf, 0.0, 0.2);
        } else {
            let q_rows = h * hd * if hyb { 2 } else { 1 };
            t.add(format!("{lp}.self_attn.q_proj.weight"), &[q_rows, D], bf, 0.0, 0.2);
            t.add(format!("{lp}.self_attn.k_proj.weight"), &[hkv * hd, D], bf, 0.0, 0.2);
            t.add(format!("{lp}.self_attn.v_proj.weight"), &[hkv * hd, D], bf, 0.0, 0.2);
            t.add(format!("{lp}.self_attn.o_proj.weight"), &[D, h * hd], bf, 0.0, 0.2);
            t.add(format!("{lp}.self_attn.q_norm.weight"), &[hd], bf, norm_c, 0.15);
            t.add(format!("{lp}.self_attn.k_norm.weight"), &[hd], bf, norm_c, 0.15);
        }
        if kind.is_moe() {
            t.add(format!("{lp}.mlp.gate.weight"), &[e, D], bf, 0.0, 0.3);
            t.add(format!("{lp}.mlp.experts.gate_up_proj"), &[e, 2 * im, D], bf, 0.0, 0.2);
            t.add(format!("{lp}.mlp.experts.down_proj"), &[e, D, im], bf, 0.0, 0.2);
            if kind == Kind::Qwen35Moe {
                t.add(format!("{lp}.mlp.shared_expert.gate_proj.weight"), &[im, D], bf, 0.0, 0.2);
                t.add(format!("{lp}.mlp.shared_expert.up_proj.weight"), &[im, D], bf, 0.0, 0.2);
                t.add(format!("{lp}.mlp.shared_expert.down_proj.weight"), &[D, im], bf, 0.0, 0.2);
                t.add(format!("{lp}.mlp.shared_expert_gate.weight"), &[1, D], bf, 0.0, 0.2);
            }
        } else {
            t.add(format!("{lp}.mlp.gate_proj.weight"), &[f, D], bf, 0.0, 0.2);
            t.add(format!("{lp}.mlp.up_proj.weight"), &[f, D], bf, 0.0, 0.2);
            t.add(format!("{lp}.mlp.down_proj.weight"), &[D, f], bf, 0.0, 0.2);
        }
    }
    t.save(&dir, kind as u64 + 17);
    let common = format!("\"hidden_size\":{D},\"num_hidden_layers\":2,\"num_attention_heads\":{h},\"num_key_value_heads\":{hkv},\"head_dim\":{hd},\"vocab_size\":{V},\"rms_norm_eps\":1e-6");
    let moe = format!("\"num_experts\":{e},\"num_experts_per_tok\":2,\"moe_intermediate_size\":{im}");
    let linear = format!(
        "\"full_attention_interval\":2,\"layer_types\":[\"linear_attention\",\"full_attention\"],\"linear_conv_kernel_dim\":{k},\"linear_key_head_dim\":{dk},\
         \"linear_num_key_heads\":{hk},\"linear_num_value_heads\":{hv},\"linear_value_head_dim\":{dv},\
         \"rope_parameters\":{{\"rope_type\":\"default\",\"rope_theta\":10000.0,\"partial_rotary_factor\":0.5,\"mrope_section\":[1,1,2]}}"
    );
    let cfg = match kind {
        Kind::Qwen3Moe => format!(r#"{{"architectures":["Qwen3MoeForCausalLM"],"model_type":"qwen3_moe",{common},"rope_theta":10000.0,"tie_word_embeddings":true,{moe},"norm_topk_prob":true}}"#),
        Kind::Qwen35 => format!(
            r#"{{"architectures":["Qwen3_5ForConditionalGeneration"],"model_type":"qwen3_5","tie_word_embeddings":true,"text_config":{{"model_type":"qwen3_5_text",{common},"intermediate_size":{f},{linear}}}}}"#
        ),
        _ => format!(
            r#"{{"architectures":["Qwen3_5MoeForConditionalGeneration"],"model_type":"qwen3_5_moe","tie_word_embeddings":true,"text_config":{{"model_type":"qwen3_5_moe_text",{common},{moe},"shared_expert_intermediate_size":{im},{linear}}}}}"#
        ),
    };
    std::fs::write(dir.join("config.json"), cfg).unwrap();
    write_tokenizer(&dir, false);
    dir
}

fn make_dir(kind: Kind) -> TmpPath {
    if matches!(kind, Kind::Qwen3Moe | Kind::Qwen35 | Kind::Qwen35Moe) { moe_hybrid_dir(kind) } else { dense_dir(kind) }
}

/// The CLI's conversion options for `dir`: lossless output type, the kind's pre-tokenizer.
fn convert_opts(dir: &Path, kind: Kind) -> ConvertOptions {
    let mut o = ConvertOptions::new(lossless_outtype(dir).unwrap());
    o.pre_tokenizer = Some(kind.pre().into());
    o
}

/// An imatrix over `src`'s matrices (one importance vector per expert of a 3-D tensor), with
/// `blk.1.attn_k.weight` left out and no token embedding entry, as the imatrix tool records.
fn imatrix_for(src: &impl QuantSource, seed: u64) -> QuantImatrix {
    let mut r = Rng::new(seed);
    let mut entries = std::collections::BTreeMap::new();
    for t in src.tensors().iter().filter(|t| t.dims.len() >= 2 && t.name.ends_with(".weight") && t.name != "token_embd.weight" && t.name != "blk.1.attn_k.weight") {
        let n_mat = t.dims.get(2).copied().unwrap_or(1);
        let in_sum2 = (0..t.dims[0] * n_mat).map(|c| if c % 37 == 5 { 0.0 } else { r.uniform(0.0, 3.0) * r.uniform(0.0, 3.0) * 30.0 }).collect();
        entries.insert(t.name.clone(), ImatrixEntry { in_sum2, counts: vec![30; n_mat], in_sum: None });
    }
    let imatrix = Imatrix { format: ImatrixFormat::Gguf, entries, datasets: vec!["calib/wiki.txt".into()], chunk_count: 3, chunk_size: 10 };
    QuantImatrix { file_name: "synthetic-imatrix.gguf".into(), imatrix }
}

/// The runs compared on every checkpoint: target type, imatrix, overrides.
fn cases(kind: Kind) -> Vec<(QuantType, bool, PlanOverrides)> {
    let mut ov = PlanOverrides::default();
    ov.push_tensor_type("attn_v=q4_k").unwrap();
    ov.push_tensor_type("ffn_down=q5_0").unwrap();
    ov.output_tensor_type = Some(GgmlType::Q6_K);
    let mut v = vec![
        (QuantType::Q4KM, false, PlanOverrides::default()),
        (QuantType::Q3KS, false, PlanOverrides::default()),
        (QuantType::Q5K, false, PlanOverrides::default()),
        (QuantType::Q6K, false, PlanOverrides::default()),
        (QuantType::Q4_1, false, PlanOverrides::default()),
        (QuantType::IQ4XS, true, PlanOverrides::default()),
        (QuantType::Q2KS, true, PlanOverrides::default()),
        (QuantType::Q4KM, true, ov.clone()),
        (QuantType::Q8_0, false, ov),
    ];
    if kind.is_moe() {
        v.push((QuantType::MXFP4MoE, false, PlanOverrides::default()));
    }
    v
}

#[test]
fn streaming_from_safetensors_matches_converting_first_byte_for_byte() {
    let kinds = [Kind::Llama, Kind::Llama31, Kind::Qwen2, Kind::Qwen3Mixed, Kind::Qwen3Moe, Kind::Qwen35, Kind::Qwen35Moe];
    for kind in kinds {
        let dir = make_dir(kind);
        let opts = convert_opts(&dir, kind);
        let want_ot = match kind {
            Kind::Llama => GgmlType::F16,
            Kind::Qwen3Mixed => GgmlType::F32,
            _ => GgmlType::BF16,
        };
        assert_eq!(opts.outtype, want_ot, "{kind:?}");
        // the two-step path: a lossless GGUF on disk, quantised
        let out = tmp(&format!("{kind:?}-out"));
        let converted = out.join("converted.gguf");
        convert_hf_dir(&dir, &converted, &opts).unwrap();
        let src = HfSource::open(&dir, &opts).unwrap();
        let im = imatrix_for(&src, kind as u64 + 101);
        if kind == Kind::Llama31 {
            assert_eq!(src.tensors()[0].name, "rope_freqs.weight");
        }
        for (n, (qt, with_im, ov)) in cases(kind).into_iter().enumerate() {
            let imatrix = with_im.then(|| im.clone());
            let qo = |threads| QuantizeOptions { threads, imatrix: imatrix.clone(), overrides: ov.clone() };
            let (a, b, c) = (out.join(format!("{n}-two-step.gguf")), out.join(format!("{n}-stream.gguf")), out.join(format!("{n}-stream-t1.gguf")));
            let ra = quantize_gguf(&converted, &a, qt, &qo(3)).unwrap();
            let rb = quantize(&src, &b, qt, &qo(3)).unwrap();
            let rc = quantize(&src, &c, qt, &qo(1)).unwrap();
            let what = format!("{kind:?} {qt:?} imatrix {with_im} overrides {}", ov.tensor_types.len());
            assert_eq!(ra, rb, "{what}: reports");
            assert_eq!(rb, rc, "{what}: reports, 1 thread");
            let bytes = std::fs::read(&a).unwrap();
            assert!(bytes == std::fs::read(&b).unwrap(), "{what}: streamed file differs from the two-step file");
            assert!(bytes == std::fs::read(&c).unwrap(), "{what}: 1-thread streamed file differs");
            // something was quantised (and with the imatrix when given)
            assert!(rb.iter().any(|r| r.from != r.to), "{what}");
            assert_eq!(rb.iter().any(|r| r.imatrix), with_im && qt != QuantType::Q8_0, "{what}");
            for p in [a, b, c] {
                std::fs::remove_file(p).unwrap();
            }
        }
    }
}

#[test]
fn streaming_refuses_an_input_as_output_and_cleans_up_on_error() {
    let kind = Kind::Qwen2;
    let dir = make_dir(kind);
    let src = HfSource::open(&dir, &convert_opts(&dir, kind)).unwrap();
    let qo = QuantizeOptions { threads: 2, ..Default::default() };
    // every shard and the JSON inputs are refused, and left as they were
    for name in ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors", "config.json", "tokenizer.json"] {
        let p = dir.join(name);
        let before = std::fs::read(&p).unwrap();
        let r = quantize(&src, &p, QuantType::Q4KM, &qo);
        assert!(matches!(r, Err(Error::InvalidArgument(_))), "{name}: {:?}", r.err());
        assert_eq!(std::fs::read(&p).unwrap(), before, "{name} was modified");
    }
    // a non-finite weight is found while streaming (the plan does not read tensor data): the
    // partial output is removed
    let bad = dense_dir_with(Kind::Qwen2, true);
    let src = HfSource::open(&bad, &convert_opts(&bad, kind)).unwrap();
    let out_dir = tmp("bad-out");
    let out = out_dir.join("q.gguf");
    let e = quantize(&src, &out, QuantType::Q4KM, &qo).unwrap_err();
    assert!(e.to_string().contains("non-finite"), "{e}");
    let listing = || std::fs::read_dir(&*out_dir).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect::<Vec<_>>();
    assert!(listing().is_empty(), "the partial output was left behind: {:?}", listing());
    // an existing output survives the failure byte for byte (it is replaced only on success)
    let good = dir.join("good.gguf");
    quantize(&HfSource::open(&dir, &convert_opts(&dir, kind)).unwrap(), &good, QuantType::Q4KM, &qo).unwrap();
    let good_bytes = std::fs::read(&good).unwrap();
    std::fs::copy(&good, &out).unwrap();
    let e = quantize(&src, &out, QuantType::Q4KM, &qo).unwrap_err();
    assert!(e.to_string().contains("non-finite"), "{e}");
    assert!(std::fs::read(&out).unwrap() == good_bytes, "the existing output was destroyed");
    assert_eq!(listing(), ["q.gguf"]);
    // a successful run replaces it; files that only look like partial files are left alone
    // (stale partial files of exited processes: gguf_write::replace's unit tests)
    std::fs::write(out_dir.join("q.gguf.partial-1"), b"junk").unwrap();
    std::fs::write(&out, b"old output").unwrap();
    quantize(&HfSource::open(&dir, &convert_opts(&dir, kind)).unwrap(), &out, QuantType::Q4KM, &qo).unwrap();
    assert!(std::fs::read(&out).unwrap() == good_bytes, "the output was not replaced");
    let mut l = listing();
    l.sort();
    assert_eq!(l, ["q.gguf", "q.gguf.partial-1"]);
}

/// `rustmlx quantize` on a directory: the bytes of the library's stream, no other file written
/// next to the output, and an input shard refused as the output.
#[test]
fn cli_quantises_a_directory_without_an_intermediate_file() {
    let kind = Kind::Qwen3Moe;
    let dir = make_dir(kind);
    let out_dir = tmp("cli-out");
    let out = out_dir.join("q.gguf");
    let run = |output: &Path| {
        std::process::Command::new(env!("CARGO_BIN_EXE_rustmlx"))
            .args(["quantize", "--type", "q4_k_m", "--threads", "2", "--pre", kind.pre(), "--input"])
            .arg(&*dir)
            .arg("--output")
            .arg(output)
            .output()
            .unwrap()
    };
    let r = run(&out);
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    let files: Vec<_> = std::fs::read_dir(&*out_dir).unwrap().map(|e| e.unwrap().file_name()).collect();
    assert_eq!(files, ["q.gguf"]);
    let lib = out_dir.join("lib.gguf");
    let src = HfSource::open(&dir, &convert_opts(&dir, kind)).unwrap();
    quantize(&src, &lib, QuantType::Q4KM, &QuantizeOptions::default()).unwrap();
    assert!(std::fs::read(&out).unwrap() == std::fs::read(&lib).unwrap());
    let shard = dir.join("model-00001-of-00002.safetensors");
    let before = std::fs::read(&shard).unwrap();
    let r = run(&shard);
    assert!(!r.status.success());
    assert!(String::from_utf8_lossy(&r.stderr).contains("input file"), "{}", String::from_utf8_lossy(&r.stderr));
    assert_eq!(std::fs::read(&shard).unwrap(), before, "the shard was modified");
}

/// The quantiser reads each tensor once and drops its resident file pages afterwards, so the
/// resident set of a large model does not grow with the file (`Gguf::released_bytes`).
#[test]
fn quantising_a_gguf_releases_each_tensors_file_pages() {
    let kind = Kind::Qwen2;
    let dir = make_dir(kind);
    let out = tmp("release-out");
    let converted = out.join("converted.gguf");
    convert_hf_dir(&dir, &converted, &convert_opts(&dir, kind)).unwrap();
    let g = rustmlx::gguf::Gguf::open(&converted, Device::Cpu).unwrap();
    assert_eq!(g.released_bytes(), 0);
    quantize(&g, &out.join("q.gguf"), QuantType::Q4KM, &QuantizeOptions::default()).unwrap();
    let total: usize = g.tensors().iter().map(|t| t.nbytes).sum();
    assert_eq!(g.released_bytes(), total);
}

/// The float path (`--type f16|bf16|f32` on a directory, `convert_hf_dir`) writes beside the
/// output too: a conversion that fails midway keeps an existing output byte for byte and leaves
/// no partial file; a successful one replaces the output.
#[test]
fn a_failing_float_conversion_keeps_the_existing_output() {
    let kind = Kind::Qwen2;
    let (dir, bad) = (dense_dir(kind), dense_dir_with(kind, true));
    let out_dir = tmp("float-out");
    let out = out_dir.join("f16.gguf");
    let listing = || std::fs::read_dir(&*out_dir).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect::<Vec<_>>();
    let mut o = convert_opts(&dir, kind);
    o.outtype = GgmlType::F16;
    std::fs::write(&out, b"old output").unwrap();
    convert_hf_dir(&dir, &out, &o).unwrap();
    let good = std::fs::read(&out).unwrap();
    assert!(good.starts_with(b"GGUF"), "the output was not replaced");
    let e = convert_hf_dir(&bad, &out, &o).unwrap_err();
    assert!(e.to_string().contains("non-finite"), "{e}");
    assert!(std::fs::read(&out).unwrap() == good, "the existing output was destroyed");
    assert_eq!(listing(), ["f16.gguf"]);
    // the CLI's float path likewise
    let r = std::process::Command::new(env!("CARGO_BIN_EXE_rustmlx"))
        .args(["quantize", "--type", "f16", "--pre", kind.pre(), "--input"])
        .arg(&*bad)
        .arg("--output")
        .arg(&out)
        .output()
        .unwrap();
    assert!(!r.status.success());
    assert!(std::fs::read(&out).unwrap() == good, "the CLI destroyed the existing output");
    assert_eq!(listing(), ["f16.gguf"]);
}

/// A bad `--output` is refused before the model is read (here the input has no config.json, so
/// any reading would fail differently): an existing directory, a path ending in '/', a read-only
/// file (left as it was). A symlinked output has its target replaced and stays a link; a long
/// output name works.
#[test]
fn outputs_are_checked_first_and_links_and_long_names_work() {
    use std::os::unix::fs::PermissionsExt;
    let empty = tmp("no-config");
    let d = tmp("outputs");
    std::fs::create_dir(d.join("sub")).unwrap();
    let ro = d.join("ro.gguf");
    std::fs::write(&ro, b"keep").unwrap();
    std::fs::set_permissions(&ro, std::fs::Permissions::from_mode(0o444)).unwrap();
    let cli = |ty: &str, input: &Path, output: &Path| {
        let r = std::process::Command::new(env!("CARGO_BIN_EXE_rustmlx")).args(["quantize", "--type", ty, "--input"]).arg(input).arg("--output").arg(output).output().unwrap();
        (r.status.success(), String::from_utf8_lossy(&r.stderr).into_owned())
    };
    for out in [d.join("sub"), PathBuf::from(format!("{}/", d.join("new.gguf").display())), ro.clone()] {
        let e = convert_hf_dir(&empty, &out, &ConvertOptions::new(GgmlType::F16)).unwrap_err().to_string();
        assert!(!e.contains("config.json"), "{}: read the model first: {e}", out.display());
        for ty in ["f16", "q4_k_m"] {
            let (ok, err) = cli(ty, &empty, &out);
            assert!(!ok && !err.contains("config.json"), "{ty} {}: {err}", out.display());
        }
    }
    assert_eq!(std::fs::read(&ro).unwrap(), b"keep");
    // a symlinked output: the target is replaced, the link kept
    let kind = Kind::Qwen2;
    let dir = make_dir(kind);
    let target = d.join("real.gguf");
    std::fs::write(&target, b"old").unwrap();
    std::os::unix::fs::symlink(&target, d.join("link.gguf")).unwrap();
    let src = HfSource::open(&dir, &convert_opts(&dir, kind)).unwrap();
    let qo = QuantizeOptions { threads: 2, ..Default::default() };
    quantize(&src, &d.join("link.gguf"), QuantType::Q4KM, &qo).unwrap();
    assert!(std::fs::symlink_metadata(d.join("link.gguf")).unwrap().file_type().is_symlink());
    let q = std::fs::read(&target).unwrap();
    assert!(q.starts_with(b"GGUF"));
    // a 255-byte output name (the old in-place write took it; a suffixed partial name would not fit)
    let long = d.join("q".repeat(250) + ".gguf");
    quantize(&src, &long, QuantType::Q4KM, &qo).unwrap();
    assert!(std::fs::read(&long).unwrap() == q);
}

/// Two runs quantising to the same output at once each write their own partial file: the output
/// is then exactly one of the two complete files (the last rename wins), never a mix.
#[test]
fn concurrent_runs_to_one_output_leave_one_complete_file() {
    let kind = Kind::Qwen3Moe;
    let dir = make_dir(kind);
    let src = HfSource::open(&dir, &convert_opts(&dir, kind)).unwrap();
    let d = tmp("concurrent");
    let (want_a, want_b) = (d.join("a.gguf"), d.join("b.gguf"));
    let qo = |threads| QuantizeOptions { threads, ..Default::default() };
    quantize(&src, &want_a, QuantType::Q4KM, &qo(2)).unwrap();
    quantize(&src, &want_b, QuantType::Q8_0, &qo(2)).unwrap();
    let (a, b) = (std::fs::read(&want_a).unwrap(), std::fs::read(&want_b).unwrap());
    let out = d.join("out.gguf");
    for _ in 0..3 {
        std::thread::scope(|s| {
            let run = |qt| {
                let (dir, out) = (&dir, &out);
                move || quantize(&HfSource::open(dir, &convert_opts(dir, kind)).unwrap(), out, qt, &qo(1))
            };
            let h1 = s.spawn(run(QuantType::Q4KM));
            let h2 = s.spawn(run(QuantType::Q8_0));
            h1.join().unwrap().unwrap();
            h2.join().unwrap().unwrap();
        });
        let got = std::fs::read(&out).unwrap();
        assert!(got == a || got == b, "a mixed or partial file ({} bytes)", got.len());
        let mut files: Vec<_> = std::fs::read_dir(&*d).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
        files.sort();
        assert_eq!(files, ["a.gguf", "b.gguf", "out.gguf"]);
    }
}
