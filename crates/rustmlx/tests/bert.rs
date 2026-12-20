#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Bidirectional BERT (`bert`) & `nomic-bert` (`nomic_bert`) encoder and WordPiece tokenizer
//! integration tests (`docs/FP_CONTRACT_BERT.md`):
//! 1. WordPiece HF `tokenizer.json` + GGUF `VOCAB_TYPE_WPM` (`▁` phantom-space) parity,
//! 2. `erf_f32` / `gelu_erf_f32` accuracy, non-finite edge cases, and `0`-ULP `GPU == CPU`,
//! 3. `BertModel` (`bert` & `nomic-bert`) `0`-ULP `GPU == CPU`, SafeTensors == GGUF `F32` parity,
//!    `IQ3_XXS` / `IQ3_S` quantised GGUF, `Cls`/`Mean`/`Last`/`None` pooling, SentenceTransformers
//!    `1_Pooling` + `2_Dense`, Matryoshka truncation, L2 norm, and padded `embed_batch` invariance.

#[path = "support/tmp_path.rs"]
mod tmp_path;
use tmp_path::TmpPath;

use rustmlx::bert::{BertArch, BertModel, GeluKind, Pooling, erf_f32, gelu_erf_f32, l2_normalize_f32};
use rustmlx::gguf::{ArrayValue, GgmlType, Gguf, Value};
use rustmlx::gguf_write::{GgufWriter, TensorSpec};
use rustmlx::tokenizer::Tokenizer;
use rustmlx::{Array, Device, Error, json, safetensors};
use std::path::Path;

struct Rng(u64);
impl Rng {
    fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n)
            .map(|_| {
                let u = ((self.next_u32() >> 8) as f32) / ((1u32 << 24) as f32);
                (2.0 * u - 1.0) * scale
            })
            .collect()
    }
}

fn bits(a: &Array) -> Vec<u32> {
    a.to_bits().unwrap()
}

fn temp_dir(tag: &str) -> TmpPath {
    TmpPath::dir("rustmlx-bert", tag)
}

#[derive(Clone)]
struct GTensor {
    name: String,
    ty: GgmlType,
    dims: Vec<usize>,
    data: Vec<u8>,
}

fn gt_f32(name: &str, v: &[f32], shape: &[usize]) -> GTensor {
    assert_eq!(v.len(), shape.iter().product::<usize>(), "{name}");
    GTensor {
        name: name.into(),
        ty: GgmlType::F32,
        dims: shape.iter().rev().copied().collect(),
        data: v.iter().flat_map(|x| x.to_le_bytes()).collect(),
    }
}

fn write_gguf(path: &Path, md: &[(String, Value)], ts: &[GTensor]) {
    write_gguf_style(path, md, ts, false);
}

/// `padded`: every tensor info with 4 dims padded with 1s, as llama.cpp 1.2.0 writes them.
fn write_gguf_style(path: &Path, md: &[(String, Value)], ts: &[GTensor], padded: bool) {
    let specs = ts.iter().map(|t| TensorSpec { name: t.name.clone(), ty: t.ty, dims: t.dims.clone() }).collect();
    let f = std::io::BufWriter::new(std::fs::File::create(path).unwrap());
    let mut w = if padded { GgufWriter::new_padded(f, md, specs) } else { GgufWriter::new(f, md, specs) }.unwrap();
    for t in ts {
        w.write_tensor(&t.data).unwrap();
    }
    w.finish().unwrap();
}

#[test]
fn wordpiece_hf_json_and_gguf_phantom_space_agree() {
    // Vocabulary covering special tokens, whole words, greedy subword splits, punctuation, and CJK.
    let hf_tokens = [
        ("[PAD]", 3i32),
        ("[UNK]", 3),
        ("[CLS]", 3),
        ("[SEP]", 3),
        ("[MASK]", 3),
        ("hello", 1),
        ("world", 1),
        ("cafe", 1),
        ("naive", 1),
        ("un", 1),
        ("##aff", 1),
        ("##able", 1),
        ("play", 1),
        ("##ing", 1),
        (",", 1),
        ("!", 1),
        (".", 1),
        ("你", 1),
        ("好", 1),
    ];
    let vocab_entries: Vec<String> = hf_tokens
        .iter()
        .enumerate()
        .map(|(i, (t, _))| format!("\"{t}\": {i}"))
        .collect();
    let hf_json = format!(
        r###"{{
            "normalizer": {{
                "type": "BertNormalizer",
                "clean_text": true,
                "handle_chinese_chars": true,
                "strip_accents": null,
                "lowercase": true
            }},
            "pre_tokenizer": {{ "type": "BertPreTokenizer" }},
            "model": {{
                "type": "WordPiece",
                "unk_token": "[UNK]",
                "continuing_subword_prefix": "##",
                "max_input_chars_per_word": 20,
                "vocab": {{ {} }}
            }},
            "post_processor": {{
                "type": "TemplateProcessing",
                "single": [
                    {{ "SpecialToken": {{ "id": "[CLS]", "type_id": 0 }} }},
                    {{ "Sequence": {{ "id": "A", "type_id": 0 }} }},
                    {{ "SpecialToken": {{ "id": "[SEP]", "type_id": 0 }} }}
                ],
                "special_tokens": {{
                    "[CLS]": {{ "id": "[CLS]", "ids": [2], "tokens": ["[CLS]"] }},
                    "[SEP]": {{ "id": "[SEP]", "ids": [3], "tokens": ["[SEP]"] }}
                }}
            }},
            "decoder": {{ "type": "WordPiece", "prefix": "##", "cleanup": true }},
            "added_tokens": [
                {{ "id": 0, "content": "[PAD]", "special": true }},
                {{ "id": 1, "content": "[UNK]", "special": true }},
                {{ "id": 2, "content": "[CLS]", "special": true }},
                {{ "id": 3, "content": "[SEP]", "special": true }},
                {{ "id": 4, "content": "[MASK]", "special": true }}
            ]
        }}"###,
        vocab_entries.join(", ")
    );
    let tok_hf = Tokenizer::from_json(&json::parse(&hf_json).unwrap()).unwrap();

    // Build the GGUF reference's WPM representation (`▁` prefix on word starters, `##` stripped on
    // continuations, CONTROL tokens verbatim, and `tokenizer.ggml.seperator_token_id` typo key).
    let gguf_tokens: Vec<String> = hf_tokens
        .iter()
        .map(|&(t, ty)| {
            if ty == 3 {
                t.to_string()
            } else if let Some(rest) = t.strip_prefix("##") {
                rest.to_string()
            } else {
                format!("\u{2581}{t}")
            }
        })
        .collect();
    let gguf_types: Vec<i32> = hf_tokens.iter().map(|&(_, ty)| ty).collect();
    let md = vec![
        ("general.architecture".into(), Value::String("bert".into())),
        ("tokenizer.ggml.model".into(), Value::String("bert".into())),
        ("tokenizer.ggml.pre".into(), Value::String("bert-bge".into())),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(gguf_tokens))),
        ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(gguf_types))),
        ("tokenizer.ggml.bos_token_id".into(), Value::U32(2)),
        ("tokenizer.ggml.seperator_token_id".into(), Value::U32(3)),
        ("tokenizer.ggml.unknown_token_id".into(), Value::U32(1)),
        ("tokenizer.ggml.padding_token_id".into(), Value::U32(0)),
    ];
    let dir = temp_dir("wp-gguf");
    let gg_path = dir.join("wp.gguf");
    write_gguf(&gg_path, &md, &[gt_f32("token_embd.weight", &[0.0; 19 * 4], &[19, 4])]);
    let g = Gguf::open(&gg_path, Device::Cpu).unwrap();
    assert_eq!(Tokenizer::gguf_bos(g.header()).unwrap(), Some(2));
    let tok_gg = Tokenizer::from_gguf(&g).unwrap();

    // Exact parity across accents, CJK, greedy subword decomposition, punctuation, tabs/newlines,
    // control-char stripping (\x07 bell removed), and partial-match rollback ("unxyz" -> [UNK]).
    let sample = "Café\tnaïve, UNAFFABLE\x07 playing 你好world! unxyz";
    let want_ids = vec![
        2,  // [CLS]
        7,  // cafe
        8,  // naive
        14, // ,
        9, 10, 11, // un + ##aff + ##able
        12, 13, // play + ##ing
        17, 18, // 你 + 好
        6,  // world
        15, // !
        1,  // [UNK] ("unxyz" rolls back "un" and emits single [UNK])
        3,  // [SEP]
    ];
    assert_eq!(tok_hf.encode(sample, true).unwrap(), want_ids);
    assert_eq!(tok_gg.encode(sample, true).unwrap(), want_ids);
    assert_eq!(tok_hf.encode(sample, false).unwrap(), &want_ids[1..want_ids.len() - 1]);
    assert_eq!(tok_gg.encode(sample, false).unwrap(), &want_ids[1..want_ids.len() - 1]);

    // Over-long word (> max_input_chars_per_word = 20) emits [UNK] on HF WordPiece
    assert_eq!(tok_hf.encode(&"a".repeat(25), false).unwrap(), vec![1]);

    // Decode joins subwords and cleans punctuation spacing
    let round = tok_hf.encode("Hello, unaffable playing!", true).unwrap();
    assert_eq!(tok_hf.decode(&round, true).unwrap(), "hello, unaffable playing!");
    assert_eq!(tok_gg.decode(&round, true).unwrap(), "hello, unaffable playing!");
}

#[test]
fn erf_and_gelu_erf_are_accurate_and_bit_exact_across_streams() {
    // High-precision f64 reference erf(x) via power series (|x| <= 3) and erfc asymptotic/1.0 (|x| > 3).
    fn erf_ref(x: f64) -> f64 {
        if x.abs() >= 4.5 {
            return x.signum();
        }
        // erf(x) = (2 / sqrt(pi)) * exp(-x^2) * sum_{n=0}^60 (2^n x^(2n+1)) / (1*3*...*(2n+1))
        let mut term = x;
        let mut sum = term;
        let x2 = x * x;
        for n in 1..=80 {
            term *= (2.0 * x2) / (2 * n + 1) as f64;
            sum += term;
        }
        (2.0 / std::f64::consts::PI.sqrt()) * (-x2).exp() * sum
    }

    let mut xs: Vec<f32> = (-400..=400).map(|i| i as f32 * 0.015).collect();
    xs.extend([0.0, -0.0, 4.0, -4.0, 50.0, -50.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN]);

    let eg = erf_f32(&Array::from_slice(&xs, &[xs.len()], Device::Gpu).unwrap()).unwrap();
    let ec = erf_f32(&Array::from_slice(&xs, &[xs.len()], Device::Cpu).unwrap()).unwrap();
    assert_eq!(bits(&eg), bits(&ec), "erf_f32 GPU == CPU");

    let gg = gelu_erf_f32(&Array::from_slice(&xs, &[xs.len()], Device::Gpu).unwrap()).unwrap();
    let gc = gelu_erf_f32(&Array::from_slice(&xs, &[xs.len()], Device::Cpu).unwrap()).unwrap();
    assert_eq!(bits(&gg), bits(&gc), "gelu_erf_f32 GPU == CPU");

    let ev = eg.to_vec().unwrap();
    let gv = gg.to_vec().unwrap();
    for (i, &x) in xs.iter().enumerate() {
        if x.is_nan() {
            assert!(ev[i].is_nan() && gv[i].is_nan());
        } else if x == f32::INFINITY {
            assert_eq!(ev[i], 1.0);
            assert_eq!(gv[i], f32::INFINITY);
        } else if x == f32::NEG_INFINITY {
            assert_eq!(ev[i], -1.0);
            assert_eq!(gv[i], 0.0);
        } else {
            let want_e = erf_ref(x as f64) as f32;
            assert!((ev[i] - want_e).abs() <= 2.5e-7, "x={x}: got {}, want {want_e}", ev[i]);
            let want_g = (0.5 * (x as f64) * (1.0 + erf_ref((x as f64) * std::f64::consts::FRAC_1_SQRT_2))) as f32;
            assert!((gv[i] - want_g).abs() <= 1e-6, "gelu x={x}: got {}, want {want_g}", gv[i]);
        }
    }

    // All-zero L2 norm maps cleanly to all-zeros (never NaN)
    let z_gpu = l2_normalize_f32(&Array::from_slice(&[0.0f32; 8], &[2, 4], Device::Gpu).unwrap()).unwrap();
    let z_cpu = l2_normalize_f32(&Array::from_slice(&[0.0f32; 8], &[2, 4], Device::Cpu).unwrap()).unwrap();
    assert_eq!(bits(&z_gpu), bits(&z_cpu));
    assert_eq!(z_gpu.to_vec().unwrap(), vec![0.0f32; 8]);
}

#[test]
fn bert_safetensors_gguf_pooling_and_padded_batches_are_bit_exact() {
    const V: usize = 24;
    const D: usize = 32;
    const L: usize = 2;
    const H: usize = 4;
    const I: usize = 64;
    const MAX_POS: usize = 16;
    const OUT_D: usize = 24;

    let mut r = Rng(0x4245_5254_3030_3031);
    let word_w = r.vec(V * D, 0.1);
    let pos_w = r.vec(MAX_POS * D, 0.05);
    let tt_w = r.vec(2 * D, 0.05);
    let emb_ln_w: Vec<f32> = r.vec(D, 0.1).into_iter().map(|x| 1.0 + x).collect();
    let emb_ln_b = r.vec(D, 0.02);
    let dense2_w = r.vec(OUT_D * D, 0.1);

    let cfg_json = format!(
        r#"{{
            "architectures": ["BertModel"],
            "model_type": "bert",
            "hidden_size": {D},
            "num_hidden_layers": {L},
            "num_attention_heads": {H},
            "intermediate_size": {I},
            "vocab_size": {V},
            "max_position_embeddings": {MAX_POS},
            "type_vocab_size": 2,
            "layer_norm_eps": 1e-12,
            "hidden_act": "gelu_pytorch_tanh"
        }}"#
    );

    let mut st: Vec<(String, Array)> = vec![
        ("bert.embeddings.word_embeddings.weight".into(), Array::from_slice(&word_w, &[V, D], Device::Cpu).unwrap()),
        ("bert.embeddings.position_embeddings.weight".into(), Array::from_slice(&pos_w, &[MAX_POS, D], Device::Cpu).unwrap()),
        ("bert.embeddings.token_type_embeddings.weight".into(), Array::from_slice(&tt_w, &[2, D], Device::Cpu).unwrap()),
        ("bert.embeddings.LayerNorm.weight".into(), Array::from_slice(&emb_ln_w, &[D], Device::Cpu).unwrap()),
        ("bert.embeddings.LayerNorm.bias".into(), Array::from_slice(&emb_ln_b, &[D], Device::Cpu).unwrap()),
    ];
    let mut gg_sep = vec![
        gt_f32("token_embd.weight", &word_w, &[V, D]),
        gt_f32("position_embd.weight", &pos_w, &[MAX_POS, D]),
        gt_f32("token_types.weight", &tt_w, &[2, D]),
        gt_f32("token_embd_norm.weight", &emb_ln_w, &[D]),
        gt_f32("token_embd_norm.bias", &emb_ln_b, &[D]),
        gt_f32("dense_2.weight", &dense2_w, &[OUT_D, D]),
    ];
    let mut gg_fused = gg_sep.clone();

    for i in 0..L {
        let (wq, bq) = (r.vec(D * D, 0.1), r.vec(D, 0.02));
        let (wk, bk) = (r.vec(D * D, 0.1), r.vec(D, 0.02));
        let (wv, bv) = (r.vec(D * D, 0.1), r.vec(D, 0.02));
        let (wo, bo) = (r.vec(D * D, 0.1), r.vec(D, 0.02));
        let aln_w: Vec<f32> = r.vec(D, 0.1).into_iter().map(|x| 1.0 + x).collect();
        let aln_b = r.vec(D, 0.02);
        let (wu, bu) = (r.vec(I * D, 0.1), r.vec(I, 0.02));
        let (wd, bd) = (r.vec(D * I, 0.1), r.vec(D, 0.02));
        let lln_w: Vec<f32> = r.vec(D, 0.1).into_iter().map(|x| 1.0 + x).collect();
        let lln_b = r.vec(D, 0.02);

        let lp = format!("bert.encoder.layer.{i}");
        st.push((format!("{lp}.attention.self.query.weight"), Array::from_slice(&wq, &[D, D], Device::Cpu).unwrap()));
        st.push((format!("{lp}.attention.self.query.bias"), Array::from_slice(&bq, &[D], Device::Cpu).unwrap()));
        st.push((format!("{lp}.attention.self.key.weight"), Array::from_slice(&wk, &[D, D], Device::Cpu).unwrap()));
        st.push((format!("{lp}.attention.self.key.bias"), Array::from_slice(&bk, &[D], Device::Cpu).unwrap()));
        st.push((format!("{lp}.attention.self.value.weight"), Array::from_slice(&wv, &[D, D], Device::Cpu).unwrap()));
        st.push((format!("{lp}.attention.self.value.bias"), Array::from_slice(&bv, &[D], Device::Cpu).unwrap()));
        st.push((format!("{lp}.attention.output.dense.weight"), Array::from_slice(&wo, &[D, D], Device::Cpu).unwrap()));
        st.push((format!("{lp}.attention.output.dense.bias"), Array::from_slice(&bo, &[D], Device::Cpu).unwrap()));
        st.push((format!("{lp}.attention.output.LayerNorm.weight"), Array::from_slice(&aln_w, &[D], Device::Cpu).unwrap()));
        st.push((format!("{lp}.attention.output.LayerNorm.bias"), Array::from_slice(&aln_b, &[D], Device::Cpu).unwrap()));
        st.push((format!("{lp}.intermediate.dense.weight"), Array::from_slice(&wu, &[I, D], Device::Cpu).unwrap()));
        st.push((format!("{lp}.intermediate.dense.bias"), Array::from_slice(&bu, &[I], Device::Cpu).unwrap()));
        st.push((format!("{lp}.output.dense.weight"), Array::from_slice(&wd, &[D, I], Device::Cpu).unwrap()));
        st.push((format!("{lp}.output.dense.bias"), Array::from_slice(&bd, &[D], Device::Cpu).unwrap()));
        st.push((format!("{lp}.output.LayerNorm.weight"), Array::from_slice(&lln_w, &[D], Device::Cpu).unwrap()));
        st.push((format!("{lp}.output.LayerNorm.bias"), Array::from_slice(&lln_b, &[D], Device::Cpu).unwrap()));

        gg_sep.push(gt_f32(&format!("blk.{i}.attn_q.weight"), &wq, &[D, D]));
        gg_sep.push(gt_f32(&format!("blk.{i}.attn_q.bias"), &bq, &[D]));
        gg_sep.push(gt_f32(&format!("blk.{i}.attn_k.weight"), &wk, &[D, D]));
        gg_sep.push(gt_f32(&format!("blk.{i}.attn_k.bias"), &bk, &[D]));
        gg_sep.push(gt_f32(&format!("blk.{i}.attn_v.weight"), &wv, &[D, D]));
        gg_sep.push(gt_f32(&format!("blk.{i}.attn_v.bias"), &bv, &[D]));

        let mut wqkv = Vec::with_capacity(3 * D * D);
        wqkv.extend_from_slice(&wq);
        wqkv.extend_from_slice(&wk);
        wqkv.extend_from_slice(&wv);
        let mut bqkv = Vec::with_capacity(3 * D);
        bqkv.extend_from_slice(&bq);
        bqkv.extend_from_slice(&bk);
        bqkv.extend_from_slice(&bv);
        gg_fused.push(gt_f32(&format!("blk.{i}.attn_qkv.weight"), &wqkv, &[3 * D, D]));
        gg_fused.push(gt_f32(&format!("blk.{i}.attn_qkv.bias"), &bqkv, &[3 * D]));

        for gg in [&mut gg_sep, &mut gg_fused] {
            gg.push(gt_f32(&format!("blk.{i}.attn_output.weight"), &wo, &[D, D]));
            gg.push(gt_f32(&format!("blk.{i}.attn_output.bias"), &bo, &[D]));
            gg.push(gt_f32(&format!("blk.{i}.attn_output_norm.weight"), &aln_w, &[D]));
            gg.push(gt_f32(&format!("blk.{i}.attn_output_norm.bias"), &aln_b, &[D]));
            gg.push(gt_f32(&format!("blk.{i}.ffn_up.weight"), &wu, &[I, D]));
            gg.push(gt_f32(&format!("blk.{i}.ffn_up.bias"), &bu, &[I]));
            gg.push(gt_f32(&format!("blk.{i}.ffn_down.weight"), &wd, &[D, I]));
            gg.push(gt_f32(&format!("blk.{i}.ffn_down.bias"), &bd, &[D]));
            gg.push(gt_f32(&format!("blk.{i}.layer_output_norm.weight"), &lln_w, &[D]));
            gg.push(gt_f32(&format!("blk.{i}.layer_output_norm.bias"), &lln_b, &[D]));
        }
    }

    // Save SafeTensors directory with SentenceTransformers `modules.json`, `1_Pooling`, and `2_Dense`.
    let st_dir = temp_dir("bert-st");
    std::fs::write(st_dir.join("config.json"), &cfg_json).unwrap();
    std::fs::write(
        st_dir.join("modules.json"),
        r#"[
            {"idx":0,"name":"0","path":"","type":"sentence_transformers.models.Transformer"},
            {"idx":1,"name":"1","path":"1_Pooling","type":"sentence_transformers.models.Pooling"},
            {"idx":2,"name":"2","path":"2_Dense","type":"sentence_transformers.models.Dense"},
            {"idx":3,"name":"3","path":"","type":"sentence_transformers.models.Normalize"}
        ]"#,
    )
    .unwrap();
    std::fs::create_dir_all(st_dir.join("1_Pooling")).unwrap();
    std::fs::write(st_dir.join("1_Pooling/config.json"), r#"{"pooling_mode_mean_tokens": true}"#).unwrap();
    std::fs::create_dir_all(st_dir.join("2_Dense")).unwrap();
    std::fs::write(st_dir.join("2_Dense/config.json"), r#"{"activation_function": "torch.nn.modules.linear.Identity"}"#).unwrap();
    let d2_arr = Array::from_slice(&dense2_w, &[OUT_D, D], Device::Cpu).unwrap();
    safetensors::save(st_dir.join("2_Dense/model.safetensors"), &[("linear.weight", &d2_arr)], &[]).unwrap();
    let st_refs: Vec<(&str, &Array)> = st.iter().map(|(k, v)| (k.as_str(), v)).collect();
    safetensors::save(st_dir.join("model.safetensors"), &st_refs, &[]).unwrap();

    let md = vec![
        ("general.architecture".into(), Value::String("bert".into())),
        ("bert.embedding_length".into(), Value::U32(D as u32)),
        ("bert.block_count".into(), Value::U32(L as u32)),
        ("bert.attention.head_count".into(), Value::U32(H as u32)),
        ("bert.attention.layer_norm_epsilon".into(), Value::F32(1e-12)),
        ("bert.feed_forward_length".into(), Value::U32(I as u32)),
        ("bert.context_length".into(), Value::U32(MAX_POS as u32)),
        ("bert.pooling_type".into(), Value::U32(1)), // MEAN
        ("tokenizer.ggml.token_type_count".into(), Value::U32(2)),
    ];
    let gg_dir = temp_dir("bert-gguf");
    let p_sep = gg_dir.join("sep.gguf");
    let p_fused = gg_dir.join("fused.gguf");
    write_gguf(&p_sep, &md, &gg_sep);
    write_gguf(&p_fused, &md, &gg_fused);

    let seq = [2u32, 7, 11, 19, 3];
    let ms_gpu = BertModel::load(&st_dir, Device::Gpu).unwrap();
    let ms_cpu = BertModel::load(&st_dir, Device::Cpu).unwrap();
    assert_eq!(ms_gpu.config.arch, BertArch::Bert);
    assert_eq!(ms_gpu.config.default_pooling, Pooling::Mean);
    assert!(ms_gpu.config.normalize_by_default);
    assert_eq!(ms_gpu.embedding_dim(), OUT_D);

    let ref_hidden = bits(&ms_gpu.forward(&seq).unwrap());
    assert_eq!(ref_hidden, bits(&ms_cpu.forward(&seq).unwrap()), "BERT hidden GPU == CPU");

    let ref_emb = bits(&ms_gpu.embed(&seq, None, true).unwrap());
    assert_eq!(ref_emb, bits(&ms_cpu.embed(&seq, None, true).unwrap()), "BERT embed GPU == CPU");

    // Verify L2 norm is unit length and Matryoshka truncation slices before L2 norm
    let emb_vec = ms_gpu.embed(&seq, None, true).unwrap().to_vec().unwrap();
    let norm2: f32 = emb_vec.iter().map(|x| x * x).sum();
    assert!((norm2 - 1.0).abs() < 1e-6, "unit norm: {norm2}");
    let mrl_g = ms_gpu.embed_truncated(&seq, Some(Pooling::Cls), Some(12), true).unwrap();
    let mrl_c = ms_cpu.embed_truncated(&seq, Some(Pooling::Cls), Some(12), true).unwrap();
    assert_eq!(mrl_g.shape(), &[12]);
    assert_eq!(bits(&mrl_g), bits(&mrl_c), "Matryoshka GPU == CPU");

    // Exact 0-ULP parity across GGUF separate Q/K/V and GGUF fused QKV on both GPU and CPU!
    for p in [&p_sep, &p_fused] {
        for dev in [Device::Gpu, Device::Cpu] {
            let g = Gguf::open(p, dev).unwrap();
            let mg = BertModel::from_gguf(&g).unwrap();
            assert_eq!(ref_hidden, bits(&mg.forward(&seq).unwrap()), "BERT GGUF hidden {dev:?}");
            assert_eq!(ref_emb, bits(&mg.embed(&seq, None, true).unwrap()), "BERT GGUF embed {dev:?}");
        }
    }

    // One token type (XLM-R / RoBERTa, e.g. bge-m3): token_types [1, D] loads from a file that wrote
    // its real dims and from a padded (llama.cpp 1.2.0) one; type 0's row is the same, so the
    // hidden states are too.
    let mut gg_one = gg_sep.clone();
    let tt = gg_one.iter_mut().find(|t| t.name == "token_types.weight").unwrap();
    *tt = gt_f32("token_types.weight", &tt_w[..D], &[1, D]);
    let mut md_one = md.clone();
    *md_one.iter_mut().find(|(k, _)| k == "tokenizer.ggml.token_type_count").unwrap() = ("tokenizer.ggml.token_type_count".into(), Value::U32(1));
    for padded in [false, true] {
        let p = gg_dir.join(format!("one-type-{padded}.gguf"));
        write_gguf_style(&p, &md_one, &gg_one, padded);
        let g = Gguf::open(&p, Device::Cpu).unwrap();
        let mg = BertModel::from_gguf(&g).unwrap();
        assert_eq!(ref_hidden, bits(&mg.forward(&seq).unwrap()), "one token type, padded {padded}");
    }

    // Exact `erf` GELU mode (`with_gelu(GeluKind::Erf)`) is also 0-ULP GPU == CPU and close to Tanh GELU!
    let me_g = ms_gpu.with_gelu(GeluKind::Erf);
    let me_c = ms_cpu.with_gelu(GeluKind::Erf);
    let erf_emb = me_g.embed(&seq, None, true).unwrap();
    assert_eq!(bits(&erf_emb), bits(&me_c.embed(&seq, None, true).unwrap()), "BERT Erf GELU GPU == CPU");
    let dot: f32 = emb_vec.iter().zip(erf_emb.to_vec().unwrap()).map(|(a, b)| a * b).sum();
    assert!(dot > 0.999_99, "Erf vs Tanh GELU cosine similarity: {dot}");

    // Padded variable-length batch (`embed_batch`): GPU == CPU 0-ULP AND matches single-sequence `embed`!
    let s1: &[u32] = &[2, 7, 11, 19, 3];
    let s2: &[u32] = &[2, 9, 3];
    let s3: &[u32] = &[2, 4, 15, 3];
    for mode in [Pooling::Mean, Pooling::Cls, Pooling::Last] {
        let bg = me_g.embed_batch(&[s1, s2, s3], 0, Some(mode), true).unwrap();
        let bc = me_c.embed_batch(&[s1, s2, s3], 0, Some(mode), true).unwrap();
        assert_eq!(bits(&bg), bits(&bc), "embed_batch {mode:?} GPU == CPU");
        let rows = bg.to_vec().unwrap();
        for (bi, s) in [s1, s2, s3].into_iter().enumerate() {
            let single = me_g.embed(s, Some(mode), true).unwrap().to_vec().unwrap();
            let row = &rows[bi * OUT_D..(bi + 1) * OUT_D];
            let max_diff = row.iter().zip(&single).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_diff < 1e-6, "padded batch row {bi} ({mode:?}) drifted by {max_diff}");
        }
    }

    // Exceeding max_position_embeddings fails closed on absolute-position BERT
    assert!(matches!(me_g.forward(&[1u32; MAX_POS + 1]), Err(Error::InvalidArgument(_))));
}

#[test]
fn nomic_bert_safetensors_gguf_and_iq3_are_bit_exact() {
    // Use D = 256, I = 256 so IQ3_XXS and IQ3_S super-blocks run on nomic-bert GGUF as well!
    const V: usize = 24;
    const D: usize = 256;
    const L: usize = 2;
    const H: usize = 4; // head_dim = 64
    const I: usize = 256;

    let mut r = Rng(0x4e4f_4d49_4342_4552);
    let word_w = r.vec(V * D, 0.05);
    let tt_w = r.vec(2 * D, 0.02);
    let emb_ln_w: Vec<f32> = r.vec(D, 0.05).into_iter().map(|x| 1.0 + x).collect();
    let emb_ln_b = r.vec(D, 0.01);

    let cfg_json = format!(
        r#"{{
            "architectures": ["NomicBertModel"],
            "model_type": "nomic_bert",
            "n_embd": {D},
            "n_layer": {L},
            "n_head": {H},
            "n_inner": {I},
            "n_positions": 8192,
            "max_trained_positions": 2048,
            "vocab_size": {V},
            "type_vocab_size": 2,
            "layer_norm_epsilon": 1e-12,
            "activation_function": "swiglu",
            "hidden_act": "silu",
            "rotary_emb_base": 1000.0,
            "rotary_emb_fraction": 1.0,
            "rotary_emb_interleaved": false,
            "prenorm": false,
            "parallel_block": false,
            "causal": false
        }}"#
    );

    let mut st: Vec<(String, Array)> = vec![
        ("embeddings.word_embeddings.weight".into(), Array::from_slice(&word_w, &[V, D], Device::Cpu).unwrap()),
        ("embeddings.token_type_embeddings.weight".into(), Array::from_slice(&tt_w, &[2, D], Device::Cpu).unwrap()),
        ("emb_ln.weight".into(), Array::from_slice(&emb_ln_w, &[D], Device::Cpu).unwrap()),
        ("emb_ln.bias".into(), Array::from_slice(&emb_ln_b, &[D], Device::Cpu).unwrap()),
    ];
    let mut gg_f32 = vec![
        gt_f32("token_embd.weight", &word_w, &[V, D]),
        gt_f32("token_types.weight", &tt_w, &[2, D]),
        gt_f32("token_embd_norm.weight", &emb_ln_w, &[D]),
        gt_f32("token_embd_norm.bias", &emb_ln_b, &[D]),
    ];
    let mut gg_iq3 = gg_f32.clone();

    let iq3_blocks = |r: &mut Rng, nb: usize, bb: usize| -> Vec<u8> {
        let mut out = Vec::with_capacity(nb * bb);
        let d = (reference::dtype::Dtype::F16.store(0.002) as u16).to_le_bytes();
        for _ in 0..nb {
            out.extend_from_slice(&d);
            out.extend((0..bb - 2).map(|_| r.next_u32() as u8));
        }
        out
    };

    for i in 0..L {
        let wqkv = r.vec(3 * D * D, 0.05);
        let wo = r.vec(D * D, 0.05);
        let n1_w: Vec<f32> = r.vec(D, 0.05).into_iter().map(|x| 1.0 + x).collect();
        let n1_b = r.vec(D, 0.01);
        let fc11_up = r.vec(I * D, 0.05);
        let fc12_gate = r.vec(I * D, 0.05);
        let fc2_down = r.vec(D * I, 0.05);
        let n2_w: Vec<f32> = r.vec(D, 0.05).into_iter().map(|x| 1.0 + x).collect();
        let n2_b = r.vec(D, 0.01);

        let lp = format!("encoder.layers.{i}");
        st.push((format!("{lp}.attn.Wqkv.weight"), Array::from_slice(&wqkv, &[3 * D, D], Device::Cpu).unwrap()));
        st.push((format!("{lp}.attn.out_proj.weight"), Array::from_slice(&wo, &[D, D], Device::Cpu).unwrap()));
        st.push((format!("{lp}.norm1.weight"), Array::from_slice(&n1_w, &[D], Device::Cpu).unwrap()));
        st.push((format!("{lp}.norm1.bias"), Array::from_slice(&n1_b, &[D], Device::Cpu).unwrap()));
        st.push((format!("{lp}.mlp.fc11.weight"), Array::from_slice(&fc11_up, &[I, D], Device::Cpu).unwrap()));
        st.push((format!("{lp}.mlp.fc12.weight"), Array::from_slice(&fc12_gate, &[I, D], Device::Cpu).unwrap()));
        st.push((format!("{lp}.mlp.fc2.weight"), Array::from_slice(&fc2_down, &[D, I], Device::Cpu).unwrap()));
        st.push((format!("{lp}.norm2.weight"), Array::from_slice(&n2_w, &[D], Device::Cpu).unwrap()));
        st.push((format!("{lp}.norm2.bias"), Array::from_slice(&n2_b, &[D], Device::Cpu).unwrap()));

        gg_f32.push(gt_f32(&format!("blk.{i}.attn_qkv.weight"), &wqkv, &[3 * D, D]));
        gg_f32.push(gt_f32(&format!("blk.{i}.attn_output.weight"), &wo, &[D, D]));
        gg_f32.push(gt_f32(&format!("blk.{i}.attn_output_norm.weight"), &n1_w, &[D]));
        gg_f32.push(gt_f32(&format!("blk.{i}.attn_output_norm.bias"), &n1_b, &[D]));
        gg_f32.push(gt_f32(&format!("blk.{i}.ffn_up.weight"), &fc11_up, &[I, D]));
        gg_f32.push(gt_f32(&format!("blk.{i}.ffn_gate.weight"), &fc12_gate, &[I, D]));
        gg_f32.push(gt_f32(&format!("blk.{i}.ffn_down.weight"), &fc2_down, &[D, I]));
        gg_f32.push(gt_f32(&format!("blk.{i}.layer_output_norm.weight"), &n2_w, &[D]));
        gg_f32.push(gt_f32(&format!("blk.{i}.layer_output_norm.bias"), &n2_b, &[D]));

        gg_iq3.push(GTensor { name: format!("blk.{i}.attn_qkv.weight"), ty: GgmlType::IQ3_S, dims: vec![D, 3 * D], data: iq3_blocks(&mut r, 3 * D * (D / 256), 110) });
        gg_iq3.push(GTensor { name: format!("blk.{i}.attn_output.weight"), ty: GgmlType::IQ3_XXS, dims: vec![D, D], data: iq3_blocks(&mut r, D * (D / 256), 98) });
        gg_iq3.push(gt_f32(&format!("blk.{i}.attn_output_norm.weight"), &n1_w, &[D]));
        gg_iq3.push(gt_f32(&format!("blk.{i}.attn_output_norm.bias"), &n1_b, &[D]));
        gg_iq3.push(GTensor { name: format!("blk.{i}.ffn_up.weight"), ty: GgmlType::IQ3_S, dims: vec![D, I], data: iq3_blocks(&mut r, I * (D / 256), 110) });
        gg_iq3.push(GTensor { name: format!("blk.{i}.ffn_gate.weight"), ty: GgmlType::IQ3_XXS, dims: vec![D, I], data: iq3_blocks(&mut r, I * (D / 256), 98) });
        gg_iq3.push(GTensor { name: format!("blk.{i}.ffn_down.weight"), ty: GgmlType::IQ3_S, dims: vec![I, D], data: iq3_blocks(&mut r, D * (I / 256), 110) });
        gg_iq3.push(gt_f32(&format!("blk.{i}.layer_output_norm.weight"), &n2_w, &[D]));
        gg_iq3.push(gt_f32(&format!("blk.{i}.layer_output_norm.bias"), &n2_b, &[D]));
    }

    let st_dir = temp_dir("nomic-st");
    std::fs::write(st_dir.join("config.json"), &cfg_json).unwrap();
    let st_refs: Vec<(&str, &Array)> = st.iter().map(|(k, v)| (k.as_str(), v)).collect();
    safetensors::save(st_dir.join("model.safetensors"), &st_refs, &[]).unwrap();

    let md = vec![
        ("general.architecture".into(), Value::String("nomic-bert".into())),
        ("nomic-bert.embedding_length".into(), Value::U32(D as u32)),
        ("nomic-bert.block_count".into(), Value::U32(L as u32)),
        ("nomic-bert.attention.head_count".into(), Value::U32(H as u32)),
        ("nomic-bert.attention.layer_norm_epsilon".into(), Value::F32(1e-12)),
        ("nomic-bert.feed_forward_length".into(), Value::U32(I as u32)),
        ("nomic-bert.context_length".into(), Value::U32(8)),
        ("nomic-bert.rope.freq_base".into(), Value::F32(1000.0)),
        ("nomic-bert.pooling_type".into(), Value::U32(1)),
        ("tokenizer.ggml.token_type_count".into(), Value::U32(2)),
    ];
    let gg_dir = temp_dir("nomic-gguf");
    let p_f32 = gg_dir.join("nomic-f32.gguf");
    let p_iq3 = gg_dir.join("nomic-iq3.gguf");
    write_gguf(&p_f32, &md, &gg_f32);
    write_gguf(&p_iq3, &md, &gg_iq3);

    // Note: sequence length 10 > nomic-bert.context_length 8 is valid because RoPE has no fixed pos_embd!
    let seq = [2u32, 5, 9, 13, 17, 4, 8, 12, 16, 3];
    let ms_gpu = BertModel::load(&st_dir, Device::Gpu).unwrap();
    let ms_cpu = BertModel::load(&st_dir, Device::Cpu).unwrap();
    assert_eq!(ms_gpu.config.arch, BertArch::NomicBert);
    assert_eq!(ms_gpu.config.default_pooling, Pooling::Mean);
    let ref_emb = bits(&ms_gpu.embed(&seq, None, true).unwrap());
    assert_eq!(ref_emb, bits(&ms_cpu.embed(&seq, None, true).unwrap()), "nomic-bert SafeTensors GPU == CPU");

    for dev in [Device::Gpu, Device::Cpu] {
        let mg = BertModel::from_gguf(&Gguf::open(&p_f32, dev).unwrap()).unwrap();
        assert_eq!(ref_emb, bits(&mg.embed(&seq, None, true).unwrap()), "nomic-bert GGUF F32 == SafeTensors {dev:?}");
    }

    let iq_g = BertModel::from_gguf(&Gguf::open(&p_iq3, Device::Gpu).unwrap()).unwrap();
    let iq_c = BertModel::from_gguf(&Gguf::open(&p_iq3, Device::Cpu).unwrap()).unwrap();
    assert_eq!(
        bits(&iq_g.embed(&seq, None, true).unwrap()),
        bits(&iq_c.embed(&seq, None, true).unwrap()),
        "nomic-bert IQ3_XXS/IQ3_S GGUF GPU == CPU"
    );
}
