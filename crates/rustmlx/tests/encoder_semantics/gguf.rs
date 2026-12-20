//! GGUF encoder loaders against the SafeTensors loaders on identical weights: the GGUF layout
//! is fixed by the converter (`ne` innermost first, so a GGUF `{a, b}` tensor reads as HF
//! `[b, a]`), never guessed from shapes.

use crate::host::{Tensors, temp_dir};
use rustmlx::encoder::EncoderModel;
use rustmlx::gguf::{GgmlType, Value};
use rustmlx::gguf_write::{GgufWriter, TensorSpec};
use rustmlx::Device;
use std::path::Path;

/// Write `(gguf_name, hf_name)` tensors from `t` as F32 (dims = HF shape reversed).
fn write_gguf(path: &Path, md: Vec<(&str, Value)>, t: &Tensors, names: &[(String, String)]) {
    let md: Vec<(String, Value)> = md.into_iter().map(|(k, v)| (k.to_string(), v)).collect();
    let specs = names
        .iter()
        .map(|(g, hf)| {
            let shape = &t.0.iter().find(|(n, ..)| n == hf).unwrap_or_else(|| panic!("{hf}")).2;
            TensorSpec { name: g.clone(), ty: GgmlType::F32, dims: shape.iter().rev().copied().collect() }
        })
        .collect();
    let f = std::io::BufWriter::new(std::fs::File::create(path).unwrap());
    let mut w = GgufWriter::new(f, &md, specs).unwrap();
    for (_, hf) in names {
        w.write_tensor(&t.get(hf).iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    }
    w.finish().unwrap();
}

fn max_diff(a: &EncoderModel, b: &EncoderModel, toks: &[u32]) -> f32 {
    let (x, y) = (a.forward(toks).unwrap().to_vec().unwrap(), b.forward(toks).unwrap().to_vec().unwrap());
    assert_eq!(x.len(), y.len());
    x.iter().zip(&y).map(|(p, q)| (p - q).abs()).fold(0.0, f32::max)
}

/// `attn_rel_b` is `{n_head, n_buckets}` in GGUF = HF `[buckets, heads]`; with heads == buckets
/// (flan-t5-xl, t5-3b: 32 / 32) a shape test cannot tell the layouts apart.
#[test]
fn t5_gguf_relative_bias_layout_with_heads_equal_buckets() {
    let (v, d, h, dkv, ff, nb) = (16, 16, 8, 2, 24, 8);
    let dir = temp_dir("t5-gguf");
    std::fs::write(
        dir.join("config.json"),
        format!(
            r#"{{"model_type": "t5", "d_model": {d}, "d_kv": {dkv}, "d_ff": {ff}, "num_layers": 1, "num_heads": {h},
                "vocab_size": {v}, "n_positions": 64, "layer_norm_epsilon": 1e-6,
                "relative_attention_num_buckets": {nb}, "feed_forward_proj": "relu"}}"#
        ),
    )
    .unwrap();
    let mut t = Tensors::default();
    let mut names = vec![];
    let mut add = |t: &mut Tensors, g: &str, hf: &str, s: &[usize], seed: u64, sc: f32| {
        t.push(hf, s, seed, sc);
        names.push((g.to_string(), hf.to_string()));
    };
    add(&mut t, "token_embd.weight", "encoder.embed_tokens.weight", &[v, d], 1, 0.5);
    add(&mut t, "enc.blk.0.attn_rel_b.weight", "encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight", &[nb, h], 2, 1.0);
    add(&mut t, "enc.output_norm.weight", "encoder.final_layer_norm.weight", &[d], 3, 1.0);
    let lp = "encoder.block.0.layer";
    add(&mut t, "enc.blk.0.attn_norm.weight", &format!("{lp}.0.layer_norm.weight"), &[d], 4, 1.0);
    add(&mut t, "enc.blk.0.attn_q.weight", &format!("{lp}.0.SelfAttention.q.weight"), &[h * dkv, d], 5, 0.4);
    add(&mut t, "enc.blk.0.attn_k.weight", &format!("{lp}.0.SelfAttention.k.weight"), &[h * dkv, d], 6, 0.4);
    add(&mut t, "enc.blk.0.attn_v.weight", &format!("{lp}.0.SelfAttention.v.weight"), &[h * dkv, d], 7, 0.4);
    add(&mut t, "enc.blk.0.attn_o.weight", &format!("{lp}.0.SelfAttention.o.weight"), &[d, h * dkv], 8, 0.4);
    add(&mut t, "enc.blk.0.ffn_norm.weight", &format!("{lp}.1.layer_norm.weight"), &[d], 9, 1.0);
    add(&mut t, "enc.blk.0.ffn_up.weight", &format!("{lp}.1.DenseReluDense.wi.weight"), &[ff, d], 10, 0.4);
    add(&mut t, "enc.blk.0.ffn_down.weight", &format!("{lp}.1.DenseReluDense.wo.weight"), &[d, ff], 11, 0.4);
    t.save(&dir);
    let u = |x: usize| Value::U32(x as u32);
    let gpath = dir.join("t5.gguf");
    write_gguf(
        &gpath,
        vec![
            ("general.architecture", Value::String("t5encoder".into())),
            ("t5encoder.embedding_length", u(d)),
            ("t5encoder.block_count", u(1)),
            ("t5encoder.attention.head_count", u(h)),
            ("t5encoder.attention.key_length", u(dkv)),
            ("t5encoder.feed_forward_length", u(ff)),
            ("t5encoder.context_length", u(64)),
            ("t5encoder.attention.layer_norm_rms_epsilon", Value::F32(1e-6)),
            ("t5encoder.attention.relative_buckets_count", u(nb)),
        ],
        &t,
        &names,
    );
    let st = EncoderModel::load(&dir, Device::Cpu).unwrap();
    let gg = EncoderModel::load(&gpath, Device::Cpu).unwrap();
    let diff = max_diff(&st, &gg, &[1, 3, 5, 7, 9, 11, 13]);
    assert!(diff <= 1e-6, "T5 GGUF vs SafeTensors: max |diff| {diff}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// Jina-BERT v2 GGUF: the converter writes `mlp.gated_layers` as one fused `ffn_up` (`{D, 2I}`,
/// GEGLU on the first half); older files split it into `ffn_gate` (first half) + `ffn_up`.
fn jina_gguf_case(split_ffn: bool) {
    let (v, d, h, ff) = (16, 16, 4, 24);
    let dir = temp_dir("jina-gguf");
    std::fs::write(
        dir.join("config.json"),
        format!(
            r#"{{"model_type": "bert", "position_embedding_type": "alibi", "feed_forward_type": "geglu",
                "hidden_size": {d}, "num_hidden_layers": 1, "num_attention_heads": {h}, "intermediate_size": {ff},
                "vocab_size": {v}, "type_vocab_size": 2, "layer_norm_eps": 1e-12, "hidden_act": "gelu_new"}}"#
        ),
    )
    .unwrap();
    let mut t = Tensors::default();
    let mut names: Vec<(String, String)> = vec![];
    let mut add = |t: &mut Tensors, g: &str, hf: &str, s: &[usize], seed: u64, sc: f32| {
        t.push(hf, s, seed, sc);
        names.push((g.to_string(), hf.to_string()));
    };
    add(&mut t, "token_embd.weight", "embeddings.word_embeddings.weight", &[v, d], 1, 0.5);
    add(&mut t, "token_types.weight", "embeddings.token_type_embeddings.weight", &[2, d], 2, 0.2);
    add(&mut t, "token_embd_norm.weight", "embeddings.LayerNorm.weight", &[d], 3, 1.0);
    add(&mut t, "token_embd_norm.bias", "embeddings.LayerNorm.bias", &[d], 4, 0.05);
    let lp = "encoder.layer.0";
    let mut seed = 10;
    for (g, hf, s) in [
        ("attn_q", "attention.self.query", vec![d, d]),
        ("attn_k", "attention.self.key", vec![d, d]),
        ("attn_v", "attention.self.value", vec![d, d]),
        ("attn_output", "attention.output.dense", vec![d, d]),
        ("attn_output_norm", "attention.output.LayerNorm", vec![d]),
        ("ffn_down", "mlp.wo", vec![d, ff]),
        ("layer_output_norm", "mlp.layernorm", vec![d]),
    ] {
        let sc = if s.len() == 1 { 1.0 } else { 0.4 };
        add(&mut t, &format!("blk.0.{g}.weight"), &format!("{lp}.{hf}.weight"), &s, seed, sc);
        add(&mut t, &format!("blk.0.{g}.bias"), &format!("{lp}.{hf}.bias"), &[s[0]], seed + 1, 0.05);
        seed += 2;
    }
    let gl = t.push(&format!("{lp}.mlp.gated_layers.weight"), &[2 * ff, d], 40, 0.6);
    if split_ffn {
        t.put("gate_half", &[ff, d], gl[..ff * d].to_vec());
        t.put("up_half", &[ff, d], gl[ff * d..].to_vec());
        names.push(("blk.0.ffn_gate.weight".into(), "gate_half".into()));
        names.push(("blk.0.ffn_up.weight".into(), "up_half".into()));
    } else {
        names.push(("blk.0.ffn_up.weight".into(), format!("{lp}.mlp.gated_layers.weight")));
    }
    let st_tensors = Tensors(t.0.iter().filter(|(n, ..)| !n.ends_with("_half")).cloned().collect());
    st_tensors.save(&dir);
    let u = |x: usize| Value::U32(x as u32);
    let a = "jina-bert-v2";
    let gpath = dir.join("jina.gguf");
    write_gguf(
        &gpath,
        vec![
            ("general.architecture", Value::String(a.into())),
            ("jina-bert-v2.embedding_length", u(d)),
            ("jina-bert-v2.block_count", u(1)),
            ("jina-bert-v2.attention.head_count", u(h)),
            ("jina-bert-v2.feed_forward_length", u(ff)),
            ("jina-bert-v2.context_length", u(64)),
            ("jina-bert-v2.attention.layer_norm_epsilon", Value::F32(1e-12)),
            ("jina-bert-v2.attention.causal", Value::Bool(false)),
            ("jina-bert-v2.pooling_type", u(1)),
            ("tokenizer.ggml.token_type_count", u(2)),
        ],
        &t,
        &names,
    );
    let st = EncoderModel::load(&dir, Device::Cpu).unwrap();
    let gg = EncoderModel::load(&gpath, Device::Cpu).unwrap();
    assert_eq!(gg.arch_name(), "jina-bert-v2");
    let diff = max_diff(&st, &gg, &[1, 3, 5, 7, 9, 2]);
    assert!(diff <= 1e-6, "Jina-v2 GGUF (split ffn = {split_ffn}) vs SafeTensors: max |diff| {diff}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn jina_v2_gguf_fused_ffn_matches_safetensors() {
    jina_gguf_case(false);
}

#[test]
fn jina_v2_gguf_split_ffn_matches_safetensors() {
    jina_gguf_case(true);
}
