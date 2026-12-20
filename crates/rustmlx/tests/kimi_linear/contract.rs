//! The loader's fail-closed contract: the committed tiny file rewritten with one thing wrong.

use super::{fixture, serial};
use rustmlx::gguf::{Gguf, Value};
use rustmlx::gguf_write::{GgufWriter, TensorSpec};
use rustmlx::{Device, Error};

#[path = "../support/tmp_path.rs"]
mod tmp_path;
use tmp_path::TmpPath;

const A: &str = "kimi-linear.";

/// `model.gguf` with its metadata edited by `md`, the tensors named in `drop` removed and `extra`
/// tensors (name, ggml dims, f32 data) appended.
fn rewrite(tag: &str, md: impl Fn(&mut Vec<(String, Value)>), drop: &[&str], extra: &[(&str, Vec<usize>, Vec<f32>)]) -> TmpPath {
    let src = Gguf::open(fixture("model.gguf"), Device::Cpu).unwrap();
    let mut meta = src.header().metadata.clone();
    md(&mut meta);
    let mut specs = vec![];
    let mut blobs = vec![];
    for t in src.tensors().iter().filter(|t| !drop.contains(&t.name.as_str())) {
        specs.push(TensorSpec { name: t.name.clone(), ty: t.ty, dims: t.dims.clone() });
        blobs.push(src.raw_bytes(&t.name).unwrap());
    }
    for (name, dims, data) in extra {
        specs.push(TensorSpec { name: (*name).into(), ty: rustmlx::gguf::GgmlType::F32, dims: dims.clone() });
        blobs.push(data.iter().flat_map(|x| x.to_le_bytes()).collect());
    }
    let mut buf = Vec::new();
    let mut w = GgufWriter::new(&mut buf, &meta, specs).unwrap();
    for b in &blobs {
        w.write_tensor(b).unwrap();
    }
    w.finish().unwrap();
    let p = TmpPath::new("rustmlx_kimi", &format!("{tag}.gguf"));
    std::fs::write(&p, &buf).unwrap();
    p
}

fn set(meta: &mut [(String, Value)], key: &str, v: Value) {
    meta.iter_mut().find(|(k, _)| k == &format!("{A}{key}")).unwrap().1 = v;
}

fn load_err(p: &TmpPath) -> Error {
    Gguf::open(p, Device::Cpu).unwrap().load_model().err().expect("the file must be refused")
}

#[test]
fn the_unmodified_fixture_loads_with_the_expected_schedule() {
    let _g = serial();
    let m = Gguf::open(fixture("model.gguf"), Device::Cpu).unwrap().load_model().unwrap();
    let g5 = m.glm5.as_ref().unwrap();
    use rustmlx::glm5::Glm5LayerKind::{Dsa, Kda};
    assert_eq!(g5.config.layer_types, vec![Kda, Kda, Kda, Dsa, Kda, Kda, Kda, Dsa]);
    assert!(g5.config.mla_nope && g5.config.hc_mult == 1 && g5.config.index_num_heads == 0);
}

#[test]
fn an_unknown_tensor_is_refused() {
    let _g = serial();
    let p = rewrite("unknown", |_| {}, &[], &[("blk.0.attn_qkv.weight", vec![4], vec![0.0; 4])]);
    assert!(matches!(load_err(&p), Error::Unsupported(m) if m.contains("attn_qkv")));
}

#[test]
fn a_missing_tensor_is_refused() {
    let _g = serial();
    let p = rewrite("missing", |_| {}, &["blk.1.ssm_dt.bias"], &[]);
    assert!(load_err(&p).to_string().contains("ssm_dt.bias"));
}

#[test]
fn the_layer_kinds_must_be_a_per_layer_array() {
    let _g = serial();
    let p = rewrite("scalar_kv", |m| set(m, "attention.head_count_kv", Value::U32(1)), &[], &[]);
    assert!(load_err(&p).to_string().contains("head_count_kv"));
    let p = rewrite("short_kv", |m| set(m, "attention.head_count_kv", Value::Array(rustmlx::gguf::ArrayValue::U32(vec![0, 1]))), &[], &[]);
    assert!(load_err(&p).to_string().contains("entries"));
}

#[test]
fn kda_geometry_keys_are_required() {
    let _g = serial();
    for key in ["kda.head_dim", "ssm.conv_kernel"] {
        let p = rewrite(key, |m| m.retain(|(k, _)| k != &format!("{A}{key}")), &[], &[]);
        assert!(load_err(&p).to_string().contains(key), "{key}");
    }
}

#[test]
fn softmax_routing_is_refused() {
    let _g = serial();
    let p = rewrite("softmax", |m| set(m, "expert_gating_func", Value::U32(1)), &[], &[]);
    assert!(matches!(load_err(&p), Error::Unsupported(m) if m.contains("expert_gating_func 1")));
}

#[test]
fn an_absent_gating_key_is_refused() {
    let _g = serial();
    let p = rewrite("no_gating", |m| m.retain(|(k, _)| k != &format!("{A}expert_gating_func")), &[], &[]);
    assert!(matches!(load_err(&p), Error::Format(m) if m.contains("expert_gating_func")));
}

#[test]
fn renormalisation_is_always_on_and_never_switched_off() {
    let _g = serial();
    let norm = |m: &rustmlx::nn::LlamaModel| m.config.moe.as_ref().unwrap().norm_topk_prob;
    let base = Gguf::open(fixture("model.gguf"), Device::Cpu).unwrap().load_model().unwrap();
    assert!(norm(&base), "the converter writes no expert_weights_norm and the reference renormalises");
    let key = format!("{A}expert_weights_norm");
    let on = rewrite("norm_on", |m| m.push((key.clone(), Value::Bool(true))), &[], &[]);
    assert!(norm(&Gguf::open(&on, Device::Cpu).unwrap().load_model().unwrap()));
    let off = rewrite("norm_off", |m| m.push((key.clone(), Value::Bool(false))), &[], &[]);
    assert!(matches!(load_err(&off), Error::Unsupported(m) if m.contains("expert_weights_norm")));
}

/// A KDA layer's conv weight with the taps on the wrong axis or the bias of the wrong size is refused.
#[test]
fn kda_conv_and_dt_bias_shapes_are_checked() {
    let _g = serial();
    let src = Gguf::open(fixture("model.gguf"), Device::Cpu).unwrap();
    let dims_of = |n: &str| src.tensors().iter().find(|t| t.name == n).unwrap().dims.clone();
    let conv = dims_of("blk.0.ssm_conv1d_q.weight");
    let n: usize = conv.iter().product();
    // ggml dims [K, 1, d, 1]: the same values as ggml [d, K] (array [K, d]) would load scrambled
    let (kk, d) = (conv[0], conv[2]);
    let drop = ["blk.0.ssm_conv1d_q.weight"];
    let p = rewrite("conv_t", |_| {}, &drop, &[("blk.0.ssm_conv1d_q.weight", vec![d, kk], vec![0.0; n])]);
    assert!(load_err(&p).to_string().contains("ssm_conv1d_q.weight has shape"));
    let p = rewrite("conv_small", |_| {}, &drop, &[("blk.0.ssm_conv1d_q.weight", vec![kk, d - 1], vec![0.0; kk * (d - 1)])]);
    assert!(load_err(&p).to_string().contains("ssm_conv1d_q.weight has shape"));
    let p = rewrite("dt_small", |_| {}, &["blk.0.ssm_dt.bias"], &[("blk.0.ssm_dt.bias", vec![d - 1], vec![0.0; d - 1])]);
    assert!(load_err(&p).to_string().contains("ssm_dt.bias has"));
}
