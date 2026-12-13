//! Loader errors: unsupported MoE and hybrid variants are refused by name, malformed
//! configurations are format errors, never a wrong model.

use super::*;
use crate::hybrid_models::{hybrid_synth, hybrid_to_gguf};
use crate::moe_models::{MoeArch, moe_synth, moe_to_gguf};
use crate::synth::*;
use rustmlx::Error;
use rustmlx::gguf::{GgmlType, Gguf, Value};

/// `path` rewritten with its metadata and tensors edited (tensor bytes copied as stored).
pub(crate) fn rewrite(path: &PathBuf, tag: &str, md: impl Fn(&mut Vec<(String, Value)>), ts: impl Fn(&mut Vec<GTensor>)) -> PathBuf {
    let g = Gguf::open(path, Device::Cpu).unwrap();
    let mut m = g.header().metadata.clone();
    md(&mut m);
    let mut t: Vec<GTensor> = g.tensors().iter().map(|t| GTensor { name: t.name.clone(), ty: t.ty, dims: t.dims.clone(), data: g.raw_bytes(&t.name).unwrap() }).collect();
    ts(&mut t);
    write_gguf(&m, t, tag)
}

pub(crate) fn set(md: &mut Vec<(String, Value)>, k: &str, v: Option<Value>) {
    md.retain(|(x, _)| x != k);
    if let Some(v) = v {
        md.push((k.into(), v));
    }
}

fn load_err(p: &PathBuf) -> Error {
    let e = match Gguf::open(p, Device::Cpu).unwrap().load_model() {
        Ok(_) => panic!("{} loaded", p.display()),
        Err(e) => e,
    };
    std::fs::remove_file(p).ok();
    e
}

#[test]
fn unsupported_moe_variants_are_refused() {
    let s = moe_synth(MoeArch::Qwen3Moe, 64, Dtype::BF16, 0x77);
    let base = moe_to_gguf(&s, MoeArch::Qwen3Moe, 64, GgmlType::BF16, GgmlType::Q8_0, &[], "err-base");
    let unsupported: [(&str, Value); 3] = [("expert_gating_func", Value::U32(2)), ("expert_weights_scale", Value::F32(2.5)), ("expert_group_count", Value::U32(4))];
    for (k, v) in unsupported {
        let p = rewrite(&base, &format!("err-{k}"), |m| set(m, &format!("qwen3moe.{k}"), Some(v.clone())), |_| {});
        assert!(matches!(load_err(&p), Error::Unsupported(_)), "{k}");
    }
    // softmax gating and a unit scale are the definition: accepted
    let p = rewrite(&base, "ok-keys", |m| {
        set(m, "qwen3moe.expert_gating_func", Some(Value::U32(1)));
        set(m, "qwen3moe.expert_weights_scale", Some(Value::F32(1.0)));
    }, |_| {});
    Gguf::open(&p, Device::Cpu).unwrap().load_model().unwrap();
    std::fs::remove_file(&p).ok();
    // missing / inconsistent counts are format errors
    let p = rewrite(&base, "err-used", |m| set(m, "qwen3moe.expert_used_count", None), |_| {});
    assert!(matches!(load_err(&p), Error::Format(_)));
    let p = rewrite(&base, "err-used9", |m| set(m, "qwen3moe.expert_used_count", Some(Value::U32(9))), |_| {});
    assert!(matches!(load_err(&p), Error::Format(_)));
    // expert keys on a dense architecture; unsupported hybrid/Qwen4 architectures
    let p = rewrite(&base, "err-dense", |m| {
        set(m, "general.architecture", Some(Value::String("qwen3".into())));
        let keys: Vec<(String, Value)> = m.iter().filter(|(k, _)| k.starts_with("qwen3moe.")).map(|(k, v)| (k.replacen("qwen3moe.", "qwen3.", 1), v.clone())).collect();
        m.retain(|(k, _)| !k.starts_with("qwen3moe."));
        m.extend(keys);
    }, |_| {});
    assert!(matches!(load_err(&p), Error::Unsupported(_)));
    let p = rewrite(&base, "err-qwen4", |m| set(m, "general.architecture", Some(Value::String("qwen4".into()))), |_| {});
    match load_err(&p) {
        Error::Unsupported(msg) => assert!(msg.contains("qwen4") && msg.contains("qwen4exp"), "unexpected qwen4 refusal: {msg}"),
        other => panic!("expected Unsupported for qwen4, got {other:?}"),
    }
    let p = rewrite(&base, "err-qwen4exp-incomplete", |m| set(m, "general.architecture", Some(Value::String("qwen4exp".into()))), |_| {});
    assert!(matches!(load_err(&p), Error::Format(_)));
    let p = rewrite(&base, "err-arch", |m| set(m, "general.architecture", Some(Value::String("qwen3next".into()))), |_| {});
    assert!(matches!(load_err(&p), Error::Unsupported(_)));
    // a 3-D quantised tensor that is not a packed expert tensor
    let p = rewrite(&base, "err-3d", |_| {}, |t| {
        let q = t.iter_mut().find(|t| t.name == "blk.0.attn_q.weight").unwrap();
        let k = q.dims[0];
        let raw: Vec<f32> = (0..q.dims.iter().product::<usize>()).map(|i| (i % 7) as f32 / 7.0).collect();
        q.ty = GgmlType::Q8_0;
        q.data = rustmlx::gguf_quantize::encode(GgmlType::Q8_0, &raw, k, 1, None).unwrap();
        q.dims = vec![k, q.dims[1] / 2, 2];
    });
    assert!(matches!(load_err(&p), Error::Unsupported(_)));
    std::fs::remove_file(&base).ok();
}

#[test]
fn malformed_hybrid_files_are_refused() {
    let s = hybrid_synth(0x78);
    let base = hybrid_to_gguf(&s, GgmlType::BF16, Some(HD / 2), "err-h");
    // the tensors say interval 4
    let p = rewrite(&base, "err-int", |m| set(m, "qwen35.full_attention_interval", Some(Value::U32(2))), |_| {});
    assert!(matches!(load_err(&p), Error::Format(_)));
    // value heads not a multiple of key heads
    let p = rewrite(&base, "err-hv", |m| set(m, "qwen35.ssm.group_count", Some(Value::U32(4))), |_| {});
    assert!(matches!(load_err(&p), Error::Unsupported(_)));
    // a missing linear-attention key
    let p = rewrite(&base, "err-key", |m| set(m, "qwen35.ssm.conv_kernel", None), |_| {});
    assert!(matches!(load_err(&p), Error::Format(_)));
    // `ffn_norm` is not a qwen35 tensor name (llama.cpp writes post_attention_norm)
    let p = rewrite(&base, "err-name", |_| {}, |t| {
        let n = t.iter_mut().find(|t| t.name == "blk.0.post_attention_norm.weight").unwrap();
        n.name = "blk.0.ffn_norm.weight".into();
    });
    assert!(matches!(load_err(&p), Error::Unsupported(_)));
    std::fs::remove_file(&base).ok();
}

#[test]
fn malformed_or_incomplete_split_gguf_files_are_refused() {
    use rustmlx::gguf_write::{GgufWriter, TensorSpec};

    let write_at = |path: &std::path::Path, md: &[(String, Value)], ts: &[GTensor]| {
        let specs = ts.iter().map(|t| TensorSpec { name: t.name.clone(), ty: t.ty, dims: t.dims.clone() }).collect();
        let f = std::io::BufWriter::new(std::fs::File::create(path).unwrap());
        let mut w = GgufWriter::new(f, md, specs).unwrap();
        for t in ts {
            w.write_tensor(&t.data).unwrap();
        }
        w.finish().unwrap();
    };
    let dir = std::env::temp_dir().join(format!("rustmlx-split-err-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let t1 = gt("a.weight", &[1.0, 2.0, 3.0, 4.0], &[2, 2], GgmlType::F32);
    let t2 = gt("b.weight", &[5.0, 6.0, 7.0, 8.0], &[2, 2], GgmlType::F32);

    // 1. Passing shard 2 directly is refused with a clear InvalidArgument naming shard 1
    let s1 = dir.join("m-00001-of-00002.gguf");
    let s2 = dir.join("m-00002-of-00002.gguf");
    write_at(&s1, &[("split.no".into(), u(0)), ("split.count".into(), u(2)), ("split.tensors.count".into(), u(2))], std::slice::from_ref(&t1));
    write_at(&s2, &[("split.no".into(), u(1)), ("split.count".into(), u(2)), ("split.tensors.count".into(), u(2))], std::slice::from_ref(&t2));
    match Gguf::open(&s2, Device::Cpu) {
        Err(Error::InvalidArgument(msg)) => assert!(msg.contains("shard 2 of 2") && msg.contains("-00001-of-00002.gguf"), "{msg}"),
        Err(other) => panic!("expected InvalidArgument, got {other:?}"),
        Ok(_) => panic!("shard 2 opened directly"),
    }
    let g = Gguf::open(&s1, Device::Cpu).unwrap();
    assert_eq!((g.shard_count(), g.tensors().len()), (2, 2));
    assert_eq!(g.array("b.weight").unwrap().to_vec().unwrap(), [5.0, 6.0, 7.0, 8.0]);

    // 2. Missing sibling shard 2 -> Error::Io naming the missing shard
    std::fs::remove_file(&s2).unwrap();
    assert!(matches!(Gguf::open(&s1, Device::Cpu), Err(Error::Io(msg)) if msg.contains("missing GGUF split shard 2 of 2")));

    // 3. Duplicate tensor name across shards -> Error::Format
    write_at(&s2, &[("split.no".into(), u(1)), ("split.count".into(), u(2)), ("split.tensors.count".into(), u(2))], std::slice::from_ref(&t1));
    assert!(matches!(Gguf::open(&s1, Device::Cpu), Err(Error::Format(msg)) if msg.contains("duplicate tensor")));

    // 4. Total tensor count != split.tensors.count -> Error::Format
    write_at(&s2, &[("split.no".into(), u(1)), ("split.count".into(), u(2)), ("split.tensors.count".into(), u(3))], std::slice::from_ref(&t2));
    assert!(matches!(Gguf::open(&s1, Device::Cpu), Err(Error::Format(_))));

    std::fs::remove_dir_all(&dir).ok();
}
