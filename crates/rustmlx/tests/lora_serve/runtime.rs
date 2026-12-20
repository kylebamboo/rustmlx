//! Library-level runtime LoRA: thread-local adapter overrides, adapter-set combination, GGUF
//! LoRA adapters and llama.cpp control vectors.

use super::common::{D, Rand, logits, random_adapter, random_adapter_rank, temp_dir, tiny_model};
use rustmlx::gguf::{GgmlType, Value};
use rustmlx::gguf_write::{GgufWriter, TensorSpec};
use rustmlx::lora::{LoraAdapter, Module, Targets, override_adapter};
use rustmlx::steer::{PositionTarget, ResidualSteer, load_control_vectors};
use rustmlx::{Array, Device, Dtype};
use std::path::Path;
use std::sync::Arc;

const PROMPT: [u32; 7] = [104, 101, 108, 108, 111, 32, 119];

#[test]
fn override_matches_attached_adapter_bit_for_bit_and_scale_one_copy_is_exact() {
    let mut model = tiny_model(Device::Gpu);
    let base = logits(&model, &PROMPT);
    let ad = random_adapter(&model, 7, &["q_proj", "v_proj", "down_proj"], 0.5);
    let copy = LoraAdapter::scaled_sum(&[(&ad, 1.0)]).unwrap();
    let over = {
        let _g = override_adapter(Some(Arc::new(copy)));
        logits(&model, &PROMPT)
    };
    assert_eq!(logits(&model, &PROMPT), base, "the override must end with its guard");
    model.adapter = Some(ad);
    let attached = logits(&model, &PROMPT);
    assert_ne!(attached, base, "the random adapter must change the logits");
    assert_eq!(over, attached, "override at scale 1 == model.adapter, bit for bit");
    // `None` keeps whatever is active (here model.adapter)
    let _g = override_adapter(None);
    assert_eq!(logits(&model, &PROMPT), attached);
}

#[test]
fn scaled_sum_is_the_sum_of_scaled_deltas() {
    let model = tiny_model(Device::Gpu);
    let a0 = random_adapter(&model, 11, &["q_proj", "v_proj"], 0.5);
    let a1 = random_adapter(&model, 12, &["v_proj", "gate_proj"], 0.5);
    let sum = LoraAdapter::scaled_sum(&[(&a0, 0.5), (&a1, 2.0), (&a1, 0.0)]).unwrap();
    let mut r = Rand::new(3);
    let x = Array::from_slice(&r.vec(5 * D, 1.0), &[5, D], Device::Gpu).unwrap();
    for m in [Module::Q, Module::V, Module::Gate] {
        let fout = sum.get(0, m).unwrap().b.shape()[0];
        let base = Array::from_slice(&r.vec(5 * fout, 1.0), &[5, fout], Device::Gpu).unwrap();
        let b = base.to_vec().unwrap();
        let delta = |l: Option<&rustmlx::lora::LoraLayer>, u: f32| -> Vec<f32> {
            l.map_or(vec![0.0; b.len()], |l| {
                l.apply(&x, &base).unwrap().to_vec().unwrap().iter().zip(&b).map(|(y, b)| (y - b) * u).collect()
            })
        };
        let (d0, d1) = (delta(a0.get(0, m), 0.5), delta(a1.get(0, m), 2.0));
        let got = sum.get(0, m).unwrap().apply(&x, &base).unwrap().to_vec().unwrap();
        for k in 0..b.len() {
            let want = b[k] + d0[k] + d1[k];
            assert!((got[k] - want).abs() <= 1e-4 * (1.0 + want.abs()), "{m:?}[{k}]: {} vs {want}", got[k]);
        }
    }
    assert!(sum.get(0, Module::K).is_none());
    assert!(LoraAdapter::scaled_sum(&[(&a0, 0.0)]).is_err(), "an all-zero set is the base model, not an adapter");
}

#[test]
fn dora_cannot_be_scaled_or_mixed() {
    let model = tiny_model(Device::Gpu);
    let cfg = rustmlx::lora::LoraConfig { use_dora: true, ..rustmlx::lora::LoraConfig::default() };
    let dora = LoraAdapter::new(&model, cfg).unwrap();
    let plain = random_adapter(&model, 5, &["q_proj"], 0.5);
    assert!(!dora.is_additive());
    assert!(plain.is_additive());
    assert!(LoraAdapter::scaled_sum(&[(&dora, 1.0)]).is_ok());
    assert!(LoraAdapter::scaled_sum(&[(&dora, 0.5)]).is_err());
    assert!(LoraAdapter::scaled_sum(&[(&dora, 1.0), (&plain, 1.0)]).is_err());
}

fn f32_bytes(a: &Array) -> Vec<u8> {
    a.to_vec().unwrap().iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn write_gguf(path: &Path, md: Vec<(String, Value)>, tensors: Vec<(String, Vec<usize>, Vec<u8>)>) {
    write_gguf_style(path, md, tensors, false);
}

/// `padded`: every tensor info with 4 dims padded with 1s, as llama.cpp 1.2.0 writes them.
fn write_gguf_style(path: &Path, md: Vec<(String, Value)>, tensors: Vec<(String, Vec<usize>, Vec<u8>)>, padded: bool) {
    let specs: Vec<TensorSpec> = tensors.iter().map(|(n, dims, _)| TensorSpec { name: n.clone(), ty: GgmlType::F32, dims: dims.clone() }).collect();
    let file = std::fs::File::create(path).unwrap();
    let mut w = if padded { GgufWriter::new_padded(file, &md, specs) } else { GgufWriter::new(file, &md, specs) }.unwrap();
    for (_, _, b) in &tensors {
        w.write_tensor(b).unwrap();
    }
    w.finish().unwrap();
}

#[test]
fn gguf_lora_adapter_matches_the_peft_adapter() {
    let mut model = tiny_model(Device::Gpu);
    let ad = random_adapter(&model, 21, &["q_proj", "k_proj", "o_proj", "up_proj", "down_proj"], 0.5);
    let names = [(Module::Q, "attn_q"), (Module::K, "attn_k"), (Module::O, "attn_output"), (Module::Up, "ffn_up"), (Module::Down, "ffn_down")];
    let mut tensors = vec![];
    for i in 0..2 {
        for (m, g) in names {
            let l = ad.get(i, m).unwrap();
            let (r, fin, fout) = (l.a.shape()[0], l.a.shape()[1], l.b.shape()[0]);
            tensors.push((format!("blk.{i}.{g}.weight.lora_a"), vec![fin, r], f32_bytes(&l.a)));
            tensors.push((format!("blk.{i}.{g}.weight.lora_b"), vec![r, fout], f32_bytes(&l.b)));
        }
    }
    let md = vec![
        ("general.architecture".into(), Value::String("qwen3".into())),
        ("general.type".into(), Value::String("adapter".into())),
        ("adapter.type".into(), Value::String("lora".into())),
        ("adapter.lora.alpha".into(), Value::F32(8.0)),
    ];
    let path_tmp = temp_dir("gguf-lora");
    let path = path_tmp.join("adapter.gguf");
    write_gguf(&path, md.clone(), tensors.clone());
    let g = LoraAdapter::load_gguf(&path, &model).unwrap();
    assert_eq!(g.get(1, Module::Down).unwrap().scale, ad.get(1, Module::Down).unwrap().scale);
    assert!(g.get(0, Module::V).is_none());
    // target_modules names exactly the adapted projections, so a PEFT save of the GGUF adapter reloads.
    let want_targets: Vec<String> = (0..2).flat_map(|i| [Module::Q, Module::K, Module::O, Module::Up, Module::Down].map(|m| m.path(i))).collect();
    assert!(matches!(&g.config.target_modules, Targets::Modules(t) if *t == want_targets), "{:?}", g.config.target_modules);
    let peft_dir = temp_dir("gguf-lora-peft");
    g.save_peft(&peft_dir).unwrap();
    model.adapter = Some(ad);
    let want = logits(&model, &PROMPT);
    model.adapter = Some(g);
    assert_eq!(logits(&model, &PROMPT), want, "GGUF LoRA == PEFT LoRA, bit for bit");
    model.adapter = None;
    LoraAdapter::load_into(&peft_dir, &mut model).unwrap();
    assert_eq!(logits(&model, &PROMPT), want, "GGUF LoRA saved as PEFT reloads bit for bit");
    // not an adapter / unsupported module
    let bad_tmp = temp_dir("gguf-lora-bad");
    let bad = bad_tmp.join("x.gguf");
    write_gguf(&bad, md[..1].to_vec(), tensors[..2].to_vec());
    assert!(LoraAdapter::load_gguf(&bad, &model).is_err());
    let mut odd = tensors[..2].to_vec();
    odd[0].0 = "blk.0.attn_norm.weight.lora_a".into();
    odd[1].0 = "blk.0.attn_norm.weight.lora_b".into();
    write_gguf(&bad, md, odd);
    assert!(LoraAdapter::load_gguf(&bad, &model).is_err());
}

/// A rank-1 GGUF LoRA (lora_a ggml [in, 1]) loads from a file that wrote its real dims and from
/// one padded to 4 dims (llama.cpp 1.2.0), and equals the PEFT adapter bit for bit.
#[test]
fn rank_1_gguf_lora_loads_in_both_header_styles() {
    let mut model = tiny_model(Device::Gpu);
    let ad = random_adapter_rank(&model, 33, &["q_proj", "down_proj"], 0.5, 1);
    let mut tensors = vec![];
    for i in 0..2 {
        for (m, g) in [(Module::Q, "attn_q"), (Module::Down, "ffn_down")] {
            let l = ad.get(i, m).unwrap();
            let (r, fin, fout) = (l.a.shape()[0], l.a.shape()[1], l.b.shape()[0]);
            assert_eq!(r, 1);
            tensors.push((format!("blk.{i}.{g}.weight.lora_a"), vec![fin, r], f32_bytes(&l.a)));
            tensors.push((format!("blk.{i}.{g}.weight.lora_b"), vec![r, fout], f32_bytes(&l.b)));
        }
    }
    let md = vec![
        ("general.architecture".into(), Value::String("qwen3".into())),
        ("general.type".into(), Value::String("adapter".into())),
        ("adapter.type".into(), Value::String("lora".into())),
        ("adapter.lora.alpha".into(), Value::F32(8.0)), // random_adapter's alpha
    ];
    model.adapter = Some(ad);
    let want = logits(&model, &PROMPT);
    for padded in [false, true] {
        // keep the guard alive: dropping it deletes the directory before the file is written
        let dir = temp_dir(&format!("gguf-lora-r1-{padded}"));
        let path = dir.join("adapter.gguf");
        write_gguf_style(&path, md.clone(), tensors.clone(), padded);
        let g = LoraAdapter::load_gguf(&path, &model).unwrap();
        assert_eq!(g.get(0, Module::Q).unwrap().a.shape(), &[1, model.config.hidden_size], "padded {padded}");
        model.adapter = Some(g);
        assert_eq!(logits(&model, &PROMPT), want, "rank-1 GGUF LoRA (padded {padded}) == PEFT LoRA");
    }
}

/// A GGUF LoRA on a subset of the blocks (q/v on block 1 only, down on block 0 only) saves as a
/// PEFT directory that reloads to exactly the same slots: bare leaf targets would name every
/// block and the reload would look for tensors the file never had.
#[test]
fn gguf_lora_on_a_block_subset_round_trips_through_peft() {
    let mut model = tiny_model(Device::Gpu);
    let ad = random_adapter(&model, 23, &["q_proj", "v_proj", "down_proj"], 0.5);
    let slots = [(1, Module::Q, "attn_q"), (1, Module::V, "attn_v"), (0, Module::Down, "ffn_down")];
    let mut tensors = vec![];
    for (i, m, g) in slots {
        let l = ad.get(i, m).unwrap();
        let (r, fin, fout) = (l.a.shape()[0], l.a.shape()[1], l.b.shape()[0]);
        tensors.push((format!("blk.{i}.{g}.weight.lora_a"), vec![fin, r], f32_bytes(&l.a)));
        tensors.push((format!("blk.{i}.{g}.weight.lora_b"), vec![r, fout], f32_bytes(&l.b)));
    }
    let md = vec![
        ("general.architecture".into(), Value::String("qwen3".into())),
        ("general.type".into(), Value::String("adapter".into())),
        ("adapter.type".into(), Value::String("lora".into())),
        ("adapter.lora.alpha".into(), Value::F32(8.0)),
    ];
    let dir = temp_dir("gguf-lora-subset");
    let path = dir.join("adapter.gguf");
    write_gguf(&path, md, tensors);
    let g = LoraAdapter::load_gguf(&path, &model).unwrap();
    assert!(g.get(0, Module::Q).is_none() && g.get(1, Module::Down).is_none());
    let peft_dir = temp_dir("gguf-lora-subset-peft");
    g.save_peft(&peft_dir).unwrap();
    model.adapter = Some(g);
    let want = logits(&model, &PROMPT);
    model.adapter = None;
    assert_ne!(logits(&model, &PROMPT), want, "the adapter changes the logits");
    LoraAdapter::load_into(&peft_dir, &mut model).unwrap();
    let re = model.adapter.as_ref().unwrap();
    for i in 0..2 {
        for m in Module::ALL {
            let has = slots.iter().any(|&(j, n, _)| j == i && n == m);
            assert_eq!(re.get(i, m).is_some(), has, "reloaded slot {}", m.path(i));
        }
    }
    assert_eq!(logits(&model, &PROMPT), want, "GGUF LoRA on a block subset == its PEFT save, bit for bit");
}

#[test]
fn control_vectors_sum_scaled_directions_per_layer() {
    let mut model = tiny_model(Device::Gpu);
    let base = logits(&model, &PROMPT);
    let mut r = Rand::new(99);
    let (d1a, d1b) = (r.vec(D, 0.5), r.vec(D, 0.5));
    let dir = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let md = vec![("general.architecture".into(), Value::String("qwen3".into()))];
    let dir_path = temp_dir("cvec");
    let (fa, fb) = (dir_path.join("a.gguf"), dir_path.join("b.gguf"));
    write_gguf(&fa, md.clone(), vec![("direction.1".into(), vec![D], dir(&d1a))]);
    write_gguf(&fb, md, vec![("direction.1".into(), vec![D], dir(&d1b))]);
    let files = [(fa.display().to_string(), 2.0), (fb.display().to_string(), -0.5)];
    model.steer = load_control_vectors(&files, None, &model).unwrap();
    let got = logits(&model, &PROMPT);
    assert_ne!(got, base);
    let a = Array::from_slice(&d1a, &[D], Device::Gpu).unwrap().try_binary(&Array::scalar(2.0f32, Device::Gpu).unwrap(), rustmlx::BinaryOp::Mul).unwrap();
    let b = Array::from_slice(&d1b, &[D], Device::Gpu).unwrap().try_binary(&Array::scalar(-0.5f32, Device::Gpu).unwrap(), rustmlx::BinaryOp::Mul).unwrap();
    let sum = a.try_binary(&b, rustmlx::BinaryOp::Add).unwrap().try_astype(Dtype::F32).unwrap();
    let hook = ResidualSteer::add_direction(1, PositionTarget::All, sum, 1.0).unwrap();
    model.steer = Some(ResidualSteer::multi(vec![hook]).unwrap());
    assert_eq!(logits(&model, &PROMPT), got);
    assert!(load_control_vectors(&files, Some((0, 0)), &model).unwrap().is_none(), "layer range excludes block 1");
}
