#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! GGUF LoRA adapters on a Qwen2-MoE-style model's shared expert: `blk.N.ffn_{gate,up,down}_shexp`
//! `lora_a` / `lora_b` tensors (the converter's names for `mlp.shared_expert.{gate,up,down}_proj`)
//! load onto `Module::{SharedGate, SharedUp, SharedDown}`, give the PEFT adapter's logits bit for
//! bit, and reload bit for bit after `save_peft`. The shared-expert gate (`ffn_gate_inp_shexp`)
//! stays refused, as does a `shexp` tensor on a model without a shared expert.

#[path = "support/moe_synth.rs"]
mod moe_synth;

use moe_synth::*;
use reference::dtype::Dtype;
use rustmlx::gguf::{GgmlType, Value};
use rustmlx::gguf_write::{GgufWriter, TensorSpec};
use rustmlx::lora::{LoraAdapter, LoraConfig, Module, Targets};
use rustmlx::nn::LlamaModel;
use rustmlx::{Array, Device};
use std::path::Path;

const SEQ: [u32; 9] = [5, 11, 23, 47, 3, 7, 15, 31, 63];

fn logits(m: &LlamaModel) -> Vec<u32> {
    m.forward(&SEQ, &mut m.new_cache(), false).unwrap().to_bits().unwrap()
}

fn f32_bytes(a: &Array) -> Vec<u8> {
    a.to_vec().unwrap().iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// A GGUF LoRA file with `tensors` (`(name, ggml dims, f32 bytes)`).
fn write_adapter(path: &Path, tensors: &[(String, Vec<usize>, Vec<u8>)]) {
    let md: Vec<(String, Value)> = vec![
        ("general.architecture".into(), Value::String("qwen2moe".into())),
        ("general.type".into(), Value::String("adapter".into())),
        ("adapter.type".into(), Value::String("lora".into())),
        ("adapter.lora.alpha".into(), Value::F32(8.0)),
    ];
    let specs: Vec<TensorSpec> = tensors.iter().map(|(n, dims, _)| TensorSpec { name: n.clone(), ty: GgmlType::F32, dims: dims.clone() }).collect();
    let mut w = GgufWriter::new(std::fs::File::create(path).unwrap(), &md, specs).unwrap();
    for (_, _, b) in tensors {
        w.write_tensor(b).unwrap();
    }
    w.finish().unwrap();
}

/// The GGUF tensors of `ad`'s `mods` (`(module, GGUF name)`) on every block.
fn gguf_tensors(ad: &LoraAdapter, mods: &[(Module, &str)]) -> Vec<(String, Vec<usize>, Vec<u8>)> {
    let mut t = vec![];
    for i in 0..L {
        for &(m, g) in mods {
            let l = ad.get(i, m).unwrap();
            let (r, fin, fout) = (l.a.shape()[0], l.a.shape()[1], l.b.shape()[0]);
            t.push((format!("blk.{i}.{g}.weight.lora_a"), vec![fin, r], f32_bytes(&l.a)));
            t.push((format!("blk.{i}.{g}.weight.lora_b"), vec![r, fout], f32_bytes(&l.b)));
        }
    }
    t
}

#[test]
fn gguf_shared_expert_lora_matches_peft_and_round_trips() {
    let spec = Spec { dtype: Dtype::F32, ..Spec::qwen2(false) };
    let dir = write(&synth(spec, 51), "gguf-shexp-lora");
    let mut m = LlamaModel::load(&dir, Device::Gpu).unwrap();
    let base = logits(&m);
    // in `Module::ALL` order, as the loader lists its target_modules
    let mods = [(Module::Q, "attn_q"), (Module::SharedGate, "ffn_gate_shexp"), (Module::SharedUp, "ffn_up_shexp"), (Module::SharedDown, "ffn_down_shexp")];
    let targets: Vec<String> = (0..L).flat_map(|i| mods.map(|(m, _)| m.path(i))).collect();
    let cfg = LoraConfig { r: 4, alpha: 8.0, target_modules: Targets::Modules(targets.clone()), seed: 9, ..LoraConfig::default() };
    let mut peft = LoraAdapter::new(&m, cfg).unwrap();
    let mut rng = reference::rng::Rng::new(77);
    let params: Vec<Array> = peft
        .params()
        .iter()
        .enumerate()
        .map(|(k, p)| if k % 2 == 1 { Array::from_slice(&(0..p.size()).map(|_| rng.uniform(-0.3, 0.3)).collect::<Vec<_>>(), p.shape(), p.device()).unwrap() } else { p.clone() })
        .collect();
    peft.set_params(params).unwrap();

    let tmp = TmpDir::dir("rustmlx-moe-gguf-lora", "adapter");
    let path = tmp.join("adapter.gguf");
    write_adapter(&path, &gguf_tensors(&peft, &mods));
    let g = LoraAdapter::load_gguf(&path, &m).unwrap();
    for i in 0..L {
        for (md, _) in mods {
            let (a, b) = (g.get(i, md).unwrap(), peft.get(i, md).unwrap());
            assert_eq!((a.a.to_bits().unwrap(), a.b.to_bits().unwrap(), a.scale), (b.a.to_bits().unwrap(), b.b.to_bits().unwrap(), b.scale), "{md:?} at block {i}");
        }
    }
    assert!(matches!(&g.config.target_modules, Targets::Modules(t) if *t == targets), "{:?}", g.config.target_modules);
    m.adapter = Some(peft);
    let want = logits(&m);
    assert_ne!(want, base, "the shared-expert adapter must change the logits");
    m.adapter = Some(g);
    assert_eq!(logits(&m), want, "GGUF shared-expert LoRA == PEFT shared_expert LoRA, bit for bit");
    let peft_dir = TmpDir::dir("rustmlx-moe-gguf-lora", "peft");
    m.adapter.as_ref().unwrap().save_peft(&peft_dir).unwrap();
    m.adapter = None;
    LoraAdapter::load_into(&peft_dir, &mut m).unwrap();
    assert_eq!(logits(&m), want, "GGUF shared-expert LoRA saved as PEFT reloads bit for bit");

    // the shared-expert gate has no LoRA module; a model without a shared expert has no shexp
    let mut bad = gguf_tensors(m.adapter.as_ref().unwrap(), &mods[1..2]);
    bad[0].0 = "blk.0.ffn_gate_inp_shexp.weight.lora_a".into();
    bad[1].0 = "blk.0.ffn_gate_inp_shexp.weight.lora_b".into();
    let bad_path = tmp.join("gate_inp.gguf");
    write_adapter(&bad_path, &bad);
    let e = LoraAdapter::load_gguf(&bad_path, &m).err().map(|e| e.to_string()).unwrap_or_default();
    assert!(e.contains("LoRA on \"ffn_gate_inp_shexp\" is not supported"), "{e:?}");
    let plain_dir = write(&synth(Spec { dtype: Dtype::F32, ..Spec::qwen3(false) }, 52), "gguf-noshexp");
    let plain = LlamaModel::load(&plain_dir, Device::Gpu).unwrap();
    let e = LoraAdapter::load_gguf(&path, &plain).err().map(|e| e.to_string()).unwrap_or_default();
    assert!(e.contains("does not match a dense projection"), "{e:?}");
}
