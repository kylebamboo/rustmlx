#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! A GGUF LoRA whose modules have different ranks keeps each module's rank and scale through
//! `save_peft`: the loader records the odd ranks in `rank_pattern`, so the PEFT directory reloads
//! to the same logits bit for bit (one global `r` would give shape errors or other scales).

#[path = "support/moe_synth.rs"]
mod moe_synth;

use moe_synth::*;
use reference::dtype::Dtype;
use rustmlx::gguf::{GgmlType, Value};
use rustmlx::gguf_write::{GgufWriter, TensorSpec};
use rustmlx::lora::{LoraAdapter, LoraConfig, Module, Targets};
use rustmlx::nn::LlamaModel;
use rustmlx::{Array, Device};

const SEQ: [u32; 9] = [5, 11, 23, 47, 3, 7, 15, 31, 63];

fn logits(m: &LlamaModel) -> Vec<u32> {
    m.forward(&SEQ, &mut m.new_cache(), false).unwrap().to_bits().unwrap()
}

fn f32_bytes(a: &Array) -> Vec<u8> {
    a.to_vec().unwrap().iter().flat_map(|v| v.to_le_bytes()).collect()
}

#[test]
fn gguf_mixed_rank_lora_round_trips_through_save_peft() {
    let spec = Spec { dtype: Dtype::F32, ..Spec::qwen2(false) };
    let dir = write(&synth(spec, 61), "gguf-mixed-rank");
    let mut m = LlamaModel::load(&dir, Device::Gpu).unwrap();
    let mods = [(Module::Q, "attn_q"), (Module::SharedUp, "ffn_up_shexp")];
    let targets: Vec<String> = (0..L).flat_map(|i| mods.map(|(m, _)| m.path(i))).collect();
    // Q at rank 4, the shared-expert up projection at rank 2.
    let rank_pattern: Vec<(String, usize)> = (0..L).map(|i| (Module::SharedUp.path(i), 2)).collect();
    let cfg = LoraConfig { r: 4, alpha: 8.0, target_modules: Targets::Modules(targets), rank_pattern, seed: 3, ..LoraConfig::default() };
    let mut peft = LoraAdapter::new(&m, cfg).unwrap();
    let mut rng = reference::rng::Rng::new(5);
    let params: Vec<Array> = peft
        .params()
        .iter()
        .enumerate()
        .map(|(k, p)| if k % 2 == 1 { Array::from_slice(&(0..p.size()).map(|_| rng.uniform(-0.3, 0.3)).collect::<Vec<_>>(), p.shape(), p.device()).unwrap() } else { p.clone() })
        .collect();
    peft.set_params(params).unwrap();
    assert_ne!(peft.get(0, Module::Q).unwrap().a.shape()[0], peft.get(0, Module::SharedUp).unwrap().a.shape()[0]);

    let mut tensors = vec![];
    for i in 0..L {
        for (md, g) in mods {
            let l = peft.get(i, md).unwrap();
            let (r, fin, fout) = (l.a.shape()[0], l.a.shape()[1], l.b.shape()[0]);
            tensors.push((format!("blk.{i}.{g}.weight.lora_a"), vec![fin, r], f32_bytes(&l.a)));
            tensors.push((format!("blk.{i}.{g}.weight.lora_b"), vec![r, fout], f32_bytes(&l.b)));
        }
    }
    let tmp = TmpDir::dir("rustmlx-gguf-mixed-rank", "adapter");
    let path = tmp.join("adapter.gguf");
    let md: Vec<(String, Value)> = vec![
        ("general.architecture".into(), Value::String("qwen2moe".into())),
        ("general.type".into(), Value::String("adapter".into())),
        ("adapter.type".into(), Value::String("lora".into())),
        ("adapter.lora.alpha".into(), Value::F32(8.0)),
    ];
    let specs: Vec<TensorSpec> = tensors.iter().map(|(n, dims, _)| TensorSpec { name: n.clone(), ty: GgmlType::F32, dims: dims.clone() }).collect();
    let mut w = GgufWriter::new(std::fs::File::create(&path).unwrap(), &md, specs).unwrap();
    for (_, _, b) in &tensors {
        w.write_tensor(b).unwrap();
    }
    w.finish().unwrap();

    let g = LoraAdapter::load_gguf(&path, &m).unwrap();
    assert_eq!(g.config.r, 4);
    assert_eq!(g.config.rank_pattern.len(), L, "{:?}", g.config.rank_pattern);
    m.adapter = Some(g);
    let want = logits(&m);
    let peft_dir = TmpDir::dir("rustmlx-gguf-mixed-rank", "peft");
    m.adapter.as_ref().unwrap().save_peft(&peft_dir).unwrap();
    m.adapter = None;
    LoraAdapter::load_into(&peft_dir, &mut m).unwrap();
    assert_eq!(logits(&m), want, "mixed-rank GGUF LoRA saved as PEFT reloads bit for bit");
}
