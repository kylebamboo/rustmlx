//! Native `B > 1` batched decode under an active LoRA adapter (dense GQA): the batched forward
//! keeps its single weight pass with the adapter applied, and every slot's logits are the bits
//! of its own single-slot forward under the same adapter (GPU and CPU, and GPU == CPU).

use super::common::{Rand, random_adapter, tiny_model};
use rustmlx::lora::{LoraAdapter, LoraConfig, Targets, override_adapter};
use rustmlx::nn::LlamaModel;
use rustmlx::{Array, Device};
use std::sync::Arc;

const ALL: [&str; 7] = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"];
const PROMPTS: [&[u32]; 4] = [&[104, 105], &[97, 98, 99, 100, 101], &[120], &[65, 66, 67, 68, 69, 70, 71, 72]];

/// A DoRA adapter on every module with random `B` (so the delta and the magnitude rescale act).
fn random_dora(model: &LlamaModel, seed: u64) -> LoraAdapter {
    let cfg = LoraConfig {
        r: 4,
        alpha: 8.0,
        use_dora: true,
        target_modules: Targets::Modules(ALL.iter().map(|s| s.to_string()).collect()),
        seed,
        ..LoraConfig::default()
    };
    let mut ad = LoraAdapter::new(model, cfg).unwrap();
    let mut r = Rand::new(seed);
    let params: Vec<Array> = ad
        .params()
        .iter()
        .enumerate()
        .map(|(k, p)| if k % 3 == 1 { Array::from_slice(&r.vec(p.size(), 0.5), p.shape(), p.device()).unwrap() } else { p.clone() })
        .collect();
    ad.set_params(params).unwrap();
    ad
}

/// Two ragged decode steps (`B = 4`, one token each) and one ragged multi-token speculative step
/// (`[1, 3, 2, 1]`) under `adapter`: returns the batched logits bits after asserting they equal
/// the single-slot forwards' bits.
fn batched_equals_single(dev: Device, dora: bool) -> Vec<u32> {
    let model = tiny_model(dev);
    let ad = if dora { random_dora(&model, 9) } else { random_adapter(&model, 9, &ALL, 0.5) };
    let _g = override_adapter(Some(Arc::new(ad)));
    assert!(model.supports_batch_decode(), "an active adapter keeps the native batched decode");
    let mut single: Vec<_> = (0..4).map(|_| model.new_cache()).collect();
    let mut batch: Vec<_> = (0..4).map(|_| model.new_cache()).collect();
    for s in 0..4 {
        model.forward(PROMPTS[s], &mut single[s], true).unwrap().to_bits().unwrap();
        model.forward(PROMPTS[s], &mut batch[s], true).unwrap().to_bits().unwrap();
    }
    let mut out = Vec::new();
    for step in [[110u32, 111, 112, 113], [114, 115, 116, 117]] {
        let rows: Vec<Array> = (0..4).map(|s| model.forward(&[step[s]], &mut single[s], true).unwrap()).collect();
        let want = Array::try_concatenate(&rows.iter().collect::<Vec<_>>(), 0).unwrap().to_bits().unwrap();
        let mut refs: Vec<_> = batch.iter_mut().collect();
        let got = model.forward_batch_decode(&step, &mut refs).unwrap().to_bits().unwrap();
        assert_eq!(got, want, "B=4 adapted decode != single-slot on {dev:?} (dora={dora})");
        out.extend(got);
    }
    let spec: [&[u32]; 4] = [&[118], &[119, 120, 121], &[122, 97], &[98]];
    let rows: Vec<Array> = (0..4).map(|s| single[s].forward_speculative(&model, spec[s]).unwrap()).collect();
    let want = Array::try_concatenate(&rows.iter().collect::<Vec<_>>(), 0).unwrap().to_bits().unwrap();
    let mut refs: Vec<_> = batch.iter_mut().collect();
    let got = model.forward_batch_tokens(&spec, &mut refs, true).unwrap().to_bits().unwrap();
    assert_eq!(got, want, "ragged adapted speculative step != single-slot on {dev:?} (dora={dora})");
    out.extend(got);
    out
}

#[test]
fn adapted_batched_decode_is_native_and_bit_identical_to_single_slot() {
    for dora in [false, true] {
        let gpu = batched_equals_single(Device::Gpu, dora);
        let cpu = batched_equals_single(Device::Cpu, dora);
        assert_eq!(gpu, cpu, "adapted batched decode GPU != CPU (dora={dora})");
    }
    // the adapter must matter (the comparison above is not vacuous)
    let model = tiny_model(Device::Gpu);
    let mut c0 = model.new_cache();
    let base = model.forward(PROMPTS[1], &mut c0, true).unwrap().to_bits().unwrap();
    let _g = override_adapter(Some(Arc::new(random_adapter(&model, 9, &ALL, 0.5))));
    let mut c1 = model.new_cache();
    assert_ne!(model.forward(PROMPTS[1], &mut c1, true).unwrap().to_bits().unwrap(), base);
}
