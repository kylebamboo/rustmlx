#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Attention-only LoRA on Mixture-of-experts models (v1: router, packed experts and shared
//! expert stay frozen and are not adaptable). With B = 0 the adapted MoE model gives the base
//! logits bit for bit; at B = 0 every dA is exactly +0 while dB is nonzero; the frozen experts
//! get no gradient and are unchanged by training; fine-tuning is bit-identical on GPU and CPU
//! and across runs; MLP targets on MoE layers are refused.

#[path = "support/moe_synth.rs"]
mod moe_synth;

use moe_synth::*;
use reference::dtype::Dtype;
use rustmlx::grad::value_and_grad;
use rustmlx::lora::{self, LoraAdapter, LoraConfig, LoraTrainer};
use rustmlx::nn::LlamaModel;
use rustmlx::{Array, Device, Error, optim};
use std::path::PathBuf;
use std::sync::Mutex;

static SERIAL: Mutex<()> = Mutex::new(());

const SEQ: [u32; 17] = [5, 11, 23, 47, 3, 7, 15, 31, 63, 31, 15, 7, 3, 1, 2, 4, 8];

fn model_dir(dt: Dtype) -> PathBuf {
    let spec = Spec { quant_experts: true, quant_attn: false, shared: true, norm_topk: true, experts: E, k: KSEL, dtype: dt };
    write(&synth(spec, 41), &format!("lora-{dt:?}"))
}

fn bits(a: &Array) -> Vec<u32> {
    a.to_bits().unwrap()
}

fn logits(m: &LlamaModel) -> Vec<u32> {
    bits(&m.forward(&SEQ, &mut m.new_cache(), false).unwrap())
}

#[test]
fn zero_b_adapters_leave_moe_logits_unchanged() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    for dt in [Dtype::BF16, Dtype::F32] {
        let dir = model_dir(dt);
        let mut per_dev = vec![];
        for dev in [Device::Gpu, Device::Cpu] {
            let mut m = LlamaModel::load(&dir, dev).unwrap();
            let base = logits(&m);
            m.adapter = Some(LoraAdapter::new(&m, LoraConfig::default()).unwrap());
            assert_eq!(logits(&m), base, "{dt:?} {dev:?}: B = 0 adapters changed the MoE model's logits");
            per_dev.push(base);
        }
        assert_eq!(per_dev[0], per_dev[1], "{dt:?}: GPU != CPU");
    }
}

#[test]
fn zero_b_gradients_and_frozen_experts() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let mask = lora::completion_mask(4, SEQ.len());
    let mut m = LlamaModel::load(model_dir(Dtype::F32), Device::Gpu).unwrap();
    m.adapter = Some(LoraAdapter::new(&m, LoraConfig::default()).unwrap());
    let params = m.adapter.as_ref().unwrap().params();
    let (_, g) = value_and_grad(|_| lora::loss(&m, &SEQ, &mask), &params).unwrap();
    // params are ordered layer, module, then A before B
    let ga: Vec<Array> = g.iter().step_by(2).cloned().collect();
    let gb: Vec<Array> = g.iter().skip(1).step_by(2).cloned().collect();
    for a in &ga {
        assert!(bits(a).iter().all(|&b| b == 0), "dA is not exactly +0 at B = 0");
    }
    let nb = optim::grad_norm(&gb).unwrap().to_vec().unwrap()[0];
    assert!(nb.is_finite() && nb > 0.0, "dB norm {nb} through the MoE layers");
    // the frozen arrays (router, packed experts, shared expert, attention base) are untouched
    let frozen: Vec<Vec<u32>> = lora::base_arrays(&m).iter().map(bits).collect();
    let mut tr = LoraTrainer::new(&m, 1e-2, 0.0).unwrap();
    tr.step(&mut m, &SEQ, &mask).unwrap();
    assert_eq!(lora::base_arrays(&m).iter().map(bits).collect::<Vec<_>>(), frozen, "training changed a frozen array");
    let params = m.adapter.as_ref().unwrap().params();
    let g = value_and_grad(|_| lora::loss(&m, &SEQ, &mask), &params).unwrap().1;
    let ga: Vec<Array> = g.iter().step_by(2).cloned().collect();
    assert!(optim::grad_norm(&ga).unwrap().to_vec().unwrap()[0] > 0.0, "dA still 0 after a step");
}

/// (losses, grad norms, adapter bits) of `steps` LoRA steps.
fn fine_tune(dev: Device, steps: usize) -> (Vec<u32>, Vec<u32>, Vec<Vec<u32>>) {
    let mask = lora::completion_mask(4, SEQ.len());
    let mut m = LlamaModel::load(model_dir(Dtype::F32), dev).unwrap();
    m.adapter = Some(LoraAdapter::new(&m, LoraConfig { seed: 7, ..LoraConfig::default() }).unwrap());
    let mut tr = LoraTrainer::new(&m, 5e-3, 0.0).unwrap();
    let (mut losses, mut norms) = (vec![], vec![]);
    for _ in 0..steps {
        let s = tr.step(&mut m, &SEQ, &mask).unwrap();
        losses.push(s.loss.to_bits());
        norms.push(s.grad_norm.to_bits());
    }
    (losses, norms, m.adapter.as_ref().unwrap().params().iter().map(bits).collect())
}

#[test]
fn moe_lora_fine_tuning_is_bit_identical() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let steps = 10;
    let gpu = fine_tune(Device::Gpu, steps);
    assert_eq!(fine_tune(Device::Cpu, steps), gpu, "GPU != CPU");
    assert_eq!(fine_tune(Device::Gpu, steps), gpu, "rerun differs");
    let (losses, norms) = (&gpu.0, &gpu.1);
    let f = |b: u32| f32::from_bits(b);
    assert!(f(losses[steps - 1]) < f(losses[0]), "loss did not decrease: {} -> {}", f(losses[0]), f(losses[steps - 1]));
    let (n0, n9) = (f(norms[0]), f(norms[steps - 1]));
    assert!(n0.is_finite() && n0 > 0.0 && n9 < 100.0 * n0 && n9 > n0 / 100.0, "grad norm {n0} -> {n9}");
}

#[test]
fn mlp_targets_on_moe_layers_are_refused() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let m = LlamaModel::load(model_dir(Dtype::F32), Device::Cpu).unwrap();
    assert!(matches!(LoraAdapter::new(&m, LoraConfig::default().with_mlp()), Err(Error::Unsupported(_))));
}

/// Batched LoRA training on MoE models: each sequence's hidden states in a right-padded batch
/// equal its single-sequence forward bit for bit (routing is per row), and batched steps are
/// identical on GPU and CPU.
#[test]
fn batched_forward_and_training_on_moe() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let seqs: [&[u32]; 3] = [&SEQ, &SEQ[..9], &SEQ[3..14]];
    let mut per_dev = vec![];
    for dev in [Device::Gpu, Device::Cpu] {
        let mut m = LlamaModel::load(model_dir(Dtype::F32), dev).unwrap();
        m.adapter = Some(LoraAdapter::new(&m, LoraConfig { seed: 3, ..LoraConfig::default() }).unwrap());
        // batched == single, per real row
        let w = seqs.iter().map(|s| s.len()).max().unwrap();
        let mut toks = vec![];
        for s in &seqs {
            toks.extend_from_slice(s);
            toks.extend(std::iter::repeat_n(0u32, w - s.len()));
        }
        let hb = bits(&m.hidden_states_batch(&toks, seqs.len()).unwrap());
        let d = hb.len() / (seqs.len() * w);
        for (i, s) in seqs.iter().enumerate() {
            let hs = bits(&m.hidden_states(s).unwrap());
            assert_eq!(&hb[i * w * d..(i * w + s.len()) * d], &hs[..], "{dev:?}: sequence {i} differs in the batch");
        }
        // batched training steps
        let batch = lora::Batch::new(seqs.iter().map(|s| (s.to_vec(), lora::completion_mask(2, s.len()))).collect(), 0).unwrap();
        let mut tr = LoraTrainer::new(&m, 5e-3, 0.0).unwrap();
        let stats: Vec<(u32, u32)> = (0..5).map(|_| tr.step_batch(&mut m, &batch).unwrap()).map(|s| (s.loss.to_bits(), s.grad_norm.to_bits())).collect();
        per_dev.push((stats, m.adapter.as_ref().unwrap().params().iter().map(bits).collect::<Vec<_>>()));
    }
    assert_eq!(per_dev[0], per_dev[1], "batched MoE LoRA: GPU != CPU");
}
