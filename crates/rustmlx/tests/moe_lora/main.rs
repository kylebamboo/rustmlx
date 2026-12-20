#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! LoRA / QLoRA on Mixture-of-experts models (attention, packed experts, and shared_expert,
//! docs/FP_CONTRACT_MOE_LORA.md; router and shared_expert_gate stay frozen). Covers `GatherMatmul`
//! deterministic weight gradients (`dW`), B = 0 identity and `-0` preservation, GPU == CPU == rerun
//! training with dropout/batching/accumulation/modules_to_save on dense, MLX-4bit, and GGUF MoE
//! models, PEFT save/load round-trips, refusals, and order/rounding mutation checks.

#[path = "../support/moe_synth.rs"]
mod moe_synth;

use moe_synth::*;
use reference::dtype::Dtype;
use reference::rng::Rng;
use rustmlx::grad::{value_and_grad, vjp};
use rustmlx::lora::{self, LoraAdapter, LoraConfig, LoraLayer, LoraTrainer, Module};
use rustmlx::nn::LlamaModel;
use rustmlx::{Array, Device, Error, GgufFormat, GgufWeight, optim, safetensors};
use std::sync::Mutex;

static SERIAL: Mutex<()> = Mutex::new(());

const SEQ: [u32; 17] = [5, 11, 23, 47, 3, 7, 15, 31, 63, 31, 15, 7, 3, 1, 2, 4, 8];

fn model_dir(dt: Dtype) -> TmpDir {
    let spec = Spec { quant_experts: true, quant_attn: false, shared: true, norm_topk: true, experts: E, k: KSEL, dtype: dt };
    write(&synth(spec, 41), &format!("lora-{dt:?}"))
}

fn bits(a: &Array) -> Vec<u32> {
    a.to_bits().unwrap()
}

fn logits(m: &LlamaModel) -> Vec<u32> {
    bits(&m.forward(&SEQ, &mut m.new_cache(), false).unwrap())
}

trait SpecExt {
    fn into_synth(self, seed: u64) -> Synth;
}
impl SpecExt for Spec {
    fn into_synth(self, seed: u64) -> Synth {
        synth(self, seed)
    }
}

mod basic;
mod batched_shared;
mod expert_lora;
mod mixed;
