#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! A real MoE checkpoint (ignored tests): the text decoder of
//! mlx-community/Qwen3-VL-30B-A3B-Instruct-4bit (`qwen3_moe`: 48 layers, 128 experts, top-8,
//! renormalised, packed `switch_mlp` experts, 4-bit group 64).
//!
//! `RUSTMLX_MOE_DIR=<snapshot dir> cargo test --release -p rustmlx --test moe_real -- --ignored --nocapture --test-threads=1`

use rustmlx::grad::value_and_grad;
use rustmlx::nn::{FeedForward, LlamaModel};
use rustmlx::optim::AdamW;
use rustmlx::{Array, Device, Dtype};
use std::path::PathBuf;
use std::time::Instant;

fn dir() -> PathBuf {
    PathBuf::from(std::env::var("RUSTMLX_MOE_DIR").expect("set RUSTMLX_MOE_DIR"))
}

/// Loads, routes through MoE in every layer, GPU == CPU logits on a fixed 32-token input
/// (the whole decoder), and the greedy answer is coherent.
#[test]
#[ignore]
fn real_moe_streams_agree_and_answers() {
    let dir = dir();
    let tok = rustmlx::tokenizer::Tokenizer::from_file(dir.join("tokenizer.json")).unwrap();
    let t0 = Instant::now();
    let g = LlamaModel::load(&dir, Device::Gpu).unwrap();
    println!("loaded in {:.1?}", t0.elapsed());
    assert_eq!(g.layers.len(), 48);
    assert!(g.layers.iter().all(|l| matches!(&l.mlp, FeedForward::Moe(m) if m.top_k == 8 && m.gate.num_experts() == 128 && m.norm_topk_prob)));
    let mut input = tok.encode("<|im_start|>user\nName three rivers in Europe and the seas they flow into.<|im_end|>\n<|im_start|>assistant\n", false).unwrap();
    input.resize(32, 13); // fixed length (padding with "." tokens)
    let lg = g.forward(&input, &mut g.new_cache(), false).unwrap().to_bits().unwrap();
    assert_eq!(lg.len(), 32 * g.config.vocab_size);
    assert!(lg.iter().all(|&b| Dtype::BF16.load(b).is_finite()));
    let t1 = Instant::now();
    let c = LlamaModel::load(&dir, Device::Cpu).unwrap();
    let lc = c.forward(&input, &mut c.new_cache(), false).unwrap().to_bits().unwrap();
    println!("CPU stream, 32 tokens: {:.1?}", t1.elapsed());
    assert_eq!(lg, lc, "GPU and CPU logits differ");
    drop(c);
    let prompt = tok.encode("<|im_start|>user\nWhat is the capital of France? Answer in one sentence.<|im_end|>\n<|im_start|>assistant\n", false).unwrap();
    let stop = [tok.token_to_id("<|im_end|>").unwrap()];
    let out = g.generate_greedy(&prompt, 30, &stop, |_| {}).unwrap();
    let text = tok.decode(&out, true).unwrap();
    println!("answer: {text:?}");
    assert_eq!(text, "The capital of France is Paris.");
}

/// Attention-side training through the 48 MoE layers: the q/k RMSNorm weights (dense bf16;
/// every projection is 4-bit and frozen) trained with AdamW for a few steps on one
/// sentence. Loss and gradient norm logged per step; the loss falls; GPU only.
#[test]
#[ignore]
fn real_moe_attention_norm_training() {
    let dir = dir();
    let tok = rustmlx::tokenizer::Tokenizer::from_file(dir.join("tokenizer.json")).unwrap();
    let mut m = LlamaModel::load(&dir, Device::Gpu).unwrap();
    let seq = tok.encode("The quick brown fox jumps over the lazy dog, and the zebra quietly watches from afar.", false).unwrap();
    let n = seq.len() - 1;
    let params = |m: &LlamaModel| -> Vec<Array> { m.layers.iter().flat_map(|l| [l.attn().unwrap().q_norm.as_ref().unwrap().weight.clone(), l.attn().unwrap().k_norm.as_ref().unwrap().weight.clone()]).collect() };
    let mut p = params(&m);
    let mut opt = AdamW::new(&p, 1e-2, 0.0).unwrap();
    let tgt = Array::from_indices(&seq[1..], &[n], Device::Gpu).unwrap();
    let mut losses = vec![];
    rustmlx::alloc::reset_peak();
    for step in 0..5 {
        let t = Instant::now();
        let (l, g) = value_and_grad(|_| Array::try_cross_entropy(&m.forward(&seq[..n], &mut m.new_cache(), false)?.try_astype(Dtype::F32)?, &tgt), &p).unwrap();
        let flat: Vec<Array> = g.iter().map(|x| x.astype(Dtype::F32).reshape(&[x.size()])).collect();
        let all = Array::concatenate(&flat.iter().collect::<Vec<_>>(), 0);
        let norm = (&all * &all).sum(-1).try_sqrt().unwrap();
        let newp = opt.step(&p, &g).unwrap();
        let mut ev: Vec<&Array> = newp.iter().collect();
        ev.extend([&l, &norm]);
        ev.extend(opt.state());
        rustmlx::eval(&ev).unwrap();
        let (lv, nv) = (l.to_vec().unwrap()[0], norm.to_vec().unwrap()[0]);
        println!("step {step}: loss {lv:.4}, grad norm {nv:.4}, {:.2?}, peak live buffers {}", t.elapsed(), rustmlx::alloc::peak_buffers());
        assert!(nv.is_finite() && nv > 0.0);
        losses.push(lv);
        p = newp;
        for (layer, w) in m.layers.iter_mut().zip(p.chunks(2)) {
            layer.attn_mut().unwrap().q_norm.as_mut().unwrap().weight = w[0].clone();
            layer.attn_mut().unwrap().k_norm.as_mut().unwrap().weight = w[1].clone();
        }
    }
    assert!(losses[4] < losses[0], "loss falls: {losses:?}");
}
