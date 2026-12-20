//! Real GGUF files (ignored tests; paths from environment variables):
//! - `RUSTMLX_GGUF_MOE`: a GGUF reference `qwen3moe` file (Qwen3-30B-A3B, e.g. the official Q4_K_M);
//! - `RUSTMLX_QWEN35_GGUF`: a GGUF reference `qwen35` file (Qwen3.5-0.8B converted by
//!   the reference converter, BF16 or Q8_0), and `RUSTMLX_QWEN35_DIR`: the Hugging Face checkpoint
//!   it was converted from (for the BF16 comparison; `RUSTMLX_GPU_ONLY=1` skips its CPU stream).
//!
//! `RUSTMLX_GGUF_MOE=<file> cargo test --release -p rustmlx --test gguf_moe real -- --ignored --nocapture --test-threads=1`

use super::*;
use crate::synth::logits;
use rustmlx::gguf::Gguf;
use rustmlx::nn::{FeedForward, Mixer};
use rustmlx::tokenizer::Tokenizer;
use std::time::Instant;

fn env_path(k: &str) -> PathBuf {
    PathBuf::from(std::env::var(k).unwrap_or_else(|_| panic!("set {k}")))
}

const CHAT: &str = "<|im_start|>user\nWhat is the capital of France? Answer in one sentence.<|im_end|>\n<|im_start|>assistant\n";

fn greedy(m: &LlamaModel, tok: &Tokenizer, prompt: &str, n: usize) -> String {
    let ids = tok.encode(prompt, false).unwrap();
    let stop = [tok.token_to_id("<|im_end|>").unwrap()];
    tok.decode(&m.generate_greedy(&ids, n, &stop, |_| {}).unwrap(), true).unwrap()
}

/// Every layer routes through GGUF block-quantised experts; GPU == CPU logits on a fixed
/// 16-token input through the whole decoder; the greedy answer is coherent.
#[test]
#[ignore]
fn real_moe_gguf_streams_agree_and_answer() {
    let path = env_path("RUSTMLX_GGUF_MOE");
    let t0 = Instant::now();
    let gg = Gguf::open(&path, Device::Gpu).unwrap();
    let tok = Tokenizer::from_gguf(&gg).unwrap();
    let g = gg.load_model().unwrap();
    println!("loaded in {:.1?}", t0.elapsed());
    assert!(g.layers.iter().all(|l| matches!(&l.mlp, FeedForward::Moe(m) if matches!(m.gate, rustmlx::moe::Experts::Gguf { .. }) && m.norm_topk_prob)));
    // Qwen3's soft switch: answer without the thinking block
    let text = greedy(&g, &tok, &CHAT.replace(" Answer in one sentence.", " Answer in one sentence. /no_think"), 40);
    println!("answer: {text:?}");
    assert!(text.contains("Paris"), "{text:?}");
    let mut input = tok.encode("<|im_start|>user\nName three rivers in Europe and the seas they flow into.<|im_end|>\n", false).unwrap();
    input.resize(16, 13);
    let lg = g.forward(&input, &mut g.new_cache(), false).unwrap().to_bits().unwrap();
    drop(g);
    let t1 = Instant::now();
    let c = Gguf::open(&path, Device::Cpu).unwrap().load_model().unwrap();
    let lc = c.forward(&input, &mut c.new_cache(), false).unwrap().to_bits().unwrap();
    println!("CPU stream, 16 tokens: {:.1?}", t1.elapsed());
    assert_eq!(lg, lc, "GPU and CPU logits differ");
}

/// A BF16 `qwen35` file == the Hugging Face checkpoint it was converted from. The only
/// difference allowed is `A = -exp(A_log)`, which the GGUF reference's converter computes with PyTorch's
/// exp and stores: the loader takes it as stored, the safetensors path computes it with the
/// owned exp. With the GGUF's A substituted into the safetensors model the logits are equal
/// bit for bit; the A values that differ are counted and reported.
#[test]
#[ignore]
fn real_qwen35_bf16_gguf_equals_safetensors() {
    let (path, dir) = (env_path("RUSTMLX_QWEN35_GGUF"), env_path("RUSTMLX_QWEN35_DIR"));
    let gg = Gguf::open(&path, Device::Gpu).unwrap();
    let m = gg.load_model().unwrap();
    let mut st = LlamaModel::load(&dir, Device::Gpu).unwrap();
    let tok = Tokenizer::from_file(dir.join("tokenizer.json")).unwrap();
    let ids = tok.encode("<|im_start|>user\nExplain why the sky is blue in two sentences.<|im_end|>\n", false).unwrap();
    let (a, b) = (logits(&m, &ids), logits(&st, &ids));
    let n = a.iter().zip(&b).filter(|(x, y)| x != y).count();
    let last = |v: &[u32]| { let r = &v[v.len() - st.config.vocab_size..]; (0..r.len()).max_by(|&i, &j| Dtype::BF16.load(r[i]).total_cmp(&Dtype::BF16.load(r[j]))).unwrap() };
    println!("without substituting A: {n} of {} logits differ; last-token argmax {} vs {}", a.len(), last(&a), last(&b));
    let (mut differ, mut total, mut max_ulp) = (0, 0, 0u32);
    for (a, b) in m.layers.iter().zip(st.layers.iter_mut()) {
        if let (Mixer::Linear(x), Mixer::Linear(y)) = (&a.mixer, &mut b.mixer) {
            let (u, v) = (x.neg_a.to_bits().unwrap(), y.neg_a.to_bits().unwrap());
            differ += u.iter().zip(&v).filter(|(p, q)| p != q).count();
            max_ulp = max_ulp.max(u.iter().zip(&v).map(|(p, q)| p.abs_diff(*q)).max().unwrap_or(0));
            total += u.len();
            y.neg_a = x.neg_a.clone();
        }
    }
    println!("A = -exp(A_log): {differ} of {total} values differ between PyTorch's exp (GGUF) and the owned exp, by at most {max_ulp} ulp");
    // RUSTMLX_GPU_ONLY=1: skip the CPU stream (a large model's CPU forward takes many minutes)
    let devs: &[Device] = if std::env::var("RUSTMLX_GPU_ONLY").is_ok() { &[Device::Gpu] } else { &[Device::Gpu, Device::Cpu] };
    for &dev in devs {
        let mg = if dev == Device::Gpu { None } else { Some(Gguf::open(&path, Device::Cpu).unwrap().load_model().unwrap()) };
        let mm = mg.as_ref().unwrap_or(&m);
        assert_eq!(logits(mm, &ids), logits(&st, &ids), "{dev:?}: GGUF != safetensors (A substituted)");
    }
    println!("answer: {:?}", greedy(&m, &tok, CHAT, 40));
}

/// Any `qwen35` file (e.g. Q8_0): GPU == CPU logits, coherent greedy output.
#[test]
#[ignore]
fn real_qwen35_gguf_streams_agree_and_answer() {
    let path = env_path("RUSTMLX_QWEN35_GGUF");
    let gg = Gguf::open(&path, Device::Gpu).unwrap();
    let g = gg.load_model().unwrap();
    let tok = match std::env::var("RUSTMLX_QWEN35_DIR") {
        Ok(d) => Tokenizer::from_file(PathBuf::from(d).join("tokenizer.json")).unwrap(),
        Err(_) => Tokenizer::from_gguf(&gg).unwrap(),
    };
    let text = greedy(&g, &tok, CHAT, 60);
    println!("answer: {text:?}");
    assert!(text.contains("Paris"), "{text:?}");
    let ids = tok.encode("<|im_start|>user\nName three rivers in Europe and the seas they flow into.<|im_end|>\n", false).unwrap();
    let c = Gguf::open(&path, Device::Cpu).unwrap().load_model().unwrap();
    assert_eq!(logits(&g, &ids), logits(&c, &ids), "GPU and CPU logits differ");
}
