#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! The `eval_ppl` example's driver (examples/eval_ppl/main.rs) on tiny synthetic GGUF models:
//! argument checks, the reference perplexity tool's tokenisation (parse_special off, the vocabulary's BOS
//! rule), and the modes that take their tokens from a file and so never build the tokenizer.

#[path = "support/gguf_writer.rs"]
mod gguf_writer;

#[path = "../examples/eval_ppl/main.rs"]
mod eval_ppl;

use eval_ppl::metrics::{Format, Header};
use eval_ppl::{Args, parse_args, run};
use gguf_writer::{Md, T, TmpPath, build, strs, tmp};
use rustmlx::gguf::{self, GgmlType, Gguf};
use rustmlx::tokenizer::Tokenizer;
use rustmlx::{Device, Error};

fn args(s: &str) -> Result<Args, String> {
    parse_args(s.split_whitespace().map(String::from))
}

/// `--kv-dtype` and the other cached-forward flags (`--attn`, `--kv-quant`, `--kv-window`,
/// `--kv-sinks`, `--prefill-chunk`) are checked when parsing, and need a model: saved logits
/// (`--logits`) have no cache.
#[test]
fn kv_dtype_is_checked_and_needs_a_model() {
    for v in ["f32", "bf16", "f16", "default"] {
        assert!(args(&format!("-m m.gguf -f c.txt --kv-dtype {v}")).is_ok(), "{v}");
    }
    assert!(args("-m m.gguf -f c.txt --kv-dtype q8").unwrap_err().contains("--kv-dtype"));
    assert!(args("--logits l.bin --kv-dtype f32").unwrap_err().contains("needs a model"));

    for ok in [
        "--attn exact",
        "--attn flash",
        "--kv-quant q8 --attn flash",
        "--kv-window 64 --kv-sinks 4 --prefill-chunk 16 --attn flash",
    ] {
        assert!(args(&format!("-m m.gguf -f c.txt {ok}")).is_ok(), "{ok}");
    }
    assert!(args("-m m.gguf -f c.txt --attn fast").unwrap_err().contains("--attn"));
    assert!(args("-m m.gguf -f c.txt --kv-quant bf16").unwrap_err().contains("--kv-quant"));
    assert!(args("-m m.gguf -f c.txt --kv-window 0").is_err());
    assert!(args("-m m.gguf -f c.txt --prefill-chunk 0").is_err());
    assert!(args("-m m.gguf -f c.txt --kv-sinks 4").is_err());
    for f in ["--attn flash", "--kv-quant q8", "--kv-window 32", "--prefill-chunk 8"] {
        assert!(args(&format!("--logits l.bin {f}")).unwrap_err().contains("needs a model"), "{f}");
    }
}

#[test]
fn chunks_zero_is_refused_in_every_mode() {
    for mode in ["-m m.gguf -f c.txt", "-m m.gguf --tokens-from t.bin", "-m m.gguf --kl-divergence-base b --kl-divergence", "--logits l.bin", "--logits l.bin --kl-divergence-base b --kl-divergence"] {
        assert!(args(mode).is_ok(), "{mode}");
        assert!(args(&format!("{mode} --chunks 1")).is_ok(), "{mode}");
        assert_eq!(args(&format!("{mode} --chunks 0")).unwrap_err(), "--chunks must be at least 1", "{mode}");
    }
    // other checks, now errors instead of exits
    assert!(args("-m m.gguf").is_err(), "plain PPL mode needs -f");
    assert!(args("-m m.gguf --logits l.bin -f c").is_err());
    assert!(args("-m m.gguf -f c --kl-divergence").is_err());
    assert!(args("-m m.gguf -f c --chunks x").is_err());
    assert!(args("-m m.gguf -f c --bogus").is_err());
    assert!(args("-m m.gguf -f").is_err());
}

// ---- tiny models -------------------------------------------------------------------------

const D: usize = 64;
const H: usize = 4;
const HKV: usize = 2;
const HD: usize = 32;
const F: usize = 128;

/// GPT-2 byte map: printable bytes map to themselves, the rest to U+0100.. in order.
fn byte_tokens() -> Vec<String> {
    let mut v = vec![];
    let mut extra = 0;
    for b in 0..256u32 {
        let printable = (0x21..=0x7e).contains(&b) || (0xa1..=0xac).contains(&b) || (0xae..=0xff).contains(&b);
        v.push(char::from_u32(if printable { b } else { extra += 1; 255 + extra }).unwrap().to_string());
    }
    v
}

/// A one-layer Qwen3 model with random F32 weights (tied embeddings) and the given
/// vocabulary metadata; `n_vocab` rows.
fn write_model(name: &str, n_vocab: usize, tokenizer: Vec<(&str, Md)>) -> TmpPath {
    let mut s = 0x2545_f491_4f6c_dd1du64 ^ name.len() as u64;
    let mut t = |name: &str, dims: &[usize], scale: f32, center: f32| {
        let n: usize = dims.iter().product();
        let data: Vec<u8> = (0..n)
            .flat_map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                let u = (s >> 40) as f32 / (1u64 << 24) as f32;
                (center + scale * (2.0 * u - 1.0)).to_le_bytes()
            })
            .collect();
        // ggml dims: innermost first
        T { name: name.into(), ty: GgmlType::F32, dims: dims.iter().rev().map(|&d| d as u64).collect(), data }
    };
    let r = |k: usize| 1.0 / (k as f32).sqrt();
    let tensors = vec![
        t("token_embd.weight", &[n_vocab, D], 1.0, 0.0),
        t("blk.0.attn_norm.weight", &[D], 0.3, 1.0),
        t("blk.0.attn_q.weight", &[H * HD, D], r(D), 0.0),
        t("blk.0.attn_k.weight", &[HKV * HD, D], r(D), 0.0),
        t("blk.0.attn_v.weight", &[HKV * HD, D], r(D), 0.0),
        t("blk.0.attn_output.weight", &[D, H * HD], r(H * HD), 0.0),
        t("blk.0.attn_q_norm.weight", &[HD], 0.3, 1.0),
        t("blk.0.attn_k_norm.weight", &[HD], 0.3, 1.0),
        t("blk.0.ffn_norm.weight", &[D], 0.3, 1.0),
        t("blk.0.ffn_gate.weight", &[F, D], r(D), 0.0),
        t("blk.0.ffn_up.weight", &[F, D], r(D), 0.0),
        t("blk.0.ffn_down.weight", &[D, F], r(F), 0.0),
        t("output_norm.weight", &[D], 0.3, 1.0),
    ];
    let mut kvs: Vec<(&str, Md)> = vec![
        ("general.architecture", Md::Str("qwen3".into())),
        ("qwen3.block_count", Md::U32(1)),
        ("qwen3.context_length", Md::U32(4096)),
        ("qwen3.embedding_length", Md::U32(D as u32)),
        ("qwen3.feed_forward_length", Md::U32(F as u32)),
        ("qwen3.attention.head_count", Md::U32(H as u32)),
        ("qwen3.attention.head_count_kv", Md::U32(HKV as u32)),
        ("qwen3.attention.key_length", Md::U32(HD as u32)),
        ("qwen3.attention.value_length", Md::U32(HD as u32)),
        ("qwen3.rope.freq_base", Md::F32(1_000_000.0)),
        ("qwen3.attention.layer_norm_rms_epsilon", Md::F32(1e-6)),
        ("qwen3.vocab_size", Md::U32(n_vocab as u32)),
    ];
    kvs.extend(tokenizer);
    let p = tmp(&format!("eval_ppl_{name}.gguf"));
    std::fs::write(&p, build(&kvs, &tensors, 32)).unwrap();
    p
}

fn path(p: &std::path::Path) -> String {
    p.to_str().unwrap().to_string()
}

/// A Llama-3-style vocabulary (`llama-bpe`) without `tokenizer.ggml.add_bos_token`: the 256
/// byte tokens, BOS `<|begin_of_text|>` and `<|eot_id|>` (control), `<ud>` (user-defined).
fn llama3_vocab() -> Vec<(&'static str, Md)> {
    let mut tokens = byte_tokens();
    tokens.extend(["<|begin_of_text|>", "<|eot_id|>", "<ud>"].map(String::from));
    let mut types = vec![1; 256];
    types.extend([3, 3, 4]);
    let tokens: Vec<&str> = tokens.iter().map(String::as_str).collect();
    vec![
        ("tokenizer.ggml.model", Md::Str("gpt2".into())),
        ("tokenizer.ggml.pre", Md::Str("llama-bpe".into())),
        ("tokenizer.ggml.tokens", strs(&tokens)),
        ("tokenizer.ggml.token_type", Md::Arr(5, types.into_iter().map(Md::I32).collect())),
        ("tokenizer.ggml.merges", strs(&[])),
        ("tokenizer.ggml.bos_token_id", Md::U32(256)),
        ("tokenizer.ggml.eos_token_id", Md::U32(257)),
    ]
}

/// Plain PPL mode on a Llama-3-style vocabulary without the add_bos key: BOS is added (the GGUF reference's
/// default for that pre-tokenizer, as the tokenizer decides), and the corpus is tokenised with
/// parse_special off: control-token text stays text, user-defined tokens are split out.
#[test]
fn ppl_mode_tokenises_as_llama_perplexity() {
    let vocab = llama3_vocab();
    let header = gguf::parse_header(&build(&vocab, &[], 32)).unwrap();
    let tok = Tokenizer::from_gguf_header(&header).unwrap();
    assert_eq!(tok.adds_bos(), Some(256), "llama-bpe adds BOS by default");
    assert_eq!(Tokenizer::gguf_bos(&header).unwrap(), Some(256));
    // parse_special on (encode) splits the control token; off, only the user-defined one
    assert_eq!(tok.encode("a<|eot_id|>b<ud>", false).unwrap(), [97, 257, 98, 258]);
    let nps = tok.encode_with("a<|eot_id|>b<ud>", false, false).unwrap();
    assert_eq!(nps, [&[97u32][..], "<|eot_id|>".bytes().map(u32::from).collect::<Vec<_>>().as_slice(), &[98, 258]].concat());

    let model = write_model("llama3", 259, vocab);
    let corpus = tmp("eval_ppl_corpus.txt");
    let text = "The quick brown fox<|eot_id|> jumps over<ud> the lazy dog. ".repeat(3);
    std::fs::write(&corpus, format!("{text}\n")).unwrap();
    let rx = tmp("eval_ppl_llama3.rxl");
    let a = args(&format!("-m {} -f {} -c 16 --cpu --save-logits {}", path(&model), path(&corpus), path(&rx))).unwrap();
    let mut out = vec![];
    run(&a, &mut out).unwrap();
    let out = String::from_utf8(out).unwrap();
    assert!(out.contains("Final estimate: PPL = "), "{out}");
    // the saved file's tokens are the tokenised corpus
    let mut f = std::fs::File::open(&rx).unwrap();
    let h = Header::read(&mut f).unwrap();
    let mut want = vec![256];
    want.extend(tok.encode_with(&text, false, false).unwrap());
    assert_eq!(h.tokens[..], want[..h.tokens.len()]);
    assert_eq!(h.tokens[0], 256, "BOS");
    assert!(h.tokens.contains(&258), "user-defined token split out");
    assert!(!h.tokens.contains(&257), "control-token text is not parsed");
}

/// KL mode and `--tokens-from` take the tokens from a file: the model's vocabulary need not be
/// one we can tokenise (here `"rwkv"`, which `Tokenizer::from_gguf` refuses); only the BOS
/// rule is read.
#[test]
fn file_token_modes_do_not_build_the_tokenizer() {
    let n_vocab = 300;
    let tokens: Vec<String> = (0..n_vocab).map(|i| format!("t{i}")).collect();
    let tokens: Vec<&str> = tokens.iter().map(String::as_str).collect();
    let vocab = vec![
        ("tokenizer.ggml.model", Md::Str("rwkv".into())),
        ("tokenizer.ggml.tokens", strs(&tokens)),
        ("tokenizer.ggml.add_bos_token", Md::Bool(true)),
        ("tokenizer.ggml.bos_token_id", Md::U32(1)),
    ];
    let header = gguf::parse_header(&build(&vocab, &[], 32)).unwrap();
    assert!(matches!(Tokenizer::from_gguf_header(&header), Err(Error::Unsupported(_))));
    assert_eq!(Tokenizer::gguf_bos(&header).unwrap(), Some(1));
    let model = write_model("spm", n_vocab, vocab);
    assert!(Gguf::open(&model, Device::Cpu).unwrap().load_model().is_ok());

    // 15 chunks of 16 tokens: 7 scored each, 105 in all (llama needs 100 for its statistics)
    let (n_ctx, n_chunk) = (16, 15);
    let toks: Vec<u32> = (0..n_ctx * n_chunk).map(|i| ((i * 37 + 11) % n_vocab) as u32).collect();
    let hdr = tmp("eval_ppl_tokens.rxl");
    let h = Header { format: Format::Rx, n_ctx, n_vocab, n_chunk, tokens: toks };
    h.write(&mut std::fs::File::create(&hdr).unwrap()).unwrap();
    // --tokens-from, writing llama's base file
    let base = tmp("eval_ppl_spm.kld");
    let a = args(&format!("-m {} --tokens-from {} --kl-divergence-base {} --cpu", path(&model), path(&hdr), path(&base))).unwrap();
    let mut out = vec![];
    run(&a, &mut out).unwrap();
    assert!(String::from_utf8(out).unwrap().contains("Final estimate: PPL = "));
    // KL mode against it: the same model, so the KLD is the coding noise only
    let a = args(&format!("-m {} --kl-divergence-base {} --kl-divergence --cpu", path(&model), path(&base))).unwrap();
    let mut out = vec![];
    run(&a, &mut out).unwrap();
    let out = String::from_utf8(out).unwrap();
    let kld: f64 = out.lines().find_map(|l| l.strip_prefix("Mean    KLD:")).unwrap().split('±').next().unwrap().trim().parse().unwrap();
    assert!(kld.abs() < 1e-3, "{out}");
    assert!(out.contains("Same top p:"), "{out}");
}
