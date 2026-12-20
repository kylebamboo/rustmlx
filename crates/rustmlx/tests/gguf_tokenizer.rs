#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Tokenizers from GGUF metadata against the reference tokenizer (fixtures from
//! scripts/gen_gguf_tokenizer_fixtures.py), metadata variations and refusals, and the
//! real-file check.

#[path = "support/gguf_writer.rs"]
mod gguf_writer;

use gguf_writer::{Md, build, strs};
use rustmlx::gguf::{self, Gguf, GgmlType};
use rustmlx::json::{self, Json};
use rustmlx::tokenizer::Tokenizer;
use rustmlx::{Device, Error};
use std::path::{Path, PathBuf};

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name)
}

/// (matched cases, of which with special tokens added)
fn check_cases(tok: &Tokenizer, cases_file: &Path) -> usize {
    let j = json::parse_bytes(&std::fs::read(cases_file).unwrap()).unwrap();
    let ids = |c: &Json| -> Vec<u32> { c.get("ids").and_then(Json::as_array).unwrap().iter().map(|i| i.as_u64().unwrap() as u32).collect() };
    let mut n = 0;
    let mut mismatches = vec![];
    // The reference tokenizer adds BOS/EOS only when the model adds BOS (`add_special` in the file)
    let add = j.get("add_special").and_then(Json::as_bool).unwrap();
    // "no_parse_special": the reference tokenizer with --no-parse-special (only user-defined tokens split)
    for (key, add_special, parse_special) in [("cases", false, true), ("with_special", add, true), ("no_parse_special", false, false)] {
        for c in j.get(key).and_then(Json::as_array).unwrap() {
            let text = c.get("text").and_then(Json::as_str).unwrap();
            let got = tok.encode_with(text, add_special, parse_special).unwrap();
            if got != ids(c) {
                mismatches.push(format!("{key} {text:?}: got {got:?}, GGUF reference {:?}", ids(c)));
            }
            n += 1;
        }
    }
    assert!(mismatches.is_empty(), "{} of {n} differ from the GGUF reference:\n{}", mismatches.len(), mismatches[..mismatches.len().min(10)].join("\n"));
    n
}

#[test]
fn qwen2_gguf_tokenizer_matches_gguf_reference() {
    let g = Gguf::open(fixture("gguf_tok_qwen2.gguf"), Device::Cpu).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    assert!(check_cases(&tok, &fixture("gguf_tok_qwen2_cases.json")) > 1400);
    assert_eq!(tok.adds_bos(), None);
    // promoted by text: "</s>" (end of generation) and "<|fim_prefix|>" are NORMAL in the file
    let eos = tok.token_to_id("</s>").unwrap();
    assert_eq!(tok.encode("a</s>b", false).unwrap()[1], eos);
    assert_eq!(tok.decode(&[eos], true).unwrap(), "", "promoted tokens are control tokens");
    assert_eq!(tok.decode(&tok.encode("x<|im_start|>y", false).unwrap(), false).unwrap(), "x<|im_start|>y");
}

/// The `kimi-k2` pre-tokenizer's case classes: titlecase, modifier and other letters, marks and
/// case-less letters beside lower and upper ASCII, against the reference's ids.
#[test]
fn kimi_k2_gguf_tokenizer_matches_gguf_reference() {
    let g = Gguf::open(fixture("gguf_tok_kimi-k2.gguf"), Device::Cpu).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    assert!(check_cases(&tok, &fixture("gguf_tok_kimi-k2_cases.json")) > 1400);
}

#[test]
fn qwen35_and_qwen4_gguf_tokenizers_match_gguf_reference() {
    let g35 = Gguf::open(fixture("gguf_tok_qwen35.gguf"), Device::Cpu).unwrap();
    let tok35 = Tokenizer::from_gguf(&g35).unwrap();
    assert!(check_cases(&tok35, &fixture("gguf_tok_qwen35_cases.json")) > 1400);
    assert_eq!(tok35.adds_bos(), None);

    // `tokenizer.ggml.pre = "qwen4"` uses the exact same `[\p{L}\p{M}]+` rule and BOS default,
    // plus `ignore_merges = true` (whole pre-tokens present in vocab bypass pairwise merges).
    let mut hdr4 = g35.header().clone();
    for (k, v) in &mut hdr4.metadata {
        if k == "tokenizer.ggml.pre" {
            *v = gguf::Value::String("qwen4".into());
        }
    }
    let tok4 = Tokenizer::from_gguf_header(&hdr4).unwrap();
    assert_eq!(tok4.adds_bos(), None);

    // Mutation guard: combining marks (`cafe\u{0301}`) join the preceding letter run under
    // qwen35/qwen4, unlike qwen2
    let g2 = Gguf::open(fixture("gguf_tok_qwen2.gguf"), Device::Cpu).unwrap();
    let tok2 = Tokenizer::from_gguf(&g2).unwrap();
    assert_ne!(tok35.pre_tokenize("cafe\u{0301}"), tok2.pre_tokenize("cafe\u{0301}"));
    assert_eq!(tok35.pre_tokenize("cafe\u{0301}"), tok4.pre_tokenize("cafe\u{0301}"));
}

#[test]
fn llama3_gguf_tokenizer_matches_gguf_reference() {
    let g = Gguf::open(fixture("gguf_tok_llama3.gguf"), Device::Cpu).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    assert!(check_cases(&tok, &fixture("gguf_tok_llama3_cases.json")) > 1400);
    assert_eq!(tok.encode("hi", true).unwrap()[0], 0, "BOS added (add_bos_token)");
    assert_eq!(tok.adds_bos(), Some(0));
}

/// gpt-oss (`tokenizer.ggml.pre = "gpt-4o"`, o200k_harmony specials): ids equal the reference's
/// on a corpus with message-framing tokens. `<|end|>` next to `<|return|>` and `<|call|>` is a
/// plain user-defined token, so even `--no-parse-special` splits it out and it is not skipped on decode.
#[test]
fn gpt_oss_gguf_tokenizer_matches_gguf_reference() {
    let g = Gguf::open(fixture("gguf_tok_gptoss.gguf"), Device::Cpu).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    assert!(check_cases(&tok, &fixture("gguf_tok_gptoss_cases.json")) > 500);
    assert_eq!(tok.adds_bos(), None);
    let end = tok.token_to_id("<|end|>").unwrap();
    assert_eq!(tok.encode_with("a<|end|>b", false, false).unwrap()[1], end);
    assert_eq!(tok.decode(&[end], true).unwrap(), "<|end|>");
    let ret = tok.token_to_id("<|return|>").unwrap();
    assert_ne!(tok.encode_with("<|return|>", false, false).unwrap(), vec![ret], "control tokens need parse_special");
    assert_eq!(tok.encode_with("<|return|>", false, true).unwrap(), vec![ret]);
}

/// Tokenizer metadata variations: what is refused and how special tokens are split.
#[test]
fn gguf_tokenizer_metadata() {
    let base = |pre: &str, tokens: &[&str], types: &[i32], merges: &[&str]| -> Vec<(&'static str, Md)> {
        vec![
            ("tokenizer.ggml.model", Md::Str("gpt2".into())),
            ("tokenizer.ggml.pre", Md::Str(pre.into())),
            ("tokenizer.ggml.tokens", strs(tokens)),
            ("tokenizer.ggml.token_type", Md::Arr(5, types.iter().map(|&t| Md::I32(t)).collect())),
            ("tokenizer.ggml.merges", strs(merges)),
        ]
    };
    let byte_tokens: Vec<String> = {
        // GPT-2 byte map: printable bytes map to themselves, the rest to U+0100..
        let mut v = vec![];
        let mut extra = 0;
        for b in 0..256u32 {
            let printable = (0x21..=0x7e).contains(&b) || (0xa1..=0xac).contains(&b) || (0xae..=0xff).contains(&b);
            v.push(char::from_u32(if printable { b } else { extra += 1; 255 + extra }).unwrap().to_string());
        }
        v
    };
    let tok_of = |kvs: &[(&str, Md)]| Tokenizer::from_gguf_header(&gguf::parse_header(&build(kvs, &[], 32)).unwrap());
    let mut tokens: Vec<&str> = byte_tokens.iter().map(String::as_str).collect();
    tokens.extend(["ab", "<s1>", "<s1>x", "x<s1", "<s2>", "AB", "BCD"]);
    let n = tokens.len();
    let mut types = vec![1; n];
    let (ab, s1, s1x, xs1, s2) = (256, 257, 258, 259, 260);
    types[s1] = 3;
    types[s1x] = 4;
    types[s2] = 3;
    let (ab2, bcd) = (261, 262);
    types[ab2] = 4;
    types[bcd] = 3;
    let ok = base("qwen2", &tokens, &types, &["a b"]);
    let t = tok_of(&ok).unwrap();
    // review fix: no merge table is an error except for Tekken, even with `ignore_merges` (qwen4)
    for (pre, accepted) in [("qwen2", false), ("qwen4", false), ("llama-bpe", false), ("tekken", true), ("pixtral", true)] {
        let mut kvs = base(pre, &tokens, &types, &[]);
        kvs.retain(|(k, _)| *k != "tokenizer.ggml.merges");
        assert_eq!(tok_of(&kvs).is_ok(), accepted, "{pre} without tokenizer.ggml.merges");
    }
    assert_eq!(t.encode("ab", false).unwrap(), [ab as u32]);
    // longest first: "<s1>x" wins over "<s1>" wherever it occurs
    assert_eq!(t.encode("<s1>x<s1>", false).unwrap(), [s1x as u32, s1 as u32]);
    assert_eq!(t.encode("<s2><s1>", true).unwrap(), [s2 as u32, s1 as u32], "no BOS/EOS by default for qwen2");
    // longest first, not leftmost-longest: "ABCD" is A + BCD (HF would give AB + C + D)
    assert_eq!(t.encode("ABCD", false).unwrap(), [b'A' as u32, bcd as u32]);
    assert_eq!(t.encode("ABAB", false).unwrap(), [ab2 as u32, ab2 as u32]);
    // decoding by token type, as the GGUF reference's BPE token_to_piece (review fix): NORMAL through
    // the byte map; CONTROL and UNKNOWN skipped unless special tokens are kept (then raw
    // text); USER_DEFINED raw; UNUSED and BYTE nothing
    let mut tk2 = tokens.clone();
    tk2.extend(["[PAD9]", "<0x41>", "<unk>"]);
    let mut ty2 = types.clone();
    ty2.extend([5, 6, 2]);
    let (pad, byte, unk) = (n as u32, n as u32 + 1, n as u32 + 2);
    let t2 = tok_of(&base("qwen2", &tk2, &ty2, &["a b"])).unwrap();
    let ids = [ab as u32, pad, s1 as u32, byte, unk, ab2 as u32];
    assert_eq!(t2.decode(&ids, true).unwrap(), "abAB", "skip special");
    assert_eq!(t2.decode(&ids, false).unwrap(), "ab<s1><unk>AB", "keep special");
    // refusals
    let mut v = ok.clone();
    v[0].1 = Md::Str("rwkv".into()); // "t5" (Unigram) is supported: tests/encoder_tokenizers.rs
    assert!(matches!(tok_of(&v), Err(Error::Unsupported(_))), "rwkv vocabulary");
    let mut v = ok.clone();
    v[1].1 = Md::Str("smaug-bpe".into());
    assert!(matches!(tok_of(&v), Err(Error::Unsupported(_))), "unknown pre-tokenizer");
    assert!(matches!(tok_of(&ok[..1].iter().chain(&ok[2..]).cloned().collect::<Vec<_>>()), Err(Error::Unsupported(_))), "no pre-tokenizer");
    let mut v = ok.clone();
    v[3].1 = Md::Arr(5, vec![Md::I32(1); n - 1]);
    assert!(tok_of(&v).is_err(), "token_type length");
    let mut v = ok.clone();
    v[4].1 = strs(&["a c"]);
    assert!(tok_of(&v).is_err(), "merge result not in the vocabulary");
    let mut v = ok.clone();
    v[4].1 = strs(&["ab"]);
    assert!(tok_of(&v).is_err(), "merge without a space");
    // same-length special tokens that can overlap ("x<s1" / "<s1>"): order unspecified
    let mut types2 = types.clone();
    types2[xs1] = 4;
    assert!(matches!(tok_of(&base("qwen2", &tokens, &types2, &["a b"])), Err(Error::Unsupported(_))));
    // two candidates for one promoted role, not named in metadata: ambiguous
    let mut tokens3 = tokens.clone();
    tokens3[s1] = "<|fim_prefix|>";
    tokens3[s2] = "<PRE>";
    let mut types3 = types.clone();
    types3[s1] = 1;
    assert!(matches!(tok_of(&base("qwen2", &tokens3, &types3, &["a b"])), Err(Error::Unsupported(_))));
    let mut named = base("qwen2", &tokens3, &types3, &["a b"]);
    named.push(("tokenizer.ggml.fim_pre_token_id", Md::U32(s2 as u32)));
    assert!(tok_of(&named).is_ok(), "the role is named: no promotion by text");
    // llama-bpe: BOS by default; out-of-range BOS id with add_bos
    let mut l3 = base("llama-bpe", &tokens, &types, &["a b"]);
    l3.push(("tokenizer.ggml.bos_token_id", Md::U32(s2 as u32)));
    assert_eq!(tok_of(&l3).unwrap().encode("a", true).unwrap(), [s2 as u32, 97]);
    l3.push(("tokenizer.ggml.add_eos_token", Md::Bool(true)));
    l3.push(("tokenizer.ggml.eos_token_id", Md::U32(s1 as u32)));
    assert_eq!(tok_of(&l3).unwrap().encode("a", true).unwrap(), [s2 as u32, 97, s1 as u32]);
    // an out-of-range BOS id is ignored (the GGUF reference keeps its default, 11): fine with 12
    // tokens, an error with 11 since BOS is added by default for llama-bpe
    let mut small = base("llama-bpe", &tokens[..12], &types[..12], &[]);
    small.push(("tokenizer.ggml.bos_token_id", Md::U32(9999)));
    assert_eq!(tok_of(&small).unwrap().encode("", true).unwrap(), [11]);
    let mut smaller = base("llama-bpe", &tokens[..11], &types[..11], &[]);
    smaller.push(("tokenizer.ggml.bos_token_id", Md::U32(9999)));
    assert!(tok_of(&smaller).is_err());
}

/// `parse_special = false` splits out only tokens whose GGUF reference attribute is USER_DEFINED
/// without CONTROL or UNKNOWN, after the GGUF reference's re-typing by text. The ids are
/// the reference tokenizer's (1579b02) on the same vocabulary (a tokenizer-only GGUF; with and without
/// `--no-parse-special`).
#[test]
fn parse_special_off_splits_user_defined_tokens_only() {
    let mut tokens: Vec<String> = Vec::new();
    let mut extra = 0;
    for b in 0..256u32 {
        let printable = (0x21..=0x7e).contains(&b) || (0xa1..=0xac).contains(&b) || (0xae..=0xff).contains(&b);
        tokens.push(char::from_u32(if printable { b } else { extra += 1; 255 + extra }).unwrap().to_string());
    }
    // control; user-defined; unknown; user-defined promoted to control (end of generation);
    // control forced to user-defined (gpt-oss); normal promoted to control (FIM role);
    // unknown forced to user-defined
    let specials = [("<s1>", 3), ("<u1>", 4), ("<k1>", 2), ("<|im_end|>", 4), ("<|channel|>", 3), ("<|fim_prefix|>", 1), ("<|message|>", 2)];
    tokens.extend(specials.iter().map(|(t, _)| t.to_string()));
    let types: Vec<Md> = (0..256).map(|_| 1).chain(specials.iter().map(|s| s.1)).map(Md::I32).collect();
    let toks: Vec<&str> = tokens.iter().map(String::as_str).collect();
    let kvs = [
        ("tokenizer.ggml.model", Md::Str("gpt2".into())),
        ("tokenizer.ggml.pre", Md::Str("qwen2".into())),
        ("tokenizer.ggml.tokens", strs(&toks)),
        ("tokenizer.ggml.token_type", Md::Arr(5, types)),
        ("tokenizer.ggml.merges", strs(&[])),
    ];
    let tok = Tokenizer::from_gguf_header(&gguf::parse_header(&build(&kvs, &[], 32)).unwrap()).unwrap();
    let text = "a<s1>b<u1>c<k1>d<|im_end|>e<|channel|>f<|fim_prefix|>g<|message|>h";
    let parse: [u32; 15] = [97, 256, 98, 257, 99, 258, 100, 259, 101, 260, 102, 261, 103, 262, 104];
    let no_parse: [u32; 43] = [
        97, 60, 115, 49, 62, 98, 257, 99, 60, 107, 49, 62, 100, 60, 124, 105, 109, 95, 101, 110, 100, 124, 62, 101, 260, 102, 60, 124, 102, 105, 109, 95, 112, 114,
        101, 102, 105, 120, 124, 62, 103, 262, 104,
    ];
    assert_eq!(tok.encode(text, false).unwrap(), parse);
    assert_eq!(tok.encode_with(text, false, true).unwrap(), parse);
    assert_eq!(tok.encode_with(text, false, false).unwrap(), no_parse);
    // a tokenizer.json has no GGUF reference attributes: parse_special = false is refused
    let hf = Tokenizer::from_file(fixture("tokenizer_qwen.json")).unwrap();
    assert!(matches!(hf.encode_with("x", false, false), Err(Error::Unsupported(_))));
    assert_eq!(hf.adds_bos(), None);
}

/// The real file: the reference tokenizer's ids on the fixture corpus, its config, a clear error
/// for its quantised weights, and raw blocks.
/// `RUSTMLX_GGUF=$HOME/models/Qwen3-Embedding-0.6B-Q8_0.gguf cargo test --release -p rustmlx --test gguf_tokenizer -- --ignored`
#[test]
#[ignore]
fn real_gguf() {
    let path = PathBuf::from(std::env::var("RUSTMLX_GGUF").expect("set RUSTMLX_GGUF"));
    let g = Gguf::open(&path, Device::Gpu).unwrap();
    assert!(g.is_mapped());
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let n = check_cases(&tok, &fixture("gguf_tok_real_cases.json"));
    eprintln!("{n} cases identical to the reference tokenizer");
    let mc = g.model_config().unwrap();
    eprintln!("{mc:?}");
    match g.load_model() {
        Err(Error::Unsupported(m)) => assert!(m.contains("Q8_0"), "{m}"),
        Err(e) => panic!("{e}"),
        Ok(_) => {} // once quantised GGUF weights are wired
    }
    let t = g.info("blk.0.attn_q.weight").unwrap();
    assert_eq!(t.ty, GgmlType::Q8_0);
    let raw = g.raw_bytes("blk.0.attn_q.weight").unwrap();
    assert_eq!(raw.len(), t.dims[1] * t.row_bytes());
    assert_eq!(g.raw_words("blk.0.attn_q.weight").unwrap().shape(), &[raw.len() / 4]);
}

/// Real 2-shard split Qwen4 (`qwen4exp`) GGUF check (`RUSTMLX_QWEN4_GGUF`):
/// opens both shards zero-copy, builds the 248,320-token `"qwen4"` tokenizer, parses `Arch::Qwen4Exp`
/// metadata (4-stream HC, QSA indexer, layer-1 N-gram PLE), and verifies shard 2's 160M-row PLE table.
#[test]
#[ignore]
fn real_qwen4_split_gguf_tokenizer_and_config() {
    let Ok(p) = std::env::var("RUSTMLX_QWEN4_GGUF") else {
        eprintln!("RUSTMLX_QWEN4_GGUF not set; skipped");
        return;
    };
    let g = Gguf::open(&p, Device::Gpu).unwrap();
    assert_eq!(g.shard_count(), 2);
    assert!(g.is_mapped());
    assert_eq!(g.tensors().len(), 912);
    let tok = Tokenizer::from_gguf(&g).unwrap();
    assert_eq!(tok.vocab_size(), 248320);
    assert_eq!(tok.adds_bos(), None);
    let ids = tok.encode("<|im_start|>user\nHello café\u{0301} 123!<|im_end|>\n<|im_start|>assistant\n", false).unwrap();
    assert!(!ids.is_empty());
    let ple = g.info("per_layer_token_embd.weight").unwrap();
    assert_eq!((ple.ty, ple.dims.as_slice(), ple.nbytes), (GgmlType::Q8_0, &[128usize, 160_003_584][..], 21_760_487_424));
    assert!(matches!(g.raw_words("per_layer_token_embd.weight"), Err(Error::InvalidArgument(_))));
    let mc = g.model_config().unwrap();
    assert_eq!(mc.arch, gguf::Arch::Qwen4Exp);
    assert_eq!(mc.config.num_layers, 40);
    let q4 = mc.qwen4.as_ref().unwrap();
    assert_eq!((q4.hc_count, q4.hc_low_rank, q4.indexer_top_k), (4, 256, 2048));
    assert_eq!(q4.ple.as_ref().unwrap().layer, 1);
}

#[test]
fn llama_spm_gguf_tokenizer_score_merges_byte_fallback_and_roundtrip() {
    let mut tokens: Vec<String> = vec!["<unk>".into(), "<s>".into(), "</s>".into()];
    let mut types: Vec<i32> = vec![2, 3, 3];
    let mut scores: Vec<f32> = vec![0.0, 0.0, 0.0];
    // <0x00>..<0xFF> byte-fallback tokens (`TYPE_BYTE = 6`)
    for b in 0..=255u8 {
        tokens.push(format!("<0x{b:02X}>"));
        types.push(6);
        scores.push(0.0);
    }
    let mut add_tok = |s: &str, score: f32, ty: i32| -> u32 {
        let id = tokens.len() as u32;
        tokens.push(s.into());
        types.push(ty);
        scores.push(score);
        id
    };
    let sp = add_tok("\u{2581}", -100.0, 1);
    let _h = add_tok("H", -90.0, 1);
    let _e = add_tok("e", -90.0, 1);
    let _l = add_tok("l", -90.0, 1);
    let _o = add_tok("o", -90.0, 1);
    let _w = add_tok("w", -90.0, 1);
    let _r = add_tok("r", -90.0, 1);
    let _d = add_tok("d", -90.0, 1);
    let a = add_tok("a", -90.0, 1);
    let b = add_tok("b", -90.0, 1);
    let c = add_tok("c", -90.0, 1);
    let _sp_h = add_tok("\u{2581}H", -20.0, 1);
    let _he = add_tok("He", -15.0, 1);
    let _ll = add_tok("ll", -12.0, 1);
    let _sp_he = add_tok("\u{2581}He", -10.0, 1);
    let _llo = add_tok("llo", -8.0, 1);
    let sp_hello = add_tok("\u{2581}Hello", -2.0, 1);
    let _sp_w = add_tok("\u{2581}w", -20.0, 1);
    let _or = add_tok("or", -18.0, 1);
    let _ld = add_tok("ld", -17.0, 1);
    let _sp_wor = add_tok("\u{2581}wor", -9.0, 1);
    let sp_world = add_tok("\u{2581}world", -3.0, 1);
    // Score-order proof on "abc" (`add_space_prefix = false` check too, and after `▁` where `▁a` has low score):
    // "ab" has lower score (-5.0) than "bc" (-1.0), so SPM MUST merge "bc" first -> ["▁a", "bc"] (or ["a", "bc"]).
    let sp_a = add_tok("\u{2581}a", -50.0, 1);
    let _ab = add_tok("ab", -5.0, 1);
    let bc = add_tok("bc", -1.0, 1);
    // Equal-score tie-break (`-0.0` vs `+0.0` canonicalized equal -> leftmost wins): on "aa" + "a" -> ["aa", "a"]
    let aa = add_tok("aa", -0.0, 1);
    let inst_open = add_tok("[INST]", 0.0, 4); // user-defined special token

    let tok_refs: Vec<&str> = tokens.iter().map(String::as_str).collect();
    let make_kvs = |extra: &[(&'static str, Md)], sc: &[f32]| -> Vec<(&'static str, Md)> {
        let mut kvs = vec![
            ("tokenizer.ggml.model", Md::Str("llama".into())),
            ("tokenizer.ggml.tokens", strs(&tok_refs)),
            ("tokenizer.ggml.token_type", Md::Arr(5, types.iter().map(|&t| Md::I32(t)).collect())),
            ("tokenizer.ggml.scores", Md::Arr(6, sc.iter().map(|&s| Md::F32(s)).collect())),
        ];
        kvs.extend_from_slice(extra);
        kvs
    };
    let build_tok = |kvs: &[(&str, Md)]| Tokenizer::from_gguf_header(&gguf::parse_header(&build(kvs, &[], 32)).unwrap());

    let tok = build_tok(&make_kvs(&[], &scores)).unwrap();
    // Default BOS = 1 (`add_bos_token` defaults to true on "llama", ignoring any `pre` tag),
    // and `"</s>"` (ID 2) is registered as a special stop token (`default_stop_token_ids`).
    assert_eq!(tok.adds_bos(), Some(1));
    assert!(tok.is_special_token(2));
    assert_eq!(rustmlx::serve::chat::default_stop_token_ids(&tok), vec![2]);
    let tok_pre_ignored = build_tok(&make_kvs(&[("tokenizer.ggml.pre", Md::Str("gemma4".into()))], &scores)).unwrap();
    assert_eq!(tok_pre_ignored.adds_bos(), Some(1));
    // Contrast with Gemma 4, where `"</s>"` is demoted to a normal token (`!is_special_token`)
    // and excluded from `default_stop_token_ids`.
    let gemma_tok = build_tok(&[
        ("tokenizer.ggml.model", Md::Str("gemma4".into())),
        ("tokenizer.ggml.tokens", strs(&["<unk>", "<bos>", "<eos>", "</s>", "<turn|>", "<|tool_response>"])),
        ("tokenizer.ggml.token_type", Md::Arr(5, [2, 3, 3, 1, 3, 3].into_iter().map(Md::I32).collect())),
        ("tokenizer.ggml.merges", strs(&[])),
    ])
    .unwrap();
    assert!(!gemma_tok.is_special_token(3));
    assert!(!rustmlx::serve::chat::default_stop_token_ids(&gemma_tok).contains(&3));
    assert_eq!(tok.encode("", false).unwrap(), Vec::<u32>::new());
    assert_eq!(tok.encode("", true).unwrap(), vec![1]);

    // Score-ordered BPE + dummy space prefix + detokenize round-trip
    assert_eq!(tok.encode("Hello world", false).unwrap(), vec![sp_hello, sp_world]);
    assert_eq!(tok.encode("Hello world", true).unwrap(), vec![1, sp_hello, sp_world]);
    assert_eq!(tok.decode(&[sp_hello, sp_world], false).unwrap(), "Hello world");
    assert_eq!(tok.decode(&[1, sp_hello, sp_world], true).unwrap(), "Hello world");
    assert_eq!(tok.decode(&[1, sp_hello, sp_world], false).unwrap(), "<s> Hello world");
    // Leading space in input produces an extra `▁` that survives the single dummy-prefix strip
    assert_eq!(tok.encode(" Hello", false).unwrap(), vec![sp, sp_hello]);
    assert_eq!(tok.decode(&tok.encode(" Hello", false).unwrap(), false).unwrap(), " Hello");
    // `token_piece_bytes` preserves the raw piece space (`b" Hello"`) for grammar byte tries & DRY breakers
    assert_eq!(tok.token_piece_bytes(sp_hello, true).unwrap(), b" Hello");

    // Higher score at right position (`bc` = -1.0 > `ab` = -5.0 > `▁a` = -50.0) merges `bc` BEFORE `ab` or `▁a`!
    // Trace on "▁abc": candidates ("▁a"=-50, "ab"=-5, "bc"=-1) -> pop "bc" -> ("▁", "a", "bc") -> pop "▁a" -> ["▁a", "bc"]!
    assert_eq!(tok.encode("abc", false).unwrap(), vec![sp_a, bc]);

    // Special token resets `is_prev_special`: plain text after `[INST]` also gets `▁` prepended (`llama-vocab.cpp:2981`)
    assert_eq!(tok.encode("[INST]Hello", false).unwrap(), vec![inst_open, sp_hello]);

    // Multi-byte UTF-8 `<0xXX>` fallback round-trip (`🦙` = F0 9F A6 99)
    let llama_emoji = tok.encode("Hello 🦙", false).unwrap();
    assert_eq!(llama_emoji, vec![sp_hello, sp, 3 + 0xF0, 3 + 0x9F, 3 + 0xA6, 3 + 0x99]);
    assert_eq!(tok.decode(&llama_emoji, true).unwrap(), "Hello 🦙");

    // `add_space_prefix = false` + `add_eos_token = true` (default EOS = 2) + `-0.0` vs `+0.0` leftmost tie-break
    let tok_no_pfx = build_tok(&make_kvs(
        &[
            ("tokenizer.ggml.add_space_prefix", Md::Bool(false)),
            ("tokenizer.ggml.add_eos_token", Md::Bool(true)),
        ],
        &scores,
    ))
    .unwrap();
    assert_eq!(tok_no_pfx.encode("abc", true).unwrap(), vec![1, a, bc, 2]);
    assert_eq!(tok_no_pfx.encode("aaa", false).unwrap(), vec![aa, a]);
    assert_eq!(tok_no_pfx.encode("bbb", false).unwrap(), vec![b, b, b]);
    assert_eq!(tok_no_pfx.encode("c", false).unwrap(), vec![c]);

    // `metaspace.prepend_scheme = "first"` (Nanbeige): the dummy `▁` only starts the input, never follows a
    // special token and is not added before text that already starts with a space; "always" / "never" are the default
    let tok_first = build_tok(&make_kvs(&[("tokenizer.ggml.metaspace.prepend_scheme", Md::Str("first".into()))], &scores)).unwrap();
    assert_eq!(tok_first.encode("Hello world", false).unwrap(), vec![sp_hello, sp_world]);
    assert_eq!(tok_first.encode(" Hello", false).unwrap(), vec![sp_hello]);
    assert_eq!(tok_first.encode("[INST]Hello", false).unwrap(), vec![inst_open, _he, _llo]);
    assert_eq!(tok_first.encode("[INST] Hello", false).unwrap(), vec![inst_open, sp_hello]);
    assert_eq!(tok_first.encode("Hello[INST]Hello", false).unwrap(), vec![sp_hello, inst_open, _he, _llo]);
    assert_eq!(tok_first.decode(&[sp_hello, sp_world], false).unwrap(), "Hello world");
    // without a dummy space on encode, decode must not strip one either: a leading blank round-trips
    let tok_first_nopfx = build_tok(&make_kvs(&[("tokenizer.ggml.metaspace.prepend_scheme", Md::Str("first".into())), ("tokenizer.ggml.add_space_prefix", Md::Bool(false))], &scores)).unwrap();
    assert_eq!(tok_first_nopfx.encode(" Hello", false).unwrap(), vec![sp_hello]);
    assert_eq!(tok_first_nopfx.decode(&[sp_hello], false).unwrap(), " Hello");
    for scheme in ["always", "never"] {
        let t = build_tok(&make_kvs(&[("tokenizer.ggml.metaspace.prepend_scheme", Md::Str(scheme.into()))], &scores)).unwrap();
        assert_eq!(t.encode("[INST]Hello", false).unwrap(), vec![inst_open, sp_hello]);
    }
    assert!(matches!(build_tok(&make_kvs(&[("tokenizer.ggml.metaspace.prepend_scheme", Md::Str("bogus".into()))], &scores)), Err(Error::Format(_))));

    // Fail-closed refusals: NaN score, wrong score length, and unmodelled `remove_extra_whitespaces = true`
    let mut bad_nan = scores.clone();
    bad_nan[0] = f32::NAN;
    assert!(matches!(build_tok(&make_kvs(&[], &bad_nan)), Err(Error::Format(_))));
    assert!(matches!(build_tok(&make_kvs(&[], &scores[..scores.len() - 1])), Err(Error::Format(_))));
    assert!(matches!(
        build_tok(&make_kvs(&[("tokenizer.ggml.remove_extra_whitespaces", Md::Bool(true))], &scores)),
        Err(Error::Unsupported(_))
    ));
}

/// Mistral Small 4's GGUF names its pre-tokenizer `pixtral`, which the reference reads as Tekken, as
/// it does `tekken`: marks join letters (the piece `e` + U+0301 is one vocabulary entry here, which
/// a letters-only pre-tokenizer would split in two), no contractions, BOS added, no merge table. The
/// reference's own ids for the same text under both names are identical (build 13368).
#[test]
fn pixtral_and_tekken_pre_tokenizers_join_marks_and_add_bos() {
    let mut tokens: Vec<String> = Vec::new();
    let mut extra = 0;
    for b in 0..256u32 {
        let printable = (0x21..=0x7e).contains(&b) || (0xa1..=0xac).contains(&b) || (0xae..=0xff).contains(&b);
        tokens.push(char::from_u32(if printable { b } else { extra += 1; 255 + extra }).unwrap().to_string());
    }
    // "e" + U+0301 (bytes 65 cc 81) as one entry, then BOS
    tokens.push([&tokens[0x65], &tokens[0xcc], &tokens[0x81]].map(String::as_str).concat());
    tokens.push("<s>".to_string());
    let refs: Vec<&str> = tokens.iter().map(String::as_str).collect();
    let mut types = vec![1; 257];
    types.push(3);
    let tok = |pre: &str| {
        let kvs: Vec<(&str, Md)> = vec![
            ("tokenizer.ggml.model", Md::Str("gpt2".into())),
            ("tokenizer.ggml.pre", Md::Str(pre.into())),
            ("tokenizer.ggml.tokens", strs(&refs)),
            ("tokenizer.ggml.token_type", Md::Arr(5, types.iter().map(|&t| Md::I32(t)).collect())),
            ("tokenizer.ggml.bos_token_id", Md::U32(257)),
        ];
        Tokenizer::from_gguf_header(&gguf::parse_header(&build(&kvs, &[], 32)).unwrap())
    };
    for pre in ["tekken", "pixtral"] {
        let t = tok(pre).unwrap();
        assert_eq!(t.encode("e\u{301}", true).unwrap(), [257, 256], "{pre}: a mark joins its letter");
        assert_eq!(t.adds_bos(), Some(257), "{pre}");
    }
}

/// Real Mistral Small 4 GGUF (`RUSTMLX_SMALL4_GGUF`, shard 1): the 131,072-token `pixtral`
/// vocabulary against the reference tokenizer's ids on the fixture corpus (build 13368).
#[test]
#[ignore]
fn real_mistral_small4_tokenizer_matches_gguf_reference() {
    let Ok(p) = std::env::var("RUSTMLX_SMALL4_GGUF") else {
        eprintln!("RUSTMLX_SMALL4_GGUF not set; skipped");
        return;
    };
    let g = Gguf::open(&p, Device::Gpu).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    assert_eq!(tok.vocab_size(), 131072);
    let n = check_cases(&tok, &fixture("mistral4_tok_cases.json"));
    eprintln!("{n} cases identical to the reference tokenizer");
}
