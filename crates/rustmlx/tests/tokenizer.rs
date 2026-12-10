#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Phase 4.2: the byte-level BPE tokenizer against Hugging Face `tokenizers`.
//! Fixtures (scripts/gen_tokenizer_fixtures.py): three small tokenizers trained by HF with
//! Qwen-, Llama-3- and GPT-2-style pre-tokenization, and HF's encodings of a fuzz corpus.

use rustmlx::json::{self, Json};
use rustmlx::tokenizer::Tokenizer;
use rustmlx::Error;
use std::path::PathBuf;

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name)
}

fn check(kind: &str) -> (usize, usize) {
    let tok = Tokenizer::from_file(fixture(&format!("tokenizer_{kind}.json"))).unwrap();
    let cases = json::parse_bytes(&std::fs::read(fixture(&format!("tokenizer_{kind}_cases.json"))).unwrap()).unwrap();
    let (mut ok, mut refused) = (0, 0);
    for c in cases.as_array().unwrap() {
        let text = c.get("text").and_then(Json::as_str).unwrap();
        let want: Vec<u32> = c.get("ids").and_then(Json::as_array).unwrap().iter().map(|i| i.as_u64().unwrap() as u32).collect();
        let unstable = c.get("nfc_unstable").and_then(Json::as_bool).unwrap();
        match tok.encode(text, true) {
            Ok(ids) => {
                assert_eq!(ids, want, "{kind}: {text:?}");
                // decoding (keeping specials) restores the text exactly
                let body = if kind == "llama3" { &ids[1..] } else { &ids[..] };
                assert_eq!(tok.decode(body, false).unwrap(), if kind == "gpt2" { format_gpt2(text) } else { text.to_string() }, "{kind} decode: {text:?}");
                ok += 1;
            }
            Err(Error::Unsupported(_)) if unstable => refused += 1,
            Err(e) => panic!("{kind}: {text:?}: {e}"),
        }
        if unstable {
            assert!(tok.encode(text, true).is_err(), "{kind}: NFC-unstable text must be refused: {text:?}");
        }
    }
    (ok, refused)
}

/// GPT-2-style with add_prefix_space: each segment between added tokens gains a space.
fn format_gpt2(text: &str) -> String {
    let mut out = String::new();
    for (i, seg) in text.split("<|endoftext|>").enumerate() {
        if i > 0 {
            out.push_str("<|endoftext|>");
        }
        if !seg.is_empty() && !seg.starts_with(' ') {
            out.push(' ');
        }
        out.push_str(seg);
    }
    out
}

#[test]
fn qwen_style_matches_hf() {
    let (ok, refused) = check("qwen");
    assert!(ok > 450 && refused > 0, "{ok} matched, {refused} refused");
}

#[test]
fn llama3_style_matches_hf() {
    assert_eq!(check("llama3").1, 0);
}

#[test]
fn gpt2_style_matches_hf() {
    assert_eq!(check("gpt2").1, 0);
}

#[test]
fn special_tokens_and_lookup() {
    let tok = Tokenizer::from_file(fixture("tokenizer_qwen.json")).unwrap();
    let start = tok.token_to_id("<|im_start|>").unwrap();
    let ids = tok.encode("<|im_start|>user", false).unwrap();
    assert_eq!(ids[0], start);
    assert_eq!(tok.decode(&ids, true).unwrap(), "user", "skip_special_tokens");
    assert_eq!(tok.id_to_token(start), Some("<|im_start|>"));
    assert!(tok.decode(&[u32::MAX], false).is_err());
    // a split multi-byte character decodes lossily; the bytes are exact
    let e = tok.encode("é", false).unwrap();
    assert_eq!(tok.decode_bytes(&e, false).unwrap(), "é".as_bytes());
    let llama = Tokenizer::from_file(fixture("tokenizer_llama3.json")).unwrap();
    assert_eq!(llama.encode("hi", true).unwrap()[0], llama.token_to_id("<|begin_of_text|>").unwrap());
    assert_eq!(llama.encode("hi", false).unwrap(), llama.encode("hi", true).unwrap()[1..]);
}

#[test]
fn unsupported_configurations_are_refused() {
    let base = json::parse_bytes(&std::fs::read(fixture("tokenizer_qwen.json")).unwrap()).unwrap();
    let edit = |path: &[&str], v: Json| {
        let mut j = base.clone();
        let mut cur = &mut j;
        for (i, k) in path.iter().enumerate() {
            let Json::Object(m) = cur else { panic!() };
            let pos = m.iter().position(|(kk, _)| kk == k).unwrap();
            if i == path.len() - 1 {
                m[pos].1 = v.clone();
                break;
            }
            cur = &mut m[pos].1;
        }
        Tokenizer::from_json(&j)
    };
    let s = |x: &str| json::parse(x).unwrap();
    assert!(Tokenizer::from_json(&base).is_ok());
    assert!(edit(&["normalizer"], s(r#"{"type":"NFKC"}"#)).is_err());
    assert!(edit(&["decoder"], s(r#"{"type":"WordPiece"}"#)).is_err());
    assert!(edit(&["model", "dropout"], s("0.1")).is_err());
    assert!(edit(&["model", "byte_fallback"], s("true")).is_err());
    assert!(edit(&["post_processor"], s(r#"{"type":"BertProcessing"}"#)).is_err());
    let other_split = r#"{"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"\\s+"},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}]}"#;
    assert!(edit(&["pre_tokenizer"], s(other_split)).is_err(), "unknown regex is refused, not approximated");
    assert!(edit(&["model", "merges"], s(r#"[["zz_not_in_vocab", "q"]]"#)).is_err());
}

/// The real Qwen3 tokenizer: `RUSTMLX_MODEL_DIR=... cargo test -p rustmlx --test tokenizer -- --ignored`
#[test]
#[ignore]
fn real_qwen3_tokenizer() {
    let dir = PathBuf::from(std::env::var("RUSTMLX_MODEL_DIR").expect("set RUSTMLX_MODEL_DIR"));
    let tok = Tokenizer::from_file(dir.join("tokenizer.json")).unwrap();
    // reference ids from Hugging Face tokenizers 0.23.3 (Qwen3 tokenizer)
    let ids = tok.encode("Hello, world! I'm here.\n\n  def f(x): return 42", false).unwrap();
    assert_eq!(ids, [9707, 11, 1879, 0, 358, 2776, 1588, 382, 220, 707, 282, 2075, 1648, 470, 220, 19, 17]);
    assert_eq!(tok.decode(&ids, false).unwrap(), "Hello, world! I'm here.\n\n  def f(x): return 42");
    let chat = tok.encode("<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n", false).unwrap();
    assert_eq!(chat[0], tok.token_to_id("<|im_start|>").unwrap());
}
