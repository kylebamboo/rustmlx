#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Phase 4.2: the byte-level BPE tokenizer against Hugging Face `tokenizers`.
//! Fixtures (scripts/gen_tokenizer_fixtures.py): small tokenizers trained by HF in five
//! configurations, with HF's encodings and decodings of a fuzz corpus.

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
        // pre-tokenizer pieces exactly as HF's pre_tokenize_str (independent of the vocab,
        // so a split difference that BPE happens to hide is still caught)
        let pieces: Vec<&str> = c.get("pieces").and_then(Json::as_array).unwrap().iter().map(|p| p.as_str().unwrap()).collect();
        assert_eq!(tok.pre_tokenize(text), pieces, "{kind} pieces: {text:?}");
        match tok.encode(text, true) {
            Ok(ids) => {
                assert_eq!(ids, want, "{kind}: {text:?}");
                assert_eq!(tok.decode(&ids, false).unwrap(), c.get("decoded").and_then(Json::as_str).unwrap(), "{kind} decode: {text:?}");
                assert_eq!(tok.decode(&ids, true).unwrap(), c.get("decoded_skip").and_then(Json::as_str).unwrap(), "{kind} decode skip: {text:?}");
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

#[test]
fn qwen_style_matches_hf() {
    let (ok, refused) = check("qwen");
    assert!(ok > 450 && refused > 0, "{ok} matched, {refused} refused");
}

/// Qwen3.5's pattern joins `\p{M}` to letter runs (`[\p{L}\p{M}]+`, `[^\s\p{L}\p{M}\p{N}]`).
#[test]
fn qwen35_style_matches_hf() {
    let (ok, refused) = check("qwen35");
    assert!(ok > 350 && refused > 0, "{ok} matched, {refused} refused");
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
fn byte_level_prefix_space_is_per_piece() {
    assert_eq!(check("llama3_prefix").1, 0);
}

#[test]
fn absent_use_regex_means_true() {
    let (ok, _) = check("qwen_regex");
    assert!(ok > 450);
}

#[test]
fn long_pieces_are_fast() {
    let tok = Tokenizer::from_file(fixture("tokenizer_qwen.json")).unwrap();
    let t = std::time::Instant::now();
    let ids = tok.encode(&"a".repeat(200_000), false).unwrap();
    assert!(t.elapsed() < std::time::Duration::from_secs(2), "{:?} for one 200k-byte piece", t.elapsed());
    assert_eq!(tok.decode(&ids, false).unwrap().len(), 200_000);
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
    // bytes are exact for multi-byte characters
    let e = tok.encode("ж中", false).unwrap();
    assert_eq!(tok.decode_bytes(&e, false).unwrap(), "ж中".as_bytes());
    // a non-special added token goes through the byte map like any token (HF): "é" is the
    // byte-level character for byte 0xE9, so it decodes to that single (invalid) byte
    let e = tok.token_to_id("é").unwrap();
    assert_eq!(tok.decode_bytes(&[e], false).unwrap(), [0xe9]);
    assert_eq!(tok.decode(&[tok.token_to_id("Ġfoo").unwrap()], false).unwrap(), " foo");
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
    let m = base.get("model").unwrap().get("merges").unwrap().as_array().unwrap();
    let dup = Json::Array(vec![m[0].clone(), m[1].clone(), m[0].clone()]);
    assert!(edit(&["model", "merges"], dup).is_err(), "duplicate merges are refused");
    assert!(edit(&["model", "vocab"], s(r#"{"a": 4294967295}"#)).is_err(), "huge ids are refused, not allocated");
    let two = r#"{"type":"Sequence","processors":[{"type":"TemplateProcessing","single":[{"Sequence":{"id":"A","type_id":0}}],"special_tokens":{}},{"type":"TemplateProcessing","single":[{"Sequence":{"id":"A","type_id":0}}],"special_tokens":{}}]}"#;
    assert!(edit(&["post_processor"], s(two)).is_err());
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
