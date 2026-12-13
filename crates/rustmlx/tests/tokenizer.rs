#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Phase 4.2: the byte-level BPE tokenizer against Hugging Face `tokenizers`.
//! Fixtures (scripts/gen_tokenizer_fixtures.py): small tokenizers trained by HF in five
//! configurations, with HF's encodings and decodings of a fuzz corpus.

use rustmlx::json::{self, Json};
use rustmlx::tokenizer::{Tokenizer, normalize_nfc};
use std::borrow::Cow;
use std::path::PathBuf;

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name)
}

fn check(kind: &str) -> (usize, usize) {
    let tok = Tokenizer::from_file(fixture(&format!("tokenizer_{kind}.json"))).unwrap();
    let cases = json::parse_bytes(&std::fs::read(fixture(&format!("tokenizer_{kind}_cases.json"))).unwrap()).unwrap();
    let (mut ok, mut unstable_ok) = (0, 0);
    for c in cases.as_array().unwrap() {
        let text = c.get("text").and_then(Json::as_str).unwrap();
        let want: Vec<u32> = c.get("ids").and_then(Json::as_array).unwrap().iter().map(|i| i.as_u64().unwrap() as u32).collect();
        let unstable = c.get("nfc_unstable").and_then(Json::as_bool).unwrap();
        // pre-tokenizer pieces exactly as HF's pre_tokenize_str (independent of the vocab,
        // so a split difference that BPE happens to hide is still caught)
        let pieces: Vec<&str> = c.get("pieces").and_then(Json::as_array).unwrap().iter().map(|p| p.as_str().unwrap()).collect();
        assert_eq!(tok.pre_tokenize(text), pieces, "{kind} pieces: {text:?}");
        let ids = tok.encode(text, true).unwrap_or_else(|e| panic!("{kind}: {text:?}: {e}"));
        assert_eq!(ids, want, "{kind}: {text:?}");
        assert_eq!(tok.decode(&ids, false).unwrap(), c.get("decoded").and_then(Json::as_str).unwrap(), "{kind} decode: {text:?}");
        assert_eq!(tok.decode(&ids, true).unwrap(), c.get("decoded_skip").and_then(Json::as_str).unwrap(), "{kind} decode skip: {text:?}");
        ok += 1;
        if unstable {
            unstable_ok += 1;
        }
    }
    (ok, unstable_ok)
}

#[test]
fn qwen_style_matches_hf() {
    let (ok, unstable_ok) = check("qwen");
    assert!(ok > 500 && unstable_ok >= 35, "{ok} matched ({unstable_ok} NFC-normalised)");
}

/// Qwen3.5's pattern joins `\p{M}` to letter runs (`[\p{L}\p{M}]+`, `[^\s\p{L}\p{M}\p{N}]`).
#[test]
fn qwen35_style_matches_hf() {
    let (ok, unstable_ok) = check("qwen35");
    assert!(ok > 500 && unstable_ok >= 160, "{ok} matched ({unstable_ok} NFC-normalised)");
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

/// DeepSeek-R1-Distill-Qwen replaces Qwen's added tokens with fullwidth-bar chat/BOS/EOS tokens
/// (`special: true` on BOS/EOS, `special: false` on `<｜User｜>`, `<｜Assistant｜>`, `<think>`,
/// `</think>`) and keeps the Qwen pre-tokenizer and `ByteLevel` post-processor (no automatic BOS).
#[test]
fn deepseek_r1_distill_special_tokens_and_chat_format() {
    let mut j = json::parse_bytes(&std::fs::read(fixture("tokenizer_qwen.json")).unwrap()).unwrap();
    let max_id = j.get("model").unwrap().get("vocab").unwrap().as_object().unwrap().iter().map(|(_, v)| v.as_u64().unwrap()).max().unwrap();
    let base = max_id + 1;
    let added = format!(
        r#"[
          {{"id":{},"content":"<｜end▁of▁sentence｜>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}},
          {{"id":{},"content":"<｜User｜>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":false}},
          {{"id":{},"content":"<｜Assistant｜>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":false}},
          {{"id":{},"content":"<｜begin▁of▁sentence｜>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}},
          {{"id":{},"content":"<think>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":false}},
          {{"id":{},"content":"</think>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":false}}
        ]"#,
        base,
        base + 1,
        base + 2,
        base + 3,
        base + 4,
        base + 5
    );
    let Json::Object(fields) = &mut j else { panic!() };
    let pos = fields.iter().position(|(k, _)| k == "added_tokens").unwrap();
    fields[pos].1 = json::parse(&added).unwrap();
    let tok = Tokenizer::from_json(&j).unwrap();
    // Chat-wrapped prompt (`encode(_, false)`): BOS is written explicitly in the template.
    // Note: official DeepSeek-R1-Distill `tokenizer.json` has a `ByteLevel` post-processor
    // (no `TemplateProcessing`), while `tokenizer_config.json` sets `add_bos_token: true`
    // (honoured by GGUF tokenizers, not by `Tokenizer::from_file`).
    let prompt = "<｜begin▁of▁sentence｜><｜User｜>What is 2+2?<｜Assistant｜><think>\n4</think>4<｜end▁of▁sentence｜>";
    let ids = tok.encode(prompt, false).unwrap();
    assert_eq!(ids[0], tok.token_to_id("<｜begin▁of▁sentence｜>").unwrap());
    assert_eq!(ids[1], tok.token_to_id("<｜User｜>").unwrap());
    assert!(ids.contains(&tok.token_to_id("<｜Assistant｜>").unwrap()));
    assert!(ids.contains(&tok.token_to_id("<think>").unwrap()));
    assert!(ids.contains(&tok.token_to_id("</think>").unwrap()));
    assert_eq!(*ids.last().unwrap(), tok.token_to_id("<｜end▁of▁sentence｜>").unwrap());
    assert_eq!(tok.decode(&ids, false).unwrap(), prompt);
    // skip_special_tokens strips BOS/EOS (special: true) while keeping role and think tags (special: false)
    assert_eq!(tok.decode(&ids, true).unwrap(), "<｜User｜>What is 2+2?<｜Assistant｜><think>\n4</think>4");

    // DeepSeek-R1-Distill-Llama keeps Llama-3 `<|start_header_id|>` alongside DeepSeek
    // `<｜User｜>`/`<｜Assistant｜>` and renames BOS to `<｜begin▁of▁sentence｜>`: DeepSeek tokens
    // must take precedence over `<|start_header_id|>`.
    let added_llama = format!(
        r#"[
            {{"id": {}, "content": "<｜begin▁of▁sentence｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}},
            {{"id": {}, "content": "<｜end▁of▁sentence｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}},
            {{"id": {}, "content": "<|start_header_id|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}},
            {{"id": {}, "content": "<|end_header_id|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}},
            {{"id": {}, "content": "<｜User｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false}},
            {{"id": {}, "content": "<｜Assistant｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false}},
            {{"id": {}, "content": "<think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false}},
            {{"id": {}, "content": "</think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false}}
        ]"#,
        base,
        base + 1,
        base + 2,
        base + 3,
        base + 4,
        base + 5,
        base + 6,
        base + 7
    );
    let Json::Object(fields) = &mut j else { panic!() };
    fields[pos].1 = json::parse(&added_llama).unwrap();
    let tok_dl = Tokenizer::from_json(&j).unwrap();
    assert!(tok_dl.token_to_id("<|start_header_id|>").is_some());
    assert!(tok_dl.token_to_id("<｜User｜>").is_some() && tok_dl.token_to_id("<｜Assistant｜>").is_some());
    assert!(tok_dl.token_to_id("<|begin_of_text|>").is_none());
    let dl_prompt = "<｜begin▁of▁sentence｜><｜User｜>Hi<｜Assistant｜><think>\n";
    let dl_ids = tok_dl.encode(dl_prompt, false).unwrap();
    assert_eq!(dl_ids[0], tok_dl.token_to_id("<｜begin▁of▁sentence｜>").unwrap());
    assert_eq!(dl_ids[1], tok_dl.token_to_id("<｜User｜>").unwrap());
    assert_eq!(tok_dl.decode(&dl_ids, false).unwrap(), dl_prompt);
}

/// Real DeepSeek-R1-Distill-Qwen tokenizer:
/// `RUSTMLX_DEEPSEEK_R1_QWEN_7B=<dir> cargo test -p rustmlx --test tokenizer real_deepseek -- --ignored`
#[test]
#[ignore]
fn real_deepseek_r1_qwen_tokenizer() {
    let Ok(dir) = std::env::var("RUSTMLX_DEEPSEEK_R1_QWEN_7B").or_else(|_| std::env::var("RUSTMLX_DEEPSEEK_R1_QWEN_14B")) else {
        eprintln!("RUSTMLX_DEEPSEEK_R1_QWEN_7B / _14B not set; skipped");
        return;
    };
    let tok = Tokenizer::from_file(PathBuf::from(dir).join("tokenizer.json")).unwrap();
    assert_eq!(tok.token_to_id("<｜end▁of▁sentence｜>"), Some(151643));
    assert_eq!(tok.token_to_id("<｜User｜>"), Some(151644));
    assert_eq!(tok.token_to_id("<｜Assistant｜>"), Some(151645));
    assert_eq!(tok.token_to_id("<｜begin▁of▁sentence｜>"), Some(151646));
    assert_eq!(tok.token_to_id("<think>"), Some(151648));
    assert_eq!(tok.token_to_id("</think>"), Some(151649));
    let prompt = "<｜begin▁of▁sentence｜><｜User｜>What is 2+2?<｜Assistant｜><think>\n";
    let ids = tok.encode(prompt, false).unwrap();
    assert_eq!(&ids[..2], &[151646, 151644]);
    assert_eq!(*ids.last().unwrap(), tok.encode("\n", false).unwrap()[0]);
    assert_eq!(tok.decode(&ids, false).unwrap(), prompt);
    assert_eq!(tok.decode(&ids, true).unwrap(), "<｜User｜>What is 2+2?<｜Assistant｜><think>\n");
}

#[test]
fn normalize_nfc_uax15_edge_cases() {
    // Fast path borrows ASCII and already-NFC strings without allocating.
    assert!(matches!(normalize_nfc("Hello, world! 123"), Cow::Borrowed(_)));
    assert!(matches!(normalize_nfc("café 中文 Привет 😀"), Cow::Borrowed(_)));

    // Decomposition + canonical ordering + unblocked vs blocked starter composition:
    // a + dot_below (ccc=220) + circumflex (ccc=230) -> â (00E2) + dot_below -> ậ (1EAD),
    // and reversed mark order a + circumflex (230) + dot_below (220) reorders to 220, 230 -> ậ!
    assert_eq!(normalize_nfc("a\u{0323}\u{0302}"), "\u{1EAD}");
    assert_eq!(normalize_nfc("a\u{0302}\u{0323}"), "\u{1EAD}");
    // Same combining class (ccc=230 blocks ccc=230): a + grave (230) + circumflex (230) -> à + circumflex.
    assert_eq!(normalize_nfc("a\u{0300}\u{0302}"), "\u{00E0}\u{0302}");
    // Recursive multi-step decomposition/recomposition: Ế (1EBE) <-> E + circumflex + acute.
    assert_eq!(normalize_nfc("E\u{0302}\u{0301}"), "\u{1EBE}");

    // Hangul Jamo L+V -> LV, L+V+T -> LVT, LV+T -> LVT, and combining-mark blocking L + acute + V.
    assert_eq!(normalize_nfc("\u{1100}\u{1161}"), "\u{AC00}");
    assert_eq!(normalize_nfc("\u{1100}\u{1161}\u{11A8}"), "\u{AC01}");
    assert_eq!(normalize_nfc("\u{AC00}\u{11A8}"), "\u{AC01}");
    assert_eq!(normalize_nfc("\u{1100}\u{0301}\u{1161}"), "\u{1100}\u{0301}\u{1161}");

    // Singletons & Full_Composition_Exclusion:
    // Angstrom sign U+212B -> U+00C5 (Å); Ohm sign U+2126 -> U+03A9 (Ω)
    assert_eq!(normalize_nfc("\u{212B}\u{2126}"), "\u{00C5}\u{03A9}");
    // Composition exclusions stay decomposed (Hebrew U+FB1D, Devanagari U+0958, Greek U+0344).
    assert_eq!(normalize_nfc("\u{FB1D}"), "\u{05D9}\u{05B4}");
    assert_eq!(normalize_nfc("\u{0958}"), "\u{0915}\u{093C}");
    assert_eq!(normalize_nfc("\u{0344}"), "\u{0308}\u{0301}");
    // Compatibility decompositions are untouched under NFC (NFKC-only): ﬁ (FB01), ² (00B2).
    assert_eq!(normalize_nfc("\u{FB01}\u{00B2}"), "\u{FB01}\u{00B2}");

    // End-to-end NFC tokenizer identity: NFD and NFC encode to identical token IDs.
    let tok = Tokenizer::from_file(fixture("tokenizer_qwen35.json")).unwrap();
    assert_eq!(
        tok.encode("caf\u{0065}\u{0301} na\u{0069}\u{0308}ve \u{1100}\u{1161}\u{11A8}", true).unwrap(),
        tok.encode("caf\u{00E9} na\u{00EF}ve \u{AC01}", true).unwrap()
    );
}
