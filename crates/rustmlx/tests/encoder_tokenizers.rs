//! SentencePiece Unigram semantics shared with Hugging Face `tokenizers` (Metaspace prefixing,
//! the Viterbi unknown candidate) and the GGUF `"t5"` vocabulary (the GGUF reference's UGM).

#![allow(clippy::unwrap_used, clippy::expect_used)]

use rustmlx::gguf::{ArrayValue, Header, Value};
use rustmlx::tokenizer::Tokenizer;

fn from_json(s: &str) -> Tokenizer {
    Tokenizer::from_json(&rustmlx::json::parse_bytes(s.as_bytes()).unwrap()).unwrap()
}

/// XLM-R / BGE-M3 (`Metaspace` without `WhitespaceSplit`): HF replaces ' ' by '▁' first and
/// prepends '▁' only if the piece does not already start with one, so the segment after
/// `<mask>` (" of France.") gets no second '▁'.
#[test]
fn metaspace_without_whitespace_split_prefixes_once() {
    let tok = from_json(
        r#"{
      "version": "1.0",
      "normalizer": null,
      "pre_tokenizer": { "type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": true },
      "post_processor": null,
      "decoder": { "type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": true },
      "added_tokens": [
        { "id": 0, "content": "<s>", "special": true, "normalized": false },
        { "id": 1, "content": "<pad>", "special": true, "normalized": false },
        { "id": 2, "content": "</s>", "special": true, "normalized": false },
        { "id": 3, "content": "<unk>", "special": true, "normalized": false },
        { "id": 11, "content": "<mask>", "special": true, "normalized": false, "lstrip": true }
      ],
      "model": { "type": "Unigram", "unk_id": 3, "vocab": [
        ["<s>", 0.0], ["<pad>", 0.0], ["</s>", 0.0], ["<unk>", 0.0], ["▁", -3.0], ["▁Paris", -1.0],
        ["▁is", -1.0], ["▁the", -1.0], ["▁of", -1.0], ["▁France", -1.0], [".", -2.0], ["<mask>", 0.0]
      ] }
    }"#,
    );
    assert_eq!(tok.encode("Paris is the <mask> of France.", false).unwrap(), [5, 6, 7, 11, 8, 9, 10]);
    assert_eq!(tok.encode(" of France.", false).unwrap(), [8, 9, 10]);
    assert_eq!(tok.encode("of France.", false).unwrap(), [8, 9, 10]);
}

/// SentencePiece / HF Unigram: the unknown candidate is added for a character whenever no
/// single-character piece covers it, even if a longer piece starts there. Here `x` begins
/// the (very unlikely) `xy`, but `<unk> yz` is the better path.
#[test]
fn viterbi_offers_unknown_when_no_single_char_piece() {
    let tok = from_json(
        r#"{
      "version": "1.0",
      "normalizer": null,
      "pre_tokenizer": { "type": "Metaspace", "replacement": "▁", "prepend_scheme": "always" },
      "post_processor": null,
      "decoder": null,
      "added_tokens": [{ "id": 0, "content": "<unk>", "special": true, "normalized": false }],
      "model": { "type": "Unigram", "unk_id": 0, "vocab": [
        ["<unk>", 0.0], ["▁", -2.0], ["xy", -100.0], ["yz", -1.0]
      ] }
    }"#,
    );
    // unk score = min(-100) - 10 = -110: [▁, <unk>, yz] = -113 beats [▁, xy, <unk>] = -212
    assert_eq!(tok.encode("xyz", false).unwrap(), [1, 0, 3]);
}

/// Pieces are at most `max_piece_bytes` long, but the candidate scan must stop on a character
/// boundary: here the 3-byte window after `a` ends inside the next `▁` (this used to panic).
#[test]
fn viterbi_piece_window_never_splits_a_character() {
    let tok = from_json(
        r#"{
      "version": "1.0", "normalizer": null, "post_processor": null, "decoder": null,
      "pre_tokenizer": { "type": "Metaspace", "replacement": "▁", "prepend_scheme": "always" },
      "added_tokens": [{ "id": 0, "content": "<unk>", "special": true, "normalized": false }],
      "model": { "type": "Unigram", "unk_id": 0, "vocab": [["<unk>", 0.0], ["▁", -1.0], ["a", -1.0], ["b", -1.0], ["abc", -1.0]] }
    }"#,
    );
    assert_eq!(tok.encode("a b", false).unwrap(), [1, 2, 1, 3]);
}

fn t5_header(extra: Vec<(&str, Value)>) -> Header {
    let toks = ["<pad>", "</s>", "<unk>", "▁", "▁hello", "▁world", "h", "e", "l", "o", "<extra_id_0>", "lo"];
    let types = vec![3, 3, 2, 1, 1, 1, 1, 1, 1, 1, 3, 1];
    let scores = vec![0.0, 0.0, 0.0, -3.0, -1.0, -1.2, -4.0, -4.0, -4.0, -4.0, 0.0, -2.5];
    let mut metadata: Vec<(String, Value)> = vec![
        ("general.architecture".into(), Value::String("t5encoder".into())),
        ("tokenizer.ggml.model".into(), Value::String("t5".into())),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(toks.iter().map(|s| s.to_string()).collect()))),
        ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(types))),
        ("tokenizer.ggml.scores".into(), Value::Array(ArrayValue::F32(scores))),
        ("tokenizer.ggml.add_space_prefix".into(), Value::Bool(true)),
        ("tokenizer.ggml.remove_extra_whitespaces".into(), Value::Bool(true)),
    ];
    for (k, v) in extra {
        metadata.retain(|(key, _)| key != k);
        metadata.push((k.to_string(), v));
    }
    Header { version: 3, alignment: 32, data_start: 0, metadata, tensors: vec![] }
}

/// GGUF `"t5"` (T5 / GTR-T5 encoders, XLM-R GGUFs): the GGUF reference's UGM tokenizer.
#[test]
fn gguf_t5_unigram_tokenizer() {
    let tok = Tokenizer::from_gguf_header(&t5_header(vec![])).unwrap();
    // EOS appended by default, no BOS
    assert_eq!(tok.encode("hello world", true).unwrap(), [4, 5, 1]);
    assert_eq!(tok.encode("hello world", false).unwrap(), [4, 5]);
    // remove_extra_whitespaces: leading / repeated / trailing spaces collapse
    assert_eq!(tok.encode("  hello   world ", false).unwrap(), [4, 5]);
    // control tokens split out first; each plain fragment gets its own space prefix
    assert_eq!(tok.encode("hello<extra_id_0>world", false).unwrap(), [4, 10, 5]);
    // pieces: "▁" + h e lo (lo beats l o: -2.5 > -8)
    assert_eq!(tok.encode("hello", false).unwrap(), [4]);
    assert_eq!(tok.encode("helo", false).unwrap(), [3, 6, 7, 11]);
    // unknown characters fuse into one <unk>
    assert_eq!(tok.encode("hello qq", false).unwrap(), [4, 3, 2]);
    assert_eq!(tok.decode(&[4, 5, 1], true).unwrap(), "hello world");
    assert_eq!(Tokenizer::gguf_bos(&t5_header(vec![])).unwrap(), None);

    // flags from the file: no space prefix, no whitespace merging, BOS on, EOS off
    let tok = Tokenizer::from_gguf_header(&t5_header(vec![
        ("tokenizer.ggml.add_space_prefix", Value::Bool(false)),
        ("tokenizer.ggml.remove_extra_whitespaces", Value::Bool(false)),
        ("tokenizer.ggml.add_bos_token", Value::Bool(true)),
        ("tokenizer.ggml.bos_token_id", Value::U32(0)),
        ("tokenizer.ggml.add_eos_token", Value::Bool(false)),
    ]))
    .unwrap();
    assert_eq!(tok.encode("hello world", true).unwrap(), [0, 6, 7, 8, 11, 5]);
    // two spaces: the first is a lone "▁", the second starts "▁world"
    assert_eq!(tok.encode("hello  world", false).unwrap(), [6, 7, 8, 11, 3, 5]);
}
