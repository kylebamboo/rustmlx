//! Native tool-call formats beyond Qwen / Llama: Gemma 4, DeepSeek, GLM, Mistral, Kimi,
//! Nemotron and the Generic polyfill — family detection, streaming parsers, history rendering
//! round trips, forced / lazy / parallel grammars, in-band token decoding, template polyfills,
//! and the Jinja string-arguments retry path.
#![allow(clippy::unwrap_used, clippy::expect_used)]

#[path = "../common/mod.rs"]
mod common;

mod grammars;
mod parsers;
mod templates;

use rustmlx::json::{self, Json};
use rustmlx::serve::tools::{ToolDef, ToolFamily, ToolStreamParser};
use rustmlx::tokenizer::Tokenizer;

pub(crate) const DS_CALLS_BEGIN: &str = "<｜tool▁calls▁begin｜>";
pub(crate) const DS_CALLS_END: &str = "<｜tool▁calls▁end｜>";
pub(crate) const DS_CALL_BEGIN: &str = "<｜tool▁call▁begin｜>";
pub(crate) const DS_CALL_END: &str = "<｜tool▁call▁end｜>";
pub(crate) const DS_SEP: &str = "<｜tool▁sep｜>";

pub(crate) const KIMI_CALLS_BEGIN: &str = "<|tool_calls_section_begin|>";
pub(crate) const KIMI_CALLS_END: &str = "<|tool_calls_section_end|>";
pub(crate) const KIMI_CALL_BEGIN: &str = "<|tool_call_begin|>";
pub(crate) const KIMI_ARG: &str = "<|tool_call_argument_begin|>";
pub(crate) const KIMI_CALL_END: &str = "<|tool_call_end|>";

pub(crate) const ALL_FAMILIES: [ToolFamily; 10] = [
    ToolFamily::QwenJson,
    ToolFamily::Qwen4Xml,
    ToolFamily::LlamaPythonTag,
    ToolFamily::Gemma4,
    ToolFamily::DeepSeek,
    ToolFamily::Kimi,
    ToolFamily::Glm,
    ToolFamily::Mistral { args_tag: true },
    ToolFamily::Mistral { args_tag: false },
    ToolFamily::Generic,
];

pub(crate) fn defs() -> Vec<ToolDef> {
    let weather = json::parse(
        r#"{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"},
            "metric":{"type":"boolean"},"unit":{"type":"string","enum":["c","f"]}},"required":["city"]}"#,
    )
    .unwrap();
    let time = json::parse(r#"{"type":"object","properties":{"tz":{"type":"string"}}}"#).unwrap();
    vec![
        ToolDef { name: "get_weather".into(), description: "Weather".into(), parameters: weather, strict: false },
        ToolDef { name: "get_time".into(), description: "Time".into(), parameters: time, strict: false },
    ]
}

/// Feed `text` to a fresh parser in `chunk`-byte pieces (on char boundaries) and finish it.
pub(crate) fn run(family: ToolFamily, text: &str, chunk: usize) -> (String, Vec<(String, String)>, usize) {
    let mut p = ToolStreamParser::new(true, family, defs(), 7);
    let (mut content, mut n_deltas) = (String::new(), 0);
    let mut start = 0;
    while start < text.len() {
        let mut end = (start + chunk).min(text.len());
        while !text.is_char_boundary(end) {
            end += 1;
        }
        let (c, d) = p.push(&text[start..end]);
        content.push_str(&c);
        n_deltas += d.len();
        start = end;
    }
    let (c, d) = p.finish();
    content.push_str(&c);
    n_deltas += d.len();
    let calls = p.completed_calls().iter().map(|c| (c.name.clone(), c.arguments_json.clone())).collect();
    (content, calls, n_deltas)
}

/// Every chunking of `text` yields `want_content` and `want_calls`, and no tag fragment leaks.
pub(crate) fn check(family: ToolFamily, text: &str, want_content: &str, want_calls: &[(&str, &str)]) {
    for chunk in [1, 2, 3, 5, 7, 11, text.len().max(1)] {
        let (content, calls, n_deltas) = run(family, text, chunk);
        assert_eq!(content, want_content, "{family:?} chunk={chunk}: content");
        let got: Vec<(&str, &str)> = calls.iter().map(|(n, a)| (n.as_str(), a.as_str())).collect();
        assert_eq!(got, want_calls, "{family:?} chunk={chunk}: calls");
        assert_eq!(n_deltas, 2 * want_calls.len(), "{family:?} chunk={chunk}: deltas");
    }
}

fn gpt2_byte_char(b: u8) -> char {
    let direct = |x: u8| (33..=126).contains(&x) || (161..=172).contains(&x) || x >= 174;
    if direct(b) {
        b as char
    } else {
        char::from_u32(256 + (0..b).filter(|&p| !direct(p)).count() as u32).unwrap()
    }
}

/// Byte-level BPE tokenizer with one token per byte (ids `0..256`) plus `special` from id 256.
pub(crate) fn synthetic_tok_with(special: &[&str], chat_template: Option<&str>) -> Tokenizer {
    use rustmlx::gguf::{ArrayValue, Header, Value};
    let mut tokens: Vec<String> = (0..=255u8).map(|b| gpt2_byte_char(b).to_string()).collect();
    let mut types = vec![1i32; 256];
    for sp in special {
        tokens.push((*sp).into());
        types.push(3);
    }
    let mut metadata = vec![
        ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
        ("tokenizer.ggml.pre".into(), Value::String("qwen2".into())),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(tokens))),
        ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(types))),
        ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(vec![]))),
    ];
    if let Some(ct) = chat_template {
        metadata.push(("tokenizer.chat_template".into(), Value::String(ct.into())));
    }
    Tokenizer::from_gguf_header(&Header { version: 3, alignment: 32, metadata, tensors: vec![], data_start: 32 }).unwrap()
}

pub(crate) fn synthetic_tok(special: &[&str]) -> Tokenizer {
    synthetic_tok_with(special, None)
}

pub(crate) fn tool_request() -> Json {
    json::parse(
        r#"{"messages":[
            {"role":"system","content":"Be brief."},
            {"role":"user","content":"Time?"},
            {"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"get_time","arguments":"{\"tz\":\"UTC\"}"}}]},
            {"role":"tool","tool_call_id":"c1","content":"12:00"}],
          "tools":[{"type":"function","function":{"name":"get_time","parameters":{"type":"object","properties":{"tz":{"type":"string"}}}}}]}"#,
    )
    .unwrap()
}
