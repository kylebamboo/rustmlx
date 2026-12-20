//! A synthetic stand-in for the LFM2 chat template (written for this repository: the real one is under Liquid AI's
//! LFM Open License and is not committed) through the Jinja engine, byte for byte against Python jinja2 renders; the
//! REAL template gets the same check locally in `tests/real_template_local.rs`. Also the GGUF tokenizer (`lfm2`
//! pre-tokenizer) against the ids llama.cpp's tokenizer gives.

use rustmlx::json::{self, Json};
use rustmlx::tokenizer::jinja::ChatTemplate;
use std::path::Path;

fn fixture(name: &str) -> Vec<u8> {
    std::fs::read(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name)).unwrap()
}

#[test]
fn template_renders_byte_exact_against_python_jinja2() {
    let Json::Object(cases) = json::parse_bytes(&fixture("lfm2_template_cases.json")).unwrap() else { panic!("cases are an object") };
    let t = ChatTemplate::parse(&String::from_utf8(fixture("lfm2_chat_template.jinja")).unwrap()).unwrap();
    assert!(cases.len() >= 12);
    for (name, case) in &cases {
        let got = t.render_json(case.get("ctx").unwrap());
        match (case.get("out").and_then(Json::as_str), case.get("error").and_then(Json::as_str)) {
            (Some(want), _) => assert_eq!(got.unwrap(), want, "case {name}"),
            (None, Some(msg)) => assert!(format!("{:?}", got.unwrap_err()).contains(msg), "case {name}"),
            _ => panic!("case {name} has neither out nor error"),
        }
    }
}

/// Ids of the GGUF vocabulary against llama.cpp's (ignored; RUSTMLX_LFM2_VOCAB: any LFM2 GGUF).
#[test]
#[ignore]
fn gguf_tokenizer_matches_reference_ids() {
    let path = std::env::var("RUSTMLX_LFM2_VOCAB").expect("RUSTMLX_LFM2_VOCAB");
    let g = rustmlx::gguf::Gguf::open(path, rustmlx::Device::Cpu).unwrap();
    let tok = rustmlx::tokenizer::Tokenizer::from_gguf(&g).unwrap();
    let Json::Object(cases) = json::parse_bytes(&fixture("lfm2_tok_cases.json")).unwrap() else { panic!("cases are an object") };
    let mut bad = vec![];
    for (text, ids) in &cases {
        let want: Vec<u32> = ids.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
        let got = tok.encode_with(text, false, true).unwrap();
        if got != want {
            bad.push(format!("{text:?}: got {got:?}, want {want:?}"));
        }
    }
    assert!(bad.is_empty(), "{} of {} differ:\n{}", bad.len(), cases.len(), bad.join("\n"));
}
