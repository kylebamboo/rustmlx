//! The GGUF vocabulary (`kimi-k2` pre-tokenizer) against the ids llama.cpp's tokenizer gives for a
//! text corpus (ignored; RUSTMLX_KIMI_VOCAB: any Kimi-Linear GGUF).

use rustmlx::json::{self, Json};

#[test]
#[ignore]
fn gguf_tokenizer_matches_reference_ids() {
    let path = std::env::var("RUSTMLX_KIMI_VOCAB").expect("RUSTMLX_KIMI_VOCAB");
    let g = rustmlx::gguf::Gguf::open(path, rustmlx::Device::Cpu).unwrap();
    let tok = rustmlx::tokenizer::Tokenizer::from_gguf(&g).unwrap();
    let raw = std::fs::read(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/kimi_linear_tok_cases.json")).unwrap();
    let Json::Object(cases) = json::parse_bytes(&raw).unwrap() else { panic!("cases are an object") };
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
