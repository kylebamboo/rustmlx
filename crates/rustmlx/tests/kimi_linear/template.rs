//! The Kimi-Linear chat template (Moonshot's `chat_template.jinja`, MIT) through the Jinja engine,
//! byte for byte against Python jinja2 renders (`scripts/gen_template_fixtures.py` conventions:
//! trim_blocks, lstrip_blocks, `tojson` without ASCII escaping).

use rustmlx::json::{self, Json};
use rustmlx::tokenizer::jinja::ChatTemplate;
use std::path::Path;

fn fixture(name: &str) -> Vec<u8> {
    std::fs::read(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name)).unwrap()
}

#[test]
fn template_renders_byte_exact_against_python_jinja2() {
    let Json::Object(cases) = json::parse_bytes(&fixture("kimi_linear_template_cases.json")).unwrap() else { panic!("cases are an object") };
    let t = ChatTemplate::parse(&String::from_utf8(fixture("kimi_linear_chat_template.jinja")).unwrap()).unwrap();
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
