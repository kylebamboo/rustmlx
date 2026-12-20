#![allow(clippy::unwrap_used, clippy::expect_used)]
//! A synthetic Mistral Small 4 style template (`tests/fixtures/mistral_small4_template.jinja`, written for
//! this repository with the control tokens and Jinja features of the real one) rendered by the Jinja engine
//! against jinja2 goldens (HF environment: trim/lstrip blocks, `scripts/gen_template_fixtures.py`):
//! `[MODEL_SETTINGS]` with `reasoning_effort` none (the default) or high, system prompt, tools, tool calls and
//! results, thinking chunks. Any other effort is the template's own error. The real template is checked
//! against the same inputs by `tests/real_template_local.rs` when the model file is on disk.

use rustmlx::json;
use rustmlx::tokenizer::jinja::ChatTemplate;
use std::path::PathBuf;

fn fx(n: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(n)
}

#[test]
fn small4_template_matches_jinja2_goldens() {
    let t = ChatTemplate::parse(&std::fs::read_to_string(fx("mistral_small4_template.jinja")).unwrap()).unwrap();
    let g = json::parse_bytes(&std::fs::read(fx("mistral_small4_template_golden.json")).unwrap()).unwrap();
    let cases = g.as_array().unwrap();
    assert_eq!(cases.len(), 6);
    for (i, c) in cases.iter().enumerate() {
        let got = t.render_json(c.get("ctx").unwrap());
        match (c.get("out").and_then(json::Json::as_str), c.get("error").and_then(json::Json::as_str)) {
            (Some(want), _) => assert_eq!(got.unwrap(), want, "case {i}"),
            (None, Some(msg)) => assert!(format!("{:?}", got.unwrap_err()).contains(msg), "case {i}"),
            _ => panic!("case {i} has neither out nor error"),
        }
    }
}

#[test]
fn small4_template_rejects_other_reasoning_efforts() {
    let t = ChatTemplate::parse(&std::fs::read_to_string(fx("mistral_small4_template.jinja")).unwrap()).unwrap();
    let ctx = json::parse_bytes(br#"{"messages":[{"role":"user","content":"x"}],"reasoning_effort":"low"}"#).unwrap();
    let err = t.render_json(&ctx).unwrap_err().to_string();
    assert!(err.contains("reasoning_effort must be none or high"), "{err}");
}

/// The server maps the wider OpenAI effort vocabulary onto the template's `none` / `high`, so a
/// client never gets the template's own error for `low` / `medium` / ...
#[test]
fn serve_maps_reasoning_effort_words_onto_the_small4_template_levels() {
    use rustmlx::serve::chat::{ChatMessage, ChatRenderConfig};
    use rustmlx::serve::tools::{ToolChoice, ToolFamily};
    let tok = rustmlx::tokenizer::Tokenizer::from_file(fx("mistral4_tiny/tokenizer.json")).unwrap();
    let tmpl = std::fs::read_to_string(fx("mistral_small4_template.jinja")).unwrap();
    let cfg = ChatRenderConfig::build(&tok, false, true, Some(&tmpl), None).unwrap();
    assert!(cfg.default_small4_effort);
    let msgs = vec![ChatMessage { role: "user".into(), content: "hi".into(), reasoning: String::new(), cache_prefix_bytes: None }];
    let render = |body: &str| {
        let root = json::parse(body).unwrap();
        let enc = cfg.encode_openai_request(&tok, &root, &msgs, &[], &ToolChoice::Auto, ToolFamily::detect(&tok, false), false).unwrap();
        tok.decode(&enc.tokens, false).unwrap()
    };
    for (word, level) in [("low", "none"), ("minimal", "none"), ("none", "none"), ("medium", "high"), ("high", "high"), ("xhigh", "high")] {
        let out = render(&format!(r#"{{"messages":[{{"role":"user","content":"hi"}}],"reasoning_effort":"{word}"}}"#));
        assert!(out.contains(&format!(r#"{{"reasoning_effort": "{level}"}}"#)), "{word}: {out}");
    }
    // through chat_template_kwargs too, and absent = the template's default
    let out = render(r#"{"messages":[{"role":"user","content":"hi"}],"chat_template_kwargs":{"reasoning_effort":"medium"}}"#);
    assert!(out.contains(r#"{"reasoning_effort": "high"}"#), "{out}");
    let out = render(r#"{"messages":[{"role":"user","content":"hi"}]}"#);
    assert!(out.contains(r#"{"reasoning_effort": "none"}"#), "{out}");
}
