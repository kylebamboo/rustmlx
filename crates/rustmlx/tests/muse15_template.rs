//! A synthetic Muse Glimmer 1.5 style chat template (`tests/fixtures/muse15_chat_template.jinja`, written
//! for this repository: the real template's control tokens, channels, tool sections and Jinja features with
//! placeholder prose of our own) through the Jinja engine, byte for byte against renders made with
//! Python jinja2 3.1.6 (`scripts/gen_template_fixtures.py`; `tests/real_template_local.rs` repeats the
//! comparison on the real template when the model file is on disk; `ImmutableSandboxedEnvironment`, `trim_blocks`,
//! `lstrip_blocks`, the `{% generation %}` tag as a pass-through, HF-style `tojson`): plain chat, system / developer
//! roles, tools with namespaces and deferred functions, reasoning history, commentary, images,
//! timestamps, response formats, and the errors the template raises. A second test checks how a
//! request's reasoning controls reach the template.
#![allow(clippy::unwrap_used, clippy::expect_used)]

#[path = "support/agentic.rs"]
mod agentic;
#[path = "support/scripted.rs"]
mod scripted;

use rustmlx::json::{self, Json};
use rustmlx::serve::chat::{ChatRenderConfig, parse_messages, thinking_disabled};
use rustmlx::serve::tools::{ToolChoice, ToolFamily};
use rustmlx::tokenizer::jinja::ChatTemplate;
use scripted::Vocab;
use std::path::Path;

const TEMPLATE: &str = include_str!("fixtures/muse15_chat_template.jinja");

#[test]
fn muse15_template_renders_byte_exact_against_python_jinja2() {
    let cases = std::fs::read(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/muse15_template_cases.json")).unwrap();
    let Json::Object(cases) = json::parse_bytes(&cases).unwrap() else { panic!("cases are an object") };
    let t = ChatTemplate::parse(TEMPLATE).unwrap();
    assert!(cases.len() >= 15);
    for (name, case) in &cases {
        let got = t.render_json(case.get("ctx").unwrap());
        match (case.get("out").and_then(Json::as_str), case.get("error").and_then(Json::as_str)) {
            (Some(want), _) => assert_eq!(got.unwrap(), want, "case {name}"),
            (None, Some(msg)) => assert!(format!("{:?}", got.unwrap_err()).contains(msg), "case {name}"),
            _ => panic!("case {name} has neither out nor error"),
        }
    }
}

fn prompt(extra: &str, tools: bool) -> String {
    let v = Vocab::new(&["<|start|>", "<|message|>", "<|eom|>", "<|eot|>"], &["assistant"], Some(TEMPLATE));
    let cfg = ChatRenderConfig::build(&v.tok, false, true, None, None).unwrap();
    let req = json::parse(&format!(r#"{{"messages":[{{"role":"user","content":"Hi"}}]{extra}}}"#)).unwrap();
    let msgs = parse_messages(&req).unwrap();
    let family = if tools { ToolFamily::MuseAtem } else { ToolFamily::Generic };
    let enc = cfg.encode_openai_request(&v.tok, &req, &msgs, &[], &ToolChoice::None, family, thinking_disabled(&req)).unwrap();
    v.tok.decode(&enc.tokens, false).unwrap()
}

#[test]
fn reasoning_controls_map_onto_the_1_5_levels() {
    let level = |extra: &str| prompt(extra, false).split("Reasoning strength: ").nth(1).unwrap().split('.').next().unwrap().to_string();
    assert_eq!(level(""), "512");
    for (word, n) in [("low", "8"), ("medium", "32"), ("high", "256"), ("xhigh", "512"), ("minimal", "8"), ("MAX", "512")] {
        assert_eq!(level(&format!(r#","reasoning_effort":"{word}""#)), n, "{word}");
        assert_eq!(level(&format!(r#","chat_template_kwargs":{{"reasoning_effort":"{word}"}}"#)), n, "kwargs {word}");
    }
    // No off level: disabling thinking selects `low` and opens the user channel directly.
    for off in [r#","reasoning_effort":"none""#, r#","enable_thinking":false"#, r#","chat_template_kwargs":{"enable_thinking":false}"#] {
        let p = prompt(off, false);
        assert_eq!(level(off), "8", "{off}");
        assert!(p.ends_with("<|start|>assistant to=user<|message|>"), "{off}: {p}");
    }
    assert!(prompt("", false).ends_with("<|start|>assistant"));
    // A word the template does not know is reported, not silently replaced.
    let v = Vocab::new(&["<|start|>", "<|message|>", "<|eom|>", "<|eot|>"], &["assistant"], Some(TEMPLATE));
    let cfg = ChatRenderConfig::build(&v.tok, false, true, None, None).unwrap();
    let req = json::parse(r#"{"messages":[{"role":"user","content":"Hi"}],"reasoning_effort":"turbo"}"#).unwrap();
    let msgs = parse_messages(&req).unwrap();
    let err = cfg.encode_openai_request(&v.tok, &req, &msgs, &[], &ToolChoice::None, ToolFamily::Generic, false).err().unwrap();
    assert!(format!("{err:?}").contains("Unsupported reasoning_effort: turbo"));
}

const SPECIALS: [&str; 7] = ["<|start|>", "<|message|>", "<|eom|>", "<|eot|>", "<|image_start|>", "<|patch|>", "<|image_end|>"];

fn image_tokens(v: &Vocab, text: &str) -> (usize, usize) {
    let cfg = ChatRenderConfig::build(&v.tok, false, true, None, None).unwrap();
    let body = json::parse(&format!(r#"{{"messages":[{{"role":"user","content":{}}}]}}"#, Json::String(text.into()).to_json())).unwrap();
    let msgs = parse_messages(&body).unwrap();
    let enc = cfg.encode_openai_request(&v.tok, &body, &msgs, &[], &ToolChoice::None, ToolFamily::Generic, false).unwrap();
    let ids: Vec<u32> = ["<|image_start|>", "<|patch|>", "<|image_end|>"].iter().map(|t| v.id(t)).collect();
    let runs = (0..enc.tokens.len()).filter(|&i| enc.tokens[i..].starts_with(&ids)).count();
    (runs, enc.tokens.iter().filter(|&&t| t == ids[0]).count())
}

/// The template neutralises `<|` in message text, so an image enters the prompt as a random per-process
/// marker and becomes the image start / placeholder / end tokens after rendering; text that merely looks
/// like a marker (the old fixed `<__media__>`, typed special tokens) stays text, in any message.
#[test]
fn image_marker_becomes_image_tokens_after_the_template_ran() {
    let v = Vocab::new(&SPECIALS, &["assistant"], Some(TEMPLATE));
    let marker = rustmlx::vision::media_marker();
    assert!(marker.starts_with("<__media_") && marker != "<__media__>");
    assert_eq!(image_tokens(&v, &format!("look {marker} then <|image_start|>")), (1, 1));
    assert_eq!(image_tokens(&v, "look <__media__> then <|image_start|>"), (0, 0));
    assert_eq!(image_tokens(&v, &format!("{marker} and <__media__> and {marker}")), (2, 2));
    // CLI paths that skip the template (--raw, --no-jinja, the hard-coded Muse layout) expand it too
    let text = format!("a{marker}b <__media__>");
    let raw = rustmlx::vision::expand_media_marker(&v.tok, &text);
    assert_eq!(&*raw, "a<|image_start|><|patch|><|image_end|>b <__media__>");
    let ids = v.tok.encode(&raw, false).unwrap();
    assert_eq!(ids.iter().filter(|&&t| t == v.id("<|patch|>")).count(), 1);
    // a tokenizer without the image tokens leaves the text alone
    let plain = Vocab::new(&SPECIALS[..4], &["assistant"], Some(TEMPLATE));
    assert_eq!(&*rustmlx::vision::expand_media_marker(&plain.tok, marker), marker);
}

const TEMPLATE_10: &str = include_str!("fixtures/muse10_chat_template.jinja");

/// The 1.0 template renders `reasoning_strength` and ignores `reasoning_effort`: the 1.5 level mapping
/// does not apply to it, and its thinking-off behaviour (strength `none`, user channel prefilled) is unchanged.
#[test]
fn muse_1_0_template_keeps_its_own_reasoning_controls() {
    let v = Vocab::new(&["<|start|>", "<|message|>", "<|eom|>", "<|eot|>"], &["assistant"], Some(TEMPLATE_10));
    let cfg = ChatRenderConfig::build(&v.tok, false, true, None, None).unwrap();
    assert!(!cfg.default_reads_effort);
    let v15 = Vocab::new(&SPECIALS, &["assistant"], Some(TEMPLATE));
    assert!(ChatRenderConfig::build(&v15.tok, false, true, None, None).unwrap().default_reads_effort);
    let render = |extra: &str| -> String {
        let req = json::parse(&format!(r#"{{"messages":[{{"role":"user","content":"Hi"}}]{extra}}}"#)).unwrap();
        let msgs = parse_messages(&req).unwrap();
        let enc = cfg.encode_openai_request(&v.tok, &req, &msgs, &[], &ToolChoice::None, ToolFamily::MuseAtem, thinking_disabled(&req)).unwrap();
        v.tok.decode(&enc.tokens, false).unwrap()
    };
    assert!(render("").contains("Reasoning strength: high."));
    assert!(render(r#","reasoning_effort":"minimal""#).contains("Reasoning strength: minimal."));
    assert!(render(r#","chat_template_kwargs":{"reasoning_strength":"low"}"#).contains("Reasoning strength: low."));
    let off = render(r#","enable_thinking":false"#);
    assert!(off.contains("Reasoning strength: none.") && off.ends_with("<|start|>assistant to=user<|message|>"), "{off}");
}
