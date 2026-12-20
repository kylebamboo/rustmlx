//! The gpt-oss Harmony chat template (`tests/fixtures/gpt_oss_chat_template.jinja`, the text shipped
//! in the model's GGUF) through the Jinja engine, byte for byte against Python jinja2 3.1.6 renders
//! (`ImmutableSandboxedEnvironment`, `trim_blocks`, `lstrip_blocks`, HF-style `tojson`; the
//! llama.cpp renderer agrees on every case but the closing `<|return|>`, which it writes as
//! `<|end|>` for inference): system / developer messages, reasoning effort, built-in tools, a
//! TypeScript-like tool namespace, calls and tool results in history, reasoning history, and the errors
//! the template raises. A second test checks how a request reaches the template.
#![allow(clippy::unwrap_used, clippy::expect_used)]

#[path = "support/agentic.rs"]
mod agentic;
#[path = "support/scripted.rs"]
mod scripted;

use rustmlx::json::{self, Json};
use rustmlx::serve::chat::{ChatRenderConfig, parse_messages, thinking_disabled};
use rustmlx::serve::tools::{ToolFamily, parse_tools_and_choice};
use rustmlx::tokenizer::jinja::ChatTemplate;
use scripted::Vocab;
use std::path::Path;

const TEMPLATE: &str = include_str!("fixtures/gpt_oss_chat_template.jinja");

/// The date line depends on the day: both sides write it as `{DATE}`.
fn undate(s: &str) -> String {
    let at = s.find("Current date: ").map(|p| p + "Current date: ".len());
    match at {
        Some(p) if s.len() >= p + 10 => format!("{}{{DATE}}{}", &s[..p], &s[p + 10..]),
        _ => s.to_string(),
    }
}

#[test]
fn gpt_oss_template_renders_byte_exact_against_python_jinja2() {
    let cases = std::fs::read(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/gpt_oss_template_cases.json")).unwrap();
    let Json::Object(cases) = json::parse_bytes(&cases).unwrap() else { panic!("cases are an object") };
    let t = ChatTemplate::parse(TEMPLATE).unwrap();
    assert!(cases.len() >= 30);
    for (name, case) in &cases {
        let got = t.render_json(case.get("ctx").unwrap());
        match (case.get("out").and_then(Json::as_str), case.get("error").and_then(Json::as_str)) {
            (Some(want), _) => assert_eq!(undate(&got.unwrap()), want, "case {name}"),
            (None, Some(msg)) => assert!(format!("{:?}", got.unwrap_err()).contains(msg), "case {name}"),
            _ => panic!("case {name} has neither out nor error"),
        }
    }
}

fn vocab() -> Vocab {
    let specials = ["<|start|>", "<|channel|>", "<|message|>", "<|end|>", "<|return|>", "<|call|>", "<|constrain|>"];
    Vocab::new(&specials, &["assistant"], Some(TEMPLATE))
}

/// The prompt a request renders to.
fn prompt(request: &str) -> String {
    let v = vocab();
    let cfg = ChatRenderConfig::build(&v.tok, false, true, None, None).unwrap();
    assert!(cfg.default_harmony);
    let req = json::parse(request).unwrap();
    let msgs = parse_messages(&req).unwrap();
    let (tools, choice) = parse_tools_and_choice(&req).unwrap();
    let family = ToolFamily::detect(&v.tok, false);
    assert_eq!(family, ToolFamily::Harmony);
    let enc = cfg.encode_openai_request(&v.tok, &req, &msgs, &tools, &choice, family, thinking_disabled(&req)).unwrap();
    undate(&v.tok.decode(&enc.tokens, false).unwrap())
}

const TOOLS: &str = r#","tools":[{"type":"function","function":{"name":"get_time","description":"Time","parameters":{"type":"object","properties":{"tz":{"type":"string"}},"required":["tz"]}}}]"#;

#[test]
fn reasoning_controls_map_onto_low_medium_high() {
    let level = |extra: &str| {
        let p = prompt(&format!(r#"{{"messages":[{{"role":"user","content":"Hi"}}]{extra}}}"#));
        assert!(p.ends_with("<|start|>assistant"), "{p}");
        p.split("Reasoning: ").nth(1).unwrap().split('\n').next().unwrap().to_string()
    };
    assert_eq!(level(""), "medium");
    for (word, want) in [("low", "low"), ("none", "low"), ("off", "low"), ("minimal", "low"), ("medium", "medium"), ("high", "high"), ("xhigh", "high"), ("MAX", "high")] {
        assert_eq!(level(&format!(r#","reasoning_effort":"{word}""#)), want, "{word}");
        assert_eq!(level(&format!(r#","chat_template_kwargs":{{"reasoning_effort":"{word}"}}"#)), want, "kwargs {word}");
    }
    // gpt-oss cannot think less than `low`
    assert_eq!(level(r#","enable_thinking":false"#), "low");
    // a word the model does not know is passed on as written
    assert_eq!(level(r#","reasoning_effort":"turbo""#), "turbo");
}

#[test]
fn requests_reach_the_template_as_the_model_was_trained() {
    let head = "<|start|>system<|message|>You are ChatGPT, a large language model trained by OpenAI.\nKnowledge cutoff: 2024-06\nCurrent date: {DATE}\n\nReasoning: medium\n\n# Valid channels: analysis, commentary, final. Channel must be included for every message.";
    // a system message becomes the developer message, tools are a namespace in it
    let p = prompt(&format!(r#"{{"messages":[{{"role":"system","content":"Be brief."}},{{"role":"user","content":"Hi"}}]{TOOLS}}}"#));
    assert!(p.starts_with(&format!("{head}\nCalls to these tools must go to the commentary channel: 'functions'.<|end|><|start|>developer<|message|># Instructions\n\nBe brief.\n\n# Tools\n\n## functions\n\nnamespace functions {{\n\n// Time\ntype get_time = (_: {{\ntz: string,\n}}) => any;\n\n}} // namespace functions<|end|><|start|>user<|message|>Hi<|end|><|start|>assistant")), "{p}");
    // history: a call is `to=functions.NAME` in the role (its analysis message is dropped once a later answer exists), a result is the function's
    let hist = r#","messages":[{"role":"user","content":"Time?"},
        {"role":"assistant","content":"","reasoning_content":"need the time","tool_calls":[{"id":"c1","type":"function","function":{"name":"get_time","arguments":"{\"tz\":\"UTC\"}"}}]},
        {"role":"tool","tool_call_id":"c1","content":"12:00"},
        {"role":"assistant","content":"It is 12:00.","reasoning_content":"done"},
        {"role":"user","content":"Thanks"}]"#;
    let p = prompt(&format!("{{{}{TOOLS}}}", &hist[1..]));
    let tail = "<|start|>user<|message|>Time?<|end|><|start|>assistant to=functions.get_time<|channel|>commentary json<|message|>{\"tz\": \"UTC\"}<|call|><|start|>functions.get_time to=assistant<|channel|>commentary<|message|>\"12:00\"<|end|><|start|>assistant<|channel|>final<|message|>It is 12:00.<|end|><|start|>user<|message|>Thanks<|end|><|start|>assistant";
    assert!(p.ends_with(tail), "{p}");
    // the reasoning in front of a call is kept while no answer follows; with content too, the reasoning wins (the template refuses both)
    let both = r#"{"messages":[{"role":"user","content":"x"},{"role":"assistant","content":"let me see","reasoning_content":"hmm","tool_calls":[{"id":"c","type":"function","function":{"name":"get_time","arguments":{}}}]},{"role":"tool","content":"1"}]}"#;
    assert!(prompt(both).contains("<|start|>assistant<|channel|>analysis<|message|>hmm\nlet me see<|end|><|start|>assistant to=functions.get_time"));
}

/// What the built-in layout (`--no-jinja`) renders for a request.
fn built_in(request: &str) -> String {
    let v = vocab();
    let cfg = ChatRenderConfig::build(&v.tok, false, false, None, None).unwrap();
    let req = json::parse(request).unwrap();
    let msgs = parse_messages(&req).unwrap();
    let (tools, choice) = parse_tools_and_choice(&req).unwrap();
    let enc = cfg.encode_openai_request(&v.tok, &req, &msgs, &tools, &choice, ToolFamily::Harmony, thinking_disabled(&req)).unwrap();
    v.tok.decode(&enc.tokens, false).unwrap()
}

/// `--no-jinja`: for the same conversation (no tool declarations, which only the template spells as a
/// namespace) the built-in layout writes what the template writes, calls and results in history
/// included, and takes `reasoning_effort` like the template path.
#[test]
fn the_built_in_layout_matches_the_template() {
    let call = |id: &str, args: &str| format!(r#"{{"id":"{id}","type":"function","function":{{"name":"get_time","arguments":{args}}}}}"#);
    let conversations = [
        r#"{"messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"Hi"},{"role":"assistant","content":"Hello"},{"role":"user","content":"Bye"}]}"#.to_string(),
        r#"{"reasoning_effort":"high","messages":[{"role":"user","content":"Hi"}]}"#.to_string(),
        r#"{"reasoning_effort":"none","messages":[{"role":"user","content":"Hi"}]}"#.to_string(),
        // a call with its result and no answer yet: the analysis before it is kept (reasoning, then text)
        format!(r#"{{"messages":[{{"role":"user","content":"Time?"}},{{"role":"assistant","content":"checking","reasoning_content":"need it","tool_calls":[{}]}},{{"role":"tool","tool_call_id":"c1","content":"12:00 \"UTC\""}}]}}"#, call("c1", r#""{\"tz\":\"UTC\",\"n\":3}""#)),
        // answered: the analysis is dropped; a second call and its result; text with a quote
        format!(r#"{{"messages":[{{"role":"user","content":"Time?"}},{{"role":"assistant","content":"","tool_calls":[{}]}},{{"role":"tool","tool_call_id":"c1","content":"12:00"}},{{"role":"assistant","content":"","reasoning_content":"again","tool_calls":[{}]}},{{"role":"tool","tool_call_id":"c2","content":"13:00"}},{{"role":"assistant","content":"It is \"13:00\"."}},{{"role":"user","content":"Thanks"}}]}}"#, call("c1", r#"{"tz":"UTC"}"#), call("c2", r#"{"tz":"CET","opts":{"a":[1,2]}}"#)),
    ];
    for c in &conversations {
        assert_eq!(prompt(c).replace("Current date: {DATE}\n", ""), built_in(c), "{c}");
    }
}
