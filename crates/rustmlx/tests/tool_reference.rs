//! Tool-call parsing against reference expectations (`fixtures/tool_reference.json`): each case
//! is one model's answer-channel text and the content / calls a reference OpenAI-compatible
//! server extracts from it with that model's own chat template. Every case is fed to
//! [`ToolStreamParser`] in several chunkings; arguments are compared as JSON values (the
//! reference keeps the model's raw spacing inside JSON arguments, rustmlx re-serializes them).
#![allow(clippy::unwrap_used, clippy::expect_used)]

mod common;

use rustmlx::json::{self, Json};
use rustmlx::serve::chat::{ThoughtProtocol, TokenStreamDecoder};
use rustmlx::serve::tools::{ToolDef, ToolFamily, ToolStreamParser, parse_tools_and_choice, template_uses_xml_calls};
use rustmlx::tokenizer::Tokenizer;
use std::path::Path;

fn fixture() -> Json {
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tool_reference.json");
    json::parse(&std::fs::read_to_string(p).unwrap()).unwrap()
}

fn family(name: &str) -> ToolFamily {
    match name {
        "Qwen4Xml" => ToolFamily::Qwen4Xml,
        "QwenJson" => ToolFamily::QwenJson,
        "Glm" => ToolFamily::Glm,
        "Gemma4" => ToolFamily::Gemma4,
        "MuseAtem" => ToolFamily::MuseAtem,
        "Inkling" => ToolFamily::Inkling,
        other => panic!("unknown family {other}"),
    }
}

fn defs(fx: &Json) -> Vec<ToolDef> {
    let req = Json::Object(vec![("tools".into(), fx.get("tools").unwrap().clone())]);
    parse_tools_and_choice(&req).unwrap().0
}

/// Feed `text` in `chunk`-byte pieces (on char boundaries): `(content, [(name, args)])`.
fn parse(fam: ToolFamily, defs: &[ToolDef], text: &str, chunk: usize) -> (String, Vec<(String, String)>) {
    let mut p = ToolStreamParser::new(true, fam, defs.to_vec(), 1);
    let mut content = String::new();
    let mut start = 0;
    while start < text.len() {
        let mut end = (start + chunk).min(text.len());
        while !text.is_char_boundary(end) {
            end += 1;
        }
        content.push_str(&p.push(&text[start..end]).0);
        start = end;
    }
    content.push_str(&p.finish().0);
    (content, p.completed_calls().iter().map(|c| (c.name.clone(), c.arguments_json.clone())).collect())
}

#[test]
fn every_reference_case_parses_to_the_same_calls_in_every_chunking() {
    let fx = fixture();
    let defs = defs(&fx);
    let Some(Json::Object(models)) = fx.get("models") else { panic!("models") };
    let mut n = 0;
    for (model, m) in models {
        let fam = family(m.get("family").and_then(Json::as_str).unwrap());
        for case in m.get("cases").and_then(Json::as_array).unwrap() {
            let answer = case.get("answer").and_then(Json::as_str).unwrap();
            let want_content = case.get("content").and_then(Json::as_str).unwrap();
            let want_calls: Vec<(String, Json)> = case
                .get("calls")
                .and_then(Json::as_array)
                .unwrap()
                .iter()
                .map(|c| {
                    let c = c.as_array().unwrap();
                    (c[0].as_str().unwrap().to_string(), json::parse(c[1].as_str().unwrap()).unwrap())
                })
                .collect();
            for chunk in [1, 2, 3, 5, 7, 13, answer.len()] {
                let (content, calls) = parse(fam, &defs, answer, chunk);
                assert_eq!(content.trim_end(), want_content.trim_end(), "{model} chunk={chunk}: {answer:?}");
                let got: Vec<(String, Json)> =
                    calls.into_iter().map(|(name, a)| (name, json::parse(&a).unwrap())).collect();
                assert_eq!(got, want_calls, "{model} chunk={chunk}: {answer:?}");
            }
            n += 1;
        }
    }
    assert!(n >= 20, "{n} cases");
}

#[test]
fn xml_call_templates_select_the_xml_family() {
    let qwen35 = "{%- if tools %}<tool_call>\\n<function=example_function_name>\\n<parameter=example_parameter_1>{% endif %}";
    assert!(template_uses_xml_calls(qwen35));
    assert!(!template_uses_xml_calls("<tool_call>\\n{\"name\": <function-name>}"));
    // Qwen3.5 ships `<|im_start|>` and a `<tool_call>` token but writes XML calls.
    if let Some(dir) = common::local_model("Qwen3.5-0.8B/tokenizer.json") {
        let tok = Tokenizer::from_file(&dir).unwrap();
        assert_eq!(ToolFamily::detect(&tok, false), ToolFamily::Qwen4Xml);
    }
}

#[test]
fn qwen_xml_call_opened_inside_an_unclosed_think_ends_the_thought() {
    let tok = rustmlx_test_tok();
    let stops: Vec<u32> = Vec::new();
    let run = |early: bool| {
        let mut dec = TokenStreamDecoder::new(ThoughtProtocol::XmlThink { prefilled_open: true }, true, vec![]);
        if early {
            ToolFamily::Qwen4Xml.configure_decoder(&mut dec, true);
        }
        let (mut r, mut c) = (String::new(), String::new());
        for b in "still thinking <tool_call>\n<function=shell>".bytes() {
            let out = dec.push_token(&tok, &stops, u32::from(b)).unwrap();
            r.push_str(&out.reasoning_delta);
            c.push_str(&out.content_delta);
        }
        let (rf, cf) = dec.finish_on_length(&tok).unwrap();
        (r + &rf, c + &cf)
    };
    assert_eq!(run(true), ("still thinking".to_string(), "<tool_call>\n<function=shell>".to_string()));
    assert_eq!(run(false).1, "");
    // A `</think>` the model writes after such a call does not leak into the content.
    let mut dec = TokenStreamDecoder::new(ThoughtProtocol::XmlThink { prefilled_open: true }, true, vec![]);
    ToolFamily::Qwen4Xml.configure_decoder(&mut dec, true);
    let (mut r, mut c) = (String::new(), String::new());
    for b in "plan <tool_call>\nX\n</tool_call>\n</think>\n\nDone".bytes() {
        let out = dec.push_token(&tok, &stops, u32::from(b)).unwrap();
        r.push_str(&out.reasoning_delta);
        c.push_str(&out.content_delta);
    }
    let (rf, cf) = dec.finish_on_length(&tok).unwrap();
    assert_eq!((r + &rf, c + &cf), ("plan".to_string(), "<tool_call>\nX\n</tool_call>\nDone".to_string()));
    // A `</think>` inside a call's arguments or in later answer text stays.
    let mut dec = TokenStreamDecoder::new(ThoughtProtocol::XmlThink { prefilled_open: true }, true, vec![]);
    ToolFamily::Qwen4Xml.configure_decoder(&mut dec, true);
    let text = "a <tool_call>\n<parameter=content>\nx</think>y\n</parameter>\n</tool_call>\nok</think> z";
    let mut c = String::new();
    for b in text.bytes() {
        c.push_str(&dec.push_token(&tok, &stops, u32::from(b)).unwrap().content_delta);
    }
    c.push_str(&dec.finish_on_length(&tok).unwrap().1);
    assert_eq!(c, &text[2..]);
    // Other families keep `<tool_call>` inside the thought.
    let mut dec = TokenStreamDecoder::new(ThoughtProtocol::XmlThink { prefilled_open: true }, true, vec![]);
    ToolFamily::QwenJson.configure_decoder(&mut dec, true);
    let mut c = String::new();
    for b in "x <tool_call>".bytes() {
        c.push_str(&dec.push_token(&tok, &stops, u32::from(b)).unwrap().content_delta);
    }
    assert_eq!(c, "");
}

/// Byte-level BPE tokenizer with one token per byte (ids `0..256`).
fn rustmlx_test_tok() -> Tokenizer {
    use rustmlx::gguf::{ArrayValue, Header, Value};
    let direct = |x: u8| (33..=126).contains(&x) || (161..=172).contains(&x) || x >= 174;
    let byte_char = |b: u8| {
        if direct(b) { b as char } else { char::from_u32(256 + (0..b).filter(|&p| !direct(p)).count() as u32).unwrap() }
    };
    let tokens: Vec<String> = (0..=255u8).map(|b| byte_char(b).to_string()).collect();
    let metadata = vec![
        ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
        ("tokenizer.ggml.pre".into(), Value::String("qwen2".into())),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(tokens))),
        ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(vec![1; 256]))),
        ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(vec![]))),
    ];
    Tokenizer::from_gguf_header(&Header { version: 3, alignment: 32, metadata, tensors: vec![], data_start: 32 }).unwrap()
}

fn grammar_accepts(g: &rustmlx::grammar::Grammar, text: &str) -> bool {
    g.start_state().unwrap().step_bytes(text.as_bytes()).unwrap().is_some_and(|s| s.is_accepting())
}

#[test]
fn auto_tool_choice_constrains_every_call_lazily() {
    use rustmlx::grammar::GrammarActivation;
    use rustmlx::serve::tools::{ToolChoice, compile_tool_grammar_with};
    let fx = fixture();
    let defs = defs(&fx);
    // After the open tag each family's call must name a declared tool with schema-typed args.
    let cases: [(ToolFamily, &str, &str, &str); 4] = [
        (
            ToolFamily::Qwen4Xml,
            "<tool_call>",
            "\n<function=shell>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=read_file>\n<parameter=path>\na\n</parameter>\n</function>\n</tool_call>",
            "\n<function=rm_rf>\n</function>\n</tool_call>",
        ),
        (
            ToolFamily::QwenJson,
            "<tool_call>",
            "\n{\"name\": \"shell\", \"arguments\": {\"command\": \"ls\", \"timeout\": 3}}\n</tool_call>\n<tool_call>\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"a\"}}\n</tool_call>",
            "\n{\"name\": \"shell\", \"arguments\": {\"command\": \"ls\", \"timeout\": \"3\"}}\n</tool_call>",
        ),
        (ToolFamily::Glm, "<tool_call>", "shell<arg_key>command</arg_key><arg_value>ls</arg_value></tool_call>", "rm_rf</tool_call>"),
        (
            ToolFamily::Gemma4,
            "<|tool_call>",
            "call:shell{command:<|\"|>ls<|\"|>}<tool_call|>",
            "call:shell{timeout:<|\"|>3<|\"|>}<tool_call|>",
        ),
    ];
    for (fam, trigger, good, bad) in cases {
        let (g, act) = compile_tool_grammar_with(&defs, &ToolChoice::Auto, fam, true).unwrap().unwrap();
        assert_eq!(act, GrammarActivation::AfterTriggerToken(trigger.into()), "{fam:?}");
        assert!(grammar_accepts(&g, good), "{fam:?} rejects {good:?}");
        assert!(!grammar_accepts(&g, bad), "{fam:?} accepts {bad:?}");
    }
    // Qwen4's template writes back-to-back calls with no separator; both layouts are accepted.
    for forced in [false, true] {
        let choice = if forced { ToolChoice::Required } else { ToolChoice::Auto };
        let (g, _) = compile_tool_grammar_with(&defs, &choice, ToolFamily::Qwen4Xml, true).unwrap().unwrap();
        let call = |p: &str| format!("<tool_call>\n<function=read_file>\n<parameter=path>\n{p}\n</parameter>\n</function>\n</tool_call>");
        let joined = format!("{}{}", call("a"), call("b"));
        let text = if forced { joined } else { joined["<tool_call>".len()..].to_string() };
        assert!(grammar_accepts(&g, &text), "forced={forced}: {text:?}");
    }
    // Without parallel calls the Qwen JSON grammar ends after one call.
    let (g, _) = compile_tool_grammar_with(&defs, &ToolChoice::Auto, ToolFamily::QwenJson, false).unwrap().unwrap();
    assert!(grammar_accepts(&g, "\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"a\"}}\n</tool_call>"));
    assert!(!grammar_accepts(&g, "\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"a\"}}\n</tool_call>\n<tool_call>\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"b\"}}\n</tool_call>"));
    // Multi-message formats: one call per message; the grammar starts over for the next one.
    for fam in [ToolFamily::MuseAtem, ToolFamily::Inkling] {
        let (g, act) = compile_tool_grammar_with(&defs, &ToolChoice::Auto, fam, true).unwrap().unwrap();
        assert!(g.restarts() && matches!(act, GrammarActivation::AfterTriggerToken(_)), "{fam:?}");
        let (g, _) = compile_tool_grammar_with(&defs, &ToolChoice::Auto, fam, false).unwrap().unwrap();
        assert!(!g.restarts(), "{fam:?}");
    }
    // A schema the compiler does not support leaves `auto` calls unconstrained, but still fails
    // a strict tool.
    let mut odd = defs.clone();
    odd[0].parameters = json::parse(r#"{"type":"object","properties":{"command":{"type":"string","pattern":"^a+$"}}}"#).unwrap();
    assert!(compile_tool_grammar_with(&odd, &ToolChoice::Auto, ToolFamily::QwenJson, true).unwrap().is_none());
    odd[0].strict = true;
    assert!(compile_tool_grammar_with(&odd, &ToolChoice::Auto, ToolFamily::QwenJson, true).is_err());
}

#[test]
fn grammars_admit_every_call_layout_the_parser_accepts() {
    use rustmlx::serve::tools::{ToolChoice, compile_tool_grammar_with};
    let defs = defs(&fixture());
    let (bc, be, b, e, sep) = ("<｜tool▁calls▁begin｜>", "<｜tool▁calls▁end｜>", "<｜tool▁call▁begin｜>", "<｜tool▁call▁end｜>", "<｜tool▁sep｜>");
    let r1 = format!("{b}function{sep}shell\n```json\n{{\"command\":\"ls\"}}\n```{e}");
    let v31 = format!("{b}shell{sep}{{\"command\":\"ls\"}}{e}");
    let m_id = "shell[CALL_ID]a1B2c3D4e[ARGS]{\"command\":\"ls\"}";
    let m_plain = "shell[ARGS]{\"command\":\"ls\"}";
    for choice in [ToolChoice::Auto, ToolChoice::Required] {
        let forced = choice == ToolChoice::Required;
        let (g, _) = compile_tool_grammar_with(&defs, &choice, ToolFamily::DeepSeek, true).unwrap().unwrap();
        for call in [&r1, &v31] {
            let text = if forced { format!("{bc}{call}{be}") } else { format!("{call}{be}") };
            assert!(grammar_accepts(&g, &text), "{choice:?}: {text:?}");
        }
        let (g, _) = compile_tool_grammar_with(&defs, &choice, ToolFamily::Mistral { args_tag: true }, true).unwrap().unwrap();
        for call in [m_id, m_plain] {
            let text = if forced { format!("[TOOL_CALLS]{call}") } else { call.to_string() };
            assert!(grammar_accepts(&g, &text), "{choice:?}: {text:?}");
            assert_eq!(parse(ToolFamily::Mistral { args_tag: true }, &defs, &format!("[TOOL_CALLS]{call}"), 3).1.len(), 1);
        }
        assert_eq!(parse(ToolFamily::DeepSeek, &defs, &format!("{bc}{v31}{be}"), 3).1.len(), 1);
    }
}
