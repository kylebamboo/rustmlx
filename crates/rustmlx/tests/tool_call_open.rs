//! Where tool calls open (`serve::tools::opener`): the lazy `auto` grammar arms on each
//! family's trigger (the marker's special token, or text across tokens, thoughts included), and
//! the parser opens a call region on every marker except where only the special token counts.
//! Token sequences go through the stream decoder, the grammar and the parser in the engine's
//! order. The reference comparison over real vocabularies is `tests/tool_parity.rs`; these are
//! targeted regressions on a synthetic vocabulary.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use rustmlx::grammar::GrammarSession;
use rustmlx::grammar::vocab_trie::VocabByteTrie;
use rustmlx::json;
use rustmlx::serve::chat::{ThoughtProtocol, TokenStreamDecoder, default_stop_token_ids};
use rustmlx::serve::tools::format::render_calls;
use rustmlx::serve::tools::opener::{CallOpener, TokenText, Trigger, open_tag, route_answer};
use rustmlx::serve::tools::{ToolChoice, ToolDef, ToolFamily, ToolStreamParser, compile_tool_grammar_with};
use rustmlx::tokenizer::Tokenizer;

const SPECIALS: [&str; 18] = [
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<|tool_call>",
    "<tool_call|>",
    "<|\"|>",
    "<｜tool▁calls▁begin｜>",
    "<｜tool▁calls▁end｜>",
    "<｜tool▁call▁begin｜>",
    "<｜tool▁call▁end｜>",
    "<｜tool▁sep｜>",
    "[TOOL_CALLS]",
    "[ARGS]",
    "<|im_end|>",
    "<|python_tag|>",
    "<|channel>",
    "<channel|>",
];

/// Byte-level BPE tokenizer: ids `0..256` are bytes; `special` follow as control tokens and
/// `plain` as ordinary vocabulary entries.
fn tok_with(special: &[&str], plain: &[&str]) -> Tokenizer {
    use rustmlx::gguf::{ArrayValue, Header, Value};
    let direct = |x: u8| (33..=126).contains(&x) || (161..=172).contains(&x) || x >= 174;
    let byte_char = |b: u8| {
        if direct(b) { b as char } else { char::from_u32(256 + (0..b).filter(|&p| !direct(p)).count() as u32).unwrap() }
    };
    let mut tokens: Vec<String> = (0..=255u8).map(|b| byte_char(b).to_string()).collect();
    let mut types = vec![1i32; 256];
    for sp in special {
        tokens.push((*sp).into());
        types.push(3);
    }
    for p in plain {
        tokens.push((*p).into());
        types.push(1);
    }
    let metadata = vec![
        ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
        ("tokenizer.ggml.pre".into(), Value::String("qwen2".into())),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(tokens))),
        ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(types))),
        ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(vec![]))),
    ];
    Tokenizer::from_gguf_header(&Header { version: 3, alignment: 32, metadata, tensors: vec![], data_start: 32 }).unwrap()
}

fn defs(strict: bool) -> Vec<ToolDef> {
    let p = json::parse(r#"{"type":"object","properties":{"tz":{"type":"string"}},"required":["tz"]}"#).unwrap();
    vec![ToolDef { name: "get_time".into(), description: "Time".into(), parameters: p, strict }]
}

fn ids(tok: &Tokenizer, parts: &[Part<'_>]) -> Vec<u32> {
    parts
        .iter()
        .flat_map(|p| match *p {
            Part::Bytes(s) => s.bytes().map(u32::from).collect::<Vec<_>>(),
            Part::Special(s) => vec![tok.added_token_id(s).unwrap()],
            Part::Plain(s) => vec![tok.token_to_id(s).unwrap()],
            Part::Encode(s) => tok.encode(s, false).unwrap(),
        })
        .collect()
}

/// One piece of a token sequence.
#[derive(Clone, Copy, Debug)]
enum Part<'a> {
    /// Ordinary text, one byte token per byte (a marker spelled out).
    Bytes(&'a str),
    /// A special token.
    Special(&'a str),
    /// A plain multi-byte vocabulary entry.
    Plain(&'a str),
    /// Text through the tokenizer (special tokens recognized).
    Encode(&'a str),
}

/// The body of a `get_time` call in `family`'s format, after the marker.
fn body(family: ToolFamily) -> String {
    let call = render_calls(family, &[("get_time".to_string(), r#"{"tz":"UTC"}"#.to_string())]);
    call[open_tag(family).len()..].to_string()
}

/// What one run observed.
#[derive(Debug)]
struct Run {
    content: String,
    reasoning: String,
    calls: usize,
    /// Index of the token after which the grammar first constrained the output.
    armed_at: Option<usize>,
    reject_at: Option<usize>,
}

fn run(tok: &Tokenizer, family: ToolFamily, choice: &ToolChoice, split: bool, prefilled: bool, ids: &[u32]) -> Run {
    let stops = default_stop_token_ids(tok);
    let trie = VocabByteTrie::build(tok, &stops, tok.vocab_size()).unwrap();
    let protocol = match family {
        ToolFamily::Gemma4 => ThoughtProtocol::GemmaChannel {
            open_id: tok.added_token_id("<|channel>").unwrap(),
            close_id: tok.added_token_id("<channel|>").unwrap(),
        },
        _ => ThoughtProtocol::XmlThink { prefilled_open: prefilled },
    };
    let mut dec = TokenStreamDecoder::new(protocol, split, vec![]);
    family.configure_decoder(&mut dec, false);
    let mut opener = CallOpener::new(family, tok, *choice != ToolChoice::Auto);
    let (g, act) = compile_tool_grammar_with(&defs(false), choice, family, true).unwrap().unwrap();
    let mut gs = GrammarSession::new(&g, act, false, tok.vocab_size()).unwrap();
    gs.use_external_trigger();
    gs.update_channel_gate(dec.answer_preamble_allowlist(tok), "");
    let mut parser = ToolStreamParser::new(true, family, defs(false), 1);
    let mut r = Run { content: String::new(), reasoning: String::new(), calls: 0, armed_at: None, reject_at: None };
    let mut emitted = String::new();
    for (i, &id) in ids.iter().enumerate() {
        let unseen = !gs.is_active();
        if gs.accept_token(&trie, id).is_err() {
            r.reject_at = Some(i);
            break;
        }
        let out = dec.push_token(tok, &stops, id).unwrap();
        emitted.push_str(&out.content_delta);
        gs.update_channel_gate(dec.answer_preamble_allowlist(tok), &emitted);
        let piece = tok.token_piece_bytes(id, false).unwrap();
        let step = TokenText { sampled: Some(id), piece: &piece, reasoning: &out.reasoning_delta, content: &out.content_delta, unseen, message_end: false };
        r.reasoning.push_str(&out.reasoning_delta);
        r.content.push_str(&route_answer(Some(&mut opener), Some(&mut gs), &mut parser, step).0);
        if gs.is_active() && r.armed_at.is_none() {
            r.armed_at = Some(i);
        }
    }
    let (rf, cf) = dec.finish_on_length(tok).unwrap();
    r.reasoning.push_str(&rf);
    r.content.push_str(&route_answer(Some(&mut opener), None, &mut parser, TokenText { content: &cf, ..TokenText::default() }).0);
    r.content.push_str(&parser.finish().0);
    r.calls = parser.completed_calls().len();
    r
}

#[test]
fn hermes_json_arms_on_the_marker_line_in_any_spelling_and_inside_thoughts() {
    let tok = tok_with(&SPECIALS, &[]);
    let fam = ToolFamily::QwenJson;
    let b = body(fam);
    for marker in [Part::Special("<tool_call>"), Part::Bytes("<tool_call>")] {
        let seq = ids(&tok, &[Part::Bytes("Sure. "), marker, Part::Bytes(&b)]);
        let r = run(&tok, fam, &ToolChoice::Auto, true, false, &seq);
        // Armed on the newline that completes `<tool_call>\n`, not on the marker.
        let nl = seq.iter().position(|&t| t == u32::from(b'\n')).unwrap();
        assert_eq!((r.calls, r.armed_at, r.reject_at), (1, Some(nl), None), "{marker:?}: {r:?}");
    }
    // `<tool_call>` without its newline (prose) does not arm.
    let r = run(&tok, fam, &ToolChoice::Auto, true, false, &ids(&tok, &[Part::Bytes("Use <tool_call> tags.")]));
    assert_eq!((r.calls, r.armed_at), (0, None), "{r:?}");
    // Inside a split thought the trigger still arms; the call text stays reasoning.
    let seq = ids(&tok, &[Part::Special("<think>"), Part::Bytes("let me "), Part::Special("<tool_call>"), Part::Bytes(&b)]);
    let r = run(&tok, fam, &ToolChoice::Auto, true, false, &seq);
    assert_eq!((r.calls, r.armed_at.is_some(), r.reject_at), (0, true, None), "{r:?}");
    assert!(r.reasoning.contains("let me <tool_call>"), "{r:?}");
}

#[test]
fn a_text_trigger_inside_a_token_hands_the_rest_to_the_grammar() {
    // `<tool_call>\n{"` is one plain vocabulary entry: the trigger fires mid-token and the
    // grammar continues after the marker (the call used to be dropped when text followed it).
    let tok = tok_with(&SPECIALS, &["<tool_call>\n{\""]);
    let fam = ToolFamily::QwenJson;
    let seq = ids(&tok, &[Part::Bytes("ok "), Part::Plain("<tool_call>\n{\""), Part::Bytes(&body(fam)[3..])]);
    let r = run(&tok, fam, &ToolChoice::Auto, true, false, &seq);
    assert_eq!((r.calls, r.armed_at, r.reject_at), (1, Some(3), None), "{r:?}");
    let mut opener = CallOpener::with_token(fam, None, false);
    assert_eq!(opener.trigger(), Trigger::Text { text: "<tool_call>\n", skip: 11 });
    assert_eq!(opener.arm_step(None, b"<tool_"), None);
    assert_eq!(opener.arm_step(None, b"call>\n{\"na"), Some(b"\n{\"na".to_vec()));
}

#[test]
fn special_token_formats_open_only_on_the_special_marker() {
    let tok = tok_with(&SPECIALS, &[]);
    for fam in [ToolFamily::Qwen4Xml, ToolFamily::Gemma4] {
        let tag = open_tag(fam);
        let b = body(fam);
        let r = run(&tok, fam, &ToolChoice::Auto, true, false, &ids(&tok, &[Part::Bytes("Sure. "), Part::Special(tag), Part::Encode(&b)]));
        assert_eq!((r.calls, r.armed_at, r.reject_at), (1, Some(6), None), "{fam:?}: {r:?}");
        // Spelled out: content, never armed.
        let r = run(&tok, fam, &ToolChoice::Auto, true, false, &ids(&tok, &[Part::Bytes("Sure. "), Part::Bytes(tag), Part::Encode(&b)]));
        assert_eq!((r.calls, r.armed_at), (0, None), "{fam:?}: {r:?}");
        assert!(r.content.contains(tag), "{fam:?}: {r:?}");
    }
}

#[test]
fn a_qwen_xml_marker_spelled_in_a_thought_does_not_end_it() {
    let tok = tok_with(&SPECIALS, &[]);
    let fam = ToolFamily::Qwen4Xml;
    let seq = ids(&tok, &[Part::Bytes("I could write <tool_call>\n here."), Part::Special("</think>"), Part::Bytes("No call.")]);
    let r = run(&tok, fam, &ToolChoice::Auto, true, true, &seq);
    assert_eq!((r.calls, r.armed_at, r.content.trim()), (0, None, "No call."), "{r:?}");
    // The special marker ends the thought and opens the call.
    let seq = ids(&tok, &[Part::Bytes("let me "), Part::Special("<tool_call>"), Part::Encode(&body(fam))]);
    let r = run(&tok, fam, &ToolChoice::Auto, true, true, &seq);
    assert_eq!((r.calls, r.reasoning.trim()), (1, "let me"), "{r:?}");
}

#[test]
fn glm_parses_a_spelled_call_that_its_token_trigger_did_not_arm() {
    let tok = tok_with(&[&SPECIALS[..], &["<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>"]].concat(), &[]);
    let fam = ToolFamily::Glm;
    let seq = ids(&tok, &[Part::Bytes("Sure. <tool_call>"), Part::Encode(&body(fam))]);
    let r = run(&tok, fam, &ToolChoice::Auto, true, false, &seq);
    assert_eq!((r.calls, r.armed_at), (1, None), "{r:?}");
    // Prose that mentions the marker is content, not a call to a function named `tags.`.
    let r = run(&tok, fam, &ToolChoice::Auto, true, false, &ids(&tok, &[Part::Bytes("Use <tool_call> tags.")]));
    assert_eq!((r.calls, r.content.as_str()), (0, "Use <tool_call> tags."), "{r:?}");
}

#[test]
fn forced_calls_parse_with_the_marker_in_any_spelling() {
    let tok = tok_with(&SPECIALS, &[]);
    for fam in [ToolFamily::Qwen4Xml, ToolFamily::Gemma4, ToolFamily::QwenJson] {
        let tag = open_tag(fam);
        let b = body(fam);
        let join = if fam == ToolFamily::Gemma4 { "" } else { "\n" };
        let seq = ids(&tok, &[Part::Bytes(tag), Part::Encode(&b), Part::Bytes(join), Part::Bytes(tag), Part::Encode(&b)]);
        let r = run(&tok, fam, &ToolChoice::Required, true, false, &seq);
        assert_eq!((r.calls, r.reject_at), (2, None), "{fam:?}: {r:?}");
    }
}

#[test]
fn a_marker_token_that_never_reached_the_answer_does_not_open_a_later_mention() {
    let tok = tok_with(&SPECIALS, &[]);
    let id = tok.added_token_id("<tool_call>").unwrap();
    let mut opener = CallOpener::with_token(ToolFamily::Qwen4Xml, Some(id), false);
    // The marker token went to the reasoning (a thought the format does not end there).
    assert_eq!(opener.content_step(Some(id), "<tool_call>", ""), Some(vec![]));
    assert_eq!(opener.content_step(None, "", "Use <tool_call>\n"), Some(vec![]));
    assert_eq!(opener.content_step(Some(id), "", "<tool_call>"), Some(vec![27]));
    // Formats whose parser takes any spelling are not gated.
    assert_eq!(CallOpener::with_token(ToolFamily::QwenJson, Some(id), false).content_step(None, "", "x"), None);
    assert_eq!(CallOpener::with_token(ToolFamily::Qwen4Xml, Some(id), true).content_step(None, "", "x"), None);
}

#[test]
fn a_literal_think_after_the_thought_is_answer_text() {
    let tok = tok_with(&SPECIALS, &[]);
    for fam in [ToolFamily::QwenJson, ToolFamily::Qwen4Xml] {
        for think in [Part::Bytes("<think>"), Part::Special("<think>")] {
            let seq = ids(&tok, &[Part::Bytes("ok"), Part::Special("</think>"), think, Part::Bytes(" then "), Part::Special("<tool_call>"), Part::Encode(&body(fam))]);
            for split in [true, false] {
                let r = run(&tok, fam, &ToolChoice::Auto, split, true, &seq);
                assert_eq!((r.calls, r.reject_at), (1, None), "{fam:?} {think:?} split={split}: {r:?}");
                assert!(r.content.contains("<think> then"), "{fam:?} {think:?} split={split}: {r:?}");
            }
        }
    }
}

#[test]
fn llama_json_calls_arm_anywhere_and_undeclared_names_stay_content() {
    let tok = tok_with(&SPECIALS, &[]);
    let fam = ToolFamily::LlamaPythonTag;
    let call = r#"{"name": "get_time", "parameters": {"tz": "UTC"}}"#;
    for prefix in [vec![], vec![Part::Bytes("Here: ")], vec![Part::Special("<|python_tag|>")]] {
        let seq = ids(&tok, &[prefix.clone(), vec![Part::Bytes(call)]].concat());
        let r = run(&tok, fam, &ToolChoice::Auto, true, false, &seq);
        // Armed on the `:` after `"name"`.
        let colon = prefix.iter().map(|p| ids(&tok, &[*p]).len()).sum::<usize>() + call.find(':').unwrap();
        assert_eq!((r.calls, r.armed_at, r.reject_at), (1, Some(colon), None), "{prefix:?}: {r:?}");
    }
    // The grammar keeps undeclared names out; without it (unparsed text) they are content.
    let undeclared = r#"<|python_tag|>{"name": "nope", "parameters": {}}"#;
    let mut parser = ToolStreamParser::new(true, fam, defs(false), 1);
    let mut content = parser.push(undeclared).0;
    content.push_str(&parser.finish().0);
    assert_eq!((parser.completed_calls().len(), content.as_str()), (0, undeclared));
    let mut parser = ToolStreamParser::new(true, fam, defs(false), 1);
    let mut content = parser.push(r#"See {"name": "nope", "parameters": {}} ok"#).0;
    content.push_str(&parser.finish().0);
    assert_eq!((parser.completed_calls().len(), content.as_str()), (0, r#"See {"name": "nope", "parameters": {}} ok"#));
}

#[test]
fn hermes_templates_leave_the_python_tag_as_content() {
    let mut parser = ToolStreamParser::new(true, ToolFamily::QwenJson, defs(false), 1);
    let text = r#"<|python_tag|>{"name": "get_time", "parameters": {"tz": "UTC"}}"#;
    let mut content = parser.push(text).0;
    content.push_str(&parser.finish().0);
    assert_eq!((parser.completed_calls().len(), content.as_str()), (0, text));
}

#[test]
fn deepseek_templates_leave_qwen_style_calls_as_content() {
    let tok = tok_with(&SPECIALS, &[]);
    let fam = ToolFamily::DeepSeek;
    let text = "<tool_call>\n{\"name\": \"get_time\", \"arguments\": {\"tz\": \"UTC\"}}\n</tool_call>";
    let r = run(&tok, fam, &ToolChoice::Auto, true, false, &ids(&tok, &[Part::Encode(text)]));
    assert_eq!((r.calls, r.armed_at, r.content.as_str()), (0, None, text), "{r:?}");
}

#[test]
fn a_forced_call_whose_marker_ends_the_thought_is_one_call() {
    // The marker token is sampled inside the thought, while the forced grammar is still gated;
    // the grammar must continue after it, not ask for a second marker.
    let tok = tok_with(&SPECIALS, &[]);
    let cases = [
        (ToolFamily::Qwen4Xml, true, vec![Part::Bytes("let me "), Part::Special("<tool_call>")]),
        (ToolFamily::Gemma4, false, vec![Part::Special("<|channel>"), Part::Bytes("thought\nlet me "), Part::Special("<|tool_call>")]),
    ];
    for (fam, prefilled, head) in cases {
        let b = body(fam);
        for choice in [ToolChoice::Required, ToolChoice::Named("get_time".into())] {
            let seq = ids(&tok, &[head.clone(), vec![Part::Encode(&b)]].concat());
            let r = run(&tok, fam, &choice, true, prefilled, &seq);
            assert_eq!((r.calls, r.reject_at, r.content.trim(), r.reasoning.trim()), (1, None, "", "let me"), "{fam:?} {choice:?}: {r:?}");
        }
    }
    // Hermes JSON: the marker does not end the thought; the call stays reasoning (as in the
    // reference), the forced grammar is never stepped there, and nothing is rejected.
    let fam = ToolFamily::QwenJson;
    let b = body(fam);
    assert!(b.starts_with('\n'));
    for choice in [ToolChoice::Required, ToolChoice::Named("get_time".into())] {
        let seq = ids(&tok, &[Part::Special("<think>"), Part::Bytes("let me "), Part::Special("<tool_call>"), Part::Encode(&b)]);
        let r = run(&tok, fam, &choice, true, false, &seq);
        assert_eq!((r.calls, r.reject_at, r.content.as_str()), (0, None, ""), "{choice:?}: {r:?}");
        assert!(r.reasoning.starts_with("let me <tool_call>\n{"), "{choice:?}: {r:?}");
        // After the thought the forced call is one call.
        let seq = ids(&tok, &[Part::Special("<think>"), Part::Bytes("ok"), Part::Special("</think>"), Part::Special("<tool_call>"), Part::Encode(&b)]);
        let r = run(&tok, fam, &choice, true, false, &seq);
        assert_eq!((r.calls, r.reject_at), (1, None), "{choice:?}: {r:?}");
    }
    // Llama (no thoughts): forced bare and `<|python_tag|>` calls, whose `{"name":` also fires
    // the text trigger.
    let call = r#"{"name": "get_time", "parameters": {"tz": "UTC"}}"#;
    for head in [vec![], vec![Part::Special("<|python_tag|>")]] {
        let seq = ids(&tok, &[head.clone(), vec![Part::Bytes(call)]].concat());
        let r = run(&tok, ToolFamily::LlamaPythonTag, &ToolChoice::Required, true, false, &seq);
        assert_eq!((r.calls, r.reject_at), (1, None), "{head:?}: {r:?}");
    }
}

#[test]
fn a_trigger_never_steps_a_forced_grammar_again() {
    // A forced grammar has already consumed the trigger text when the trigger fires; stepping
    // the text after it once more would run the grammar ahead of the output.
    let tok = tok_with(&SPECIALS, &[]);
    let stops = default_stop_token_ids(&tok);
    let trie = VocabByteTrie::build(&tok, &stops, tok.vocab_size()).unwrap();
    let (g, act) = compile_tool_grammar_with(&defs(false), &ToolChoice::Required, ToolFamily::QwenJson, true).unwrap().unwrap();
    let mut gs = GrammarSession::new(&g, act, true, tok.vocab_size()).unwrap();
    for id in ids(&tok, &[Part::Special("<tool_call>"), Part::Bytes("\n")]) {
        gs.accept_token(&trie, id).unwrap();
    }
    assert!(!gs.arm_lazy_from(b"\n"), "a forced grammar was stepped by a trigger");
    // A lazy grammar arms once.
    let (g, act) = compile_tool_grammar_with(&defs(false), &ToolChoice::Auto, ToolFamily::QwenJson, true).unwrap().unwrap();
    let mut gs = GrammarSession::new(&g, act, true, tok.vocab_size()).unwrap();
    assert!(gs.arm_lazy_from(b"\n"));
    assert!(!gs.arm_lazy_from(b"\n"));
    assert!(!gs.start_after_unseen(b"<tool_call>"), "start_after_unseen is for forced grammars");
}

#[test]
fn a_trigger_the_grammar_rejects_leaves_it_free_to_arm_on_a_later_call() {
    // `: "B` is one token: the Llama trigger `{"name":` fires inside it, and the grammar rejects
    // the name. The grammar stays dormant, and the real call later is still constrained.
    let tok = tok_with(&SPECIALS, &[": \"B"]);
    let fam = ToolFamily::LlamaPythonTag;
    let call = r#"{"name": "get_time", "parameters": {"tz": "UTC"}}"#;
    let prose = [Part::Bytes("Note {\"name\""), Part::Plain(": \"B"), Part::Bytes("ob\"} then ")];
    let seq = ids(&tok, &[&prose[..], &[Part::Bytes(call)]].concat());
    let r = run(&tok, fam, &ToolChoice::Auto, true, false, &seq);
    let colon = ids(&tok, &prose).len() + call.find(':').unwrap();
    assert_eq!((r.calls, r.armed_at, r.reject_at), (1, Some(colon), None), "{r:?}");
    assert!(r.content.starts_with("Note {\"name\": \"Bob\"} then"), "{r:?}");
}
