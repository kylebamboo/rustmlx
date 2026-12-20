//! Muse Glimmer ATEM and Inkling 2 tool calls: one call per assistant message, several messages
//! per turn. Covers family detection, token-level decoding across `<|eom|>` / `<|end_message|>`
//! message boundaries, the call parsers, history rendering round trips and grammars.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use rustmlx::grammar::{Grammar, GrammarActivation};
use rustmlx::json;
use rustmlx::serve::chat::{ThoughtProtocol, TokenStreamDecoder, default_stop_token_ids};
use rustmlx::serve::tools::format::render_calls;
use rustmlx::serve::tools::{ToolChoice, ToolDef, ToolFamily, ToolStreamParser, compile_tool_grammar_with};
use rustmlx::tokenizer::Tokenizer;

const MUSE_SPECIALS: [&str; 4] = ["<|start|>", "<|message|>", "<|eom|>", "<|eot|>"];
const INKLING_SPECIALS: [&str; 7] = [
    "<|message_user|>",
    "<|message_model|>",
    "<|content_thinking|>",
    "<|content_text|>",
    "<|end_message|>",
    "<|content_model_end_sampling|>",
    "<|content_invoke_tool_json|>",
];

/// Byte-level BPE tokenizer: ids `0..256` are bytes, `special` follow from id 256.
fn tok_with(special: &[&str], template: Option<&str>) -> Tokenizer {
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
    let mut metadata = vec![
        ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
        ("tokenizer.ggml.pre".into(), Value::String("qwen2".into())),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(tokens))),
        ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(types))),
        ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(vec![]))),
    ];
    if let Some(t) = template {
        metadata.push(("tokenizer.chat_template".into(), Value::String(t.into())));
    }
    Tokenizer::from_gguf_header(&Header { version: 3, alignment: 32, metadata, tensors: vec![], data_start: 32 }).unwrap()
}

/// Token ids for `parts`: a part naming a special token is that token, anything else its bytes.
fn ids(tok: &Tokenizer, parts: &[&str]) -> Vec<u32> {
    parts
        .iter()
        .flat_map(|p| match tok.token_to_id(p) {
            Some(id) => vec![id],
            None => p.bytes().map(u32::from).collect(),
        })
        .collect()
}

/// Decode `seq` until a stop: `(reasoning, content, tokens consumed)`.
fn decode(tok: &Tokenizer, protocol: ThoughtProtocol, family: ToolFamily, multi: bool, seq: &[u32]) -> (String, String, usize) {
    let stops = default_stop_token_ids(tok);
    let mut dec = TokenStreamDecoder::new(protocol, true, vec![]);
    family.configure_decoder(&mut dec, multi);
    let (mut r, mut c) = (String::new(), String::new());
    for (i, &id) in seq.iter().enumerate() {
        let out = dec.push_token(tok, &stops, id).unwrap();
        r.push_str(&out.reasoning_delta);
        c.push_str(&out.content_delta);
        if out.stopped {
            return (r, c, i + 1);
        }
    }
    (r, c, seq.len())
}

fn defs() -> Vec<ToolDef> {
    let shell = json::parse(r#"{"type":"object","properties":{"command":{"type":"string"},"timeout":{"type":"integer"}},"required":["command"]}"#).unwrap();
    let read = json::parse(r#"{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}"#).unwrap();
    vec![
        ToolDef { name: "shell".into(), description: "Run".into(), parameters: shell, strict: false },
        ToolDef { name: "read_file".into(), description: "Read".into(), parameters: read, strict: false },
    ]
}

fn calls(family: ToolFamily, content: &str) -> (String, Vec<(String, String)>) {
    let mut p = ToolStreamParser::new(true, family, defs(), 3);
    let mut c = String::new();
    for ch in content.chars() {
        c.push_str(&p.push(&ch.to_string()).0);
    }
    c.push_str(&p.finish().0);
    (c, p.completed_calls().iter().map(|x| (x.name.clone(), x.arguments_json.clone())).collect())
}

const ATEM_SHELL: &str = "<atem:function_calls>\n<atem:invoke name=\"shell\">\n<atem:parameter name=\"command\">ls\n -la </atem:parameter>\n<atem:parameter name=\"timeout\">5</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
const ATEM_READ: &str = "<atem:function_calls>\n<atem:invoke name=\"read_file\">\n<atem:parameter name=\"path\">é.txt</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";

#[test]
fn muse_tool_messages_decode_into_parallel_calls() {
    let tok = tok_with(&MUSE_SPECIALS, None);
    let id = |s: &str| tok.token_to_id(s).unwrap();
    let protocol = ThoughtProtocol::MuseAtem { msg_id: id("<|message|>"), eot_id: id("<|eot|>"), eom_id: Some(id("<|eom|>")) };
    let seq = ids(&tok, &[
        " to=self", "<|message|>", "plan", "<|eom|>",
        "<|start|>", "assistant to=shell", "<|message|>", ATEM_SHELL, "<|eom|>",
        "<|start|>", "assistant to=read_file", "<|message|>", ATEM_READ, "<|eot|>",
    ]);
    let (r, c, n) = decode(&tok, protocol, ToolFamily::MuseAtem, true, &seq);
    assert_eq!((r.as_str(), n), ("plan", seq.len()));
    assert_eq!(c, format!("{ATEM_SHELL}{ATEM_READ}"));
    let (content, got) = calls(ToolFamily::MuseAtem, &c);
    assert_eq!(content, "");
    assert_eq!(got, vec![
        ("shell".to_string(), r#"{"command":"ls\n -la ","timeout":5}"#.to_string()),
        ("read_file".to_string(), r#"{"path":"é.txt"}"#.to_string()),
    ]);
    // With a grammar on the request the first tool message ends generation, as before.
    let (_, c1, n1) = decode(&tok, protocol, ToolFamily::MuseAtem, false, &seq);
    assert_eq!(c1, ATEM_SHELL);
    assert_eq!(seq[n1 - 1], id("<|eom|>"));
    // A message to the user ends generation at `<|eom|>` without tool messages, but may be
    // followed by a tool call with them (`<|eot|>` always ends it).
    let user = ids(&tok, &[" to=user", "<|message|>", "Hi", "<|eom|>", "<|start|>", "assistant to=shell", "<|message|>", ATEM_SHELL, "<|eom|>"]);
    let (_, cu, nu) = decode(&tok, protocol, ToolFamily::MuseAtem, false, &user);
    assert_eq!((cu.as_str(), user[nu - 1]), ("Hi", id("<|eom|>")));
    let (_, cm, nm) = decode(&tok, protocol, ToolFamily::MuseAtem, true, &user);
    assert_eq!((cm, nm), (format!("Hi{ATEM_SHELL}"), user.len()));
    let end = ids(&tok, &[" to=user", "<|message|>", "Hi", "<|eot|>", "<|start|>", "assistant to=shell", "<|message|>", "x"]);
    let (_, ce, ne) = decode(&tok, protocol, ToolFamily::MuseAtem, true, &end);
    assert_eq!((ce.as_str(), end[ne - 1]), ("Hi", id("<|eot|>")));
}

#[test]
fn inkling_tool_blocks_decode_into_parallel_calls_without_leaking_names() {
    let tok = tok_with(&INKLING_SPECIALS, None);
    let id = |s: &str| tok.token_to_id(s).unwrap();
    let protocol = ThoughtProtocol::Inkling2 {
        thought_id: id("<|content_thinking|>"),
        model_id: id("<|message_model|>"),
        content_id: Some(id("<|content_text|>")),
        end_msg_id: id("<|end_message|>"),
        end_sample_id: Some(id("<|content_model_end_sampling|>")),
    };
    let j1 = r#"{"name":"shell","args":{"command":"echo \"é\"\n"}}"#;
    let j2 = r#"{"name":"read_file","args":{"path":"b"}}"#;
    let seq = ids(&tok, &[
        "<|message_model|>", "<|content_thinking|>", "hm", "<|end_message|>",
        "<|message_model|>", "shell", "<|content_invoke_tool_json|>", j1, "<|end_message|>",
        "<|message_model|>", "read_file", "<|content_invoke_tool_json|>", j2, "<|end_message|>",
        "<|content_model_end_sampling|>",
    ]);
    let (r, c, n) = decode(&tok, protocol, ToolFamily::Inkling, true, &seq);
    assert_eq!((r.as_str(), n), ("hm", seq.len()));
    let (content, got) = calls(ToolFamily::Inkling, &c);
    assert_eq!(content, "");
    assert_eq!(got, vec![
        ("shell".to_string(), r#"{"command":"echo \"é\"\n"}"#.to_string()),
        ("read_file".to_string(), r#"{"path":"b"}"#.to_string()),
    ]);
    let (_, c1, _) = decode(&tok, protocol, ToolFamily::Inkling, false, &seq);
    assert_eq!(calls(ToolFamily::Inkling, &c1).1.len(), 1);
    // A text answer that starts with a bare word is not held back as a function name.
    assert_eq!(calls(ToolFamily::Inkling, "Hello there").0, "Hello there");
    assert_eq!(calls(ToolFamily::Inkling, "Done").0, "Done");
}

#[test]
fn muse_and_inkling_are_detected_and_round_trip_their_history() {
    let muse = tok_with(&MUSE_SPECIALS, Some("{{ '<atem:function_calls>' }}{% for m in messages %}{{ m.content }}{% endfor %}"));
    assert_eq!(ToolFamily::detect(&muse, false), ToolFamily::MuseAtem);
    let ink = tok_with(&INKLING_SPECIALS, None);
    assert_eq!(ToolFamily::detect(&ink, false), ToolFamily::Inkling);
    let two = [
        ("shell".to_string(), r#"{"command":"a b","timeout":3}"#.to_string()),
        ("read_file".to_string(), r#"{"path":"x"}"#.to_string()),
    ];
    for fam in [ToolFamily::MuseAtem, ToolFamily::Inkling] {
        let text = render_calls(fam, &two);
        assert_eq!(calls(fam, &text).1, two.to_vec(), "{fam:?}: {text}");
    }
}

fn accepts(g: &Grammar, text: &str) -> bool {
    g.start_state().unwrap().step_bytes(text.as_bytes()).unwrap().is_some_and(|s| s.is_accepting())
}

#[test]
fn muse_and_inkling_grammars_force_one_declared_call() {
    let one = [("shell".to_string(), r#"{"command":"ls","timeout":2}"#.to_string())];
    let bogus = [("nope".to_string(), "{}".to_string())];
    for fam in [ToolFamily::MuseAtem, ToolFamily::Inkling] {
        let (g, act) = compile_tool_grammar_with(&defs(), &ToolChoice::Required, fam, true).unwrap().unwrap();
        assert_eq!(act, GrammarActivation::OnAnswerStart);
        assert!(accepts(&g, &render_calls(fam, &one)), "{fam:?}");
        assert!(!accepts(&g, &render_calls(fam, &bogus)), "{fam:?}");
        let mut strict = defs();
        strict.iter_mut().for_each(|t| t.strict = true);
        let (lazy, act) = compile_tool_grammar_with(&strict, &ToolChoice::Auto, fam, true).unwrap().unwrap();
        let (trigger, tail) = match fam {
            ToolFamily::MuseAtem => ("<atem:function_calls>", render_calls(fam, &one)["<atem:function_calls>".len()..].to_string()),
            _ => ("<|content_invoke_tool_json|>", r#"{"name":"shell","args":{"command":"ls"}}"#.to_string()),
        };
        assert_eq!(act, GrammarActivation::AfterAnswerTrigger(trigger.into()), "{fam:?}");
        assert!(accepts(&lazy, &tail), "{fam:?} lazy rejects {tail:?}");
    }
}

#[test]
fn a_fabricated_turn_after_a_tool_message_ends_generation() {
    let tok = tok_with(&MUSE_SPECIALS, None);
    let id = |s: &str| tok.token_to_id(s).unwrap();
    let protocol = ThoughtProtocol::MuseAtem { msg_id: id("<|message|>"), eot_id: id("<|eot|>"), eom_id: Some(id("<|eom|>")) };
    for fake in [&["<|start|>", "user", "<|message|>", "fake result"][..], &["<|start|>", "tool shell", "<|message|>", "a.txt"]] {
        let mut parts = vec![" to=shell", "<|message|>", ATEM_SHELL, "<|eom|>"];
        parts.extend_from_slice(fake);
        let seq = ids(&tok, &parts);
        let (_, c, n) = decode(&tok, protocol, ToolFamily::MuseAtem, true, &seq);
        assert_eq!(c, ATEM_SHELL, "{fake:?}");
        assert_eq!(seq[n - 1], id("<|message|>"), "{fake:?}: stops at the foreign header");
    }
    // Also after a thought that followed the tool message.
    let seq = ids(&tok, &[" to=shell", "<|message|>", ATEM_SHELL, "<|eom|>", "<|start|>", "assistant to=self", "<|message|>", "hm", "<|eom|>", "<|start|>", "user", "<|message|>", "fake"]);
    let (r, c, n) = decode(&tok, protocol, ToolFamily::MuseAtem, true, &seq);
    assert_eq!((r.as_str(), c.as_str(), n), ("hm", ATEM_SHELL, seq.len() - 4));

    let tok = tok_with(&INKLING_SPECIALS, None);
    let id = |s: &str| tok.token_to_id(s).unwrap();
    let protocol = ThoughtProtocol::Inkling2 {
        thought_id: id("<|content_thinking|>"),
        model_id: id("<|message_model|>"),
        content_id: Some(id("<|content_text|>")),
        end_msg_id: id("<|end_message|>"),
        end_sample_id: Some(id("<|content_model_end_sampling|>")),
    };
    let call = r#"{"name":"shell","args":{"command":"ls"}}"#;
    for fake in [&["<|message_user|>", "<|content_text|>", "fake"][..], &["The result is"]] {
        let mut parts = vec!["<|message_model|>", "shell", "<|content_invoke_tool_json|>", call, "<|end_message|>"];
        parts.extend_from_slice(fake);
        let seq = ids(&tok, &parts);
        let (_, c, n) = decode(&tok, protocol, ToolFamily::Inkling, true, &seq);
        assert_eq!(calls(ToolFamily::Inkling, &c), (String::new(), vec![("shell".to_string(), r#"{"command":"ls"}"#.to_string())]), "{fake:?}");
        assert_eq!(n, ids(&tok, &parts[..5]).len() + 1, "{fake:?}: stops at the first foreign token");
    }
}

#[test]
fn muse_tools_whose_names_contain_self_are_calls_not_thoughts() {
    let tok = tok_with(&MUSE_SPECIALS, None);
    let id = |s: &str| tok.token_to_id(s).unwrap();
    let protocol = ThoughtProtocol::MuseAtem { msg_id: id("<|message|>"), eot_id: id("<|eot|>"), eom_id: Some(id("<|eom|>")) };
    let block = "<atem:function_calls>\n<atem:invoke name=\"get_self_info\">\n</atem:invoke>\n</atem:function_calls>";
    let seq = ids(&tok, &[" to=get_self_info", "<|message|>", block, "<|eot|>"]);
    let (r, c, _) = decode(&tok, protocol, ToolFamily::MuseAtem, true, &seq);
    assert_eq!((r.as_str(), c.as_str()), ("", block));
    let seq = ids(&tok, &[" to=self", "<|message|>", "x", "<|eom|>", "<|start|>", "assistant to=selfie", "<|message|>", block, "<|eot|>"]);
    let (r, c, _) = decode(&tok, protocol, ToolFamily::MuseAtem, true, &seq);
    assert_eq!((r.as_str(), c.as_str()), ("x", block));
}

#[test]
fn inkling_function_names_after_a_thought_block_stay_out_of_unsplit_content() {
    let mut specials = INKLING_SPECIALS.to_vec();
    specials.push("<|message_thought|>");
    let tok = tok_with(&specials, None);
    let id = |s: &str| tok.token_to_id(s).unwrap();
    let protocol = ThoughtProtocol::Inkling2 {
        thought_id: id("<|message_thought|>"),
        model_id: id("<|message_model|>"),
        content_id: Some(id("<|content_text|>")),
        end_msg_id: id("<|end_message|>"),
        end_sample_id: Some(id("<|content_model_end_sampling|>")),
    };
    let j1 = r#"{"name":"shell","args":{"command":"ls"}}"#;
    let j2 = r#"{"name":"read_file","args":{"path":"b"}}"#;
    let seq = ids(&tok, &[
        "<|message_model|>", "shell", "<|content_invoke_tool_json|>", j1, "<|end_message|>",
        "<|message_thought|>", "<|content_text|>", "then read", "<|end_message|>",
        "<|message_model|>", "read_file", "<|content_invoke_tool_json|>", j2, "<|end_message|>",
        "<|content_model_end_sampling|>",
    ]);
    // Reasoning not split: the thought reaches the content stream; the engine resets the
    // parser's block start at each model block, as `emit_verified_token` does.
    let stops = default_stop_token_ids(&tok);
    let mut dec = TokenStreamDecoder::new(protocol, false, vec![]);
    ToolFamily::Inkling.configure_decoder(&mut dec, true);
    let mut p = ToolStreamParser::new(true, ToolFamily::Inkling, defs(), 3);
    let mut content = String::new();
    for &t in &seq {
        let out = dec.push_token(&tok, &stops, t).unwrap();
        if dec.take_block_boundary() {
            p.start_block();
        }
        content.push_str(&p.push(&out.reasoning_delta).0);
        content.push_str(&p.push(&out.content_delta).0);
        if out.stopped {
            break;
        }
    }
    content.push_str(&p.finish().0);
    let names: Vec<&str> = p.completed_calls().iter().map(|c| c.name.as_str()).collect();
    assert_eq!(names, ["shell", "read_file"]);
    assert_eq!(content, "then read");
}

#[test]
fn inkling_thought_message_after_a_tool_call_keeps_generating() {
    let mut specials = INKLING_SPECIALS.to_vec();
    specials.push("<|message_thought|>");
    let tok = tok_with(&specials, None);
    let id = |s: &str| tok.token_to_id(s).unwrap();
    let protocol = ThoughtProtocol::Inkling2 {
        thought_id: id("<|message_thought|>"),
        model_id: id("<|message_model|>"),
        content_id: Some(id("<|content_text|>")),
        end_msg_id: id("<|end_message|>"),
        end_sample_id: Some(id("<|content_model_end_sampling|>")),
    };
    let j1 = r#"{"name":"shell","args":{"command":"ls"}}"#;
    let j2 = r#"{"name":"read_file","args":{"path":"b"}}"#;
    let seq = ids(&tok, &[
        "<|message_model|>", "shell", "<|content_invoke_tool_json|>", j1, "<|end_message|>",
        "<|message_thought|>", "<|content_text|>", "now read", "<|end_message|>",
        "<|message_model|>", "read_file", "<|content_invoke_tool_json|>", j2, "<|end_message|>",
        "<|content_model_end_sampling|>",
    ]);
    let (r, c, n) = decode(&tok, protocol, ToolFamily::Inkling, true, &seq);
    assert_eq!((r.as_str(), n), ("now read", seq.len()));
    assert_eq!(calls(ToolFamily::Inkling, &c).1.len(), 2);
}

#[test]
fn a_fabricated_turn_after_a_plain_message_ends_generation() {
    let tok = tok_with(&MUSE_SPECIALS, None);
    let id = |s: &str| tok.token_to_id(s).unwrap();
    let protocol = ThoughtProtocol::MuseAtem { msg_id: id("<|message|>"), eot_id: id("<|eot|>"), eom_id: Some(id("<|eom|>")) };
    // The reference grammar allows only a call after a final answer's `<|eom|>`.
    for fake in [&["<|start|>", "user", "<|message|>", "fake"][..], &["<|start|>", "tool shell", "<|message|>", "a.txt"]] {
        let mut parts = vec![" to=user", "<|message|>", "Hi", "<|eom|>"];
        parts.extend_from_slice(fake);
        let seq = ids(&tok, &parts);
        let (_, c, n) = decode(&tok, protocol, ToolFamily::MuseAtem, true, &seq);
        assert_eq!(c, "Hi", "{fake:?}");
        assert_eq!(seq[n - 1], id("<|message|>"), "{fake:?}: stops at the foreign header");
    }
    let tok = tok_with(&INKLING_SPECIALS, None);
    let id = |s: &str| tok.token_to_id(s).unwrap();
    let protocol = ThoughtProtocol::Inkling2 {
        thought_id: id("<|content_thinking|>"),
        model_id: id("<|message_model|>"),
        content_id: Some(id("<|content_text|>")),
        end_msg_id: id("<|end_message|>"),
        end_sample_id: Some(id("<|content_model_end_sampling|>")),
    };
    for fake in [&["<|message_user|>", "<|content_text|>", "fake"][..], &["stray text"]] {
        let mut parts = vec!["<|message_model|>", "<|content_text|>", "Hi", "<|end_message|>"];
        parts.extend_from_slice(fake);
        let seq = ids(&tok, &parts);
        let (_, c, n) = decode(&tok, protocol, ToolFamily::Inkling, true, &seq);
        assert_eq!(c, "Hi", "{fake:?}");
        assert!(n < seq.len(), "{fake:?}: generation ends at the foreign block");
    }
}

#[test]
fn a_forced_call_grammar_is_released_when_its_message_ends() {
    use rustmlx::grammar::GrammarSession;
    let defs = defs();
    for fam in [ToolFamily::MuseAtem, ToolFamily::Inkling] {
        let (g, act) = compile_tool_grammar_with(&defs, &ToolChoice::Required, fam, true).unwrap().unwrap();
        assert!(g.restarts(), "{fam:?}");
        let mut gs = GrammarSession::new(&g, act, false, 512).unwrap();
        gs.use_external_trigger();
        gs.update_channel_gate(Some((false, Vec::new())), "");
        assert!(gs.is_active(), "{fam:?}: forced from the answer start");
        assert!(gs.restart_after_message(), "{fam:?}");
        // The model may stop, or call again; the grammar no longer insists on a call.
        gs.update_channel_gate(Some((false, Vec::new())), "");
        assert!(!gs.is_active(), "{fam:?}: released after the first call");
        assert!(!gs.restart_after_message(), "{fam:?}");
    }
}

/// Decode `seq` step by step: the content delta of every token and the index it stopped at.
fn steps(tok: &Tokenizer, protocol: ThoughtProtocol, family: ToolFamily, stop: &[&str], seq: &[u32]) -> (Vec<String>, Option<usize>) {
    let stops = default_stop_token_ids(tok);
    let mut dec = TokenStreamDecoder::new(protocol, true, stop.iter().map(|s| (*s).into()).collect());
    family.configure_decoder(&mut dec, true);
    let mut deltas = Vec::new();
    for (i, &id) in seq.iter().enumerate() {
        let out = dec.push_token(tok, &stops, id).unwrap();
        deltas.push(out.content_delta);
        if out.stopped {
            return (deltas, Some(i));
        }
    }
    (deltas, None)
}

/// The vocabularies' own end-of-generation tokens decide when a turn ends: `<|eot|>` for Muse,
/// `<|content_model_end_sampling|>` for Inkling. `<|eom|>` and `<|end_message|>` only end a
/// message (they are not end-of-generation tokens in the reference's vocabulary handling).
#[test]
fn a_plain_answer_ends_at_the_end_of_generation_token() {
    let tok = tok_with(&MUSE_SPECIALS, None);
    let id = |s: &str| tok.token_to_id(s).unwrap();
    let protocol = ThoughtProtocol::MuseAtem { msg_id: id("<|message|>"), eot_id: id("<|eot|>"), eom_id: Some(id("<|eom|>")) };
    for tail in [&["<|eot|>"][..], &["<|eom|>", "<|eot|>"]] {
        let mut parts = vec![" to=user", "<|message|>", "Hi"];
        parts.extend_from_slice(tail);
        parts.push("extra");
        let seq = ids(&tok, &parts);
        let (_, stopped) = steps(&tok, protocol, ToolFamily::MuseAtem, &[], &seq);
        assert_eq!(stopped, seq.iter().position(|&t| t == id("<|eot|>")), "Muse {tail:?}: ends at <|eot|>, nothing generated after");
    }
    let tok = tok_with(&INKLING_SPECIALS, None);
    let id = |s: &str| tok.token_to_id(s).unwrap();
    let protocol = ThoughtProtocol::Inkling2 {
        thought_id: id("<|content_thinking|>"),
        model_id: id("<|message_model|>"),
        content_id: Some(id("<|content_text|>")),
        end_msg_id: id("<|end_message|>"),
        end_sample_id: Some(id("<|content_model_end_sampling|>")),
    };
    let seq = ids(&tok, &["<|message_model|>", "<|content_text|>", "Hi", "<|end_message|>", "<|content_model_end_sampling|>", "extra"]);
    let (_, stopped) = steps(&tok, protocol, ToolFamily::Inkling, &[], &seq);
    assert_eq!(stopped, seq.iter().position(|&t| t == id("<|content_model_end_sampling|>")), "Inkling: ends at the end-of-sampling token");
}

#[test]
fn text_held_for_a_stop_string_is_released_at_a_message_end() {
    let tok = tok_with(&MUSE_SPECIALS, None);
    let id = |s: &str| tok.token_to_id(s).unwrap();
    let protocol = ThoughtProtocol::MuseAtem { msg_id: id("<|message|>"), eom_id: Some(id("<|eom|>")), eot_id: id("<|eot|>") };
    // "He" could start the stop string "Hello": it is held until the message ends, and the stop
    // string does not span into the next message.
    let seq = ids(&tok, &[" to=user", "<|message|>", "He", "<|eom|>", "<|start|>", "assistant to=user", "<|message|>", "llo"]);
    let (deltas, stopped) = steps(&tok, protocol, ToolFamily::MuseAtem, &["Hello"], &seq);
    assert_eq!(stopped, None);
    let eom = seq.iter().position(|&t| t == id("<|eom|>")).unwrap();
    assert_eq!(deltas[eom], "He");
    let tok = tok_with(&INKLING_SPECIALS, None);
    let id = |s: &str| tok.token_to_id(s).unwrap();
    let protocol = ThoughtProtocol::Inkling2 {
        thought_id: id("<|content_thinking|>"),
        model_id: id("<|message_model|>"),
        content_id: Some(id("<|content_text|>")),
        end_msg_id: id("<|end_message|>"),
        end_sample_id: Some(id("<|content_model_end_sampling|>")),
    };
    let seq = ids(&tok, &["<|message_model|>", "<|content_text|>", "He", "<|end_message|>", "<|message_model|>", "<|content_text|>", "llo"]);
    let (deltas, stopped) = steps(&tok, protocol, ToolFamily::Inkling, &["Hello"], &seq);
    assert_eq!(stopped, None);
    let end = seq.iter().position(|&t| t == id("<|end_message|>")).unwrap();
    assert_eq!(deltas[end], "He");
}
