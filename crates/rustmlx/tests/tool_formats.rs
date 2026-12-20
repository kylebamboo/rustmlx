//! Native tool-call formats beyond Qwen / Llama: Gemma 4, DeepSeek, GLM, Mistral and the
//! Generic polyfill — family detection, streaming parsers, history rendering round trips,
//! forced / lazy / parallel grammars, in-band token decoding, and template polyfills.
#![allow(clippy::unwrap_used, clippy::expect_used)]

mod common;

use rustmlx::grammar::{Grammar, GrammarActivation, VocabByteTrie};
use rustmlx::json::{self, Json};
use rustmlx::serve::chat::{ChatRenderConfig, ThoughtProtocol, TokenStreamDecoder, default_stop_token_ids, history_call_count, parse_messages};
use rustmlx::serve::tools::format::{call_id, render_calls};
use rustmlx::serve::tools::{
    ToolChoice, ToolDef, ToolFamily, ToolStreamParser, apply_tools_to_messages, compile_tool_grammar, compile_tool_grammar_with,
    parse_parallel_tool_calls, parse_tools_and_choice, template_mentions_tools,
};
use rustmlx::tokenizer::Tokenizer;

const DS_CALLS_BEGIN: &str = "<｜tool▁calls▁begin｜>";
const DS_CALLS_END: &str = "<｜tool▁calls▁end｜>";
const DS_CALL_BEGIN: &str = "<｜tool▁call▁begin｜>";
const DS_CALL_END: &str = "<｜tool▁call▁end｜>";
const DS_SEP: &str = "<｜tool▁sep｜>";

const KIMI_CALLS_BEGIN: &str = "<|tool_calls_section_begin|>";
const KIMI_CALLS_END: &str = "<|tool_calls_section_end|>";
const KIMI_CALL_BEGIN: &str = "<|tool_call_begin|>";
const KIMI_ARG: &str = "<|tool_call_argument_begin|>";
const KIMI_CALL_END: &str = "<|tool_call_end|>";

const ALL_FAMILIES: [ToolFamily; 10] = [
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

fn defs() -> Vec<ToolDef> {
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
fn run(family: ToolFamily, text: &str, chunk: usize) -> (String, Vec<(String, String)>, usize) {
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
fn check(family: ToolFamily, text: &str, want_content: &str, want_calls: &[(&str, &str)]) {
    for chunk in [1, 2, 3, 5, 7, 11, text.len().max(1)] {
        let (content, calls, n_deltas) = run(family, text, chunk);
        assert_eq!(content, want_content, "{family:?} chunk={chunk}: content");
        let got: Vec<(&str, &str)> = calls.iter().map(|(n, a)| (n.as_str(), a.as_str())).collect();
        assert_eq!(got, want_calls, "{family:?} chunk={chunk}: calls");
        assert_eq!(n_deltas, 2 * want_calls.len(), "{family:?} chunk={chunk}: deltas");
    }
}

#[test]
fn gemma4_calls_parse_with_quoted_strings_nesting_and_parallel_calls() {
    let q = "<|\"|>";
    let text = format!(
        "Let me check.<|tool_call>call:get_weather{{city:{q}New York, NY{q},days:3,metric:true,extra:{{tags:[{q}a{q},2],k:null}}}}<tool_call|><|tool_call>call:get_time{{tz:{q}EST{q}}}<tool_call|>"
    );
    check(
        ToolFamily::Gemma4,
        &text,
        "Let me check.",
        &[
            ("get_weather", r#"{"city":"New York, NY","days":3,"metric":true,"extra":{"tags":["a",2],"k":null}}"#),
            ("get_time", r#"{"tz":"EST"}"#),
        ],
    );
    // Unterminated at EOS: parsed leniently.
    check(ToolFamily::Gemma4, &format!("<|tool_call>call:get_time{{tz:{q}UTC{q}}}"), "", &[("get_time", r#"{"tz":"UTC"}"#)]);
    // Not a call: returned verbatim.
    check(ToolFamily::Gemma4, "a <|tool_call>garbage<tool_call|> b", "a <|tool_call>garbage<tool_call|> b", &[]);
}

#[test]
fn deepseek_r1_and_v31_calls_parse_and_wrappers_never_leak() {
    let r1 = format!(
        "Sure.{DS_CALLS_BEGIN}{DS_CALL_BEGIN}function{DS_SEP}get_weather\n```json\n{{\"city\": \"Paris\", \"days\": 2}}\n```{DS_CALL_END}\n{DS_CALL_BEGIN}function{DS_SEP}get_time\n```json\n{{}}\n```{DS_CALL_END}{DS_CALLS_END}"
    );
    check(
        ToolFamily::DeepSeek,
        &r1,
        "Sure.",
        &[("get_weather", r#"{"city":"Paris","days":2}"#), ("get_time", "{}")],
    );
    let v31 = format!("{DS_CALLS_BEGIN}{DS_CALL_BEGIN}get_time{DS_SEP}{{\"tz\":\"CET\"}}{DS_CALL_END}{DS_CALLS_END}");
    check(ToolFamily::DeepSeek, &v31, "", &[("get_time", r#"{"tz":"CET"}"#)]);
    // A call opens only on the family's own marker: Qwen-style `<tool_call>` JSON is text here,
    // as no DeepSeek grammar could have constrained it.
    let qwen_style = "<tool_call>\n{\"name\":\"get_time\",\"arguments\":{\"tz\":\"PST\"}}\n</tool_call>";
    check(ToolFamily::DeepSeek, qwen_style, qwen_style, &[]);
    // Per-call tags outside a calls section are text too.
    let bare = format!("{DS_CALL_BEGIN}get_time{DS_SEP}{{\"tz\":\"CET\"}}{DS_CALL_END}");
    check(ToolFamily::DeepSeek, &bare, &bare, &[]);
}

#[test]
fn kimi_calls_parse_ids_and_wrappers_never_leak() {
    let call = |name: &str, i: usize, args: &str| format!("{KIMI_CALL_BEGIN}functions.{name}:{i}{KIMI_ARG}{args}{KIMI_CALL_END}");
    let text = format!(
        "Sure.{KIMI_CALLS_BEGIN}{}{}{KIMI_CALLS_END}",
        call("get_weather", 0, "{\"city\": \"Paris\", \"days\": 2}"),
        call("get_time", 1, "{}")
    );
    check(ToolFamily::Kimi, &text, "Sure.", &[("get_weather", r#"{"city":"Paris","days":2}"#), ("get_time", "{}")]);
    // a bare name (no `functions.` prefix, no index) is accepted; text after the section is content
    let bare = format!("{KIMI_CALLS_BEGIN}{KIMI_CALL_BEGIN}get_time{KIMI_ARG}{{\"tz\":\"CET\"}}{KIMI_CALL_END}{KIMI_CALLS_END} done");
    check(ToolFamily::Kimi, &bare, " done", &[("get_time", r#"{"tz":"CET"}"#)]);
    // Qwen-style and DeepSeek-style markers are text here; so is a per-call tag outside a section
    let qwen = "<tool_call>\n{\"name\":\"get_time\",\"arguments\":{}}\n</tool_call>";
    check(ToolFamily::Kimi, qwen, qwen, &[]);
    let outside = call("get_time", 0, "{}");
    check(ToolFamily::Kimi, &outside, &outside, &[]);
    // the response ids are the ones the template writes back into the history
    let mut p = ToolStreamParser::new(true, ToolFamily::Kimi, defs(), 3);
    p.push(&text);
    p.finish();
    let ids: Vec<&str> = p.completed_calls().iter().map(|c| c.id.as_str()).collect();
    assert_eq!(ids, ["functions.get_weather:0", "functions.get_time:1"]);
}

/// Kimi numbers its call ids over the whole conversation: the history renders them 0, 1, ..., the
/// tool results name the call by that id (whatever id the client used), and the next response
/// continues the count.
#[test]
fn kimi_call_ids_count_over_the_conversation() {
    let req = json::parse(
        r#"{"messages":[{"role":"user","content":"go"},
            {"role":"assistant","content":"","tool_calls":[{"id":"call_a","type":"function","function":{"name":"get_time","arguments":"{}"}}]},
            {"role":"tool","tool_call_id":"call_a","content":"one"},
            {"role":"assistant","content":"","tool_calls":[{"id":"call_b","type":"function","function":{"name":"get_time","arguments":"{\"tz\":\"CET\"}"}},
                                                           {"id":"functions.get_weather:2","type":"function","function":{"name":"get_weather","arguments":"{}"}}]},
            {"role":"tool","tool_call_id":"call_b","content":"two"},
            {"role":"tool","tool_call_id":"functions.get_weather:2","content":"three"}]}"#,
    )
    .unwrap();
    let msgs = parse_messages(&req).unwrap();
    let raw = req.get("messages");
    let out = apply_tools_to_messages(&msgs, raw, &defs(), &ToolChoice::Auto, ToolFamily::Kimi);
    // the declaration block is a new leading system message
    let shift = out.len() - msgs.len();
    let content = |i: usize| out[i + shift].content.clone();
    assert!(content(1).contains("functions.get_time:0<|tool_call_argument_begin|>"), "{}", content(1));
    assert!(content(3).contains("functions.get_time:1<|tool_call_argument_begin|>"), "{}", content(3));
    assert!(content(3).contains("functions.get_weather:2<|tool_call_argument_begin|>"), "{}", content(3));
    assert_eq!(content(2), "## Return of functions.get_time:0\none");
    assert_eq!(content(4), "## Return of functions.get_time:1\ntwo");
    assert_eq!(content(5), "## Return of functions.get_weather:2\nthree");
    // the response after three calls continues at 3
    let text = format!("{KIMI_CALLS_BEGIN}{KIMI_CALL_BEGIN}functions.get_time:0{KIMI_ARG}{{}}{KIMI_CALL_END}{KIMI_CALL_BEGIN}functions.get_time:1{KIMI_ARG}{{}}{KIMI_CALL_END}{KIMI_CALLS_END}");
    let mut p = ToolStreamParser::new(true, ToolFamily::Kimi, defs(), 3).with_id_base(3);
    p.push(&text);
    p.finish();
    let ids: Vec<&str> = p.completed_calls().iter().map(|c| c.id.as_str()).collect();
    assert_eq!(ids, ["functions.get_time:3", "functions.get_time:4"]);
}

/// The id base of a new Kimi call comes from the request's history, so marker text in a user message, a tool result
/// or a declaration does not count; OpenAI `tool_calls` and Anthropic `tool_use` do.
#[test]
fn history_call_count_ignores_marker_text() {
    let m = format!("{KIMI_CALLS_BEGIN}{KIMI_CALL_BEGIN}functions.x:0{KIMI_CALL_END}");
    let openai = json::parse(&format!(
        r#"{{"messages":[{{"role":"system","content":"{m}"}},{{"role":"user","content":"{m}"}},
            {{"role":"assistant","content":"","tool_calls":[{{"id":"a","function":{{"name":"f","arguments":"{{}}"}}}},{{"id":"b","function":{{"name":"f","arguments":"{{}}"}}}}]}},
            {{"role":"tool","tool_call_id":"a","content":"{m}"}}]}}"#
    ))
    .unwrap();
    assert_eq!(history_call_count(&openai), 2);
    let anth = json::parse(&format!(
        r#"{{"messages":[{{"role":"user","content":"{m}"}},{{"role":"assistant","content":[{{"type":"text","text":"{m}"}},{{"type":"tool_use","id":"a","name":"f","input":{{}}}}]}}]}}"#
    ))
    .unwrap();
    assert_eq!(history_call_count(&anth), 1);
    assert_eq!(history_call_count(&json::parse(r#"{"prompt":"x"}"#).unwrap()), 0);
}

#[test]
fn glm_calls_parse_with_schema_coercion_and_optional_newlines() {
    let text = "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Berlin</arg_value><arg_key>days</arg_key><arg_value>4</arg_value><arg_key>metric</arg_key><arg_value>false</arg_value></tool_call><tool_call>get_time\n<arg_key>tz</arg_key>\n<arg_value>123</arg_value>\n</tool_call>";
    check(
        ToolFamily::Glm,
        text,
        "",
        &[("get_weather", r#"{"city":"Berlin","days":4,"metric":false}"#), ("get_time", r#"{"tz":"123"}"#)],
    );
    // A JSON body is not a GLM call (the reference parser fails it), so it stays content.
    let json_body = "ok <tool_call>{\"name\":\"get_time\",\"arguments\":{}}</tool_call>";
    check(ToolFamily::Glm, json_body, json_body, &[]);
}

#[test]
fn mistral_v11_call_id_and_v3_array_calls_parse() {
    let m11 = ToolFamily::Mistral { args_tag: true };
    check(
        m11,
        "Checking.[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Rome\", \"note\": \"a}b\"}[TOOL_CALLS]get_time[CALL_ID]abc123XYZ[ARGS]{}",
        "Checking.",
        &[("get_weather", r#"{"city":"Rome","note":"a}b"}"#), ("get_time", "{}")],
    );
    check(m11, "[TOOL_CALLS]get_time{\"tz\": \"UTC\"}", "", &[("get_time", r#"{"tz":"UTC"}"#)]);
    let m3 = ToolFamily::Mistral { args_tag: false };
    check(
        m3,
        "[TOOL_CALLS][{\"name\": \"get_time\", \"arguments\": {\"tz\": \"JST\"}}, {\"name\": \"get_weather\", \"arguments\": {\"city\": \"Oslo\"}}]",
        "",
        &[("get_time", r#"{"tz":"JST"}"#), ("get_weather", r#"{"city":"Oslo"}"#)],
    );
    // Truncated arguments at EOS: not a call, text comes back.
    check(m11, "[TOOL_CALLS]get_time[ARGS]{\"tz\": \"U", "[TOOL_CALLS]get_time[ARGS]{\"tz\": \"U", &[]);
    // Mistral templates require 9-char alphanumeric call ids.
    let mut p = ToolStreamParser::new(true, m11, defs(), 42);
    p.push("[TOOL_CALLS]get_time[ARGS]{}[TOOL_CALLS]get_time[ARGS]{}");
    let ids: Vec<&str> = p.completed_calls().iter().map(|c| c.id.as_str()).collect();
    assert_eq!(ids.len(), 2);
    assert!(ids.iter().all(|id| id.len() == 9 && id.chars().all(|c| c.is_ascii_alphanumeric())), "{ids:?}");
    assert_ne!(ids[0], ids[1]);
    assert_eq!(call_id(ToolFamily::QwenJson, 42, 1), "call_rx_42_1");
}

#[test]
fn qwen_and_generic_parallel_calls_skip_separator_whitespace() {
    for fam in [ToolFamily::QwenJson, ToolFamily::Generic] {
        check(
            fam,
            "Hi <tool_call>\n{\"name\":\"get_time\",\"arguments\":{}}\n</tool_call>\n<tool_call>\n{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Lima\"}}\n</tool_call>\nDone.",
            "Hi Done.",
            &[("get_time", "{}"), ("get_weather", r#"{"city":"Lima"}"#)],
        );
    }
}

#[test]
fn rendered_history_calls_round_trip_through_every_family_parser() {
    let calls = [
        ("get_weather".to_string(), r#"{"city":"São Paulo","days":2,"metric":true}"#.to_string()),
        ("get_time".to_string(), r#"{"tz":"BRT"}"#.to_string()),
    ];
    for fam in ALL_FAMILIES {
        let n = if fam == ToolFamily::LlamaPythonTag { 1 } else { 2 };
        let text = render_calls(fam, &calls[..n]);
        let want: Vec<(&str, &str)> = calls[..n].iter().map(|(a, b)| (a.as_str(), b.as_str())).collect();
        check(fam, &text, "", &want);
    }
}

fn accepts(g: &Grammar, text: &str) -> bool {
    let st = g.start_state().unwrap();
    st.step_bytes(text.as_bytes()).unwrap().is_some_and(|s| s.is_accepting())
}

fn forced(family: ToolFamily, parallel: bool) -> Grammar {
    let (g, act) = compile_tool_grammar_with(&defs(), &ToolChoice::Required, family, parallel).unwrap().unwrap();
    assert_eq!(act, GrammarActivation::OnAnswerStart);
    g
}

#[test]
fn mistral_json_list_takes_an_id_and_at_most_one_space_before_it() {
    let g = forced(ToolFamily::Mistral { args_tag: false }, true);
    let call = |id: &str| format!(r#"{{"name":"get_time","arguments":{{"tz":"A"}}{id}}}"#);
    for id in ["", r#","id":"abc123XYZ""#, r#","id":7"#] {
        let c = call(id);
        assert!(accepts(&g, &format!("[TOOL_CALLS][{c}]")), "id {id:?}");
        assert!(accepts(&g, &format!("[TOOL_CALLS] [{c}]")), "spaced, id {id:?}");
    }
    assert!(!accepts(&g, &format!("[TOOL_CALLS]{}[{}]", " ".repeat(5), call(""))), "unbounded whitespace");
    assert!(!accepts(&g, &format!("[TOOL_CALLS]\n\n\n[{}]", call(""))), "unbounded newlines");
    assert!(!accepts(&g, &format!("[TOOL_CALLS][{}]", call(r#","id":null"#))), "null id");
}

#[test]
fn forced_grammars_accept_rendered_calls_and_respect_parallel_setting() {
    let one = vec![("get_weather".to_string(), r#"{"city":"Rome","days":2,"metric":true,"unit":"c"}"#.to_string())];
    let two = vec![one[0].clone(), ("get_time".to_string(), r#"{"tz":"UTC"}"#.to_string())];
    for fam in ALL_FAMILIES {
        let (single, parallel) = (forced(fam, false), forced(fam, true));
        let r1 = render_calls(fam, &one);
        assert!(accepts(&single, &r1), "{fam:?} single rejects {r1:?}");
        assert!(accepts(&parallel, &r1), "{fam:?} parallel rejects {r1:?}");
        if fam != ToolFamily::LlamaPythonTag {
            let r2 = render_calls(fam, &two);
            assert!(accepts(&parallel, &r2), "{fam:?} parallel rejects {r2:?}");
            assert!(!accepts(&single, &r2), "{fam:?} single accepts two calls {r2:?}");
        }
        let bogus = render_calls(fam, &[("nope".to_string(), "{}".to_string())]);
        assert!(!accepts(&parallel, &bogus), "{fam:?} accepts undeclared tool {bogus:?}");
    }
    // Schema-typed arguments: a string where an integer is declared is rejected.
    let q = "<|\"|>";
    let g = forced(ToolFamily::Gemma4, true);
    assert!(!accepts(&g, &format!("<|tool_call>call:get_weather{{days:{q}3{q}}}<tool_call|>")));
    assert!(!accepts(&g, &format!("<|tool_call>call:get_weather{{unit:{q}k{q}}}<tool_call|>")));
    let g = forced(ToolFamily::Mistral { args_tag: true }, true);
    assert!(!accepts(&g, "[TOOL_CALLS]get_weather[ARGS]{\"city\":\"x\",\"days\":\"3\"}"));
    // `auto` with plain tools arms the family grammar lazily on the call-open tag.
    let (_, act) = compile_tool_grammar(&defs(), &ToolChoice::Auto, ToolFamily::Gemma4).unwrap().unwrap();
    assert_eq!(act, GrammarActivation::AfterTriggerToken("<|tool_call>".into()));
}

#[test]
fn strict_tools_arm_lazy_grammars_on_each_family_open_tag() {
    let mut strict = defs();
    strict.iter_mut().for_each(|t| t.strict = true);
    let cases = [
        (ToolFamily::Gemma4, "<|tool_call>", "call:get_time{tz:<|\"|>A<|\"|>}<tool_call|>"),
        (ToolFamily::DeepSeek, DS_CALLS_BEGIN, ""),
        (
            ToolFamily::Kimi,
            KIMI_CALLS_BEGIN,
            "<|tool_call_begin|>functions.get_time:0<|tool_call_argument_begin|>{\"tz\":\"A\"}<|tool_call_end|><|tool_calls_section_end|>",
        ),
        (ToolFamily::Glm, "<tool_call>", "get_time<arg_key>tz</arg_key><arg_value>A</arg_value></tool_call>"),
        (ToolFamily::Mistral { args_tag: true }, "[TOOL_CALLS]", "get_time[ARGS]{\"tz\":\"A\"}"),
        (ToolFamily::Mistral { args_tag: false }, "[TOOL_CALLS]", "[{\"name\":\"get_time\",\"arguments\":{\"tz\":\"A\"}}]"),
    ];
    for (fam, trig, tail) in cases {
        let (g, act) = compile_tool_grammar_with(&strict, &ToolChoice::Auto, fam, true).unwrap().unwrap();
        assert_eq!(act, GrammarActivation::AfterAnswerTrigger(trig.into()), "{fam:?}");
        let tail = if tail.is_empty() {
            format!("{DS_CALL_BEGIN}function{DS_SEP}get_time\n```json\n{{\"tz\":\"A\"}}\n```{DS_CALL_END}{DS_CALLS_END}")
        } else {
            tail.to_string()
        };
        assert!(accepts(&g, &tail), "{fam:?} lazy grammar rejects {tail:?}");
    }
}

#[test]
fn parallel_tool_calls_request_fields() {
    assert_eq!(parse_parallel_tool_calls(&json::parse(r#"{"parallel_tool_calls":false}"#).unwrap()), Some(false));
    let anth = json::parse(r#"{"tool_choice":{"type":"auto","disable_parallel_tool_use":true}}"#).unwrap();
    assert_eq!(parse_parallel_tool_calls(&anth), Some(false));
    assert_eq!(parse_parallel_tool_calls(&json::parse("{}").unwrap()), None);
    assert!(!ToolFamily::LlamaPythonTag.default_parallel());
    assert!(ToolFamily::Mistral { args_tag: true }.default_parallel());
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
fn synthetic_tok_with(special: &[&str], chat_template: Option<&str>) -> Tokenizer {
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

fn synthetic_tok(special: &[&str]) -> Tokenizer {
    synthetic_tok_with(special, None)
}

#[test]
fn family_detection_from_special_tokens() {
    let cases: &[(&[&str], ToolFamily)] = &[
        (&["<|tool_call>", "<tool_call|>", "<|im_start|>"], ToolFamily::Gemma4),
        (&[DS_CALLS_BEGIN, "<|im_start|>", "<tool_call>"], ToolFamily::DeepSeek),
        (&["<｜User｜>", "<｜Assistant｜>", "<tool_call>"], ToolFamily::DeepSeek),
        (&[KIMI_CALLS_BEGIN, KIMI_CALL_BEGIN, "<|start_header_id|>"], ToolFamily::Kimi),
        (&["<arg_key>", "<arg_value>", "<tool_call>"], ToolFamily::Glm),
        (&["[TOOL_CALLS]", "[ARGS]"], ToolFamily::Mistral { args_tag: true }),
        (&["[TOOL_CALLS]"], ToolFamily::Mistral { args_tag: false }),
        (&["<|im_start|>", "<|start_header_id|>", "<|python_tag|>"], ToolFamily::LlamaPythonTag),
        (&["<|start_header_id|>"], ToolFamily::LlamaPythonTag),
        (&["<|im_start|>"], ToolFamily::QwenJson),
        (&["<tool_call>"], ToolFamily::QwenJson),
        (&["<s>"], ToolFamily::Generic),
    ];
    for (toks, want) in cases {
        assert_eq!(ToolFamily::detect(&synthetic_tok(toks), false), *want, "{toks:?}");
    }
    assert_eq!(ToolFamily::detect(&synthetic_tok(&["[TOOL_CALLS]"]), true), ToolFamily::Qwen4Xml);
    // Hermes 3: Llama-3 vocabulary, ChatML template with `<tool_call>` JSON calls.
    let hermes = synthetic_tok_with(
        &["<|im_start|>", "<|start_header_id|>", "<|python_tag|>"],
        Some("{% for m in messages %}<|im_start|>{{ m.role }}{% endfor %}<tool_call>"),
    );
    assert_eq!(ToolFamily::detect(&hermes, false), ToolFamily::QwenJson);
    let plain = synthetic_tok_with(&["<s>"], Some("{% if tools %}{{ tools }}{% endif %}"));
    assert_eq!(ToolFamily::detect(&plain, false), ToolFamily::QwenJson);
    assert!(template_mentions_tools("{% if tools %}x{% endif %}"));
    assert!(!template_mentions_tools("{{ message.tool_calls }} {{ my_tools_x }}"));
}

#[test]
fn in_band_tool_tokens_survive_decoding_and_reach_the_grammar_trie() {
    let tok = synthetic_tok(&["[TOOL_CALLS]", "[ARGS]", "<|observation|>", "</s>"]);
    let stops = default_stop_token_ids(&tok);
    assert!(stops.contains(&258), "<|observation|> must stop");
    let mut dec = TokenStreamDecoder::new(ThoughtProtocol::XmlThink { prefilled_open: false }, false, vec![]);
    let mut content = String::new();
    for id in [256, u32::from(b't'), 257, u32::from(b'{'), u32::from(b'}')] {
        content.push_str(&dec.push_token(&tok, &stops, id).unwrap().content_delta);
    }
    assert_eq!(content, "[TOOL_CALLS]t[ARGS]{}");
    let trie = VocabByteTrie::build(&tok, &stops, 260).unwrap();
    assert_eq!(trie.bytes_of_token(256), b"[TOOL_CALLS]");
    assert_eq!(trie.bytes_of_token(257), b"[ARGS]");

    // Kimi's section and call tokens are control tokens that must survive decoding too
    let tok = synthetic_tok(&[KIMI_CALLS_BEGIN, KIMI_CALL_BEGIN, KIMI_ARG, KIMI_CALL_END, KIMI_CALLS_END]);
    let stops = default_stop_token_ids(&tok);
    let mut dec = TokenStreamDecoder::new(ThoughtProtocol::XmlThink { prefilled_open: false }, false, vec![]);
    let mut content = String::new();
    for id in [256, 257, u32::from(b'f'), 258, u32::from(b'{'), u32::from(b'}'), 259, 260] {
        content.push_str(&dec.push_token(&tok, &stops, id).unwrap().content_delta);
    }
    assert_eq!(content, format!("{KIMI_CALLS_BEGIN}{KIMI_CALL_BEGIN}f{KIMI_ARG}{{}}{KIMI_CALL_END}{KIMI_CALLS_END}"));
}

const NO_TOOLS_TEMPLATE: &str = "{% for m in messages %}<|{{ m.role }}|>{{ m.content }}\n{% endfor %}{% if add_generation_prompt %}<|assistant|>{% endif %}";

fn tool_request() -> Json {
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

#[test]
fn templates_without_tools_get_a_polyfilled_declaration_and_history() {
    let tok = synthetic_tok(&["<s>"]);
    let req = tool_request();
    let msgs = parse_messages(&req).unwrap();
    let (defs, choice) = parse_tools_and_choice(&req).unwrap();
    let cfg = ChatRenderConfig::build(&tok, false, true, Some(NO_TOOLS_TEMPLATE), None).unwrap();
    assert!(!cfg.default_tools_aware);
    let family = ToolFamily::detect(&tok, false);
    assert_eq!(family, ToolFamily::Generic);
    let enc = cfg.encode_openai_request(&tok, &req, &msgs, &defs, &choice, family, false).unwrap();
    let text = tok.decode(&enc.tokens, false).unwrap();
    assert!(text.starts_with("<|system|>Be brief.\n\n# Tools"), "{text}");
    assert!(text.contains("\"name\":\"get_time\""), "{text}");
    assert!(text.contains("<tool_call>\n{\"name\": \"get_time\", \"arguments\": {\"tz\":\"UTC\"}}\n</tool_call>"), "{text}");
    assert!(text.contains("<|user|><tool_response>\n12:00\n</tool_response>"), "{text}");

    // A template that reads `tools` is left alone.
    let aware = "{% if tools %}TOOLS{% endif %}{% for m in messages %}<|{{ m.role }}|>{{ m.content }}{% endfor %}";
    let cfg = ChatRenderConfig::build(&tok, false, true, Some(aware), None).unwrap();
    let enc = cfg.encode_openai_request(&tok, &req, &msgs, &defs, &choice, family, false).unwrap();
    let text = tok.decode(&enc.tokens, false).unwrap();
    assert!(text.starts_with("TOOLS<|system|>Be brief.<|user|>"), "{text}");
}

#[test]
fn real_models_detect_their_native_family_and_render_tool_requests() {
    let ggufs: &[(&str, bool, ToolFamily)] = &[
        ("Gemma-4-GGUF/gemma-4-26B-A4B-it-Q4_0.gguf", false, ToolFamily::Gemma4),
        ("GLM-4.7-Flash-GGUF/GLM-4.7-Flash-UD-Q4_K_XL.gguf", false, ToolFamily::Glm),
        ("Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf", false, ToolFamily::QwenJson),
        ("Muse-Glimmer-30B-GGUF/Muse-Glimmer-30B-Q4_K_M.gguf", false, ToolFamily::MuseAtem),
        ("Inkling-2-Mini-GGUF/Inkling-2-Mini-Q8_0.gguf", false, ToolFamily::Inkling),
        (
            "Llama-4-Scout-17B-16E-Instruct-GGUF/IQ4_XS/Llama-4-Scout-17B-16E-Instruct-IQ4_XS-00001-of-00002.gguf",
            false,
            ToolFamily::LlamaPythonTag,
        ),
    ];
    let req = tool_request();
    let msgs = parse_messages(&req).unwrap();
    let (defs, choice) = parse_tools_and_choice(&req).unwrap();
    let mut toks: Vec<(String, Tokenizer, bool, ToolFamily)> = Vec::new();
    for &(path, q4, fam) in ggufs {
        if let Some(resolved) = common::local_model(path) {
            let g = rustmlx::gguf::Gguf::open(&resolved, rustmlx::Device::Cpu).unwrap();
            toks.push((path.into(), Tokenizer::from_gguf(&g).unwrap(), q4, fam));
        }
    }
    if let Some(ds) = common::local_model("DeepSeek-R1-Distill-Qwen-7B/tokenizer.json") {
        toks.push((ds.display().to_string(), Tokenizer::from_file(&ds).unwrap(), false, ToolFamily::DeepSeek));
    }
    for (path, tok, q4, want) in &toks {
        assert_eq!(ToolFamily::detect(tok, *q4), *want, "{path}");
        let cfg = ChatRenderConfig::build(tok, *q4, true, None, None).unwrap();
        let enc = cfg.encode_openai_request(tok, &req, &msgs, &defs, &choice, *want, false).unwrap();
        let text = tok.decode(&enc.tokens, false).unwrap();
        assert!(text.contains("get_time"), "{path}: tools not declared:\n{text}");
        match want {
            ToolFamily::Gemma4 => assert!(text.contains("<|tool_call>call:get_time{tz:<|\"|>UTC<|\"|>}<tool_call|>"), "{text}"),
            ToolFamily::Glm => assert!(text.contains("<tool_call>get_time<arg_key>tz</arg_key><arg_value>UTC</arg_value></tool_call>"), "{text}"),
            ToolFamily::MuseAtem => assert!(
                text.contains("to=get_time<|message|><atem:function_calls>\n<atem:invoke name=\"get_time\">\n<atem:parameter name=\"tz\">UTC</atem:parameter>"),
                "{text}"
            ),
            ToolFamily::Inkling => {
                assert!(text.contains("get_time<|content_invoke_tool_json|>{\"name\":\"get_time\",\"args\":{\"tz\":\"UTC\"}}"), "{text}");
            }
            ToolFamily::DeepSeek => {
                assert!(!cfg.default_tools_aware, "{path}");
                assert!(text.contains("## Tools") && text.contains(DS_CALL_BEGIN), "{text}");
            }
            _ => {}
        }
        assert!(compile_tool_grammar(&defs, &ToolChoice::Required, *want).unwrap().is_some(), "{path}");
    }
}

#[test]
fn three_family_tool_stream_parsers_and_type_coercion() {
    let weather_schema = json::parse(
        r#"{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"},"metric":{"type":"boolean"}}}"#,
    )
    .unwrap();
    let defs = vec![ToolDef {
        name: "get_weather".into(),
        description: "Weather lookup".into(),
        parameters: weather_schema,
        strict: false,
    }];

    // 1. Qwen2.5 / Qwen3 / Qwen3.5 JSON `<tool_call>`
    let mut p_q3 = ToolStreamParser::new(true, ToolFamily::QwenJson, defs.clone(), 1);
    let (c1, d1) = p_q3.push("Checking weather: <tool_");
    assert_eq!(c1, "Checking weather: ");
    assert!(d1.is_empty()); // held back!
    let (c2, d2) = p_q3.push("call>\n{\"name\":\"get_weather\",\"arguments\":{\"city\":\"NYC\",\"days\":3}}\n</tool_call>");
    assert_eq!(c2, "");
    assert_eq!(d2.len(), 2);
    assert_eq!(p_q3.completed_calls()[0].name, "get_weather");
    assert_eq!(
        p_q3.completed_calls()[0].arguments_json,
        r#"{"city":"NYC","days":3}"#
    );

    // 2. Qwen4 XML `<tool_call><function=...><parameter=...>...</tool_call>` with type coercion!
    let mut p_q4 = ToolStreamParser::new(true, ToolFamily::Qwen4Xml, defs.clone(), 2);
    let (cq4, dq4) = p_q4.push(
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nSan Francisco\n</parameter>\n<parameter=days>\n5\n</parameter>\n<parameter=metric>\ntrue\n</parameter>\n</function>\n</tool_call>",
    );
    assert_eq!(cq4, "");
    assert_eq!(dq4.len(), 2);
    assert_eq!(p_q4.completed_calls()[0].name, "get_weather");
    assert_eq!(
        p_q4.completed_calls()[0].arguments_json,
        r#"{"city":"San Francisco","days":5,"metric":true}"#
    );

    // 3. Llama 3 / Llama 4 `<|python_tag|>`
    let mut p_l4 = ToolStreamParser::new(true, ToolFamily::LlamaPythonTag, defs, 3);
    let (cl4, dl4) = p_l4.push(
        "<|python_tag|>{\"name\":\"get_weather\",\"parameters\":{\"city\":\"Tokyo\",\"days\":2}}",
    );
    assert_eq!(cl4, "");
    assert_eq!(dl4.len(), 2);
    assert_eq!(p_l4.completed_calls()[0].name, "get_weather");
    assert_eq!(
        p_l4.completed_calls()[0].arguments_json,
        r#"{"city":"Tokyo","days":2}"#
    );
}
