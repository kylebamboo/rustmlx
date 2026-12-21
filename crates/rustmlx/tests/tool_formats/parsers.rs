//! Streaming tool-call parsers, call-id numbering, history round trips, and schema coercion.

use super::{
    ALL_FAMILIES, DS_CALL_BEGIN, DS_CALL_END, DS_CALLS_BEGIN, DS_CALLS_END, DS_SEP, KIMI_ARG, KIMI_CALL_BEGIN,
    KIMI_CALL_END, KIMI_CALLS_BEGIN, KIMI_CALLS_END, check, defs,
};
use rustmlx::json;
use rustmlx::serve::chat::{history_call_count, parse_messages};
use rustmlx::serve::tools::format::{call_id, render_calls};
use rustmlx::serve::tools::{ToolChoice, ToolDef, ToolFamily, ToolStreamParser, apply_tools_to_messages};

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
    assert_eq!(p_q3.completed_calls()[0].arguments_json, r#"{"city":"NYC","days":3}"#);

    // 2. Qwen4 XML `<tool_call><function=...><parameter=...>...</tool_call>` with type coercion!
    let mut p_q4 = ToolStreamParser::new(true, ToolFamily::Qwen4Xml, defs.clone(), 2);
    let (cq4, dq4) = p_q4.push(
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nSan Francisco\n</parameter>\n<parameter=days>\n5\n</parameter>\n<parameter=metric>\ntrue\n</parameter>\n</function>\n</tool_call>",
    );
    assert_eq!(cq4, "");
    assert_eq!(dq4.len(), 2);
    assert_eq!(p_q4.completed_calls()[0].name, "get_weather");
    assert_eq!(p_q4.completed_calls()[0].arguments_json, r#"{"city":"San Francisco","days":5,"metric":true}"#);

    // 3. Llama 3 / Llama 4 `<|python_tag|>`
    let mut p_l4 = ToolStreamParser::new(true, ToolFamily::LlamaPythonTag, defs, 3);
    let (cl4, dl4) = p_l4.push(
        "<|python_tag|>{\"name\":\"get_weather\",\"parameters\":{\"city\":\"Tokyo\",\"days\":2}}",
    );
    assert_eq!(cl4, "");
    assert_eq!(dl4.len(), 2);
    assert_eq!(p_l4.completed_calls()[0].name, "get_weather");
    assert_eq!(p_l4.completed_calls()[0].arguments_json, r#"{"city":"Tokyo","days":2}"#);
}
