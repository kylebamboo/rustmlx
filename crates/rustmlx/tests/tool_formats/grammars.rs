//! Forced, lazy, strict, and parallel tool-calling grammar compilation and acceptance checks.

use super::{ALL_FAMILIES, DS_CALL_BEGIN, DS_CALL_END, DS_CALLS_BEGIN, DS_CALLS_END, DS_SEP, KIMI_CALLS_BEGIN, defs};
use rustmlx::grammar::{Grammar, GrammarActivation};
use rustmlx::json;
use rustmlx::serve::tools::format::render_calls;
use rustmlx::serve::tools::{ToolChoice, ToolFamily, compile_tool_grammar, compile_tool_grammar_with, parse_parallel_tool_calls};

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
