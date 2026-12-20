//! Nemotron-3 reasoning through the real serve path on a scripted model (`tests/support/scripted.rs`),
//! rendering the prompt with the synthetic Nemotron-H chat template of `tests/fixtures`: thinking on
//! ends the prompt with an open `<think>\n` (the model's text is reasoning up to `</think>`), thinking
//! off ends it with `<think></think>` (the model's text is the answer). Reasoning, answers and the
//! XML tool calls (several parameters, a multi-line value, two calls in one turn) split correctly
//! streamed and not streamed, and every API's reasoning control reaches the template: `enable_thinking`
//! and `low_effort` in `chat_template_kwargs`, `reasoning_effort`, Anthropic `thinking`, Ollama `think`
//! and Responses `reasoning.effort`. The fixture template reads `low_effort` and `medium_effort` visibly (a
//! suffix on the last user turn) so the tests see the flags; the real Nano template reads neither (the Super
//! one reads `low_effort`), where they are harmless.
#![allow(clippy::unwrap_used, clippy::expect_used)]

#[path = "support/agentic.rs"]
mod agentic;
#[path = "support/scripted.rs"]
mod scripted;

use agentic::http_raw;
use rustmlx::Device;
use scripted::{READ_A, SHELL_LS, Vocab, both, compile_script, reply, scripted_model, serve};
use std::net::SocketAddr;

const TPL: &str = include_str!("fixtures/nemotron_h_chat_template.jinja");
const END: &str = "<|im_end|>";
const TC: &str = "<tool_call>";
const TCE: &str = "</tool_call>";
const S1: &str = "\n<function=shell>\n<parameter=command>\n";
const R1: &str = "\n<function=read_file>\n<parameter=path>\n";
const Z: &str = "\n</parameter>\n</function>\n";
const MULTI: &str = "a\nb";

fn vocab() -> Vocab {
    Vocab::new(
        &["<|im_start|>", END, "<think>", "</think>", TC, TCE],
        &["Hi", "plan", S1, "ls", Z, R1, "a.txt", MULTI],
        Some(TPL),
    )
}

/// A server whose model, after the prompt's last token `sel`, says `toks`. A prompt that opens the
/// reasoning ends in `\n` (after `<think>`), one that closed it in `</think>`.
fn server(sel: &'static str, toks: Vec<&'static str>) -> (rustmlx::serve::ShutdownHandle, std::thread::JoinHandle<()>) {
    serve(vocab(), move |v| {
        let (flags, rules) = compile_script(v, &["<|im_start|>", END, TC, TCE], &[(sel, toks.clone())]);
        scripted_model(Device::Gpu, v.size, &flags, &rules)
    })
}

const ON: &str = "\n";
const OFF: &str = "</think>";

fn on(toks: &[&'static str]) -> Vec<&'static str> {
    let mut v = vec!["plan", "</think>"];
    v.extend_from_slice(toks);
    v.push(END);
    v
}

fn off(toks: &[&'static str]) -> Vec<&'static str> {
    let mut v = toks.to_vec();
    v.push(END);
    v
}

fn run<R>(sel: &'static str, toks: Vec<&'static str>, f: impl FnOnce(SocketAddr) -> R) -> R {
    let (h, th) = server(sel, toks);
    let r = f(h.local_addr());
    h.shutdown();
    th.join().unwrap();
    r
}

#[test]
fn thinking_on_splits_reasoning_from_the_answer() {
    // `completion_tokens` does not count the end token.
    run(ON, on(&["Hi"]), |a| {
        assert_eq!(both(a, "1", "-", ""), reply("stop", "Hi", &[], 3).thinking("plan"));
        assert_eq!(both(a, "1", "auto", ""), reply("stop", "Hi", &[], 3).thinking("plan"));
        // The same with the flag spelled out.
        assert_eq!(both(a, "1", "-", r#","chat_template_kwargs":{"enable_thinking":true}"#), reply("stop", "Hi", &[], 3).thinking("plan"));
    });
}

#[test]
fn thinking_on_then_calls() {
    // One call: the reasoning is closed by `</think>`, the blank line after it is not content.
    run(ON, on(&["\n", TC, S1, "ls", Z, TCE]), |a| {
        assert_eq!(both(a, "1", "auto", ""), reply("tool_calls", "", &[SHELL_LS], 8).thinking("plan"));
    });
    // Two calls in one turn, the second with a multi-line parameter value.
    run(ON, on(&["\n", TC, S1, "ls", Z, TCE, "\n", TC, R1, MULTI, Z, TCE]), |a| {
        let want = reply("tool_calls", "", &[SHELL_LS, ("read_file", r#"{"path":"a\nb"}"#)], 14).thinking("plan");
        assert_eq!(both(a, "1", "auto", ""), want);
    });
    // Text before the call stays content (the newline the model wrote before the call too).
    run(ON, on(&["Hi", "\n", TC, R1, "a.txt", Z, TCE]), |a| {
        assert_eq!(both(a, "1", "auto", ""), reply("tool_calls", "Hi\n", &[READ_A], 9).thinking("plan"));
    });
}

#[test]
fn thinking_off_answers_directly_and_calls_without_reasoning() {
    run(OFF, off(&["Hi"]), |a| {
        let want = reply("stop", "Hi", &[], 1);
        assert_eq!(both(a, "1", "-", r#","chat_template_kwargs":{"enable_thinking":false}"#), want);
        assert_eq!(both(a, "1", "auto", r#","enable_thinking":false"#), want);
        assert_eq!(both(a, "1", "auto", r#","reasoning_effort":"none""#), want);
        assert_eq!(both(a, "1", "auto", r#","chat_template_kwargs":{"reasoning_effort":"off"}"#), want);
    });
    run(OFF, off(&[TC, S1, "ls", Z, TCE, TC, R1, MULTI, Z, TCE]), |a| {
        let want = reply("tool_calls", "", &[SHELL_LS, ("read_file", r#"{"path":"a\nb"}"#)], 10);
        assert_eq!(both(a, "1", "auto", r#","chat_template_kwargs":{"enable_thinking":false}"#), want);
    });
}

#[test]
fn effort_words_keep_thinking_on_except_none() {
    run(ON, on(&["Hi"]), |a| {
        let want = reply("stop", "Hi", &[], 3).thinking("plan");
        for stop in [
            r#","reasoning_effort":"low""#,
            r#","reasoning_effort":"minimal""#,
            r#","reasoning_effort":"medium""#,
            r#","reasoning_effort":"high""#,
            r#","chat_template_kwargs":{"low_effort":true}"#,
            r#","chat_template_kwargs":{"medium_effort":true,"truncate_history_thinking":false}"#,
            // a flag set by the request wins over the effort word
            r#","reasoning_effort":"none","chat_template_kwargs":{"enable_thinking":true}"#,
        ] {
            assert_eq!(both(a, "1", "-", stop), want, "{stop}");
        }
    });
}

fn prompt(a: SocketAddr, extra: &str) -> String {
    let body = format!(r#"{{"messages":[{{"role":"system","content":"S"}},{{"role":"user","content":"hi"}}]{extra}}}"#);
    let (st, raw) = http_raw(a, "/apply-template", &body);
    assert_eq!(st, 200, "{raw}");
    let j = rustmlx::json::parse(&raw).unwrap();
    j.get("prompt").and_then(rustmlx::json::Json::as_str).unwrap().to_string()
}

#[test]
fn effort_words_reach_the_template_flags() {
    run(ON, on(&["Hi"]), |a| {
        let base = "<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n";
        let on = format!("{base}<|im_start|>assistant\n<think>\n");
        assert_eq!(prompt(a, ""), on);
        assert_eq!(prompt(a, r#","reasoning_effort":"high""#), on);
        let medium = format!("{}\n\n{{reasoning effort: medium}}<|im_end|>\n<|im_start|>assistant\n<think>\n", base.trim_end_matches("<|im_end|>\n"));
        assert_eq!(prompt(a, r#","reasoning_effort":"medium""#), medium);
        assert_eq!(prompt(a, r#","chat_template_kwargs":{"medium_effort":true}"#), medium);
        let low = format!("{}\n\n{{reasoning effort: low}}<|im_end|>\n<|im_start|>assistant\n<think>\n", base.trim_end_matches("<|im_end|>\n"));
        assert_eq!(prompt(a, r#","reasoning_effort":"low""#), low);
        assert_eq!(prompt(a, r#","reasoning_effort":"minimal""#), low);
        assert_eq!(prompt(a, r#","chat_template_kwargs":{"low_effort":true}"#), low);
        let none = format!("{base}<|im_start|>assistant\n<think></think>");
        assert_eq!(prompt(a, r#","reasoning_effort":"none""#), none);
        assert_eq!(prompt(a, r#","enable_thinking":false"#), none);
        assert_eq!(prompt(a, r#","chat_template_kwargs":{"enable_thinking":false}"#), none);
    });
}

fn post(a: SocketAddr, path: &str, body: &str) -> String {
    let (st, raw) = http_raw(a, path, body);
    assert_eq!(st, 200, "{raw}");
    raw
}

#[test]
fn every_api_switches_thinking_off() {
    let anth = |extra: &str| format!(r#"{{"model":"m","max_tokens":64,"messages":[{{"role":"user","content":"1"}}]{extra}}}"#);
    let resp = |extra: &str| format!(r#"{{"model":"m","max_output_tokens":64,"input":"1"{extra}}}"#);
    let olla = |extra: &str| format!(r#"{{"model":"m","stream":false,"messages":[{{"role":"user","content":"1"}}]{extra}}}"#);
    run(OFF, off(&["Hi"]), |a| {
        for (path, body) in [
            ("/v1/messages", anth(r#","thinking":{"type":"disabled"}"#)),
            ("/v1/messages", anth(r#","chat_template_kwargs":{"enable_thinking":false}"#)),
            ("/v1/responses", resp(r#","reasoning":{"effort":"none"}"#)),
            ("/v1/responses", resp(r#","chat_template_kwargs":{"enable_thinking":false}"#)),
            ("/api/chat", olla(r#","think":false"#)),
            ("/api/chat", olla(r#","chat_template_kwargs":{"enable_thinking":false}"#)),
            // the off switch holds when an effort word comes with it
            ("/v1/messages", anth(r#","thinking":{"type":"disabled"},"reasoning_effort":"low""#)),
            ("/api/chat", olla(r#","think":false,"reasoning_effort":"medium""#)),
            ("/v1/responses", resp(r#","reasoning":{"effort":"low"},"chat_template_kwargs":{"enable_thinking":false}"#)),
        ] {
            let raw = post(a, path, &body);
            assert!(raw.contains("Hi") && !raw.contains("plan"), "{path} {body}: {raw}");
        }
    });
    run(ON, on(&["Hi"]), |a| {
        for (path, body) in [
            ("/v1/messages", anth("")),
            ("/v1/messages", anth(r#","thinking":{"type":"enabled","budget_tokens":1024}"#)),
            ("/v1/messages", anth(r#","chat_template_kwargs":{"low_effort":true}"#)),
            ("/v1/responses", resp("")),
            ("/v1/responses", resp(r#","reasoning":{"effort":"low"}"#)),
            ("/v1/responses", resp(r#","reasoning":{"effort":"medium"}"#)),
            ("/api/chat", olla("")),
            ("/api/chat", olla(r#","think":true"#)),
            ("/api/chat", olla(r#","think":"low""#)),
            ("/api/chat", olla(r#","think":"high""#)),
        ] {
            let raw = post(a, path, &body);
            assert!(raw.contains("Hi") && raw.contains("plan"), "{path} {body}: {raw}");
        }
    });
}

#[test]
fn ollama_think_levels_set_the_effort_and_junk_is_refused() {
    run(ON, on(&["Hi"]), |a| {
        let (st, raw) = http_raw(a, "/api/chat", r#"{"model":"m","stream":false,"messages":[{"role":"user","content":"1"}],"think":"loud"}"#);
        assert_eq!(st, 400, "{raw}");
        assert!(raw.contains("low"), "{raw}");
        // the level reaches the template as `reasoning_effort`
        let p = prompt(a, r#","reasoning_effort":"low""#);
        assert!(p.contains("{reasoning effort: low}"), "{p}");
    });
}

#[test]
fn tool_call_arguments_given_as_json_strings_render_as_parameters() {
    run(ON, on(&["Hi"]), |a| {
        let msgs = r#","messages":[{"role":"user","content":"w?"},{"role":"assistant","content":null,"tool_calls":[{"id":"c1","type":"function","function":{"name":"shell","arguments":"{\"command\":\"ls\",\"n\":2}"}}]},{"role":"tool","tool_call_id":"c1","content":"out"},{"role":"user","content":"again"}]"#;
        let (st, raw) = http_raw(a, "/apply-template", &format!("{{{}}}", &msgs[1..]));
        assert_eq!(st, 200, "{raw}");
        let p = rustmlx::json::parse(&raw).unwrap().get("prompt").and_then(rustmlx::json::Json::as_str).unwrap().to_string();
        let want = "<think></think>\n<tool_call>\n<function=shell>\n<parameter=command>\nls\n</parameter>\n<parameter=n>\n2\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>user\n<tool_response>";
        assert!(p.contains(want) || p.contains(&want.replace("<think></think>\n", "<think></think>")), "{p}");
    });
}
