//! Muse Glimmer and Inkling 2 tool-call turns through the real serve path (scheduler, stream
//! decoder, call-open detector, grammar session, parser) on a scripted model
//! (`tests/support/scripted.rs`): requests with `tools` whose answer is plain text, one call,
//! parallel calls, and a forced `required` call after which the model answers in text. Each
//! request runs both streamed and not streamed and the two must agree on finish reason,
//! content, calls and `completion_tokens`.
#![allow(clippy::unwrap_used, clippy::expect_used)]

#[path = "support/agentic.rs"]
mod agentic;
#[path = "support/scripted.rs"]
mod scripted;

use agentic::http_raw;
use rustmlx::Device;
use rustmlx::json::{self, Json};
use scripted::{READ_A, SHELL_LS, Vocab, body, both, compile_script, reply, rule, scripted_model, serve, serve_slots};
use std::net::SocketAddr;

const MUSE_TEMPLATE: &str = "{# <atem:function_calls> #}{% for m in messages %}<|start|>{{ m.role }}<|message|>{{ m.content }}<|eot|>{% endfor %}{% if add_generation_prompt %}<|start|>assistant{{ messages[-1].content }}{% endif %}";

fn muse_vocab() -> Vocab {
    Vocab::new(
        &["<|start|>", "<|message|>", "<|eom|>", "<|eot|>"],
        &[
            " to=user", " to=shell", "assistant to=read_file", "assistant to=user", " to=self", "plan", "Hi", "po", "<atem:function_calls>\n",
            "<atem:invoke name=\"shell\">\n<atem:parameter name=\"command\">", "ls",
            "</atem:parameter>\n</atem:invoke>\n</atem:function_calls>",
            "<atem:invoke name=\"read_file\">\n<atem:parameter name=\"path\">", "a.txt",
        ],
        Some(MUSE_TEMPLATE),
    )
}

/// Selectors (the last prompt byte): 1 text, 2 text then `<|eom|>`, 3 one call, 4 two calls,
/// 5 a forced call and then text, 6 text, `<|eom|>`, then a call, 7 text, `<|eom|>`, then more text.
fn muse_model(v: &Vocab) -> rustmlx::nn::LlamaModel {
    let id = |s: &str| v.id(s);
    let (start, msg, eom, eot) = (id("<|start|>"), id("<|message|>"), id("<|eom|>"), id("<|eot|>"));
    let pp = id("po");
    let (hu, hs, hr, hau, txt, a) = (id(" to=user"), id(" to=shell"), id("assistant to=read_file"), id("assistant to=user"), id("Hi"), id("<atem:function_calls>\n"));
    let (s1, v1, t1) = (id("<atem:invoke name=\"shell\">\n<atem:parameter name=\"command\">"), id("ls"), id("</atem:parameter>\n</atem:invoke>\n</atem:function_calls>"));
    let (r1, v2) = (id("<atem:invoke name=\"read_file\">\n<atem:parameter name=\"path\">"), id("a.txt"));
    // Flags: 0 text first, 1 text ends with <|eom|>, 2 parallel turn, 3 saw ls, 4 saw a.txt,
    // 5 selector 4 or 6, 6 selector 5 or 7, 7 saw text, 8 selector 6, 9 selector 7.
    let flags = vec![
        vec![id("1"), id("2"), id("5"), id("6"), id("7")], vec![id("2"), id("6"), id("7")], vec![id("4"), id("5"), id("6"), id("7")], vec![v1], vec![v2],
        vec![id("4"), id("6")], vec![id("5"), id("7")], vec![txt], vec![id("6")], vec![id("7")],
    ];
    let rules = vec![
        rule(id("1"), hu, &[], &[]), rule(id("2"), hu, &[], &[]), rule(id("3"), hs, &[], &[]),
        rule(id("4"), hs, &[], &[]), rule(id("5"), hs, &[], &[]), rule(id("6"), hu, &[], &[]), rule(id("7"), hu, &[], &[]),
        rule(hu, msg, &[], &[]), rule(hs, msg, &[], &[]), rule(hr, msg, &[], &[]),
        // After a message header the model wants text; a forced grammar masks it and the call follows.
        rule(msg, txt, &[0], &[7]), rule(msg, a, &[], &[]).top(30.0), rule(msg, pp, &[7, 9], &[]), rule(pp, eot, &[], &[]).top(100.0),
        rule(txt, eot, &[], &[1]), rule(txt, eom, &[1], &[]),
        rule(a, s1, &[], &[3, 8]), rule(a, r1, &[3], &[]), rule(a, r1, &[8], &[]).top(16.0),
        rule(s1, v1, &[], &[]), rule(v1, t1, &[], &[]), rule(t1, eom, &[], &[]), rule(r1, v2, &[], &[]), rule(v2, t1, &[], &[]),
        // After a call: another message in a parallel turn, else the end (a bonus after the last call).
        rule(eom, start, &[2], &[4]), rule(eom, eot, &[], &[2]), rule(eom, eot, &[4], &[]).top(16.0),
        rule(start, hr, &[5], &[]), rule(start, hau, &[6], &[]), rule(hau, msg, &[], &[]),
    ];
    scripted_model(Device::Gpu, v.size, &flags, &rules)
}

#[test]
fn muse_tool_requests_end_where_the_model_ends() {
    let (h, th) = serve(muse_vocab(), muse_model);
    let addr = h.local_addr();
    // A plain answer with tools on: `<|eot|>` ends it and is not counted or generated past.
    assert_eq!(both(addr, "1", "auto", ""), reply("stop", "Hi", &[], 3));
    assert_eq!(both(addr, "2", "auto", ""), reply("stop", "Hi", &[], 4));
    assert_eq!(both(addr, "1", "required", "").finish, "tool_calls");
    // Without tools, or with `tool_choice: none`, text messages end the turn as before.
    assert_eq!(both(addr, "1", "-", ""), reply("stop", "Hi", &[], 3));
    assert_eq!(both(addr, "1", "none", ""), reply("stop", "Hi", &[], 3));
    assert_eq!(both(addr, "2", "-", ""), reply("stop", "Hi", &[], 3));
    assert_eq!(both(addr, "2", "none", ""), reply("stop", "Hi", &[], 3));
    // One call, then parallel calls across messages (also when the first is forced).
    assert_eq!(both(addr, "4", "required", ""), reply("tool_calls", "", &[SHELL_LS, READ_A], 15));
    assert_eq!(both(addr, "4", "auto", r#","parallel_tool_calls":false"#), reply("tool_calls", "", &[SHELL_LS], 6));
    assert_eq!(both(addr, "3", "auto", ""), reply("tool_calls", "", &[SHELL_LS], 7));
    assert_eq!(both(addr, "4", "auto", ""), reply("tool_calls", "", &[SHELL_LS, READ_A], 15));
    // Forced call, then the model answers in text: the grammar is released after the call.
    assert_eq!(both(addr, "5", "required", ""), reply("tool_calls", "Hi", &[SHELL_LS], 11));
    h.shutdown();
    th.join().unwrap();
}

const INKLING_TEMPLATE: &str = "{% for m in messages %}<|message_user|><|content_text|>{{ m.content }}<|end_message|>{% endfor %}{% if add_generation_prompt %}{{ messages[-1].content }}{% endif %}";

fn inkling_vocab() -> Vocab {
    Vocab::new(
        &[
            "<|message_user|>", "<|message_model|>", "<|content_thinking|>", "<|content_text|>", "<|end_message|>",
            "<|content_model_end_sampling|>", "<|content_invoke_tool_json|>",
        ],
        &[
            "Hi", "shell", "read_file", "{\"name\":\"shell\",\"args\":{\"command\":\"", "{\"name\":\"read_file\",\"args\":{\"path\":\"",
            "ls", "pwd", "a.txt", "\"}}", "plan", "po",
        ],
        Some(INKLING_TEMPLATE),
    )
}

/// Selectors: 1 text, 3 one call, 4 two calls, 5 a forced call (`pwd`) and then text.
fn inkling_model(v: &Vocab) -> rustmlx::nn::LlamaModel {
    let id = |s: &str| v.id(s);
    let (mm, ct, inv, em, es) = (id("<|message_model|>"), id("<|content_text|>"), id("<|content_invoke_tool_json|>"), id("<|end_message|>"), id("<|content_model_end_sampling|>"));
    let (txt, n1, n2, ja, jb) = (id("Hi"), id("shell"), id("read_file"), id("{\"name\":\"shell\",\"args\":{\"command\":\""), id("{\"name\":\"read_file\",\"args\":{\"path\":\""));
    let (v1, v3, v2, jz) = (id("ls"), id("pwd"), id("a.txt"), id("\"}}"));
    // Flags: 0 text next (selector 1, saw pwd), 1 saw ls, 2 parallel turn, 3 saw a.txt, 4 saw text,
    // 5 selector 5.
    let flags = vec![
        vec![id("1"), v3], vec![v1], vec![id("4"), id("5")], vec![v2], vec![txt], vec![id("5")],
    ];
    let rules = vec![
        rule(id("1"), mm, &[], &[]), rule(id("3"), mm, &[], &[]), rule(id("4"), mm, &[], &[]), rule(id("5"), mm, &[], &[]),
        rule(mm, ct, &[0], &[]), rule(mm, n1, &[], &[0, 1]), rule(mm, n2, &[1], &[]),
        rule(ct, txt, &[], &[]), rule(txt, em, &[], &[]),
        rule(n1, inv, &[], &[]), rule(n2, inv, &[], &[]), rule(inv, ja, &[], &[1]), rule(inv, jb, &[1], &[]),
        rule(ja, v1, &[], &[5]), rule(ja, v3, &[5], &[]), rule(jb, v2, &[], &[]),
        rule(v1, jz, &[], &[]), rule(v3, jz, &[], &[]), rule(v2, jz, &[], &[]), rule(jz, em, &[], &[]),
        // After a block: another one in a parallel turn, else the end (bonuses after the last call or a text).
        rule(em, mm, &[2], &[3, 4]), rule(em, es, &[], &[2]), rule(em, es, &[3], &[]).top(16.0), rule(em, es, &[4], &[]).top(16.0),
    ];
    scripted_model(Device::Gpu, v.size, &flags, &rules)
}

#[test]
fn inkling_tool_requests_end_where_the_model_ends() {
    let (h, th) = serve(inkling_vocab(), inkling_model);
    let addr = h.local_addr();
    assert_eq!(both(addr, "1", "auto", ""), reply("stop", "Hi", &[], 4));
    // Without tools `<|end_message|>` ends the turn (and is not counted).
    assert_eq!(both(addr, "1", "-", ""), reply("stop", "Hi", &[], 3));
    assert_eq!(both(addr, "1", "none", ""), reply("stop", "Hi", &[], 3));
    assert_eq!(both(addr, "3", "auto", ""), reply("tool_calls", "", &[SHELL_LS], 7));
    assert_eq!(both(addr, "4", "auto", ""), reply("tool_calls", "", &[SHELL_LS, READ_A], 14));
    assert_eq!(both(addr, "4", "required", ""), reply("tool_calls", "", &[SHELL_LS, READ_A], 14));
    assert_eq!(both(addr, "4", "auto", r#","parallel_tool_calls":false"#), reply("tool_calls", "", &[SHELL_LS], 6));
    assert_eq!(both(addr, "5", "required", ""), reply("tool_calls", "Hi", &[("shell", r#"{"command":"pwd"}"#)], 11));
    h.shutdown();
    th.join().unwrap();
}

/// The kinds of the streamed deltas in order: `c` content, `t` tool call.
fn stream_order(addr: SocketAddr, selector: &str, stop: &str) -> String {
    let (st, raw) = http_raw(addr, "/v1/chat/completions", &body(selector, "auto", true, stop));
    assert_eq!(st, 200, "{raw}");
    let mut out = String::new();
    for line in raw.lines().filter_map(|l| l.strip_prefix("data: ")).filter(|l| *l != "[DONE]") {
        let j = json::parse(line).unwrap();
        let Some(d) = j.get("choices").and_then(Json::as_array).and_then(|c| c.first()).and_then(|c| c.get("delta")) else { continue };
        if d.get("content").and_then(Json::as_str).is_some_and(|c| !c.is_empty()) {
            out.push('c');
        }
        if d.get("tool_calls").and_then(Json::as_array).is_some_and(|t| !t.is_empty()) {
            out.push('t');
        }
    }
    out
}

#[test]
fn muse_text_held_for_a_stop_string_is_released_before_the_next_message() {
    let (h, th) = serve(muse_vocab(), muse_model);
    let addr = h.local_addr();
    let read_a = [("read_file", r#"{"path":"a.txt"}"#)];
    assert_eq!(both(addr, "6", "auto", ""), reply("tool_calls", "Hi", &read_a, 12));
    // "Hi" could start the stop string "Hipo": it is held until the message ends, then released
    // ahead of the call; the stop string does not reach into the next message.
    let stop = r#","stop":["Hipo"]"#;
    assert_eq!(both(addr, "6", "auto", stop), reply("tool_calls", "Hi", &read_a, 12));
    assert_eq!(stream_order(addr, "6", stop), "ct");
    // Text across two messages: a stop string that would span them does not match.
    assert_eq!(both(addr, "7", "auto", stop), reply("stop", "Hipo", &[], 8));
    // A stop string inside the text message ends the turn there, one inside the second message too.
    assert_eq!(both(addr, "6", "auto", r#","stop":["i"]"#), reply("stop", "H", &[], 3));
    assert_eq!(both(addr, "7", "auto", r#","stop":["po"]"#), reply("stop", "Hi", &[], 8));
    h.shutdown();
    th.join().unwrap();

    // The same for two Inkling text blocks.
    let (h, th) = serve(inkling_vocab(), |v| {
        let (mm, ct, em) = ("<|message_model|>", "<|content_text|>", "<|end_message|>");
        let (flags, rules) = compile_script(v, &["<|message_user|>", ct, em], &[("1", vec![mm, ct, "Hi", em, mm, ct, "po", em, "<|content_model_end_sampling|>"])]);
        scripted_model(Device::Gpu, v.size, &flags, &rules)
    });
    let addr = h.local_addr();
    assert_eq!(both(addr, "1", "auto", ""), reply("stop", "Hipo", &[], 8));
    assert_eq!(both(addr, "1", "auto", r#","stop":["Hipo"]"#), reply("stop", "Hipo", &[], 8));
    assert_eq!(both(addr, "1", "auto", r#","stop":["po"]"#), reply("stop", "Hi", &[], 7));
    h.shutdown();
    th.join().unwrap();
}

/// A thought first (`to=self` / a thinking block), then text or a call: the thought goes to
/// `reasoning_content`, with the same split streamed and not.
#[test]
fn muse_and_inkling_thoughts_split_from_text_and_calls() {
    let (h, th) = serve(muse_vocab(), |v| {
        let (flags, rules) = compile_script(v, &["<|start|>", "<|message|>", "<|eot|>"], &[
            ("1", vec![" to=self", "<|message|>", "plan", "<|eom|>", "<|start|>", "assistant to=user", "<|message|>", "Hi", "<|eot|>"]),
            ("3", vec![" to=self", "<|message|>", "plan", "<|eom|>", "<|start|>", "assistant to=read_file", "<|message|>", "<atem:function_calls>\n",
                "<atem:invoke name=\"read_file\">\n<atem:parameter name=\"path\">", "a.txt", "</atem:parameter>\n</atem:invoke>\n</atem:function_calls>", "<|eom|>", "<|eot|>"]),
        ]);
        scripted_model(Device::Gpu, v.size, &flags, &rules)
    });
    let addr = h.local_addr();
    assert_eq!(both(addr, "1", "auto", ""), reply("stop", "Hi", &[], 8).thinking("plan"));
    assert_eq!(both(addr, "3", "auto", ""), reply("tool_calls", "", &[READ_A], 12).thinking("plan"));
    h.shutdown();
    th.join().unwrap();

    let (h, th) = serve(inkling_vocab(), |v| {
        let ex = ["<|message_user|>", "<|content_text|>", "<|end_message|>"];
        let (mm, th, ct, em) = ("<|message_model|>", "<|content_thinking|>", "<|content_text|>", "<|end_message|>");
        let (inv, jb) = ("<|content_invoke_tool_json|>", "{\"name\":\"read_file\",\"args\":{\"path\":\"");
        let (flags, rules) = compile_script(v, &ex, &[
            ("1", vec![mm, th, "plan", em, mm, ct, "Hi", em, "<|content_model_end_sampling|>"]),
            ("3", vec![mm, th, "plan", em, mm, "read_file", inv, jb, "a.txt", "\"}}", em, "<|content_model_end_sampling|>"]),
        ]);
        scripted_model(Device::Gpu, v.size, &flags, &rules)
    });
    let addr = h.local_addr();
    assert_eq!(both(addr, "1", "auto", ""), reply("stop", "Hi", &[], 8).thinking("plan"));
    assert_eq!(both(addr, "3", "auto", ""), reply("tool_calls", "", &[READ_A], 11).thinking("plan"));
    h.shutdown();
    th.join().unwrap();
}

/// Requests decoded side by side in the batched step give the same turns as one at a time.
#[test]
fn muse_and_inkling_turns_agree_when_slots_decode_together() {
    for muse in [true, false] {
        let (h, th) = if muse { serve_slots(muse_vocab(), 3, muse_model) } else { serve_slots(inkling_vocab(), 3, inkling_model) };
        let addr = h.local_addr();
        let jobs: Vec<(&str, &str)> = vec![("1", "auto"), ("3", "auto"), ("4", "auto"), ("4", "required"), ("5", "required"), ("3", "auto"), ("4", "auto"), ("1", "auto")];
        let alone: Vec<_> = jobs.iter().map(|(s, c)| scripted::ask(addr, s, c, false, "")).collect();
        for round in 0..3 {
            let threads: Vec<_> = jobs
                .iter()
                .map(|&(s, c)| {
                    let stream = round % 2 == 0;
                    std::thread::spawn(move || scripted::ask(addr, s, c, stream, ""))
                })
                .collect();
            let together: Vec<_> = threads.into_iter().map(|t| t.join().unwrap()).collect();
            assert_eq!(together, alone, "muse={muse} round {round}");
        }
        h.shutdown();
        th.join().unwrap();
    }
}
