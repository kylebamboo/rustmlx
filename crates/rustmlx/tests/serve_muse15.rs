//! Muse Glimmer 1.5 `to=commentary` messages through the real serve path on a scripted model
//! (`tests/support/scripted.rs`): a commentary aside is user-visible content that ends with
//! `<|eom|>` and is always followed by another message (a tool call, more commentary, or the final
//! answer), with or without tools. Each request runs streamed and not streamed and the two agree.
#![allow(clippy::unwrap_used, clippy::expect_used)]

#[path = "support/agentic.rs"]
mod agentic;
#[path = "support/scripted.rs"]
mod scripted;

use rustmlx::Device;
use scripted::{READ_A, SHELL_LS, Vocab, both, compile_script, scripted_model, serve};

const TEMPLATE: &str = "{# <atem:function_calls> #}{% for m in messages %}<|start|>{{ m.role }}<|message|>{{ m.content }}<|eot|>{% endfor %}{% if add_generation_prompt %}<|start|>assistant{{ messages[-1].content }}{% endif %}";
const SHELL: &str = "<atem:invoke name=\"shell\">\n<atem:parameter name=\"command\">";
const READ: &str = "<atem:invoke name=\"read_file\">\n<atem:parameter name=\"path\">";
const SHELL_END: &str = "</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";

fn vocab() -> Vocab {
    Vocab::new(
        &["<|start|>", "<|message|>", "<|eom|>", "<|eot|>"],
        &[
            " to=commentary", " to=shell", " to=user", " to=self", "assistant to=commentary", "assistant to=read_file", "assistant to=shell", "assistant to=user",
            "plan", "Sure", "Hi", "Done", "<atem:function_calls>\n", SHELL, READ, "ls", "a.txt", SHELL_END,
        ],
        Some(TEMPLATE),
    )
}

const SELF: [&str; 5] = [" to=self", "<|message|>", "plan", "<|eom|>", "<|start|>"];
const COMMENT: [&str; 4] = [" to=commentary", "<|message|>", "Sure", "<|eom|>"];
const READ_CALL: [&str; 7] = ["assistant to=read_file", "<|message|>", "<atem:function_calls>\n", READ, "a.txt", SHELL_END, "<|eot|>"];

/// One scripted turn (the model replays `tokens` in order) served with tools; each request runs
/// streamed and not streamed. The script's tokens are all distinct, so the model needs no state.
fn turn(tokens: &[String], choice: &str, extra: &str) -> scripted::Reply {
    let toks: Vec<&'static str> = tokens.iter().map(|t| &*Box::leak(t.clone().into_boxed_str())).collect();
    let (h, th) = serve(vocab(), move |v| {
        let ex = ["<|start|>", "<|message|>", "<|eot|>", "<|eom|>"];
        let (flags, rules) = compile_script(v, &ex, &[("1", toks)]);
        scripted_model(Device::Gpu, v.size, &flags, &rules)
    });
    let r = both(h.local_addr(), "1", choice, extra);
    h.shutdown();
    th.join().unwrap();
    r
}

fn cat(parts: &[&[&str]]) -> Vec<String> {
    parts.concat().iter().map(|s| s.to_string()).collect()
}

#[test]
fn commentary_is_content_in_order_before_answers_and_calls() {
    let answer = ["<|start|>", "assistant to=user", "<|message|>", "Done", "<|eot|>"];
    let ans = |p: &[&str]| cat(&[p, &answer]);
    // Commentary then the answer, with and without tools: both messages are content.
    for choice in ["auto", "-", "none"] {
        let r = turn(&ans(&COMMENT), choice, "");
        assert_eq!((r.finish.as_str(), r.content.as_str(), r.reasoning.as_str()), ("stop", "SureDone", ""), "{choice}");
    }
    // A thought, a commentary aside, then the answer.
    let r = turn(&ans(&[&SELF[..], &["assistant to=commentary"][..], &COMMENT[1..]].concat()), "auto", "");
    assert_eq!((r.content.as_str(), r.reasoning.as_str()), ("SureDone", "plan"));
    // Commentary, then one call: the aside is the content of the tool-call turn.
    let r = turn(&cat(&[&COMMENT, &["<|start|>"], &READ_CALL]), "auto", "");
    assert_eq!((r.finish.as_str(), r.content.as_str()), ("tool_calls", "Sure"));
    assert_eq!(r.calls, scripted::calls(&[READ_A]));
    // Commentary, then two calls (one per message).
    let two = ["<|eom|>", "<|start|>", "assistant to=shell", "<|message|>", "<atem:function_calls>\n", SHELL, "ls", SHELL_END, "<|eot|>"];
    let first = &READ_CALL[..6];
    let r = turn(&cat(&[&COMMENT, &["<|start|>"], first, &two]), "auto", "");
    assert_eq!((r.finish.as_str(), r.content.as_str()), ("tool_calls", "Sure"));
    assert_eq!(r.calls, scripted::calls(&[READ_A, SHELL_LS]));
    // Without a thought and commentary: a forced call then still ends the turn.
    let r = turn(&cat(&[&COMMENT, &["<|start|>"], &READ_CALL]), "required", "");
    assert_eq!(r.calls, scripted::calls(&[READ_A]));
}
