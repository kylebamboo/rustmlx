//! Mistral `[THINK]...[/THINK]` reasoning (Ministral 3 Reasoning, Magistral) through the real
//! serve path on a scripted model (`tests/support/scripted.rs`): the thought goes to
//! `reasoning_content`, text and `[TOOL_CALLS]` calls follow, an unclosed thought and a call that
//! ends it are handled, and forced `tool_choice` grammars let the thought come first. Streamed
//! and not streamed requests agree on reasoning, content, calls, finish reason and tokens.
#![allow(clippy::unwrap_used, clippy::expect_used)]

#[path = "support/agentic.rs"]
mod agentic;
#[path = "support/scripted.rs"]
mod scripted;

use rustmlx::Device;
use rustmlx::serve::chat::{ThoughtProtocol, TokenStreamDecoder, bracket_think_protocol, default_stop_token_ids};
use rustmlx::serve::tools::ToolFamily;
use scripted::{SHELL_LS, Vocab, both, compile_script, reply, scripted_model, serve};

const TPL: &str = "{# [THINK] #}{% for m in messages %}[INST]{{ m.content }}[/INST]{% endfor %}{% if add_generation_prompt %}{{ messages[-1].content }}{% endif %}";
const JSON_LS: &str = "{\"command\":\"ls\"}";

fn vocab() -> Vocab {
    Vocab::new(
        &["[INST]", "[/INST]", "</s>", "[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]"],
        &["Hi", "plan", "shell", JSON_LS],
        Some(TPL),
    )
}

fn script() -> Vec<(&'static str, Vec<&'static str>)> {
    let call = ["[TOOL_CALLS]", "shell", "[ARGS]", JSON_LS, "</s>"];
    let with = |head: &[&'static str]| head.iter().chain(call.iter()).copied().collect::<Vec<_>>();
    vec![
        ("1", vec!["[THINK]", "plan", "[/THINK]", "Hi", "</s>"]),
        ("2", vec!["Hi", "</s>"]),
        ("3", with(&["[THINK]", "plan", "[/THINK]"])),
        ("5", with(&["[THINK]", "plan"])),
        ("6", vec!["[THINK]", "plan", "</s>"]),
        ("7", with(&[])),
    ]
}

#[test]
fn mistral_thoughts_split_from_text_and_calls_on_every_choice() {
    let (h, th) = serve(vocab(), |v| {
        let (flags, rules) = compile_script(v, &["[INST]", "[/INST]"], &script());
        scripted_model(Device::Gpu, v.size, &flags, &rules)
    });
    let addr = h.local_addr();
    // Text after a thought, and text without one.
    assert_eq!(both(addr, "1", "auto", ""), reply("stop", "Hi", &[], 4).thinking("plan"));
    assert_eq!(both(addr, "2", "auto", ""), reply("stop", "Hi", &[], 1));
    // A thought closed with `[/THINK]` and then a call, under every tool choice (a forced
    // grammar has to let the thought come first).
    for choice in ["auto", "required", "{\"type\":\"function\",\"function\":{\"name\":\"shell\"}}"] {
        assert_eq!(both(addr, "3", choice, ""), reply("tool_calls", "", &[SHELL_LS], 7).thinking("plan"), "{choice}");
        // The call ends an unclosed thought.
        assert_eq!(both(addr, "5", choice, ""), reply("tool_calls", "", &[SHELL_LS], 6).thinking("plan"), "{choice}");
        // A call with no thought.
        assert_eq!(both(addr, "7", choice, ""), reply("tool_calls", "", &[SHELL_LS], 4), "{choice}");
    }
    // An unclosed thought is all reasoning; no tools in the request is the same.
    assert_eq!(both(addr, "6", "auto", ""), reply("stop", "", &[], 2).thinking("plan"));
    assert_eq!(both(addr, "6", "-", ""), reply("stop", "", &[], 2).thinking("plan"));
    assert_eq!(both(addr, "1", "-", ""), reply("stop", "Hi", &[], 4).thinking("plan"));
    h.shutdown();
    th.join().unwrap();
}

fn run_decoder(v: &Vocab, split: bool, ids: &[&str]) -> (String, String) {
    let stops = default_stop_token_ids(&v.tok);
    let mut dec = TokenStreamDecoder::new(ThoughtProtocol::BracketThink { prefilled_open: false }, split, vec![]);
    let (mut r, mut c) = (String::new(), String::new());
    for t in ids {
        let out = dec.push_token(&v.tok, &stops, v.id(t)).unwrap();
        r.push_str(&out.reasoning_delta);
        c.push_str(&out.content_delta);
    }
    let (rf, cf) = dec.finish_on_length(&v.tok).unwrap();
    (r + &rf, c + &cf)
}

#[test]
fn bracket_think_decoder_splits_or_keeps_the_tags() {
    let v = vocab();
    let seq = ["[THINK]", "plan", "[/THINK]", "Hi"];
    assert_eq!(run_decoder(&v, true, &seq), ("plan".into(), "Hi".into()));
    // Unsplit, the thought stays in the content with its tags.
    assert_eq!(run_decoder(&v, false, &seq), (String::new(), "[THINK]plan[/THINK]Hi".into()));
    assert_eq!(run_decoder(&v, true, &["[THINK]", "plan"]), ("plan".into(), String::new()));
    assert_eq!(run_decoder(&v, true, &["Hi"]), (String::new(), "Hi".into()));
}

/// A vocabulary with both tag pairs whose template prefills `<think>` keeps the `<think>` flow:
/// the thought is reasoning, not content.
#[test]
fn a_template_that_thinks_with_angle_tags_is_not_taken_for_mistral() {
    let tpl = "{% for m in messages %}[INST]{{ m.content }}[/INST]{% endfor %}{% if add_generation_prompt %}<think>\n{{ messages[-1].content }}{% endif %}";
    let v = Vocab::new(&["[INST]", "[/INST]", "</s>", "[THINK]", "[/THINK]", "<think>", "</think>"], &["Hi", "plan"], Some(tpl));
    let (h, th) = serve(v, |v| {
        let (flags, rules) = compile_script(v, &["[INST]", "[/INST]"], &[("1", vec!["<think>", "plan", "</think>", "Hi", "</s>"])]);
        scripted_model(Device::Gpu, v.size, &flags, &rules)
    });
    assert_eq!(both(h.local_addr(), "1", "-", ""), reply("stop", "Hi", &[], 4).thinking("plan"));
    h.shutdown();
    th.join().unwrap();
}

/// Without `[THINK]` in the template (Devstral, Small 3.2 share the vocabulary), the protocol is
/// not Mistral's and a forced `tool_choice` cannot start with the `[THINK]` token.
#[test]
fn a_non_reasoning_template_does_not_allow_think_in_a_forced_grammar() {
    let v = vocab();
    assert_eq!(bracket_think_protocol(&v.tok, false, "[INST]hi[/INST]"), None);
    assert_eq!(
        bracket_think_protocol(&v.tok, true, "[INST]hi[/INST]"),
        Some(ThoughtProtocol::BracketThink { prefilled_open: false })
    );
    assert_eq!(
        bracket_think_protocol(&v.tok, false, "[INST]hi[/INST][THINK]"),
        Some(ThoughtProtocol::BracketThink { prefilled_open: true })
    );
    let dec = TokenStreamDecoder::new(ThoughtProtocol::XmlThink { prefilled_open: false }, true, vec![]);
    let (_, ids) = dec.answer_preamble_allowlist(&v.tok).unwrap();
    assert!(!ids.contains(&v.id("[THINK]")), "{ids:?}");
    let dec = TokenStreamDecoder::new(ThoughtProtocol::BracketThink { prefilled_open: false }, true, vec![]);
    assert_eq!(dec.answer_preamble_allowlist(&v.tok).unwrap().1, vec![v.id("[THINK]")]);
}

/// After a `[TOOL_CALLS]` ends a thought, a `[` at the end of a call's arguments is released at
/// once, not held back as a possible `[/THINK]`.
#[test]
fn a_bracket_in_call_arguments_is_not_held_back() {
    let v = vocab();
    let stops = default_stop_token_ids(&v.tok);
    let mut dec = TokenStreamDecoder::new(ThoughtProtocol::BracketThink { prefilled_open: false }, true, vec![]);
    ToolFamily::Mistral { args_tag: true }.configure_decoder(&mut dec, false);
    let mut content = String::new();
    for t in ["[THINK]", "plan", "[TOOL_CALLS]", "shell", "[ARGS]"] {
        content.push_str(&dec.push_token(&v.tok, &stops, v.id(t)).unwrap().content_delta);
    }
    // Byte token `[`, as in `{"a":[`.
    let out = dec.push_token(&v.tok, &stops, u32::from(b'[')).unwrap();
    content.push_str(&out.content_delta);
    assert_eq!(content, "[TOOL_CALLS]shell[ARGS][");
}
