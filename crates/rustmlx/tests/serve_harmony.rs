//! gpt-oss Harmony turns through the real serve path (scheduler, stream decoder, call-open
//! detector, grammar session, parser) on a scripted model (`tests/support/scripted.rs`): an
//! analysis message split into `reasoning_content`, a `final` answer, a call on the commentary
//! channel (`to=functions.NAME`, arguments, `<|call|>`), a preamble before a call, and requests
//! without tools or with `tool_choice: none`. Each request runs both streamed and not streamed and
//! the two must agree.
#![allow(clippy::unwrap_used, clippy::expect_used)]

#[path = "support/agentic.rs"]
mod agentic;
#[path = "support/scripted.rs"]
mod scripted;

use rustmlx::Device;
use rustmlx::json;
use scripted::{SHELL_LS, Vocab, both, reply, rule, scripted_model, serve};

const TEMPLATE: &str = "{# <|channel|>analysis<|message|> message.thinking reasoning_effort #}{% for m in messages %}<|start|>{{ m.role }}<|message|>{{ m.content }}<|end|>{% endfor %}{% if add_generation_prompt %}<|start|>assistant{{ messages[-1].content }}{% endif %}";

fn vocab() -> Vocab {
    Vocab::new(
        &["<|start|>", "<|channel|>", "<|message|>", "<|end|>", "<|return|>", "<|call|>", "<|constrain|>"],
        &["analysis", "final", "commentary", "commentary to=functions.shell", "assistant", "json", "think", "Hi", "{\"command\":\"ls\"}"],
        Some(TEMPLATE),
    )
}

/// Selectors (the last prompt byte): 1 thinks then answers, 2 answers, 3 thinks then calls, 4 calls.
/// A rule's logit is `top - 16 * pos.len()` plus 16 per positive flag set, minus 16 per negative flag
/// set, and rules for the same `(prev, next)` add up, so each pair here has one rule with at most one `pos`.
fn model(v: &Vocab) -> rustmlx::nn::LlamaModel {
    let id = |s: &str| v.id(s);
    let (start, ch, msg, end, ret, call, con) = (id("<|start|>"), id("<|channel|>"), id("<|message|>"), id("<|end|>"), id("<|return|>"), id("<|call|>"), id("<|constrain|>"));
    let (ana, fin, cmt, asst, json, think, hi) = (id("analysis"), id("final"), id("commentary to=functions.shell"), id("assistant"), id("json"), id("think"), id("Hi"));
    let (args, sp) = (id("{\"command\":\"ls\"}"), id(" "));
    // Flags: 0 think first (1, 3), 1 answer wanted (1, 2), 2 call wanted (3, 4), 3 saw analysis, 4 saw think, 5 saw final, 6 saw json.
    let flags = vec![vec![id("1"), id("3")], vec![id("1"), id("2")], vec![id("3"), id("4")], vec![ana], vec![think], vec![fin], vec![json]];
    let rules = vec![
        rule(id("1"), ch, &[], &[]), rule(id("2"), ch, &[], &[]), rule(id("3"), ch, &[], &[]), rule(id("4"), ch, &[], &[]),
        rule(ch, ana, &[0], &[3]).top(50.0), rule(ch, fin, &[1], &[]), rule(ch, cmt, &[2], &[]),
        rule(ana, msg, &[], &[]), rule(fin, msg, &[], &[]), rule(cmt, sp, &[], &[]), rule(sp, con, &[], &[]), rule(con, json, &[], &[]), rule(json, msg, &[], &[]),
        rule(msg, think, &[3], &[4]), rule(msg, hi, &[5], &[]), rule(msg, args, &[6], &[]),
        rule(think, end, &[], &[]), rule(end, start, &[], &[]), rule(start, asst, &[], &[]), rule(asst, ch, &[], &[]),
        rule(hi, ret, &[], &[]), rule(args, call, &[], &[]),
    ];
    scripted_model(Device::Gpu, v.size, &flags, &rules)
}

#[test]
fn harmony_turns_split_reasoning_content_and_calls() {
    let (h, th) = serve(vocab(), model);
    let addr = h.local_addr();
    // analysis, then the final answer; `<|end|>` between messages does not end the turn
    let answer = both(addr, "1", "auto", "");
    assert_eq!(answer, reply("stop", "Hi", &[], answer.completion_tokens).thinking("think"));
    assert_eq!(answer.completion_tokens, 11, "analysis (5) + start, assistant, channel, final, message, Hi");
    assert_eq!(both(addr, "1", "-", ""), answer);
    assert_eq!(both(addr, "1", "none", ""), answer);
    assert_eq!(both(addr, "2", "auto", ""), reply("stop", "Hi", &[], 4));
    // a call on the commentary channel, after thinking or first; the arguments are the model's JSON
    let call = both(addr, "3", "auto", "");
    assert_eq!(call, reply("tool_calls", "", &[SHELL_LS], call.completion_tokens).thinking("think"));
    assert_eq!(call.completion_tokens, 14);
    assert_eq!(both(addr, "4", "auto", ""), reply("tool_calls", "", &[SHELL_LS], 7));
    assert_eq!(both(addr, "4", "required", ""), reply("tool_calls", "", &[SHELL_LS], 7));
    assert_eq!(both(addr, "4", "auto", r#","parallel_tool_calls":false"#), reply("tool_calls", "", &[SHELL_LS], 7));
    assert_eq!(both(addr, "3", "required", ""), call);
    // a call with tools off is consumed: the turn ends with no content and no call
    assert_eq!(both(addr, "4", "-", ""), reply("stop", "", &[], 7));
    h.shutdown();
    th.join().unwrap();
}

/// The grammar gate follows the message structure: a tool grammar (which starts after `<|channel|>`)
/// leaves the framing tokens and an `analysis` channel free and takes over on `commentary`; a request
/// grammar (`response_format`) covers the answer body only.
#[test]
fn harmony_grammar_gate_follows_the_message_header() {
    use rustmlx::serve::chat::{TokenStreamDecoder, default_stop_token_ids, harmony_protocol};
    let v = vocab();
    let tok = &v.tok;
    let (start, ch, msg, end) = (v.id("<|start|>"), v.id("<|channel|>"), v.id("<|message|>"), v.id("<|end|>"));
    let (ana, fin, cmt) = (v.id("analysis"), v.id("final"), v.id("commentary to=functions.shell"));
    let stops = default_stop_token_ids(tok);
    assert!(stops.contains(&v.id("<|return|>")) && stops.contains(&v.id("<|call|>")) && !stops.contains(&end), "`<|end|>` ends a message, not the turn");
    let gate = |tools: bool, ids: &[u32]| -> Vec<Option<Vec<u32>>> {
        let mut dec = TokenStreamDecoder::new(harmony_protocol(tok).unwrap(), true, vec![]);
        if tools {
            dec.harmony_tools();
        }
        let mut out = vec![dec.answer_preamble_allowlist(tok).map(|(_, mut f)| { f.sort_unstable(); f })];
        for &t in ids {
            dec.push_token(tok, &stops, t).unwrap();
            out.push(dec.answer_preamble_allowlist(tok).map(|(_, mut f)| { f.sort_unstable(); f }));
        }
        out
    };
    let sorted = |mut f: Vec<u32>| { f.sort_unstable(); Some(f) };
    // tool grammar: free framing, free analysis, grammar from the commentary channel on
    let g = gate(true, &[ch, ana, msg, v.id("think"), end, start, v.id("assistant"), ch, cmt, msg, v.id("{\"command\":\"ls\"}")]);
    assert_eq!(g[0], sorted(vec![start, ch]));
    assert_eq!(g[1], sorted(vec![ana]), "after <|channel|> only an analysis channel is a preamble");
    assert!(g[2..5].iter().all(Option::is_none), "inside an analysis message the grammar sleeps");
    assert_eq!(g[5], sorted(vec![start, ch]), "after <|end|> the next message header is free");
    assert_eq!(g[6], sorted(vec![ch, v.id("assistant")]));
    assert_eq!(g[8], sorted(vec![ana]));
    assert_eq!(g[9], Some(vec![]), "the commentary channel hands over to the grammar");
    assert_eq!(g[10], None, "a call message body is the grammar's already");
    // request grammar: free through the header, on from the answer body
    let g = gate(false, &[ch, fin, msg, v.id("Hi")]);
    assert!(g[0].as_ref().is_some_and(|f| f.contains(&ch) && f.contains(&fin) && f.contains(&msg)));
    assert_eq!(g[3], Some(vec![]));
    assert_eq!(gate(false, &[ch, ana, msg])[3], None, "never inside the analysis message");
}

/// Stray framing: an `<|end|>` with no message open and a header opening inside an answer body.
#[test]
fn harmony_decoder_survives_stray_framing() {
    use rustmlx::serve::chat::{TokenStreamDecoder, default_stop_token_ids, harmony_protocol};
    let v = vocab();
    let stops = default_stop_token_ids(&v.tok);
    let id = |t: &str| v.id(t);
    let run = |ids: &[u32]| {
        let mut dec = TokenStreamDecoder::new(harmony_protocol(&v.tok).unwrap(), true, vec![]);
        let (mut r, mut c) = (String::new(), String::new());
        for &t in ids {
            let o = dec.push_token(&v.tok, &stops, t).unwrap();
            r += &o.reasoning_delta;
            c += &o.content_delta;
        }
        (r, c)
    };
    let (ch, msg, end, start) = (id("<|channel|>"), id("<|message|>"), id("<|end|>"), id("<|start|>"));
    assert_eq!(run(&[end, end, ch, id("final"), msg, id("Hi")]).1, "Hi", "a stray <|end|> is not text");
    let (r, c) = run(&[ch, id("final"), msg, id("Hi"), start, id("assistant"), ch, id("analysis"), msg, id("think")]);
    assert_eq!((r.as_str(), c.as_str()), ("think", "Hi"), "a header inside a body ends it");
}

/// A request grammar cannot sample the header tokens: they are control bytes in the trie, which a JSON
/// string rejects, while the tool grammar names them.
#[test]
fn harmony_header_tokens_are_unreachable_from_a_json_string() {
    use rustmlx::grammar::{VocabByteTrie, compile_json_schema};
    use rustmlx::serve::chat::default_stop_token_ids;
    let v = vocab();
    let trie = VocabByteTrie::build(&v.tok, &default_stop_token_ids(&v.tok), v.size).unwrap();
    let schema = json::parse(r#"{"type":"object","properties":{"text":{"type":"string"}},"required":["text"]}"#).unwrap();
    let st = compile_json_schema(&schema).unwrap().start_state().unwrap().step_bytes(br#"{"text":"ab"#).unwrap().unwrap();
    for t in ["<|channel|>", "<|message|>", "<|constrain|>"] {
        assert!(st.step_token(&trie, v.id(t)).unwrap().is_none(), "{t} inside a string field");
    }
    assert!(st.step_token(&trie, v.id("think")).unwrap().is_some(), "ordinary text still goes");
}

/// Thinking switched off (gpt-oss still writes an analysis message): its text is dropped, not merged into
/// the answer; `reasoning_format: none` asked for explicitly keeps it in the content. Streamed or not,
/// OpenAI and Ollama routes.
#[test]
fn harmony_thinking_off_drops_the_analysis_message() {
    use agentic::http_raw;
    let (h, th) = serve(vocab(), model);
    let addr = h.local_addr();
    assert_eq!(both(addr, "1", "-", r#","enable_thinking":false"#), reply("stop", "Hi", &[], 11));
    assert_eq!(both(addr, "1", "-", r#","reasoning_effort":"none""#), reply("stop", "Hi", &[], 11));
    assert_eq!(both(addr, "1", "-", ""), reply("stop", "Hi", &[], 11).thinking("think"));
    // with thinking on, `reasoning_format: none` merges the analysis into the content
    assert_eq!(both(addr, "1", "-", r#","reasoning_format":"none""#).content, "thinkHi");
    let ollama = |stream: bool, think: &str| -> (String, String) {
        let body = format!(r#"{{"model":"m","messages":[{{"role":"user","content":"1"}}],"stream":{stream}{think},"options":{{"temperature":0}}}}"#);
        let (st, raw) = http_raw(addr, "/api/chat", &body);
        assert_eq!(st, 200, "{raw}");
        let (mut content, mut thinking) = (String::new(), String::new());
        for line in raw.lines().filter(|l| !l.is_empty()) {
            let m = json::parse(line).unwrap();
            let m = m.get("message").unwrap();
            content.push_str(m.get("content").and_then(rustmlx::json::Json::as_str).unwrap_or(""));
            thinking.push_str(m.get("thinking").and_then(rustmlx::json::Json::as_str).unwrap_or(""));
        }
        (content, thinking)
    };
    for stream in [false, true] {
        assert_eq!(ollama(stream, r#","think":false"#), ("Hi".into(), String::new()), "stream={stream}");
        assert_eq!(ollama(stream, ""), ("Hi".into(), "think".into()), "stream={stream}");
    }
    h.shutdown();
    th.join().unwrap();
}

/// Consecutive messages of one kind are separated by a blank line (the reference glues them together).
#[test]
fn harmony_messages_of_one_kind_are_separated() {
    use rustmlx::serve::chat::{TokenStreamDecoder, default_stop_token_ids, harmony_protocol};
    let v = vocab();
    let stops = default_stop_token_ids(&v.tok);
    let id = |t: &str| v.id(t);
    let (start, ch, msg, end, asst) = (id("<|start|>"), id("<|channel|>"), id("<|message|>"), id("<|end|>"), id("assistant"));
    let mut dec = TokenStreamDecoder::new(harmony_protocol(&v.tok).unwrap(), true, vec![]);
    let (mut r, mut c) = (String::new(), String::new());
    let seq = [ch, id("analysis"), msg, id("think"), end, start, asst, ch, id("analysis"), msg, id("think"), end, start, asst, ch, id("commentary"), msg, id("Hi"), end, start, asst, ch, id("final"), msg, id("Hi")];
    for t in seq {
        let o = dec.push_token(&v.tok, &stops, t).unwrap();
        r += &o.reasoning_delta;
        c += &o.content_delta;
    }
    let (rf, cf) = dec.finish_on_length(&v.tok).unwrap();
    assert_eq!((format!("{r}{rf}"), format!("{c}{cf}")), ("think\n\nthink".to_string(), "Hi\n\nHi".to_string()));
}
