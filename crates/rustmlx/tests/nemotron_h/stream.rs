//! Whitespace at the edges of a thought and before a Qwen-XML call, as the GGUF reference's Nemotron
//! parser leaves it: the thought ends without its trailing newline, a call that opens an answer has
//! no leading blank content, at any chunking.

use rustmlx::json;
use rustmlx::serve::chat::ThinkSplitter;
use rustmlx::serve::tools::{ToolDef, ToolFamily, ToolStreamParser};

#[test]
fn thought_loses_the_whitespace_before_its_close_tag() {
    let text = "<think>\nplan it\n\n</think>\nanswer";
    for chunk in [1, 2, 3, 100] {
        let mut ts = ThinkSplitter::new(true, false);
        let (mut r, mut c) = (String::new(), String::new());
        let chars: Vec<char> = text.chars().collect();
        for piece in chars.chunks(chunk) {
            let (a, b) = ts.push(&piece.iter().collect::<String>());
            r.push_str(&a);
            c.push_str(&b);
        }
        let (a, b) = ts.finish();
        r.push_str(&a);
        c.push_str(&b);
        assert_eq!((r.as_str(), c.as_str()), ("plan it", "answer"), "chunk {chunk}");
    }
}

#[test]
fn qwen_xml_call_after_blank_text_has_no_content() {
    let defs = vec![ToolDef { name: "f".into(), description: String::new(), parameters: json::parse(r#"{"type":"object","properties":{"a":{"type":"string"}}}"#).unwrap(), strict: false }];
    let text = "\n<tool_call>\n<function=f>\n<parameter=a>\nx\n</parameter>\n</function>\n</tool_call>";
    for chunk in [1, 4, 100] {
        let mut p = ToolStreamParser::new(true, ToolFamily::Qwen4Xml, defs.clone(), 1);
        let (mut content, mut calls) = (String::new(), 0);
        let bytes = text.as_bytes();
        for piece in bytes.chunks(chunk) {
            let (c, d) = p.push(std::str::from_utf8(piece).unwrap());
            content.push_str(&c);
            calls += d.len();
        }
        let (c, d) = p.finish();
        content.push_str(&c);
        calls += d.len();
        assert_eq!(content, "", "chunk {chunk}");
        assert!(calls > 0);
    }
    // text before the call keeps its own whitespace
    let mut p = ToolStreamParser::new(true, ToolFamily::Qwen4Xml, defs, 1);
    let (c, _) = p.push("Checking.\n<tool_call>\n<function=f>\n</function>\n</tool_call>");
    assert_eq!(c, "Checking.\n");
}

/// A thought that ends at the call's open tag (kept in the answer) also loses its trailing whitespace, streamed
/// or not, with `[THINK]` tags as with `<think>`.
#[test]
fn thought_ended_by_a_call_and_other_tags_lose_trailing_whitespace_too() {
    let run = |chunk: usize, text: &str, tags: Option<(&'static str, &'static str)>, early: bool| {
        let mut ts = ThinkSplitter::new(true, false);
        if let Some((o, c)) = tags {
            ts = ts.with_tags(o, c);
        }
        if early {
            ts.set_early_close("<tool_call>");
            ts.allow_early_close();
        }
        let (mut r, mut c) = (String::new(), String::new());
        let chars: Vec<char> = text.chars().collect();
        for piece in chars.chunks(chunk) {
            let (a, b) = ts.push(&piece.iter().collect::<String>());
            r.push_str(&a);
            c.push_str(&b);
        }
        let (a, b) = ts.finish();
        (r + &a, c + &b)
    };
    for chunk in [1, 3, 1000] {
        assert_eq!(run(chunk, "<think>\nplan\n\n<tool_call>\nx", None, true), ("plan".into(), "<tool_call>\nx".into()), "early, chunk {chunk}");
        assert_eq!(run(chunk, "[THINK]why \n[/THINK]ok", Some(("[THINK]", "[/THINK]")), false), ("why".into(), "ok".into()), "[THINK], chunk {chunk}");
        // whitespace inside the thought stays
        assert_eq!(run(chunk, "<think>a\n\nb \n</think>c", None, false), ("a\n\nb".into(), "c".into()), "inner, chunk {chunk}");
    }
}
