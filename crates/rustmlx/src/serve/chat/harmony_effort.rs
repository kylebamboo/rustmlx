//! gpt-oss `reasoning_effort` and message conventions for the Harmony chat template.
//!
//! The template writes `Reasoning: {reasoning_effort}` into the system message (default `medium`)
//! and the model only knows `low`, `medium` and `high`; it cannot think less than `low`, so
//! "off" requests map to `low`. Assistant history carries its reasoning in a `thinking` field,
//! which the template renders only in front of a tool call (and on a training-style last turn).

use crate::tokenizer::jinja::Value;
use std::collections::HashMap;

/// The Harmony level for an OpenAI-style effort word, `None` for an unknown word (the template
/// then writes it as given).
pub(super) fn level(word: &str) -> Option<&'static str> {
    match word.to_ascii_lowercase().as_str() {
        "none" | "off" | "minimal" | "low" => Some("low"),
        "medium" => Some("medium"),
        "high" | "xhigh" | "max" => Some("high"),
        _ => None,
    }
}

/// Normalise `reasoning_effort` in the template context; a disabled thinking mode with no
/// explicit effort selects `low`.
pub(super) fn normalize(ctx: &mut HashMap<String, Value>, disable_thinking: bool) {
    let mapped = match ctx.get("reasoning_effort") {
        Some(Value::Str(s)) => level(s),
        Some(_) => None,
        None => disable_thinking.then_some("low"),
    };
    if let Some(l) = mapped {
        ctx.insert("reasoning_effort".into(), Value::Str(l.into()));
    }
}

/// The template reads an assistant message's reasoning from `thinking`: copy `reasoning_content`
/// (or `reasoning`) there; on a message that also carries tool calls (the template refuses both
/// fields) its `content` is appended to the thinking, so the analysis message keeps both texts.
pub(super) fn fix_messages(msgs: &mut [Value]) {
    for m in msgs {
        let Value::Map(entries) = m else { continue };
        if !entries.iter().any(|(k, v)| k == "role" && matches!(v, Value::Str(r) if r == "assistant")) || entries.iter().any(|(k, _)| k == "thinking") {
            continue;
        }
        let reasoning = ["reasoning_content", "reasoning"].iter().find_map(|key| match entries.iter().find(|(k, _)| k == key) {
            Some((_, Value::Str(s))) => Some(s.clone()),
            _ => None,
        });
        // an empty echo of the field (`reasoning_content: ""`) carries nothing and must not cost the content
        let Some(thinking) = reasoning.filter(|t| !t.is_empty()) else { continue };
        let mut thinking = thinking;
        if entries.iter().any(|(k, v)| k == "tool_calls" && matches!(v, Value::List(l) if !l.is_empty())) {
            // the template refuses content next to thinking, and the visible text before a call is analysis
            // to it too: one analysis message, reasoning first, so the prompt keeps what the model said
            if let Some(Value::Str(c)) = entries.iter().find(|(k, _)| k == "content").map(|(_, v)| v)
                && !c.is_empty()
            {
                thinking = format!("{thinking}\n{c}");
            }
            entries.retain(|(k, _)| k != "content");
        }
        entries.push(("thinking".into(), Value::Str(thinking)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn levels_and_disabled_default() {
        assert_eq!(level("None"), Some("low"));
        assert_eq!(level("xhigh"), Some("high"));
        assert_eq!(level("bogus"), None);
        let mut ctx = HashMap::new();
        normalize(&mut ctx, false);
        assert!(!ctx.contains_key("reasoning_effort"));
        normalize(&mut ctx, true);
        assert!(matches!(ctx.get("reasoning_effort"), Some(Value::Str(s)) if s == "low"));
        ctx.insert("reasoning_effort".into(), Value::Str("HIGH".into()));
        normalize(&mut ctx, true);
        assert!(matches!(ctx.get("reasoning_effort"), Some(Value::Str(s)) if s == "high"));
    }

    #[test]
    fn reasoning_moves_to_thinking() {
        let m = |kv: Vec<(&str, Value)>| Value::Map(kv.into_iter().map(|(k, v)| (k.to_string(), v)).collect());
        let s = |t: &str| Value::Str(t.into());
        let mut msgs = vec![
            m(vec![("role", s("assistant")), ("content", s("c")), ("reasoning_content", s("r")), ("tool_calls", Value::List(vec![s("x")]))]),
            m(vec![("role", s("assistant")), ("content", s("c")), ("reasoning_content", s("r"))]),
            m(vec![("role", s("user")), ("content", s("u")), ("reasoning_content", s("r"))]),
        ];
        fix_messages(&mut msgs);
        let has = |i: usize, key: &str| matches!(&msgs[i], Value::Map(e) if e.iter().any(|(k, _)| k == key));
        assert!(has(0, "thinking") && !has(0, "content"), "a call message keeps its text in thinking");
        assert!(matches!(&msgs[0], Value::Map(e) if e.iter().any(|(k, v)| k == "thinking" && matches!(v, Value::Str(t) if t == "r\nc"))));
        assert!(has(1, "thinking") && has(1, "content"));
        assert!(!has(2, "thinking"));
    }
}
