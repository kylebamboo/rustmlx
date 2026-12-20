//! Nemotron-3 (Nemotron-H) reasoning controls. The chat template reads booleans, not an effort
//! word: `enable_thinking` (default true; false renders `<think></think>` so the model answers at
//! once), `low_effort` (the Super template appends `{reasoning effort: low}` to the last user
//! turn), `medium_effort` (shorter reasoning, on templates that read it) and
//! `truncate_history_thinking` (default true). Clients speak the OpenAI vocabulary, so
//! `reasoning_effort` is mapped onto those flags: `none` / `off` switch thinking off, `minimal` /
//! `low` set `low_effort`, `medium` sets `medium_effort`, `high` / `xhigh` / `max` keep the
//! defaults. A flag the request set itself (`chat_template_kwargs`, `enable_thinking`) wins. Words
//! that are not known are left alone. A template that does not read a flag ignores it.

use crate::tokenizer::jinja::Value;
use std::collections::HashMap;

/// Whether a chat template source is a Nemotron-H one (it reads both reasoning flags).
pub(super) fn is_nemotron_template(src: &str) -> bool {
    src.contains("truncate_history_thinking") && src.contains("enable_thinking") && src.contains("<tool_call>")
}

/// The effort flag an effort word sets, if any (`none` / `off` are the thinking switch, not an effort).
fn effort_flag(word: &str) -> Option<&'static str> {
    match word.to_ascii_lowercase().as_str() {
        "minimal" | "low" => Some("low_effort"),
        "medium" => Some("medium_effort"),
        _ => None,
    }
}

/// Map `reasoning_effort` (and a request that switched thinking off) onto the template's flags. The
/// off switch and the effort flag are independent: a request can carry both (Anthropic
/// `thinking: disabled` with `reasoning_effort: low`).
pub(super) fn normalize(ctx: &mut HashMap<String, Value>, disable_thinking: bool) {
    let word = match ctx.get("reasoning_effort") {
        Some(Value::Str(s)) => s.to_ascii_lowercase(),
        _ => String::new(),
    };
    let off = disable_thinking || word == "none" || word == "off";
    let mut set = |k: &str, v: bool| {
        if !ctx.contains_key(k) {
            ctx.insert(k.into(), Value::Bool(v));
        }
    };
    if off {
        set("enable_thinking", false);
    }
    if let Some(f) = effort_flag(&word) {
        set(f, true);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(effort: Option<&str>, kw: &[(&str, bool)], disable: bool) -> HashMap<String, Value> {
        let mut ctx = HashMap::new();
        if let Some(e) = effort {
            ctx.insert("reasoning_effort".to_string(), Value::Str(e.into()));
        }
        for (k, v) in kw {
            ctx.insert((*k).into(), Value::Bool(*v));
        }
        normalize(&mut ctx, disable);
        ctx
    }

    fn b(ctx: &HashMap<String, Value>, k: &str) -> Option<bool> {
        match ctx.get(k) {
            Some(Value::Bool(v)) => Some(*v),
            _ => None,
        }
    }

    #[test]
    fn words_map_onto_flags() {
        assert_eq!(b(&run(Some("none"), &[], false), "enable_thinking"), Some(false));
        assert_eq!(b(&run(Some("OFF"), &[], false), "enable_thinking"), Some(false));
        assert_eq!(b(&run(Some("low"), &[], false), "low_effort"), Some(true));
        assert_eq!(b(&run(Some("minimal"), &[], false), "low_effort"), Some(true));
        assert_eq!(b(&run(Some("medium"), &[], false), "medium_effort"), Some(true));
        for w in ["high", "xhigh", "max", "bogus"] {
            let c = run(Some(w), &[], false);
            assert!(["enable_thinking", "low_effort", "medium_effort"].iter().all(|k| !c.contains_key(*k)), "{w}");
        }
        assert_eq!(b(&run(None, &[], true), "enable_thinking"), Some(false));
        assert!(run(None, &[], false).is_empty());
    }

    #[test]
    fn request_flags_win() {
        assert_eq!(b(&run(Some("none"), &[("enable_thinking", true)], false), "enable_thinking"), Some(true));
        assert_eq!(b(&run(Some("low"), &[("low_effort", false)], false), "low_effort"), Some(false));
        assert_eq!(b(&run(None, &[("enable_thinking", true)], true), "enable_thinking"), Some(true));
    }

    #[test]
    fn off_switch_and_effort_are_independent() {
        for w in ["low", "medium"] {
            let c = run(Some(w), &[], true);
            assert_eq!(b(&c, "enable_thinking"), Some(false), "{w}");
            assert_eq!(b(&c, if w == "low" { "low_effort" } else { "medium_effort" }), Some(true), "{w}");
        }
        let c = run(Some("low"), &[("enable_thinking", true)], true);
        assert_eq!((b(&c, "enable_thinking"), b(&c, "low_effort")), (Some(true), Some(true)));
    }

    #[test]
    fn detects_the_template() {
        assert!(is_nemotron_template("{{ enable_thinking }}{{ truncate_history_thinking }}<tool_call>"));
        assert!(!is_nemotron_template("{{ enable_thinking }}<tool_call>"));
    }
}
