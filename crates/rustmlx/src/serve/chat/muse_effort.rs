//! Muse-Glimmer 1.5 `reasoning_effort` policy. The 1.5 chat template accepts exactly
//! `low | medium | high | xhigh` (default `xhigh`, rendered as the numbers 8 / 32 / 256 / 512) and
//! raises on anything else, so it has no "off" level: requests that switch thinking off (or pass
//! `none` / `off` / `minimal`) map to `low` here, and the caller still prefills the user channel.

use crate::tokenizer::jinja::Value;
use std::collections::HashMap;

/// The 1.5 template level for an OpenAI-style effort word, `None` when it is not a known word
/// (the template then reports it).
pub(super) fn level(word: &str) -> Option<&'static str> {
    match word.to_ascii_lowercase().as_str() {
        "none" | "off" | "minimal" | "low" => Some("low"),
        "medium" => Some("medium"),
        "high" => Some("high"),
        "xhigh" | "max" => Some("xhigh"),
        _ => None,
    }
}

/// Normalise `reasoning_effort` in the template context for a Muse ATEM tokenizer (1.0 templates
/// ignore the variable): known words become template levels, and a disabled thinking mode with no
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn levels_and_disabled_default() {
        assert_eq!(level("None"), Some("low"));
        assert_eq!(level("max"), Some("xhigh"));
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
}
