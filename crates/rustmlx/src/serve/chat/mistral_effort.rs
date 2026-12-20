//! Mistral Small 4 `reasoning_effort` policy. Its chat template (`[MODEL_SETTINGS]{"reasoning_effort":
//! ...}`) accepts exactly `none` or `high` (default `none`) and raises on anything else, so a client
//! using the wider OpenAI vocabulary would get a template error: `none` / `off` / `minimal` / `low`
//! select `none`, `medium` / `high` / `xhigh` / `max` select `high`. Words that are not known are
//! left to the template, which reports them.

use crate::tokenizer::jinja::Value;
use std::collections::HashMap;

/// Whether a chat template source is the Small 4 one.
pub(super) fn is_small4_template(src: &str) -> bool {
    src.contains("[MODEL_SETTINGS]") && src.contains("reasoning_effort")
}

/// The template level for an effort word, `None` when it is not a known word.
pub(super) fn level(word: &str) -> Option<&'static str> {
    match word.to_ascii_lowercase().as_str() {
        "none" | "off" | "minimal" | "low" => Some("none"),
        "medium" | "high" | "xhigh" | "max" => Some("high"),
        _ => None,
    }
}

/// Map `reasoning_effort` in the template context onto the template's two levels.
pub(super) fn normalize(ctx: &mut HashMap<String, Value>) {
    if let Some(Value::Str(s)) = ctx.get("reasoning_effort")
        && let Some(l) = level(s)
    {
        ctx.insert("reasoning_effort".into(), Value::Str(l.into()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn words_map_onto_none_and_high() {
        for (w, l) in [("None", "none"), ("off", "none"), ("minimal", "none"), ("LOW", "none"), ("medium", "high"), ("high", "high"), ("xhigh", "high"), ("max", "high")] {
            assert_eq!(level(w), Some(l), "{w}");
        }
        assert_eq!(level("bogus"), None);
        let mut ctx = HashMap::new();
        ctx.insert("reasoning_effort".into(), Value::Str("medium".into()));
        normalize(&mut ctx);
        assert!(matches!(ctx.get("reasoning_effort"), Some(Value::Str(s)) if s == "high"));
        ctx.insert("reasoning_effort".into(), Value::Str("bogus".into()));
        normalize(&mut ctx);
        assert!(matches!(ctx.get("reasoning_effort"), Some(Value::Str(s)) if s == "bogus"));
    }
}
