//! gpt-oss Harmony tool calls: the call-message parser and the tool-call grammars.
//!
//! The model writes a call as a message addressed to `functions.NAME`, either
//! `<|channel|>commentary to=functions.NAME <|constrain|>json<|message|>{args}` (what it is
//! trained to write) or `<|start|>assistant to=functions.NAME<|channel|>commentary json<|message|>{args}`
//! (what its chat template writes for history), ended by the `<|call|>` stop token. The stream
//! decoder hands the parser `HARMONY_OPEN NAME HARMONY_SEP {args}`; one call per message, and a
//! message ends the turn, so there is no parallel form.

use super::format::HARMONY_SEP;
use super::regions::{Call, json_value_end, object_text};
use super::ToolDef;
use crate::grammar::compose::{GNode, cached_compile_composed};
use crate::grammar::{Grammar, GrammarActivation};
use crate::Result;

/// The trie bytes of `<|channel|>`, `<|message|>` and `<|constrain|>` ([`crate::grammar::vocab_trie::HARMONY_HEADER_BYTES`]).
const CHANNEL: &str = "\u{1}";
const MESSAGE: &str = "\u{2}";
const CONSTRAIN: &str = "\u{3}";

/// The call-open texts that arm the lazy grammar: the recipient written after the channel name or
/// in the role, the way the reference's trigger reads it (message-start tokens spelled out).
pub(super) const TRIGGERS: [&str; 3] = [
    "<|channel|>commentary to=functions.",
    "<|channel|>analysis to=functions.",
    "<|start|>assistant to=functions.",
];

/// Parse one call region (`NAME HARMONY_SEP {args}`): `None` while the arguments are incomplete,
/// else `(bytes consumed, call)` where the call is absent when the body is not a JSON object.
pub(super) fn region(buf: &str) -> Option<(usize, Option<Call>)> {
    let sep = buf.find(HARMONY_SEP)?;
    let name = &buf[..sep];
    let args = &buf[sep + HARMONY_SEP.len()..];
    let body = args.trim_start();
    if body.is_empty() {
        return None;
    }
    let lead = args.len() - body.len();
    if !body.starts_with('{') {
        return Some((buf.len(), None));
    }
    let end = json_value_end(body)?;
    let call = object_text(&body[..end]).filter(|_| !name.is_empty()).map(|a| (name.to_string(), a));
    Some((sep + HARMONY_SEP.len() + lead + end, call))
}

/// The text of a call region that did not parse, as content: the arguments without the markers.
pub(super) fn region_as_content(buf: &str) -> &str {
    buf.split_once(HARMONY_SEP).map_or(buf, |(_, args)| args)
}

/// Lead-in of a call message's header after the name: ` <|constrain|>json`, ` json`.
fn constraint() -> GNode {
    GNode::opt(GNode::seq(vec![GNode::Gbnf(r#"root ::= " "+"#.into()), GNode::opt(GNode::lit(CONSTRAIN)), GNode::lit("json")]))
}

/// The grammar of a call. Forced, it starts where the stream decoder opens the grammar gate: after
/// `<|channel|>` (`commentary to=functions.NAME ..`) or after the role (` to=functions.NAME<|channel|>commentary ..`); the header tokens are the trie's control bytes.
/// Lazy, it continues after the trigger text, with the function name.
pub(super) fn grammar(active: &[&ToolDef], forced: bool) -> Result<(Grammar, GrammarActivation)> {
    let call = |t: &ToolDef| {
        let args = GNode::Schema(t.parameters.clone());
        let in_channel = GNode::seq(vec![constraint(), GNode::lit(MESSAGE)]);
        let in_role = GNode::seq(vec![
            GNode::lit(CHANNEL),
            GNode::Alt(vec![GNode::lit("commentary"), GNode::lit("analysis")]),
            constraint(),
            GNode::lit(MESSAGE),
        ]);
        if forced {
            let (to, name) = (" to=functions.", &t.name);
            let by_channel = GNode::seq(vec![GNode::lit(&format!("commentary{to}{name}")), in_channel]);
            let by_role = GNode::seq(vec![GNode::lit(&format!("{to}{name}")), in_role]);
            return GNode::seq(vec![GNode::Alt(vec![by_channel, by_role]), args]);
        }
        GNode::seq(vec![GNode::lit(&t.name), GNode::Alt(vec![in_channel, in_role]), args])
    };
    let node = GNode::Alt(active.iter().map(|t| call(t)).collect());
    let act = if forced { GrammarActivation::OnAnswerStart } else { GrammarActivation::AfterAnswerTrigger(" to=functions.".into()) };
    Ok((cached_compile_composed(&node)?, act))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn region_waits_then_parses() {
        assert_eq!(region(""), None);
        assert_eq!(region(&format!("get_time{HARMONY_SEP}")), None);
        assert_eq!(region(&format!("get_time{HARMONY_SEP}{{\"tz\":")), None);
        let full = format!("get_time{HARMONY_SEP} {{ \"tz\" : \"UTC\" }}tail");
        let (n, call) = region(&full).unwrap();
        assert_eq!(call, Some(("get_time".into(), "{\"tz\":\"UTC\"}".into())));
        assert_eq!(&full[n..], "tail");
        assert_eq!(region(&format!("f{HARMONY_SEP}tz=UTC")).map(|(_, c)| c), Some(None));
        assert_eq!(region(&format!("f{HARMONY_SEP}[1]")).map(|(_, c)| c), Some(None));
    }

    #[test]
    fn grammars_compile() {
        let t = ToolDef {
            name: "get_time".into(),
            description: String::new(),
            parameters: crate::json::parse(r#"{"type":"object","properties":{"tz":{"type":"string"}},"required":["tz"]}"#).unwrap(),
            strict: false,
        };
        for (forced, ok) in [(false, "get_time \u{3}json\u{2}{\"tz\":\"UTC\"}"), (true, "commentary to=functions.get_time \u{3}json\u{2}{\"tz\":\"UTC\"}"), (true, " to=functions.get_time\u{1}commentary json\u{2}{\"tz\":\"UTC\"}")] {
            let (g, _) = grammar(&[&t], forced).unwrap();
            let st = g.start_state().unwrap().step_bytes(ok.as_bytes()).unwrap();
            assert!(st.is_some_and(|s| s.is_accepting()), "{ok}");
        }
    }

    #[test]
    fn failed_region_is_its_arguments() {
        assert_eq!(region_as_content(&format!("f{HARMONY_SEP}tz=UTC")), "tz=UTC");
    }
}
