//! gpt-oss Harmony channel framing for [`super::TokenStreamDecoder`].
//!
//! A reply is a series of messages, each `[<|start|>assistant]<|channel|>NAME[ to=RECIPIENT][
//! <|constrain|>TYPE]<|message|>BODY` ended by `<|end|>` (more messages follow), `<|return|>`
//! (the answer is done) or `<|call|>` (a tool call is done; the last two are stop tokens).
//! `analysis` bodies are reasoning, `final` and recipient-less `commentary` (preamble) bodies are
//! content, and a message addressed to `functions.NAME` is a tool call: its body reaches the tool
//! parser as `HARMONY_OPEN NAME HARMONY_SEP BODY` (private-use markers a model cannot write by
//! accident). Messages for other recipients (the built-in browser / python tools) are consumed.

use super::{ChannelState, TokenStepOut, TokenStreamDecoder};
use crate::Result;
use crate::serve::chat::ThoughtProtocol;
use crate::serve::tools::format::{HARMONY_OPEN, HARMONY_SEP};
use crate::tokenizer::Tokenizer;

const M_START: char = '\u{1}';
const M_CHANNEL: char = '\u{2}';
const M_CONSTRAIN: char = '\u{3}';

/// What a message header says: `(channel, recipient)`, from the header text with the three header
/// tokens written as `\u{1}` (start), `\u{2}` (channel), `\u{3}` (constrain). The channel is the
/// word after the channel token, the recipient the word after `to=` (in the role part or after
/// the channel name).
pub(super) fn parse_header(h: &str) -> (Option<String>, Option<String>) {
    let word = |s: &str| s.chars().take_while(|c| !c.is_whitespace() && !matches!(*c, M_START | M_CHANNEL | M_CONSTRAIN)).collect::<String>();
    let channel = h.split(M_CHANNEL).nth(1).map(|t| word(t.trim_start())).filter(|w| !w.is_empty());
    let recipient = h.find("to=").map(|p| word(&h[p + 3..])).filter(|w| !w.is_empty());
    (channel, recipient)
}

impl TokenStreamDecoder {
    /// Header text so far: header tokens decoded between the three marker tokens.
    fn harmony_header_text(&self, tok: &Tokenizer) -> String {
        let ThoughtProtocol::Harmony { start_id, channel_id, constrain_id, .. } = self.protocol else { return String::new() };
        let mut out = String::new();
        let mut run: Vec<u32> = Vec::new();
        let flush = |run: &mut Vec<u32>, out: &mut String| {
            if !run.is_empty() {
                out.push_str(&tok.decode(run, true).unwrap_or_default());
                run.clear();
            }
        };
        for &t in &self.header_toks {
            let marker = [(start_id, M_START), (channel_id, M_CHANNEL), (constrain_id, M_CONSTRAIN)].into_iter().find(|&(id, _)| id == t);
            match marker {
                Some((_, m)) => {
                    flush(&mut run, &mut out);
                    out.push(m);
                }
                None => run.push(t),
            }
        }
        flush(&mut run, &mut out);
        out
    }

    /// Let tool-call messages through to the tool parser and write the grammar from the header.
    pub fn harmony_tools(&mut self) {
        self.tool_messages = true;
        self.harmony_header_grammar = true;
    }

    fn quiet(&self) -> TokenStepOut {
        TokenStepOut { reasoning_delta: String::new(), content_delta: String::new(), stopped: false, stopped_by_token: false }
    }

    /// The message header ended with `<|message|>`: open the body state it names.
    fn harmony_open_body(&mut self, tok: &Tokenizer) -> TokenStepOut {
        let header = self.harmony_header_text(tok);
        self.header_toks.clear();
        let (channel, recipient) = parse_header(&header);
        self.state = match (recipient.as_deref(), channel.as_deref()) {
            (Some(r), _) => match r.strip_prefix("functions.").filter(|n| !n.is_empty()) {
                Some(name) if self.tool_messages => {
                    self.answer_buf.push_text(&format!("{HARMONY_OPEN}{name}{HARMONY_SEP}"));
                    self.state = ChannelState::HarmonyCall;
                    return self.answer_step();
                }
                _ => ChannelState::HarmonyIgnore,
            },
            (None, Some("analysis")) => {
                self.state = ChannelState::HarmonyAnalysis;
                // a second analysis message continues the reasoning after a blank line
                if !self.reason_buf.is_empty() && !matches!(self.protocol, ThoughtProtocol::Harmony { drop_reasoning: true, .. }) {
                    self.reason_buf.push_text("\n\n");
                    let r = self.decode_new_reason(false);
                    let (reasoning_delta, content_delta) = self.route(r, String::new());
                    return TokenStepOut { reasoning_delta, content_delta, stopped: false, stopped_by_token: false };
                }
                return self.quiet();
            }
            (None, _) => {
                self.state = ChannelState::HarmonyContent;
                // a second answer message (a preamble, then the answer) follows after a blank line
                if !self.answer_buf.is_empty() {
                    self.answer_buf.push_text("\n\n");
                    return self.answer_step();
                }
                return self.quiet();
            }
        };
        self.quiet()
    }

    /// One sampled token under the Harmony protocol.
    pub(super) fn push_harmony(&mut self, tok: &Tokenizer, stop_ids: &[u32], sampled: u32) -> Result<TokenStepOut> {
        let ThoughtProtocol::Harmony { start_id, channel_id, message_id, end_id, constrain_id, drop_reasoning } = self.protocol else {
            return Ok(self.quiet());
        };
        let framing = sampled == start_id || sampled == channel_id || sampled == constrain_id;
        match self.state {
            ChannelState::HarmonyAwait | ChannelState::HarmonyHeader => {
                if sampled == end_id {
                    return Ok(self.harmony_message_end());
                }
                if sampled == message_id && self.state == ChannelState::HarmonyHeader {
                    return Ok(self.harmony_open_body(tok));
                }
                if framing || self.state == ChannelState::HarmonyHeader && !stop_ids.contains(&sampled) {
                    self.header_toks.push(sampled);
                    self.state = ChannelState::HarmonyHeader;
                    return Ok(self.quiet());
                }
                if stop_ids.contains(&sampled) {
                    return self.finish_on_eos();
                }
                // Text with no header at all: it is the answer.
                self.state = ChannelState::HarmonyContent;
                self.harmony_body(tok, stop_ids, sampled)
            }
            ChannelState::HarmonyAnalysis if sampled == end_id => Ok(self.harmony_message_end()),
            ChannelState::HarmonyAnalysis => {
                if stop_ids.contains(&sampled) {
                    return self.finish_on_eos();
                }
                if framing || sampled == message_id || drop_reasoning {
                    return Ok(self.quiet());
                }
                self.reason_buf.push(tok, sampled)?;
                let r = self.decode_new_reason(false);
                let (reasoning_delta, content_delta) = self.route(r, String::new());
                Ok(TokenStepOut { reasoning_delta, content_delta, stopped: false, stopped_by_token: false })
            }
            ChannelState::HarmonyIgnore if sampled == end_id => Ok(self.harmony_message_end()),
            ChannelState::HarmonyIgnore => {
                if stop_ids.contains(&sampled) {
                    return self.finish_on_eos();
                }
                Ok(self.quiet())
            }
            _ if sampled == end_id => Ok(self.harmony_message_end()),
            // A new header opening inside a body (no `<|end|>` first): the body is over.
            ChannelState::HarmonyContent if sampled == start_id || sampled == channel_id => {
                let step = self.harmony_message_end();
                self.header_toks.push(sampled);
                self.state = ChannelState::HarmonyHeader;
                Ok(step)
            }
            ChannelState::HarmonyCall if framing => Ok(self.quiet()),
            _ => self.harmony_body(tok, stop_ids, sampled),
        }
    }

    /// A body token of a content or tool-call message.
    fn harmony_body(&mut self, tok: &Tokenizer, stop_ids: &[u32], sampled: u32) -> Result<TokenStepOut> {
        if stop_ids.contains(&sampled) {
            return self.finish_on_eos();
        }
        self.answer_buf.push(tok, sampled)?;
        Ok(self.answer_step())
    }

    /// `<|end|>`: the message is over and another one follows. Held-back text is released first.
    fn harmony_message_end(&mut self) -> TokenStepOut {
        self.state = ChannelState::HarmonyAwait;
        self.header_toks.clear();
        let (reasoning_delta, content_delta) = self.flush_remaining(true);
        TokenStepOut { reasoning_delta, content_delta, stopped: false, stopped_by_token: false }
    }

    /// The grammar gate (see [`TokenStreamDecoder::answer_preamble_allowlist`]) for Harmony.
    pub(super) fn harmony_allowlist(&self, tok: &Tokenizer) -> Option<(bool, Vec<u32>)> {
        let ThoughtProtocol::Harmony { start_id, channel_id, message_id, constrain_id, .. } = self.protocol else { return None };
        let id = |t: &str| tok.token_to_id(t);
        let framing = [start_id, channel_id, message_id, constrain_id];
        let words = |ws: &[&str]| -> Vec<u32> { ws.iter().filter_map(|w| id(w)).collect() };
        if !self.harmony_header_grammar {
            // A request grammar (`response_format`) covers the answer body: free through the header.
            return match self.state {
                ChannelState::HarmonyAwait | ChannelState::HarmonyHeader => {
                    Some((false, framing.into_iter().chain(words(&["assistant", "analysis", "commentary", "final", "json"])).collect()))
                }
                ChannelState::HarmonyContent => Some((false, Vec::new())),
                _ => None,
            };
        }
        // The tool grammar starts after `<|channel|>` with `commentary to=functions.`: the
        // framing tokens and an `analysis` channel (thinking first) stay free.
        match self.state {
            ChannelState::HarmonyAwait => Some((false, vec![start_id, channel_id])),
            ChannelState::HarmonyHeader => {
                let h = self.harmony_header_text(tok);
                match h.rsplit_once(M_CHANNEL) {
                    None => Some((false, [vec![channel_id], words(&["assistant"])].concat())),
                    Some((_, name)) if name.trim().is_empty() => Some((false, words(&["analysis"]))),
                    Some((_, name)) if name.trim_start().starts_with("analysis") => None,
                    Some(_) => Some((false, Vec::new())),
                }
            }
            // A call whose header the grammar did not see (an `analysis` channel) is left free.
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_forms() {
        let p = |h: &str| parse_header(h);
        assert_eq!(p("\u{2}analysis"), (Some("analysis".into()), None));
        assert_eq!(p("\u{2}final"), (Some("final".into()), None));
        assert_eq!(p("\u{2}commentary to=functions.get_time \u{3}json"), (Some("commentary".into()), Some("functions.get_time".into())));
        assert_eq!(p("\u{1}assistant to=functions.f\u{2}commentary json"), (Some("commentary".into()), Some("functions.f".into())));
        assert_eq!(p("\u{1}assistant"), (None, None));
        assert_eq!(p("\u{2}commentary to=python \u{3}code"), (Some("commentary".into()), Some("python".into())));
    }
}
