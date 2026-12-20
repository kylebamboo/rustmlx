//! Incremental token-level thought-channel decoding, `<think>...</think>` splitting, and
//! stop-string holdback for `rustmlx serve`.

use super::chat::ThoughtProtocol;
use crate::Result;
use crate::tokenizer::Tokenizer;

mod harmony;
mod text;
pub use text::{StopMatcher, ThinkSplitter};

/// All standard end-of-turn / EOS stop token IDs present in `tok`.
pub fn default_stop_token_ids(tok: &Tokenizer) -> Vec<u32> {
    let mut stops: Vec<u32> = [
        "<|im_end|>",
        "<|endoftext|>",
        "<|eot_id|>",
        "<|eot|>",
        "<|eom_id|>",
        "<|eom|>",
        "<|end_of_text|>",
        "<｜end▁of▁sentence｜>",
        "<|content_model_end_sampling|>",
        "<|end_message|>",
        "<turn|>",
        "<eos>",
        "<|tool_response>",
        "<|observation|>",
    ]
    .iter()
    .filter_map(|s| tok.token_to_id(s))
    .collect();
    // gpt-oss Harmony: `<|return|>` ends an answer, `<|call|>` a tool call (`<|end|>` only a message)
    if tok.token_to_id("<|constrain|>").is_some() {
        stops.extend(["<|return|>", "<|call|>"].iter().filter_map(|s| tok.token_to_id(s)));
    }
    // SentencePiece `"llama"` models (Llama 2, Mistral, Mixtral) use `"</s>"` as their sole EOS
    // control token, whereas Gemma 4 demotes `"</s>"` to a normal token (`!is_special_token`).
    if let Some(id) = tok.token_to_id("</s>").filter(|&id| tok.is_special_token(id))
        && !stops.contains(&id)
    {
        stops.push(id);
    }
    stops
}

/// Mistral thought tags (special tokens).
pub const BRACKET_OPEN: &str = "[THINK]";
pub const BRACKET_CLOSE: &str = "[/THINK]";

/// Special tokens kept verbatim in decoded answer text: think tags and in-band tool-call tokens.
fn in_band_special_tags() -> impl Iterator<Item = &'static str> {
    ["<think>", "</think>", BRACKET_OPEN, BRACKET_CLOSE].into_iter().chain(crate::grammar::vocab_trie::IN_BAND_TOOL_TOKENS.iter().copied())
}

fn decode_answer_tokens(tok: &Tokenizer, ids: &[u32]) -> Result<String> {
    let mut special_map: Vec<(u32, &'static str)> = Vec::new();
    for tag in in_band_special_tags() {
        if let Some(id) = tok.token_to_id(tag) {
            special_map.push((id, tag));
        }
    }
    if special_map.is_empty()
        || !ids
            .iter()
            .any(|id| special_map.iter().any(|(sid, _)| sid == id))
    {
        return tok.decode(ids, true);
    }
    let mut out = String::new();
    let mut run_start = 0usize;
    for (i, &id) in ids.iter().enumerate() {
        if let Some(&(_, tag)) = special_map.iter().find(|&&(sid, _)| sid == id) {
            if run_start < i {
                out.push_str(&tok.decode(&ids[run_start..i], true)?);
            }
            out.push_str(tag);
            run_start = i + 1;
        }
    }
    if run_start < ids.len() {
        out.push_str(&tok.decode(&ids[run_start..], true)?);
    }
    Ok(out)
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum ChannelState {
    XmlOnly,
    MuseHeader,
    MuseSelf,
    MuseAwaitUserMsg,
    MuseUser,
    GemmaStart,
    GemmaThought,
    GemmaAnswer,
    InklingAwaitBlock,
    InklingThought,
    InklingAnswer,
    HarmonyAwait,
    HarmonyHeader,
    HarmonyAnalysis,
    HarmonyContent,
    HarmonyCall,
    HarmonyIgnore,
}

/// Outcome of feeding one sampled token into [`TokenStreamDecoder`].
pub struct TokenStepOut {
    pub reasoning_delta: String,
    pub content_delta: String,
    /// `true` when an end-of-turn stop token or user stop string terminated generation.
    pub stopped: bool,
    /// `true` when `stopped` came from an EOS/turn token (so `sampled` should NOT be counted in
    /// completion tokens or fed back into `model.forward`).
    pub stopped_by_token: bool,
}

struct IncrementalTokenText {
    in_band_tags: bool,
    count: usize,
    wp_ids: Vec<u32>,
    tail_bytes: Vec<u8>,
    lstrip: Option<bool>,
    special_map: Option<Vec<(u32, &'static str)>>,
    text: String,
}

impl IncrementalTokenText {
    fn new(in_band_tags: bool) -> Self {
        Self {
            in_band_tags,
            count: 0,
            wp_ids: Vec::new(),
            tail_bytes: Vec::with_capacity(8),
            lstrip: None,
            special_map: None,
            text: String::new(),
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// The text without trailing U+FFFD. Deliberate, also at finish: a trailing U+FFFD comes from
    /// bytes cut off by the token limit (or invalid ones) and carries no text, so streamed and
    /// non-streamed output (both built from this) drop it, while `Tokenizer::decode` keeps it.
    #[inline]
    fn clean(&self) -> &str {
        self.text.trim_end_matches('\u{fffd}')
    }

    fn push(&mut self, tok: &Tokenizer, id: u32) -> Result<()> {
        self.count += 1;
        if tok.is_wordpiece() {
            self.wp_ids.push(id);
            self.text = if self.in_band_tags {
                decode_answer_tokens(tok, &self.wp_ids)?
            } else {
                tok.decode(&self.wp_ids, true)?
            };
            return Ok(());
        }
        if self.in_band_tags {
            let map = self.special_map.get_or_insert_with(|| {
                in_band_special_tags()
                    .filter_map(|tag| tok.token_to_id(tag).map(|tid| (tid, tag)))
                    .collect()
            });
            if let Some(&(_, tag)) = map.iter().find(|&&(sid, _)| sid == id) {
                if !self.tail_bytes.is_empty() {
                    self.text.push_str(&String::from_utf8_lossy(&self.tail_bytes));
                    self.tail_bytes.clear();
                }
                self.text.push_str(tag);
                self.lstrip = Some(tok.lstrip_leading_space());
                return Ok(());
            }
        }
        let lstrip = self.lstrip.get_or_insert_with(|| tok.lstrip_leading_space());
        let prev_tail = self.tail_bytes.len();
        tok.append_token_bytes(id, true, lstrip, &mut self.tail_bytes)?;
        if self.tail_bytes.len() > prev_tail {
            self.drain_valid_utf8();
        }
        Ok(())
    }

    /// Append `s` as if it had been decoded from tokens (a synthetic marker for the tool parser).
    fn push_text(&mut self, s: &str) {
        self.count += 1;
        if !self.tail_bytes.is_empty() {
            self.text.push_str(&String::from_utf8_lossy(&self.tail_bytes));
            self.tail_bytes.clear();
        }
        self.text.push_str(s);
    }

    fn drain_valid_utf8(&mut self) {
        let mut pos = 0usize;
        while pos < self.tail_bytes.len() {
            match std::str::from_utf8(&self.tail_bytes[pos..]) {
                Ok(valid) => {
                    self.text.push_str(valid);
                    self.tail_bytes.clear();
                    return;
                }
                Err(err) => {
                    let v = err.valid_up_to();
                    if v > 0 {
                        if let Ok(valid) = std::str::from_utf8(&self.tail_bytes[pos..pos + v]) {
                            self.text.push_str(valid);
                        }
                        pos += v;
                    }
                    match err.error_len() {
                        Some(bad_len) => {
                            self.text.push('\u{fffd}');
                            pos += bad_len;
                        }
                        None => break,
                    }
                }
            }
        }
        if pos > 0 {
            self.tail_bytes.drain(..pos);
        }
    }
}

/// Token-by-token incremental stream decoder handling all 5 [`ThoughtProtocol`]s, UTF-8 boundary
/// buffering, [`ThinkSplitter`], and [`StopMatcher`].
pub struct TokenStreamDecoder {
    protocol: ThoughtProtocol,
    state: ChannelState,
    split_reasoning: bool,
    header_toks: Vec<u32>,
    reason_buf: IncrementalTokenText,
    reason_emitted: usize,
    gemma_stripped_header: bool,
    inkling_saw_model: bool,
    inkling_saw_content: bool,
    /// A Muse / Inkling message that carried a tool call ends with `<|eom|>` / `<|end_message|>`
    /// without ending generation, so further calls can follow.
    tool_messages: bool,
    /// A special token that ends a channel thought and opens the answer (a call marker).
    thought_end_tag: Option<&'static str>,
    /// The current Muse / Inkling message is a tool call.
    in_tool_message: bool,
    /// The current Muse message is a `to=commentary` aside: user-visible text that ends with
    /// `<|eom|>` and is always followed by another message.
    in_commentary: bool,
    /// A message that may be followed by a call has ended in this turn (a tool call, or text
    /// with tool messages on): only a new assistant / model message may follow.
    after_tool_message: bool,
    /// A new Inkling model block began since [`Self::take_block_boundary`] was last called.
    block_boundary: bool,
    /// A tool-call message ended since [`Self::take_tool_message_end`] was last called.
    tool_message_end: bool,
    /// gpt-oss: the tool grammar starts in the message header (after `<|channel|>`), not at the
    /// message body, which decides what the grammar gate allows while a header is written.
    harmony_header_grammar: bool,
    answer_buf: IncrementalTokenText,
    stop_matcher: StopMatcher,
    xml_splitter: ThinkSplitter,
}

impl TokenStreamDecoder {
    pub fn new(protocol: ThoughtProtocol, split_reasoning: bool, stop_strings: Vec<String>) -> Self {
        let (state, prefilled_open) = match protocol {
            ThoughtProtocol::XmlThink { prefilled_open } | ThoughtProtocol::BracketThink { prefilled_open } => {
                (ChannelState::XmlOnly, prefilled_open)
            }
            ThoughtProtocol::MuseAtem { .. } => (ChannelState::MuseHeader, false),
            ThoughtProtocol::GemmaChannel { .. } => (ChannelState::GemmaStart, false),
            ThoughtProtocol::Inkling2 { .. } => (ChannelState::InklingAwaitBlock, false),
            ThoughtProtocol::Harmony { .. } => (ChannelState::HarmonyAwait, false),
        };
        TokenStreamDecoder {
            protocol,
            state,
            split_reasoning,
            header_toks: Vec::new(),
            reason_buf: IncrementalTokenText::new(false),
            reason_emitted: 0,
            gemma_stripped_header: false,
            inkling_saw_model: false,
            inkling_saw_content: false,
            tool_messages: false,
            thought_end_tag: None,
            in_tool_message: false,
            in_commentary: false,
            after_tool_message: false,
            block_boundary: false,
            tool_message_end: false,
            harmony_header_grammar: false,
            answer_buf: IncrementalTokenText::new(true),
            stop_matcher: StopMatcher::new(stop_strings),
            xml_splitter: {
                let splitter = ThinkSplitter::new(
                    split_reasoning && matches!(protocol, ThoughtProtocol::XmlThink { .. } | ThoughtProtocol::BracketThink { .. }),
                    prefilled_open,
                );
                if matches!(protocol, ThoughtProtocol::BracketThink { .. }) {
                    splitter.with_tags(BRACKET_OPEN, BRACKET_CLOSE)
                } else {
                    splitter
                }
            },
        }
    }

    /// Whether a Muse message header (`assistant to=fn`) addresses a tool.
    /// The recipient of a Muse message header (`assistant to=fn`), `""` when it names none.
    fn recipient(header: &str) -> &str {
        header.split("to=").nth(1).and_then(|r| r.split_whitespace().next()).unwrap_or("")
    }

    fn is_tool_recipient(header: &str) -> bool {
        !matches!(Self::recipient(header), "" | "self" | "user" | "commentary")
    }

    /// After a tool-call message, a message that is not the assistant's (a fabricated user or
    /// tool turn) ends generation.
    fn foreign_after_tool(&self, header: &str) -> bool {
        let role = header.trim_start();
        let role = role.strip_prefix("<|start|>").unwrap_or(role).trim_start();
        self.after_tool_message && !role.starts_with("assistant")
    }

    /// Whether a new Inkling model block began since the last call: text after it starts a new
    /// block for the tool parser (a function name may lead it).
    pub fn take_block_boundary(&mut self) -> bool {
        std::mem::take(&mut self.block_boundary)
    }

    /// A message ended and another may follow: release the text a stop-string or think-tag
    /// holdback kept, so it is not delayed past the message (stop strings do not span messages).
    fn end_message_flush(&mut self) -> TokenStepOut {
        let (reasoning_delta, content_delta) = self.flush_remaining(true);
        TokenStepOut { reasoning_delta, content_delta, stopped: false, stopped_by_token: false }
    }

    /// Whether a Muse / Inkling tool-call message ended since the last call: its grammar
    /// starts over for the next message ([`crate::grammar::GrammarSession::restart_after_message`]).
    pub fn take_tool_message_end(&mut self) -> bool {
        std::mem::take(&mut self.tool_message_end)
    }

    /// Let Muse / Inkling tool-call messages end without ending generation.
    pub fn continue_after_tool_message(&mut self) {
        self.tool_messages = true;
    }

    /// End a `<think>` thought early at `tag` (kept in the answer), for formats whose calls may
    /// open before `</think>`.
    pub fn end_think_at(&mut self, tag: &'static str) {
        self.xml_splitter.set_early_close(tag);
        self.thought_end_tag = Some(tag);
    }

    fn route(&self, r: String, c: String) -> (String, String) {
        if self.split_reasoning {
            (r, c)
        } else if !r.is_empty() && !c.is_empty() {
            (String::new(), format!("{r}{c}"))
        } else if !r.is_empty() {
            (String::new(), r)
        } else {
            (String::new(), c)
        }
    }

    fn decode_new_reason(&mut self, strip_gemma_prefix: bool) -> String {
        let clean = self.reason_buf.clean();
        let body = if strip_gemma_prefix {
            if !self.gemma_stripped_header {
                if let Some(after) = clean.strip_prefix("thought\n").or_else(|| clean.strip_prefix("thought")) {
                    if clean.starts_with("thought\n") || !after.is_empty() {
                        self.gemma_stripped_header = true;
                        self.reason_emitted = clean.len() - after.len();
                    } else {
                        return String::new();
                    }
                } else if "thought\n".starts_with(clean) {
                    return String::new();
                } else {
                    self.gemma_stripped_header = true;
                }
            }
            clean
        } else {
            clean
        };
        if body.len() <= self.reason_emitted {
            return String::new();
        }
        let delta = body.get(self.reason_emitted..).unwrap_or("").to_string();
        self.reason_emitted = body.len();
        delta
    }

    /// Process one newly sampled token ID.
    pub fn push_token(&mut self, tok: &Tokenizer, stop_ids: &[u32], sampled: u32) -> Result<TokenStepOut> {
        let empty = || TokenStepOut { reasoning_delta: String::new(), content_delta: String::new(), stopped: false, stopped_by_token: false };
        if matches!(self.protocol, ThoughtProtocol::Harmony { .. }) {
            return self.push_harmony(tok, stop_ids, sampled);
        }
        if self.tool_messages && self.state == ChannelState::InklingAnswer
            && tok.token_to_id(crate::serve::tools::format::INKLING_INVOKE) == Some(sampled)
        {
            self.in_tool_message = true;
        }
        match (self.protocol, self.state) {
            (ThoughtProtocol::MuseAtem { eom_id, .. }, ChannelState::MuseUser)
                if self.in_tool_message && eom_id == Some(sampled) =>
            {
                self.in_tool_message = false;
                self.after_tool_message = true;
                self.tool_message_end = true;
                self.state = ChannelState::MuseHeader;
                return Ok(self.end_message_flush());
            }
            (ThoughtProtocol::Inkling2 { end_msg_id, .. }, ChannelState::InklingAnswer)
                if self.in_tool_message && sampled == end_msg_id =>
            {
                self.in_tool_message = false;
                self.after_tool_message = true;
                self.tool_message_end = true;
                self.inkling_saw_model = false;
                self.inkling_saw_content = false;
                self.state = ChannelState::InklingAwaitBlock;
                return Ok(self.end_message_flush());
            }
            // A message to the user that ends with `<|eom|>` may be followed by a tool call.
            (ThoughtProtocol::MuseAtem { eom_id, .. }, ChannelState::MuseUser)
                if (self.tool_messages || self.in_commentary) && eom_id == Some(sampled) =>
            {
                self.in_commentary = false;
                self.after_tool_message = true;
                self.tool_message_end = true;
                self.state = ChannelState::MuseHeader;
                return Ok(self.end_message_flush());
            }
            // So may a text block that ends with `<|end_message|>`.
            (ThoughtProtocol::Inkling2 { end_msg_id, .. }, ChannelState::InklingAnswer)
                if self.tool_messages && sampled == end_msg_id =>
            {
                self.after_tool_message = true;
                self.tool_message_end = true;
                self.inkling_saw_model = false;
                self.inkling_saw_content = false;
                self.state = ChannelState::InklingAwaitBlock;
                return Ok(self.end_message_flush());
            }
            (ThoughtProtocol::MuseAtem { msg_id, .. }, ChannelState::MuseHeader) => {
                if sampled == msg_id {
                    let hdr = tok.decode(&self.header_toks, true).unwrap_or_default();
                    self.header_toks.clear();
                    if self.foreign_after_tool(&hdr) {
                        return self.finish_on_eos();
                    }
                    self.in_tool_message = self.tool_messages && Self::is_tool_recipient(&hdr);
                    self.in_commentary = Self::recipient(&hdr) == "commentary";
                    self.state = if Self::recipient(&hdr) == "self" { ChannelState::MuseSelf } else { ChannelState::MuseUser };
                    return Ok(TokenStepOut { reasoning_delta: String::new(), content_delta: String::new(), stopped: false, stopped_by_token: false });
                }
                if stop_ids.contains(&sampled) {
                    return self.finish_on_eos();
                }
                self.header_toks.push(sampled);
                return Ok(TokenStepOut { reasoning_delta: String::new(), content_delta: String::new(), stopped: false, stopped_by_token: false });
            }
            (ThoughtProtocol::MuseAtem { eot_id, eom_id, .. }, ChannelState::MuseSelf) => {
                if sampled == eot_id || eom_id == Some(sampled) {
                    self.state = ChannelState::MuseAwaitUserMsg;
                    return Ok(TokenStepOut { reasoning_delta: String::new(), content_delta: String::new(), stopped: false, stopped_by_token: false });
                }
                if stop_ids.contains(&sampled) {
                    return self.finish_on_eos();
                }
                self.reason_buf.push(tok, sampled)?;
                let r = self.decode_new_reason(false);
                let (rd, cd) = self.route(r, String::new());
                return Ok(TokenStepOut { reasoning_delta: rd, content_delta: cd, stopped: false, stopped_by_token: false });
            }
            (ThoughtProtocol::MuseAtem { msg_id, eot_id, eom_id }, ChannelState::MuseAwaitUserMsg) => {
                if sampled == msg_id {
                    self.state = ChannelState::MuseUser;
                    let hdr = tok.decode(&self.header_toks, true).unwrap_or_default();
                    self.header_toks.clear();
                    if self.foreign_after_tool(&hdr) {
                        return self.finish_on_eos();
                    }
                    self.in_tool_message = self.tool_messages && Self::is_tool_recipient(&hdr);
                    self.in_commentary = Self::recipient(&hdr) == "commentary";
                } else if sampled != eot_id && eom_id != Some(sampled) && stop_ids.contains(&sampled) {
                    return self.finish_on_eos();
                } else {
                    self.header_toks.push(sampled);
                }
                return Ok(empty());
            }
            (ThoughtProtocol::GemmaChannel { open_id, .. }, ChannelState::GemmaStart) => {
                if sampled == open_id {
                    self.state = ChannelState::GemmaThought;
                    return Ok(TokenStepOut { reasoning_delta: String::new(), content_delta: String::new(), stopped: false, stopped_by_token: false });
                }
                self.state = ChannelState::GemmaAnswer;
            }
            (ThoughtProtocol::GemmaChannel { close_id, .. }, ChannelState::GemmaThought) => {
                if sampled == close_id {
                    self.state = ChannelState::GemmaAnswer;
                    return Ok(TokenStepOut { reasoning_delta: String::new(), content_delta: String::new(), stopped: false, stopped_by_token: false });
                }
                if self.thought_end_tag.is_some_and(|t| tok.added_token_id(t) == Some(sampled)) {
                    // A call opens inside the thought: it ends there and the call is answer text.
                    self.state = ChannelState::GemmaAnswer;
                } else {
                    if stop_ids.contains(&sampled) {
                        return self.finish_on_eos();
                    }
                    self.reason_buf.push(tok, sampled)?;
                    let r = self.decode_new_reason(true);
                    let (rd, cd) = self.route(r, String::new());
                    return Ok(TokenStepOut { reasoning_delta: rd, content_delta: cd, stopped: false, stopped_by_token: false });
                }
            }
            (
                ThoughtProtocol::Inkling2 { thought_id, model_id, content_id, end_msg_id, end_sample_id },
                ChannelState::InklingAwaitBlock,
            ) => {
                // After a tool block only a new model block may follow.
                if self.after_tool_message && !self.inkling_saw_model && sampled != model_id && sampled != thought_id {
                    return self.finish_on_eos();
                }
                if sampled == thought_id {
                    self.inkling_saw_model = false;
                    self.state = ChannelState::InklingThought;
                    return Ok(TokenStepOut { reasoning_delta: String::new(), content_delta: String::new(), stopped: false, stopped_by_token: false });
                }
                if sampled == model_id && !self.inkling_saw_model {
                    self.inkling_saw_model = true;
                    self.block_boundary = true;
                    return Ok(TokenStepOut { reasoning_delta: String::new(), content_delta: String::new(), stopped: false, stopped_by_token: false });
                }
                if content_id == Some(sampled) {
                    self.inkling_saw_model = false;
                    self.inkling_saw_content = true;
                    self.state = ChannelState::InklingAnswer;
                    return Ok(TokenStepOut { reasoning_delta: String::new(), content_delta: String::new(), stopped: false, stopped_by_token: false });
                }
                if end_sample_id == Some(sampled) || sampled == end_msg_id || stop_ids.contains(&sampled) {
                    return self.finish_on_eos();
                }
                self.inkling_saw_model = false;
                self.state = ChannelState::InklingAnswer;
            }
            (
                ThoughtProtocol::Inkling2 { content_id, end_msg_id, end_sample_id, .. },
                ChannelState::InklingThought,
            ) => {
                if content_id == Some(sampled) && self.reason_buf.is_empty() {
                    return Ok(TokenStepOut { reasoning_delta: String::new(), content_delta: String::new(), stopped: false, stopped_by_token: false });
                }
                if sampled == end_msg_id {
                    self.state = ChannelState::InklingAwaitBlock;
                    return Ok(TokenStepOut { reasoning_delta: String::new(), content_delta: String::new(), stopped: false, stopped_by_token: false });
                }
                if end_sample_id == Some(sampled) || stop_ids.contains(&sampled) {
                    return self.finish_on_eos();
                }
                self.reason_buf.push(tok, sampled)?;
                let r = self.decode_new_reason(false);
                let (rd, cd) = self.route(r, String::new());
                return Ok(TokenStepOut { reasoning_delta: rd, content_delta: cd, stopped: false, stopped_by_token: false });
            }
            (
                ThoughtProtocol::Inkling2 { content_id, .. },
                ChannelState::InklingAnswer,
            ) if !self.inkling_saw_content && content_id == Some(sampled) && self.answer_buf.is_empty() => {
                self.inkling_saw_content = true;
                return Ok(TokenStepOut { reasoning_delta: String::new(), content_delta: String::new(), stopped: false, stopped_by_token: false });
            }
            _ => {}
        }

        if stop_ids.contains(&sampled) {
            return self.finish_on_eos();
        }
        self.answer_buf.push(tok, sampled)?;
        if let Some(t) = self.thought_end_tag
            && tok.added_token_id(t).is_none_or(|id| id == sampled)
        {
            self.xml_splitter.allow_early_close();
        }
        Ok(self.answer_step())
    }

    /// Release what the answer buffer now holds through the stop matcher and think splitter.
    fn answer_step(&mut self) -> TokenStepOut {
        let clean = self.answer_buf.clean();
        let (delta, hit_stop_str) = self.stop_matcher.step(clean);
        let (mut r, mut c) = self.xml_splitter.push(&delta);
        if hit_stop_str {
            let (rf, cf) = self.xml_splitter.finish();
            r.push_str(&rf);
            c.push_str(&cf);
        }
        let (rd, cd) = self.route(r, c);
        TokenStepOut { reasoning_delta: rd, content_delta: cd, stopped: hit_stop_str, stopped_by_token: false }
    }

    fn finish_on_eos(&mut self) -> Result<TokenStepOut> {
        let (rd, cd) = self.flush_remaining(true);
        Ok(TokenStepOut {
            reasoning_delta: rd,
            content_delta: cd,
            stopped: true,
            stopped_by_token: true,
        })
    }

    /// Flush any buffered stop-string holdback and `<think>` tail when `max_new` is reached.
    pub fn finish_on_length(&mut self, _tok: &Tokenizer) -> Result<(String, String)> {
        Ok(self.flush_remaining(true))
    }

    /// Whether the decoder has exited any model thought channel and is currently emitting answer tokens
    /// (`docs/FP_CONTRACT_GRAMMAR_MASK.md` §3).
    pub fn is_in_answer_channel(&self) -> bool {
        match self.state {
            ChannelState::XmlOnly => {
                self.xml_splitter.is_in_content() || self.xml_splitter.has_buffered_detect_bytes()
            }
            ChannelState::MuseUser
            | ChannelState::GemmaAnswer
            | ChannelState::InklingAnswer
            | ChannelState::HarmonyContent
            | ChannelState::HarmonyCall => true,
            _ => false,
        }
    }

    /// Query the thought/answer boundary before sampling the next token:
    /// - `None`: inside an active thought/header channel (`OnAnswerStart` stays dormant).
    /// - `Some((allow_strip_newlines, preamble_ids))`: at or inside the answer channel, where any
    ///   `preamble_ids` (such as optional `<think>`, `<|thought|>`, `<|model|>`, `<|content|>`) or
    ///   post-`</think>` stripped `'\n'` tokens are allowed alongside grammar-valid answer tokens.
    pub fn answer_preamble_allowlist(&self, tok: &Tokenizer) -> Option<(bool, Vec<u32>)> {
        if matches!(self.protocol, ThoughtProtocol::Harmony { .. }) {
            return self.harmony_allowlist(tok);
        }
        match (self.protocol, self.state) {
            (ThoughtProtocol::XmlThink { .. } | ThoughtProtocol::BracketThink { .. }, ChannelState::XmlOnly) => {
                if self.xml_splitter.is_in_content() || self.xml_splitter.has_buffered_detect_bytes() {
                    Some((false, Vec::new()))
                } else if self.xml_splitter.is_awaiting_open() {
                    let open = if matches!(self.protocol, ThoughtProtocol::BracketThink { .. }) { BRACKET_OPEN } else { "<think>" };
                    let ids = tok.token_to_id(open).into_iter().collect();
                    Some((false, ids))
                } else if self.xml_splitter.is_stripping_post_close_newline() {
                    Some((true, Vec::new()))
                } else {
                    None
                }
            }
            (ThoughtProtocol::MuseAtem { .. }, ChannelState::MuseUser) => Some((false, Vec::new())),
            (ThoughtProtocol::MuseAtem { .. }, _) => None,
            (ThoughtProtocol::GemmaChannel { open_id, .. }, ChannelState::GemmaStart) => {
                let ids = if self.split_reasoning { vec![open_id] } else { Vec::new() };
                Some((false, ids))
            }
            (ThoughtProtocol::GemmaChannel { .. }, ChannelState::GemmaAnswer) => Some((false, Vec::new())),
            (ThoughtProtocol::GemmaChannel { .. }, ChannelState::GemmaThought) => None,
            (
                ThoughtProtocol::Inkling2 { thought_id, model_id, content_id, .. },
                ChannelState::InklingAwaitBlock,
            ) => {
                let mut ids = vec![model_id];
                if self.split_reasoning {
                    ids.push(thought_id);
                }
                if let Some(cid) = content_id {
                    ids.push(cid);
                }
                Some((false, ids))
            }
            (ThoughtProtocol::Inkling2 { content_id, .. }, ChannelState::InklingAnswer) => {
                let ids = if !self.inkling_saw_content && self.answer_buf.is_empty() {
                    content_id.into_iter().collect()
                } else {
                    Vec::new()
                };
                Some((false, ids))
            }
            (ThoughtProtocol::Inkling2 { .. }, ChannelState::InklingThought) => None,
            _ => None,
        }
    }

    fn flush_remaining(&mut self, flush_held_stop: bool) -> (String, String) {
        let mut r = String::new();
        let mut c = String::new();
        if flush_held_stop && !self.answer_buf.is_empty() {
            let clean = self.answer_buf.clean();
            let tail = self.stop_matcher.finish(clean);
            if !tail.is_empty() {
                let (rt, ct) = self.xml_splitter.push(&tail);
                r.push_str(&rt);
                c.push_str(&ct);
            }
        }
        let (rf, cf) = self.xml_splitter.finish();
        r.push_str(&rf);
        c.push_str(&cf);
        self.route(r, c)
    }
}
