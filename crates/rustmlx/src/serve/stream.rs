//! Incremental token-level thought-channel decoding, `<think>...</think>` splitting, and
//! stop-string holdback for `rustmlx serve`.

use super::chat::ThoughtProtocol;
use crate::Result;
use crate::tokenizer::Tokenizer;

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
    ]
    .iter()
    .filter_map(|s| tok.token_to_id(s))
    .collect();
    // SentencePiece `"llama"` models (Llama 2, Mistral, Mixtral) use `"</s>"` as their sole EOS
    // control token, whereas Gemma 4 demotes `"</s>"` to a normal token (`!is_special_token`).
    if let Some(id) = tok.token_to_id("</s>").filter(|&id| tok.is_special_token(id))
        && !stops.contains(&id)
    {
        stops.push(id);
    }
    stops
}

const IN_BAND_SPECIAL_TAGS: &[&str] = &[
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<|python_tag|>",
];

fn decode_answer_tokens(tok: &Tokenizer, ids: &[u32]) -> Result<String> {
    let mut special_map: Vec<(u32, &'static str)> = Vec::new();
    for &tag in IN_BAND_SPECIAL_TAGS {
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

fn longest_suffix_prefix(haystack: &str, needle: &str) -> usize {
    let max_k = haystack.len().min(needle.len().saturating_sub(1));
    for k in (1..=max_k).rev() {
        if haystack.is_char_boundary(haystack.len() - k)
            && needle.is_char_boundary(k)
            && haystack[haystack.len() - k..] == needle[..k]
        {
            return k;
        }
    }
    0
}

/// Holds back partial user stop-string suffixes and triggers exact stop truncation when matched.
pub struct StopMatcher {
    stops: Vec<String>,
    emitted: usize,
}

impl StopMatcher {
    pub fn new(stops: Vec<String>) -> Self {
        let stops: Vec<String> = stops.into_iter().filter(|s| !s.is_empty()).collect();
        StopMatcher { stops, emitted: 0 }
    }

    /// Inspect monotonically growing `decoded` UTF-8 text and return `(safe_delta, hit_stop)`.
    pub fn step(&mut self, decoded: &str) -> (String, bool) {
        if decoded.len() <= self.emitted {
            return (String::new(), false);
        }
        let Some(unemitted) = decoded.get(self.emitted..) else {
            self.emitted = decoded.len();
            return (String::new(), false);
        };
        if self.stops.is_empty() {
            self.emitted = decoded.len();
            return (unemitted.to_string(), false);
        }
        let mut earliest: Option<usize> = None;
        for st in &self.stops {
            if let Some(pos) = unemitted.find(st.as_str()) {
                earliest = Some(earliest.map_or(pos, |cur| cur.min(pos)));
            }
        }
        if let Some(pos) = earliest {
            let delta = unemitted.get(..pos).unwrap_or("").to_string();
            self.emitted = decoded.len();
            return (delta, true);
        }
        let hold = self
            .stops
            .iter()
            .map(|st| longest_suffix_prefix(unemitted, st))
            .max()
            .unwrap_or(0);
        let safe_end = unemitted.len() - hold;
        let delta = unemitted.get(..safe_end).unwrap_or("").to_string();
        self.emitted += safe_end;
        (delta, false)
    }

    /// Flush any held-back partial suffix at natural EOS / length termination.
    pub fn finish(&mut self, decoded: &str) -> String {
        if decoded.len() <= self.emitted {
            return String::new();
        }
        let rest = decoded.get(self.emitted..).unwrap_or("").to_string();
        self.emitted = decoded.len();
        rest
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum ThinkPhase {
    DetectOpen,
    StripPostOpenNewline,
    InThink,
    StripPostCloseNewline,
    InContent,
}

/// Incremental `<think>...</think>` splitter emitting `(reasoning_delta, content_delta)`.
pub struct ThinkSplitter {
    enabled: bool,
    phase: ThinkPhase,
    buf: String,
}

impl ThinkSplitter {
    pub fn new(enabled: bool, prefilled_think_open: bool) -> Self {
        let phase = if !enabled {
            ThinkPhase::InContent
        } else if prefilled_think_open {
            ThinkPhase::InThink
        } else {
            ThinkPhase::DetectOpen
        };
        ThinkSplitter { enabled, phase, buf: String::new() }
    }

    pub fn push(&mut self, text: &str) -> (String, String) {
        if !self.enabled || text.is_empty() {
            return (String::new(), text.to_string());
        }
        self.buf.push_str(text);
        let mut reasoning = String::new();
        let mut content = String::new();
        loop {
            match self.phase {
                ThinkPhase::DetectOpen => {
                    let trimmed = self.buf.trim_start_matches([' ', '\n', '\r', '\t']);
                    if trimmed.is_empty() {
                        break;
                    }
                    const OPEN: &str = "<think>";
                    if let Some(after) = trimmed.strip_prefix(OPEN) {
                        self.buf = after.to_string();
                        self.phase = ThinkPhase::StripPostOpenNewline;
                    } else if OPEN.starts_with(trimmed) {
                        break;
                    } else {
                        content.push_str(&self.buf);
                        self.buf.clear();
                        self.phase = ThinkPhase::InContent;
                        break;
                    }
                }
                ThinkPhase::StripPostOpenNewline => {
                    if self.buf.is_empty() {
                        break;
                    }
                    if let Some(rest) = self.buf.strip_prefix('\n') {
                        self.buf = rest.to_string();
                    }
                    self.phase = ThinkPhase::InThink;
                }
                ThinkPhase::InThink => {
                    const CLOSE: &str = "</think>";
                    if let Some(pos) = self.buf.find(CLOSE) {
                        reasoning.push_str(self.buf.get(..pos).unwrap_or(""));
                        self.buf = self.buf.get(pos + CLOSE.len()..).unwrap_or("").to_string();
                        self.phase = ThinkPhase::StripPostCloseNewline;
                    } else {
                        let hold = longest_suffix_prefix(&self.buf, CLOSE);
                        let safe = self.buf.len() - hold;
                        if safe > 0 {
                            reasoning.push_str(self.buf.get(..safe).unwrap_or(""));
                            self.buf.drain(..safe);
                        }
                        break;
                    }
                }
                ThinkPhase::StripPostCloseNewline => {
                    if self.buf.is_empty() {
                        break;
                    }
                    let rest = self.buf.trim_start_matches('\n');
                    if rest.is_empty() && self.buf.len() <= 2 {
                        break;
                    }
                    self.buf = rest.to_string();
                    self.phase = ThinkPhase::InContent;
                }
                ThinkPhase::InContent => {
                    content.push_str(&self.buf);
                    self.buf.clear();
                    break;
                }
            }
        }
        (reasoning, content)
    }

    pub fn finish(&mut self) -> (String, String) {
        if self.buf.is_empty() {
            return (String::new(), String::new());
        }
        let rest = std::mem::take(&mut self.buf);
        match self.phase {
            ThinkPhase::InThink => (rest, String::new()),
            ThinkPhase::StripPostOpenNewline | ThinkPhase::StripPostCloseNewline => (String::new(), String::new()),
            ThinkPhase::DetectOpen | ThinkPhase::InContent => (String::new(), rest),
        }
    }

    pub fn is_in_content(&self) -> bool {
        !self.enabled || self.phase == ThinkPhase::InContent
    }

    pub fn is_awaiting_open(&self) -> bool {
        self.enabled && self.phase == ThinkPhase::DetectOpen && self.buf.is_empty()
    }

    pub fn has_buffered_detect_bytes(&self) -> bool {
        self.enabled && self.phase == ThinkPhase::DetectOpen && !self.buf.is_empty()
    }

    pub fn is_stripping_post_close_newline(&self) -> bool {
        self.enabled && self.phase == ThinkPhase::StripPostCloseNewline
    }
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
                IN_BAND_SPECIAL_TAGS
                    .iter()
                    .filter_map(|&tag| tok.token_to_id(tag).map(|tid| (tid, tag)))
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

/// Token-by-token incremental stream decoder handling all 4 [`ThoughtProtocol`]s, UTF-8 boundary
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
    answer_buf: IncrementalTokenText,
    stop_matcher: StopMatcher,
    xml_splitter: ThinkSplitter,
}

impl TokenStreamDecoder {
    pub fn new(protocol: ThoughtProtocol, split_reasoning: bool, stop_strings: Vec<String>) -> Self {
        let (state, prefilled_open) = match protocol {
            ThoughtProtocol::XmlThink { prefilled_open } => (ChannelState::XmlOnly, prefilled_open),
            ThoughtProtocol::MuseAtem { .. } => (ChannelState::MuseHeader, false),
            ThoughtProtocol::GemmaChannel { .. } => (ChannelState::GemmaStart, false),
            ThoughtProtocol::Inkling2 { .. } => (ChannelState::InklingAwaitBlock, false),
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
            answer_buf: IncrementalTokenText::new(true),
            stop_matcher: StopMatcher::new(stop_strings),
            xml_splitter: ThinkSplitter::new(
                split_reasoning && matches!(protocol, ThoughtProtocol::XmlThink { .. }),
                prefilled_open,
            ),
        }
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
        match (self.protocol, self.state) {
            (ThoughtProtocol::MuseAtem { msg_id, .. }, ChannelState::MuseHeader) => {
                if sampled == msg_id {
                    let hdr = tok.decode(&self.header_toks, true).unwrap_or_default();
                    self.header_toks.clear();
                    self.state = if hdr.contains("self") { ChannelState::MuseSelf } else { ChannelState::MuseUser };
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
                } else if sampled != eot_id && eom_id != Some(sampled) && stop_ids.contains(&sampled) {
                    return self.finish_on_eos();
                }
                return Ok(TokenStepOut { reasoning_delta: String::new(), content_delta: String::new(), stopped: false, stopped_by_token: false });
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
                if stop_ids.contains(&sampled) {
                    return self.finish_on_eos();
                }
                self.reason_buf.push(tok, sampled)?;
                let r = self.decode_new_reason(true);
                let (rd, cd) = self.route(r, String::new());
                return Ok(TokenStepOut { reasoning_delta: rd, content_delta: cd, stopped: false, stopped_by_token: false });
            }
            (
                ThoughtProtocol::Inkling2 { thought_id, model_id, content_id, end_msg_id, end_sample_id },
                ChannelState::InklingAwaitBlock,
            ) => {
                if sampled == thought_id {
                    self.inkling_saw_model = false;
                    self.state = ChannelState::InklingThought;
                    return Ok(TokenStepOut { reasoning_delta: String::new(), content_delta: String::new(), stopped: false, stopped_by_token: false });
                }
                if sampled == model_id && !self.inkling_saw_model {
                    self.inkling_saw_model = true;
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
        let clean = self.answer_buf.clean();
        let (delta, hit_stop_str) = self.stop_matcher.step(clean);
        let (mut r, mut c) = self.xml_splitter.push(&delta);
        if hit_stop_str {
            let (rf, cf) = self.xml_splitter.finish();
            r.push_str(&rf);
            c.push_str(&cf);
        }
        let (rd, cd) = self.route(r, c);
        Ok(TokenStepOut {
            reasoning_delta: rd,
            content_delta: cd,
            stopped: hit_stop_str,
            stopped_by_token: false,
        })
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
            ChannelState::MuseUser | ChannelState::GemmaAnswer | ChannelState::InklingAnswer => true,
            _ => false,
        }
    }

    /// Query the thought/answer boundary before sampling the next token:
    /// - `None`: inside an active thought/header channel (`OnAnswerStart` stays dormant).
    /// - `Some((allow_strip_newlines, preamble_ids))`: at or inside the answer channel, where any
    ///   `preamble_ids` (such as optional `<think>`, `<|thought|>`, `<|model|>`, `<|content|>`) or
    ///   post-`</think>` stripped `'\n'` tokens are allowed alongside grammar-valid answer tokens.
    pub fn answer_preamble_allowlist(&self, tok: &Tokenizer) -> Option<(bool, Vec<u32>)> {
        match (self.protocol, self.state) {
            (ThoughtProtocol::XmlThink { .. }, ChannelState::XmlOnly) => {
                if self.xml_splitter.is_in_content() || self.xml_splitter.has_buffered_detect_bytes() {
                    Some((false, Vec::new()))
                } else if self.xml_splitter.is_awaiting_open() {
                    let ids = tok.token_to_id("<think>").into_iter().collect();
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
