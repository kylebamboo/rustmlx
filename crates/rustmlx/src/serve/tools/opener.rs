//! Where tool calls open. Two separate decisions, each made the way the reference server makes
//! it (`docs/SERVE_TOOLS.md` § Call opening):
//!
//! - **Grammar arming** ([`CallOpener::arm_step`]): the lazy `auto` tool grammar sees every
//!   generated token, thoughts included, and arms on the family's [`Trigger`]: the marker's special
//!   token, or a text pattern matched across token boundaries. A text trigger hands the grammar
//!   the text after the marker (the rest of the token that completed the match).
//! - **Parser opening** ([`CallOpener::content_step`]): in the answer text, every marker opens a
//!   call region, except for formats whose reference parser only accepts the marker's special
//!   token (Qwen XML, Gemma 4, Inkling): there a marker spelled in ordinary text is content.
//!   A forced `tool_choice` grammar admits the marker in any spelling, so then every marker opens.
//!
//! A call region that does not parse is returned as content.

use super::format::{ATEM_OPEN, DS_CALLS_BEGIN, GEMMA_OPEN, HARMONY_OPEN, INKLING_INVOKE, KIMI_CALLS_BEGIN};
use super::{ToolCallDelta, ToolFamily, ToolStreamParser};
use crate::grammar::GrammarSession;
use crate::tokenizer::Tokenizer;

/// The family's call-open marker: the tag a call (or a DeepSeek calls section) starts with.
pub fn open_tag(family: ToolFamily) -> &'static str {
    match family {
        ToolFamily::QwenJson | ToolFamily::Qwen4Xml | ToolFamily::Glm | ToolFamily::Generic => "<tool_call>",
        ToolFamily::LlamaPythonTag => "<|python_tag|>",
        ToolFamily::Gemma4 => GEMMA_OPEN,
        ToolFamily::DeepSeek => DS_CALLS_BEGIN,
        ToolFamily::Kimi => KIMI_CALLS_BEGIN,
        ToolFamily::Mistral { .. } => "[TOOL_CALLS]",
        ToolFamily::MuseAtem => ATEM_OPEN,
        ToolFamily::MiniCpm => super::format::MINICPM_OPEN,
        ToolFamily::Inkling => INKLING_INVOKE,
        ToolFamily::Harmony => HARMONY_OPEN,
    }
}

/// The start of a Muse call message body. The reference allows no whitespace between the two
/// parts (a newline after `<|message|>` is rejected there too, checked with its oracle).
const MUSE_CALL: &str = "<|message|><atem:function_calls>";

/// What arms a family's lazy `auto` tool grammar.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Trigger {
    /// The marker's special token, wherever it is sampled.
    Token(u32),
    /// `text` anywhere in the generated text, across token boundaries; the grammar starts `skip`
    /// bytes into the match.
    Text { text: &'static str, skip: usize },
    /// A Llama 3.x JSON call, `{` ws `"name"` ws `:`; the grammar starts at the `{`.
    LlamaJson,
    /// gpt-oss: a message header addressed to `functions.`, any of [`super::harmony::TRIGGERS`] (message
    /// framing tokens spelled out); the grammar continues with the function name.
    Harmony,
}

impl Trigger {
    /// `family`'s trigger, given the marker's special token when the vocabulary has one.
    pub fn for_family(family: ToolFamily, token: Option<u32>) -> Self {
        let tag = open_tag(family);
        match family {
            // Hermes-style JSON calls: the call starts on its own line.
            ToolFamily::QwenJson | ToolFamily::Generic => Self::Text { text: "<tool_call>\n", skip: tag.len() },
            ToolFamily::LlamaPythonTag => Self::LlamaJson,
            ToolFamily::Harmony => Self::Harmony,
            // A call is the message body, right after `<|message|>`: the tag in prose is no call.
            ToolFamily::MuseAtem => Self::Text { text: MUSE_CALL, skip: MUSE_CALL.len() },
            _ => token.map_or(Self::Text { text: tag, skip: tag.len() }, Self::Token),
        }
    }
}

/// Formats whose reference parser opens a call only on the marker's special token.
fn special_only(family: ToolFamily) -> bool {
    matches!(family, ToolFamily::Qwen4Xml | ToolFamily::Gemma4 | ToolFamily::Inkling)
}

/// Match a Llama JSON call start at the beginning of `s`: `{` ws `"name"` ws `:`, or with `typed`
/// also `{"type": "function",`. `Ok(len)` on a match, `Err(true)` while `s` could still grow
/// into one.
fn llama_call_start(s: &[u8], typed: bool) -> Result<usize, bool> {
    const TYPED: &[u8] = b"{\"type\": \"function\",";
    const KEY: &[u8] = b"\"name\"";
    if typed && s.starts_with(TYPED) {
        return Ok(TYPED.len());
    }
    let typed = typed && TYPED.starts_with(s);
    let skip_ws = |mut i: usize| {
        while s.get(i).is_some_and(u8::is_ascii_whitespace) {
            i += 1;
        }
        i
    };
    let i = skip_ws(1);
    let have = &s[i.min(s.len())..];
    if !KEY.starts_with(&have[..have.len().min(KEY.len())]) {
        return Err(typed);
    }
    if have.len() < KEY.len() {
        return Err(true);
    }
    let j = skip_ws(i + KEY.len());
    match s.get(j) {
        Some(b':') => Ok(j + 1),
        Some(_) => Err(typed),
        None => Err(true),
    }
}

/// The first Llama JSON call start in `text`: `(offset, true)` for a match, `(offset, false)` for
/// a tail that may still become one. The parser also takes `{"type": "function", "name": ..}`.
pub(super) fn llama_json_start(text: &str) -> Option<(usize, bool)> {
    let b = text.as_bytes();
    (0..b.len()).filter(|&p| b[p] == b'{').find_map(|p| match llama_call_start(&b[p..], true) {
        Ok(_) => Some((p, true)),
        Err(true) => Some((p, false)),
        Err(false) => None,
    })
}

/// Incremental call-open detector for one request.
pub struct CallOpener {
    trigger: Trigger,
    /// The grammar trigger fired.
    armed: bool,
    /// Generated text not yet ruled out as the start of a trigger match.
    generated: Vec<u8>,
    tag: &'static str,
    /// A forced `tool_choice` grammar claims the answer.
    forced: bool,
    /// The marker's special token, under a forced grammar.
    forced_marker: Option<u32>,
    /// The marker's special token when only it opens a call region (else every marker does).
    gate: Option<u32>,
    /// Marker tokens sampled into the answer whose text has not been scanned yet.
    pending: usize,
    /// Unscanned tail of the answer text (may hold a partial tag).
    carry: String,
    /// Stream offset of `carry[0]`.
    carry_base: usize,
}

impl CallOpener {
    /// The detector for `family` with `tok`'s special-token set. `forced`: a `tool_choice` grammar
    /// claims the answer, so every marker in it opens a call.
    pub fn new(family: ToolFamily, tok: &Tokenizer, forced: bool) -> Self {
        Self::with_token(family, tok.added_token_id(open_tag(family)), forced)
    }

    /// [`CallOpener::new`] with the marker's special token given directly.
    pub fn with_token(family: ToolFamily, token: Option<u32>, forced: bool) -> Self {
        Self {
            trigger: Trigger::for_family(family, token),
            armed: false,
            generated: Vec::new(),
            tag: open_tag(family),
            forced,
            forced_marker: token.filter(|_| forced),
            gate: token.filter(|_| special_only(family) && !forced),
            pending: 0,
            carry: String::new(),
            carry_base: 0,
        }
    }

    /// The grammar armed (or there is none): stop scanning for the trigger.
    pub fn armed(&mut self) {
        self.armed = true;
    }

    /// The grammar started over after a tool-call message: scan for its trigger again.
    fn rearm(&mut self) {
        self.armed = false;
        self.generated.clear();
    }

    pub fn trigger(&self) -> Trigger {
        self.trigger
    }

    /// Feed one generated token (`piece`: its text, special tokens spelled out), thoughts
    /// included. When it fires the trigger, returns the text the grammar continues from; the
    /// scan goes on until [`Self::armed`] confirms that the grammar took it. Call it only through
    /// [`route_answer`], which applies the result to the grammar.
    pub fn arm_step(&mut self, sampled: Option<u32>, piece: &[u8]) -> Option<Vec<u8>> {
        if self.armed {
            return None;
        }
        match self.trigger {
            Trigger::Token(id) => (sampled == Some(id)).then(Vec::new),
            Trigger::Text { text, skip } => {
                self.generated.extend_from_slice(piece);
                let t = text.as_bytes();
                let hit = self.generated.windows(t.len()).position(|w| w == t).map(|p| self.generated[p + skip..].to_vec());
                let keep = if hit.is_some() { 0 } else { self.generated.len().min(t.len() - 1) };
                self.generated.drain(..self.generated.len() - keep);
                hit
            }
            Trigger::Harmony => {
                self.generated.extend_from_slice(piece);
                let hit = super::harmony::TRIGGERS
                    .iter()
                    .filter_map(|t| self.generated.windows(t.len()).position(|w| w == t.as_bytes()).map(|p| p + t.len()))
                    .min()
                    .map(|end| self.generated[end..].to_vec());
                let longest = super::harmony::TRIGGERS.iter().map(|t| t.len()).max().unwrap_or(1);
                let keep = if hit.is_some() { 0 } else { self.generated.len().min(longest - 1) };
                self.generated.drain(..self.generated.len() - keep);
                hit
            }
            Trigger::LlamaJson => {
                self.generated.extend_from_slice(piece);
                let mut hit = None;
                let mut keep_from = self.generated.len();
                for p in (0..self.generated.len()).filter(|&p| self.generated[p] == b'{') {
                    match llama_call_start(&self.generated[p..], false) {
                        Ok(_) => {
                            hit = Some(self.generated[p..].to_vec());
                            break;
                        }
                        Err(true) => {
                            keep_from = keep_from.min(p);
                        }
                        Err(false) => {}
                    }
                }
                self.generated.drain(..if hit.is_some() { self.generated.len() } else { keep_from });
                hit
            }
        }
    }

    /// Feed one step of answer text (and the reasoning text the same token released). Returns
    /// the stream offsets where a call opens, for [`ToolStreamParser::push_routed`]; `None` when
    /// every marker opens one.
    pub fn content_step(&mut self, sampled: Option<u32>, reasoning: &str, text: &str) -> Option<Vec<usize>> {
        let gate = self.gate?;
        if sampled == Some(gate) && !reasoning.contains(self.tag) {
            self.pending += 1;
        }
        self.carry.push_str(text);
        let mut opens = Vec::new();
        let mut at = 0;
        while let Some(p) = self.carry[at..].find(self.tag) {
            let end = at + p + self.tag.len();
            if self.pending > 0 {
                self.pending -= 1;
                opens.push(self.carry_base + end);
            }
            at = end;
        }
        // Keep only what could still be the start of a tag.
        let mut cut = at.max(self.carry.len().saturating_sub(self.tag.len() - 1));
        while !self.carry.is_char_boundary(cut) {
            cut += 1;
        }
        self.carry.drain(..cut);
        self.carry_base += cut;
        Some(opens)
    }
}

/// One generated token as the stream decoder released it.
#[derive(Copy, Clone, Debug, Default)]
pub struct TokenText<'a> {
    pub sampled: Option<u32>,
    /// The token's own text (special tokens spelled out).
    pub piece: &'a [u8],
    pub reasoning: &'a str,
    pub content: &'a str,
    /// The grammar was still gated (in a thought) when the token was sampled, so it never saw it.
    pub unseen: bool,
    /// The token ended a tool-call message (Muse / Inkling).
    pub message_end: bool,
}

/// Route one generated token: arm the lazy tool grammar when it fires the trigger, and parse
/// the answer text with call regions opening where [`CallOpener::content_step`] allows.
pub fn route_answer(
    opener: Option<&mut CallOpener>,
    grammar: Option<&mut GrammarSession>,
    parser: &mut ToolStreamParser,
    step: TokenText<'_>,
) -> (String, Vec<ToolCallDelta>) {
    let Some(opener) = opener else { return parser.push(step.content) };
    let mut grammar = grammar;
    // One call per message: a grammar made for that starts over, and the next call arms it again.
    if step.message_end && grammar.as_deref_mut().is_some_and(GrammarSession::restart_after_message) {
        opener.rearm();
    }
    if let Some(rest) = opener.arm_step(step.sampled, step.piece) {
        // A forced grammar already follows every answer token: the trigger changes nothing.
        // Text after the trigger that a lazy grammar rejects is no call: it stays dormant and a
        // later trigger may arm it (a token trigger has no such text and fires once).
        let took = match grammar.as_deref_mut() {
            Some(gs) if !opener.forced => gs.arm_lazy_from(&rest) || rest.is_empty(),
            _ => true,
        };
        if took {
            opener.armed();
        }
    }
    // A marker token that ended a thought opened the answer of a forced grammar that never saw
    // it: the grammar continues after the marker instead of asking for a second one. This is
    // the only path that steps a forced grammar here.
    if step.unseen
        && step.sampled.is_some()
        && step.sampled == opener.forced_marker
        && let Some(gs) = grammar
    {
        gs.start_after_unseen(step.piece);
    }
    match opener.content_step(step.sampled, step.reasoning, step.content) {
        Some(opens) => parser.push_routed(step.content, &opens),
        None => parser.push(step.content),
    }
}
