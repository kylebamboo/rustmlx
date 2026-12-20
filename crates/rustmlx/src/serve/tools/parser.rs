//! Incremental streaming parser (`ToolStreamParser`) splitting answer-channel text into
//! `(content_delta, Vec<ToolCallDelta>)`.
//!
//! One format-independent driver scans for the family's call-open marker (holding back any
//! partial tag so raw markup never leaks into `content`) and hands each call region to a small
//! per-format parser in [`super::regions`]. In the engine [`super::opener::CallOpener`] decides
//! which markers open a call (for some formats only the marker's special token does); a region
//! that does not parse is content.

use super::format::{
    self, ATEM_CLOSE, ATEM_OPEN, DS_CALL_BEGIN, DS_CALL_END, DS_CALLS_BEGIN, DS_CALLS_END, GEMMA_CLOSE, GEMMA_OPEN,
    HARMONY_OPEN, INKLING_INVOKE, KIMI_CALL_BEGIN, KIMI_CALL_END, KIMI_CALLS_BEGIN, KIMI_CALLS_END,
};
use super::harmony;
use super::opener::{llama_json_start, open_tag};
use super::regions::{self, Call, MistralStep, json_value_end};
use super::{ParsedToolCall, ToolCallDelta, ToolDef, ToolFamily};

/// How a call region ends and how its text is parsed.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Region {
    /// `<tool_call>...</tool_call>` (JSON envelope, Qwen4 XML or GLM, per family).
    Tagged,
    /// `<|python_tag|>{...}`: ends with the JSON envelope.
    PythonTag,
    /// `<|tool_call>call:fn{..}<tool_call|>`.
    Gemma,
    /// `<｜tool▁call▁begin｜>...<｜tool▁call▁end｜>`.
    DeepSeek,
    /// `<|tool_call_begin|>...<|tool_call_end|>`.
    Kimi,
    /// `[TOOL_CALLS]...`: ends with its JSON arguments.
    Mistral,
    /// `<atem:function_calls>...</atem:function_calls>`.
    Atem,
    /// `<function name="fn">...</function>`.
    MiniCpm,
    /// `<|content_invoke_tool_json|>{"name":..,"args":{..}}`: ends with the JSON envelope.
    InklingJson,
    /// gpt-oss `NAME HARMONY_SEP {args}` (written by the stream decoder): ends with the JSON arguments.
    Harmony,
}

impl Region {
    fn close(self) -> Option<&'static str> {
        match self {
            Self::Tagged => Some("</tool_call>"),
            Self::Gemma => Some(GEMMA_CLOSE),
            Self::DeepSeek => Some(DS_CALL_END),
            Self::Kimi => Some(KIMI_CALL_END),
            Self::Atem => Some(ATEM_CLOSE),
            Self::MiniCpm => Some("</function>"),
            Self::PythonTag | Self::Mistral | Self::InklingJson | Self::Harmony => None,
        }
    }
}

/// What a tag found outside a call region does.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Open {
    /// Opens a call region.
    Region(Region),
    /// DeepSeek `<｜tool▁calls▁begin｜>`: opens the calls section (dropped from content).
    Section,
    /// DeepSeek `<｜tool▁calls▁end｜>`: closes it.
    SectionEnd,
}

/// Tags acting outside a region: the family's call-open marker ([`super::opener::open_tag`])
/// and, inside a DeepSeek calls section, the per-call and section-end tags.
fn scan_tags(family: ToolFamily, in_section: bool) -> &'static [(&'static str, Open)] {
    match family {
        ToolFamily::DeepSeek if in_section => {
            &[(DS_CALL_BEGIN, Open::Region(Region::DeepSeek)), (DS_CALLS_END, Open::SectionEnd)]
        }
        ToolFamily::DeepSeek => &[(DS_CALLS_BEGIN, Open::Section)],
        ToolFamily::Kimi if in_section => {
            &[(KIMI_CALL_BEGIN, Open::Region(Region::Kimi)), (KIMI_CALLS_END, Open::SectionEnd)]
        }
        ToolFamily::Kimi => &[(KIMI_CALLS_BEGIN, Open::Section)],
        ToolFamily::Gemma4 => &[(GEMMA_OPEN, Open::Region(Region::Gemma))],
        ToolFamily::Mistral { .. } => &[("[TOOL_CALLS]", Open::Region(Region::Mistral))],
        ToolFamily::MuseAtem => &[(ATEM_OPEN, Open::Region(Region::Atem))],
        ToolFamily::MiniCpm => &[(super::format::MINICPM_OPEN, Open::Region(Region::MiniCpm))],
        ToolFamily::Inkling => &[(INKLING_INVOKE, Open::Region(Region::InklingJson))],
        ToolFamily::Harmony => &[(HARMONY_OPEN, Open::Region(Region::Harmony))],
        ToolFamily::LlamaPythonTag => &[("<|python_tag|>", Open::Region(Region::PythonTag))],
        ToolFamily::QwenJson | ToolFamily::Qwen4Xml | ToolFamily::Glm | ToolFamily::Generic => {
            &[("<tool_call>", Open::Region(Region::Tagged))]
        }
    }
}

/// A non-empty bare function name (`[A-Za-z0-9_.-]+`).
fn is_name(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
}

/// Incremental streaming parser splitting answer-channel text into `(content_delta, Vec<ToolCallDelta>)`.
pub struct ToolStreamParser {
    enabled: bool,
    family: ToolFamily,
    tools: Vec<ToolDef>,
    req_id: u64,
    buf: String,
    /// The open region and the tag that opened it.
    region: Option<(Region, &'static str)>,
    /// A call just ended: whitespace up to the next tag is not content.
    after_call: bool,
    /// No content has been emitted since the start or the last call.
    block_start: bool,
    /// A new message block begins with the next text (set by [`Self::start_block`]).
    pending_block: bool,
    /// Inside a DeepSeek calls section.
    in_section: bool,
    /// Markers open calls only at confirmed positions ([`Self::push_routed`]).
    gated: bool,
    /// Stream offsets (bytes pushed so far) where a confirmed call-open marker ends.
    confirmed: Vec<usize>,
    /// Stream offset of `buf[0]`.
    base: usize,
    /// Call-open markers that opened a region or section.
    opens: usize,
    calls: Vec<ParsedToolCall>,
    /// Kimi: calls already in the conversation, the offset of this response's `functions.NAME:IDX` ids.
    id_base: usize,
}

impl ToolStreamParser {
    pub fn new(enabled: bool, family: ToolFamily, tools: Vec<ToolDef>, req_id: u64) -> Self {
        Self {
            enabled,
            family,
            tools,
            req_id,
            buf: String::new(),
            region: None,
            after_call: false,
            block_start: true,
            pending_block: false,
            in_section: false,
            gated: false,
            confirmed: Vec::new(),
            base: 0,
            opens: 0,
            calls: Vec::new(),
            id_base: 0,
        }
    }

    /// Number the response's Kimi call ids after the `n` calls the conversation already holds.
    pub fn with_id_base(mut self, n: usize) -> Self {
        self.id_base = n;
        self
    }

    /// Stop parsing Llama bare-JSON calls (they have no marker a grammar could arm on).
    /// Call-open markers that opened a region or section so far.
    pub fn opens(&self) -> usize {
        self.opens
    }

    /// Drop the first `n` bytes of `buf`.
    fn take(&mut self, n: usize) -> String {
        self.base += n;
        let base = self.base;
        self.confirmed.retain(|&e| e > base);
        self.buf.drain(..n).collect()
    }

    pub fn has_tool_calls(&self) -> bool {
        !self.calls.is_empty()
    }

    pub fn completed_calls(&self) -> &[ParsedToolCall] {
        &self.calls
    }

    fn declared(&self, call: &Call) -> bool {
        self.tools.iter().any(|t| t.name == call.0)
    }

    fn emit(&mut self, calls: Vec<Call>, deltas: &mut Vec<ToolCallDelta>) {
        for (name, args_json) in calls {
            let index = self.calls.len();
            // Kimi's template writes the id into the history, and the model reads `functions.NAME:IDX` there
            let id = if self.family == ToolFamily::Kimi {
                format!("functions.{name}:{}", self.id_base + index)
            } else {
                format::call_id(self.family, self.req_id, index)
            };
            self.calls.push(ParsedToolCall {
                id: id.clone(),
                name: name.clone(),
                arguments_json: args_json.clone(),
            });
            deltas.push(ToolCallDelta { index, id: Some(id), name: Some(name), arguments_delta: String::new() });
            if !args_json.is_empty() {
                deltas.push(ToolCallDelta { index, id: None, name: None, arguments_delta: args_json });
            }
        }
        self.after_call = true;
        self.block_start = true;
    }

    /// Parse a closed region's inner text.
    fn parse_closed(&self, region: Region, inner: &str) -> Option<Vec<Call>> {
        match region {
            Region::Atem => regions::atem_calls(inner, &self.tools),
            _ => self.parse_one(region, inner).map(|c| vec![c]),
        }
    }

    fn parse_one(&self, region: Region, inner: &str) -> Option<Call> {
        match region {
            Region::Gemma => regions::gemma_call(inner),
            Region::DeepSeek => regions::deepseek_call(inner),
            Region::Kimi => regions::kimi_call(inner),
            Region::PythonTag => regions::json_envelope(inner).filter(|c| self.declared(c)),
            Region::InklingJson => regions::json_envelope(inner),
            Region::Mistral | Region::Atem => None,
            Region::MiniCpm => regions::minicpm_call(inner, &self.tools),
            Region::Harmony => harmony::region(inner).and_then(|(_, c)| c).filter(|c| self.declared(c)),
            // Each format takes only its own body: a JSON call inside a Qwen XML or GLM region
            // (and an XML call inside a Qwen JSON region) is not a call. The `Generic` fallback,
            // used when the template names no format, takes either.
            Region::Tagged => match self.family {
                ToolFamily::Qwen4Xml => regions::qwen4_xml(inner, &self.tools),
                ToolFamily::Glm => regions::glm_xml(inner, &self.tools),
                ToolFamily::QwenJson => regions::json_envelope(inner),
                _ => regions::json_envelope(inner).or_else(|| regions::qwen4_xml(inner, &self.tools)),
            },
        }
    }

    /// Try to finish the open region from `self.buf`: `Some(true)` on a call, `Some(false)` when
    /// the region turned out not to be a call (its text was returned as content), `None` to wait.
    fn step_region(&mut self, region: Region, tag: &'static str, out: &mut String, deltas: &mut Vec<ToolCallDelta>) -> Option<bool> {
        let (consumed, calls) = match region {
            Region::PythonTag | Region::InklingJson => {
                let lead = self.buf.len() - self.buf.trim_start().len();
                let end = lead + json_value_end(&self.buf[lead..])?;
                // A Llama call to an undeclared function is content.
                let call = regions::json_envelope(&self.buf[..end]).filter(|c| region != Region::PythonTag || self.declared(c));
                (end, call.map(|c| vec![c]))
            }
            Region::Harmony => {
                let (n, call) = harmony::region(&self.buf)?;
                (n, call.filter(|c| self.declared(c)).map(|c| vec![c]))
            }
            Region::Mistral => match regions::mistral_region(&self.buf) {
                MistralStep::Need => return None,
                MistralStep::Done(n, calls) => (n, Some(calls)),
                MistralStep::Fail => (0, None),
            },
            _ => {
                let close = region.close()?;
                let pos = if region == Region::MiniCpm { regions::find_outside_cdata(&self.buf, close)? } else { self.buf.find(close)? };
                (pos + close.len(), self.parse_closed(region, &self.buf[..pos]))
            }
        };
        self.region = None;
        let text = self.take(consumed);
        match calls {
            Some(calls) => {
                self.emit(calls, deltas);
                Some(true)
            }
            None if region == Region::Harmony => {
                out.push_str(harmony::region_as_content(&text));
                self.after_call = false;
                Some(false)
            }
            None => {
                out.push_str(tag);
                out.push_str(&text);
                self.after_call = false;
                Some(false)
            }
        }
    }

    /// The next text starts a new message block (Inkling: a function name may lead it). Text
    /// still held from the previous block is released as content first.
    pub fn start_block(&mut self) {
        self.pending_block = true;
    }

    /// Push answer text in which every call-open marker opens a call (tests, offline parsing).
    pub fn push(&mut self, text: &str) -> (String, Vec<ToolCallDelta>) {
        self.gated = false;
        self.push_inner(text)
    }

    /// Push answer text where a call-open marker opens a call only if it ends at one of
    /// `opens` (stream offsets from [`super::opener::CallOpener::content_step`]).
    pub fn push_routed(&mut self, text: &str, opens: &[usize]) -> (String, Vec<ToolCallDelta>) {
        self.gated = true;
        self.confirmed.extend_from_slice(opens);
        self.push_inner(text)
    }

    /// Push newly decoded answer-channel text, holding back any partial call-open tag so raw tool
    /// markup never leaks into `content`.
    fn push_inner(&mut self, text: &str) -> (String, Vec<ToolCallDelta>) {
        if !self.enabled || text.is_empty() {
            self.base += if self.enabled { 0 } else { text.len() };
            return (text.to_string(), Vec::new());
        }
        let mut out = String::new();
        if std::mem::take(&mut self.pending_block) && self.region.is_none() {
            let n = self.buf.len();
            out.push_str(&self.take(n));
            self.block_start = true;
        }
        self.buf.push_str(text);
        let mut deltas = Vec::new();
        loop {
            if let Some((region, tag)) = self.region {
                if self.step_region(region, tag, &mut out, &mut deltas).is_some() {
                    continue;
                }
                break;
            }
            let tags = scan_tags(self.family, self.in_section);
            if self.after_call {
                let ws = self.buf.len() - self.buf.trim_start().len();
                if ws == self.buf.len() {
                    break;
                }
                let rest = &self.buf[ws..];
                if tags.iter().any(|(t, _)| rest.starts_with(t) || t.starts_with(rest)) {
                    self.take(ws);
                } else if self.buf.starts_with('\n') {
                    self.take(1);
                }
                self.after_call = false;
            }
            let found = tags.iter().filter_map(|&(tag, open)| self.buf.find(tag).map(|p| (p, tag, open))).min_by_key(|&(p, ..)| p);
            // Llama: a bare JSON call (`{"name": ..`) anywhere in the text.
            let json_at = if self.family == ToolFamily::LlamaPythonTag { llama_json_start(&self.buf) } else { None };
            if let Some((p, complete)) = json_at
                && found.is_none_or(|(q, ..)| p < q)
            {
                let end = if complete { json_value_end(&self.buf[p..]).map(|e| p + e) } else { None };
                let pre = self.take(p);
                self.block_start &= pre.is_empty();
                out.push_str(&pre);
                let Some(end) = end.map(|e| e - p) else { break };
                if let Some(call) = regions::json_envelope(&self.buf[..end]).filter(|c| self.declared(c)) {
                    self.take(end);
                    self.emit(vec![call], &mut deltas);
                } else {
                    out.push_str(&self.take(end));
                }
                continue;
            }
            if let Some((pos, tag, open)) = found {
                let end = pos + tag.len();
                let needs_confirm = self.gated && tag == open_tag(self.family);
                if needs_confirm && !self.confirmed.contains(&(self.base + end)) {
                    // Not a call open (inside a thought, plain text, ...): the tag is content.
                    self.block_start = false;
                    out.push_str(&self.take(end));
                    continue;
                }
                let pre = &self.buf[..pos];
                // Qwen XML: whitespace between the answer start and the first call is not content
                let lead_ws = self.family == ToolFamily::Qwen4Xml && self.block_start && pre.trim().is_empty();
                if !lead_ws && !(self.family == ToolFamily::Inkling && self.block_start && is_name(pre)) {
                    self.block_start &= pre.is_empty();
                    out.push_str(pre);
                }
                self.take(end);
                match open {
                    Open::Region(r) => {
                        self.opens += usize::from(tag == open_tag(self.family));
                        self.region = Some((r, tag));
                    }
                    Open::Section => {
                        self.opens += 1;
                        self.in_section = true;
                        self.after_call = true;
                    }
                    Open::SectionEnd => {
                        self.in_section = false;
                        self.after_call = true;
                    }
                }
                continue;
            }
            // Inkling writes the function name before the invoke token: hold a bare name at the
            // start of a block until it is known whether a call follows.
            let partial = self.partial_tag_suffix();
            let head = &self.buf[..self.buf.len() - partial];
            let hold_all = self.block_start
                && match self.family {
                    ToolFamily::Inkling => head.is_empty() || is_name(head),
                    // a call may follow: whitespace at the start of the answer is not content yet
                    ToolFamily::Qwen4Xml => head.trim().is_empty(),
                    _ => false,
                };
            let hold = if hold_all {
                self.buf.len()
            } else {
                partial
            };
            let safe = self.buf.len() - hold;
            if safe > 0 {
                self.block_start = false;
            }
            out.push_str(&self.take(safe));
            break;
        }
        (out, deltas)
    }

    /// Length of the longest suffix of `buf` that is a proper prefix of a tag acting now.
    fn partial_tag_suffix(&self) -> usize {
        scan_tags(self.family, self.in_section)
            .iter()
            .map(|&(needle, _)| {
                let max_k = self.buf.len().min(needle.len() - 1);
                (1..=max_k)
                    .rev()
                    .find(|&k| {
                        self.buf.is_char_boundary(self.buf.len() - k)
                            && needle.as_bytes().starts_with(&self.buf.as_bytes()[self.buf.len() - k..])
                    })
                    .unwrap_or(0)
            })
            .max()
            .unwrap_or(0)
    }

    /// Flush remaining buffered text on EOS / length termination, parsing an unterminated
    /// call region leniently.
    pub fn finish(&mut self) -> (String, Vec<ToolCallDelta>) {
        let n = self.buf.len();
        let rest = self.take(n);
        if !self.enabled || rest.is_empty() {
            return (rest, Vec::new());
        }
        let mut deltas = Vec::new();
        let region = self.region.take();
        let parsed = match region {
            Some((Region::Mistral, _)) => match regions::mistral_region(&rest) {
                MistralStep::Done(_, calls) => Some(calls),
                MistralStep::Need | MistralStep::Fail => None,
            },
            Some((r, _)) => self.parse_closed(r, &rest),
            None if self.family == ToolFamily::LlamaPythonTag => {
                match llama_json_start(&rest).and_then(|(p, _)| Some((p, regions::json_envelope(&rest[p..])?))) {
                    Some((p, call)) if self.declared(&call) => {
                        self.emit(vec![call], &mut deltas);
                        return (rest[..p].to_string(), deltas);
                    }
                    _ => None,
                }
            }
            None => None,
        };
        if let Some(calls) = parsed {
            self.emit(calls, &mut deltas);
            return (String::new(), deltas);
        }
        if region.is_none() && self.after_call && rest.trim().is_empty() {
            return (String::new(), deltas);
        }
        if matches!(region, Some((Region::Harmony, _))) {
            return (harmony::region_as_content(&rest).to_string(), deltas);
        }
        let tag = region.map_or("", |(_, t)| t);
        (format!("{tag}{rest}"), deltas)
    }
}
