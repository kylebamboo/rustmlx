//! Text-level stream helpers: user stop-string holdback ([`StopMatcher`]) and the incremental
//! `<think>...</think>` splitter ([`ThinkSplitter`]).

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

/// Incremental `<think>...</think>` (or, with [`ThinkSplitter::with_tags`], `[THINK]...[/THINK]`) splitter emitting `(reasoning_delta, content_delta)`.
pub struct ThinkSplitter {
    enabled: bool,
    /// The tags that open and close a thought (`<think>` / `</think>`, or `[THINK]` / `[/THINK]`).
    open: &'static str,
    close: &'static str,
    phase: ThinkPhase,
    buf: String,
    /// A tag that also ends the thought (kept at the start of the content), e.g. `<tool_call>`
    /// for models that open a call without closing `</think>`.
    early_close: Option<&'static str>,
    /// `early_close` occurrences that may end the thought: only those its special token produced.
    early_tokens: usize,
    /// The thought ended early: a `</think>` the model still writes right after a call
    /// (`</tool_call>`, then only whitespace) is dropped.
    drop_late_close: bool,
    /// The last few bytes of emitted content (to see whether it ends at a call's close).
    recent: String,
}

const CALL_CLOSE: &str = "</tool_call>";

impl ThinkSplitter {
    pub fn new(enabled: bool, prefilled_think_open: bool) -> Self {
        let phase = if !enabled {
            ThinkPhase::InContent
        } else if prefilled_think_open {
            ThinkPhase::InThink
        } else {
            ThinkPhase::DetectOpen
        };
        ThinkSplitter { enabled, open: "<think>", close: "</think>", phase, buf: String::new(), early_close: None, early_tokens: 0, drop_late_close: false, recent: String::new() }
    }

    /// Split on `open` / `close` instead of `<think>` / `</think>`.
    pub fn with_tags(mut self, open: &'static str, close: &'static str) -> Self {
        self.open = open;
        self.close = close;
        self
    }

    /// Also end the thought at `tag`, which stays in the content.
    pub fn set_early_close(&mut self, tag: &'static str) {
        self.early_close = Some(tag);
    }

    /// The next `early_close` tag in the thought came from its special token (or the vocabulary
    /// has none), so it ends the thought; a tag spelled in ordinary text does not.
    pub fn allow_early_close(&mut self) {
        if self.phase != ThinkPhase::InContent {
            self.early_tokens = self.early_tokens.saturating_add(1);
        }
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
                    let open = self.open;
                    if let Some(after) = trimmed.strip_prefix(open) {
                        self.buf = after.to_string();
                        self.phase = ThinkPhase::StripPostOpenNewline;
                    } else if open.starts_with(trimmed) {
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
                    let close_tag = self.close;
                    let early = self.early_close.filter(|_| self.early_tokens > 0).and_then(|t| self.buf.find(t));
                    let close = self.buf.find(close_tag);
                    if let Some(pos) = early.filter(|&e| close.is_none_or(|c| e < c)) {
                        reasoning.push_str(self.buf.get(..pos).unwrap_or("").trim_end());
                        self.buf.drain(..pos);
                        self.early_tokens = 0;
                        // Only `<think>` models write a late `</think>` after a call; a `[` in
                        // a Mistral call's arguments must not be held back for `[/THINK]`.
                        self.drop_late_close = self.open == "<think>";
                        self.phase = ThinkPhase::InContent;
                    } else if let Some(pos) = close {
                        // the whitespace before the close tag is not reasoning (held back below)
                        reasoning.push_str(self.buf.get(..pos).unwrap_or("").trim_end());
                        self.buf = self.buf.get(pos + close_tag.len()..).unwrap_or("").to_string();
                        self.early_tokens = 0;
                        self.phase = ThinkPhase::StripPostCloseNewline;
                    } else {
                        let early_hold = self.early_close.map_or(0, |t| longest_suffix_prefix(&self.buf, t));
                        // trailing whitespace may be the one before the close tag: hold it back
                        let tag_hold = longest_suffix_prefix(&self.buf, close_tag).max(early_hold);
                        let head = self.buf.get(..self.buf.len() - tag_hold).unwrap_or("");
                        let hold = tag_hold + (head.len() - head.trim_end().len());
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
                ThinkPhase::InContent if self.drop_late_close => {
                    let close_tag = self.close;
                    if let Some(pos) = self.buf.find(close_tag) {
                        let before: String = self.buf.drain(..pos).collect();
                        let after_call = format!("{}{before}", self.recent).trim_end().ends_with(CALL_CLOSE);
                        self.note_emitted(&before);
                        content.push_str(&before);
                        self.buf.drain(..close_tag.len());
                        if after_call {
                            self.drop_late_close = false;
                            self.phase = ThinkPhase::StripPostCloseNewline;
                        } else {
                            // Inside a call's arguments or the answer: the tag is text.
                            self.note_emitted(close_tag);
                            content.push_str(close_tag);
                        }
                    } else {
                        let safe = self.buf.len() - longest_suffix_prefix(&self.buf, close_tag);
                        let text: String = self.buf.drain(..safe).collect();
                        self.note_emitted(&text);
                        content.push_str(&text);
                        break;
                    }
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

    /// Keep the tail of emitted content long enough to hold `</tool_call>` plus whitespace.
    fn note_emitted(&mut self, text: &str) {
        self.recent.push_str(text);
        let keep = 64;
        if self.recent.len() > keep {
            let mut cut = self.recent.len() - keep;
            while !self.recent.is_char_boundary(cut) {
                cut += 1;
            }
            self.recent.drain(..cut);
        }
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

