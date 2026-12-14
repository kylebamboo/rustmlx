//! Cross-slot LRU Copy-on-Write [`KvSharedPrefix`] Radix Prefix Cache and Prompt-Lookup
//! Speculative Draft Generator (`M = K + 1 <= 4`, `0 B` extra VRAM) for `rustmlx serve`.

use super::common_prefix_len;
use crate::Array;
use crate::kvcache::KvSharedPrefix;
use crate::qwen4::Qwen4MtpState;

pub(in crate::serve) type SharedMtpPrefix = Option<(Qwen4MtpState, Array)>;

/// Maximum shareable CoW prefix checkpoints retained across slots (bounded memory; evicted by LRU).
const MAX_RADIX_ENTRIES: usize = 16;

/// Maximum speculative draft tokens verified in one `M = K + 1 <= 4` decode pass.
pub(in crate::serve) const MAX_DRAFT_TOKENS: usize = 3;

fn default_radix_max_bytes() -> usize {
    const MIN_CAP: usize = 64 << 20;
    const MAX_CAP: usize = 1 << 30;
    const FALLBACK: usize = 512 << 20;
    crate::device_info()
        .ok()
        .and_then(|d| d.physical_memory)
        .map_or(FALLBACK, |ram| {
            usize::try_from(ram / 32)
                .unwrap_or(MAX_CAP)
                .clamp(MIN_CAP, MAX_CAP)
        })
}

struct RadixEntry {
    tokens: Vec<u32>,
    prefix: KvSharedPrefix,
    mtp: SharedMtpPrefix,
    bytes: usize,
    last_used: u64,
}

/// Cross-slot LRU prefix cache of evaluated Copy-on-Write [`KvSharedPrefix`] checkpoints
/// (disabled when `num_slots <= 1`, and bounded by both `cap` and `max_bytes` so stale prefixes
/// never retain unbounded VRAM or force single-slot CoW forks).
pub(in crate::serve) struct RadixPrefixCache {
    entries: Vec<RadixEntry>,
    recent_prompts: std::collections::VecDeque<Vec<u32>>,
    cap: usize,
    max_bytes: usize,
    total_bytes: usize,
}

impl RadixPrefixCache {
    pub(in crate::serve) fn new(num_slots: usize) -> Self {
        let (cap, max_bytes) = if num_slots <= 1 {
            (0, 0)
        } else {
            (
                (num_slots.saturating_mul(4)).clamp(4, MAX_RADIX_ENTRIES),
                default_radix_max_bytes(),
            )
        };
        Self {
            entries: Vec::new(),
            recent_prompts: std::collections::VecDeque::new(),
            cap,
            max_bytes,
            total_bytes: 0,
        }
    }

    /// Record a completed prompt's token IDs (zero KV buffer retention) so cross-slot `best_lcp`
    /// can discover shared preambles without exporting a CoW `KvSharedPrefix` at `end == prompt_len`.
    pub(in crate::serve) fn record_prompt(&mut self, tokens: Vec<u32>) {
        if tokens.is_empty() || self.recent_prompts.iter().any(|p| *p == tokens) {
            return;
        }
        if self.recent_prompts.len() >= MAX_RADIX_ENTRIES {
            self.recent_prompts.pop_front();
        }
        self.recent_prompts.push_back(tokens);
    }

    /// Longest cached prefix `p` of `prompt_tokens` with `1 <= p.len() <= max_reuse`.
    pub(in crate::serve) fn lookup(
        &mut self,
        prompt_tokens: &[u32],
        max_reuse: usize,
        clock: u64,
    ) -> Option<(usize, KvSharedPrefix, SharedMtpPrefix)> {
        let mut best: Option<usize> = None;
        for (i, e) in self.entries.iter().enumerate() {
            let n = e.tokens.len();
            if n > 0
                && n <= max_reuse
                && prompt_tokens.starts_with(&e.tokens)
                && best.is_none_or(|bi| n > self.entries[bi].tokens.len())
            {
                best = Some(i);
            }
        }
        let idx = best?;
        self.entries[idx].last_used = clock;
        Some((
            self.entries[idx].tokens.len(),
            self.entries[idx].prefix.clone(),
            self.entries[idx].mtp.clone(),
        ))
    }

    /// Longest common prefix length (`>= min_len`, `<= max_reuse`) shared with any existing entry
    /// or recently completed prompt across slots.
    pub(in crate::serve) fn best_lcp(
        &self,
        prompt_tokens: &[u32],
        max_reuse: usize,
        min_len: usize,
    ) -> usize {
        self.entries
            .iter()
            .map(|e| e.tokens.as_slice())
            .chain(self.recent_prompts.iter().map(Vec::as_slice))
            .map(|toks| common_prefix_len(toks, prompt_tokens).min(max_reuse))
            .filter(|&l| l >= min_len)
            .max()
            .unwrap_or(0)
    }

    /// Insert or refresh an evaluated CoW prefix checkpoint for `tokens` when `num_slots > 1`
    /// and within the `max_bytes` memory cap.
    pub(in crate::serve) fn insert(
        &mut self,
        tokens: Vec<u32>,
        prefix: KvSharedPrefix,
        mtp: SharedMtpPrefix,
        clock: u64,
    ) {
        if tokens.is_empty() {
            return;
        }
        self.record_prompt(tokens.clone());
        if self.cap == 0 || self.max_bytes == 0 {
            return;
        }
        let mtp_bytes = mtp.as_ref().map_or(0, |(ms, hc)| ms.storage_bytes(hc));
        let entry_bytes = prefix.storage_bytes().saturating_add(mtp_bytes);
        if entry_bytes > self.max_bytes {
            return;
        }
        if let Some(pos) = self.entries.iter().position(|e| e.tokens == tokens) {
            let old = self.entries.swap_remove(pos);
            self.total_bytes = self.total_bytes.saturating_sub(old.bytes);
        }
        while !self.entries.is_empty()
            && (self.entries.len() >= self.cap
                || self.total_bytes.saturating_add(entry_bytes) > self.max_bytes)
        {
            let Some((evict_idx, _)) = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.last_used)
            else {
                break;
            };
            let removed = self.entries.swap_remove(evict_idx);
            self.total_bytes = self.total_bytes.saturating_sub(removed.bytes);
        }
        self.total_bytes = self.total_bytes.saturating_add(entry_bytes);
        self.entries.push(RadixEntry {
            tokens,
            prefix,
            mtp,
            bytes: entry_bytes,
            last_used: clock,
        });
    }
}

/// Prompt-Lookup Decoding (PLD): find the most recent N-gram (`n = 4, 3, 2`) in `history` matching
/// the trailing `n` tokens of `history`, and return up to `max_draft` (`<= 3`) continuation tokens
/// (excluding `stop_ids`).
pub(in crate::serve) fn propose_prompt_lookup(
    history: &[u32],
    stop_ids: &[u32],
    max_draft: usize,
) -> Vec<u32> {
    let k_max = max_draft.min(MAX_DRAFT_TOKENS);
    if k_max == 0 || history.len() < 4 {
        return Vec::new();
    }
    let search_start = history.len().saturating_sub(4096);
    let win = &history[search_start..];
    for ngram in (2..=4).rev() {
        if win.len() <= ngram + 1 {
            continue;
        }
        let needle = &win[win.len() - ngram..];
        let limit = win.len() - ngram;
        for pos in (0..limit - 1).rev() {
            if &win[pos..pos + ngram] == needle {
                let mut draft = Vec::with_capacity(k_max);
                for &tok in &win[pos + ngram..(pos + ngram + k_max).min(win.len())] {
                    if stop_ids.contains(&tok) {
                        break;
                    }
                    draft.push(tok);
                }
                if !draft.is_empty() {
                    return draft;
                }
                break;
            }
        }
    }
    Vec::new()
}
