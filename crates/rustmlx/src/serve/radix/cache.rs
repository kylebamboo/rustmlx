//! Cross-slot LRU Copy-on-Write [`KvSharedPrefix`] Radix Prefix Cache for `rustmlx serve`
//! (n-gram prompt lookup lives in `serve/spec.rs`).

use super::common_prefix_len;
use crate::Array;
use crate::kvcache::KvSharedPrefix;
use crate::mtp::MtpState;
use crate::serve::lora_set::AdapterSetKey;

/// MTP state of a prefix entry and the main model's hidden state at its last position. The hidden
/// state is absent for entries published without it (stateless learned prefixes) and for partial
/// (common-prefix) hits, whose MTP state is cut to the hit; `resume_mtp` re-derives it.
pub(in crate::serve) type SharedMtpPrefix = Option<(MtpState, Option<Array>)>;

/// Maximum shareable CoW prefix checkpoints retained across slots (bounded memory; evicted by LRU).
const MAX_RADIX_ENTRIES: usize = 16;

fn default_radix_max_bytes() -> usize {
    const MIN_CAP: usize = 128 << 20;
    const MAX_CAP: usize = 8 << 30;
    const FALLBACK: usize = 1 << 30;
    crate::device_info()
        .ok()
        .and_then(|d| d.physical_memory)
        .map_or(FALLBACK, |ram| {
            usize::try_from(ram / 8)
                .unwrap_or(MAX_CAP)
                .clamp(MIN_CAP, MAX_CAP)
        })
}

struct RadixEntry {
    tokens: Vec<u32>,
    /// LoRA adapter set the KV was computed under: entries only match requests of the same set.
    lora: AdapterSetKey,
    prefix: KvSharedPrefix,
    mtp: SharedMtpPrefix,
    last_used: u64,
}

/// Cross-slot LRU prefix cache of evaluated Copy-on-Write [`KvSharedPrefix`] checkpoints
/// (bounded by both `cap` and `max_bytes` of distinct physical `Storage` buffers so long-context
/// 14k–32k prompt anchors coexist with system/learned prefixes without retaining unbounded VRAM).
pub(in crate::serve) struct RadixPrefixCache {
    entries: Vec<RadixEntry>,
    recent_prompts: std::collections::VecDeque<Vec<u32>>,
    cap: usize,
    max_bytes: usize,
    total_bytes: usize,
    /// Entries published since the last drain, offered to the `--cache-disk` cache (`None`: off).
    spill: Option<Vec<crate::serve::disk_cache::SpillItem>>,
}

impl RadixPrefixCache {
    pub(in crate::serve) fn new(num_slots: usize) -> Self {
        let cap = (num_slots.max(1).saturating_mul(6)).clamp(6, MAX_RADIX_ENTRIES);
        let max_bytes = default_radix_max_bytes();
        Self {
            entries: Vec::new(),
            recent_prompts: std::collections::VecDeque::new(),
            cap,
            max_bytes,
            total_bytes: 0,
            spill: None,
        }
    }

    /// Record published entries for the disk prompt cache from now on.
    pub(in crate::serve) fn enable_spill(&mut self) {
        self.spill.get_or_insert_with(Vec::new);
    }

    /// Entries published since the last call (empty when spilling is off).
    pub(in crate::serve) fn take_spills(&mut self) -> Vec<crate::serve::disk_cache::SpillItem> {
        self.spill.as_mut().map(std::mem::take).unwrap_or_default()
    }

    /// Insert an entry loaded from the disk cache (not offered back to it).
    pub(in crate::serve) fn insert_from_disk(&mut self, tokens: Vec<u32>, prefix: KvSharedPrefix, mtp: SharedMtpPrefix, clock: u64) {
        let spill = self.spill.take();
        self.insert(tokens, prefix, mtp, clock, &AdapterSetKey::default());
        self.spill = spill;
    }

    fn distinct_entry_bytes(&self) -> usize {
        let mut seen = std::collections::HashSet::new();
        let mut total = 0usize;
        for e in &self.entries {
            total = total.saturating_add(e.prefix.add_unique_bytes(&mut seen));
            if let Some((ref ms, ref hc)) = e.mtp {
                total = total.saturating_add(ms.add_unique_bytes(hc.as_ref(), &mut seen));
            }
        }
        total
    }

    /// Record a completed prompt's token IDs (zero KV buffer retention) so cross-slot `best_lcp`
    /// can discover shared preambles without exporting a CoW `KvSharedPrefix` mid-prefill.
    pub(in crate::serve) fn record_prompt(&mut self, tokens: Vec<u32>) {
        if tokens.is_empty() || self.recent_prompts.iter().any(|p| *p == tokens) {
            return;
        }
        if self.recent_prompts.len() >= MAX_RADIX_ENTRIES {
            self.recent_prompts.pop_front();
        }
        self.recent_prompts.push_back(tokens);
    }

    fn entry_match_len(e: &RadixEntry, prompt_tokens: &[u32], max_reuse: usize) -> usize {
        let n = e.tokens.len();
        if n == 0 {
            return 0;
        }
        if e.prefix.has_recurrent_state() {
            if n <= max_reuse && prompt_tokens.starts_with(&e.tokens) {
                n
            } else {
                0
            }
        } else {
            common_prefix_len(&e.tokens, prompt_tokens).min(max_reuse)
        }
    }

    /// Release a stateless `RadixEntry` whose tokens match `exact_tokens` **only** when `cache`
    /// and this entry are the sole two holders (`Arc::strong_count == 2`) of every KV buffer.
    /// Avoids a full-KV CoW copy storm on 1-token warm retries (e.g. Gemma 4's 2.43 GiB KV)
    /// while leaving shared system prefixes (`exact_tokens != sys_anchor`) and multi-slot shared
    /// entries untouched; `publish_completed_anchors` re-inserts the entry when the request ends.
    pub(in crate::serve) fn release_exclusive_stateless_entry(
        &mut self,
        exact_tokens: &[u32],
        cache: &crate::nn::KvCache,
    ) -> bool {
        if exact_tokens.is_empty() || cache.has_recurrent_state() {
            return false;
        }
        let Some(idx) = self.entries.iter().position(|e| {
            e.tokens == exact_tokens && cache.shares_stateless_kv_exclusively_with(&e.prefix)
        }) else {
            return false;
        };
        self.entries.swap_remove(idx);
        self.total_bytes = self.distinct_entry_bytes();
        true
    }

    /// Length of the longest cached prefix `p` of `prompt_tokens` with `1 <= p.len() <= max_reuse`
    /// (read-only: does not update LRU timestamps).
    pub(in crate::serve) fn best_prefix_len(&self, prompt_tokens: &[u32], max_reuse: usize, lora: &AdapterSetKey) -> usize {
        self.entries
            .iter()
            .filter(|e| e.lora == *lora)
            .map(|e| Self::entry_match_len(e, prompt_tokens, max_reuse))
            .max()
            .unwrap_or(0)
    }

    /// Longest cached prefix `p` of `prompt_tokens` with `1 <= p.len() <= max_reuse`.
    pub(in crate::serve) fn lookup(
        &mut self,
        prompt_tokens: &[u32],
        max_reuse: usize,
        clock: u64,
        lora: &AdapterSetKey,
    ) -> Option<(usize, KvSharedPrefix, SharedMtpPrefix)> {
        let mut best: Option<(usize, usize)> = None;
        for (i, e) in self.entries.iter().enumerate().filter(|(_, e)| e.lora == *lora) {
            let m = Self::entry_match_len(e, prompt_tokens, max_reuse);
            if m > 0 && best.is_none_or(|(_, bm)| m > bm) {
                best = Some((i, m));
            }
        }
        let (idx, match_len) = best?;
        self.entries[idx].last_used = clock;
        let e = &self.entries[idx];
        if match_len == e.tokens.len() {
            Some((match_len, e.prefix.clone(), e.mtp.clone()))
        } else {
            let mtp = e.mtp.as_ref().map(|(ms, _)| {
                let mut ms = ms.clone();
                ms.truncate(match_len - 1);
                (ms, None)
            });
            Some((match_len, e.prefix.slice_stateless(match_len)?, mtp))
        }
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

    /// Insert or refresh an evaluated CoW prefix checkpoint for `tokens` within `max_bytes`
    /// of distinct `Storage` buffers.
    pub(in crate::serve) fn insert(
        &mut self,
        tokens: Vec<u32>,
        prefix: KvSharedPrefix,
        mtp: SharedMtpPrefix,
        clock: u64,
        lora: &AdapterSetKey,
    ) {
        if tokens.is_empty() {
            return;
        }
        self.record_prompt(tokens.clone());
        if self.cap == 0 || self.max_bytes == 0 {
            return;
        }
        let mut solo_seen = std::collections::HashSet::new();
        let mut entry_bytes = prefix.add_unique_bytes(&mut solo_seen);
        if let Some((ref ms, ref hc)) = mtp {
            entry_bytes = entry_bytes.saturating_add(ms.add_unique_bytes(hc.as_ref(), &mut solo_seen));
        }
        if entry_bytes > self.max_bytes {
            return;
        }
        if let Some(pos) = self.entries.iter().position(|e| e.tokens == tokens && e.lora == *lora) {
            self.entries.swap_remove(pos);
        }
        // Only base-model KV goes to the disk prompt cache (its files carry no adapter-set key).
        if let Some(sp) = self.spill.as_mut().filter(|_| lora.is_empty()) {
            sp.push((tokens.clone(), prefix.clone(), mtp.clone()));
        }
        self.entries.push(RadixEntry {
            tokens,
            lora: lora.clone(),
            prefix,
            mtp,
            last_used: clock,
        });
        self.total_bytes = self.distinct_entry_bytes();
        while self.entries.len() > 1
            && (self.entries.len() > self.cap || self.total_bytes > self.max_bytes)
        {
            let last_idx = self.entries.len() - 1;
            let Some((evict_idx, _)) = self.entries[..last_idx]
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.last_used)
            else {
                break;
            };
            self.entries.remove(evict_idx);
            self.total_bytes = self.distinct_entry_bytes();
        }
    }
}
