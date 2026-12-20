//! Draft policy (greedy vs coupled stochastic), per-request MTP telemetry and the adaptive
//! single-slot draft depth with periodic re-probing.

/// Explicit policy controlling whether MTP drafting uses greedy argmax or coupled Philox sampling.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DraftPolicy {
    /// Always draft with greedy argmax (highest acceptance on low temperatures and tight grammars).
    Greedy,
    /// Always use coupled Philox sampling when `temperature > 0.0`.
    CoupledStochastic,
    /// Stay greedy at low temperature or under active grammar, and only enable coupled stochastic
    /// drafting when `temperature >= min_temp` and rolling acceptance rate stays `>= min_accept_rate`.
    Adaptive {
        min_temp: f32,
        min_accept_rate: f32,
        allow_under_grammar: bool,
    },
}

impl Default for DraftPolicy {
    fn default() -> Self {
        Self::Adaptive {
            min_temp: 0.5,
            min_accept_rate: 0.55,
            allow_under_grammar: false,
        }
    }
}

impl DraftPolicy {
    /// Decide whether a draft step should use coupled Philox stochastic sampling vs greedy argmax.
    pub fn use_stochastic(
        self,
        temperature: f32,
        grammar_active: bool,
        rolling_accept_rate: Option<f32>,
    ) -> bool {
        if !(temperature > 0.0 && temperature.is_finite()) {
            return false;
        }
        match self {
            Self::Greedy => false,
            Self::CoupledStochastic => true,
            Self::Adaptive { min_temp, min_accept_rate, allow_under_grammar } => {
                if temperature < min_temp || (grammar_active && !allow_under_grammar) {
                    return false;
                }
                rolling_accept_rate.is_none_or(|r| r >= min_accept_rate)
            }
        }
    }
}

/// Per-request speculative MTP & forced-run telemetry (always recorded even under greedy drafting).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MtpRequestStats {
    pub proposed: usize,
    pub accepted: usize,
    pub draft_steps: usize,
    pub forced_tokens: usize,
    pub rolling_accept_ema: Option<f32>,
    /// Tokens decoded without an MTP draft since the last verify step (drives the re-probe).
    pub undrafted_tokens: usize,
}

impl MtpRequestStats {
    pub fn record_step(&mut self, proposed: usize, accepted: usize) {
        self.draft_steps += 1;
        self.undrafted_tokens = 0;
        self.proposed += proposed;
        self.accepted += accepted;
        if proposed > 0 {
            let step_rate = accepted as f32 / proposed as f32;
            self.rolling_accept_ema = Some(match self.rolling_accept_ema {
                Some(prev) => 0.10 * step_rate + 0.90 * prev,
                None => step_rate,
            });
        }
    }

    /// Note one token decoded without an MTP draft (adaptive depth `0`, or another drafter).
    pub fn note_undrafted_token(&mut self) {
        self.undrafted_tokens = self.undrafted_tokens.saturating_add(1);
    }

    /// Draft depth for the next single-slot step (see [`adaptive_single_mtp_k`]).
    pub fn adaptive_k(&self, configured_k: usize) -> usize {
        adaptive_single_mtp_k(self.draft_steps, self.rolling_accept_rate(), self.undrafted_tokens, configured_k)
    }

    pub fn accept_rate(&self) -> Option<f32> {
        (self.proposed > 0).then_some(self.accepted as f32 / self.proposed as f32)
    }

    pub fn rolling_accept_rate(&self) -> Option<f32> {
        self.rolling_accept_ema.or_else(|| self.accept_rate())
    }

    /// Mean emitted tokens per verify step (`1 + accepted / draft_steps`), or `None` if no steps.
    pub fn mean_accept_len(&self) -> Option<f32> {
        (self.draft_steps > 0)
            .then_some(1.0 + (self.accepted as f32 / self.draft_steps as f32))
    }

    pub fn log_suffix(&self) -> String {
        if self.proposed == 0 && self.forced_tokens == 0 {
            return String::new();
        }
        let pct = self.accept_rate().map_or(0.0, |r| 100.0 * r);
        match self.mean_accept_len() {
            Some(avg) => format!(
                ", mtp={}/{} ({pct:.1}%, steps={}, forced={}) avg_len={avg:.2}",
                self.accepted, self.proposed, self.draft_steps, self.forced_tokens
            ),
            None => format!(
                ", mtp={}/{} ({pct:.1}%, steps={}, forced={})",
                self.accepted, self.proposed, self.draft_steps, self.forced_tokens
            ),
        }
    }
}

/// Tokens decoded without drafting before a backed-off request probes MTP again with one token.
pub const MTP_REPROBE_INTERVAL: usize = 32;

/// Adaptive single-slot MTP draft depth based on rolling EMA acceptance rate.
///
/// Runs a 16-step warmup at full `configured_k`, then dials down if acceptance drops sharply
/// (avoiding wasted verify FLOPs on high-temperature / out-of-distribution text while preserving
/// full speed whenever acceptance is healthy). Below `0.12` it stops drafting, but every
/// [`MTP_REPROBE_INTERVAL`] undrafted tokens it proposes one token again, so a request whose text
/// turns predictable later (code, quoted context, structured output) recovers its MTP speed.
#[inline]
pub fn adaptive_single_mtp_k(
    draft_steps: usize,
    accept_rate: Option<f32>,
    undrafted_tokens: usize,
    configured_k: usize,
) -> usize {
    if configured_k == 0 {
        return 0;
    }
    if draft_steps < 16 {
        return configured_k;
    }
    match accept_rate {
        Some(r) if r >= 0.45 => configured_k,
        Some(r) if r >= 0.25 => configured_k.min(2),
        Some(r) if r >= 0.12 => 1,
        Some(_) => usize::from(undrafted_tokens >= MTP_REPROBE_INTERVAL),
        None => configured_k,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adaptive_single_mtp_k_warmup_and_backoff() {
        assert_eq!(adaptive_single_mtp_k(0, None, 0, 3), 3);
        assert_eq!(adaptive_single_mtp_k(15, Some(0.05), 0, 3), 3);
        assert_eq!(adaptive_single_mtp_k(16, Some(0.60), 0, 3), 3);
        assert_eq!(adaptive_single_mtp_k(16, Some(0.30), 0, 3), 2);
        assert_eq!(adaptive_single_mtp_k(16, Some(0.15), 0, 3), 1);
        assert_eq!(adaptive_single_mtp_k(16, Some(0.05), 0, 3), 0);
        assert_eq!(adaptive_single_mtp_k(20, Some(0.90), 0, 0), 0);
    }

    /// A backed-off request probes again and recovers once its drafts are accepted.
    #[test]
    fn adaptive_single_mtp_k_reprobes_after_backoff() {
        let mut st = MtpRequestStats::default();
        for _ in 0..20 {
            st.record_step(3, 0);
        }
        assert_eq!(st.adaptive_k(3), 0, "backed off after a rejecting warmup");
        let mut probes = 0;
        for _ in 0..(8 * MTP_REPROBE_INTERVAL) {
            match st.adaptive_k(3) {
                0 => st.note_undrafted_token(),
                k => {
                    probes += 1;
                    st.record_step(k, k);
                }
            }
        }
        assert!(probes > 0, "must probe again after {MTP_REPROBE_INTERVAL} undrafted tokens");
        assert!(st.adaptive_k(3) >= 1, "accepted probes must bring drafting back: {st:?}");
    }

    #[test]
    fn mtp_request_stats_mean_accept_len_and_suffix() {
        let mut st = MtpRequestStats::default();
        assert_eq!(st.mean_accept_len(), None);
        assert!(st.log_suffix().is_empty());
        for _ in 0..4 {
            st.record_step(3, 2);
        }
        st.forced_tokens = 5;
        assert!((st.mean_accept_len().unwrap() - 3.0).abs() < 1e-6);
        let s = st.log_suffix();
        assert!(s.contains("mtp=8/12 (66.7%, steps=4, forced=5)"));
        assert!(s.contains("avg_len=3.00"));
    }
}
