//! Unit tests for batch-adaptive MTP depth selection.

use super::{effective_batch_mtp_k, slot_batch_mtp_k};

#[test]
fn effective_batch_mtp_k_caps_single_and_disables_batched() {
    assert_eq!(effective_batch_mtp_k(0, 3), 3);
    assert_eq!(effective_batch_mtp_k(1, 0), 0);
    assert_eq!(effective_batch_mtp_k(1, 1), 1);
    assert_eq!(effective_batch_mtp_k(1, 3), 3);
    assert_eq!(effective_batch_mtp_k(1, 5), 3);
    assert_eq!(effective_batch_mtp_k(2, 3), 0);
    assert_eq!(effective_batch_mtp_k(4, 3), 0);
    assert_eq!(effective_batch_mtp_k(8, 3), 0);
    assert_eq!(effective_batch_mtp_k(4, 0), 0);
    assert_eq!(super::super::MAX_DECODE_BATCH, 16);
}

#[test]
fn adaptive_batch_mtp_tiers_by_grammar_and_rolling_acceptance() {
    assert_eq!(slot_batch_mtp_k(false, 0, None, 0, 3), 2);
    assert_eq!(slot_batch_mtp_k(false, 4, Some(0.90), 0, 3), 3);
    assert_eq!(slot_batch_mtp_k(false, 4, Some(0.70), 0, 3), 2);
    assert_eq!(slot_batch_mtp_k(false, 4, Some(0.40), 0, 3), 0);
    assert_eq!(slot_batch_mtp_k(true, 0, None, 0, 3), 3);
    assert_eq!(slot_batch_mtp_k(true, 8, Some(0.88), 0, 3), 3);
    assert_eq!(slot_batch_mtp_k(true, 8, Some(0.50), 0, 3), 2);
    assert_eq!(slot_batch_mtp_k(true, 8, Some(0.34), 0, 3), 0);
    assert_eq!(slot_batch_mtp_k(true, 8, None, 0, 3), 0);
    // Short burst of 3 consecutive 0/3 rejections after a 94% run must not kill MTP.
    let mut st = crate::qwen4::MtpRequestStats::default();
    for _ in 0..20 {
        st.record_step(3, 3);
    }
    for _ in 0..3 {
        st.record_step(3, 0);
    }
    assert!(slot_batch_mtp_k(true, st.draft_steps, st.rolling_accept_rate(), st.undrafted_tokens, 3) >= 2);
}

/// A backed-off batched slot (`K = 0` after a rejecting warmup) probes one token again every
/// `MTP_REPROBE_INTERVAL` undrafted tokens, and accepted probes bring drafting back.
#[test]
fn adaptive_batch_mtp_reprobes_after_backoff() {
    use crate::mtp::MTP_REPROBE_INTERVAL;
    for grammar in [false, true] {
        let mut st = crate::qwen4::MtpRequestStats::default();
        for _ in 0..20 {
            st.record_step(2, 0);
        }
        let k = |st: &crate::qwen4::MtpRequestStats| slot_batch_mtp_k(grammar, st.draft_steps, st.rolling_accept_rate(), st.undrafted_tokens, 3);
        assert_eq!(k(&st), 0, "backed off after a rejecting warmup (grammar={grammar})");
        for _ in 0..MTP_REPROBE_INTERVAL - 1 {
            st.note_undrafted_token();
            assert_eq!(k(&st), 0, "no probe before {MTP_REPROBE_INTERVAL} undrafted tokens");
        }
        st.note_undrafted_token();
        assert_eq!(k(&st), 1, "one-token probe after {MTP_REPROBE_INTERVAL} undrafted tokens (grammar={grammar})");
        // a rejected probe backs off again for another interval
        st.record_step(1, 0);
        assert_eq!(k(&st), 0);
        let (mut probes, mut drafted_tail) = (0, 0);
        for i in 0..(16 * MTP_REPROBE_INTERVAL) {
            match k(&st) {
                0 => st.note_undrafted_token(),
                d => {
                    probes += 1;
                    drafted_tail += usize::from(i >= 15 * MTP_REPROBE_INTERVAL);
                    st.record_step(d, d);
                }
            }
        }
        assert!(probes >= 2, "must keep probing (grammar={grammar})");
        assert!(k(&st) >= 1, "accepted probes must bring drafting back (grammar={grammar}): {st:?}");
        assert!(drafted_tail > 2, "recovered slot drafts every step again (grammar={grammar})");
    }
}
