//! Unit tests locking decode-vs-prefill sequence-length dispatch thresholds across all hybrid
//! mixers and T1 GEMM/attention paths so future edits cannot silently widen a decode-oriented
//! kernel into large prefill chunks.

use super::fast_attn::{T1_DECODE_SPLITK_MAX_TQ, T1_FLASH_MIN_TQ};
use super::fast_quant::T1_GGUF_MIN_M;
use super::params::{
    ATTN_DECODE_MAX_TQ, GDN_FUSED_MAX_T, T1_DECODE_SPLITK_MIN_TK, T1_GEMM_MIN_M,
    T1_GEMM_MM64_MIN_M, T1_GGUF_ACT_MAX_ROWS, use_gdn_fused_decode, use_t1_flash_decode,
    use_t1_flash_prefill, use_t1_gemm, use_t1_gemm_mm64, use_t1_mla_prefill,
};

#[test]
fn gdn_fused_decode_threshold_locked_to_decode_and_mtp_verify() {
    assert_eq!(GDN_FUSED_MAX_T, 8);
    assert!(!use_gdn_fused_decode(1, 0));
    assert!(use_gdn_fused_decode(1, 1));
    assert!(use_gdn_fused_decode(1, 4));
    assert!(use_gdn_fused_decode(1, 8));
    // Prefill lengths MUST NOT take the decode-oriented GdnPreT1/GdnPostNormT1 path.
    for t in [9usize, 16, 64, 512, 2048] {
        assert!(!use_gdn_fused_decode(1, t), "GDN fused decode must reject prefill t={t}");
    }
    assert!(!use_gdn_fused_decode(2, 1));
}

#[test]
fn attention_and_mla_decode_prefill_thresholds_disjoint_and_locked() {
    assert_eq!(ATTN_DECODE_MAX_TQ, 4);
    assert_eq!(T1_DECODE_SPLITK_MAX_TQ, ATTN_DECODE_MAX_TQ);
    assert_eq!(T1_DECODE_SPLITK_MIN_TK, 256);
    assert_eq!(T1_FLASH_MIN_TQ, 16);

    assert!(use_t1_flash_decode(1, 256, false));
    assert!(use_t1_flash_decode(4, 512, false));
    assert!(!use_t1_flash_decode(1, 128, false));
    assert!(use_t1_flash_decode(1, 64, true));
    assert!(!use_t1_flash_decode(5, 1024, false));

    for tq in [1usize, 4, 8, 15] {
        assert!(!use_t1_flash_prefill(tq));
        assert!(!use_t1_mla_prefill(tq, 576));
    }
    for tq in [16usize, 64, 512, 2048] {
        assert!(!use_t1_flash_decode(tq, 2048, false));
        assert!(use_t1_flash_prefill(tq));
        assert!(use_t1_mla_prefill(tq, 576));
    }
    assert!(!use_t1_mla_prefill(64, 640));
}

#[test]
fn t1_gemm_and_act_thresholds_locked() {
    assert_eq!(T1_GEMM_MIN_M, 8);
    assert_eq!(T1_GGUF_MIN_M, T1_GEMM_MIN_M);
    assert_eq!(T1_GEMM_MM64_MIN_M, 32);
    assert_eq!(T1_GGUF_ACT_MAX_ROWS, 16);

    for m in [1u32, 4, 7] {
        assert!(!use_t1_gemm(m));
        assert!(!use_t1_gemm_mm64(m));
    }
    for m in [8u32, 16, 31] {
        assert!(use_t1_gemm(m));
        assert!(!use_t1_gemm_mm64(m));
    }
    for m in [32u32, 64, 512] {
        assert!(use_t1_gemm(m));
        assert!(use_t1_gemm_mm64(m));
    }
}
