// Tier T1 GGUF Q1_0 (ggml_type 41), Q2_0 (42) and PTQ1_0 (143) policies for simdgroup_matrix GEMM & coalesced QMV:
// the TQ planes of `reference::gguf::repack` (QS U32 [N, K/16] of 2-bit codes c in element order, META 16-bit d
// [N, K/BLK]); w = (c - 1) * d, Q1_0's codes being 0 and 2 (w = -d, +d).
#ifndef RX_T1_GGUF_LOWBIT_H
#define RX_T1_GGUF_LOWBIT_H

template <uint BLK, uint TAG>
struct T1GgufLowBit {
    static constant constexpr uint PER = 16;
    typedef T1GgufAB Meta;
    T1_GG_SEG_SAME
    static inline Meta seg(device const uint* M, ulong col, uint k, uint K) {
        device const ushort* d = (device const ushort*)M;
        return Meta{float(as_type<half>(d[ulong(col) * (K / BLK) + k / BLK])), 0.0f};
    }
    T1_GG_SB_DEFAULT
    static inline float deq(uint w, uint e, Meta m) {
        return float(int((w >> (2u * e)) & 3u) - 1) * m.a;
    }
    T1_GG_DEQ_HALF4_DEFAULT
};

typedef T1GgufLowBit<128, 1> T1GgufQ1_0;
typedef T1GgufLowBit<64, 2> T1GgufQ2_0;
typedef T1GgufLowBit<128, 3> T1GgufPTQ1_0;

#endif // RX_T1_GGUF_LOWBIT_H
