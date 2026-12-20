// Tier T1 GGUF MXFP4 policy (ggml_type 39) for simdgroup_matrix & coalesced QMV. Planes as
// `reference::gguf::repack`: QS U32 [N, K/8] (legacy nibble order), META 16-bit [N, K/32]
// holding the raw E8M0 byte; w = 2^(e - 128) * kvalues_mxfp4[q].
#ifndef RX_T1_GGUF_FP4_H
#define RX_T1_GGUF_FP4_H

constant float T1_MXFP4[16] = {
    0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 6.0f, 8.0f, 12.0f,
    0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -12.0f
};

struct T1GgufMXFP4 {
    static constant constexpr uint PER = 8;
    typedef T1GgufAB Meta;
    T1_GG_SEG_SAME
    static inline Meta seg(device const uint* M, ulong col, uint k, uint K) {
        device const ushort* p = (device const ushort*)M;
        const uint e = uint(p[ulong(col) * (K / 32u) + k / 32u]) & 0xffu;
        // a = 2^(e - 128), b = 1; e < 2 (subnormal scale): a = 2^(e - 64), b = 2^-64 (as gguf_fp4.metal)
        return e < 2u ? Meta{as_type<float>((e + 63u) << 23), as_type<float>(63u << 23)}
                      : Meta{as_type<float>((e - 1u) << 23), 1.0f};
    }
    T1_GG_SB_DEFAULT
    static inline float deq(uint w, uint e, Meta m) {
        return (T1_MXFP4[(w >> (4u * e)) & 0xfu] * m.b) * m.a;
    }
    // f32 product then one half rounding (the scale alone may lie outside the f16 range)
    T1_GG_DEQ_HALF4_DEFAULT
};

// NVFP4 (ggml_type 40): QS U32 [N, K/8] (E2M1 nibbles in element order), META U32 [N, K/16] = the f32 bits of
// ue4m3(d) * tensor scale per 16 weights (baked at repack); w = kvalues_mxfp4[q] * scale.
struct T1GgufNVFP4 {
    static constant constexpr uint PER = 8;
    typedef T1GgufAB Meta;
    T1_GG_SEG_SAME
    static inline Meta seg(device const uint* M, ulong col, uint k, uint K) {
        return Meta{as_type<float>(M[ulong(col) * (K / 16u) + k / 16u]), 0.0f};
    }
    T1_GG_SB_DEFAULT
    static inline float deq(uint w, uint e, Meta m) {
        return T1_MXFP4[(w >> (4u * e)) & 0xfu] * m.a;
    }
    T1_GG_DEQ_HALF4_DEFAULT
};

#endif // RX_T1_GGUF_FP4_H
