// GGUF MXFP4 (ggml_type 39, OCP Microscaling FP4; 17 B / 32: E8M0 `e`, then 16 bytes of E2M1
// nibbles in the legacy Q4_0 order) over rustmlx's aligned planes. Twin of
// crates/reference/src/gguf.rs + gguf/mxfp4.rs.
//
// Concatenated after gguf.metal and gguf_moe.metal, instantiating both the dense GGUF family
// (RX_INST_GGUF) and the MoE gathered GGUF family (RX_INST_GATHER_GGUF).
//
//   MXFP4 (PER = 8; QS U32 [N, K/8]; META 16-bit [N, K/32] holding the raw `e` byte):
//     w = R(2^(e - 128) * kvalues_mxfp4[q])  (GGUF reference GGML_E8M0_TO_FP32_HALF), exact except
//     at the f32 range limits. As (kv * b) * a: a = 2^(e - 128), b = 1 for e >= 2; for e < 2 (a
//     subnormal scale, read as zero under DAZ) a = 2^(e - 64), b = 2^-64, both steps exact.

// GGUF reference kvalues_mxfp4: E2M1 {0, 0.5, 1, 1.5, 2, 3, 4, 6} with sign, doubled
constant char RX_MXFP4[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

// (a, b) of the E8M0 byte e (see above; f32 bits built exactly)
static inline RxGgufAB rx_mxfp4_scale(uint e) {
    return e < 2u ? RxGgufAB{as_type<float>((e + 63u) << 23), as_type<float>(63u << 23)}
                  : RxGgufAB{as_type<float>((e - 1u) << 23), 1.0f};
}

struct RxGgufMXFP4 {
    static constant constexpr uint PER = 8;
    typedef RxGgufAB Meta;
    static inline Meta none() { return Meta{0.0f, 0.0f}; }
    RX_GG_SEG_IS_META
    static inline Meta meta(device const uint* M, uint col, uint k, uint K) {
        device const ushort* e = (device const ushort*)M;
        return rx_mxfp4_scale(uint(e[ulong(col) * (K / 32u) + k / 32u]) & 0xffu);
    }
    static inline float deq(uint w, uint e, Meta m) {
        return (float(RX_MXFP4[(w >> (4u * e)) & 0xfu]) * m.b) * m.a;
    }
};

// NVFP4 (ggml_type 40; 36 B / 64): PER = 8; QS U32 [N, K/8] (E2M1 nibbles in element order); META U32 [N, K/16] =
// the f32 bits of ue4m3(d) * tensor scale per 16 weights (baked at repack): w = R(kvalues_mxfp4[q] * scale), exact
// but for the final f32 product of a small integer and the scale.
struct RxGgufNVFP4 {
    static constant constexpr uint PER = 8;
    typedef RxGgufAB Meta;
    static inline Meta none() { return Meta{0.0f, 0.0f}; }
    RX_GG_SEG_IS_META
    static inline Meta meta(device const uint* M, uint col, uint k, uint K) {
        return Meta{as_type<float>(M[ulong(col) * (K / 16u) + k / 16u]), 0.0f};
    }
    static inline float deq(uint w, uint e, Meta m) {
        return float(RX_MXFP4[(w >> (4u * e)) & 0xfu]) * m.a;
    }
};

RX_INST_GGUF(mxfp4, RxGgufMXFP4, f32, RxF32)
RX_INST_GGUF(mxfp4, RxGgufMXFP4, f16, RxF16)
RX_INST_GGUF(mxfp4, RxGgufMXFP4, bf16, RxBF16)

RX_INST_GATHER_GGUF(mxfp4, RxGgufMXFP4)

RX_INST_GGUF_SEG16(mxfp4, RxGgufMXFP4)

RX_INST_GGUF(nvfp4, RxGgufNVFP4, f32, RxF32)
RX_INST_GGUF(nvfp4, RxGgufNVFP4, f16, RxF16)
RX_INST_GGUF(nvfp4, RxGgufNVFP4, bf16, RxBF16)

RX_INST_GATHER_GGUF(nvfp4, RxGgufNVFP4)

RX_INST_GGUF_SEG16(nvfp4, RxGgufNVFP4)
