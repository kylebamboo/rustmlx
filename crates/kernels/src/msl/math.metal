// Owned transcendentals. Line-for-line twin of crates/reference/src/math.rs.
// Never use metal::exp / precise::exp: their results are not specified bit-exactly
// and may change across GPU generations and OS releases.

constant constexpr float RX_LOG2E  = as_type<float>(0x3fb8aa3bu);
constant constexpr float RX_LN2_HI = as_type<float>(0x3f317200u);
constant constexpr float RX_LN2_LO = as_type<float>(0x35bfbe8eu);
constant constexpr float RX_C2 = 0.5f;
constant constexpr float RX_C3 = as_type<float>(0x3e2aaaabu);
constant constexpr float RX_C4 = as_type<float>(0x3d2aaaabu);
constant constexpr float RX_C5 = as_type<float>(0x3c088889u);
constant constexpr float RX_C6 = as_type<float>(0x3ab60b61u);
constant constexpr float RX_C7 = as_type<float>(0x39500d01u);

static inline float rx_pow2i(int k) {
    return as_type<float>(uint(k + 127) << 23);
}

static inline float rx_exp(float x) {
    if (isnan(x)) return as_type<float>(CANONICAL_NAN_F32);
    if (x > 89.0f) return INFINITY;
    if (x < -104.0f) return 0.0f;
    float k = rint(x * RX_LOG2E);
    float r = fma(-k, RX_LN2_HI, x);
    r = fma(-k, RX_LN2_LO, r);
    float p = RX_C7;
    p = fma(p, r, RX_C6);
    p = fma(p, r, RX_C5);
    p = fma(p, r, RX_C4);
    p = fma(p, r, RX_C3);
    p = fma(p, r, RX_C2);
    p = fma(p, r, 1.0f);
    p = fma(p, r, 1.0f);
    int ki = int(k);
    int k1 = ki >> 1;
    int k2 = ki - k1;
    return (p * rx_pow2i(k1)) * rx_pow2i(k2);
}

// ---- f16 / bf16 conversions (manual RNE: twin of reference/src/fp.rs) ----

static inline float rx_f16_to_f32(ushort h) {
    float f = float(as_type<half>(h)); // widening is exact
    return canon(f);
}

static inline ushort rx_f32_to_bf16(float x) {
    uint b = as_type<uint>(x);
    if ((b & 0x7fffffffu) > 0x7f800000u) return ushort(0x7fc0);
    uint lsb = (b >> 16) & 1u;
    return ushort((b + 0x7fffu + lsb) >> 16);
}

static inline float rx_bf16_to_f32(ushort h) {
    return canon(as_type<float>(uint(h) << 16));
}

// ---- elementwise kernels ----

kernel void exp_f32(device const float* x [[buffer(0)]],
                    device float*       y [[buffer(1)]],
                    constant uint&      n [[buffer(2)]],
                    uint i [[thread_position_in_grid]]) {
    if (i < n) y[i] = rx_exp(x[i]);
}

// Exhaustive driver: input bit pattern is generated from the thread index, so no
// input buffer is needed. y[i] = bits(exp(from_bits(base + i))).
kernel void exp_f32_bits_from_index(device uint*  y    [[buffer(0)]],
                                    constant uint& base [[buffer(1)]],
                                    constant uint& n    [[buffer(2)]],
                                    uint i [[thread_position_in_grid]]) {
    if (i < n) y[i] = as_type<uint>(rx_exp(as_type<float>(base + i)));
}

// f16 in -> exp in f32 -> f16 out (hardware f32->f16 conversion; contract requires RNE)
kernel void exp_f16(device const ushort* x [[buffer(0)]],
                    device ushort*       y [[buffer(1)]],
                    constant uint&       n [[buffer(2)]],
                    uint i [[thread_position_in_grid]]) {
    if (i < n) {
        float r = rx_exp(rx_f16_to_f32(x[i]));
        y[i] = isnan(r) ? ushort(0x7e00) : as_type<ushort>(half(r));
    }
}

kernel void exp_bf16(device const ushort* x [[buffer(0)]],
                     device ushort*       y [[buffer(1)]],
                     constant uint&       n [[buffer(2)]],
                     uint i [[thread_position_in_grid]]) {
    if (i < n) y[i] = rx_f32_to_bf16(rx_exp(rx_bf16_to_f32(x[i])));
}
