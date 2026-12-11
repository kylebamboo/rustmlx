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

// log: line-for-line twin of reference::math::log_f32 (musl/fdlibm logf scheme).
constant constexpr float RX_LOG_LN2_HI = as_type<float>(0x3f317180u);
constant constexpr float RX_LOG_LN2_LO = as_type<float>(0x3717f7d1u);
constant constexpr float RX_LG1 = as_type<float>(0x3f2aaaaau);
constant constexpr float RX_LG2 = as_type<float>(0x3eccce13u);
constant constexpr float RX_LG3 = as_type<float>(0x3e91e9eeu);
constant constexpr float RX_LG4 = as_type<float>(0x3e789e26u);

static inline float rx_log(float x) {
    if (isnan(x)) return as_type<float>(CANONICAL_NAN_F32);
    uint xb = as_type<uint>(x);
    if ((xb & 0x7f800000u) == 0u) return -INFINITY; // ±0 and subnormals (DAZ)
    if ((xb & 0x80000000u) != 0u) return as_type<float>(CANONICAL_NAN_F32);
    if (x == INFINITY) return INFINITY;
    uint ix = xb + (0x3f800000u - 0x3f3504f3u);
    int k = int(ix >> 23) - 0x7f;
    float m = as_type<float>((ix & 0x007fffffu) + 0x3f3504f3u);
    float f = m - 1.0f;
    float s = f / (2.0f + f);
    float z = s * s;
    float w = z * z;
    float t1 = w * (RX_LG2 + w * RX_LG4);
    float t2 = z * (RX_LG1 + w * RX_LG3);
    float r = t2 + t1;
    float hfsq = (0.5f * f) * f;
    float dk = float(k);
    float a = s * (hfsq + r);
    float b = a + dk * RX_LOG_LN2_LO;
    float c = b - hfsq;
    float d = c + f;
    return d + dk * RX_LOG_LN2_HI;
}

// f16/bf16 conversions live in dtype.metal (loaded before this file).

// ---- elementwise kernels ----

#ifndef RX_GENERATED // library-only: generated (fused) kernels never call these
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

kernel void log_f32_bits_from_index(device uint*  y    [[buffer(0)]],
                                    constant uint& base [[buffer(1)]],
                                    constant uint& n    [[buffer(2)]],
                                    uint i [[thread_position_in_grid]]) {
    if (i < n) y[i] = as_type<uint>(rx_log(as_type<float>(base + i)));
}

kernel void log_f16(device const ushort* x [[buffer(0)]],
                    device ushort*       y [[buffer(1)]],
                    constant uint&       n [[buffer(2)]],
                    uint i [[thread_position_in_grid]]) {
    if (i < n) {
        float r = rx_log(rx_f16_to_f32(x[i]));
        y[i] = isnan(r) ? ushort(0x7e00) : as_type<ushort>(half(r));
    }
}

kernel void log_bf16(device const ushort* x [[buffer(0)]],
                     device ushort*       y [[buffer(1)]],
                     constant uint&       n [[buffer(2)]],
                     uint i [[thread_position_in_grid]]) {
    if (i < n) y[i] = rx_f32_to_bf16(rx_log(rx_bf16_to_f32(x[i])));
}
#endif
