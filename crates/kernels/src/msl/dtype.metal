// Storage dtypes. Every kernel computes in f32 (FP contract: "widen, compute, round"):
//   load(bits)  -> f32 value, exact for f16/bf16 (no arithmetic, raw bits preserved)
//   store(f32)  -> bits, round-to-nearest-even, NaN canonicalised
// Twin of crates/reference/src/dtype.rs.

static inline float rx_f16_to_f32(ushort h) {
    return canon(float(as_type<half>(h))); // widening is exact
}

// Bit-manipulation RNE (hardware bfloat() applies DAZ first; see FP_CONTRACT.md).
static inline ushort rx_f32_to_bf16(float x) {
    uint b = as_type<uint>(x);
    if ((b & 0x7fffffffu) > 0x7f800000u) return ushort(0x7fc0);
    uint lsb = (b >> 16) & 1u;
    return ushort((b + 0x7fffu + lsb) >> 16);
}

static inline float rx_bf16_to_f32(ushort h) {
    return canon(as_type<float>(uint(h) << 16));
}

struct RxF32 {
    typedef uint bits;
    static float load(uint b) { return as_type<float>(b); }
    static uint store(float x) { return as_type<uint>(canon(x)); }
};

struct RxF16 {
    typedef ushort bits;
    static float load(ushort b) { return float(as_type<half>(b)); }
    // hardware half() is exact RNE (fp_probe: hardware_conversions_match_measured_models)
    static ushort store(float x) { return isnan(x) ? ushort(0x7e00) : as_type<ushort>(half(x)); }
};

struct RxBF16 {
    typedef ushort bits;
    static float load(ushort b) { return as_type<float>(uint(b) << 16); }
    static ushort store(float x) { return rx_f32_to_bf16(x); }
};

// Explicit instantiation with a stable host name (the technique MLX uses). Libraries of
// generated kernels (RX_GENERATED) need the templates and helpers only, not the library's
// own instantiations: skipping them changes compile time, not code.
#ifdef RX_GENERATED
#define RX_INSTANTIATE(NAME, FUNC, ...)
#else
#define RX_INSTANTIATE(NAME, FUNC, ...) \
    template [[host_name(NAME)]] [[kernel]] decltype(FUNC<__VA_ARGS__>) FUNC<__VA_ARGS__>;
#endif
