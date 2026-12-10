// Counter-based random numbers: Philox-4x32-10. Twin of crates/reference/src/random.rs.
// Integer-only (full 64-bit products via ulong, no mulhi), so exact by construction.

constant constexpr uint RX_PHILOX_M0 = 0xD2511F53u;
constant constexpr uint RX_PHILOX_M1 = 0xCD9E8D57u;
constant constexpr uint RX_PHILOX_W0 = 0x9E3779B9u;
constant constexpr uint RX_PHILOX_W1 = 0xBB67AE85u;

static inline uint4 rx_philox4x32_10(uint4 c, uint k0, uint k1) {
    for (uint r = 0; r < 10u; ++r) {
        if (r > 0u) {
            k0 += RX_PHILOX_W0;
            k1 += RX_PHILOX_W1;
        }
        const ulong p0 = ulong(RX_PHILOX_M0) * ulong(c.x);
        const ulong p1 = ulong(RX_PHILOX_M1) * ulong(c.z);
        c = uint4(uint(p1 >> 32) ^ c.y ^ k0, uint(p1), uint(p0 >> 32) ^ c.w ^ k1, uint(p0));
    }
    return c;
}

// u = (2*(b >> 9) + 1) * 2^-24: the odd integer is < 2^24 (exact conversion), the product
// with a power of two is exact. Stored as f32 bits.
static inline uint rx_uniform_bits(uint b) {
    return as_type<uint>(float(2u * (b >> 9) + 1u) * as_type<float>(0x33800000u));
}

// One thread per Philox block: elements 4b..4b+3 (row-major) get words 0..3 of
// philox((b, 0, 0, 0), key). UNIFORM maps each word to an f32 in (0, 1).
template <bool UNIFORM>
[[kernel]] void random_fill(device uint*    y  [[buffer(0)]],
                            constant uint&  k0 [[buffer(1)]],
                            constant uint&  k1 [[buffer(2)]],
                            constant uint&  n  [[buffer(3)]],
                            uint b [[thread_position_in_grid]]) {
    const ulong base = ulong(b) * 4ul;
    if (base >= ulong(n)) return;
    const uint4 w = rx_philox4x32_10(uint4(b, 0u, 0u, 0u), k0, k1);
    for (uint j = 0; j < 4u; ++j) {
        if (base + j < ulong(n)) y[base + j] = UNIFORM ? rx_uniform_bits(w[j]) : w[j];
    }
}
RX_INSTANTIATE("random_bits", random_fill, false)
RX_INSTANTIATE("random_uniform", random_fill, true)
