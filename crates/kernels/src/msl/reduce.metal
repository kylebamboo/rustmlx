// Deterministic row reductions. Twin of crates/reference/src/reduce.rs.
// Fixed shape: 256 threads/threadgroup, 32-lane simdgroups, xor butterflies. No atomics.

constant constexpr uint RX_TG = 256;
constant constexpr uint RX_SIMD = 32;

static inline float rx_butterfly_sum(float v) {
    v = v + simd_shuffle_xor(v, 16);
    v = v + simd_shuffle_xor(v, 8);
    v = v + simd_shuffle_xor(v, 4);
    v = v + simd_shuffle_xor(v, 2);
    v = v + simd_shuffle_xor(v, 1);
    return v;
}

// One threadgroup per row. x is [rows, n] contiguous, y is [rows].
kernel void sum_rows_f32(device const float* x [[buffer(0)]],
                         device float*       y [[buffer(1)]],
                         constant uint&      n [[buffer(2)]],
                         uint row  [[threadgroup_position_in_grid]],
                         uint t    [[thread_position_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint sg   [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partial[RX_TG / RX_SIMD];
    device const float* xr = x + ulong(row) * ulong(n);

    float acc = 0.0f;
    for (uint i = t; i < n; i += RX_TG) {
        acc = acc + xr[i];
    }
    float v = rx_butterfly_sum(acc);
    if (lane == 0) partial[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float w = lane < (RX_TG / RX_SIMD) ? partial[lane] : 0.0f;
        w = rx_butterfly_sum(w);
        if (lane == 0) y[row] = canon(w);
    }
}
