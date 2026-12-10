// Deterministic row reductions. Twin of crates/reference/src/reduce.rs.
// Fixed shape: 256 threads/threadgroup, 32-lane simdgroups, xor butterflies. No atomics.
// Accumulation is always f32 (inputs widened exactly); the result is stored as T.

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

// Row-sum tree shared by every kernel that needs one (sum, mean, norms, softmax).
// Every thread of the threadgroup must call it; all threads receive the result.
static inline float rx_tg_sum(float acc, threadgroup float* partial, uint lane, uint sg) {
    float v = rx_butterfly_sum(acc);
    if (lane == 0) partial[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float w = lane < (RX_TG / RX_SIMD) ? partial[lane] : 0.0f;
    w = rx_butterfly_sum(w);
    threadgroup_barrier(mem_flags::mem_threadgroup); // partial may be reused by the caller
    return w;
}

// One threadgroup per row. x is [rows, n] row-major starting at element x_off; y is [rows].
template <typename T>
[[kernel]] void sum_rows(device const typename T::bits* x [[buffer(0)]],
                         device typename T::bits*       y [[buffer(1)]],
                         constant uint&                 n [[buffer(2)]],
                         constant uint&             x_off [[buffer(3)]],
                         uint row  [[threadgroup_position_in_grid]],
                         uint t    [[thread_position_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint sg   [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partial[RX_TG / RX_SIMD];
    device const typename T::bits* xr = x + x_off + ulong(row) * ulong(n);
    float acc = 0.0f;
    for (uint i = t; i < n; i += RX_TG) {
        acc = acc + T::load(xr[i]);
    }
    float w = rx_tg_sum(acc, partial, lane, sg);
    if (t == 0) y[row] = T::store(w);
}

RX_INSTANTIATE("sum_rows_f32", sum_rows, RxF32)
RX_INSTANTIATE("sum_rows_f16", sum_rows, RxF16)
RX_INSTANTIATE("sum_rows_bf16", sum_rows, RxBF16)
