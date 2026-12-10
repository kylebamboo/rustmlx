// Row-wise softmax and normalisations. Twin of crates/reference/src/norm.rs.
// One threadgroup per row of a row-major [rows, n] input starting at element x_off.
// All sums use the fixed tree (rx_tg_sum); contraction is off, so every * and + is a
// separate correctly rounded primitive exactly as written.

template <typename T>
[[kernel]] void softmax_rows(device const typename T::bits* x [[buffer(0)]],
                             device typename T::bits*       y [[buffer(1)]],
                             constant uint&                 n [[buffer(2)]],
                             constant uint&             x_off [[buffer(3)]],
                             uint row  [[threadgroup_position_in_grid]],
                             uint t    [[thread_position_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint sg   [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partial[RX_TG / RX_SIMD];
    device const typename T::bits* xr = x + x_off + ulong(row) * ulong(n);
    device typename T::bits* yr = y + ulong(row) * ulong(n);

    float m = -INFINITY;
    for (uint i = t; i < n; i += RX_TG) m = rx_max(m, rx_flush(T::load(xr[i])));
    m = rx_tg_max(m, partial, lane, sg);

    float s = 0.0f;
    for (uint i = t; i < n; i += RX_TG) s = s + rx_exp(T::load(xr[i]) - m);
    s = rx_tg_sum(s, partial, lane, sg);

    // exp recomputed (same inputs, same ops: identical value) rather than stored.
    for (uint i = t; i < n; i += RX_TG) yr[i] = T::store(rx_exp(T::load(xr[i]) - m) / s);
}

template <typename T>
[[kernel]] void rms_norm_rows(device const typename T::bits* x [[buffer(0)]],
                              device typename T::bits*       y [[buffer(1)]],
                              constant uint&                 n [[buffer(2)]],
                              constant uint&             x_off [[buffer(3)]],
                              device const typename T::bits* w [[buffer(4)]],
                              constant uint&             w_off [[buffer(5)]],
                              constant float&               nf [[buffer(6)]],
                              constant float&              eps [[buffer(7)]],
                              uint row  [[threadgroup_position_in_grid]],
                              uint t    [[thread_position_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint sg   [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partial[RX_TG / RX_SIMD];
    device const typename T::bits* xr = x + x_off + ulong(row) * ulong(n);
    device typename T::bits* yr = y + ulong(row) * ulong(n);

    float acc = 0.0f;
    for (uint i = t; i < n; i += RX_TG) { float v = T::load(xr[i]); acc = acc + v * v; }
    float ss = rx_tg_sum(acc, partial, lane, sg);
    float r = rsqrt(ss / nf + eps);
    for (uint i = t; i < n; i += RX_TG) yr[i] = T::store((T::load(xr[i]) * r) * T::load(w[w_off + i]));
}

template <typename T>
[[kernel]] void layer_norm_rows(device const typename T::bits* x [[buffer(0)]],
                                device typename T::bits*       y [[buffer(1)]],
                                constant uint&                 n [[buffer(2)]],
                                constant uint&             x_off [[buffer(3)]],
                                device const typename T::bits* w [[buffer(4)]],
                                constant uint&             w_off [[buffer(5)]],
                                constant float&               nf [[buffer(6)]],
                                constant float&              eps [[buffer(7)]],
                                device const typename T::bits* b [[buffer(8)]],
                                constant uint&             b_off [[buffer(9)]],
                                uint row  [[threadgroup_position_in_grid]],
                                uint t    [[thread_position_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint sg   [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partial[RX_TG / RX_SIMD];
    device const typename T::bits* xr = x + x_off + ulong(row) * ulong(n);
    device typename T::bits* yr = y + ulong(row) * ulong(n);

    float acc = 0.0f;
    for (uint i = t; i < n; i += RX_TG) acc = acc + T::load(xr[i]);
    float mu = rx_tg_sum(acc, partial, lane, sg) / nf;

    float acc2 = 0.0f;
    for (uint i = t; i < n; i += RX_TG) { float d = T::load(xr[i]) - mu; acc2 = acc2 + d * d; }
    float var = rx_tg_sum(acc2, partial, lane, sg) / nf;
    float r = rsqrt(var + eps);

    for (uint i = t; i < n; i += RX_TG) {
        yr[i] = T::store(((T::load(xr[i]) - mu) * r) * T::load(w[w_off + i]) + T::load(b[b_off + i]));
    }
}

#define RX_INST_NORM(TN, T)                                         \
    RX_INSTANTIATE("softmax_rows_" #TN, softmax_rows, T)            \
    RX_INSTANTIATE("rms_norm_rows_" #TN, rms_norm_rows, T)          \
    RX_INSTANTIATE("layer_norm_rows_" #TN, layer_norm_rows, T)

RX_INST_NORM(f32, RxF32)
RX_INST_NORM(f16, RxF16)
RX_INST_NORM(bf16, RxBF16)
