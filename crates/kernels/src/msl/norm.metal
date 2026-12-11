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

// RMSNorm body: the row's x bits come from `src(gi, first)` (gi = row-major element index;
// `first` marks the first of the two passes, the one a fused prologue writes its members in)
// and each stored output goes to `epi(gi, bits, at)`. The plain kernel and generated fused
// kernels (an elementwise prologue on x, an epilogue on y) share this body: the same ops in the
// same order, so fused == unfused bit for bit. `at(gi)` is this row's stored output at any index
// gi of the row, recomputed by the same expression (a fused RoPE reads its rotation partner).
#define RX_NORM_U 4
template <typename T>
inline typename T::bits rx_rms_norm_out(float v, float r, float g) { return T::store((v * r) * g); }

template <typename T, typename Src>
struct RxNormAt {
    thread const Src& src;
    device const typename T::bits* w;
    uint w_off;
    ulong base;
    float r;
    typename T::bits operator()(ulong gi) const thread {
        return rx_rms_norm_out<T>(T::load(src(gi, false)), r, T::load(w[w_off + uint(gi - base)]));
    }
};

template <typename T, typename Src, typename Epi>
inline void rx_rms_norm_rows_body(thread const Src& src, uint n, device const typename T::bits* w, uint w_off, float nf, float eps,
                                  RX_ROW_ARGS, thread const Epi& epi) {
    // each thread walks i = t, t + RX_TG, ... in order; RX_NORM_U elements' loads are issued
    // before their (in-order) arithmetic, so a long row is not one load latency per element
    const ulong base = ulong(row) * ulong(n);
    float acc = 0.0f;
    for (uint i0 = t; i0 < n; i0 += RX_TG * RX_NORM_U) {
        float v[RX_NORM_U];
        for (uint k = 0; k < RX_NORM_U; ++k) { uint i = i0 + k * RX_TG; v[k] = i < n ? T::load(src(base + i, true)) : 0.0f; }
        for (uint k = 0; k < RX_NORM_U; ++k) if (i0 + k * RX_TG < n) acc = acc + v[k] * v[k];
    }
    float ss = rx_tg_sum(acc, partial, lane, sg);
    float r = rsqrt(ss / nf + eps);
    const RxNormAt<T, Src> at{src, w, w_off, base, r};
    for (uint i0 = t; i0 < n; i0 += RX_TG * RX_NORM_U) {
        float v[RX_NORM_U], g[RX_NORM_U];
        for (uint k = 0; k < RX_NORM_U; ++k) {
            uint i = i0 + k * RX_TG;
            v[k] = i < n ? T::load(src(base + i, false)) : 0.0f;
            g[k] = i < n ? T::load(w[w_off + i]) : 0.0f;
        }
        for (uint k = 0; k < RX_NORM_U; ++k) if (i0 + k * RX_TG < n) epi(base + i0 + k * RX_TG, rx_rms_norm_out<T>(v[k], r, g[k]), at);
    }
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
                              RX_ROW_ATTRS) {
    threadgroup float partial[RX_TG / RX_SIMD];
    RxRowSrc<T> src{x + x_off};
    RxRowStoreEpi<T> epi{y};
    rx_rms_norm_rows_body<T>(src, n, w, w_off, nf, eps, row, t, lane, sg, partial, epi);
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
