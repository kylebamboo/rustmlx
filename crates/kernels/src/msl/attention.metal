// Fused scaled dot-product attention. Twin of crates/reference/src/attention.rs: equal, op for
// op, to softmax((q @ k^T) * scale + mask) @ v built from the unfused kernels, including
// the dtype rounding of every intermediate (R = T::load(T::store(.))).
// One threadgroup (256 threads) per query row; q/k/v/o row-major [B, H(kv), T, D], D <= 256.
// Three passes over keys (max, sum, output) recompute scores: same inputs and ops -> same
// bits, so there is no context-length limit from threadgroup memory.

// Must match `kernels::AttnParams::to_bytes`.
struct RxAttnParams {
    uint b, h, hkv, tq, tk, d, offset, window, masked;
    float scale; // already rounded to the dtype on the host
};

template <typename T>
static inline float rx_round(float x) { return T::load(T::store(x)); }

template <typename T>
static inline float rx_attn_score(device const typename T::bits* q, device const typename T::bits* k,
                                  uint j, uint i, constant RxAttnParams& P) {
    float acc = 0.0f;
    for (uint dd = 0; dd < P.d; ++dd) acc = fma(T::load(q[dd]), T::load(k[ulong(j) * P.d + dd]), acc);
    float s = rx_round<T>(acc);
    s = rx_round<T>(s * P.scale);
    if (P.masked != 0) {
        uint pos = P.offset + i;
        bool vis = j <= pos && (P.window == 0 || pos - j < P.window);
        s = rx_round<T>(s + (vis ? 0.0f : -INFINITY));
    }
    return s;
}

template <typename T>
[[kernel]] void attention(device const typename T::bits* Q [[buffer(0)]],
                          device const typename T::bits* K [[buffer(1)]],
                          device const typename T::bits* V [[buffer(2)]],
                          device typename T::bits*       O [[buffer(3)]],
                          constant RxAttnParams&         P [[buffer(4)]],
                          uint row  [[threadgroup_position_in_grid]],
                          uint t    [[thread_position_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint sg   [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partial[RX_TG / RX_SIMD];
    threadgroup float pblk[RX_TG];
    const uint i = row % P.tq;
    const uint h = (row / P.tq) % P.h;
    const uint b = row / (P.tq * P.h);
    const uint hk = h / (P.h / P.hkv);
    device const typename T::bits* q = Q + ulong(row) * P.d;
    device const typename T::bits* k = K + (ulong(b) * P.hkv + hk) * ulong(P.tk) * P.d;
    device const typename T::bits* v = V + (ulong(b) * P.hkv + hk) * ulong(P.tk) * P.d;

    float m = -INFINITY;
    for (uint j = t; j < P.tk; j += RX_TG) m = rx_max(m, rx_flush(rx_attn_score<T>(q, k, j, i, P)));
    m = rx_tg_max(m, partial, lane, sg);

    float s = 0.0f;
    for (uint j = t; j < P.tk; j += RX_TG) s = s + rx_exp(rx_attn_score<T>(q, k, j, i, P) - m);
    s = rx_tg_sum(s, partial, lane, sg);

    float acc = 0.0f;
    for (uint j0 = 0; j0 < P.tk; j0 += RX_TG) {
        uint j = j0 + t;
        pblk[t] = j < P.tk ? rx_round<T>(rx_exp(rx_attn_score<T>(q, k, j, i, P) - m) / s) : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t < P.d) {
            uint jmax = min(RX_TG, P.tk - j0); // never fma against padding
            for (uint jj = 0; jj < jmax; ++jj) acc = fma(pblk[jj], T::load(v[ulong(j0 + jj) * P.d + t]), acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (t < P.d) O[ulong(row) * P.d + t] = T::store(acc);
}

RX_INSTANTIATE("attention_f32", attention, RxF32)
RX_INSTANTIATE("attention_f16", attention, RxF16)
RX_INSTANTIATE("attention_bf16", attention, RxBF16)

kernel void attn_params_size(device uint* y [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (i == 0) y[0] = uint(sizeof(RxAttnParams));
}
