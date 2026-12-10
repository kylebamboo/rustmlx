// Fused scaled dot-product attention. Twin of crates/reference/src/attention.rs: equal, op for
// op, to softmax((q @ k^T) * scale + mask) @ v built from the unfused kernels, including
// the dtype rounding of every intermediate (R = T::load(T::store(.))).
// One threadgroup (256 threads) per query row; q/o row-major [B, H, Tq, D]; k/v [B, Hkv, Tk, D]
// with rows contiguous and heads kv_hs elements apart (views of a cache buffer); D <= 256.
// Three passes over keys (max, sum, output) recompute scores: same inputs and ops -> same
// bits, so there is no context-length limit from threadgroup memory.

// Must match `kernels::AttnParams::to_bytes`.
struct RxAttnParams {
    uint b, h, hkv, tq, tk, d, offset, window, masked;
    float scale; // already rounded to the dtype on the host
    uint kv_hs;  // elements between KV heads (>= tk * d: K/V may be views of a cache buffer)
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
    device const typename T::bits* k = K + (ulong(b) * P.hkv + hk) * ulong(P.kv_hs);
    device const typename T::bits* v = V + (ulong(b) * P.hkv + hk) * ulong(P.kv_hs);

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

// ---------------------------------------------------------------------------------------
// Decode schedule (few query rows): the same computation as `attention` in three stages,
// with the dtype-rounded scores and probabilities stored as dtype bits in a scratch
// buffer [rows, Tk]. Storing an already-rounded value is exact, and every stage repeats
// the fused kernel's ops in the same order, so the result is bit-identical; only the
// parallelism differs: scores use rows * Tk threads instead of one threadgroup per row,
// and P @ V one serial chain per output element.

// Stage 1: S[row, j] = score (the full rounding sequence of rx_attn_score). One thread per
// (key, query row): Tk * rows-way parallel. (Sharing each key across a GQA group's rows in
// one thread was measured slower: parallelism matters more than the repeated reads, which
// the cache absorbs.) Grid (Tk, rows).
template <typename T>
[[kernel]] void attn_scores(device const typename T::bits* Q [[buffer(0)]],
                            device const typename T::bits* K [[buffer(1)]],
                            device typename T::bits*       S [[buffer(2)]],
                            constant RxAttnParams&         P [[buffer(3)]],
                            uint3 gid [[thread_position_in_grid]],
                            uint3 lt  [[thread_position_in_threadgroup]],
                            uint3 tpg [[threads_per_threadgroup]]) {
    threadgroup typename T::bits qs[256];
    const uint j = gid.x, row = gid.y;
    for (uint dd = lt.x; dd < P.d; dd += tpg.x) qs[dd] = Q[ulong(row) * P.d + dd];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (j >= P.tk) return;
    const uint i = row % P.tq, h = (row / P.tq) % P.h, b = row / (P.tq * P.h);
    const uint hk = h / (P.h / P.hkv);
    device const typename T::bits* k = K + (ulong(b) * P.hkv + hk) * ulong(P.kv_hs) + ulong(j) * P.d;
    float acc = 0.0f;
    for (uint dd = 0; dd < P.d; ++dd) acc = fma(T::load(qs[dd]), T::load(k[dd]), acc);
    float s = rx_round<T>(acc);
    s = rx_round<T>(s * P.scale);
    if (P.masked != 0) {
        uint pos = P.offset + i;
        bool vis = j <= pos && (P.window == 0 || pos - j < P.window);
        s = rx_round<T>(s + (vis ? 0.0f : -INFINITY));
    }
    S[ulong(row) * P.tk + j] = T::store(s);
}

// Stage 2: per row, the fused kernel's max and sum (same per-thread strided order, same
// tree), then S[row, j] <- R(exp(s - m) / sum) in place. One threadgroup (RX_TG) per row.
template <typename T>
[[kernel]] void attn_softmax(device typename T::bits* S [[buffer(0)]],
                             constant RxAttnParams&   P [[buffer(1)]],
                             uint row  [[threadgroup_position_in_grid]],
                             uint t    [[thread_position_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint sg   [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partial[RX_TG / RX_SIMD];
    device typename T::bits* s_row = S + ulong(row) * P.tk;
    float m = -INFINITY;
    for (uint j = t; j < P.tk; j += RX_TG) m = rx_max(m, rx_flush(T::load(s_row[j])));
    m = rx_tg_max(m, partial, lane, sg);
    float s = 0.0f;
    for (uint j = t; j < P.tk; j += RX_TG) s = s + rx_exp(T::load(s_row[j]) - m);
    s = rx_tg_sum(s, partial, lane, sg);
    for (uint j = t; j < P.tk; j += RX_TG) s_row[j] = T::store(rx_exp(T::load(s_row[j]) - m) / s);
}

// Stage 3: O[row, dd] = chain over j of fma(p_j, v[j, dd], acc), j order as in the fused
// kernel. One thread per (row, dd). Few rows means few chains, each Tk long and bound by
// memory round trips, so each step issues RX_PV_U key loads before the FMAs that use them.
// Grid (d, rows).
#define RX_PV_U 32 // measured on M3 Ultra: 16 / 32 / 64 -> 536 / 473 / 1330 us at 8k keys (64 spills)
template <typename T>
[[kernel]] void attn_pv(device const typename T::bits* S [[buffer(0)]],
                        device const typename T::bits* V [[buffer(1)]],
                        device typename T::bits*       O [[buffer(2)]],
                        constant RxAttnParams&         P [[buffer(3)]],
                        uint3 gid [[thread_position_in_grid]]) {
    const uint dd = gid.x, row = gid.y;
    if (dd >= P.d) return;
    const uint h = (row / P.tq) % P.h, b = row / (P.tq * P.h);
    const uint hk = h / (P.h / P.hkv);
    device const typename T::bits* p = S + ulong(row) * P.tk;
    device const typename T::bits* v = V + (ulong(b) * P.hkv + hk) * ulong(P.kv_hs) + dd;
    float acc = 0.0f;
    uint j = 0;
    for (; j + RX_PV_U <= P.tk; j += RX_PV_U) {
        float pv[RX_PV_U], vv[RX_PV_U];
        for (uint u = 0; u < RX_PV_U; ++u) {
            pv[u] = T::load(p[j + u]);
            vv[u] = T::load(v[ulong(j + u) * P.d]);
        }
        for (uint u = 0; u < RX_PV_U; ++u) acc = fma(pv[u], vv[u], acc);
    }
    for (; j < P.tk; ++j) acc = fma(T::load(p[j]), T::load(v[ulong(j) * P.d]), acc);
    O[ulong(row) * P.d + dd] = T::store(acc);
}

#define RX_INST_ATTN_DECODE(TN, T)                       \
    RX_INSTANTIATE("attn_scores_" #TN, attn_scores, T)   \
    RX_INSTANTIATE("attn_softmax_" #TN, attn_softmax, T) \
    RX_INSTANTIATE("attn_pv_" #TN, attn_pv, T)
RX_INST_ATTN_DECODE(f32, RxF32)
RX_INST_ATTN_DECODE(f16, RxF16)
RX_INST_ATTN_DECODE(bf16, RxBF16)

kernel void attn_params_size(device uint* y [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (i == 0) y[0] = uint(sizeof(RxAttnParams));
}
