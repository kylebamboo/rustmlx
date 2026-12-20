// Gathered GGUF matmul over packed block-quantised experts (docs/FP_CONTRACT.md "Mixture of
// experts", "Quantised matmul family"): y[t, j, :] = x[t, j, :] @ W[idx[t, j]]^T with W the
// repacked GGUF planes of an [E, N, K] tensor (QS [E*N, K/PER], META [E*N, ..]: expert e's
// rows are stored rows e*N .. e*N + N-1, or e*S .. e*S + N-1 for a weight viewed with an expert stride S rows). Every output is gguf_matmul's (f32 weights,
// 256-element segment chains, left fold, one rounding); only the schedule differs. The
// expert's rows are reached by a row offset c0 = e * N inside the GGUF word sources
// (RxQmvGguf, RxGgufTile), exactly as `gather_qmatvec` / `gather_qmatmul` offset the MLX
// planes. An index >= E gives a row of the canonical NaN. Buffers: x 0, QS 1, META 2, Y 4,
// params 5, idx 6 (decode) or bucket scratch 7 (prefill): fixed, whatever E.

// Stored rows between consecutive experts of a GGUF weight: `w_es` (set by the host from the weight's strides)
// when the weight is a view that skips rows (the gate or up half of a fused gate_up stack, [E, 2I, K] viewed as
// [E, I, K]), else the expert's own `own_rows` (0: contiguous).
static inline uint rx_gg_exp_rows(constant RxGatherParams& P, uint own_rows) {
    return P.w_es != 0 ? uint(P.w_es) : own_rows;
}

// Grid (ceil(N / 32), T * kk); 32 * nsg threads: qmatvec's schedule on the row's expert.
template <typename T, typename F>
[[kernel]] void gather_gguf_qmatvec(device const typename T::bits* A   [[buffer(0)]],
                                    device const uint*             QS  [[buffer(1)]],
                                    device const uint*             MT  [[buffer(2)]],
                                    device typename T::bits*       C   [[buffer(4)]],
                                    constant RxGatherParams&       P   [[buffer(5)]],
                                    device const uint*             idx [[buffer(6)]],
                                    uint3 tg [[threadgroup_position_in_grid]],
                                    uint3 lt [[thread_position_in_threadgroup]],
                                    uint3 tpg [[threads_per_threadgroup]]) {
    typedef RxGgufQmvDisp<T, F, false, RX_QMV_SG_MAX> Disp;
    threadgroup typename Disp::Smem sm;
    const uint r = tg.y, t = r / P.kk, j = r % P.kk, n0 = tg.x * 32u;
    const uint e = idx[P.idx_off + r];
    if (e >= P.e) { // uniform over the threadgroup
        if (lt.x < 32u && n0 + lt.x < P.n) C[ulong(r) * P.n + n0 + lt.x] = T::store(as_type<float>(CANONICAL_NAN_F32));
        return;
    }
    const long a_base = P.x_off + long(t) * P.x_ts + long(j) * P.x_js;
    const RxQmvGguf<T, F> src{QS, MT, P.k, e * rx_gg_exp_rows(P, P.n)}; // the host checks E * rows < 2^32
    float tot[1];
    Disp::template rows<1>(A, a_base, P.x_cs, &src, P.n, P.k, n0, lt.x, tpg.x / 32u, sm, tot);
    if (lt.x < 32u && n0 + lt.x < P.n) C[ulong(r) * P.n + n0 + lt.x] = T::store(tot[0]);
}

// Owned 0-ULP tanh_f32 and geglu_f32 matching `crate::gemma4::geglu` (docs/FP_CONTRACT_GEMMA4.md §1).
static inline float rx_moe_tanh_f32(float x) {
    const float a = fabs(x);
    const float z = x * x;
    float p = z * (-5.7049887e-3f) + 2.063909e-2f;
    p = p * z + (-5.3739716e-2f);
    p = p * z + 1.3331442e-1f;
    p = p * z + (-3.333328e-1f);
    const float poly = x + x * (z * p);
    const float e = rx_exp(a * (-2.0f));
    const float mag = (1.0f - e) / (1.0f + e);
    const float rat = (rx_flush(x) < 0.0f) ? (-mag) : mag;
    return (rx_flush(a) < 0.625f) ? poly : rat;
}

static inline float rx_geglu_f32(float g, float u) {
    const float x2 = g * g;
    const float poly = 1.0f + 0.044715f * x2;
    const float arg = (0.7978846f * g) * poly;
    const float one_plus_t = 1.0f + rx_moe_tanh_f32(arg);
    const float gelu = (0.5f * g) * one_plus_t;
    return gelu * u;
}

// Decode gate + up + SwiGLU (or GeGLU when P.aux == 1u) of the MoE layer in one dispatch: grid
// (ceil(N / 32), T * kk); 32 * nsg threads. The two qmatvec rows of the row's expert over one staged x (each its own
// segment chains and left fold, `rx_qmv_rows`), each fold stored to T, then `rx_swiglu_f32` or
// `rx_geglu_f32` on the stored values: equal bit for bit to the unfused ops. Buffers: x 0, gate QS 1,
// gate META 2, up QS 3, Y 4, params 5 (aux = bits of -1.0 for SwiGLU, or 1u for GeGLU), idx 6, up META 7.
template <typename T, typename F>
[[kernel]] void gather_gguf_qmatvec_swiglu(device const typename T::bits* A   [[buffer(0)]],
                                           device const uint*             GQ  [[buffer(1)]],
                                           device const uint*             GM  [[buffer(2)]],
                                           device const uint*             UQ  [[buffer(3)]],
                                           device typename T::bits*       C   [[buffer(4)]],
                                           constant RxGatherParams&       P   [[buffer(5)]],
                                           device const uint*             idx [[buffer(6)]],
                                           device const uint*             UM  [[buffer(7)]],
                                           uint3 tg [[threadgroup_position_in_grid]],
                                           uint3 lt [[thread_position_in_threadgroup]],
                                           uint3 tpg [[threads_per_threadgroup]]) {
    typedef RxGgufQmvDisp<T, F, false, RX_QMV_SG_MAX> Disp;
    threadgroup typename Disp::Smem sm;
    const uint r = tg.y, t = r / P.kk, j = r % P.kk, n0 = tg.x * 32u;
    const uint e = idx[P.idx_off + r];
    const bool out = lt.x < 32u && n0 + lt.x < P.n;
    if (e >= P.e) { // uniform over the threadgroup: swiglu(NaN, NaN) is the canonical NaN
        if (out) C[ulong(r) * P.n + n0 + lt.x] = T::store(as_type<float>(CANONICAL_NAN_F32));
        return;
    }
    const long a_base = P.x_off + long(t) * P.x_ts + long(j) * P.x_js;
    const RxQmvGguf<T, F> src[2] = {{GQ, GM, P.k, e * rx_gg_exp_rows(P, P.n)}, {UQ, UM, P.k, e * rx_gg_exp_rows(P, P.n)}};
    float tot[2];
    Disp::template rows<2>(A, a_base, P.x_cs, src, P.n, P.k, n0, lt.x, tpg.x / 32u, sm, tot);
    if (out) {
        const float g = T::load(T::store(tot[0])), u = T::load(T::store(tot[1]));
        const float y = (P.aux == 1u) ? rx_geglu_f32(g, u) : rx_swiglu_f32(g, u, as_type<float>(P.aux));
        C[ulong(r) * P.n + n0 + lt.x] = T::store(y);
    }
}

// Narrow 8-column/TG gathered GGUF matvec & gate+up+SwiGLU schedules (`4 * nsg` K-segments/round,
// `nsg <= 2` on host -> 4.5 KiB Smem): saturates all 80 GPU cores when `ceil(N / 32) * T * kk` is small.
template <typename T, typename F>
[[kernel]] void gather_gguf_qmatvec_n8(device const typename T::bits* A   [[buffer(0)]],
                                       device const uint*             QS  [[buffer(1)]],
                                       device const uint*             MT  [[buffer(2)]],
                                       device typename T::bits*       C   [[buffer(4)]],
                                       constant RxGatherParams&       P   [[buffer(5)]],
                                       device const uint*             idx [[buffer(6)]],
                                       uint3 tg [[threadgroup_position_in_grid]],
                                       uint3 lt [[thread_position_in_threadgroup]],
                                       uint3 tpg [[threads_per_threadgroup]]) {
    typedef RxGgufQmvDisp<T, F, true, 2u> Disp;
    threadgroup typename Disp::Smem sm;
    const uint r = tg.y, t = r / P.kk, j = r % P.kk, n0 = tg.x * 8u, col_l = lt.x & 7u;
    const uint e = idx[P.idx_off + r];
    if (e >= P.e) {
        if ((lt.x >> 3) == 0u && n0 + col_l < P.n) {
            C[ulong(r) * P.n + n0 + col_l] = T::store(as_type<float>(CANONICAL_NAN_F32));
        }
        return;
    }
    const long a_base = P.x_off + long(t) * P.x_ts + long(j) * P.x_js;
    const RxQmvGguf<T, F> src{QS, MT, P.k, e * rx_gg_exp_rows(P, P.n)};
    float tot[1];
    Disp::template rows<1>(A, a_base, P.x_cs, &src, P.n, P.k, n0, lt.x, tpg.x / 32u, sm, tot);
    if ((lt.x >> 3) == 0u && n0 + col_l < P.n) C[ulong(r) * P.n + n0 + col_l] = T::store(tot[0]);
}

template <typename T, typename F>
[[kernel]] void gather_gguf_qmatvec_swiglu_n8(device const typename T::bits* A   [[buffer(0)]],
                                              device const uint*             GQ  [[buffer(1)]],
                                              device const uint*             GM  [[buffer(2)]],
                                              device const uint*             UQ  [[buffer(3)]],
                                              device typename T::bits*       C   [[buffer(4)]],
                                              constant RxGatherParams&       P   [[buffer(5)]],
                                              device const uint*             idx [[buffer(6)]],
                                              device const uint*             UM  [[buffer(7)]],
                                              uint3 tg [[threadgroup_position_in_grid]],
                                              uint3 lt [[thread_position_in_threadgroup]],
                                              uint3 tpg [[threads_per_threadgroup]]) {
    typedef RxGgufQmvDisp<T, F, true, 2u> Disp;
    threadgroup typename Disp::Smem sm;
    const uint r = tg.y, t = r / P.kk, j = r % P.kk, n0 = tg.x * 8u, col_l = lt.x & 7u;
    const uint e = idx[P.idx_off + r];
    const bool out = (lt.x >> 3) == 0u && n0 + col_l < P.n;
    if (e >= P.e) {
        if (out) C[ulong(r) * P.n + n0 + col_l] = T::store(as_type<float>(CANONICAL_NAN_F32));
        return;
    }
    const long a_base = P.x_off + long(t) * P.x_ts + long(j) * P.x_js;
    const RxQmvGguf<T, F> src[2] = {{GQ, GM, P.k, e * rx_gg_exp_rows(P, P.n)}, {UQ, UM, P.k, e * rx_gg_exp_rows(P, P.n)}};
    float tot[2];
    Disp::template rows<2>(A, a_base, P.x_cs, src, P.n, P.k, n0, lt.x, tpg.x / 32u, sm, tot);
    if (out) {
        const float g = T::load(T::store(tot[0])), u = T::load(T::store(tot[1]));
        const float y = (P.aux == 1u) ? rx_geglu_f32(g, u) : rx_swiglu_f32(g, u, as_type<float>(P.aux));
        C[ulong(r) * P.n + n0 + col_l] = T::store(y);
    }
}

// Grid (ceil(N / BN), max_items); WX x WY threads. Item = (expert, up to BM rows), from
// `moe_bucket`: the tiled core with the gathered-row A loader and the dequantising GGUF B tile.
template <typename T, typename F, typename C, bool PF = false>
[[kernel]] void gather_gguf_qmatmul(device const typename T::bits* A  [[buffer(0)]],
                                    device const uint*             QS [[buffer(1)]],
                                    device const uint*             MT [[buffer(2)]],
                                    device typename T::bits*       Y  [[buffer(4)]],
                                    constant RxGatherParams&       P  [[buffer(5)]],
                                    device const uint*             sc [[buffer(7)]],
                                    uint3 tg [[threadgroup_position_in_grid]],
                                    uint3 lt [[thread_position_in_threadgroup]]) {
    threadgroup RxMmSmem<C> sm;
    uint e, len;
    device const uint* rows;
    if (!rx_gather_item<T, C>(sc, P, Y, tg, lt, e, rows, len)) return;
    RxGatherRowsTile<T, C, C::BM> la{A, rows, P, len};
    RxGgufTile<T, C, F> lb{QS, MT, P.n, P.k, e * rx_gg_exp_rows(P, P.n)};
    RxGatherEpi<T> epi{Y, rows, P.n};
    rx_mm_tiles<T, C, PF, RX_QSEG>(la, lb, len, P.n, P.k, 0, tg.x * C::BN, lt, sm, epi);
}

// Transposed gathered GGUF experts (`dx[r] = g[r] @ gguf_dequantize(W[idx[r]])`, SEG = 0):
// P.n = K_w (output columns), P.k = N_w (contraction length).
template <typename T, typename F, typename C>
[[kernel]] void gather_gguf_qmatmul_t(device const typename T::bits* A  [[buffer(0)]],
                                      device const uint*             QS [[buffer(1)]],
                                      device const uint*             MT [[buffer(2)]],
                                      device typename T::bits*       Y  [[buffer(4)]],
                                      constant RxGatherParams&       P  [[buffer(5)]],
                                      device const uint*             sc [[buffer(7)]],
                                      uint3 tg [[threadgroup_position_in_grid]],
                                      uint3 lt [[thread_position_in_threadgroup]]) {
    threadgroup RxMmSmem<C> sm;
    uint e, len;
    device const uint* rows;
    if (!rx_gather_item<T, C>(sc, P, Y, tg, lt, e, rows, len)) return;
    const uint n_rows = P.k, k_cols = P.n;
    RxGatherRowsTile<T, C, C::BM> la{A, rows, P, len};
    RxGgufTileT<T, C, F> lb{QS, MT, n_rows, k_cols, e * rx_gg_exp_rows(P, n_rows)};
    RxGatherEpi<T> epi{Y, rows, k_cols};
    rx_mm_tiles<T, C, false, 0>(la, lb, len, k_cols, n_rows, 0, tg.x * C::BN, lt, sm, epi);
}

#define RX_INST_GATHER_GGUF1(FN, F, TN, T)                                                                          \
    RX_INSTANTIATE("gather_gguf_qmatvec_" #FN "_" #TN, gather_gguf_qmatvec, T, F)                                   \
    RX_INSTANTIATE("gather_gguf_qmatvec_n8_" #FN "_" #TN, gather_gguf_qmatvec_n8, T, F)                             \
    RX_INSTANTIATE("gather_gguf_qmatvec_swiglu_" #FN "_" #TN, gather_gguf_qmatvec_swiglu, T, F)                     \
    RX_INSTANTIATE("gather_gguf_qmatvec_swiglu_n8_" #FN "_" #TN, gather_gguf_qmatvec_swiglu_n8, T, F)               \
    RX_INSTANTIATE("gather_gguf_qmatmul_" #FN "_" #TN, gather_gguf_qmatmul, T, F, RxMmSeg64, false)                 \
    RX_INSTANTIATE("gather_gguf_qmatmul_small_" #FN "_" #TN, gather_gguf_qmatmul, T, F, RxMmSmall, true)            \
    RX_INSTANTIATE("gather_gguf_qmatmul_t_" #FN "_" #TN, gather_gguf_qmatmul_t, T, F, RxMmBig)                      \
    RX_INSTANTIATE("gather_gguf_qmatmul_t_small_" #FN "_" #TN, gather_gguf_qmatmul_t, T, F, RxMmSmall)
#define RX_INST_GATHER_GGUF(FN, F)            \
    RX_INST_GATHER_GGUF1(FN, F, f32, RxF32)   \
    RX_INST_GATHER_GGUF1(FN, F, f16, RxF16)   \
    RX_INST_GATHER_GGUF1(FN, F, bf16, RxBF16)

RX_INST_GATHER_GGUF(q8_0, RxGgufQ8_0)
RX_INST_GATHER_GGUF(q4_k, RxGgufQ4K)
RX_INST_GATHER_GGUF(q6_k, RxGgufQ6K)
RX_INST_GATHER_GGUF(q5_k, RxGgufQ5K)
RX_INST_GATHER_GGUF(q3_k, RxGgufQ3K)
RX_INST_GATHER_GGUF(q2_k, RxGgufQ2K)
RX_INST_GATHER_GGUF(q4_0, RxGgufQ4_0)
RX_INST_GATHER_GGUF(q4_1, RxGgufQ4_1)
RX_INST_GATHER_GGUF(q5_0, RxGgufQ5L<false>)
RX_INST_GATHER_GGUF(q5_1, RxGgufQ5L<true>)
RX_INST_GATHER_GGUF(iq4_nl, RxGgufIQ4NL)
RX_INST_GATHER_GGUF(iq4_xs, RxGgufIQ4XS)
