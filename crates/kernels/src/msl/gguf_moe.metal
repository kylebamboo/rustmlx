// Gathered GGUF matmul over packed block-quantised experts (docs/FP_CONTRACT.md "Mixture of
// experts", "Quantised matmul family"): y[t, j, :] = x[t, j, :] @ W[idx[t, j]]^T with W the
// repacked GGUF planes of an [E, N, K] tensor (QS [E*N, K/PER], META [E*N, ..]: expert e's
// rows are stored rows e*N .. e*N + N-1). Every output is gguf_matmul's (f32 weights,
// 256-element segment chains, left fold, one rounding); only the schedule differs. The
// expert's rows are reached by a row offset c0 = e * N inside the GGUF word sources
// (RxQmvGguf, RxGgufTile), exactly as `gather_qmatvec` / `gather_qmatmul` offset the MLX
// planes. An index >= E gives a row of the canonical NaN. Buffers: x 0, QS 1, META 2, Y 4,
// params 5, idx 6 (decode) or bucket scratch 7 (prefill): fixed, whatever E.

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
    threadgroup RxQmvSmem<typename T::bits> sm;
    const uint r = tg.y, t = r / P.kk, j = r % P.kk, n0 = tg.x * 32u;
    const uint e = idx[P.idx_off + r];
    if (e >= P.e) { // uniform over the threadgroup
        if (lt.x < 32u && n0 + lt.x < P.n) C[ulong(r) * P.n + n0 + lt.x] = T::store(as_type<float>(CANONICAL_NAN_F32));
        return;
    }
    const long a_base = P.x_off + long(t) * P.x_ts + long(j) * P.x_js;
    const RxQmvGguf<T, F> src{QS, MT, P.k, e * P.n}; // the host checks E * N < 2^32
    rx_qmv_row<T>(A, a_base, P.x_cs, src, P.n, P.k, C, ulong(r) * P.n, n0, lt.x, tpg.x / 32u, sm);
}

// Grid (ceil(N / BN), max_items); WX x WY threads. Item = (expert, up to BM rows), from
// `moe_bucket`: the tiled core with the gathered-row A loader and the dequantising GGUF B tile.
template <typename T, typename F, typename C>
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
    RxGgufTile<T, C, F> lb{QS, MT, P.n, P.k, e * P.n};
    RxGatherEpi<T> epi{Y, rows, P.n};
    rx_mm_tiles<T, C, false, RX_QSEG>(la, lb, len, P.n, P.k, 0, tg.x * C::BN, lt, sm, epi);
}

#define RX_INST_GATHER_GGUF1(FN, F, TN, T)                                                                  \
    RX_INSTANTIATE("gather_gguf_qmatvec_" #FN "_" #TN, gather_gguf_qmatvec, T, F)                           \
    RX_INSTANTIATE("gather_gguf_qmatmul_" #FN "_" #TN, gather_gguf_qmatmul, T, F, RxMmBig)                  \
    RX_INSTANTIATE("gather_gguf_qmatmul_small_" #FN "_" #TN, gather_gguf_qmatmul, T, F, RxMmSmall)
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
