// Affine group quantisation (MLX format). Twin of crates/reference/src/quant.rs.
//   dequantize:        w[n, k] = R(fma(scale[n, k/group], q[n, k], bias[n, k/group]))   R = round to T
//   quantized_matmul:  the f32 value fma(scale, q, bias) (no R) in 256-element K-segment chains
//                      folded in order, one rounding to T (docs/FP_CONTRACT.md "Quantised matmul
//                      family"; reference::linalg::seg_dot). The decode (matrix-vector) and prefill
//                      (tiled) kernels are two schedules of that one definition.

template <typename T>
static inline float rx_dequant(device const uint* wq, device const typename T::bits* s,
                               device const typename T::bits* b, uint n, uint k, uint K,
                               uint group, uint bits) {
    uint per = 32 / bits;
    uint w = wq[ulong(n) * (K * bits / 32) + k / per];
    float q = float((w >> ((k % per) * bits)) & ((1u << bits) - 1u)); // exact (< 256)
    uint g = n * (K / group) + k / group;
    return T::load(T::store(fma(T::load(s[g]), q, T::load(b[g]))));
}

// y [N, K] = dequantised weights
template <typename T>
[[kernel]] void dequantize(device const uint*             wq [[buffer(0)]],
                           device const typename T::bits* s  [[buffer(1)]],
                           device const typename T::bits* b  [[buffer(2)]],
                           device typename T::bits*       y  [[buffer(3)]],
                           constant uint& n_rows [[buffer(4)]],
                           constant uint& K      [[buffer(5)]],
                           constant uint& group  [[buffer(6)]],
                           constant uint& bits   [[buffer(7)]],
                           uint i [[thread_position_in_grid]]) {
    if (i >= n_rows * K) return; // no uint overflow: the host refuses n_rows * K >= 2^32 (eval.rs, Prim::Dequantize)
    y[i] = T::store(rx_dequant<T>(wq, s, b, i / K, i % K, K, group, bits));
}

// Dequantising B-tile loader for the tiled matmul core: B[k][n] = w[n, k] for a BK x BN
// tile. Each job is one packed word (PER consecutive k of one column, all in one group
// since PER divides BK and BK divides GROUP), dequantised to the f32 value fma(scale, q, bias)
// (not rounded to T). K is a multiple of GROUP, so k tiles are always full.
template <typename T, typename C, uint BITS, uint GROUP>
struct RxQuantTile {
    enum : uint {
        PER = 32u / BITS,
        MASK = (1u << BITS) - 1u,
        WPT = C::BK / PER,                     // words per column per tile
        JOBS = C::BN * WPT,
        JW = (JOBS + C::NT - 1) / C::NT,       // words per thread
    };
    static_assert(GROUP % C::BK == 0 && C::BK % PER == 0, "a word never straddles a group or a tile");
    device const uint* wq;
    device const typename T::bits* s;
    device const typename T::bits* b;
    uint n_lim, K;
    uint w[JW];
    float sc[JW], bi[JW];

    void fetch(uint col0, uint k0, uint tid) thread {
        const uint wpr = K / PER, gpr = K / GROUP;
        _Pragma("unroll") for (uint jj = 0; jj < JW; ++jj) {
            const uint j = tid + jj * C::NT, o = j / WPT, wi = j % WPT;
            const uint col = col0 + o, k = k0 + wi * PER;
            const bool ok = j < JOBS && col < n_lim;
            w[jj] = ok ? wq[ulong(col) * wpr + k / PER] : 0u;
            sc[jj] = ok ? T::load(s[ulong(col) * gpr + k / GROUP]) : 0.0f;
            bi[jj] = ok ? T::load(b[ulong(col) * gpr + k / GROUP]) : 0.0f;
        }
    }
    void commit(threadgroup float (*S)[C::BN], uint tid) const thread {
        _Pragma("unroll") for (uint jj = 0; jj < JW; ++jj) {
            const uint j = tid + jj * C::NT, o = j / WPT, wi = j % WPT;
            if (JOBS % C::NT != 0 && j >= JOBS) break;
            _Pragma("unroll") for (uint e = 0; e < PER; ++e) {
                const float q = float((w[jj] >> (e * BITS)) & MASK); // exact (< 256)
                S[wi * PER + e][o] = fma(sc[jj], q, bi[jj]);
            }
        }
    }
};

// Y [batch, M, N] = quantized_matmul(X [batch, M, K], W [N, K]) (prefill): the tiled core
// with the B tile dequantised on the fly and the chains segmented (SEG = RX_QSEG).
// Grid (ceil(N / C::BN), ceil(M / C::BM), batch), C::WX x C::WY threads.
template <typename T, uint BITS, uint GROUP, typename C, bool PF>
[[kernel]] void qmatmul(device const typename T::bits* A  [[buffer(0)]],
                        device const uint*             WQ [[buffer(1)]],
                        device const typename T::bits* S  [[buffer(2)]],
                        device const typename T::bits* Bz [[buffer(3)]],
                        device typename T::bits*       Y  [[buffer(4)]],
                        constant RxMatmulParams&       P  [[buffer(5)]],
                        uint3 tg [[threadgroup_position_in_grid]],
                        uint3 lt [[thread_position_in_threadgroup]]) {
    threadgroup RxMmSmem<C> sm;
    const uint row0 = tg.y * C::BM, col0 = tg.x * C::BN, bz = tg.z;
    RxStridedTile<T, C, C::BM> la = rx_strided_tile<T, C, C::BM>(A, P.a_off + long(bz) * P.a_bs, P.a_rs, P.a_cs, P.m, P.k, true);
    RxQuantTile<T, C, BITS, GROUP> lb{WQ, S, Bz, P.n, P.k};
    RxStoreEpi<T> st{Y};
    RxLinearEpi<T, RxStoreEpi<T>> epi{st, ulong(bz) * P.m * P.n, P.n};
    rx_mm_tiles<T, C, PF, RX_QSEG>(la, lb, P.m, P.n, P.k, row0, col0, lt, sm, epi);
}

// Transposed dequantising B-tile loader for `dx = g @ dequantize(W)` (FP_CONTRACT_QMATMUL_T.md):
// B[nn][c] = R_T(dequant(W)[n0 + nn, col0 + c]) for a BK x BN (16 x 64) tile, where n0 steps the
// contraction axis N and col0 selects BN consecutive output k columns. Each job is one packed word
// (PER consecutive k of one row, all in one group), rounded to T as in `dequantize`.
template <typename T, typename C, uint BITS, uint GROUP>
struct RxQuantTileT {
    enum : uint {
        PER = 32u / BITS,
        MASK = (1u << BITS) - 1u,
        WPB = C::BN / PER,                     // words per row of the BN-wide k tile
        JOBS = C::BK * WPB,
        JW = (JOBS + C::NT - 1u) / C::NT,      // words per thread
    };
    static_assert(C::BN == 64u && GROUP % 32u == 0u && C::BN % PER == 0u && JOBS % C::NT == 0u,
                  "a word never straddles a group and divides evenly across threads");
    device const uint* wq;
    device const typename T::bits* s;
    device const typename T::bits* b;
    uint n_rows, k_cols;
    uint w[JW];
    float sc[JW], bi[JW];

    void fetch(uint col0, uint n0, uint tid) thread {
        const uint wpr = k_cols / PER, gpr = k_cols / GROUP;
        _Pragma("unroll") for (uint jj = 0; jj < JW; ++jj) {
            const uint j = tid + jj * C::NT, nn = j / WPB, wi = j % WPB;
            const uint n = n0 + nn, k = col0 + wi * PER;
            const bool ok = n < n_rows && k < k_cols;
            w[jj] = ok ? wq[ulong(n) * wpr + k / PER] : 0u;
            sc[jj] = ok ? T::load(s[ulong(n) * gpr + k / GROUP]) : 0.0f;
            bi[jj] = ok ? T::load(b[ulong(n) * gpr + k / GROUP]) : 0.0f;
        }
    }
    void commit(threadgroup float (*S)[C::BN], uint tid) const thread {
        _Pragma("unroll") for (uint jj = 0; jj < JW; ++jj) {
            const uint j = tid + jj * C::NT, nn = j / WPB, wi = j % WPB;
            _Pragma("unroll") for (uint e = 0; e < PER; ++e) {
                const float q = float((w[jj] >> (e * BITS)) & MASK);
                S[nn][wi * PER + e] = T::load(T::store(fma(sc[jj], q, bi[jj])));
            }
        }
    }
};

// Y [batch, M, K] = g [batch, M, N] @ dequantize(W [N, K]) (VJP of qmatmul, SEG = 0):
// P.m = M, P.n = K (output columns), P.k = N (contraction length).
template <typename T, uint BITS, uint GROUP, typename C, bool PF>
[[kernel]] void qmatmul_t(device const typename T::bits* A  [[buffer(0)]],
                          device const uint*             WQ [[buffer(1)]],
                          device const typename T::bits* S  [[buffer(2)]],
                          device const typename T::bits* Bz [[buffer(3)]],
                          device typename T::bits*       Y  [[buffer(4)]],
                          constant RxMatmulParams&       P  [[buffer(5)]],
                          uint3 tg [[threadgroup_position_in_grid]],
                          uint3 lt [[thread_position_in_threadgroup]]) {
    threadgroup RxMmSmem<C> sm;
    const uint row0 = tg.y * C::BM, col0 = tg.x * C::BN, bz = tg.z;
    RxStridedTile<T, C, C::BM> la = rx_strided_tile<T, C, C::BM>(A, P.a_off + long(bz) * P.a_bs, P.a_rs, P.a_cs, P.m, P.k, true);
    RxQuantTileT<T, C, BITS, GROUP> lb{WQ, S, Bz, P.k, P.n};
    RxStoreEpi<T> st{Y};
    RxLinearEpi<T, RxStoreEpi<T>> epi{st, ulong(bz) * P.m * P.n, P.n};
    rx_mm_tiles<T, C, PF, 0>(la, lb, P.m, P.n, P.k, row0, col0, lt, sm, epi);
}

// Matrix-vector form for few rows (decode): Y [rows, N], rows = batch * M. The same
// definition as qmatmul (each output: 256-element K-segment chains over the f32 weights,
// each from +0 in k order, folded left in segment order, one store); only the schedule
// differs. With few rows only N outputs exist, so the segments run in parallel:
// - one lane per (output column, segment): the 32 lanes of a simdgroup take 32 consecutive
//   columns of the same segment (so their x reads are one broadcast address), the
//   simdgroups of a threadgroup take consecutive segments (nsg = threads / 32 of them, chosen
//   by the host: a schedule parameter, never a bit);
// - each lane loads, dequantises and chains its own segment, RX_QMV_UNROLL sub-blocks of
//   RX_QMV_SUB elements loaded ahead of their FMAs;
// - per round of nsg segments the partials go through threadgroup memory and simdgroup 0
//   folds them, column by column, in segment order into a running total that starts at -0.
// Threadgroup memory is fixed (nsg x 32 floats), so K is unbounded.
// Grid: (ceil(N / 32), rows); 32 * nsg threads, nsg <= RX_QMV_SG_MAX.
// The weight format is a word source `Src` (affine below, the GGUF formats in gguf.metal):
//   Src::PER, Src::JPL      elements per packed word; words per sub-block (JPL * PER = RX_QMV_SUB)
//   Src::Meta               the parameters of one sub-block's RX_QMV_SUB elements
//   src.load(w, m, col, k, ok)  words [k / PER, + JPL) of row col and their Meta (ok false:
//                           zero words and parameters, never consumed by a stored chain)
//   src.deq(w[j], j, e, m)  the f32 value of element e of word j (the weight in the chain)
#define RX_QMV_SUB 16u      // elements per word-source load: every scale group is a multiple
#define RX_QMV_UNROLL 4u    // sub-blocks loaded ahead of their FMAs
#define RX_QMV_SG_MAX 8u    // segment slots (simdgroups) per threadgroup, at most
template <typename Bits>
struct RxQmvSmem {
    float part[RX_QMV_SG_MAX][32];
    alignas(16) float xs[RX_QMV_SG_MAX][RX_QSEG]; // each simdgroup's x segment, widened to f32 (float4 reads)
};

// Affine word source: a sub-block's words share one scale and bias (RX_QMV_SUB divides GROUP).
template <typename T, uint BITS, uint GROUP>
struct RxQmvAffine {
    enum : uint { PER = 32u / BITS, JPL = RX_QMV_SUB / PER, MASK = (1u << BITS) - 1u };
    static_assert(GROUP % RX_QMV_SUB == 0u, "a sub-block's words share one scale and bias");
    struct Meta {
        float s, b;
    };
    device const uint* WQ;
    device const typename T::bits* S;
    device const typename T::bits* Bz;
    uint K;
    void load(thread uint (&w)[JPL], thread Meta& m, uint col, uint k, bool ok) const thread {
        const ulong wi = ulong(col) * (K / PER) + k / PER, gi = ulong(col) * (K / GROUP) + k / GROUP;
        for (uint jj = 0; jj < JPL; ++jj) w[jj] = ok ? WQ[wi + jj] : 0u;
        m.s = ok ? T::load(S[gi]) : 0.0f;
        m.b = ok ? T::load(Bz[gi]) : 0.0f;
    }
    float deq(uint w, uint, uint e, Meta m) const thread {
        const float q = float((w >> (e * BITS)) & MASK); // exact (< 256)
        return fma(m.s, q, m.b);
    }
};

// One K segment [k0, k0 + len) of column `col`: the chain from `acc` (+0 by the definition) in
// k order over x (staged in `xs`, widened to f32) and the f32 weights. len is a multiple of
// RX_QMV_SUB (K is a multiple of every block size).
template <typename Src>
static inline float rx_qmv_seg(threadgroup const float* xs, thread const Src& src, uint col, uint k0, uint len, float acc) {
    constexpr uint PER = Src::PER, JPL = Src::JPL, U = RX_QMV_UNROLL, SUB = RX_QMV_SUB;
    static_assert(JPL * PER == SUB && PER % 4u == 0u, "a sub-block is whole words of whole float4s");
    typedef typename Src::Meta Meta;
    uint e0 = 0;
    for (; e0 + U * SUB <= len; e0 += U * SUB) {
        uint w[U][JPL];
        Meta m[U];
        _Pragma("unroll") for (uint u = 0; u < U; ++u) src.load(w[u], m[u], col, k0 + e0 + u * SUB, true);
        _Pragma("unroll") for (uint u = 0; u < U; ++u)
            _Pragma("unroll") for (uint jj = 0; jj < JPL; ++jj)
                _Pragma("unroll") for (uint e = 0; e < PER; e += 4u) {
                    const float4 xv = *(threadgroup const float4*)&xs[e0 + u * SUB + jj * PER + e];
                    acc = fma(xv.x, src.deq(w[u][jj], jj, e, m[u]), acc);
                    acc = fma(xv.y, src.deq(w[u][jj], jj, e + 1u, m[u]), acc);
                    acc = fma(xv.z, src.deq(w[u][jj], jj, e + 2u, m[u]), acc);
                    acc = fma(xv.w, src.deq(w[u][jj], jj, e + 3u, m[u]), acc);
                }
    }
    for (; e0 < len; e0 += SUB) {
        uint w[JPL];
        Meta m;
        src.load(w, m, col, k0 + e0, true);
        _Pragma("unroll") for (uint jj = 0; jj < JPL; ++jj)
            _Pragma("unroll") for (uint e = 0; e < PER; ++e)
                acc = fma(xs[e0 + jj * PER + e], src.deq(w[jj], jj, e, m), acc);
    }
    return acc;
}

// The schedule shared by `qmatvec`, `gguf_qmatvec` and the gathered (mixture-of-experts)
// `gather_qmatvec`: one output row. The row of x at `a_base` (k stride a_cs) against the
// N x K weight matrix of `src`; outputs C[c_base + col] for the 32 columns from n0.
// `nsg` = simdgroups in the threadgroup (uniform). `rx_qmv_rows`: the same for NS weight
// matrices of one x row (each its own chains and fold; x staged once), leaving each output's
// fold in tot[i] on simdgroup 0 (the MoE gate+up kernel; NS = 1 is `rx_qmv_row`).
template <typename T, typename Src, uint NS>
static inline void rx_qmv_rows(device const typename T::bits* A, long a_base, long a_cs, thread const Src* src,
                               uint N, uint K, uint n0, uint tid, uint nsg,
                               threadgroup RxQmvSmem<typename T::bits>& sm, thread float (&tots)[NS]) {
    const uint lane = tid % 32u, sg = tid / 32u, col = n0 + lane;
    const bool live = col < N;
    const uint nseg = (K + RX_QSEG - 1u) / RX_QSEG;
    threadgroup float* xs = sm.xs[sg];
    _Pragma("unroll") for (uint q = 0; q < NS; ++q) tots[q] = -0.0f; // the left fold (simdgroup 0)
#if RX_MUTANT == 6
    float carry[NS]; // mutant: a lane's chain continues from its previous round's segment
    _Pragma("unroll") for (uint q = 0; q < NS; ++q) carry[q] = 0.0f;
#endif
    for (uint s0 = 0; s0 < nseg; s0 += nsg) {
        const uint s = s0 + sg;
        float pp[NS];
        _Pragma("unroll") for (uint q = 0; q < NS; ++q) pp[q] = 0.0f;
        if (s < nseg) { // uniform over the simdgroup
            const uint k0 = s * RX_QSEG, len = min(K - k0, RX_QSEG);
            _Pragma("unroll") for (uint i = 0; i < RX_QSEG / 32u; ++i) {
                const uint e = i * 32u + lane;
                xs[e] = e < len ? T::load(A[a_base + long(k0 + e) * a_cs]) : 0.0f;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            _Pragma("unroll") for (uint q = 0; q < NS; ++q) {
#if RX_MUTANT == 6
                if (live) pp[q] = carry[q] = rx_qmv_seg(xs, src[q], col, k0, len, carry[q]);
#else
                if (live) pp[q] = rx_qmv_seg(xs, src[q], col, k0, len, 0.0f);
#endif
            }
        }
        _Pragma("unroll") for (uint q = 0; q < NS; ++q) {
        const float p = pp[q];
        thread float& tot = tots[q];
        sm.part[sg][lane] = p;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const uint ns = min(nsg, nseg - s0);
#if RX_MUTANT == 0 // the definition (the mutants below are test-only: docs/MUTATION.md)
            for (uint j = 0; j < ns; ++j) tot = tot + sm.part[j][lane];
#elif RX_MUTANT == 1 // fold reversed (within the round)
            for (uint j = ns; j > 0u; --j) tot = tot + sm.part[j - 1u][lane];
#elif RX_MUTANT == 2 // pairwise: tot + (p_2i + p_2i+1)
            for (uint j = 0; j < ns; j += 2u) tot = tot + (j + 1u < ns ? sm.part[j][lane] + sm.part[j + 1u][lane] : sm.part[j][lane]);
#elif RX_MUTANT == 3 // segment 1 dropped
            for (uint j = 0; j < ns; ++j) tot = s0 + j == 1u ? tot : tot + sm.part[j][lane];
#elif RX_MUTANT == 4 // segments 1 and 2 swapped (when both exist)
            for (uint j = 0; j < ns; ++j) {
                const uint s = s0 + j, t = nseg < 3u ? s : s == 1u ? 2u : s == 2u ? 1u : s;
                tot = tot + sm.part[t - s0][lane];
            }
#elif RX_MUTANT == 5 // the running fold rounded to T at every step
            for (uint j = 0; j < ns; ++j) tot = T::load(T::store(tot + sm.part[j][lane]));
#elif RX_MUTANT == 6 // (the chain mutant above; the fold as defined)
            for (uint j = 0; j < ns; ++j) tot = tot + sm.part[j][lane];
#endif
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

template <typename T, typename Src>
static inline void rx_qmv_row(device const typename T::bits* A, long a_base, long a_cs, thread const Src& src,
                              uint N, uint K, device typename T::bits* C, ulong c_base, uint n0, uint tid, uint nsg,
                              threadgroup RxQmvSmem<typename T::bits>& sm) {
    float tot[1];
    rx_qmv_rows<T, Src, 1>(A, a_base, a_cs, &src, N, K, n0, tid, nsg, sm, tot);
    if (tid < 32u && n0 + tid < N) C[c_base + n0 + tid] = T::store(tot[0]);
}

// The affine row (qmatvec, gather_qmatvec): weight planes WQ/S/Bz already offset to the
// N x K matrix used.
template <typename T, uint BITS, uint GROUP>
static inline void rx_qmatvec_row(device const typename T::bits* A, long a_base, long a_cs,
                                  device const uint* WQ, device const typename T::bits* S,
                                  device const typename T::bits* Bz, uint N, uint K,
                                  device typename T::bits* C, ulong c_base, uint n0, uint tid, uint nsg,
                                  threadgroup RxQmvSmem<typename T::bits>& sm) {
    const RxQmvAffine<T, BITS, GROUP> src{WQ, S, Bz, K};
    rx_qmv_row<T>(A, a_base, a_cs, src, N, K, C, c_base, n0, tid, nsg, sm);
}

template <typename T, uint BITS, uint GROUP>
[[kernel]] void qmatvec(device const typename T::bits* A  [[buffer(0)]],
                        device const uint*             WQ [[buffer(1)]],
                        device const typename T::bits* S  [[buffer(2)]],
                        device const typename T::bits* Bz [[buffer(3)]],
                        device typename T::bits*       C  [[buffer(4)]],
                        constant RxMatmulParams&       P  [[buffer(5)]],
                        uint3 tg  [[threadgroup_position_in_grid]],
                        uint3 lt  [[thread_position_in_threadgroup]],
                        uint3 tpg [[threads_per_threadgroup]]) {
    threadgroup RxQmvSmem<typename T::bits> sm;
    const uint r = tg.y, bz = r / P.m, i = r % P.m;
    const long a_base = P.a_off + long(bz) * P.a_bs + long(i) * P.a_rs;
    rx_qmatvec_row<T, BITS, GROUP>(A, a_base, P.a_cs, WQ, S, Bz, P.n, P.k, C, ulong(r) * P.n, tg.x * 32u, lt.x, tpg.x / 32u, sm);
}

#define RX_INST_QMM(TN, T, BITS, GROUP)                                                               \
    RX_INSTANTIATE("qmatmul" #BITS "_" #GROUP "_" #TN, qmatmul, T, BITS, GROUP, RxMmBig, false)       \
    RX_INSTANTIATE("qmatmul_small" #BITS "_" #GROUP "_" #TN, qmatmul, T, BITS, GROUP, RxMmSmall, true) \
    RX_INSTANTIATE("qmatmul_t" #BITS "_" #GROUP "_" #TN, qmatmul_t, T, BITS, GROUP, RxMmBig, false)   \
    RX_INSTANTIATE("qmatmul_t_small" #BITS "_" #GROUP "_" #TN, qmatmul_t, T, BITS, GROUP, RxMmSmall, true)
#define RX_INST_QUANT(TN, T)                                    \
    RX_INSTANTIATE("dequantize_" #TN, dequantize, T)            \
    RX_INST_QMM(TN, T, 4, 32)                                   \
    RX_INST_QMM(TN, T, 4, 64)                                   \
    RX_INST_QMM(TN, T, 4, 128)                                  \
    RX_INST_QMM(TN, T, 8, 32)                                   \
    RX_INST_QMM(TN, T, 8, 64)                                   \
    RX_INST_QMM(TN, T, 8, 128)                                  \
    RX_INSTANTIATE("qmatvec4_32_" #TN, qmatvec, T, 4, 32)       \
    RX_INSTANTIATE("qmatvec4_64_" #TN, qmatvec, T, 4, 64)       \
    RX_INSTANTIATE("qmatvec4_128_" #TN, qmatvec, T, 4, 128)     \
    RX_INSTANTIATE("qmatvec8_32_" #TN, qmatvec, T, 8, 32)       \
    RX_INSTANTIATE("qmatvec8_64_" #TN, qmatvec, T, 8, 64)       \
    RX_INSTANTIATE("qmatvec8_128_" #TN, qmatvec, T, 8, 128)

RX_INST_QUANT(f32, RxF32)
RX_INST_QUANT(f16, RxF16)
RX_INST_QUANT(bf16, RxBF16)
