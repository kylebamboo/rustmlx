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
template <uint MR, uint XSTAGE>
struct RxQmvMrSmem {
    // Disjoint phases share one 16 KiB allocation (MR=2: XSTAGE=256; MR=4: XSTAGE=128):
    // per-simdgroup x window during segment accumulation, then per-simdgroup partials (cols 0..31)
    // across all MR rows during the single-barrier fold.
    alignas(16) float buf[RX_QMV_SG_MAX][MR][XSTAGE];
};
struct RxQmvN8Smem {
    // 8 columns x up to 32 K-segments per 256-thread TG (4 segments per simdgroup, 16 KiB).
    alignas(16) float buf[RX_QMV_SG_MAX * 4u][128];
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

template <typename T>
static inline void rx_qmv_fold_part(float p, thread float& tot, uint sg, uint lane, uint nsg, uint nseg, uint s0,
                                    threadgroup float (&part)[RX_QMV_SG_MAX][32]) {
    part[sg][lane] = p;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const uint ns = min(nsg, nseg - s0);
#if RX_MUTANT == 0 // the definition (the mutants below are test-only: docs/MUTATION.md)
        for (uint j = 0; j < ns; ++j) tot = tot + part[j][lane];
#elif RX_MUTANT == 1 // fold reversed (within the round)
        for (uint j = ns; j > 0u; --j) tot = tot + part[j - 1u][lane];
#elif RX_MUTANT == 2 // pairwise: tot + (p_2i + p_2i+1)
        for (uint j = 0; j < ns; j += 2u) tot = tot + (j + 1u < ns ? part[j][lane] + part[j + 1u][lane] : part[j][lane]);
#elif RX_MUTANT == 3 // segment 1 dropped
        for (uint j = 0; j < ns; ++j) tot = s0 + j == 1u ? tot : tot + part[j][lane];
#elif RX_MUTANT == 4 // segments 1 and 2 swapped (when both exist)
        for (uint j = 0; j < ns; ++j) {
            const uint s = s0 + j, t = nseg < 3u ? s : s == 1u ? 2u : s == 2u ? 1u : s;
            tot = tot + part[t - s0][lane];
        }
#elif RX_MUTANT == 5 // the running fold rounded to T at every step
        for (uint j = 0; j < ns; ++j) tot = T::load(T::store(tot + part[j][lane]));
#elif RX_MUTANT == 6 // (the chain mutant above; the fold as defined)
        for (uint j = 0; j < ns; ++j) tot = tot + part[j][lane];
#endif
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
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
            rx_qmv_fold_part<T>(pp[q], tots[q], sg, lane, nsg, nseg, s0, sm.part);
        }
    }
}

// Multi-row segment chain (`MR` activation rows sharing one packed weight read + dequant per lane).
template <typename T, typename Src, uint MR, uint XSTAGE>
static inline void rx_qmv_seg_mr(device const typename T::bits* A, thread const long (&a_base)[MR], long a_cs,
                                 uint mr_valid, uint lane, threadgroup float (&xs)[MR][XSTAGE],
                                 thread const Src& src, bool live, uint col, uint k0, uint len,
                                 thread float (&acc)[MR]) {
    constexpr uint PER = Src::PER, JPL = Src::JPL, U = RX_QMV_UNROLL, SUB = RX_QMV_SUB;
    static_assert(XSTAGE >= 32u && XSTAGE % (U * SUB) == 0u && JPL * PER == SUB && PER % 4u == 0u,
                  "XSTAGE is a multiple of U * SUB (64 floats) of whole float4s");
    typedef typename Src::Meta Meta;
    for (uint s_off = 0; s_off < len; s_off += XSTAGE) {
        const uint wlen = min(len - s_off, XSTAGE);
        _Pragma("unroll") for (uint r = 0; r < MR; ++r) {
            const bool r_ok = r < mr_valid;
            _Pragma("unroll") for (uint i = 0; i < XSTAGE / 32u; ++i) {
                const uint e = i * 32u + lane;
                xs[r][e] = (r_ok && e < wlen) ? T::load(A[a_base[r] + long(k0 + s_off + e) * a_cs]) : 0.0f;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (live) {
            uint e0 = 0;
            for (; e0 + U * SUB <= wlen; e0 += U * SUB) {
                uint w[U][JPL];
                Meta m[U];
                _Pragma("unroll") for (uint u = 0; u < U; ++u) src.load(w[u], m[u], col, k0 + s_off + e0 + u * SUB, true);
                _Pragma("unroll") for (uint u = 0; u < U; ++u)
                    _Pragma("unroll") for (uint jj = 0; jj < JPL; ++jj)
                        _Pragma("unroll") for (uint e = 0; e < PER; e += 4u) {
                            const float w0 = src.deq(w[u][jj], jj, e, m[u]);
                            const float w1 = src.deq(w[u][jj], jj, e + 1u, m[u]);
                            const float w2 = src.deq(w[u][jj], jj, e + 2u, m[u]);
                            const float w3 = src.deq(w[u][jj], jj, e + 3u, m[u]);
                            const uint x_off = e0 + u * SUB + jj * PER + e;
                            _Pragma("unroll") for (uint r = 0; r < MR; ++r) {
                                const float4 xv = *(threadgroup const float4*)&xs[r][x_off];
                                acc[r] = fma(xv.x, w0, acc[r]);
                                acc[r] = fma(xv.y, w1, acc[r]);
                                acc[r] = fma(xv.z, w2, acc[r]);
                                acc[r] = fma(xv.w, w3, acc[r]);
                            }
                        }
            }
            for (; e0 < wlen; e0 += SUB) {
                uint w[JPL];
                Meta m;
                src.load(w, m, col, k0 + s_off + e0, true);
                _Pragma("unroll") for (uint jj = 0; jj < JPL; ++jj)
                    _Pragma("unroll") for (uint e = 0; e < PER; ++e) {
                        const float wv = src.deq(w[jj], jj, e, m);
                        const uint x_off = e0 + jj * PER + e;
                        _Pragma("unroll") for (uint r = 0; r < MR; ++r) {
                            acc[r] = fma(xs[r][x_off], wv, acc[r]);
                        }
                    }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template <typename T, uint MR, uint XSTAGE>
static inline void rx_qmv_fold_mr(thread const float (&pp)[MR], thread float (&tots)[MR], uint mr_valid,
                                  uint sg, uint lane, uint nsg, uint nseg, uint s0,
                                  threadgroup float (&part)[RX_QMV_SG_MAX][MR][XSTAGE]) {
    _Pragma("unroll") for (uint r = 0; r < MR; ++r) part[sg][r][lane] = pp[r];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const uint ns = min(nsg, nseg - s0);
        for (uint r = 0; r < mr_valid; ++r) {
#if RX_MUTANT == 0
            for (uint j = 0; j < ns; ++j) tots[r] = tots[r] + part[j][r][lane];
#elif RX_MUTANT == 1
            for (uint j = ns; j > 0u; --j) tots[r] = tots[r] + part[j - 1u][r][lane];
#elif RX_MUTANT == 2
            for (uint j = 0; j < ns; j += 2u) tots[r] = tots[r] + (j + 1u < ns ? part[j][r][lane] + part[j + 1u][r][lane] : part[j][r][lane]);
#elif RX_MUTANT == 3
            for (uint j = 0; j < ns; ++j) tots[r] = s0 + j == 1u ? tots[r] : tots[r] + part[j][r][lane];
#elif RX_MUTANT == 4
            for (uint j = 0; j < ns; ++j) {
                const uint s = s0 + j, t = nseg < 3u ? s : s == 1u ? 2u : s == 2u ? 1u : s;
                tots[r] = tots[r] + part[t - s0][r][lane];
            }
#elif RX_MUTANT == 5
            for (uint j = 0; j < ns; ++j) tots[r] = T::load(T::store(tots[r] + part[j][r][lane]));
#elif RX_MUTANT == 6
            for (uint j = 0; j < ns; ++j) tots[r] = tots[r] + part[j][r][lane];
#endif
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Multi-row matrix-vector schedule (`MR = 2` or `4`): processes rows `[r0, min(r0 + MR, total_rows))`
// reading packed weights once across all `mr_valid` rows (`docs/fp-contract/quant.md`).
template <typename T, typename Src, uint MR, uint XSTAGE>
static inline void rx_qmv_mr(device const typename T::bits* A, constant RxMatmulParams& P, thread const Src& src,
                             device typename T::bits* C, uint r0, uint total_rows, uint n0, uint tid, uint nsg,
                             threadgroup RxQmvMrSmem<MR, XSTAGE>& sm) {
    const uint lane = tid % 32u, sg = tid / 32u, col = n0 + lane;
    const uint N = P.n, K = P.k;
    const bool live = col < N;
    const uint nseg = (K + RX_QSEG - 1u) / RX_QSEG;
    const uint mr_valid = r0 < total_rows ? min(MR, total_rows - r0) : 0u;
    if (mr_valid == 0u) return;
    long a_base[MR];
    _Pragma("unroll") for (uint r = 0; r < MR; ++r) {
        if (r < mr_valid) {
            const uint row = r0 + r, bz = row / P.m, i = row % P.m;
            a_base[r] = P.a_off + long(bz) * P.a_bs + long(i) * P.a_rs;
        } else {
            a_base[r] = 0;
        }
    }
    float tots[MR];
    _Pragma("unroll") for (uint r = 0; r < MR; ++r) tots[r] = -0.0f;
#if RX_MUTANT == 6
    float carry[MR];
    _Pragma("unroll") for (uint r = 0; r < MR; ++r) carry[r] = 0.0f;
#endif
    for (uint s0 = 0; s0 < nseg; s0 += nsg) {
        const uint s = s0 + sg;
        float pp[MR];
        _Pragma("unroll") for (uint r = 0; r < MR; ++r) pp[r] = 0.0f;
        if (s < nseg) {
            const uint k0 = s * RX_QSEG, len = min(K - k0, RX_QSEG);
#if RX_MUTANT == 6
            _Pragma("unroll") for (uint r = 0; r < MR; ++r) pp[r] = carry[r];
            rx_qmv_seg_mr<T, Src, MR, XSTAGE>(A, a_base, P.a_cs, mr_valid, lane, sm.buf[sg], src, live, col, k0, len, pp);
            if (live) {
                _Pragma("unroll") for (uint r = 0; r < MR; ++r) carry[r] = pp[r];
            } else {
                _Pragma("unroll") for (uint r = 0; r < MR; ++r) pp[r] = 0.0f;
            }
#else
            rx_qmv_seg_mr<T, Src, MR, XSTAGE>(A, a_base, P.a_cs, mr_valid, lane, sm.buf[sg], src, live, col, k0, len, pp);
#endif
        }
        rx_qmv_fold_mr<T, MR, XSTAGE>(pp, tots, mr_valid, sg, lane, nsg, nseg, s0, sm.buf);
    }
    if (tid < 32u && live) {
        for (uint r = 0; r < mr_valid; ++r) {
            C[ulong(r0 + r) * N + col] = T::store(tots[r]);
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

// Narrow-N single-row schedule (`COLS = 8`, `4 * nsg` K-segments per round, 0-ULP identical).
template <typename T, typename Src>
static inline void rx_qmv_row_n8(device const typename T::bits* A, long a_base, long a_cs, thread const Src& src,
                                 uint N, uint K, device typename T::bits* C, ulong c_base, uint n0, uint tid, uint nsg,
                                 threadgroup RxQmvN8Smem& sm) {
    const uint col_l = tid & 7u, seg_slot = tid >> 3, col = n0 + col_l;
    const bool live = col < N;
    const uint nseg = (K + RX_QSEG - 1u) / RX_QSEG, spr = nsg * 4u;
    float tot = -0.0f;
#if RX_MUTANT == 6
    float carry = 0.0f;
#endif
    for (uint s0 = 0; s0 < nseg; s0 += spr) {
        const uint s = s0 + seg_slot, k0 = s * RX_QSEG;
        const bool seg_ok = s < nseg;
        const uint len = seg_ok ? min(K - k0, RX_QSEG) : 0u;
        float pp = 0.0f;
#if RX_MUTANT == 6
        if (seg_ok && live) pp = carry;
#endif
        for (uint s_off = 0; s_off < RX_QSEG; s_off += 128u) {
            _Pragma("unroll") for (uint i = 0; i < 16u; ++i) {
                const uint e = i * 8u + col_l;
                sm.buf[seg_slot][e] = (seg_ok && s_off + e < len) ? T::load(A[a_base + long(k0 + s_off + e) * a_cs]) : 0.0f;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (seg_ok && live && s_off < len) {
                pp = rx_qmv_seg(sm.buf[seg_slot], src, col, k0 + s_off, min(len - s_off, 128u), pp);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
#if RX_MUTANT == 6
        if (seg_ok && live) carry = pp;
#endif
        sm.buf[seg_slot][col_l] = pp;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (seg_slot == 0u) {
            const uint ns = min(spr, nseg - s0);
#if RX_MUTANT == 0 || RX_MUTANT == 6
            for (uint j = 0; j < ns; ++j) tot = tot + sm.buf[j][col_l];
#elif RX_MUTANT == 1
            for (uint j = ns; j > 0u; --j) tot = tot + sm.buf[j - 1u][col_l];
#elif RX_MUTANT == 2
            for (uint j = 0; j < ns; j += 2u) tot = tot + (j + 1u < ns ? sm.buf[j][col_l] + sm.buf[j + 1u][col_l] : sm.buf[j][col_l]);
#elif RX_MUTANT == 3
            for (uint j = 0; j < ns; ++j) tot = s0 + j == 1u ? tot : tot + sm.buf[j][col_l];
#elif RX_MUTANT == 4
            for (uint j = 0; j < ns; ++j) {
                const uint sv = s0 + j, tv = nseg < 3u ? sv : sv == 1u ? 2u : sv == 2u ? 1u : sv;
                tot = tot + sm.buf[tv - s0][col_l];
            }
#elif RX_MUTANT == 5
            for (uint j = 0; j < ns; ++j) tot = T::load(T::store(tot + sm.buf[j][col_l]));
#endif
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (seg_slot == 0u && live) C[c_base + col] = T::store(tot);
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

template <typename T, uint BITS, uint GROUP, uint MR, uint XSTAGE>
[[kernel]] void qmatvec_mr(device const typename T::bits* A  [[buffer(0)]],
                           device const uint*             WQ [[buffer(1)]],
                           device const typename T::bits* S  [[buffer(2)]],
                           device const typename T::bits* Bz [[buffer(3)]],
                           device typename T::bits*       C  [[buffer(4)]],
                           constant RxMatmulParams&       P  [[buffer(5)]],
                           uint3 tg  [[threadgroup_position_in_grid]],
                           uint3 lt  [[thread_position_in_threadgroup]],
                           uint3 tpg [[threads_per_threadgroup]]) {
    threadgroup RxQmvMrSmem<MR, XSTAGE> sm;
    const RxQmvAffine<T, BITS, GROUP> src{WQ, S, Bz, P.k};
    rx_qmv_mr<T, RxQmvAffine<T, BITS, GROUP>, MR, XSTAGE>(A, P, src, C, tg.y * MR, P.m * P.batch, tg.x * 32u, lt.x, tpg.x / 32u, sm);
}

#define RX_INST_QMM(TN, T, BITS, GROUP)                                                               \
    RX_INSTANTIATE("qmatmul" #BITS "_" #GROUP "_" #TN, qmatmul, T, BITS, GROUP, RxMmSeg64, false)     \
    RX_INSTANTIATE("qmatmul_small" #BITS "_" #GROUP "_" #TN, qmatmul, T, BITS, GROUP, RxMmSmall, true) \
    RX_INSTANTIATE("qmatmul_t" #BITS "_" #GROUP "_" #TN, qmatmul_t, T, BITS, GROUP, RxMmBig, false)   \
    RX_INSTANTIATE("qmatmul_t_small" #BITS "_" #GROUP "_" #TN, qmatmul_t, T, BITS, GROUP, RxMmSmall, true) \
    RX_INSTANTIATE("qmatvec_mr2_" #BITS "_" #GROUP "_" #TN, qmatvec_mr, T, BITS, GROUP, 2, 256)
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
