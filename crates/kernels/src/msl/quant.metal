// Affine group quantisation (MLX format). Twin of crates/reference/src/quant.rs.
//   w[n, k] = R(fma(scale[n, k/group], q[n, k], bias[n, k/group]))   R = round to dtype T
// quantized_matmul(x, w) := matmul(x, dequantize(w).T): the fused kernel is the tiled matmul
// with the B tile dequantised on the fly, so it equals the unfused graph bit for bit.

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
    if (i >= n_rows * K) return;
    y[i] = T::store(rx_dequant<T>(wq, s, b, i / K, i % K, K, group, bits));
}

// Dequantising B-tile loader for the tiled matmul core: B[k][n] = w[n, k] for a BK x BN
// tile. Each job is one packed word (PER consecutive k of one column, all in one group
// since PER divides BK and BK divides GROUP), dequantised exactly as rx_dequant:
// R(fma(scale, q, bias)). K is a multiple of GROUP, so k tiles are always full.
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
                S[wi * PER + e][o] = T::load(T::store(fma(sc[jj], q, bi[jj])));
            }
        }
    }
};

// Y [batch, M, N] = X [batch, M, K] @ dequantize(W [N, K]).T: the dense tiled core with the
// B tile dequantised on the fly, so it equals matmul(x, dequantize(w).T) bit for bit.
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
    rx_mm_tiles<T, C, PF>(la, lb, P.m, P.n, P.k, row0, col0, lt, sm, epi);
}

// Matrix-vector form for few rows (decode): Y [rows, N], rows = batch * M. Bit-identical
// to qmatmul: each output is the same single FMA chain over k = 0..K-1 (fma(x, w, acc),
// k order, one store), with w = R(fma(scale, q, bias)) exactly as rx_dequant. Only the
// scheduling differs. With few rows there are only N independent chains, so the serial
// chain must carry as little work as possible:
// - a threadgroup is 1 consumer simdgroup (lane = one of 32 output columns) plus
//   RX_QMV_NP producer simdgroups;
// - producers dequantise the next RX_QMV_CH-element chunk of those 32 weight rows (and the
//   x chunk) into a double-buffered threadgroup tile, keeping their device loads two
//   chunks ahead in registers (latency hiding);
// - the consumer runs only the chain: per element one tile load and one FMA.
// The tile holds dtype bits (the dequantised value is exactly R(...)), so threadgroup
// memory is fixed and K is unbounded. Grid: (ceil(N / 32), rows); 32 * (1 + NP) threads.
// (Measured on M3 Ultra: 4 producers and 64-element chunks were best among {2,4,8} x {64,128}.)
#define RX_QMV_NP 4
#define RX_QMV_CH 64u
template <typename Bits>
struct RxQmvSmem {
    Bits  tile[2][RX_QMV_CH][32];
    float xs[2][RX_QMV_CH];
};

// The schedule shared by `qmatvec` and the gathered (mixture-of-experts) `gather_qmatvec`:
// one output row. The row of x at `a_base` (k stride a_cs) against the weight planes
// WQ/S/Bz (already offset to the N x K matrix used); outputs C[c_base + col] for the 32
// columns from n0.
template <typename T, uint BITS, uint GROUP>
static inline void rx_qmatvec_row(device const typename T::bits* A, long a_base, long a_cs,
                                  device const uint* WQ, device const typename T::bits* S,
                                  device const typename T::bits* Bz, uint N, uint K,
                                  device typename T::bits* C, ulong c_base, uint n0, uint tid,
                                  threadgroup RxQmvSmem<typename T::bits>& sm) {
    typedef typename T::bits Bits;
    constexpr uint PER = 32u / BITS, MASK = (1u << BITS) - 1u;
    constexpr uint WPC = RX_QMV_CH / PER;              // packed words per row per chunk
    constexpr uint NPL = 32u * RX_QMV_NP;              // producer lanes
    constexpr uint JPL = (32u * WPC + NPL - 1u) / NPL; // word jobs per producer lane
    threadgroup Bits (&tile)[2][RX_QMV_CH][32] = sm.tile;
    threadgroup float (&xs)[2][RX_QMV_CH] = sm.xs;

    const bool consumer = tid < 32u;
    const uint plane = tid - 32u;                       // producer lane (valid if !consumer)
    const uint wpr = K / PER, gpr = K / GROUP;
    const uint nch = (K + RX_QMV_CH - 1u) / RX_QMV_CH;

    // producer register sets (two chunks in flight)
    uint  wA[JPL], wB[JPL];
    float sA[JPL], bA[JPL], sB[JPL], bB[JPL];
    float xA = 0.0f, xB = 0.0f;

#define RX_QMV_LOAD(W, SS, BB, XV, c)                                                       \
    if (!consumer) {                                                                        \
        for (uint jj = 0; jj < JPL; ++jj) {                                                 \
            const uint j = plane + jj * NPL, o = j / WPC, w = j % WPC; \
            const uint col = n0 + o, k = (c) * RX_QMV_CH + w * PER;                         \
            const bool ok = j < 32u * WPC && col < N && (c) < nch && k < K;               \
            W[jj]  = ok ? WQ[ulong(col) * wpr + k / PER] : 0u;                              \
            SS[jj] = ok ? T::load(S[ulong(col) * gpr + k / GROUP]) : 0.0f;                  \
            BB[jj] = ok ? T::load(Bz[ulong(col) * gpr + k / GROUP]) : 0.0f;                 \
        }                                                                                   \
        const uint kx = (c) * RX_QMV_CH + plane;                                            \
        XV = (plane < RX_QMV_CH && (c) < nch && kx < K) ? T::load(A[a_base + long(kx) * a_cs]) : 0.0f; \
    }
#define RX_QMV_FILL(W, SS, BB, XV, slot)                                                    \
    if (!consumer) {                                                                        \
        for (uint jj = 0; jj < JPL; ++jj) {                                                 \
            const uint j = plane + jj * NPL, o = j / WPC, w = j % WPC; \
            if (j < 32u * WPC) {                                                            \
                for (uint e = 0; e < PER; ++e) {                                            \
                    const float q = float((W[jj] >> (e * BITS)) & MASK); /* exact */        \
                    tile[slot][w * PER + e][o] = T::store(fma(SS[jj], q, BB[jj]));          \
                }                                                                           \
            }                                                                               \
        }                                                                                   \
        if (plane < RX_QMV_CH) xs[slot][plane] = XV;                                        \
    }

    float acc = 0.0f;
    // the chain over one chunk: w = T::load(tile bits) == R(fma(s, q, b)) as in rx_dequant
// Full chunks take a constant-trip path whose loads are issued RX_QMV_U ahead of the FMAs
// that use them (the FMAs themselves stay in k order); a partial last chunk is scalar.
#define RX_QMV_U 16
#define RX_QMV_CONSUME(slot, c)                                                             \
    if (consumer && (c) < nch) {                                                            \
        const uint kmax = min(uint(RX_QMV_CH), K - (c) * RX_QMV_CH);                        \
        if (kmax == RX_QMV_CH) {                                                            \
            for (uint e0 = 0; e0 < RX_QMV_CH; e0 += RX_QMV_U) {                             \
                float xv[RX_QMV_U], wv[RX_QMV_U];                                           \
                for (uint u = 0; u < RX_QMV_U; ++u) {                                       \
                    xv[u] = xs[slot][e0 + u];                                               \
                    wv[u] = T::load(tile[slot][e0 + u][tid]);                               \
                }                                                                           \
                for (uint u = 0; u < RX_QMV_U; ++u) acc = fma(xv[u], wv[u], acc);           \
            }                                                                               \
        } else {                                                                            \
            for (uint e = 0; e < kmax; ++e) acc = fma(xs[slot][e], T::load(tile[slot][e][tid]), acc); \
        }                                                                                   \
    }

    RX_QMV_LOAD(wA, sA, bA, xA, 0u)
    RX_QMV_LOAD(wB, sB, bB, xB, 1u)
    RX_QMV_FILL(wA, sA, bA, xA, 0)
    RX_QMV_LOAD(wA, sA, bA, xA, 2u)
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint c = 0; c < nch; c += 2) {
        // consumer: chunk c (slot 0); producers: chunk c+1 -> slot 1, prefetch c+3
        RX_QMV_CONSUME(0, c)
        if (c + 1 < nch) { RX_QMV_FILL(wB, sB, bB, xB, 1) }
        RX_QMV_LOAD(wB, sB, bB, xB, c + 3u)
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // consumer: chunk c+1 (slot 1); producers: chunk c+2 -> slot 0, prefetch c+4
        RX_QMV_CONSUME(1, c + 1)
        if (c + 2 < nch) { RX_QMV_FILL(wA, sA, bA, xA, 0) }
        RX_QMV_LOAD(wA, sA, bA, xA, c + 4u)
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#undef RX_QMV_LOAD
#undef RX_QMV_FILL
#undef RX_QMV_CONSUME
    if (consumer && n0 + tid < N) C[c_base + n0 + tid] = T::store(acc);
}

template <typename T, uint BITS, uint GROUP>
[[kernel]] void qmatvec(device const typename T::bits* A  [[buffer(0)]],
                        device const uint*             WQ [[buffer(1)]],
                        device const typename T::bits* S  [[buffer(2)]],
                        device const typename T::bits* Bz [[buffer(3)]],
                        device typename T::bits*       C  [[buffer(4)]],
                        constant RxMatmulParams&       P  [[buffer(5)]],
                        uint3 tg  [[threadgroup_position_in_grid]],
                        uint3 lt  [[thread_position_in_threadgroup]]) {
    threadgroup RxQmvSmem<typename T::bits> sm;
    const uint r = tg.y, bz = r / P.m, i = r % P.m;
    const long a_base = P.a_off + long(bz) * P.a_bs + long(i) * P.a_rs;
    rx_qmatvec_row<T, BITS, GROUP>(A, a_base, P.a_cs, WQ, S, Bz, P.n, P.k, C, ulong(r) * P.n, tg.x * 32u, lt.x, sm);
}

#define RX_INST_QMM(TN, T, BITS, GROUP)                                                         \
    RX_INSTANTIATE("qmatmul" #BITS "_" #GROUP "_" #TN, qmatmul, T, BITS, GROUP, RxMmBig, false)   \
    RX_INSTANTIATE("qmatmul_small" #BITS "_" #GROUP "_" #TN, qmatmul, T, BITS, GROUP, RxMmSmall, true)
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
