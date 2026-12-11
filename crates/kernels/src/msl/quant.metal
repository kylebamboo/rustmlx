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
//   chunks ahead in registers (latency hiding). Each producer lane takes the RX_QMV_SEG
//   consecutive elements (JPL packed words) of one row, so it loads their parameters once;
// - the consumer runs only the chain.
// The tile holds the dequantised values widened to f32 (T::load(T::store(...)), exact), one
// row per output column, so a producer writes a packed word's values with float4 stores and
// the consumer reads 4 consecutive k per float4 load (x likewise): per element, the chain
// costs one FMA and half a load. Rows are padded by 4 floats so the 32 lanes' float4 loads
// spread over the banks. Threadgroup memory is fixed, so K is unbounded.
// Grid: (ceil(N / 32), rows); 32 * (1 + NP) threads.
// Measured on M3 Ultra (docs/ROADMAP.md, "Performance analysis"): 4 producers beat 2 and 8,
// 64-element chunks beat 128, and loads 4 or 6 chunks ahead (RX_QMV_D) were slower than 2.
// The weight format is a word source `Src` (affine below, the GGUF formats in gguf.metal):
//   Src::PER, Src::JPL      elements per packed word; words per lane (JPL * PER = RX_QMV_SEG)
//   Src::Meta               the parameters of one lane's RX_QMV_SEG elements
//   src.load(w, m, col, k, ok)  words [k / PER, + JPL) of row col and their Meta (ok false:
//                           zero words and parameters, never consumed by a stored chain)
//   src.deq(w[j], j, e, m)  the f32 value of element e of word j before the rounding R
#define RX_QMV_NP 4
#define RX_QMV_CH 64u
#define RX_QMV_D 2  // chunks of device loads in flight (even: the loop runs two steps per pass)
#define RX_QMV_SEG (RX_QMV_CH / RX_QMV_NP) // elements per producer lane per chunk (32 rows, 32 * NP lanes)
#define RX_QMV_ROW (RX_QMV_CH / 4u + 1u) // float4s per tile row, one of padding
template <typename Bits>
struct RxQmvSmem {
    float4 tile[2][32][RX_QMV_ROW];
    float  xs[2][RX_QMV_CH]; // written per element, read as float4 (16-byte aligned: after tile)
};

// Affine word source: a lane's words share one scale and bias (RX_QMV_SEG divides GROUP).
template <typename T, uint BITS, uint GROUP>
struct RxQmvAffine {
    enum : uint { PER = 32u / BITS, JPL = RX_QMV_SEG / PER, MASK = (1u << BITS) - 1u };
    static_assert(GROUP % RX_QMV_SEG == 0u, "a lane's words share one scale and bias");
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

// The schedule shared by `qmatvec`, `gguf_qmatvec` and the gathered (mixture-of-experts)
// `gather_qmatvec`: one output row. The row of x at `a_base` (k stride a_cs) against the
// N x K weight matrix of `src`; outputs C[c_base + col] for the 32 columns from n0.
template <typename T, typename Src>
static inline void rx_qmv_row(device const typename T::bits* A, long a_base, long a_cs, thread const Src& src,
                              uint N, uint K, device typename T::bits* C, ulong c_base, uint n0, uint tid,
                              threadgroup RxQmvSmem<typename T::bits>& sm) {
    constexpr uint PER = Src::PER, JPL = Src::JPL;
    constexpr uint WPC = RX_QMV_CH / PER;              // packed words per row per chunk
    constexpr uint NPL = 32u * RX_QMV_NP;              // producer lanes
    constexpr uint LPR = WPC / JPL;                    // producer lanes per weight row
    static_assert(PER % 4u == 0u, "a packed word fills whole float4s of the tile");
    static_assert(JPL * PER == RX_QMV_SEG && JPL * NPL == 32u * WPC, "lanes split the chunk's rows evenly");
    typedef typename Src::Meta Meta;
    threadgroup float4 (&tile)[2][32][RX_QMV_ROW] = sm.tile;
    threadgroup float (&xs)[2][RX_QMV_CH] = sm.xs;

    const bool consumer = tid < 32u;
    const uint plane = tid - 32u;                       // producer lane (valid if !consumer)
    const uint nch = (K + RX_QMV_CH - 1u) / RX_QMV_CH;

    // producer register sets: RX_QMV_D chunks in flight; set r holds a chunk c = r mod D
    uint  wR[RX_QMV_D][JPL];
    Meta  mR[RX_QMV_D];
    float xR[RX_QMV_D];

#define RX_QMV_LOAD(r, c)                                                                   \
    if (!consumer) {                                                                        \
        const uint o = plane / LPR, w0 = (plane % LPR) * JPL;                               \
        const uint col = n0 + o, k = (c) * RX_QMV_CH + w0 * PER;                            \
        src.load(wR[r], mR[r], col, k, col < N && (c) < nch && k < K);                      \
        const uint kx = (c) * RX_QMV_CH + plane;                                            \
        xR[r] = (plane < RX_QMV_CH && (c) < nch && kx < K) ? T::load(A[a_base + long(kx) * a_cs]) : 0.0f; \
    }
#define RX_QMV_FILL(r, slot)                                                                \
    if (!consumer) {                                                                        \
        const uint o = plane / LPR, w0 = (plane % LPR) * JPL;                               \
        for (uint jj = 0; jj < JPL; ++jj) {                                                 \
            for (uint e4 = 0; e4 < PER; e4 += 4u) {                                         \
                float4 v;                                                                   \
                for (uint u = 0; u < 4u; ++u) v[u] = T::load(T::store(src.deq(wR[r][jj], jj, e4 + u, mR[r]))); \
                tile[slot][o][((w0 + jj) * PER + e4) / 4u] = v;                             \
            }                                                                               \
        }                                                                                   \
        if (plane < RX_QMV_CH) xs[slot][plane] = xR[r];                                     \
    }

    float acc = 0.0f;
    // the chain over one chunk: w = tile value == R(deq), the dequantised weight. Full
    // chunks load 16 elements (4 + 4 float4s) ahead of their 16 FMAs, which stay in k
    // order; a partial last chunk is scalar.
#define RX_QMV_CONSUME(slot, c)                                                             \
    if (consumer && (c) < nch) {                                                            \
        const uint kmax = min(uint(RX_QMV_CH), K - (c) * RX_QMV_CH);                        \
        if (kmax == RX_QMV_CH) {                                                            \
            for (uint e0 = 0; e0 < RX_QMV_CH / 4u; e0 += 4u) {                              \
                float4 xv[4], wv[4];                                                        \
                for (uint u = 0; u < 4u; ++u) {                                             \
                    xv[u] = *(threadgroup const float4*)&xs[slot][4u * (e0 + u)];           \
                    wv[u] = tile[slot][tid][e0 + u];                                        \
                }                                                                           \
                for (uint u = 0; u < 4u; ++u) {                                             \
                    acc = fma(xv[u].x, wv[u].x, acc);                                       \
                    acc = fma(xv[u].y, wv[u].y, acc);                                       \
                    acc = fma(xv[u].z, wv[u].z, acc);                                       \
                    acc = fma(xv[u].w, wv[u].w, acc);                                       \
                }                                                                           \
            }                                                                               \
        } else {                                                                            \
            for (uint e = 0; e < kmax; ++e) acc = fma(xs[slot][e], tile[slot][tid][e / 4u][e % 4u], acc); \
        }                                                                                   \
    }

    _Pragma("unroll") for (uint r = 0; r < RX_QMV_D; ++r) { RX_QMV_LOAD(r, r) }
    RX_QMV_FILL(0, 0)
    RX_QMV_LOAD(0, uint(RX_QMV_D))
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // step c: the consumer runs chunk c (slot c % 2) while producers dequantise chunk c + 1
    // (register set (c + 1) % D) into the other slot and load chunk c + 1 + D into that set
#define RX_QMV_STEP(i)                                                                      \
    RX_QMV_CONSUME((i) % 2u, c + (i))                                                       \
    if (c + (i) + 1u < nch) { RX_QMV_FILL(((i) + 1u) % RX_QMV_D, ((i) + 1u) % 2u) }         \
    RX_QMV_LOAD(((i) + 1u) % RX_QMV_D, c + (i) + 1u + RX_QMV_D)                             \
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint c = 0; c < nch; c += RX_QMV_D) {
        RX_QMV_STEP(0u)
        RX_QMV_STEP(1u)
    }
    static_assert(RX_QMV_D == 2, "the loop body above runs RX_QMV_D steps");
#undef RX_QMV_STEP
#undef RX_QMV_LOAD
#undef RX_QMV_FILL
#undef RX_QMV_CONSUME
    if (consumer && n0 + tid < N) C[c_base + n0 + tid] = T::store(acc);
}

// The affine row (qmatvec, gather_qmatvec): weight planes WQ/S/Bz already offset to the
// N x K matrix used.
template <typename T, uint BITS, uint GROUP>
static inline void rx_qmatvec_row(device const typename T::bits* A, long a_base, long a_cs,
                                  device const uint* WQ, device const typename T::bits* S,
                                  device const typename T::bits* Bz, uint N, uint K,
                                  device typename T::bits* C, ulong c_base, uint n0, uint tid,
                                  threadgroup RxQmvSmem<typename T::bits>& sm) {
    const RxQmvAffine<T, BITS, GROUP> src{WQ, S, Bz, K};
    rx_qmv_row<T>(A, a_base, a_cs, src, N, K, C, c_base, n0, tid, sm);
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
