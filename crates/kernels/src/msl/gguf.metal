// GGUF block quantisation (Q8_0, Q4_K, Q6_K) over rustmlx's aligned planes. Twin of
// crates/reference/src/gguf.rs; see docs/FP_CONTRACT.md "GGUF quantisation".
//   Q8_0: w = R(d * q)
//   Q4_K: d1 = d * sc; m1 = dmin * m; w = R(d1 * q - m1)     (contract(off): separate ops)
//   Q6_K: w = R((d * sc) * (q - 32))
// gguf_qmatmul(x, W) := matmul(x, dequantize(W, T).T). Planes: QS = u32 quant words
// [N, K/PER]; META = Q8_0 f16 d [N, K/32], Q4_K header words [N, 4*K/256], or Q6_K
// d/scale/qh words [N, 21*K/256].
//
// A format is a policy: `meta(...)` gives the per-word parameters (`Meta`) of the word that
// holds element k (each word lies in one block / sub-block), `deq(w, e, m)` the f32 value of
// element e of the word. All products are exact; only Q4_K's subtract rounds.

// (a, b): Q8_0 (d, 0); Q4_K (d * sc, dmin * m)
struct RxGgufAB {
    float a, b;
};

struct RxGgufQ8_0 {
    static constant constexpr uint PER = 4;
    typedef RxGgufAB Meta;
    static inline Meta none() { return Meta{0.0f, 0.0f}; }
    static inline Meta meta(device const uint* M, uint col, uint k, uint K) {
        device const ushort* d = (device const ushort*)M;
        return Meta{float(as_type<half>(d[ulong(col) * (K / 32u) + k / 32u])), 0.0f}; // exact widening
    }
    static inline float deq(uint w, uint e, Meta m) {
        const float q = float(as_type<char>(uchar((w >> (8u * e)) & 0xffu))); // exact
        return m.a * q;
    }
};

struct RxGgufQ4K {
    static constant constexpr uint PER = 8;
    static inline uint sbyte(uint s0, uint s1, uint s2, uint i) {
        const uint w = i < 4u ? s0 : (i < 8u ? s1 : s2);
        return (w >> (8u * (i & 3u))) & 0xffu;
    }
    typedef RxGgufAB Meta;
    static inline Meta none() { return Meta{0.0f, 0.0f}; }
    static inline Meta meta(device const uint* M, uint col, uint k, uint K) {
        const ulong h = ulong(col) * (4u * (K / 256u)) + 4u * (k / 256u);
        const uint h0 = M[h], s0 = M[h + 1], s1 = M[h + 2], s2 = M[h + 3];
        const float d = float(as_type<half>(ushort(h0 & 0xffffu)));
        const float dmin = float(as_type<half>(ushort(h0 >> 16)));
        const uint j = (k % 256u) / 32u;
        uint sc, m;
        if (j < 4u) {
            sc = sbyte(s0, s1, s2, j) & 63u;
            m = sbyte(s0, s1, s2, j + 4u) & 63u;
        } else {
            sc = (sbyte(s0, s1, s2, j + 4u) & 0xfu) | ((sbyte(s0, s1, s2, j - 4u) >> 6) << 4);
            m = (sbyte(s0, s1, s2, j + 4u) >> 4) | ((sbyte(s0, s1, s2, j) >> 6) << 4);
        }
        return Meta{d * float(sc), dmin * float(m)};
    }
    static inline float deq(uint w, uint e, Meta m) {
        const float q = float((w >> (4u * e)) & 0xfu); // exact
        return m.a * q - m.b;
    }
};

// a = d * sc (exact); h = the word's 8 high 2-bit pairs (element e at bits 2e)
struct RxGgufQ6KMeta {
    float a;
    uint h;
};

struct RxGgufQ6K {
    static constant constexpr uint PER = 8;
    typedef RxGgufQ6KMeta Meta;
    static inline Meta none() { return Meta{0.0f, 0u}; }
    static inline Meta meta(device const uint* M, uint col, uint k, uint K) {
        const ulong h = ulong(col) * (21u * (K / 256u)) + 21u * (k / 256u);
        const uint s = (k % 256u) / 16u;
        const float d = float(as_type<half>(ushort(M[h] & 0xffffu)));                   // exact widening
        const float sc = float(as_type<char>(uchar((M[h + 1u + s / 4u] >> (8u * (s % 4u))) & 0xffu))); // exact
        return Meta{d * sc, (M[h + 5u + s] >> (2u * (k & 8u))) & 0xffffu}; // pairs of word k / 8
    }
    static inline float deq(uint w, uint e, Meta m) {
        const uint q = ((w >> (4u * e)) & 0xfu) | (((m.h >> (2u * e)) & 3u) << 4);
        return m.a * float(int(q) - 32); // q - 32 exact
    }
};

// R(w[n, k]) as an f32 value.
template <typename T, typename F>
static inline float rx_gguf_at(device const uint* QS, device const uint* M, uint n, uint k, uint K) {
    const typename F::Meta m = F::meta(M, n, k, K);
    const uint w = QS[ulong(n) * (K / F::PER) + k / F::PER];
    return T::load(T::store(F::deq(w, k % F::PER, m)));
}

// y [N, K] = dequantised weights in T
template <typename T, typename F>
[[kernel]] void gguf_dequantize(device const uint*       QS [[buffer(0)]],
                                device const uint*       M  [[buffer(1)]],
                                device typename T::bits* y  [[buffer(2)]],
                                constant uint& n_rows [[buffer(3)]],
                                constant uint& K      [[buffer(4)]],
                                uint i [[thread_position_in_grid]]) {
    if (i >= n_rows * K) return;
    y[i] = T::store(rx_gguf_at<T, F>(QS, M, i / K, i % K, K));
}

// Y [batch, M, N] = X [batch, M, K] @ dequantize(W [N, K]).T  (tiled; prefill). Its own
// 32x32 tile on 16x16 threads, 2x2 outputs each (independent of the dense matmul's tiles):
// each output is one FMA chain in k order from +0, stopping at K.
constant constexpr uint RX_GG_T = 32;
constant constexpr uint RX_GG_W = 16;
template <typename T, typename F>
[[kernel]] void gguf_qmatmul(device const typename T::bits* A  [[buffer(0)]],
                             device const uint*             QS [[buffer(1)]],
                             device const uint*             MT [[buffer(2)]],
                             device typename T::bits*       C  [[buffer(3)]],
                             constant RxMatmulParams&       P  [[buffer(4)]],
                             uint3 tg [[threadgroup_position_in_grid]],
                             uint3 lt [[thread_position_in_threadgroup]]) {
    threadgroup float As[RX_GG_T][RX_GG_T];
    threadgroup float Bs[RX_GG_T][RX_GG_T];
    const uint row0 = tg.y * RX_GG_T, col0 = tg.x * RX_GG_T, bz = tg.z;
    const long a_base = P.a_off + long(bz) * P.a_bs;
    const uint tid = lt.y * RX_GG_W + lt.x;

    float acc[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
    for (uint k0 = 0; k0 < P.k; k0 += RX_GG_T) {
        for (uint e = tid; e < RX_GG_T * RX_GG_T; e += RX_GG_W * RX_GG_W) {
            uint r = e / RX_GG_T, c = e % RX_GG_T;
            uint gr = row0 + r, gk = k0 + c;
            As[r][c] = (gr < P.m && gk < P.k) ? T::load(A[a_base + long(gr) * P.a_rs + long(gk) * P.a_cs]) : 0.0f;
            uint gk2 = k0 + r, gn = col0 + c;
            Bs[r][c] = (gk2 < P.k && gn < P.n) ? rx_gguf_at<T, F>(QS, MT, gn, gk2, P.k) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint kmax = min(RX_GG_T, P.k - k0); // never fma against padding
        for (uint kk = 0; kk < kmax; ++kk) {
            for (uint i = 0; i < 2; ++i) {
                for (uint j = 0; j < 2; ++j) {
                    acc[i][j] = fma(As[lt.y + i * RX_GG_W][kk], Bs[kk][lt.x + j * RX_GG_W], acc[i][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = 0; i < 2; ++i) {
        for (uint j = 0; j < 2; ++j) {
            uint r = row0 + lt.y + i * RX_GG_W, c = col0 + lt.x + j * RX_GG_W;
            if (r < P.m && c < P.n) C[(ulong(bz) * P.m + r) * P.n + c] = T::store(acc[i][j]);
        }
    }
}

// Matrix-vector form for few rows (decode), the schedule of `qmatvec` in quant.metal:
// 1 consumer simdgroup (lane = one of 32 output columns) runs only the serial FMA chain in
// k order over a double-buffered threadgroup tile of dequantised dtype bits; RX_QMV_NP
// producer simdgroups dequantise the next 64-element chunk (and x) with their device loads
// two chunks ahead. Bit-identical to gguf_qmatmul: same chains, same w = R(...), no split-K.
// Grid: (ceil(N / 32), rows); 32 * (1 + RX_QMV_NP) threads.
template <typename T, typename F>
[[kernel]] void gguf_qmatvec(device const typename T::bits* A  [[buffer(0)]],
                             device const uint*             QS [[buffer(1)]],
                             device const uint*             MT [[buffer(2)]],
                             device typename T::bits*       C  [[buffer(3)]],
                             constant RxMatmulParams&       P  [[buffer(4)]],
                             uint3 tg  [[threadgroup_position_in_grid]],
                             uint3 lt  [[thread_position_in_threadgroup]]) {
    typedef typename T::bits Bits;
    constexpr uint CH = 64u;
    constexpr uint PER = F::PER;
    constexpr uint WPC = CH / PER;                      // words per row per chunk
    constexpr uint NPL = 32u * RX_QMV_NP;               // producer lanes
    constexpr uint JPL = (32u * WPC + NPL - 1u) / NPL;  // word jobs per producer lane
    threadgroup Bits  tile[2][CH][32];
    threadgroup float xs[2][CH];

    const uint tid = lt.x;
    const bool consumer = tid < 32u;
    const uint plane = tid - 32u;
    const uint n0 = tg.x * 32u, r = tg.y, bz = r / P.m, i = r % P.m;
    const long a_base = P.a_off + long(bz) * P.a_bs + long(i) * P.a_rs;
    const uint K = P.k, wpr = K / PER;
    const uint nch = (K + CH - 1u) / CH;

    typedef typename F::Meta Meta;
    uint wA[JPL], wB[JPL];
    Meta mA[JPL], mB[JPL];
    float xA = 0.0f, xB = 0.0f;

#define RX_GQ_LOAD(W, MM, XV, c)                                                            \
    if (!consumer) {                                                                        \
        for (uint jj = 0; jj < JPL; ++jj) {                                                 \
            const uint j = plane + jj * NPL, o = j / WPC, w = j % WPC;                      \
            const uint col = n0 + o, k = (c) * CH + w * PER;                                \
            const bool ok = j < 32u * WPC && col < P.n && (c) < nch && k < K;               \
            W[jj] = ok ? QS[ulong(col) * wpr + k / PER] : 0u;                               \
            if (ok) { MM[jj] = F::meta(MT, col, k, K); } else { MM[jj] = F::none(); }        \
        }                                                                                   \
        const uint kx = (c) * CH + plane;                                                   \
        XV = (plane < CH && (c) < nch && kx < K) ? T::load(A[a_base + long(kx) * P.a_cs]) : 0.0f; \
    }
#define RX_GQ_FILL(W, MM, XV, slot)                                                         \
    if (!consumer) {                                                                        \
        for (uint jj = 0; jj < JPL; ++jj) {                                                 \
            const uint j = plane + jj * NPL, o = j / WPC, w = j % WPC;                      \
            if (j < 32u * WPC) {                                                            \
                for (uint e = 0; e < PER; ++e) {                                            \
                    tile[slot][w * PER + e][o] = T::store(F::deq(W[jj], e, MM[jj]));      \
                }                                                                           \
            }                                                                               \
        }                                                                                   \
        if (plane < CH) xs[slot][plane] = XV;                                               \
    }

    float acc = 0.0f;
#define RX_GQ_U 16
#define RX_GQ_CONSUME(slot, c)                                                              \
    if (consumer && (c) < nch) {                                                            \
        const uint kmax = min(CH, K - (c) * CH);                                            \
        if (kmax == CH) {                                                                   \
            for (uint e0 = 0; e0 < CH; e0 += RX_GQ_U) {                                     \
                float xv[RX_GQ_U], wv[RX_GQ_U];                                             \
                for (uint u = 0; u < RX_GQ_U; ++u) {                                        \
                    xv[u] = xs[slot][e0 + u];                                               \
                    wv[u] = T::load(tile[slot][e0 + u][tid]);                               \
                }                                                                           \
                for (uint u = 0; u < RX_GQ_U; ++u) acc = fma(xv[u], wv[u], acc);            \
            }                                                                               \
        } else {                                                                            \
            for (uint e = 0; e < kmax; ++e) acc = fma(xs[slot][e], T::load(tile[slot][e][tid]), acc); \
        }                                                                                   \
    }

    RX_GQ_LOAD(wA, mA, xA, 0u)
    RX_GQ_LOAD(wB, mB, xB, 1u)
    RX_GQ_FILL(wA, mA, xA, 0)
    RX_GQ_LOAD(wA, mA, xA, 2u)
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint c = 0; c < nch; c += 2) {
        RX_GQ_CONSUME(0, c)
        if (c + 1 < nch) { RX_GQ_FILL(wB, mB, xB, 1) }
        RX_GQ_LOAD(wB, mB, xB, c + 3u)
        threadgroup_barrier(mem_flags::mem_threadgroup);
        RX_GQ_CONSUME(1, c + 1)
        if (c + 2 < nch) { RX_GQ_FILL(wA, mA, xA, 0) }
        RX_GQ_LOAD(wA, mA, xA, c + 4u)
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#undef RX_GQ_LOAD
#undef RX_GQ_FILL
#undef RX_GQ_CONSUME
#undef RX_GQ_U
    if (consumer && n0 + tid < P.n) C[ulong(r) * P.n + n0 + tid] = T::store(acc);
}

#define RX_INST_GGUF(FN, F, TN, T)                                       \
    RX_INSTANTIATE("gguf_dequantize_" #FN "_" #TN, gguf_dequantize, T, F) \
    RX_INSTANTIATE("gguf_qmatmul_" #FN "_" #TN, gguf_qmatmul, T, F)       \
    RX_INSTANTIATE("gguf_qmatvec_" #FN "_" #TN, gguf_qmatvec, T, F)

RX_INST_GGUF(q8_0, RxGgufQ8_0, f32, RxF32)
RX_INST_GGUF(q8_0, RxGgufQ8_0, f16, RxF16)
RX_INST_GGUF(q8_0, RxGgufQ8_0, bf16, RxBF16)
RX_INST_GGUF(q4_k, RxGgufQ4K, f32, RxF32)
RX_INST_GGUF(q4_k, RxGgufQ4K, f16, RxF16)
RX_INST_GGUF(q4_k, RxGgufQ4K, bf16, RxBF16)
RX_INST_GGUF(q6_k, RxGgufQ6K, f32, RxF32)
RX_INST_GGUF(q6_k, RxGgufQ6K, f16, RxF16)
RX_INST_GGUF(q6_k, RxGgufQ6K, bf16, RxBF16)
