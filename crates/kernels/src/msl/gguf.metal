// GGUF block quantisation (Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL,
// IQ4_XS) over rustmlx's aligned planes. Twin of crates/reference/src/gguf.rs; see
// docs/FP_CONTRACT.md "GGUF quantisation".
//   Q8_0: w = R(d * q)
//   Q4_0: w = R((q - 8) * d);  Q5_0: w = R((q - 16) * d);  Q4_1, Q5_1: w = R(q * d + m)
//   Q2_K: dl = d * sc; ml = dmin * mn; w = R(dl * q - ml)
//   Q3_K: dl = d * (s - 32); w = R(dl * q), q in [-4, 3]
//   Q4_K, Q5_K: d1 = d * sc; m1 = dmin * m; w = R(d1 * q - m1)
//   Q6_K: w = R((d * sc) * (q - 32))
//   IQ4_NL: w = R(d * kv[q]);  IQ4_XS: dl = d * (ls - 32); w = R(dl * kv[q])
// gguf_dequantize rounds each value to T (R above). gguf_qmatmul / gguf_qmatvec use the f32
// value before R in 256-element K-segment chains folded in order, one rounding to T
// (docs/FP_CONTRACT.md "Quantised matmul family"). Planes: QS = u32 quant words
// [N, K/PER] (8-bit: PER 4; 4-bit: 8; 2-bit: 16, the MLX packing orders); META = an F16 d
// plane [N, K/32] (Q8_0, Q4_0, IQ4_NL) or u32 words [N, meta_per_block * K/QK] laid out
// as `reference::gguf::repack` documents.
//
// A format is a policy: `meta(...)` gives the per-word parameters (`Meta`) of the word that
// holds element k (each word lies in one block / scale group), `deq(w, e, m)` the f32 value
// of element e of the word. All products are exact; only the subtract (Q2_K, Q4_K, Q5_K)
// or add (Q4_1, Q5_1) rounds.

// The matrix-vector and tiled kernels take a format's parameters once per 16 elements:
//   seg(M, col, k, K)  the parameters of the 16 elements from k (k % 16 == 0; every format's
//                      scale group is a multiple of 16, so they share one scale and minimum)
//   word(m, j)         those of word j among them: meta(M, col, k + j * PER, K)
// Formats without per-word high bits: seg == meta, word == m.
#define RX_GG_SEG_IS_META                                                                      \
    static inline Meta seg(device const uint* M, uint col, uint k, uint K) { return meta(M, col, k, K); } \
    static inline Meta word(Meta m, uint) { return m; }

// (a, b): Q8_0 (d, 0); Q4_K (d * sc, dmin * m)
struct RxGgufAB {
    float a, b;
};

struct RxGgufQ8_0 {
    static constant constexpr uint PER = 4;
    typedef RxGgufAB Meta;
    static inline Meta none() { return Meta{0.0f, 0.0f}; }
    RX_GG_SEG_IS_META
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
    RX_GG_SEG_IS_META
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
    // h = the pairs of both words (deq reads bits 0..15 only)
    static inline Meta seg(device const uint* M, uint col, uint k, uint K) {
        Meta m = meta(M, col, k, K);
        m.h = M[ulong(col) * (21u * (K / 256u)) + 21u * (k / 256u) + 5u + (k % 256u) / 16u];
        return m;
    }
    static inline Meta word(Meta m, uint j) { return Meta{m.a, m.h >> (16u * j)}; }
    static inline float deq(uint w, uint e, Meta m) {
        const uint q = ((w >> (4u * e)) & 0xfu) | (((m.h >> (2u * e)) & 3u) << 4);
        return m.a * float(int(q) - 32); // q - 32 exact
    }
};

// ---- further formats (FP_CONTRACT "GGUF quantisation"): same policy shape ----------------

// exact widening of the low 16 bits of `w` as f16
static inline float rx_gg_half(uint w) {
    return float(as_type<half>(ushort(w & 0xffffu)));
}

// IQ4_NL / IQ4_XS grid (llama.cpp kvalues_iq4nl)
constant char RX_IQ4NL[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

// a = d (or d * scale), b = m (Q4_1/Q5_1 min, Q2_K/Q5_K dmin * min), h = the word's high bits
struct RxGgufABH {
    float a, b;
    uint h;
};

// Q4_0 (meta F16 d [N, K/32]): w = R((q - 8) * d)
struct RxGgufQ4_0 {
    static constant constexpr uint PER = 8;
    typedef RxGgufAB Meta;
    static inline Meta none() { return Meta{0.0f, 0.0f}; }
    RX_GG_SEG_IS_META
    static inline Meta meta(device const uint* M, uint col, uint k, uint K) {
        return RxGgufQ8_0::meta(M, col, k, K);
    }
    static inline float deq(uint w, uint e, Meta m) {
        return float(int((w >> (4u * e)) & 0xfu) - 8) * m.a; // exact
    }
};

// IQ4_NL (meta F16 d [N, K/32]): w = R(d * kv[q])
struct RxGgufIQ4NL {
    static constant constexpr uint PER = 8;
    typedef RxGgufAB Meta;
    static inline Meta none() { return Meta{0.0f, 0.0f}; }
    RX_GG_SEG_IS_META
    static inline Meta meta(device const uint* M, uint col, uint k, uint K) {
        return RxGgufQ8_0::meta(M, col, k, K);
    }
    static inline float deq(uint w, uint e, Meta m) {
        return m.a * float(RX_IQ4NL[(w >> (4u * e)) & 0xfu]); // exact
    }
};

// Q4_1 (meta U32 d | m << 16 [N, K/32]): w = R(q * d + m)
struct RxGgufQ4_1 {
    static constant constexpr uint PER = 8;
    typedef RxGgufAB Meta;
    static inline Meta none() { return Meta{0.0f, 0.0f}; }
    RX_GG_SEG_IS_META
    static inline Meta meta(device const uint* M, uint col, uint k, uint K) {
        const uint h0 = M[ulong(col) * (K / 32u) + k / 32u];
        return Meta{rx_gg_half(h0), rx_gg_half(h0 >> 16)};
    }
    static inline float deq(uint w, uint e, Meta m) {
        return float((w >> (4u * e)) & 0xfu) * m.a + m.b; // product exact: the add is the rounding
    }
};

// Q5_0 / Q5_1 (meta U32 [N, 2*K/32]: d (| m << 16), qh): fifth bit of element e = bit e of qh
template <bool MIN>
struct RxGgufQ5L {
    static constant constexpr uint PER = 8;
    typedef RxGgufABH Meta;
    static inline Meta none() { return Meta{0.0f, 0.0f, 0u}; }
    static inline Meta meta(device const uint* M, uint col, uint k, uint K) {
        const ulong b = ulong(col) * (2u * (K / 32u)) + 2u * (k / 32u);
        const uint h0 = M[b];
        return Meta{rx_gg_half(h0), MIN ? rx_gg_half(h0 >> 16) : 0.0f, (M[b + 1u] >> (k & 24u)) & 0xffu};
    }
    // h = the fifth bits of both words from bit 0 (deq reads bits 0..7 only)
    static inline Meta seg(device const uint* M, uint col, uint k, uint K) {
        Meta m = meta(M, col, k, K);
        m.h = M[ulong(col) * (2u * (K / 32u)) + 2u * (k / 32u) + 1u] >> (k & 24u);
        return m;
    }
    static inline Meta word(Meta m, uint j) { return Meta{m.a, m.b, m.h >> (8u * j)}; }
    static inline float deq(uint w, uint e, Meta m) {
        const uint q = ((w >> (4u * e)) & 0xfu) | (((m.h >> e) & 1u) << 4);
        if (MIN) return float(q) * m.a + m.b;
        return float(int(q) - 16) * m.a; // exact
    }
};

// Q2_K (PER 16; meta U32 [N, 5*K/256]: d | dmin << 16, 4 scale words):
// dl = d * (sc & 15); ml = dmin * (sc >> 4); w = R(dl * q - ml)
struct RxGgufQ2K {
    static constant constexpr uint PER = 16;
    typedef RxGgufAB Meta;
    static inline Meta none() { return Meta{0.0f, 0.0f}; }
    RX_GG_SEG_IS_META
    static inline Meta meta(device const uint* M, uint col, uint k, uint K) {
        const ulong b = ulong(col) * (5u * (K / 256u)) + 5u * (k / 256u);
        const uint i = (k % 256u) / 16u;
        const uint h0 = M[b], sc = (M[b + 1u + i / 4u] >> (8u * (i % 4u))) & 0xffu;
        return Meta{rx_gg_half(h0) * float(sc & 0xfu), rx_gg_half(h0 >> 16) * float(sc >> 4)}; // exact
    }
    static inline float deq(uint w, uint e, Meta m) {
        return m.a * float((w >> (2u * e)) & 3u) - m.b; // product exact: the subtract is the rounding
    }
};

// Q3_K (PER 16; meta U32 [N, 12*K/256]: d, 3 scale words, 8 hmask words):
// dl = d * (s - 32); w = R(dl * (lo - (hbit ? 0 : 4)))
struct RxGgufQ3K {
    static constant constexpr uint PER = 16;
    typedef RxGgufQ6KMeta Meta; // a = dl, h = the word's 16 hmask bits
    static inline Meta none() { return Meta{0.0f, 0u}; }
    RX_GG_SEG_IS_META // one word of 16 elements
    static inline uint sbyte(device const uint* S, uint i) { return (S[i / 4u] >> (8u * (i % 4u))) & 0xffu; }
    static inline Meta meta(device const uint* M, uint col, uint k, uint K) {
        const ulong b = ulong(col) * (12u * (K / 256u)) + 12u * (k / 256u);
        const uint kb = k % 256u, i = kb / 16u;
        device const uint* S = M + b + 1u;
        const uint low4 = i < 8u ? (sbyte(S, i) & 0xfu) : (sbyte(S, i - 8u) >> 4);
        const uint high2 = (sbyte(S, 8u + (i & 3u)) >> (2u * (i / 4u))) & 3u;
        const float dl = rx_gg_half(M[b]) * float(int(low4 | (high2 << 4)) - 32); // exact
        return Meta{dl, (M[b + 4u + kb / 32u] >> (kb & 16u)) & 0xffffu};
    }
    static inline float deq(uint w, uint e, Meta m) {
        const int q = int((w >> (2u * e)) & 3u) - (((m.h >> e) & 1u) ? 0 : 4);
        return m.a * float(q); // exact
    }
};

// Q5_K (meta U32 [N, 12*K/256]: the Q4_K header words, then 8 high-bit words)
struct RxGgufQ5K {
    static constant constexpr uint PER = 8;
    typedef RxGgufABH Meta;
    static inline Meta none() { return Meta{0.0f, 0.0f, 0u}; }
    static inline Meta meta(device const uint* M, uint col, uint k, uint K) {
        // the Q4_K header parser over a 12-word stride: same (d * sc, dmin * m)
        const ulong b = ulong(col) * (12u * (K / 256u)) + 12u * (k / 256u);
        const uint h0 = M[b], s0 = M[b + 1u], s1 = M[b + 2u], s2 = M[b + 3u];
        const uint j = (k % 256u) / 32u;
        uint sc, mn;
        if (j < 4u) {
            sc = RxGgufQ4K::sbyte(s0, s1, s2, j) & 63u;
            mn = RxGgufQ4K::sbyte(s0, s1, s2, j + 4u) & 63u;
        } else {
            sc = (RxGgufQ4K::sbyte(s0, s1, s2, j + 4u) & 0xfu) | ((RxGgufQ4K::sbyte(s0, s1, s2, j - 4u) >> 6) << 4);
            mn = (RxGgufQ4K::sbyte(s0, s1, s2, j + 4u) >> 4) | ((RxGgufQ4K::sbyte(s0, s1, s2, j) >> 6) << 4);
        }
        return Meta{rx_gg_half(h0) * float(sc), rx_gg_half(h0 >> 16) * float(mn), (M[b + 4u + j] >> (k & 24u)) & 0xffu};
    }
    // h = the fifth bits of both words from bit 0 (deq reads bits 0..7 only)
    static inline Meta seg(device const uint* M, uint col, uint k, uint K) {
        Meta m = meta(M, col, k, K);
        m.h = M[ulong(col) * (12u * (K / 256u)) + 12u * (k / 256u) + 4u + (k % 256u) / 32u] >> (k & 24u);
        return m;
    }
    static inline Meta word(Meta m, uint j) { return Meta{m.a, m.b, m.h >> (8u * j)}; }
    static inline float deq(uint w, uint e, Meta m) {
        const uint q = ((w >> (4u * e)) & 0xfu) | (((m.h >> e) & 1u) << 4);
        return m.a * float(q) - m.b; // product exact: the subtract is the rounding
    }
};

// IQ4_XS (meta U32 [N, 2*K/256]: d | scales_h << 16, scales_l): dl = d * (ls - 32); w = R(dl * kv[q])
struct RxGgufIQ4XS {
    static constant constexpr uint PER = 8;
    typedef RxGgufAB Meta;
    static inline Meta none() { return Meta{0.0f, 0.0f}; }
    RX_GG_SEG_IS_META
    static inline Meta meta(device const uint* M, uint col, uint k, uint K) {
        const ulong b = ulong(col) * (2u * (K / 256u)) + 2u * (k / 256u);
        const uint h0 = M[b], ib = (k % 256u) / 32u;
        const uint ls = ((M[b + 1u] >> (4u * ib)) & 0xfu) | (((h0 >> (16u + 2u * ib)) & 3u) << 4);
        return Meta{rx_gg_half(h0) * float(int(ls) - 32), 0.0f}; // exact
    }
    static inline float deq(uint w, uint e, Meta m) {
        return m.a * float(RX_IQ4NL[(w >> (4u * e)) & 0xfu]); // exact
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
    if (i >= n_rows * K) return; // no uint overflow: the host refuses n_rows * K >= 2^32 (eval.rs, Prim::GgufDequantize)
    y[i] = T::store(rx_gguf_at<T, F>(QS, M, i / K, i % K, K));
}

// Fast 16-element-per-thread f32 dequantiser (`K % 16 == 0`) for transient multi-row prefill
// scratch before `seg_matmul_f32`: calls `F::seg` once per 16-element sub-segment instead of
// `F::meta` per element, writing 0-ULP identical `RxF32` bits.
template <typename F>
[[kernel]] void gguf_dequantize_seg16_f32(device const uint* QS     [[buffer(0)]],
                                          device const uint* MT     [[buffer(1)]],
                                          device uint*       Y      [[buffer(2)]],
                                          constant uint&     n_rows [[buffer(3)]],
                                          constant uint&     K      [[buffer(4)]],
                                          uint s [[thread_position_in_grid]]) {
    const uint sp_row = K / 16u;
    if (s >= n_rows * sp_row) return;
    const uint col = s / sp_row, k0 = (s % sp_row) * 16u;
    const typename F::Meta m = F::seg(MT, col, k0, K);
    const ulong wi = ulong(col) * (K / F::PER) + k0 / F::PER;
    const ulong yo = ulong(col) * K + k0;
    _Pragma("unroll") for (uint jj = 0; jj < 16u / F::PER; ++jj) {
        const uint w = QS[wi + jj];
        const typename F::Meta mw = F::word(m, jj);
        _Pragma("unroll") for (uint e = 0; e < F::PER; ++e) {
            Y[yo + jj * F::PER + e] = RxF32::store(F::deq(w, e, mw));
        }
    }
}

// Dequantising B-tile loader for the tiled matmul core (prefill): B[k][n] = w[n, k] for a
// BK x BN tile, BK = 16, so a column's k tile is one 16-element segment (K is a multiple of
// the block size, so k tiles are always full). Each of the first BN threads (tid < BN) takes
// one column `col = col0 + tid`, loads its WPT = 16 / PER consecutive words and segment
// parameters once (`F::seg`, zero duplicate metadata reads across threads), and writes
// conflict-free column `tid` in threadgroup SRAM.
template <typename T, typename C, typename F>
struct RxGgufTile {
    enum : uint {
        PER = F::PER,
        WPT = C::BK / PER,
        TP_COL = C::NT / C::BN,
        GRP = WPT < TP_COL ? WPT : TP_COL,
        W_SUB = WPT / GRP,
    };
    static_assert(C::BK == 16u && C::NT >= C::BN && (C::NT % C::BN) == 0u && 16u % F::PER == 0u && (WPT % GRP) == 0u,
                  "GRP threads per column partition each 16-element GGUF segment");
    typedef typename F::Meta Meta;
    device const uint* QS;
    device const uint* MT;
    uint n_lim, K;
    uint c0; // first stored row (the gathered kernels: expert e's rows start at e * N)
    uint w[W_SUB];
    Meta m;

    void fetch(uint col0, uint k0, uint tid) thread {
        const uint col_l = tid % C::BN, sub = tid / C::BN, jj0 = sub * W_SUB;
        const uint col = col0 + col_l;
        const bool ok = sub < GRP && col < n_lim;
        const ulong wi = ulong(c0 + col) * (K / PER) + k0 / PER + jj0;
        if (ok) {
            if (W_SUB == 4u) {
                const packed_uint4 v = *(device const packed_uint4*)(QS + wi);
                _Pragma("unroll") for (uint jj = 0; jj < W_SUB; ++jj) w[jj] = v[jj];
            } else if (W_SUB == 2u) {
                const packed_uint2 v = *(device const packed_uint2*)(QS + wi);
                _Pragma("unroll") for (uint jj = 0; jj < W_SUB; ++jj) w[jj] = v[jj];
            } else {
                _Pragma("unroll") for (uint jj = 0; jj < W_SUB; ++jj) w[jj] = QS[wi + jj];
            }
            m = F::seg(MT, c0 + col, k0, K);
        } else {
            _Pragma("unroll") for (uint jj = 0; jj < W_SUB; ++jj) w[jj] = 0u;
            m = F::none();
        }
    }
    void commit(threadgroup float (*S)[C::BN], uint tid) const thread {
        const uint col_l = tid % C::BN, sub = tid / C::BN, jj0 = sub * W_SUB;
        if (sub < GRP) {
            _Pragma("unroll") for (uint jj = 0; jj < W_SUB; ++jj) {
                const Meta mw = F::word(m, jj0 + jj);
                _Pragma("unroll") for (uint e = 0; e < PER; ++e) {
                    S[(jj0 + jj) * PER + e][col_l] = F::deq(w[jj], e, mw);
                }
            }
        }
    }
};

// Y [batch, M, N] = gguf_matmul(X [batch, M, K], W [N, K]) (prefill): the tiled core
// (`rx_mm_tiles`) with the B tile dequantised on the fly to f32 and the chains segmented
// (SEG = RX_QSEG), as the affine `qmatmul`. Grid (ceil(N / C::BN), ceil(M / C::BM), batch),
// C::WX x C::WY threads.
template <typename T, typename F, typename C, bool PF>
[[kernel]] void gguf_qmatmul(device const typename T::bits* A  [[buffer(0)]],
                             device const uint*             QS [[buffer(1)]],
                             device const uint*             MT [[buffer(2)]],
                             device typename T::bits*       Y  [[buffer(3)]],
                             constant RxMatmulParams&       P  [[buffer(4)]],
                             uint3 tg [[threadgroup_position_in_grid]],
                             uint3 lt [[thread_position_in_threadgroup]]) {
    threadgroup RxMmSmem<C> sm;
    const uint row0 = tg.y * C::BM, col0 = tg.x * C::BN, bz = tg.z;
    RxStridedTile<T, C, C::BM> la = rx_strided_tile<T, C, C::BM>(A, P.a_off + long(bz) * P.a_bs, P.a_rs, P.a_cs, P.m, P.k, true);
    RxGgufTile<T, C, F> lb{QS, MT, P.n, P.k, 0u};
    RxStoreEpi<T> st{Y};
    RxLinearEpi<T, RxStoreEpi<T>> epi{st, ulong(bz) * P.m * P.n, P.n};
    rx_mm_tiles<T, C, PF, RX_QSEG>(la, lb, P.m, P.n, P.k, row0, col0, lt, sm, epi);
}

// Transposed dequantising GGUF B-tile loader for `dx = g @ gguf_dequantize(W)`
// (FP_CONTRACT_QMATMUL_T.md): B[nn][c] = rx_gguf_at<T, F>(QS, MT, c0 + n0 + nn, col0 + c, k_cols)
// for a BK x BN (16 x 64) tile. Threads 0..63 each stage one 16-element sub-segment
// (nn = tid / 4 in 0..16, s = tid % 4 in 0..4, k_seg = col0 + s * 16), loading parameters once via
// F::seg and rounding each element to T (`T::load(T::store(...))`).
template <typename T, typename C, typename F>
struct RxGgufTileT {
    enum : uint {
        PER = F::PER,
        WPT = 16u / F::PER,
    };
    static_assert(C::BK == 16u && C::BN == 64u && C::NT >= 64u && 16u % F::PER == 0u,
                  "64 threads cover 16 rows x four 16-element k sub-segments");
    typedef typename F::Meta Meta;
    device const uint* QS;
    device const uint* MT;
    uint n_rows, k_cols;
    uint c0;
    uint w[WPT];
    Meta m;

    void fetch(uint col0, uint n0, uint tid) thread {
        const uint nn = tid / 4u, s = tid % 4u;
        const uint n = n0 + nn, k_seg = col0 + s * 16u;
        const bool ok = tid < 64u && n < n_rows && k_seg < k_cols;
        const ulong wi = ulong(c0 + n) * (k_cols / PER) + k_seg / PER;
        _Pragma("unroll") for (uint jj = 0; jj < WPT; ++jj) w[jj] = ok ? QS[wi + jj] : 0u;
        if (ok) { m = F::seg(MT, c0 + n, k_seg, k_cols); } else { m = F::none(); }
    }
    void commit(threadgroup float (*S)[C::BN], uint tid) const thread {
        if (tid < 64u) {
            const uint nn = tid / 4u, s = tid % 4u;
            _Pragma("unroll") for (uint jj = 0; jj < WPT; ++jj) {
                const Meta mw = F::word(m, jj);
                _Pragma("unroll") for (uint e = 0; e < PER; ++e) {
                    S[nn][s * 16u + jj * PER + e] = T::load(T::store(F::deq(w[jj], e, mw)));
                }
            }
        }
    }
};

// Y [batch, M, K] = g [batch, M, N] @ gguf_dequantize(W [N, K]) (VJP of gguf_qmatmul, SEG = 0):
// P.m = M, P.n = K (output columns), P.k = N (contraction length).
template <typename T, typename F, typename C, bool PF>
[[kernel]] void gguf_qmatmul_t(device const typename T::bits* A  [[buffer(0)]],
                               device const uint*             QS [[buffer(1)]],
                               device const uint*             MT [[buffer(2)]],
                               device typename T::bits*       Y  [[buffer(3)]],
                               constant RxMatmulParams&       P  [[buffer(4)]],
                               uint3 tg [[threadgroup_position_in_grid]],
                               uint3 lt [[thread_position_in_threadgroup]]) {
    threadgroup RxMmSmem<C> sm;
    const uint row0 = tg.y * C::BM, col0 = tg.x * C::BN, bz = tg.z;
    RxStridedTile<T, C, C::BM> la = rx_strided_tile<T, C, C::BM>(A, P.a_off + long(bz) * P.a_bs, P.a_rs, P.a_cs, P.m, P.k, true);
    RxGgufTileT<T, C, F> lb{QS, MT, P.k, P.n, 0u};
    RxStoreEpi<T> st{Y};
    RxLinearEpi<T, RxStoreEpi<T>> epi{st, ulong(bz) * P.m * P.n, P.n};
    rx_mm_tiles<T, C, PF, 0>(la, lb, P.m, P.n, P.k, row0, col0, lt, sm, epi);
}

// GGUF word source for the matrix-vector schedule (`rx_qmv_row`, quant.metal): a sub-block's
// RX_QMV_SUB = 16 elements share their parameters, so it loads them once (F::seg).
template <typename T, typename F>
struct RxQmvGguf {
    enum : uint { PER = F::PER, JPL = RX_QMV_SUB / F::PER };
    static_assert(RX_QMV_SUB == 16u, "a sub-block is one 16-element parameter group");
    typedef typename F::Meta Meta;
    device const uint* QS;
    device const uint* MT;
    uint K;
    uint c0; // first stored row, as RxGgufTile::c0
    void load(thread uint (&w)[JPL], thread Meta& m, uint col, uint k, bool ok) const thread {
        const ulong wi = ulong(c0 + col) * (K / PER) + k / PER;
        if (ok) {
            if (JPL == 4u) {
                const packed_uint4 v = *(device const packed_uint4*)(QS + wi);
                _Pragma("unroll") for (uint jj = 0; jj < JPL; ++jj) w[jj] = v[jj];
            } else if (JPL == 2u) {
                const packed_uint2 v = *(device const packed_uint2*)(QS + wi);
                _Pragma("unroll") for (uint jj = 0; jj < JPL; ++jj) w[jj] = v[jj];
            } else {
                for (uint jj = 0; jj < JPL; ++jj) w[jj] = QS[wi + jj];
            }
            m = F::seg(MT, c0 + col, k, K);
        } else {
            for (uint jj = 0; jj < JPL; ++jj) w[jj] = 0u;
            m = F::none();
        }
    }
    float deq(uint w, uint j, uint e, Meta m) const thread { return F::deq(w, e, F::word(m, j)); }
};

// Matrix-vector form for few rows (decode): the `qmatvec` schedule (quant.metal,
// `rx_qmv_row`: one lane per (output column, 256-element K segment), partials folded in
// segment order). The same definition as gguf_qmatmul.
// Grid: (ceil(N / 32), rows); 32 * nsg threads.
template <typename T, typename F>
[[kernel]] void gguf_qmatvec(device const typename T::bits* A  [[buffer(0)]],
                             device const uint*             QS [[buffer(1)]],
                             device const uint*             MT [[buffer(2)]],
                             device typename T::bits*       Y  [[buffer(3)]],
                             constant RxMatmulParams&       P  [[buffer(4)]],
                             uint3 tg  [[threadgroup_position_in_grid]],
                             uint3 lt  [[thread_position_in_threadgroup]],
                             uint3 tpg [[threads_per_threadgroup]]) {
    threadgroup RxQmvSmem<typename T::bits> sm;
    const uint r = tg.y, bz = r / P.m, i = r % P.m;
    const long a_base = P.a_off + long(bz) * P.a_bs + long(i) * P.a_rs;
    const RxQmvGguf<T, F> src{QS, MT, P.k, 0u};
    rx_qmv_row<T>(A, a_base, P.a_cs, src, P.n, P.k, Y, ulong(r) * P.n, tg.x * 32u, lt.x, tpg.x / 32u, sm);
}

template <typename T, typename F>
[[kernel]] void gguf_qmatvec_n8(device const typename T::bits* A  [[buffer(0)]],
                                device const uint*             QS [[buffer(1)]],
                                device const uint*             MT [[buffer(2)]],
                                device typename T::bits*       Y  [[buffer(3)]],
                                constant RxMatmulParams&       P  [[buffer(4)]],
                                uint3 tg  [[threadgroup_position_in_grid]],
                                uint3 lt  [[thread_position_in_threadgroup]],
                                uint3 tpg [[threads_per_threadgroup]]) {
    threadgroup RxQmvN8Smem sm;
    const uint r = tg.y, bz = r / P.m, i = r % P.m;
    const long a_base = P.a_off + long(bz) * P.a_bs + long(i) * P.a_rs;
    const RxQmvGguf<T, F> src{QS, MT, P.k, 0u};
    rx_qmv_row_n8<T>(A, a_base, P.a_cs, src, P.n, P.k, Y, ulong(r) * P.n, tg.x * 8u, lt.x, tpg.x / 32u, sm);
}

template <typename T, typename F, uint MR, uint XSTAGE>
[[kernel]] void gguf_qmatvec_mr(device const typename T::bits* A  [[buffer(0)]],
                                device const uint*             QS [[buffer(1)]],
                                device const uint*             MT [[buffer(2)]],
                                device typename T::bits*       Y  [[buffer(3)]],
                                constant RxMatmulParams&       P  [[buffer(4)]],
                                uint3 tg  [[threadgroup_position_in_grid]],
                                uint3 lt  [[thread_position_in_threadgroup]],
                                uint3 tpg [[threads_per_threadgroup]]) {
    threadgroup RxQmvMrSmem<MR, XSTAGE> sm;
    const RxQmvGguf<T, F> src{QS, MT, P.k, 0u};
    rx_qmv_mr<T, RxQmvGguf<T, F>, MR, XSTAGE>(A, P, src, Y, tg.y * MR, P.m * P.batch, tg.x * 32u, lt.x, tpg.x / 32u, sm);
}

#define RX_INST_GGUF(FN, F, TN, T)                                                              \
    RX_INSTANTIATE("gguf_dequantize_" #FN "_" #TN, gguf_dequantize, T, F)                       \
    RX_INSTANTIATE("gguf_qmatmul_" #FN "_" #TN, gguf_qmatmul, T, F, RxMmSeg64, false)           \
    RX_INSTANTIATE("gguf_qmatmul_small_" #FN "_" #TN, gguf_qmatmul, T, F, RxMmSmall, true)      \
    RX_INSTANTIATE("gguf_qmatmul_t_" #FN "_" #TN, gguf_qmatmul_t, T, F, RxMmBig, false)         \
    RX_INSTANTIATE("gguf_qmatmul_t_small_" #FN "_" #TN, gguf_qmatmul_t, T, F, RxMmSmall, true)  \
    RX_INSTANTIATE("gguf_qmatvec_" #FN "_" #TN, gguf_qmatvec, T, F)                             \
    RX_INSTANTIATE("gguf_qmatvec_n8_" #FN "_" #TN, gguf_qmatvec_n8, T, F)                       \
    RX_INSTANTIATE("gguf_qmatvec_mr2_" #FN "_" #TN, gguf_qmatvec_mr, T, F, 2, 256)              \
    RX_INSTANTIATE("gguf_qmatvec_mr4_" #FN "_" #TN, gguf_qmatvec_mr, T, F, 4, 128)

#define RX_INST_GGUF_SEG16(FN, F) \
    RX_INSTANTIATE("gguf_dequantize_seg16_" #FN "_f32", gguf_dequantize_seg16_f32, F)

RX_INST_GGUF_SEG16(q8_0, RxGgufQ8_0)
RX_INST_GGUF_SEG16(q4_k, RxGgufQ4K)
RX_INST_GGUF_SEG16(q6_k, RxGgufQ6K)
RX_INST_GGUF_SEG16(q5_k, RxGgufQ5K)
RX_INST_GGUF_SEG16(q3_k, RxGgufQ3K)
RX_INST_GGUF_SEG16(q2_k, RxGgufQ2K)
RX_INST_GGUF_SEG16(q4_0, RxGgufQ4_0)
RX_INST_GGUF_SEG16(q4_1, RxGgufQ4_1)
RX_INST_GGUF_SEG16(q5_0, RxGgufQ5L<false>)
RX_INST_GGUF_SEG16(q5_1, RxGgufQ5L<true>)
RX_INST_GGUF_SEG16(iq4_nl, RxGgufIQ4NL)
RX_INST_GGUF_SEG16(iq4_xs, RxGgufIQ4XS)

RX_INST_GGUF(q8_0, RxGgufQ8_0, f32, RxF32)
RX_INST_GGUF(q8_0, RxGgufQ8_0, f16, RxF16)
RX_INST_GGUF(q8_0, RxGgufQ8_0, bf16, RxBF16)
RX_INST_GGUF(q4_k, RxGgufQ4K, f32, RxF32)
RX_INST_GGUF(q4_k, RxGgufQ4K, f16, RxF16)
RX_INST_GGUF(q4_k, RxGgufQ4K, bf16, RxBF16)
RX_INST_GGUF(q6_k, RxGgufQ6K, f32, RxF32)
RX_INST_GGUF(q6_k, RxGgufQ6K, f16, RxF16)
RX_INST_GGUF(q6_k, RxGgufQ6K, bf16, RxBF16)
RX_INST_GGUF(q5_k, RxGgufQ5K, f32, RxF32)
RX_INST_GGUF(q5_k, RxGgufQ5K, f16, RxF16)
RX_INST_GGUF(q5_k, RxGgufQ5K, bf16, RxBF16)
RX_INST_GGUF(q3_k, RxGgufQ3K, f32, RxF32)
RX_INST_GGUF(q3_k, RxGgufQ3K, f16, RxF16)
RX_INST_GGUF(q3_k, RxGgufQ3K, bf16, RxBF16)
RX_INST_GGUF(q2_k, RxGgufQ2K, f32, RxF32)
RX_INST_GGUF(q2_k, RxGgufQ2K, f16, RxF16)
RX_INST_GGUF(q2_k, RxGgufQ2K, bf16, RxBF16)
RX_INST_GGUF(q4_0, RxGgufQ4_0, f32, RxF32)
RX_INST_GGUF(q4_0, RxGgufQ4_0, f16, RxF16)
RX_INST_GGUF(q4_0, RxGgufQ4_0, bf16, RxBF16)
RX_INST_GGUF(q4_1, RxGgufQ4_1, f32, RxF32)
RX_INST_GGUF(q4_1, RxGgufQ4_1, f16, RxF16)
RX_INST_GGUF(q4_1, RxGgufQ4_1, bf16, RxBF16)
RX_INST_GGUF(q5_0, RxGgufQ5L<false>, f32, RxF32)
RX_INST_GGUF(q5_0, RxGgufQ5L<false>, f16, RxF16)
RX_INST_GGUF(q5_0, RxGgufQ5L<false>, bf16, RxBF16)
RX_INST_GGUF(q5_1, RxGgufQ5L<true>, f32, RxF32)
RX_INST_GGUF(q5_1, RxGgufQ5L<true>, f16, RxF16)
RX_INST_GGUF(q5_1, RxGgufQ5L<true>, bf16, RxBF16)
RX_INST_GGUF(iq4_nl, RxGgufIQ4NL, f32, RxF32)
RX_INST_GGUF(iq4_nl, RxGgufIQ4NL, f16, RxF16)
RX_INST_GGUF(iq4_nl, RxGgufIQ4NL, bf16, RxBF16)
RX_INST_GGUF(iq4_xs, RxGgufIQ4XS, f32, RxF32)
RX_INST_GGUF(iq4_xs, RxGgufIQ4XS, f16, RxF16)
RX_INST_GGUF(iq4_xs, RxGgufIQ4XS, bf16, RxBF16)
