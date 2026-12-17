// Tier T1 GGUF format dequantization policies for hardware simdgroup_matrix GEMM and MoE.
// Shared prerequisite for `gguf_mm_t1.metal` and `moe_mm_t1.metal` under `msl/fast/`.
// Matches the exact aligned QS/META plane layouts of `reference::gguf::repack` (16-element
// sub-segments per `seg(...)` call).

#ifndef RX_T1_GGUF_POLICIES_H
#define RX_T1_GGUF_POLICIES_H

static inline float t1_gg_half(uint w) {
    return float(as_type<half>(ushort(w & 0xffffu)));
}

constant char T1_IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

struct T1GgufAB {
    float a, b;
};

struct T1GgufAH {
    float a;
    uint h;
};

struct T1GgufABH {
    float a, b;
    uint h;
};

#define T1_GG_SEG_SAME                                                                             \
    static inline Meta word(Meta m, uint) { return m; }

#define T1_GG_SB_DEFAULT                                                                           \
    struct SB {};                                                                                  \
    static inline SB load_sb(device const uint*, ulong, uint, uint) { return SB{}; }               \
    static inline Meta seg_sb(device const uint* M, ulong col, uint k, uint K, SB) {               \
        return seg(M, col, k, K);                                                                  \
    }

struct T1GgufQ8_0 {
    static constant constexpr uint PER = 4;
    typedef T1GgufAB Meta;
    T1_GG_SEG_SAME
    static inline Meta seg(device const uint* M, ulong col, uint k, uint K) {
        device const ushort* d = (device const ushort*)M;
        return Meta{float(as_type<half>(d[ulong(col) * (K / 32u) + k / 32u])), 0.0f};
    }
    T1_GG_SB_DEFAULT
    static inline float deq(uint w, uint e, Meta m) {
        return m.a * float(as_type<char>(uchar((w >> (8u * e)) & 0xffu)));
    }
};

struct T1GgufQ4K {
    static constant constexpr uint PER = 8;
    typedef T1GgufAB Meta;
    T1_GG_SEG_SAME
    static inline uint sbyte(uint s0, uint s1, uint s2, uint i) {
        const uint w = i < 4u ? s0 : (i < 8u ? s1 : s2);
        return (w >> (8u * (i & 3u))) & 0xffu;
    }
    static inline Meta seg(device const uint* M, ulong col, uint k, uint K) {
        const ulong h = ulong(col) * (4u * (K / 256u)) + 4u * (k / 256u);
        const uint h0 = M[h], s0 = M[h + 1], s1 = M[h + 2], s2 = M[h + 3];
        const float d = t1_gg_half(h0);
        const float dmin = t1_gg_half(h0 >> 16);
        const uint j = (k % 256u) / 32u;
        uint sc, mn;
        if (j < 4u) {
            sc = sbyte(s0, s1, s2, j) & 63u;
            mn = sbyte(s0, s1, s2, j + 4u) & 63u;
        } else {
            sc = (sbyte(s0, s1, s2, j + 4u) & 0xfu) | ((sbyte(s0, s1, s2, j - 4u) >> 6) << 4);
            mn = (sbyte(s0, s1, s2, j + 4u) >> 4) | ((sbyte(s0, s1, s2, j) >> 6) << 4);
        }
        return Meta{d * float(sc), dmin * float(mn)};
    }
    struct SB {
        float d, dmin;
        uint s0, s1, s2;
    };
    static inline SB load_sb(device const uint* M, ulong col, uint k, uint K) {
        const ulong h = ulong(col) * (4u * (K / 256u)) + 4u * (k / 256u);
        const uint h0 = M[h];
        return SB{t1_gg_half(h0), t1_gg_half(h0 >> 16), M[h + 1], M[h + 2], M[h + 3]};
    }
    static inline Meta seg_sb(device const uint*, ulong, uint k, uint, SB sb) {
        const uint j = (k % 256u) / 32u;
        uint sc, mn;
        if (j < 4u) {
            sc = sbyte(sb.s0, sb.s1, sb.s2, j) & 63u;
            mn = sbyte(sb.s0, sb.s1, sb.s2, j + 4u) & 63u;
        } else {
            sc = (sbyte(sb.s0, sb.s1, sb.s2, j + 4u) & 0xfu) | ((sbyte(sb.s0, sb.s1, sb.s2, j - 4u) >> 6) << 4);
            mn = (sbyte(sb.s0, sb.s1, sb.s2, j + 4u) >> 4) | ((sbyte(sb.s0, sb.s1, sb.s2, j) >> 6) << 4);
        }
        return Meta{sb.d * float(sc), sb.dmin * float(mn)};
    }
    static inline float deq(uint w, uint e, Meta m) {
        return m.a * float((w >> (4u * e)) & 0xfu) - m.b;
    }
};

struct T1GgufQ6K {
    static constant constexpr uint PER = 8;
    typedef T1GgufAH Meta;
    static inline Meta seg(device const uint* M, ulong col, uint k, uint K) {
        const ulong h = ulong(col) * (21u * (K >> 8)) + 21u * (k >> 8);
        const uint s = (k & 255u) >> 4;
        const float d = t1_gg_half(M[h]);
        const float sc = float(as_type<char>(uchar((M[h + 1u + (s >> 2)] >> (8u * (s & 3u))) & 0xffu)));
        return Meta{d * sc, M[h + 5u + s]};
    }
    struct SB {
        float d;
        uint sc0, sc1, sc2, sc3;
        ulong h;
    };
    static inline SB load_sb(device const uint* M, ulong col, uint k, uint K) {
        const ulong h = ulong(col) * (21u * (K >> 8)) + 21u * (k >> 8);
        return SB{t1_gg_half(M[h]), M[h + 1u], M[h + 2u], M[h + 3u], M[h + 4u], h};
    }
    static inline Meta seg_sb(device const uint* M, ulong, uint k, uint, SB sb) {
        const uint s = (k & 255u) >> 4;
        const uint sw = (s < 4u) ? sb.sc0 : ((s < 8u) ? sb.sc1 : ((s < 12u) ? sb.sc2 : sb.sc3));
        const float sc = float(as_type<char>(uchar((sw >> (8u * (s & 3u))) & 0xffu)));
        return Meta{sb.d * sc, M[sb.h + 5u + s]};
    }
    static inline Meta word(Meta m, uint j) { return Meta{m.a, m.h >> (16u * j)}; }
    static inline float deq(uint w, uint e, Meta m) {
        const uint q = ((w >> (4u * e)) & 0xfu) | (((m.h >> (2u * e)) & 3u) << 4);
        return m.a * float(int(q) - 32);
    }
};

struct T1GgufQ4_0 {
    static constant constexpr uint PER = 8;
    typedef T1GgufAB Meta;
    T1_GG_SEG_SAME
    static inline Meta seg(device const uint* M, ulong col, uint k, uint K) {
        return T1GgufQ8_0::seg(M, col, k, K);
    }
    T1_GG_SB_DEFAULT
    static inline float deq(uint w, uint e, Meta m) {
        return fma(float((w >> (4u * e)) & 0xfu), m.a, -8.0f * m.a);
    }
};

struct T1GgufIQ4NL {
    static constant constexpr uint PER = 8;
    typedef T1GgufAB Meta;
    T1_GG_SEG_SAME
    static inline Meta seg(device const uint* M, ulong col, uint k, uint K) {
        return T1GgufQ8_0::seg(M, col, k, K);
    }
    T1_GG_SB_DEFAULT
    static inline float deq(uint w, uint e, Meta m) {
        return m.a * float(T1_IQ4NL[(w >> (4u * e)) & 0xfu]);
    }
};

struct T1GgufQ4_1 {
    static constant constexpr uint PER = 8;
    typedef T1GgufAB Meta;
    T1_GG_SEG_SAME
    static inline Meta seg(device const uint* M, ulong col, uint k, uint K) {
        const uint h0 = M[ulong(col) * (K / 32u) + k / 32u];
        return Meta{t1_gg_half(h0), t1_gg_half(h0 >> 16)};
    }
    T1_GG_SB_DEFAULT
    static inline float deq(uint w, uint e, Meta m) {
        return float((w >> (4u * e)) & 0xfu) * m.a + m.b;
    }
};

template <bool MIN>
struct T1GgufQ5L {
    static constant constexpr uint PER = 8;
    typedef T1GgufABH Meta;
    static inline Meta seg(device const uint* M, ulong col, uint k, uint K) {
        const ulong b = ulong(col) * (2u * (K / 32u)) + 2u * (k / 32u);
        const uint h0 = M[b];
        return Meta{t1_gg_half(h0), MIN ? t1_gg_half(h0 >> 16) : 0.0f, M[b + 1u] >> (k & 24u)};
    }
    T1_GG_SB_DEFAULT
    static inline Meta word(Meta m, uint j) { return Meta{m.a, m.b, m.h >> (8u * j)}; }
    static inline float deq(uint w, uint e, Meta m) {
        const uint q = ((w >> (4u * e)) & 0xfu) | (((m.h >> e) & 1u) << 4);
        return MIN ? (float(q) * m.a + m.b) : (float(int(q) - 16) * m.a);
    }
};

struct T1GgufQ2K {
    static constant constexpr uint PER = 16;
    typedef T1GgufAB Meta;
    T1_GG_SEG_SAME
    static inline Meta seg(device const uint* M, ulong col, uint k, uint K) {
        const ulong b = ulong(col) * (5u * (K / 256u)) + 5u * (k / 256u);
        const uint i = (k % 256u) / 16u;
        const uint h0 = M[b];
        const uint sc = (M[b + 1u + i / 4u] >> (8u * (i % 4u))) & 0xffu;
        return Meta{t1_gg_half(h0) * float(sc & 0xfu), t1_gg_half(h0 >> 16) * float(sc >> 4)};
    }
    T1_GG_SB_DEFAULT
    static inline float deq(uint w, uint e, Meta m) {
        return m.a * float((w >> (2u * e)) & 3u) - m.b;
    }
};

struct T1GgufQ3K {
    static constant constexpr uint PER = 16;
    typedef T1GgufAH Meta;
    T1_GG_SEG_SAME
    static inline uint sbyte(device const uint* S, uint i) {
        return (S[i / 4u] >> (8u * (i % 4u))) & 0xffu;
    }
    static inline Meta seg(device const uint* M, ulong col, uint k, uint K) {
        const ulong b = ulong(col) * (12u * (K / 256u)) + 12u * (k / 256u);
        const uint kb = k % 256u, i = kb / 16u;
        device const uint* S = M + b + 1u;
        const uint low4 = i < 8u ? (sbyte(S, i) & 0xfu) : (sbyte(S, i - 8u) >> 4);
        const uint high2 = (sbyte(S, 8u + (i & 3u)) >> (2u * (i / 4u))) & 3u;
        const float dl = t1_gg_half(M[b]) * float(int(low4 | (high2 << 4)) - 32);
        return Meta{dl, (M[b + 4u + kb / 32u] >> (kb & 16u)) & 0xffffu};
    }
    T1_GG_SB_DEFAULT
    static inline float deq(uint w, uint e, Meta m) {
        const int q = int((w >> (2u * e)) & 3u) - (((m.h >> e) & 1u) ? 0 : 4);
        return m.a * float(q);
    }
};

struct T1GgufQ5K {
    static constant constexpr uint PER = 8;
    typedef T1GgufABH Meta;
    static inline Meta seg(device const uint* M, ulong col, uint k, uint K) {
        const ulong b = ulong(col) * (12u * (K / 256u)) + 12u * (k / 256u);
        const uint h0 = M[b], s0 = M[b + 1u], s1 = M[b + 2u], s2 = M[b + 3u];
        const uint j = (k % 256u) / 32u;
        uint sc, mn;
        if (j < 4u) {
            sc = T1GgufQ4K::sbyte(s0, s1, s2, j) & 63u;
            mn = T1GgufQ4K::sbyte(s0, s1, s2, j + 4u) & 63u;
        } else {
            sc = (T1GgufQ4K::sbyte(s0, s1, s2, j + 4u) & 0xfu) | ((T1GgufQ4K::sbyte(s0, s1, s2, j - 4u) >> 6) << 4);
            mn = (T1GgufQ4K::sbyte(s0, s1, s2, j + 4u) >> 4) | ((T1GgufQ4K::sbyte(s0, s1, s2, j) >> 6) << 4);
        }
        return Meta{
            t1_gg_half(h0) * float(sc),
            t1_gg_half(h0 >> 16) * float(mn),
            M[b + 4u + j] >> (k & 24u),
        };
    }
    T1_GG_SB_DEFAULT
    static inline Meta word(Meta m, uint j) { return Meta{m.a, m.b, m.h >> (8u * j)}; }
    static inline float deq(uint w, uint e, Meta m) {
        const uint q = ((w >> (4u * e)) & 0xfu) | (((m.h >> e) & 1u) << 4);
        return m.a * float(q) - m.b;
    }
};

struct T1GgufIQ4XS {
    static constant constexpr uint PER = 8;
    typedef T1GgufAB Meta;
    T1_GG_SEG_SAME
    static inline Meta seg(device const uint* M, ulong col, uint k, uint K) {
        const ulong b = ulong(col) * (2u * (K / 256u)) + 2u * (k / 256u);
        const uint h0 = M[b], ib = (k % 256u) / 32u;
        const uint ls = ((M[b + 1u] >> (4u * ib)) & 0xfu) | (((h0 >> (16u + 2u * ib)) & 3u) << 4);
        return Meta{t1_gg_half(h0) * float(int(ls) - 32), 0.0f};
    }
    struct SB {
        float d;
        uint h0, h1;
    };
    static inline SB load_sb(device const uint* M, ulong col, uint k, uint K) {
        const ulong b = ulong(col) * (2u * (K / 256u)) + 2u * (k / 256u);
        const uint h0 = M[b];
        return SB{t1_gg_half(h0), h0, M[b + 1u]};
    }
    static inline Meta seg_sb(device const uint*, ulong, uint k, uint, SB sb) {
        const uint ib = (k % 256u) / 32u;
        const uint ls = ((sb.h1 >> (4u * ib)) & 0xfu) | (((sb.h0 >> (16u + 2u * ib)) & 3u) << 4);
        return Meta{sb.d * float(int(ls) - 32), 0.0f};
    }
    static inline float deq(uint w, uint e, Meta m) {
        return m.a * float(T1_IQ4NL[(w >> (4u * e)) & 0xfu]);
    }
};

#endif // RX_T1_GGUF_POLICIES_H
