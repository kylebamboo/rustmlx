// Tier T1 GGUF format dequantization policies for hardware simdgroup_matrix GEMM and MoE.
// Shared prerequisite for `gguf_mm_t1.metal` and `moe_mm_t1.metal` under `msl/fast/`.
// Matches the exact aligned QS/META plane layouts of `reference::gguf::repack` (16-element
// sub-segments per `seg(...)` call).

#ifndef RX_T1_GGUF_POLICIES_H
#define RX_T1_GGUF_POLICIES_H

static inline float t1_gg_half(uint w) {
    return float(as_type<half>(ushort(w & 0xffffu)));
}

constant half T1_IQ4NL_H[16] = {
    -127.0h, -104.0h, -83.0h, -65.0h, -49.0h, -35.0h, -22.0h, -10.0h,
       1.0h,   13.0h,  25.0h,  38.0h,  53.0h,  69.0h,  89.0h, 113.0h
};

constant float T1_IQ4NL[16] = {
    -127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,
       1.0f,   13.0f,  25.0f,  38.0f,  53.0f,  69.0f,  89.0f, 113.0f
};

template <uint W_PER_SEG>
static inline void t1_load_seg_words_shared(device const uint* QS, ulong qbase, thread uint out[W_PER_SEG]) {
    if (W_PER_SEG == 4u) {
        const packed_uint4 v = *reinterpret_cast<device const packed_uint4*>(QS + qbase);
        out[0] = v.x; out[1] = v.y; out[2] = v.z; out[3] = v.w;
    } else if (W_PER_SEG == 2u) {
        const packed_uint2 v = *reinterpret_cast<device const packed_uint2*>(QS + qbase);
        out[0] = v.x; out[1] = v.y;
    } else {
        out[0] = QS[qbase];
    }
}

struct T1GgufAB {
    float a, b;
};

// Q4_K: (d * sc, dmin * m, sh); sh = 0 for the low nibbles of the file's quant bytes, 4 for the high ones
struct T1GgufABS {
    float a, b;
    uint sh;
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

#define T1_GG_DEQ_HALF4_DEFAULT                                                                    \
    static inline void deq_word_half4(uint w, Meta mw, threadgroup half* dst) {                    \
        _Pragma("unroll") for (uint e = 0u; e < PER; e += 4u) {                                    \
            *(threadgroup half4*)(dst + e) = half4(                                                \
                half(deq(w, e,      mw)), half(deq(w, e + 1u, mw)),                                \
                half(deq(w, e + 2u, mw)), half(deq(w, e + 3u, mw)));                               \
        }                                                                                          \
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
    static inline float raw(uint w, uint e, Meta) {
        return float(as_type<char>(uchar((w >> (8u * e)) & 0xffu)));
    }
    static inline float apply(float qdot, float, Meta m) { return m.a * qdot; }
    static inline float deq(uint w, uint e, Meta m) {
        return m.a * raw(w, e, m);
    }
    static inline void deq_word_half4(uint w, Meta m, threadgroup half* dst) {
        *(threadgroup half4*)(dst) = half4(float4(as_type<char4>(w)) * m.a);
    }
};

struct T1GgufQ4K {
    static constant constexpr uint PER = 4; // quants verbatim from the file: a word is 4 elements at shift Meta::sh
    typedef T1GgufABS Meta;
    T1_GG_SEG_SAME
    static inline uint sbyte(uint s0, uint s1, uint s2, uint i) {
        const uint w = i < 4u ? s0 : (i < 8u ? s1 : s2);
        return (w >> (8u * (i & 3u))) & 0xffu;
    }
    struct SB {
        half2 dd;
        uint sc_lo, sc_hi, mn_lo, mn_hi;
    };
    static inline SB load_sb(device const uint* M, ulong col, uint k, uint K) {
        const ulong h = (ulong(col) * (K >> 8) + (k >> 8)) * 36ul; // interleaved super-block: header, then quants
        const uint4 v = *(device const uint4*)(M + h);
        const half2 dd = as_type<half2>(v.x);
        const uint s0 = v.y, s1 = v.z, s2 = v.w;
        const uint sc_lo = s0 & 0x3f3f3f3fu;
        const uint mn_lo = s1 & 0x3f3f3f3fu;
        const uint sc_hi = (s2 & 0x0f0f0f0fu) | ((s0 & 0xc0c0c0c0u) >> 2u);
        const uint mn_hi = ((s2 >> 4u) & 0x0f0f0f0fu) | ((s1 & 0xc0c0c0c0u) >> 2u);
        return SB{dd, sc_lo, sc_hi, mn_lo, mn_hi};
    }
    static inline Meta seg_sb(device const uint*, ulong, uint k, uint, SB sb) {
        const uint j = (k & 255u) >> 5;
        const uint shift = (j & 3u) << 3;
        const uint sc = (((j < 4u) ? sb.sc_lo : sb.sc_hi) >> shift) & 0xffu;
        const uint mn = (((j < 4u) ? sb.mn_lo : sb.mn_hi) >> shift) & 0xffu;
        return Meta{float(sb.dd.x) * float(sc), float(sb.dd.y) * float(mn), (j & 1u) << 2};
    }
    static inline Meta seg(device const uint* M, ulong col, uint k, uint K) {
        return seg_sb(M, col, k, K, load_sb(M, col, k, K));
    }
    static inline float raw(uint w, uint e, Meta m) {
        return float((w >> (8u * e + m.sh)) & 0xfu);
    }
    static inline float apply(float qdot, float xsum, Meta m) {
        return fma(m.a, qdot, -m.b * xsum);
    }
    static inline float deq(uint w, uint e, Meta m) {
        return fma(m.a, raw(w, e, m), -m.b);
    }
    static inline void deq_word_half4(uint w, Meta m, threadgroup half* dst) {
        const float4 q = float4(as_type<uchar4>((w >> m.sh) & 0x0f0f0f0fu));
        *(threadgroup half4*)(dst) = half4(fma(q, m.a, -m.b));
    }
};

// Index in the QS array of the word holding element k of row `col` (k % PER == 0): [N, K / PER] for
// the plane formats; Q4_K rows are interleaved (36 words per super-block: the 4 header words, read
// through the META binding, then the 32 quant words), one array bound as both QS and META.
template <typename F>
struct T1QL {
    static inline ulong at(ulong col, uint k, uint K) { return col * (K / F::PER) + k / F::PER; }
};
template <>
struct T1QL<T1GgufQ4K> {
    static inline ulong at(ulong col, uint k, uint K) {
        const uint kb = k & 255u; // the word of elements kb..kb + 3: 8 words per 64-element chunk
        return col * (36u * (K >> 8)) + 36u * (k >> 8) + 4u + ((kb >> 6) << 3) + ((kb & 31u) >> 2);
    }
};

struct T1GgufQ6K;
template <>
struct T1QL<T1GgufQ6K> {
    static inline ulong at(ulong col, uint k, uint K) {
        return col * (53u * (K >> 8)) + 53u * (k >> 8) + 21u + ((k & 255u) >> 3);
    }
};

struct T1GgufQ6K {
    static constant constexpr uint PER = 8;
    typedef T1GgufAH Meta;
    static inline Meta seg(device const uint* M, ulong col, uint k, uint K) {
        const ulong h = (ulong(col) * (K >> 8) + (k >> 8)) * 53ul; // interleaved super-block: header, then quants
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
        const ulong h = (ulong(col) * (K >> 8) + (k >> 8)) * 53ul; // interleaved super-block: header, then quants
        return SB{t1_gg_half(M[h]), M[h + 1u], M[h + 2u], M[h + 3u], M[h + 4u], h};
    }
    static inline Meta seg_sb(device const uint* M, ulong, uint k, uint, SB sb) {
        const uint s = (k & 255u) >> 4;
        const uint sw = (s < 4u) ? sb.sc0 : ((s < 8u) ? sb.sc1 : ((s < 12u) ? sb.sc2 : sb.sc3));
        const float sc = float(as_type<char>(uchar((sw >> (8u * (s & 3u))) & 0xffu)));
        return Meta{sb.d * sc, M[sb.h + 5u + s]};
    }
    static inline Meta word(Meta m, uint j) { return Meta{m.a, m.h >> (16u * j)}; }
    static inline float raw(uint w, uint e, Meta m) {
        return float(((w >> (4u * e)) & 0xfu) | (((m.h >> (2u * e)) & 3u) << 4));
    }
    static inline float apply(float qdot, float xsum, Meta m) {
        return m.a * fma(-32.0f, xsum, qdot);
    }
    static inline float deq(uint w, uint e, Meta m) {
        return fma(raw(w, e, m), m.a, -32.0f * m.a);
    }
    static inline void deq_word_half4(uint w, Meta m, threadgroup half* dst) {
        const half ha = half(m.a);
        const uint h = m.h;
        const half4 lo = half4(
            half((w & 0xfu) | ((h & 3u) << 4)),
            half(((w >> 4u) & 0xfu) | (((h >> 2u) & 3u) << 4)),
            half(((w >> 8u) & 0xfu) | (((h >> 4u) & 3u) << 4)),
            half(((w >> 12u) & 0xfu) | (((h >> 6u) & 3u) << 4)));
        const half4 hi = half4(
            half(((w >> 16u) & 0xfu) | (((h >> 8u) & 3u) << 4)),
            half(((w >> 20u) & 0xfu) | (((h >> 10u) & 3u) << 4)),
            half(((w >> 24u) & 0xfu) | (((h >> 12u) & 3u) << 4)),
            half(((w >> 28u) & 0xfu) | (((h >> 14u) & 3u) << 4)));
        *(threadgroup half4*)(dst)      = (lo - 32.0h) * ha;
        *(threadgroup half4*)(dst + 4u) = (hi - 32.0h) * ha;
    }
};

// Q4_0 rows are pair-interleaved (as `gguf.metal` `rx_q40_row`): 9 words per two 32-element blocks (both f16 `d`
// in the first word, then 4 quant words per block), 5 words for an odd last block
static inline ulong t1_q40_pair(ulong col, uint k, uint K) {
    return col * (9ul * (K >> 6) + 5ul * ((K >> 5) & 1u)) + 9ul * (k >> 6);
}

struct T1GgufQ4_0;
template <>
struct T1QL<T1GgufQ4_0> {
    static inline ulong at(ulong col, uint k, uint K) {
        return t1_q40_pair(col, k, K) + 1ul + 4ul * ((k >> 5) & 1u) + ((k & 31u) >> 3);
    }
};

struct T1GgufQ4_0 {
    static constant constexpr uint PER = 8;
    typedef T1GgufAB Meta;
    T1_GG_SEG_SAME
    static inline Meta seg(device const uint* M, ulong col, uint k, uint K) {
        return Meta{t1_gg_half(M[t1_q40_pair(col, k, K)] >> (16u * ((k >> 5) & 1u))), 0.0f};
    }
    T1_GG_SB_DEFAULT
    static inline float raw(uint w, uint e, Meta) {
        return float((w >> (4u * e)) & 0xfu);
    }
    static inline float apply(float qdot, float xsum, Meta m) {
        return m.a * fma(-8.0f, xsum, qdot);
    }
    static inline float deq(uint w, uint e, Meta m) {
        return fma(raw(w, e, m), m.a, -8.0f * m.a);
    }
    static inline void deq_word_half4(uint w, Meta m, threadgroup half* dst) {
        const half ha = half(m.a);
        const half4 lo = half4(half(w & 0xfu), half((w >> 4u) & 0xfu), half((w >> 8u) & 0xfu), half((w >> 12u) & 0xfu));
        const half4 hi = half4(half((w >> 16u) & 0xfu), half((w >> 20u) & 0xfu), half((w >> 24u) & 0xfu), half((w >> 28u) & 0xfu));
        *(threadgroup half4*)(dst)      = (lo - 8.0h) * ha;
        *(threadgroup half4*)(dst + 4u) = (hi - 8.0h) * ha;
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
    static inline float raw(uint w, uint e, Meta) {
        return T1_IQ4NL[(w >> (4u * e)) & 0xfu];
    }
    static inline float apply(float qdot, float, Meta m) { return m.a * qdot; }
    static inline float deq(uint w, uint e, Meta m) {
        return m.a * raw(w, e, m);
    }
    static inline void deq_word_half4(uint w, Meta m, threadgroup half* dst) {
        const half ha = half(m.a);
        const half4 lo = half4(T1_IQ4NL_H[w & 0xfu], T1_IQ4NL_H[(w >> 4u) & 0xfu], T1_IQ4NL_H[(w >> 8u) & 0xfu], T1_IQ4NL_H[(w >> 12u) & 0xfu]);
        const half4 hi = half4(T1_IQ4NL_H[(w >> 16u) & 0xfu], T1_IQ4NL_H[(w >> 20u) & 0xfu], T1_IQ4NL_H[(w >> 24u) & 0xfu], T1_IQ4NL_H[(w >> 28u) & 0xfu]);
        *(threadgroup half4*)(dst)      = lo * ha;
        *(threadgroup half4*)(dst + 4u) = hi * ha;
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
    static inline float raw(uint w, uint e, Meta) {
        return float((w >> (4u * e)) & 0xfu);
    }
    static inline float apply(float qdot, float xsum, Meta m) {
        return fma(m.a, qdot, m.b * xsum);
    }
    static inline float deq(uint w, uint e, Meta m) {
        return fma(raw(w, e, m), m.a, m.b);
    }
    T1_GG_DEQ_HALF4_DEFAULT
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
    static inline float raw(uint w, uint e, Meta m) {
        return float(((w >> (4u * e)) & 0xfu) | (((m.h >> e) & 1u) << 4));
    }
    static inline float apply(float qdot, float xsum, Meta m) {
        return MIN ? fma(m.a, qdot, m.b * xsum) : (m.a * fma(-16.0f, xsum, qdot));
    }
    static inline float deq(uint w, uint e, Meta m) {
        const float q = raw(w, e, m);
        return MIN ? fma(q, m.a, m.b) : fma(q, m.a, -16.0f * m.a);
    }
    T1_GG_DEQ_HALF4_DEFAULT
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
    static inline float raw(uint w, uint e, Meta) {
        return float((w >> (2u * e)) & 3u);
    }
    static inline float apply(float qdot, float xsum, Meta m) {
        return fma(m.a, qdot, -m.b * xsum);
    }
    static inline float deq(uint w, uint e, Meta m) {
        return fma(m.a, raw(w, e, m), -m.b);
    }
    T1_GG_DEQ_HALF4_DEFAULT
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
    static inline float raw(uint w, uint e, Meta m) {
        return float(int((w >> (2u * e)) & 3u) - (((m.h >> e) & 1u) ? 0 : 4));
    }
    static inline float apply(float qdot, float, Meta m) { return m.a * qdot; }
    static inline float deq(uint w, uint e, Meta m) {
        return m.a * raw(w, e, m);
    }
    T1_GG_DEQ_HALF4_DEFAULT
};

struct T1GgufQ5K;
template <>
struct T1QL<T1GgufQ5K> {
    static inline ulong at(ulong col, uint k, uint K) {
        return col * (44u * (K >> 8)) + 44u * (k >> 8) + 12u + ((k & 255u) >> 3);
    }
};

struct T1GgufQ5K {
    static constant constexpr uint PER = 8;
    typedef T1GgufABH Meta;
    static inline Meta seg(device const uint* M, ulong col, uint k, uint K) {
        const ulong b = (ulong(col) * (K / 256u) + (k / 256u)) * 44ul; // interleaved super-block: header + fifth bits, then quants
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
    static inline float raw(uint w, uint e, Meta m) {
        return float(((w >> (4u * e)) & 0xfu) | (((m.h >> e) & 1u) << 4));
    }
    static inline float apply(float qdot, float xsum, Meta m) {
        return fma(m.a, qdot, -m.b * xsum);
    }
    static inline float deq(uint w, uint e, Meta m) {
        return fma(m.a, raw(w, e, m), -m.b);
    }
    T1_GG_DEQ_HALF4_DEFAULT
};

struct T1GgufIQ4XS {
    static constant constexpr uint PER = 8;
    typedef T1GgufAB Meta;
    T1_GG_SEG_SAME
    struct SB {
        float d;
        uint h0, h1;
    };
    static inline SB load_sb(device const uint* M, ulong col, uint k, uint K) {
        const ulong b = ulong(col) * ((K >> 8) << 1) + ((k >> 8) << 1);
        const uint2 v = *(device const uint2*)(M + b);
        return SB{t1_gg_half(v.x), v.x, v.y};
    }
    static inline Meta seg_sb(device const uint*, ulong, uint k, uint, SB sb) {
        const uint ib = (k & 255u) >> 5;
        const uint ls = ((sb.h1 >> (4u * ib)) & 0xfu) | (((sb.h0 >> (16u + 2u * ib)) & 3u) << 4);
        return Meta{sb.d * float(int(ls) - 32), 0.0f};
    }
    static inline Meta seg(device const uint* M, ulong col, uint k, uint K) {
        return seg_sb(M, col, k, K, load_sb(M, col, k, K));
    }
    static inline float raw(uint w, uint e, Meta) {
        return T1_IQ4NL[(w >> (4u * e)) & 0xfu];
    }
    static inline float apply(float qdot, float, Meta m) { return m.a * qdot; }
    static inline float deq(uint w, uint e, Meta m) {
        return m.a * raw(w, e, m);
    }
    static inline void deq_word_half4(uint w, Meta m, threadgroup half* dst) {
        const half ha = half(m.a);
        const half4 lo = half4(T1_IQ4NL_H[w & 0xfu], T1_IQ4NL_H[(w >> 4u) & 0xfu], T1_IQ4NL_H[(w >> 8u) & 0xfu], T1_IQ4NL_H[(w >> 12u) & 0xfu]);
        const half4 hi = half4(T1_IQ4NL_H[(w >> 16u) & 0xfu], T1_IQ4NL_H[(w >> 20u) & 0xfu], T1_IQ4NL_H[(w >> 24u) & 0xfu], T1_IQ4NL_H[(w >> 28u) & 0xfu]);
        *(threadgroup half4*)(dst)      = lo * ha;
        *(threadgroup half4*)(dst + 4u) = hi * ha;
    }
};

#endif // RX_T1_GGUF_POLICIES_H
