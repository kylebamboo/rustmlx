// Zero-barrier vector-hoisted GGUF matrix-vector schedule (`gguf_qmatvec[_n8]` and
// `gather_gguf_qmatvec[_swiglu][_n8]`).
//
// Specialises 256-element (`gguf_qmatvec`) and 128-element (`gguf_qmatvec_n8`) K-segment FMA chains
// for `Q8_0`, `Q4_0`, `Q4_K`, and `Q6_K`: hoists per-superblock metadata into a single 8/16-byte
// `packed_uint2`/`packed_uint4` read (replacing 16-64 redundant per-sub-block scalar reads) and
// widens `QS` fetches to 16-byte `packed_uint4` bursts with zero extra `simdgroup_barrier`s,
// preserving `0-ULP` bit-identity and all `RX_MUTANT` fold-mutant hooks.

template <uint MAX_SLOTS>
struct RxQmvSlotsSmem {
    alignas(16) float buf[MAX_SLOTS][128];
};

static inline float rx_gguf_seg_q8_0(threadgroup const float* xs, device const uint* QS,
                                     device const uint* MT, uint K, uint c0, uint col,
                                     uint k0, uint len, float acc) {
    if (len == 256u && (k0 & 255u) == 0u && (K & 255u) == 0u) {
        const ulong row_b = ulong(c0 + col) * (K >> 8) + (k0 >> 8);
        const packed_uint4 d4 = *(device const packed_uint4*)(MT + row_b * 4u);
        device const packed_uint4* qp = (device const packed_uint4*)(QS + row_b * 64u);
        _Pragma("unroll") for (uint u4 = 0u; u4 < 4u; ++u4) {
            const packed_uint4 q0 = qp[u4 * 4u];
            const packed_uint4 q1 = qp[u4 * 4u + 1u];
            const packed_uint4 q2 = qp[u4 * 4u + 2u];
            const packed_uint4 q3 = qp[u4 * 4u + 3u];
            const uint dp = d4[u4];
            const RxGgufAB dm0{rx_gg_half(dp), 0.0f}, dm1{rx_gg_half(dp >> 16), 0.0f};
            const uint w0[8] = {q0[0], q0[1], q0[2], q0[3], q1[0], q1[1], q1[2], q1[3]};
            const uint w1[8] = {q2[0], q2[1], q2[2], q2[3], q3[0], q3[1], q3[2], q3[3]};
            _Pragma("unroll") for (uint j = 0u; j < 8u; ++j) {
                const float4 xv = *(threadgroup const float4*)&xs[u4 * 64u + j * 4u];
                acc = fma(xv.x, RxGgufQ8_0::deq(w0[j], 0u, dm0), acc);
                acc = fma(xv.y, RxGgufQ8_0::deq(w0[j], 1u, dm0), acc);
                acc = fma(xv.z, RxGgufQ8_0::deq(w0[j], 2u, dm0), acc);
                acc = fma(xv.w, RxGgufQ8_0::deq(w0[j], 3u, dm0), acc);
            }
            _Pragma("unroll") for (uint j = 0u; j < 8u; ++j) {
                const float4 xv = *(threadgroup const float4*)&xs[u4 * 64u + 32u + j * 4u];
                acc = fma(xv.x, RxGgufQ8_0::deq(w1[j], 0u, dm1), acc);
                acc = fma(xv.y, RxGgufQ8_0::deq(w1[j], 1u, dm1), acc);
                acc = fma(xv.z, RxGgufQ8_0::deq(w1[j], 2u, dm1), acc);
                acc = fma(xv.w, RxGgufQ8_0::deq(w1[j], 3u, dm1), acc);
            }
        }
        return acc;
    }
    if (len == 128u && (k0 & 127u) == 0u && (K & 127u) == 0u) {
        const ulong row_h = ulong(c0 + col) * (K >> 7) + (k0 >> 7);
        const packed_uint2 d2 = *(device const packed_uint2*)(MT + row_h * 2u);
        device const packed_uint4* qp = (device const packed_uint4*)(QS + row_h * 32u);
        _Pragma("unroll") for (uint u4 = 0u; u4 < 2u; ++u4) {
            const packed_uint4 q0 = qp[u4 * 4u];
            const packed_uint4 q1 = qp[u4 * 4u + 1u];
            const packed_uint4 q2 = qp[u4 * 4u + 2u];
            const packed_uint4 q3 = qp[u4 * 4u + 3u];
            const uint dp = d2[u4];
            const RxGgufAB dm0{rx_gg_half(dp), 0.0f}, dm1{rx_gg_half(dp >> 16), 0.0f};
            const uint w0[8] = {q0[0], q0[1], q0[2], q0[3], q1[0], q1[1], q1[2], q1[3]};
            const uint w1[8] = {q2[0], q2[1], q2[2], q2[3], q3[0], q3[1], q3[2], q3[3]};
            _Pragma("unroll") for (uint j = 0u; j < 8u; ++j) {
                const float4 xv = *(threadgroup const float4*)&xs[u4 * 64u + j * 4u];
                acc = fma(xv.x, RxGgufQ8_0::deq(w0[j], 0u, dm0), acc);
                acc = fma(xv.y, RxGgufQ8_0::deq(w0[j], 1u, dm0), acc);
                acc = fma(xv.z, RxGgufQ8_0::deq(w0[j], 2u, dm0), acc);
                acc = fma(xv.w, RxGgufQ8_0::deq(w0[j], 3u, dm0), acc);
            }
            _Pragma("unroll") for (uint j = 0u; j < 8u; ++j) {
                const float4 xv = *(threadgroup const float4*)&xs[u4 * 64u + 32u + j * 4u];
                acc = fma(xv.x, RxGgufQ8_0::deq(w1[j], 0u, dm1), acc);
                acc = fma(xv.y, RxGgufQ8_0::deq(w1[j], 1u, dm1), acc);
                acc = fma(xv.z, RxGgufQ8_0::deq(w1[j], 2u, dm1), acc);
                acc = fma(xv.w, RxGgufQ8_0::deq(w1[j], 3u, dm1), acc);
            }
        }
        return acc;
    }
    const RxQmvGguf<RxF32, RxGgufQ8_0> src{QS, MT, K, c0};
    return rx_qmv_seg(xs, src, col, k0, len, acc);
}

static inline float rx_gguf_seg_q4_0(threadgroup const float* xs, device const uint* QS,
                                     device const uint* MT, uint K, uint c0, uint col,
                                     uint k0, uint len, float acc) {
    if ((len == 256u || len == 128u) && (k0 & 127u) == 0u && (K & 127u) == 0u) {
        const uint chunks = len >> 6;
        const ulong d_off = (ulong(c0 + col) * (K >> 5) + (k0 >> 5)) >> 1;
        device const packed_uint2* dp = (device const packed_uint2*)(MT + d_off);
        device const packed_uint4* qp = (device const packed_uint4*)(QS + ulong(c0 + col) * (K >> 3) + (k0 >> 3));
        for (uint u4 = 0u; u4 < chunks; ++u4) {
            const uint dw = (u4 & 1u) == 0u ? dp[u4 >> 1][0] : dp[u4 >> 1][1];
            const packed_uint4 q0 = qp[u4 * 2u], q1 = qp[u4 * 2u + 1u];
            const RxGgufAB dm0{rx_gg_half(dw), 0.0f}, dm1{rx_gg_half(dw >> 16), 0.0f};
            _Pragma("unroll") for (uint j = 0u; j < 4u; ++j) {
                const uint w = q0[j];
                _Pragma("unroll") for (uint e = 0u; e < 8u; e += 4u) {
                    const float4 xv = *(threadgroup const float4*)&xs[u4 * 64u + j * 8u + e];
                    acc = fma(xv.x, RxGgufQ4_0::deq(w, e, dm0), acc);
                    acc = fma(xv.y, RxGgufQ4_0::deq(w, e + 1u, dm0), acc);
                    acc = fma(xv.z, RxGgufQ4_0::deq(w, e + 2u, dm0), acc);
                    acc = fma(xv.w, RxGgufQ4_0::deq(w, e + 3u, dm0), acc);
                }
            }
            _Pragma("unroll") for (uint j = 0u; j < 4u; ++j) {
                const uint w = q1[j];
                _Pragma("unroll") for (uint e = 0u; e < 8u; e += 4u) {
                    const float4 xv = *(threadgroup const float4*)&xs[u4 * 64u + 32u + j * 8u + e];
                    acc = fma(xv.x, RxGgufQ4_0::deq(w, e, dm1), acc);
                    acc = fma(xv.y, RxGgufQ4_0::deq(w, e + 1u, dm1), acc);
                    acc = fma(xv.z, RxGgufQ4_0::deq(w, e + 2u, dm1), acc);
                    acc = fma(xv.w, RxGgufQ4_0::deq(w, e + 3u, dm1), acc);
                }
            }
        }
        return acc;
    }
    const RxQmvGguf<RxF32, RxGgufQ4_0> src{QS, MT, K, c0};
    return rx_qmv_seg(xs, src, col, k0, len, acc);
}

static inline RxGgufAB rx_q4k_sub32(packed_uint4 m4, float d, float dmin, uint j) {
    uint sc, mn;
    if (j < 4u) {
        sc = RxGgufQ4K::sbyte(m4[1], m4[2], m4[3], j) & 63u;
        mn = RxGgufQ4K::sbyte(m4[1], m4[2], m4[3], j + 4u) & 63u;
    } else {
        sc = (RxGgufQ4K::sbyte(m4[1], m4[2], m4[3], j + 4u) & 0xfu)
           | ((RxGgufQ4K::sbyte(m4[1], m4[2], m4[3], j - 4u) >> 6) << 4);
        mn = (RxGgufQ4K::sbyte(m4[1], m4[2], m4[3], j + 4u) >> 4)
           | ((RxGgufQ4K::sbyte(m4[1], m4[2], m4[3], j) >> 6) << 4);
    }
    return RxGgufAB{d * float(sc), dmin * float(mn)};
}

static inline float rx_gguf_seg_q4_k(threadgroup const float* xs, device const uint* QS,
                                     device const uint* MT, uint K, uint c0, uint col,
                                     uint k0, uint len, float acc) {
    if ((len == 256u || len == 128u) && (k0 & 127u) == 0u && (K & 255u) == 0u) {
        const ulong h = (ulong(c0 + col) * (K >> 8) + (k0 >> 8)) * 4u;
        const packed_uint4 m4 = *(device const packed_uint4*)(MT + h);
        const float d = rx_gg_half(m4[0]), dmin = rx_gg_half(m4[0] >> 16);
        const uint u4_base = (k0 & 128u) >> 6, chunks = len >> 6;
        device const packed_uint4* qp = (device const packed_uint4*)(QS + ulong(c0 + col) * (K >> 3) + (k0 >> 3));
        for (uint c = 0u; c < chunks; ++c) {
            const uint j0 = (u4_base + c) * 2u;
            const packed_uint4 q0 = qp[c * 2u], q1 = qp[c * 2u + 1u];
            const RxGgufAB dm0 = rx_q4k_sub32(m4, d, dmin, j0);
            const RxGgufAB dm1 = rx_q4k_sub32(m4, d, dmin, j0 + 1u);
            _Pragma("unroll") for (uint j = 0u; j < 4u; ++j) {
                const uint w = q0[j];
                _Pragma("unroll") for (uint e = 0u; e < 8u; e += 4u) {
                    const float4 xv = *(threadgroup const float4*)&xs[c * 64u + j * 8u + e];
                    acc = fma(xv.x, RxGgufQ4K::deq(w, e, dm0), acc);
                    acc = fma(xv.y, RxGgufQ4K::deq(w, e + 1u, dm0), acc);
                    acc = fma(xv.z, RxGgufQ4K::deq(w, e + 2u, dm0), acc);
                    acc = fma(xv.w, RxGgufQ4K::deq(w, e + 3u, dm0), acc);
                }
            }
            _Pragma("unroll") for (uint j = 0u; j < 4u; ++j) {
                const uint w = q1[j];
                _Pragma("unroll") for (uint e = 0u; e < 8u; e += 4u) {
                    const float4 xv = *(threadgroup const float4*)&xs[c * 64u + 32u + j * 8u + e];
                    acc = fma(xv.x, RxGgufQ4K::deq(w, e, dm1), acc);
                    acc = fma(xv.y, RxGgufQ4K::deq(w, e + 1u, dm1), acc);
                    acc = fma(xv.z, RxGgufQ4K::deq(w, e + 2u, dm1), acc);
                    acc = fma(xv.w, RxGgufQ4K::deq(w, e + 3u, dm1), acc);
                }
            }
        }
        return acc;
    }
    const RxQmvGguf<RxF32, RxGgufQ4K> src{QS, MT, K, c0};
    return rx_qmv_seg(xs, src, col, k0, len, acc);
}

static inline float rx_gguf_seg_q6_k(threadgroup const float* xs, device const uint* QS,
                                     device const uint* MT, uint K, uint c0, uint col,
                                     uint k0, uint len, float acc) {
    if ((len == 256u || len == 128u) && (k0 & 127u) == 0u && (K & 255u) == 0u) {
        const ulong h = (ulong(c0 + col) * (K >> 8) + (k0 >> 8)) * 21u;
        const float d = rx_gg_half(MT[h]);
        const uint u4_base = (k0 & 128u) >> 6, chunks = len >> 6;
        const packed_uint4 sc4 = *(device const packed_uint4*)(MT + h + 1u);
        device const packed_uint4* qhp = (device const packed_uint4*)(MT + h + 5u + u4_base * 4u);
        device const packed_uint4* qp = (device const packed_uint4*)(QS + ulong(c0 + col) * (K >> 3) + (k0 >> 3));
        for (uint c = 0u; c < chunks; ++c) {
            const uint sc_w = sc4[u4_base + c];
            const packed_uint4 qh4 = qhp[c];
            const packed_uint4 q0 = qp[c * 2u], q1 = qp[c * 2u + 1u];
            const uint words[8] = {q0[0], q0[1], q0[2], q0[3], q1[0], q1[1], q1[2], q1[3]};
            _Pragma("unroll") for (uint u = 0u; u < 4u; ++u) {
                const float a = d * float(as_type<char>(uchar((sc_w >> (8u * u)) & 0xffu)));
                const uint qhu = qh4[u];
                _Pragma("unroll") for (uint jj = 0u; jj < 2u; ++jj) {
                    const uint w = words[u * 2u + jj];
                    const RxGgufQ6KMeta dm{a, qhu >> (16u * jj)};
                    _Pragma("unroll") for (uint e = 0u; e < 8u; e += 4u) {
                        const float4 xv = *(threadgroup const float4*)&xs[c * 64u + u * 16u + jj * 8u + e];
                        acc = fma(xv.x, RxGgufQ6K::deq(w, e, dm), acc);
                        acc = fma(xv.y, RxGgufQ6K::deq(w, e + 1u, dm), acc);
                        acc = fma(xv.z, RxGgufQ6K::deq(w, e + 2u, dm), acc);
                        acc = fma(xv.w, RxGgufQ6K::deq(w, e + 3u, dm), acc);
                    }
                }
            }
        }
        return acc;
    }
    const RxQmvGguf<RxF32, RxGgufQ6K> src{QS, MT, K, c0};
    return rx_qmv_seg(xs, src, col, k0, len, acc);
}

template <typename F>
struct RxGgufSegFast {
    template <typename T>
    static inline float run(threadgroup const float* xs, thread const RxQmvGguf<T, F>& s,
                            uint col, uint k0, uint len, float acc) {
        return rx_qmv_seg(xs, s, col, k0, len, acc);
    }
};
template <>
struct RxGgufSegFast<RxGgufQ8_0> {
    template <typename T>
    static inline float run(threadgroup const float* xs, thread const RxQmvGguf<T, RxGgufQ8_0>& s,
                            uint col, uint k0, uint len, float acc) {
        return rx_gguf_seg_q8_0(xs, s.QS, s.MT, s.K, s.c0, col, k0, len, acc);
    }
};
template <>
struct RxGgufSegFast<RxGgufQ4_0> {
    template <typename T>
    static inline float run(threadgroup const float* xs, thread const RxQmvGguf<T, RxGgufQ4_0>& s,
                            uint col, uint k0, uint len, float acc) {
        return rx_gguf_seg_q4_0(xs, s.QS, s.MT, s.K, s.c0, col, k0, len, acc);
    }
};
template <>
struct RxGgufSegFast<RxGgufQ4K> {
    template <typename T>
    static inline float run(threadgroup const float* xs, thread const RxQmvGguf<T, RxGgufQ4K>& s,
                            uint col, uint k0, uint len, float acc) {
        return rx_gguf_seg_q4_k(xs, s.QS, s.MT, s.K, s.c0, col, k0, len, acc);
    }
};
template <>
struct RxGgufSegFast<RxGgufQ6K> {
    template <typename T>
    static inline float run(threadgroup const float* xs, thread const RxQmvGguf<T, RxGgufQ6K>& s,
                            uint col, uint k0, uint len, float acc) {
        return rx_gguf_seg_q6_k(xs, s.QS, s.MT, s.K, s.c0, col, k0, len, acc);
    }
};

template <typename T, typename F, bool N8, uint MAX_SG>
struct RxGgufQmvDisp {
    typedef typename metal::conditional<N8, RxQmvSlotsSmem<MAX_SG * 4u>, RxQmvSmem<typename T::bits>>::type Smem;

    template <uint NS>
    static inline void rows_32(device const typename T::bits* A, long a_base, long a_cs,
                               thread const RxQmvGguf<T, F>* src, uint N, uint K, uint n0,
                               uint tid, uint nsg, threadgroup RxQmvSmem<typename T::bits>& sm,
                               thread float (&tots)[NS]) {
        const uint lane = tid % 32u, sg = tid / 32u, col = n0 + lane;
        const bool live = col < N;
        const uint nseg = (K + RX_QSEG - 1u) / RX_QSEG;
        threadgroup float* xs = sm.xs[sg];
        _Pragma("unroll") for (uint q = 0u; q < NS; ++q) tots[q] = -0.0f;
#if RX_MUTANT == 6
        float carry[NS];
        _Pragma("unroll") for (uint q = 0u; q < NS; ++q) carry[q] = 0.0f;
#endif
        for (uint s0 = 0u; s0 < nseg; s0 += nsg) {
            const uint s = s0 + sg;
            float pp[NS];
            _Pragma("unroll") for (uint q = 0u; q < NS; ++q) pp[q] = 0.0f;
            if (s < nseg) {
                const uint k0 = s * RX_QSEG, len = min(K - k0, RX_QSEG);
                _Pragma("unroll") for (uint i = 0u; i < RX_QSEG / 32u; ++i) {
                    const uint e = i * 32u + lane;
                    xs[e] = e < len ? T::load(A[a_base + long(k0 + e) * a_cs]) : 0.0f;
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                _Pragma("unroll") for (uint q = 0u; q < NS; ++q) {
#if RX_MUTANT == 6
                    if (live) pp[q] = carry[q] = RxGgufSegFast<F>::run(xs, src[q], col, k0, len, carry[q]);
#else
                    if (live) pp[q] = RxGgufSegFast<F>::run(xs, src[q], col, k0, len, 0.0f);
#endif
                }
            }
            _Pragma("unroll") for (uint q = 0u; q < NS; ++q) {
                rx_qmv_fold_part<T>(pp[q], tots[q], sg, lane, nsg, nseg, s0, sm.part);
            }
        }
    }

    template <uint NS>
    static inline void rows_n8(device const typename T::bits* A, long a_base, long a_cs,
                               thread const RxQmvGguf<T, F>* src, uint N, uint K, uint n0,
                               uint tid, uint nsg, threadgroup RxQmvSlotsSmem<MAX_SG * 4u>& sm,
                               thread float (&tot)[NS]) {
        const uint col_l = tid & 7u, seg_slot = tid >> 3, col = n0 + col_l;
        const bool live = col < N;
        const uint nseg = (K + RX_QSEG - 1u) / RX_QSEG, spr = nsg * 4u;
        _Pragma("unroll") for (uint u = 0u; u < NS; ++u) tot[u] = -0.0f;
#if RX_MUTANT == 6
        float carry[NS];
        _Pragma("unroll") for (uint u = 0u; u < NS; ++u) carry[u] = 0.0f;
#endif
        for (uint s0 = 0u; s0 < nseg; s0 += spr) {
            const uint s = s0 + seg_slot, k0 = s * RX_QSEG;
            const bool seg_ok = s < nseg;
            const uint len = seg_ok ? min(K - k0, RX_QSEG) : 0u;
            float pp[NS];
            _Pragma("unroll") for (uint u = 0u; u < NS; ++u) pp[u] = 0.0f;
#if RX_MUTANT == 6
            if (seg_ok && live) _Pragma("unroll") for (uint u = 0u; u < NS; ++u) pp[u] = carry[u];
#endif
            for (uint s_off = 0u; s_off < RX_QSEG; s_off += 128u) {
                _Pragma("unroll") for (uint i = 0u; i < 16u; ++i) {
                    const uint e = i * 8u + col_l;
                    sm.buf[seg_slot][e] = (seg_ok && s_off + e < len)
                        ? T::load(A[a_base + long(k0 + s_off + e) * a_cs])
                        : 0.0f;
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                if (seg_ok && live && s_off < len) {
                    const uint sub_len = min(len - s_off, 128u);
                    _Pragma("unroll") for (uint u = 0u; u < NS; ++u) {
                        pp[u] = RxGgufSegFast<F>::run(sm.buf[seg_slot], src[u], col, k0 + s_off, sub_len, pp[u]);
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
#if RX_MUTANT == 6
            if (seg_ok && live) _Pragma("unroll") for (uint u = 0u; u < NS; ++u) carry[u] = pp[u];
#endif
            for (uint u = 0u; u < NS; ++u) {
                rx_qmv_fold_part<T>(pp[u], tot[u], seg_slot, col_l, spr, nseg, s0, sm.buf);
            }
        }
    }

    template <uint NS>
    static inline void rows(device const typename T::bits* A, long a_base, long a_cs,
                            thread const RxQmvGguf<T, F>* src, uint N, uint K, uint n0,
                            uint tid, uint nsg, threadgroup Smem& sm, thread float (&tots)[NS]) {
        if (N8) {
            rows_n8<NS>(A, a_base, a_cs, src, N, K, n0, tid, nsg,
                        (threadgroup RxQmvSlotsSmem<MAX_SG * 4u>&)sm, tots);
        } else {
            rows_32<NS>(A, a_base, a_cs, src, N, K, n0, tid, nsg,
                        (threadgroup RxQmvSmem<typename T::bits>&)sm, tots);
        }
    }
};

template <typename T, typename F>
[[kernel]] void gguf_qmatvec(device const typename T::bits* A  [[buffer(0)]],
                             device const uint*             QS [[buffer(1)]],
                             device const uint*             MT [[buffer(2)]],
                             device typename T::bits*       Y  [[buffer(3)]],
                             constant RxMatmulParams&       P  [[buffer(4)]],
                             uint3 tg  [[threadgroup_position_in_grid]],
                             uint3 lt  [[thread_position_in_threadgroup]],
                             uint3 tpg [[threads_per_threadgroup]]) {
    typedef RxGgufQmvDisp<T, F, false, RX_QMV_SG_MAX> Disp;
    threadgroup typename Disp::Smem sm;
    const uint r = tg.y, bz = r / P.m, i = r % P.m, n0 = tg.x * 32u;
    const long a_base = P.a_off + long(bz) * P.a_bs + long(i) * P.a_rs;
    const RxQmvGguf<T, F> src{QS, MT, P.k, 0u};
    float tot[1];
    Disp::template rows<1>(A, a_base, P.a_cs, &src, P.n, P.k, n0, lt.x, tpg.x / 32u, sm, tot);
    if (lt.x < 32u && n0 + lt.x < P.n) Y[ulong(r) * P.n + n0 + lt.x] = T::store(tot[0]);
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
    typedef RxGgufQmvDisp<T, F, true, RX_QMV_SG_MAX> Disp;
    threadgroup typename Disp::Smem sm;
    const uint r = tg.y, bz = r / P.m, i = r % P.m, n0 = tg.x * 8u;
    const long a_base = P.a_off + long(bz) * P.a_bs + long(i) * P.a_rs;
    const RxQmvGguf<T, F> src{QS, MT, P.k, 0u};
    float tot[1];
    Disp::template rows<1>(A, a_base, P.a_cs, &src, P.n, P.k, n0, lt.x, tpg.x / 32u, sm, tot);
    if ((lt.x >> 3) == 0u && n0 + (lt.x & 7u) < P.n) Y[ulong(r) * P.n + n0 + (lt.x & 7u)] = T::store(tot[0]);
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
