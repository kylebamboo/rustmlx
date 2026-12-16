// Tier T1 bucketed coalesced K-parallel MoE GGUF QMV (`ExecMode::Fast`, sparse batches
// `FAST_GATHER_BUCKET_MIN_ROWS <= rows <= E * 4`, e.g. Qwen4-35B `B = 4` MTP `M_tot = 16`):
//   - `t1_moe_gguf_bucket_qmv_<fmt>_<dt>`: single bucketed expert matvec (`down_proj`)
//   - `t1_moe_gguf_bucket_qmv_act_<fmt>_<dt>`: fused `gate + up + SwiGLU (aux==0) | GeGLU (aux==1)`
// Consumes `moe_bucket` (`sc` in buffer(7)), streaming each active expert's quantized weights ONCE
// across 2 rows per chunk in the bucket (`BN = 8`, 4 SGs, `NR = 2`, 0 SRAM, 0 barriers, 0 stack spills).
// Grid: indirect `{ceil(N / 8), n_active_items, 1}`, 128 threads.

template <typename T>
static inline void t1_moe_load_x16(
    device const T* X,
    long x_row,
    bool contig,
    bool aligned4,
    long x_cs,
    uint k0,
    thread float (&xv)[16]
) {
    if (aligned4) {
        device const vec<T, 4>* vp = reinterpret_cast<device const vec<T, 4>*>(X + x_row + k0);
        _Pragma("unroll") for (uint q = 0; q < 4u; ++q) {
            const float4 fv = float4(vp[q]);
            xv[q * 4u + 0u] = fv.x;
            xv[q * 4u + 1u] = fv.y;
            xv[q * 4u + 2u] = fv.z;
            xv[q * 4u + 3u] = fv.w;
        }
    } else if (contig) {
        device const T* xp = X + x_row + k0;
        _Pragma("unroll") for (uint i = 0; i < 16u; ++i) xv[i] = t1_to_f32(xp[i]);
    } else {
        _Pragma("unroll") for (uint i = 0; i < 16u; ++i) {
            xv[i] = t1_to_f32(X[x_row + long(k0 + i) * x_cs]);
        }
    }
}

template <typename T, typename F>
[[kernel]] void t1_moe_gguf_bucket_qmv(
    device const T*               X     [[buffer(0)]],
    device const uint*            QS    [[buffer(1)]],
    device const uint*            MT    [[buffer(2)]],
    device T*                     Y     [[buffer(4)]],
    constant T1MoeGatherParams&   P     [[buffer(5)]],
    device const uint*            sc    [[buffer(7)]],
    uint3                         tg    [[threadgroup_position_in_grid]],
    uint                          sg_id [[simdgroup_index_in_threadgroup]],
    uint                          lane  [[thread_index_in_simdgroup]]
) {
    constexpr uint NR = 2u;
    constexpr uint W_PER_SEG = 16u / F::PER;
    const uint n_base = (tg.x * 4u + sg_id) * NR;
    if (n_base >= P.n) return;

    uint e = 0u;
    device const uint* rows = nullptr;
    uint len = 0u;
    if (!t1_moe_load_item(sc, P, tg.y, e, rows, len)) return;

    if (e >= P.e) {
        if (lane == 0u) {
            const float qnan = as_type<float>(0x7fc00000u);
            for (uint m = 0; m < len; ++m) {
                const ulong y_base = ulong(rows[m]) * P.n;
                _Pragma("unroll") for (uint r = 0; r < NR; ++r) {
                    const uint col = n_base + r;
                    if (col < P.n) Y[y_base + col] = t1_from_f32<T>(qnan);
                }
            }
        }
        return;
    }

    const bool contig = (P.x_cs == 1);
    const uint n_segs = P.k >> 4;
    const ulong words_per_row = ulong(P.k / F::PER);
    const ulong e_col_base = ulong(e) * P.n;

    // 2 rows per chunk with zero dynamically-indexed arrays (avoids Metal stack spills of `xv[4][16]`).
    for (uint m_off = 0u; m_off < len; m_off += 2u) {
        const bool has_m1 = (m_off + 1u) < len;
        const uint r0_id = rows[m_off];
        const long xr0 = P.x_off + long(r0_id / P.kk) * P.x_ts + long(r0_id % P.kk) * P.x_js;
        const bool al0 = contig && ((xr0 & 3l) == 0l);
        const uint r1_id = has_m1 ? rows[m_off + 1u] : r0_id;
        const long xr1 = has_m1 ? (P.x_off + long(r1_id / P.kk) * P.x_ts + long(r1_id % P.kk) * P.x_js) : xr0;
        const bool al1 = has_m1 && contig && ((xr1 & 3l) == 0l);

        float acc0_0 = 0.0f, acc0_1 = 0.0f;
        float acc1_0 = 0.0f, acc1_1 = 0.0f;

        if (!has_m1) {
            for (uint seg = lane; seg < n_segs; seg += 32u) {
                const uint k0 = seg << 4;
                float xv0[16];
                t1_moe_load_x16(X, xr0, contig, al0, P.x_cs, k0, xv0);
                _Pragma("unroll") for (uint r = 0; r < NR; ++r) {
                    const uint col = n_base + r;
                    if (col < P.n) {
                        const ulong wrow = e_col_base + col;
                        const typename F::Meta ms = F::seg(MT, wrow, k0, P.k);
                        const ulong qbase = wrow * words_per_row + ulong(seg) * W_PER_SEG;
                        float a0 = 0.0f;
                        _Pragma("unroll") for (uint j = 0; j < W_PER_SEG; ++j) {
                            const uint w = QS[qbase + j];
                            const typename F::Meta mw = F::word(ms, j);
                            _Pragma("unroll") for (uint ex = 0; ex < F::PER; ++ex) {
                                a0 = fma(xv0[j * F::PER + ex], F::deq(w, ex, mw), a0);
                            }
                        }
                        if (r == 0u) acc0_0 += a0; else acc0_1 += a0;
                    }
                }
            }
            const ulong y0 = ulong(r0_id) * P.n;
            const float s0_0 = simd_sum(acc0_0);
            const float s0_1 = simd_sum(acc0_1);
            if (lane == 0u) {
                Y[y0 + n_base] = t1_from_f32<T>(s0_0);
                if (n_base + 1u < P.n) Y[y0 + n_base + 1u] = t1_from_f32<T>(s0_1);
            }
        } else {
            for (uint seg = lane; seg < n_segs; seg += 32u) {
                const uint k0 = seg << 4;
                float xv0[16];
                float xv1[16];
                t1_moe_load_x16(X, xr0, contig, al0, P.x_cs, k0, xv0);
                t1_moe_load_x16(X, xr1, contig, al1, P.x_cs, k0, xv1);
                _Pragma("unroll") for (uint r = 0; r < NR; ++r) {
                    const uint col = n_base + r;
                    if (col < P.n) {
                        const ulong wrow = e_col_base + col;
                        const typename F::Meta ms = F::seg(MT, wrow, k0, P.k);
                        const ulong qbase = wrow * words_per_row + ulong(seg) * W_PER_SEG;
                        float a0 = 0.0f, a1 = 0.0f;
                        _Pragma("unroll") for (uint j = 0; j < W_PER_SEG; ++j) {
                            const uint w = QS[qbase + j];
                            const typename F::Meta mw = F::word(ms, j);
                            _Pragma("unroll") for (uint ex = 0; ex < F::PER; ++ex) {
                                const float wv = F::deq(w, ex, mw);
                                const uint xi = j * F::PER + ex;
                                a0 = fma(xv0[xi], wv, a0);
                                a1 = fma(xv1[xi], wv, a1);
                            }
                        }
                        if (r == 0u) { acc0_0 += a0; acc1_0 += a1; }
                        else         { acc0_1 += a0; acc1_1 += a1; }
                    }
                }
            }
            const ulong y0 = ulong(r0_id) * P.n;
            const ulong y1 = ulong(r1_id) * P.n;
            const float s0_0 = simd_sum(acc0_0), s0_1 = simd_sum(acc0_1);
            const float s1_0 = simd_sum(acc1_0), s1_1 = simd_sum(acc1_1);
            if (lane == 0u) {
                Y[y0 + n_base] = t1_from_f32<T>(s0_0);
                Y[y1 + n_base] = t1_from_f32<T>(s1_0);
                if (n_base + 1u < P.n) {
                    Y[y0 + n_base + 1u] = t1_from_f32<T>(s0_1);
                    Y[y1 + n_base + 1u] = t1_from_f32<T>(s1_1);
                }
            }
        }
    }
}

static inline float t1_moe_apply_act(float g, float u, uint aux) {
    float act;
    if (aux != 0u) {
        const float inner = 0.7978845608028654f * (g + 0.044715f * g * g * g);
        act = 0.5f * g * (1.0f + fast::tanh(clamp(inner, -15.0f, 15.0f)));
    } else {
        act = (g >= -80.0f) ? (g / (1.0f + fast::exp(-g))) : 0.0f;
    }
    return act * u;
}

template <typename T, typename F>
[[kernel]] void t1_moe_gguf_bucket_qmv_act(
    device const T*               X     [[buffer(0)]],
    device const uint*            G_QS  [[buffer(1)]],
    device const uint*            G_MT  [[buffer(2)]],
    device const uint*            U_QS  [[buffer(3)]],
    device const uint*            U_MT  [[buffer(4)]],
    device T*                     Y     [[buffer(5)]],
    constant T1MoeGatherParams&   P     [[buffer(6)]],
    device const uint*            sc    [[buffer(7)]],
    uint3                         tg    [[threadgroup_position_in_grid]],
    uint                          sg_id [[simdgroup_index_in_threadgroup]],
    uint                          lane  [[thread_index_in_simdgroup]]
) {
    constexpr uint NR = 2u;
    constexpr uint W_PER_SEG = 16u / F::PER;
    const uint n_base = (tg.x * 4u + sg_id) * NR;
    if (n_base >= P.n) return;

    uint e = 0u;
    device const uint* rows = nullptr;
    uint len = 0u;
    if (!t1_moe_load_item(sc, P, tg.y, e, rows, len)) return;

    if (e >= P.e) {
        if (lane == 0u) {
            const float qnan = as_type<float>(0x7fc00000u);
            for (uint m = 0; m < len; ++m) {
                const ulong y_base = ulong(rows[m]) * P.n;
                _Pragma("unroll") for (uint r = 0; r < NR; ++r) {
                    const uint col = n_base + r;
                    if (col < P.n) Y[y_base + col] = t1_from_f32<T>(qnan);
                }
            }
        }
        return;
    }

    const bool contig = (P.x_cs == 1);
    const uint n_segs = P.k >> 4;
    const ulong words_per_row = ulong(P.k / F::PER);
    const ulong e_col_base = ulong(e) * P.n;

    for (uint m_off = 0u; m_off < len; m_off += 2u) {
        const bool has_m1 = (m_off + 1u) < len;
        const uint r0_id = rows[m_off];
        const long xr0 = P.x_off + long(r0_id / P.kk) * P.x_ts + long(r0_id % P.kk) * P.x_js;
        const bool al0 = contig && ((xr0 & 3l) == 0l);
        const uint r1_id = has_m1 ? rows[m_off + 1u] : r0_id;
        const long xr1 = has_m1 ? (P.x_off + long(r1_id / P.kk) * P.x_ts + long(r1_id % P.kk) * P.x_js) : xr0;
        const bool al1 = has_m1 && contig && ((xr1 & 3l) == 0l);

        float g0_0 = 0.0f, g0_1 = 0.0f, u0_0 = 0.0f, u0_1 = 0.0f;
        float g1_0 = 0.0f, g1_1 = 0.0f, u1_0 = 0.0f, u1_1 = 0.0f;

        if (!has_m1) {
            for (uint seg = lane; seg < n_segs; seg += 32u) {
                const uint k0 = seg << 4;
                float xv0[16];
                t1_moe_load_x16(X, xr0, contig, al0, P.x_cs, k0, xv0);
                _Pragma("unroll") for (uint r = 0; r < NR; ++r) {
                    const uint col = n_base + r;
                    if (col < P.n) {
                        const ulong wrow = e_col_base + col;
                        const ulong qbase = wrow * words_per_row + ulong(seg) * W_PER_SEG;
                        const typename F::Meta mg = F::seg(G_MT, wrow, k0, P.k);
                        const typename F::Meta mu = F::seg(U_MT, wrow, k0, P.k);
                        float ag = 0.0f, au = 0.0f;
                        _Pragma("unroll") for (uint j = 0; j < W_PER_SEG; ++j) {
                            const uint wg = G_QS[qbase + j];
                            const uint wu = U_QS[qbase + j];
                            const typename F::Meta mwg = F::word(mg, j);
                            const typename F::Meta mwu = F::word(mu, j);
                            _Pragma("unroll") for (uint ex = 0; ex < F::PER; ++ex) {
                                const float xval = xv0[j * F::PER + ex];
                                ag = fma(xval, F::deq(wg, ex, mwg), ag);
                                au = fma(xval, F::deq(wu, ex, mwu), au);
                            }
                        }
                        if (r == 0u) { g0_0 += ag; u0_0 += au; }
                        else         { g0_1 += ag; u0_1 += au; }
                    }
                }
            }
            const ulong y0 = ulong(r0_id) * P.n;
            const float sg0 = simd_sum(g0_0), su0 = simd_sum(u0_0);
            const float sg1 = simd_sum(g0_1), su1 = simd_sum(u0_1);
            if (lane == 0u) {
                Y[y0 + n_base] = t1_from_f32<T>(t1_moe_apply_act(sg0, su0, P.aux));
                if (n_base + 1u < P.n) Y[y0 + n_base + 1u] = t1_from_f32<T>(t1_moe_apply_act(sg1, su1, P.aux));
            }
        } else {
            for (uint seg = lane; seg < n_segs; seg += 32u) {
                const uint k0 = seg << 4;
                float xv0[16];
                float xv1[16];
                t1_moe_load_x16(X, xr0, contig, al0, P.x_cs, k0, xv0);
                t1_moe_load_x16(X, xr1, contig, al1, P.x_cs, k0, xv1);
                _Pragma("unroll") for (uint r = 0; r < NR; ++r) {
                    const uint col = n_base + r;
                    if (col < P.n) {
                        const ulong wrow = e_col_base + col;
                        const ulong qbase = wrow * words_per_row + ulong(seg) * W_PER_SEG;
                        const typename F::Meta mg = F::seg(G_MT, wrow, k0, P.k);
                        const typename F::Meta mu = F::seg(U_MT, wrow, k0, P.k);
                        float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
                        _Pragma("unroll") for (uint j = 0; j < W_PER_SEG; ++j) {
                            const uint wg = G_QS[qbase + j];
                            const uint wu = U_QS[qbase + j];
                            const typename F::Meta mwg = F::word(mg, j);
                            const typename F::Meta mwu = F::word(mu, j);
                            _Pragma("unroll") for (uint ex = 0; ex < F::PER; ++ex) {
                                const float vg = F::deq(wg, ex, mwg);
                                const float vu = F::deq(wu, ex, mwu);
                                const uint xi = j * F::PER + ex;
                                ag0 = fma(xv0[xi], vg, ag0);
                                au0 = fma(xv0[xi], vu, au0);
                                ag1 = fma(xv1[xi], vg, ag1);
                                au1 = fma(xv1[xi], vu, au1);
                            }
                        }
                        if (r == 0u) { g0_0 += ag0; u0_0 += au0; g1_0 += ag1; u1_0 += au1; }
                        else         { g0_1 += ag0; u0_1 += au0; g1_1 += ag1; u1_1 += au1; }
                    }
                }
            }
            const ulong y0 = ulong(r0_id) * P.n;
            const ulong y1 = ulong(r1_id) * P.n;
            const float sg00 = simd_sum(g0_0), su00 = simd_sum(u0_0);
            const float sg01 = simd_sum(g0_1), su01 = simd_sum(u0_1);
            const float sg10 = simd_sum(g1_0), su10 = simd_sum(u1_0);
            const float sg11 = simd_sum(g1_1), su11 = simd_sum(u1_1);
            if (lane == 0u) {
                Y[y0 + n_base] = t1_from_f32<T>(t1_moe_apply_act(sg00, su00, P.aux));
                Y[y1 + n_base] = t1_from_f32<T>(t1_moe_apply_act(sg10, su10, P.aux));
                if (n_base + 1u < P.n) {
                    Y[y0 + n_base + 1u] = t1_from_f32<T>(t1_moe_apply_act(sg01, su01, P.aux));
                    Y[y1 + n_base + 1u] = t1_from_f32<T>(t1_moe_apply_act(sg11, su11, P.aux));
                }
            }
        }
    }
}

#define RX_T1_MOE_BQMV_INST(FTAG, FTYPE, DTAG, DTYPE)                                              \
    template [[host_name("t1_moe_gguf_bucket_qmv_" #FTAG "_" #DTAG)]]                              \
    [[kernel]] void t1_moe_gguf_bucket_qmv<DTYPE, FTYPE>(                                          \
        device const DTYPE*, device const uint*, device const uint*, device DTYPE*,                \
        constant T1MoeGatherParams&, device const uint*, uint3, uint, uint);                       \
    template [[host_name("t1_moe_gguf_bucket_qmv_act_" #FTAG "_" #DTAG)]]                          \
    [[kernel]] void t1_moe_gguf_bucket_qmv_act<DTYPE, FTYPE>(                                      \
        device const DTYPE*, device const uint*, device const uint*,                               \
        device const uint*, device const uint*, device DTYPE*,                                     \
        constant T1MoeGatherParams&, device const uint*, uint3, uint, uint);

#define RX_T1_MOE_BQMV_FMT(FTAG, FTYPE)                                                            \
    RX_T1_MOE_BQMV_INST(FTAG, FTYPE, f32, float)                                                   \
    RX_T1_MOE_BQMV_INST(FTAG, FTYPE, f16, half)                                                    \
    RX_T1_MOE_BQMV_INST(FTAG, FTYPE, bf16, bfloat)

RX_T1_MOE_BQMV_FMT(q8_0, T1GgufQ8_0)
RX_T1_MOE_BQMV_FMT(q4_k, T1GgufQ4K)
RX_T1_MOE_BQMV_FMT(q6_k, T1GgufQ6K)
RX_T1_MOE_BQMV_FMT(q4_0, T1GgufQ4_0)
RX_T1_MOE_BQMV_FMT(q4_1, T1GgufQ4_1)
RX_T1_MOE_BQMV_FMT(q5_0, T1GgufQ5L<false>)
RX_T1_MOE_BQMV_FMT(q5_1, T1GgufQ5L<true>)
RX_T1_MOE_BQMV_FMT(q2_k, T1GgufQ2K)
RX_T1_MOE_BQMV_FMT(q3_k, T1GgufQ3K)
RX_T1_MOE_BQMV_FMT(q5_k, T1GgufQ5K)
RX_T1_MOE_BQMV_FMT(iq4_nl, T1GgufIQ4NL)
RX_T1_MOE_BQMV_FMT(iq4_xs, T1GgufIQ4XS)
RX_T1_MOE_BQMV_FMT(iq2_xxs, T1GgufIQ2XXS)
RX_T1_MOE_BQMV_FMT(iq2_xs, T1GgufIQ2XS)
RX_T1_MOE_BQMV_FMT(iq2_s, T1GgufIQ2S)
RX_T1_MOE_BQMV_FMT(iq3_xxs, T1GgufIQ3XXS)
RX_T1_MOE_BQMV_FMT(iq3_s, T1GgufIQ3S)
