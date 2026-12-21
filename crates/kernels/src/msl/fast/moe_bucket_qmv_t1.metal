// Tier T1 bucketed coalesced K-parallel MoE GGUF QMV (`ExecMode::Fast`, sparse batches
// `FAST_GATHER_BUCKET_MIN_ROWS <= rows <= E * 4`, e.g. Qwen4-35B `B = 4` MTP `M_tot = 16`):
//   - `t1_moe_gguf_bucket_qmv_<fmt>_<dt>`: single bucketed expert matvec (`down_proj`, optional expert bias when `aux==1`)
//   - `t1_moe_gguf_bucket_qmv_act_<fmt>_<dt>`: fused `gate + up + SwiGLU (aux==0) | GeGLU (aux==1) | biased swiglu_oai (aux==2)`
// Consumes `moe_bucket` (`sc` in buffer(7)), streaming each active expert's quantized weights ONCE
// across up to 4 rows per chunk (`BN = 8`, 4 SGs, `NR = 2`, 0 SRAM, 0 barriers, 0 stack spills).
// Grid: indirect `{ceil(N / 8), n_active_items, 1}`, 128 threads.

template <typename T>
static inline float4 t1_moe_load4(
    device const T* X,
    long x_row,
    uint ko,
    long x_cs,
    bool aligned4,
    bool contig
) {
    if (aligned4) {
        return float4(*reinterpret_cast<device const vec<T, 4>*>(X + x_row + ko));
    }
    if (contig) {
        device const T* xp = X + x_row + ko;
        return float4(t1_to_f32(xp[0]), t1_to_f32(xp[1]), t1_to_f32(xp[2]), t1_to_f32(xp[3])); // lint: allow-scalar-cast (unaligned fallback)
    }
    return float4(
        t1_to_f32(X[x_row + long(ko + 0u) * x_cs]),
        t1_to_f32(X[x_row + long(ko + 1u) * x_cs]),
        t1_to_f32(X[x_row + long(ko + 2u) * x_cs]),
        t1_to_f32(X[x_row + long(ko + 3u) * x_cs]));
}

static inline float t1_moe_add_bias(float s, float b, bool has_bias) {
    return has_bias ? (s + b) : s;
}

template <typename T, typename F>
[[kernel]] void t1_moe_gguf_bucket_qmv(
    device const T*               X     [[buffer(0)]],
    device const uint*            QS    [[buffer(1)]],
    device const uint*            MT    [[buffer(2)]],
    device const T*               BIAS  [[buffer(3)]],
    device T*                     Y     [[buffer(4)]],
    constant T1MoeGatherParams&   P     [[buffer(5)]],
    device const uint*            sc    [[buffer(7)]],
    uint3                         tg    [[threadgroup_position_in_grid]],
    uint                          sg_id [[simdgroup_index_in_threadgroup]],
    uint                          lane  [[thread_index_in_simdgroup]]
) {
    constexpr uint NR = 2u;
    constexpr uint W_PER_SEG = 16u / F::PER;
    constexpr uint Q_PER_W = F::PER / 4u;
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

    const bool has_c1 = (n_base + 1u) < P.n;
    const ulong wrow0 = ulong(e) * t1_gg_exp_rows(P, P.n) + ulong(n_base);
    const ulong wrow1 = has_c1 ? (wrow0 + 1ul) : wrow0;
    const bool contig = (P.x_cs == 1);
    const uint n_segs = P.k >> 4;
    const bool has_bias = (P.aux != 0u);
    const float b0 = has_bias ? t1_to_f32(BIAS[ulong(e) * P.n + n_base]) : 0.0f;
    const float b1 = (has_bias && has_c1) ? t1_to_f32(BIAS[ulong(e) * P.n + n_base + 1u]) : 0.0f;

    // Stream up to 4 rows per weight pass with zero `xv[16]` arrays (0 stack spills, 1 weight read for M=1..4).
    for (uint m_off = 0u; m_off < len; m_off += 4u) {
        const uint rem = len - m_off;
        const uint r0_id = rows[m_off];
        const long xr0 = P.x_off + long(r0_id / P.kk) * P.x_ts + long(r0_id % P.kk) * P.x_js;
        const bool al0 = contig && ((xr0 & 3l) == 0l);

        if (rem == 1u) {
            float acc0 = 0.0f, acc1 = 0.0f;
            for (uint seg = lane; seg < n_segs; seg += 32u) {
                const uint k0 = seg << 4;
                const typename F::Meta ms0 = F::seg(MT, wrow0, k0, P.k);
                const typename F::Meta ms1 = F::seg(MT, wrow1, k0, P.k);
                const ulong qb0 = T1QL<F>::at(wrow0, seg * 16u, P.k);
                const ulong qb1 = T1QL<F>::at(wrow1, seg * 16u, P.k);
                uint ws0[W_PER_SEG], ws1[W_PER_SEG];
                t1_load_seg_words_shared<W_PER_SEG>(QS, qb0, ws0);
                if (has_c1) t1_load_seg_words_shared<W_PER_SEG>(QS, qb1, ws1);
                _Pragma("unroll") for (uint j = 0; j < W_PER_SEG; ++j) {
                    const uint w0 = ws0[j];
                    const uint w1 = has_c1 ? ws1[j] : 0u;
                    const typename F::Meta mw0 = F::word(ms0, j);
                    const typename F::Meta mw1 = F::word(ms1, j);
                    _Pragma("unroll") for (uint q = 0; q < Q_PER_W; ++q) {
                        const uint ko = k0 + j * F::PER + (q << 2);
                        const float4 xv = t1_moe_load4(X, xr0, ko, P.x_cs, al0, contig);
                        const float4 dw0 = float4(
                            F::deq(w0, (q << 2) + 0u, mw0), F::deq(w0, (q << 2) + 1u, mw0),
                            F::deq(w0, (q << 2) + 2u, mw0), F::deq(w0, (q << 2) + 3u, mw0));
                        acc0 += dot(xv, dw0);
                        if (has_c1) {
                            const float4 dw1 = float4(
                                F::deq(w1, (q << 2) + 0u, mw1), F::deq(w1, (q << 2) + 1u, mw1),
                                F::deq(w1, (q << 2) + 2u, mw1), F::deq(w1, (q << 2) + 3u, mw1));
                            acc1 += dot(xv, dw1);
                        }
                    }
                }
            }
            const ulong y0 = ulong(r0_id) * P.n;
            const float s0 = simd_sum(acc0), s1 = simd_sum(acc1);
            if (lane == 0u) {
                Y[y0 + n_base] = t1_from_f32<T>(t1_moe_add_bias(s0, b0, has_bias));
                if (has_c1) Y[y0 + n_base + 1u] = t1_from_f32<T>(t1_moe_add_bias(s1, b1, has_bias));
            }
        } else {
            const uint r1_id = rows[m_off + 1u];
            const long xr1 = P.x_off + long(r1_id / P.kk) * P.x_ts + long(r1_id % P.kk) * P.x_js;
            const bool al1 = contig && ((xr1 & 3l) == 0l);
            const uint r2_id = (rem > 2u) ? rows[m_off + 2u] : r0_id;
            const long xr2 = (rem > 2u) ? (P.x_off + long(r2_id / P.kk) * P.x_ts + long(r2_id % P.kk) * P.x_js) : xr0;
            const bool al2 = (rem > 2u) && contig && ((xr2 & 3l) == 0l);
            const uint r3_id = (rem > 3u) ? rows[m_off + 3u] : r0_id;
            const long xr3 = (rem > 3u) ? (P.x_off + long(r3_id / P.kk) * P.x_ts + long(r3_id % P.kk) * P.x_js) : xr0;
            const bool al3 = (rem > 3u) && contig && ((xr3 & 3l) == 0l);

            float4 acc0 = float4(0.0f);
            float4 acc1 = float4(0.0f);
            for (uint seg = lane; seg < n_segs; seg += 32u) {
                const uint k0 = seg << 4;
                const typename F::Meta ms0 = F::seg(MT, wrow0, k0, P.k);
                const typename F::Meta ms1 = F::seg(MT, wrow1, k0, P.k);
                const ulong qb0 = T1QL<F>::at(wrow0, seg * 16u, P.k);
                const ulong qb1 = T1QL<F>::at(wrow1, seg * 16u, P.k);
                _Pragma("unroll") for (uint j = 0; j < W_PER_SEG; ++j) {
                    const uint w0 = QS[qb0 + j];
                    const uint w1 = QS[qb1 + j];
                    const typename F::Meta mw0 = F::word(ms0, j);
                    const typename F::Meta mw1 = F::word(ms1, j);
                    _Pragma("unroll") for (uint q = 0; q < Q_PER_W; ++q) {
                        const uint ko = k0 + j * F::PER + (q << 2);
                        const float4 x0 = t1_moe_load4(X, xr0, ko, P.x_cs, al0, contig);
                        const float4 x1 = t1_moe_load4(X, xr1, ko, P.x_cs, al1, contig);
                        const float4 x2 = (rem > 2u) ? t1_moe_load4(X, xr2, ko, P.x_cs, al2, contig) : float4(0.0f);
                        const float4 x3 = (rem > 3u) ? t1_moe_load4(X, xr3, ko, P.x_cs, al3, contig) : float4(0.0f);
                        const float4 dw0 = float4(
                            F::deq(w0, (q << 2) + 0u, mw0), F::deq(w0, (q << 2) + 1u, mw0),
                            F::deq(w0, (q << 2) + 2u, mw0), F::deq(w0, (q << 2) + 3u, mw0));
                        acc0.x += dot(x0, dw0);
                        acc0.y += dot(x1, dw0);
                        if (rem > 2u) acc0.z += dot(x2, dw0);
                        if (rem > 3u) acc0.w += dot(x3, dw0);
                        if (has_c1) {
                            const float4 dw1 = float4(
                                F::deq(w1, (q << 2) + 0u, mw1), F::deq(w1, (q << 2) + 1u, mw1),
                                F::deq(w1, (q << 2) + 2u, mw1), F::deq(w1, (q << 2) + 3u, mw1));
                            acc1.x += dot(x0, dw1);
                            acc1.y += dot(x1, dw1);
                            if (rem > 2u) acc1.z += dot(x2, dw1);
                            if (rem > 3u) acc1.w += dot(x3, dw1);
                        }
                    }
                }
            }
            const float s00 = simd_sum(acc0.x), s01 = simd_sum(acc1.x);
            const float s10 = simd_sum(acc0.y), s11 = simd_sum(acc1.y);
            const float s20 = (rem > 2u) ? simd_sum(acc0.z) : 0.0f;
            const float s21 = (rem > 2u) ? simd_sum(acc1.z) : 0.0f;
            const float s30 = (rem > 3u) ? simd_sum(acc0.w) : 0.0f;
            const float s31 = (rem > 3u) ? simd_sum(acc1.w) : 0.0f;
            if (lane == 0u) {
                const ulong y0 = ulong(r0_id) * P.n, y1 = ulong(r1_id) * P.n;
                Y[y0 + n_base] = t1_from_f32<T>(t1_moe_add_bias(s00, b0, has_bias));
                Y[y1 + n_base] = t1_from_f32<T>(t1_moe_add_bias(s10, b0, has_bias));
                if (has_c1) {
                    Y[y0 + n_base + 1u] = t1_from_f32<T>(t1_moe_add_bias(s01, b1, has_bias));
                    Y[y1 + n_base + 1u] = t1_from_f32<T>(t1_moe_add_bias(s11, b1, has_bias));
                }
                if (rem > 2u) {
                    const ulong y2 = ulong(r2_id) * P.n;
                    Y[y2 + n_base] = t1_from_f32<T>(t1_moe_add_bias(s20, b0, has_bias));
                    if (has_c1) Y[y2 + n_base + 1u] = t1_from_f32<T>(t1_moe_add_bias(s21, b1, has_bias));
                }
                if (rem > 3u) {
                    const ulong y3 = ulong(r3_id) * P.n;
                    Y[y3 + n_base] = t1_from_f32<T>(t1_moe_add_bias(s30, b0, has_bias));
                    if (has_c1) Y[y3 + n_base + 1u] = t1_from_f32<T>(t1_moe_add_bias(s31, b1, has_bias));
                }
            }
        }
    }
}

static inline float t1_moe_apply_act(
    float g, float u, uint aux, float gb, float ub, float alpha, float limit
) {
    if (aux == 2u) {
        const float x = min(g + gb, limit);
        const float y = clamp(u + ub, -limit, limit);
        const float ax = alpha * x;
        const float glu = (ax < -80.0f) ? 0.0f : (x / (1.0f + fast::exp(-ax)));
        return glu * (y + 1.0f);
    }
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
    device const T*               X      [[buffer(0)]],
    device const uint*            G_QS   [[buffer(1)]],
    device const uint*            G_MT   [[buffer(2)]],
    device const uint*            U_QS   [[buffer(3)]],
    device const uint*            U_MT   [[buffer(4)]],
    device T*                     Y      [[buffer(5)]],
    constant T1MoeGatherParams&   P      [[buffer(6)]],
    device const uint*            sc     [[buffer(7)]],
    device const T*               G_BIAS [[buffer(8)]],
    device const T*               U_BIAS [[buffer(9)]],
    uint3                         tg     [[threadgroup_position_in_grid]],
    uint                          sg_id  [[simdgroup_index_in_threadgroup]],
    uint                          lane   [[thread_index_in_simdgroup]]
) {
    constexpr uint NR = 2u;
    constexpr uint W_PER_SEG = 16u / F::PER;
    constexpr uint Q_PER_W = F::PER / 4u;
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

    const bool has_c1 = (n_base + 1u) < P.n;
    const ulong wrow0 = ulong(e) * t1_gg_exp_rows(P, P.n) + ulong(n_base);
    const ulong wrow1 = has_c1 ? (wrow0 + 1ul) : wrow0;
    const bool contig = (P.x_cs == 1);
    const uint n_segs = P.k >> 4;
    const bool is_oai = (P.aux == 2u);
    const float gb0 = is_oai ? t1_to_f32(G_BIAS[ulong(e) * P.n + n_base]) : 0.0f;
    const float ub0 = is_oai ? t1_to_f32(U_BIAS[ulong(e) * P.n + n_base]) : 0.0f;
    const float gb1 = (is_oai && has_c1) ? t1_to_f32(G_BIAS[ulong(e) * P.n + n_base + 1u]) : 0.0f;
    const float ub1 = (is_oai && has_c1) ? t1_to_f32(U_BIAS[ulong(e) * P.n + n_base + 1u]) : 0.0f;
    const float oai_alpha = is_oai ? as_type<float>(uint(P.w_ns)) : 0.0f;
    const float oai_limit = is_oai ? as_type<float>(uint(P.w_ks)) : 0.0f;

    for (uint m_off = 0u; m_off < len; m_off += 4u) {
        const uint rem = len - m_off;
        const uint r0_id = rows[m_off];
        const long xr0 = P.x_off + long(r0_id / P.kk) * P.x_ts + long(r0_id % P.kk) * P.x_js;
        const bool al0 = contig && ((xr0 & 3l) == 0l);

        if (rem == 1u) {
            float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
            for (uint seg = lane; seg < n_segs; seg += 32u) {
                const uint k0 = seg << 4;
                const typename F::Meta mg0 = F::seg(G_MT, wrow0, k0, P.k);
                const typename F::Meta mu0 = F::seg(U_MT, wrow0, k0, P.k);
                const typename F::Meta mg1 = F::seg(G_MT, wrow1, k0, P.k);
                const typename F::Meta mu1 = F::seg(U_MT, wrow1, k0, P.k);
                const ulong qb0 = T1QL<F>::at(wrow0, seg * 16u, P.k);
                const ulong qb1 = T1QL<F>::at(wrow1, seg * 16u, P.k);
                uint wgs0[W_PER_SEG], wus0[W_PER_SEG], wgs1[W_PER_SEG], wus1[W_PER_SEG];
                t1_load_seg_words_shared<W_PER_SEG>(G_QS, qb0, wgs0);
                t1_load_seg_words_shared<W_PER_SEG>(U_QS, qb0, wus0);
                if (has_c1) {
                    t1_load_seg_words_shared<W_PER_SEG>(G_QS, qb1, wgs1);
                    t1_load_seg_words_shared<W_PER_SEG>(U_QS, qb1, wus1);
                }
                _Pragma("unroll") for (uint j = 0; j < W_PER_SEG; ++j) {
                    const uint wg0 = wgs0[j], wu0 = wus0[j];
                    const uint wg1 = has_c1 ? wgs1[j] : 0u, wu1 = has_c1 ? wus1[j] : 0u;
                    const typename F::Meta mwg0 = F::word(mg0, j), mwu0 = F::word(mu0, j);
                    const typename F::Meta mwg1 = F::word(mg1, j), mwu1 = F::word(mu1, j);
                    _Pragma("unroll") for (uint q = 0; q < Q_PER_W; ++q) {
                        const uint ko = k0 + j * F::PER + (q << 2);
                        const float4 xv = t1_moe_load4(X, xr0, ko, P.x_cs, al0, contig);
                        const float4 dg0 = float4(
                            F::deq(wg0, (q << 2) + 0u, mwg0), F::deq(wg0, (q << 2) + 1u, mwg0),
                            F::deq(wg0, (q << 2) + 2u, mwg0), F::deq(wg0, (q << 2) + 3u, mwg0));
                        const float4 du0 = float4(
                            F::deq(wu0, (q << 2) + 0u, mwu0), F::deq(wu0, (q << 2) + 1u, mwu0),
                            F::deq(wu0, (q << 2) + 2u, mwu0), F::deq(wu0, (q << 2) + 3u, mwu0));
                        g0 += dot(xv, dg0);
                        u0 += dot(xv, du0);
                        if (has_c1) {
                            const float4 dg1 = float4(
                                F::deq(wg1, (q << 2) + 0u, mwg1), F::deq(wg1, (q << 2) + 1u, mwg1),
                                F::deq(wg1, (q << 2) + 2u, mwg1), F::deq(wg1, (q << 2) + 3u, mwg1));
                            const float4 du1 = float4(
                                F::deq(wu1, (q << 2) + 0u, mwu1), F::deq(wu1, (q << 2) + 1u, mwu1),
                                F::deq(wu1, (q << 2) + 2u, mwu1), F::deq(wu1, (q << 2) + 3u, mwu1));
                            g1 += dot(xv, dg1);
                            u1 += dot(xv, du1);
                        }
                    }
                }
            }
            const ulong y0 = ulong(r0_id) * P.n;
            const float sg0 = simd_sum(g0), su0 = simd_sum(u0);
            const float sg1 = simd_sum(g1), su1 = simd_sum(u1);
            if (lane == 0u) {
                Y[y0 + n_base] = t1_from_f32<T>(t1_moe_apply_act(sg0, su0, P.aux, gb0, ub0, oai_alpha, oai_limit));
                if (has_c1) Y[y0 + n_base + 1u] = t1_from_f32<T>(t1_moe_apply_act(sg1, su1, P.aux, gb1, ub1, oai_alpha, oai_limit));
            }
        } else {
            const uint r1_id = rows[m_off + 1u];
            const long xr1 = P.x_off + long(r1_id / P.kk) * P.x_ts + long(r1_id % P.kk) * P.x_js;
            const bool al1 = contig && ((xr1 & 3l) == 0l);
            const uint r2_id = (rem > 2u) ? rows[m_off + 2u] : r0_id;
            const long xr2 = (rem > 2u) ? (P.x_off + long(r2_id / P.kk) * P.x_ts + long(r2_id % P.kk) * P.x_js) : xr0;
            const bool al2 = (rem > 2u) && contig && ((xr2 & 3l) == 0l);
            const uint r3_id = (rem > 3u) ? rows[m_off + 3u] : r0_id;
            const long xr3 = (rem > 3u) ? (P.x_off + long(r3_id / P.kk) * P.x_ts + long(r3_id % P.kk) * P.x_js) : xr0;
            const bool al3 = (rem > 3u) && contig && ((xr3 & 3l) == 0l);

            float4 g0 = float4(0.0f), u0 = float4(0.0f);
            float4 g1 = float4(0.0f), u1 = float4(0.0f);
            for (uint seg = lane; seg < n_segs; seg += 32u) {
                const uint k0 = seg << 4;
                const typename F::Meta mg0 = F::seg(G_MT, wrow0, k0, P.k);
                const typename F::Meta mu0 = F::seg(U_MT, wrow0, k0, P.k);
                const typename F::Meta mg1 = F::seg(G_MT, wrow1, k0, P.k);
                const typename F::Meta mu1 = F::seg(U_MT, wrow1, k0, P.k);
                const ulong qb0 = T1QL<F>::at(wrow0, seg * 16u, P.k);
                const ulong qb1 = T1QL<F>::at(wrow1, seg * 16u, P.k);
                _Pragma("unroll") for (uint j = 0; j < W_PER_SEG; ++j) {
                    const uint wg0 = G_QS[qb0 + j], wu0 = U_QS[qb0 + j];
                    const uint wg1 = G_QS[qb1 + j], wu1 = U_QS[qb1 + j];
                    const typename F::Meta mwg0 = F::word(mg0, j), mwu0 = F::word(mu0, j);
                    const typename F::Meta mwg1 = F::word(mg1, j), mwu1 = F::word(mu1, j);
                    _Pragma("unroll") for (uint q = 0; q < Q_PER_W; ++q) {
                        const uint ko = k0 + j * F::PER + (q << 2);
                        const float4 x0 = t1_moe_load4(X, xr0, ko, P.x_cs, al0, contig);
                        const float4 x1 = t1_moe_load4(X, xr1, ko, P.x_cs, al1, contig);
                        const float4 x2 = (rem > 2u) ? t1_moe_load4(X, xr2, ko, P.x_cs, al2, contig) : float4(0.0f);
                        const float4 x3 = (rem > 3u) ? t1_moe_load4(X, xr3, ko, P.x_cs, al3, contig) : float4(0.0f);
                        const float4 dg0 = float4(
                            F::deq(wg0, (q << 2) + 0u, mwg0), F::deq(wg0, (q << 2) + 1u, mwg0),
                            F::deq(wg0, (q << 2) + 2u, mwg0), F::deq(wg0, (q << 2) + 3u, mwg0));
                        const float4 du0 = float4(
                            F::deq(wu0, (q << 2) + 0u, mwu0), F::deq(wu0, (q << 2) + 1u, mwu0),
                            F::deq(wu0, (q << 2) + 2u, mwu0), F::deq(wu0, (q << 2) + 3u, mwu0));
                        g0.x += dot(x0, dg0); u0.x += dot(x0, du0);
                        g0.y += dot(x1, dg0); u0.y += dot(x1, du0);
                        if (rem > 2u) { g0.z += dot(x2, dg0); u0.z += dot(x2, du0); }
                        if (rem > 3u) { g0.w += dot(x3, dg0); u0.w += dot(x3, du0); }
                        if (has_c1) {
                            const float4 dg1 = float4(
                                F::deq(wg1, (q << 2) + 0u, mwg1), F::deq(wg1, (q << 2) + 1u, mwg1),
                                F::deq(wg1, (q << 2) + 2u, mwg1), F::deq(wg1, (q << 2) + 3u, mwg1));
                            const float4 du1 = float4(
                                F::deq(wu1, (q << 2) + 0u, mwu1), F::deq(wu1, (q << 2) + 1u, mwu1),
                                F::deq(wu1, (q << 2) + 2u, mwu1), F::deq(wu1, (q << 2) + 3u, mwu1));
                            g1.x += dot(x0, dg1); u1.x += dot(x0, du1);
                            g1.y += dot(x1, dg1); u1.y += dot(x1, du1);
                            if (rem > 2u) { g1.z += dot(x2, dg1); u1.z += dot(x2, du1); }
                            if (rem > 3u) { g1.w += dot(x3, dg1); u1.w += dot(x3, du1); }
                        }
                    }
                }
            }
            const float sg00 = simd_sum(g0.x), su00 = simd_sum(u0.x), sg01 = simd_sum(g1.x), su01 = simd_sum(u1.x);
            const float sg10 = simd_sum(g0.y), su10 = simd_sum(u0.y), sg11 = simd_sum(g1.y), su11 = simd_sum(u1.y);
            const float sg20 = (rem > 2u) ? simd_sum(g0.z) : 0.0f, su20 = (rem > 2u) ? simd_sum(u0.z) : 0.0f;
            const float sg21 = (rem > 2u) ? simd_sum(g1.z) : 0.0f, su21 = (rem > 2u) ? simd_sum(u1.z) : 0.0f;
            const float sg30 = (rem > 3u) ? simd_sum(g0.w) : 0.0f, su30 = (rem > 3u) ? simd_sum(u0.w) : 0.0f;
            const float sg31 = (rem > 3u) ? simd_sum(g1.w) : 0.0f, su31 = (rem > 3u) ? simd_sum(u1.w) : 0.0f;
            if (lane == 0u) {
                const ulong y0 = ulong(r0_id) * P.n, y1 = ulong(r1_id) * P.n;
                Y[y0 + n_base] = t1_from_f32<T>(t1_moe_apply_act(sg00, su00, P.aux, gb0, ub0, oai_alpha, oai_limit));
                Y[y1 + n_base] = t1_from_f32<T>(t1_moe_apply_act(sg10, su10, P.aux, gb0, ub0, oai_alpha, oai_limit));
                if (has_c1) {
                    Y[y0 + n_base + 1u] = t1_from_f32<T>(t1_moe_apply_act(sg01, su01, P.aux, gb1, ub1, oai_alpha, oai_limit));
                    Y[y1 + n_base + 1u] = t1_from_f32<T>(t1_moe_apply_act(sg11, su11, P.aux, gb1, ub1, oai_alpha, oai_limit));
                }
                if (rem > 2u) {
                    const ulong y2 = ulong(r2_id) * P.n;
                    Y[y2 + n_base] = t1_from_f32<T>(t1_moe_apply_act(sg20, su20, P.aux, gb0, ub0, oai_alpha, oai_limit));
                    if (has_c1) Y[y2 + n_base + 1u] = t1_from_f32<T>(t1_moe_apply_act(sg21, su21, P.aux, gb1, ub1, oai_alpha, oai_limit));
                }
                if (rem > 3u) {
                    const ulong y3 = ulong(r3_id) * P.n;
                    Y[y3 + n_base] = t1_from_f32<T>(t1_moe_apply_act(sg30, su30, P.aux, gb0, ub0, oai_alpha, oai_limit));
                    if (has_c1) Y[y3 + n_base + 1u] = t1_from_f32<T>(t1_moe_apply_act(sg31, su31, P.aux, gb1, ub1, oai_alpha, oai_limit));
                }
            }
        }
    }
}

#define RX_T1_MOE_BQMV_INST(FTAG, FTYPE, DTAG, DTYPE)                                              \
    template [[host_name("t1_moe_gguf_bucket_qmv_" #FTAG "_" #DTAG)]]                              \
    [[kernel]] void t1_moe_gguf_bucket_qmv<DTYPE, FTYPE>(                                          \
        device const DTYPE*, device const uint*, device const uint*, device const DTYPE*,          \
        device DTYPE*, constant T1MoeGatherParams&, device const uint*, uint3, uint, uint);        \
    template [[host_name("t1_moe_gguf_bucket_qmv_act_" #FTAG "_" #DTAG)]]                          \
    [[kernel]] void t1_moe_gguf_bucket_qmv_act<DTYPE, FTYPE>(                                      \
        device const DTYPE*, device const uint*, device const uint*,                               \
        device const uint*, device const uint*, device DTYPE*,                                     \
        constant T1MoeGatherParams&, device const uint*,                                           \
        device const DTYPE*, device const DTYPE*, uint3, uint, uint);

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
RX_T1_MOE_BQMV_FMT(mxfp4, T1GgufMXFP4)
RX_T1_MOE_BQMV_FMT(nvfp4, T1GgufNVFP4)
RX_T1_MOE_BQMV_FMT(q1_0, T1GgufQ1_0)
RX_T1_MOE_BQMV_FMT(q2_0, T1GgufQ2_0)
RX_T1_MOE_BQMV_FMT(ptq1_0, T1GgufPTQ1_0)
