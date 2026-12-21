// Tier T1 coalesced K-parallel MoE GGUF QMV (`ExecMode::Fast`, decode `rows < 32`):
//   - `t1_moe_gguf_qmv_<fmt>_<dt>`: single gathered GGUF expert matvec (`down_proj`, optional expert bias when `aux==1`)
//   - `t1_moe_gguf_qmv_act_<fmt>_<dt>`: fused `gate + up + SwiGLU (aux==0) | GeGLU (aux==1) | biased swiglu_oai (aux==2)`
// 128 threads (4 SGs), NR = 2 output columns/SG = 8 columns/TG, 0 SRAM, 0 TG barriers.
// Grid: `(ceil(N / 8), rows, 1)`.

template <typename T>
inline float4 t1_moe_qmv_load4(device const T* X, long base, uint off, long cs, bool aligned4, bool contig) {
    if (aligned4) {
        return float4(*reinterpret_cast<device const vec<T, 4>*>(X + base + long(off)));
    }
    if (contig) {
        device const T* p = X + base + long(off);
        return float4(t1_to_f32(p[0]), t1_to_f32(p[1]), t1_to_f32(p[2]), t1_to_f32(p[3])); // lint: allow-scalar-cast
    }
    return float4(
        t1_to_f32(X[base + long(off) * cs]),
        t1_to_f32(X[base + long(off + 1u) * cs]),
        t1_to_f32(X[base + long(off + 2u) * cs]),
        t1_to_f32(X[base + long(off + 3u) * cs])
    );
}

template <uint W_PER_SEG>
static inline void t1_moe_load_seg_words(device const uint* QS, ulong qbase, thread uint out[W_PER_SEG]) {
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

template <typename T, typename F>
[[kernel]] void t1_moe_gguf_qmv(
    device const T*               X    [[buffer(0)]],
    device const uint*            QS   [[buffer(1)]],
    device const uint*            MT   [[buffer(2)]],
    device const T*               BIAS [[buffer(3)]],
    device T*                     Y    [[buffer(4)]],
    constant T1MoeGatherParams&   P    [[buffer(5)]],
    device const uint*            IDX  [[buffer(6)]],
    uint3                         tg   [[threadgroup_position_in_grid]],
    uint                          sg_id [[simdgroup_index_in_threadgroup]],
    uint                          lane  [[thread_index_in_simdgroup]]
) {
    constexpr uint NR = 2;
    constexpr uint W_PER_SEG = 16u / F::PER;
    const uint n_base = (tg.x * 4u + sg_id) * NR;
    const uint row = tg.y;
    const uint rows = P.t * P.kk;
    if (n_base >= P.n || row >= rows) return;

    const uint e = IDX[P.idx_off + row];
    if (e >= P.e) {
        if (lane == 0u) {
            const float qnan = as_type<float>(0x7fc00000u); // lint:allow
            _Pragma("unroll") for (uint r = 0; r < NR; ++r) {
                const uint col = n_base + r;
                if (col < P.n) Y[ulong(row) * P.n + col] = t1_from_f32<T>(qnan);
            }
        }
        return;
    }

    const uint tok = row / P.kk;
    const uint slot = row % P.kk;
    const long x_row = P.x_off + long(tok) * P.x_ts + long(slot) * P.x_js;
    const bool contig = (P.x_cs == 1);
    const uint n_segs = P.k >> 4;
    const ulong e_col_base = ulong(e) * t1_gg_exp_rows(P, P.n);

    float acc[NR];
    _Pragma("unroll") for (uint r = 0; r < NR; ++r) acc[r] = 0.0f;

    const bool has1 = (n_base + 1u) < P.n;
    const ulong wrow0 = e_col_base + n_base;
    const ulong wrow1 = has1 ? (e_col_base + n_base + 1u) : wrow0;
    const bool aligned4 = contig && ((x_row & 3l) == 0l);
    for (uint seg = lane; seg < n_segs; seg += 32u) {
        const uint k0 = seg << 4;
        const typename F::Meta ms0 = F::seg(MT, wrow0, k0, P.k);
        const typename F::Meta ms1 = F::seg(MT, wrow1, k0, P.k);
        const ulong qbase0 = T1QL<F>::at(wrow0, seg * 16u, P.k);
        const ulong qbase1 = T1QL<F>::at(wrow1, seg * 16u, P.k);
        uint ws0[W_PER_SEG], ws1[W_PER_SEG];
        t1_moe_load_seg_words<W_PER_SEG>(QS, qbase0, ws0);
        if (has1) t1_moe_load_seg_words<W_PER_SEG>(QS, qbase1, ws1);
        _Pragma("unroll") for (uint j = 0; j < W_PER_SEG; ++j) {
            const uint w0 = ws0[j];
            const uint w1 = has1 ? ws1[j] : 0u;
            const typename F::Meta mw0 = F::word(ms0, j);
            const typename F::Meta mw1 = F::word(ms1, j);
            _Pragma("unroll") for (uint ex = 0; ex < F::PER; ex += 4u) {
                const float4 xv = t1_moe_qmv_load4(X, x_row, k0 + j * F::PER + ex, P.x_cs, aligned4, contig);
                const float4 dw0 = float4(
                    F::deq(w0, ex, mw0), F::deq(w0, ex + 1u, mw0),
                    F::deq(w0, ex + 2u, mw0), F::deq(w0, ex + 3u, mw0));
                acc[0] += dot(xv, dw0);
                if (has1) {
                    const float4 dw1 = float4(
                        F::deq(w1, ex, mw1), F::deq(w1, ex + 1u, mw1),
                        F::deq(w1, ex + 2u, mw1), F::deq(w1, ex + 3u, mw1));
                    acc[1] += dot(xv, dw1);
                }
            }
        }
    }

    const bool has_bias = (P.aux != 0u);
    const ulong b_base = has_bias ? (ulong(e) * P.n) : 0ul;
    _Pragma("unroll") for (uint r = 0; r < NR; ++r) {
        float sum = simd_sum(acc[r]);
        const uint col = n_base + r;
        if (lane == 0u && col < P.n) {
            if (has_bias) sum += t1_to_f32(BIAS[b_base + col]);
            Y[ulong(row) * P.n + col] = t1_from_f32<T>(sum);
        }
    }
}

template <typename T, typename F>
[[kernel]] void t1_moe_gguf_qmv_act(
    device const T*               X      [[buffer(0)]],
    device const uint*            G_QS   [[buffer(1)]],
    device const uint*            G_MT   [[buffer(2)]],
    device const uint*            U_QS   [[buffer(3)]],
    device const uint*            U_MT   [[buffer(4)]],
    device T*                     Y      [[buffer(5)]],
    constant T1MoeGatherParams&   P      [[buffer(6)]],
    device const uint*            IDX    [[buffer(7)]],
    device const T*               G_BIAS [[buffer(8)]],
    device const T*               U_BIAS [[buffer(9)]],
    uint3                         tg     [[threadgroup_position_in_grid]],
    uint                          sg_id  [[simdgroup_index_in_threadgroup]],
    uint                          lane   [[thread_index_in_simdgroup]]
) {
    constexpr uint NR = 2;
    constexpr uint W_PER_SEG = 16u / F::PER;
    const uint n_base = (tg.x * 4u + sg_id) * NR;
    const uint row = tg.y;
    const uint rows = P.t * P.kk;
    if (n_base >= P.n || row >= rows) return;

    const uint e = IDX[P.idx_off + row];
    if (e >= P.e) {
        if (lane == 0u) {
            const float qnan = as_type<float>(0x7fc00000u); // lint:allow
            _Pragma("unroll") for (uint r = 0; r < NR; ++r) {
                const uint col = n_base + r;
                if (col < P.n) Y[ulong(row) * P.n + col] = t1_from_f32<T>(qnan);
            }
        }
        return;
    }

    const uint tok = row / P.kk;
    const uint slot = row % P.kk;
    const long x_row = P.x_off + long(tok) * P.x_ts + long(slot) * P.x_js;
    const bool contig = (P.x_cs == 1);
    const uint n_segs = P.k >> 4;
    const ulong e_col_base = ulong(e) * t1_gg_exp_rows(P, P.n);

    float acc_g[NR];
    float acc_u[NR];
    _Pragma("unroll") for (uint r = 0; r < NR; ++r) {
        acc_g[r] = 0.0f;
        acc_u[r] = 0.0f;
    }

    const bool has1 = (n_base + 1u) < P.n;
    const ulong wrow0 = e_col_base + n_base;
    const ulong wrow1 = has1 ? (e_col_base + n_base + 1u) : wrow0;
    const bool aligned4 = contig && ((x_row & 3l) == 0l);
    for (uint seg = lane; seg < n_segs; seg += 32u) {
        const uint k0 = seg << 4;
        const typename F::Meta mg0 = F::seg(G_MT, wrow0, k0, P.k);
        const typename F::Meta mu0 = F::seg(U_MT, wrow0, k0, P.k);
        const typename F::Meta mg1 = F::seg(G_MT, wrow1, k0, P.k);
        const typename F::Meta mu1 = F::seg(U_MT, wrow1, k0, P.k);
        const ulong qbase0 = T1QL<F>::at(wrow0, seg * 16u, P.k);
        const ulong qbase1 = T1QL<F>::at(wrow1, seg * 16u, P.k);
        uint wgs0[W_PER_SEG], wus0[W_PER_SEG], wgs1[W_PER_SEG], wus1[W_PER_SEG];
        t1_moe_load_seg_words<W_PER_SEG>(G_QS, qbase0, wgs0);
        t1_moe_load_seg_words<W_PER_SEG>(U_QS, qbase0, wus0);
        if (has1) {
            t1_moe_load_seg_words<W_PER_SEG>(G_QS, qbase1, wgs1);
            t1_moe_load_seg_words<W_PER_SEG>(U_QS, qbase1, wus1);
        }
        _Pragma("unroll") for (uint j = 0; j < W_PER_SEG; ++j) {
            const uint wg0 = wgs0[j], wu0 = wus0[j];
            const uint wg1 = has1 ? wgs1[j] : 0u, wu1 = has1 ? wus1[j] : 0u;
            const typename F::Meta mwg0 = F::word(mg0, j), mwu0 = F::word(mu0, j);
            const typename F::Meta mwg1 = F::word(mg1, j), mwu1 = F::word(mu1, j);
            _Pragma("unroll") for (uint ex = 0; ex < F::PER; ex += 4u) {
                const float4 xv = t1_moe_qmv_load4(X, x_row, k0 + j * F::PER + ex, P.x_cs, aligned4, contig);
                const float4 dg0 = float4(
                    F::deq(wg0, ex, mwg0), F::deq(wg0, ex + 1u, mwg0),
                    F::deq(wg0, ex + 2u, mwg0), F::deq(wg0, ex + 3u, mwg0));
                const float4 du0 = float4(
                    F::deq(wu0, ex, mwu0), F::deq(wu0, ex + 1u, mwu0),
                    F::deq(wu0, ex + 2u, mwu0), F::deq(wu0, ex + 3u, mwu0));
                acc_g[0] += dot(xv, dg0);
                acc_u[0] += dot(xv, du0);
                if (has1) {
                    const float4 dg1 = float4(
                        F::deq(wg1, ex, mwg1), F::deq(wg1, ex + 1u, mwg1),
                        F::deq(wg1, ex + 2u, mwg1), F::deq(wg1, ex + 3u, mwg1));
                    const float4 du1 = float4(
                        F::deq(wu1, ex, mwu1), F::deq(wu1, ex + 1u, mwu1),
                        F::deq(wu1, ex + 2u, mwu1), F::deq(wu1, ex + 3u, mwu1));
                    acc_g[1] += dot(xv, dg1);
                    acc_u[1] += dot(xv, du1);
                }
            }
        }
    }

    const bool is_oai = (P.aux == 2u);
    const ulong b_base = is_oai ? (ulong(e) * P.n) : 0ul;
    const float oai_alpha = is_oai ? as_type<float>(uint(P.w_ns)) : 0.0f;
    const float oai_limit = is_oai ? as_type<float>(uint(P.w_ks)) : 0.0f;
    _Pragma("unroll") for (uint r = 0; r < NR; ++r) {
        const float g = simd_sum(acc_g[r]);
        const float u = simd_sum(acc_u[r]);
        const uint col = n_base + r;
        if (lane == 0u && col < P.n) {
            float out_v;
            if (is_oai) {
                const float x = min(g + t1_to_f32(G_BIAS[b_base + col]), oai_limit);
                const float y = clamp(u + t1_to_f32(U_BIAS[b_base + col]), -oai_limit, oai_limit);
                const float ax = oai_alpha * x;
                const float glu = (ax < -80.0f) ? 0.0f : (x / (1.0f + fast::exp(-ax)));
                out_v = glu * (y + 1.0f);
            } else {
                float act;
                if (P.aux != 0u) {
                    const float inner = 0.7978845608028654f * (g + 0.044715f * g * g * g);
                    act = 0.5f * g * (1.0f + fast::tanh(clamp(inner, -15.0f, 15.0f)));
                } else {
                    act = (g >= -80.0f) ? (g / (1.0f + fast::exp(-g))) : 0.0f;
                }
                out_v = act * u;
            }
            Y[ulong(row) * P.n + col] = t1_from_f32<T>(out_v);
        }
    }
}

#define RX_T1_MOE_QMV_INST(FTAG, FTYPE, DTAG, DTYPE)                                               \
    template [[host_name("t1_moe_gguf_qmv_" #FTAG "_" #DTAG)]]                                     \
    [[kernel]] void t1_moe_gguf_qmv<DTYPE, FTYPE>(                                                 \
        device const DTYPE*, device const uint*, device const uint*, device const DTYPE*,          \
        device DTYPE*, constant T1MoeGatherParams&, device const uint*, uint3, uint, uint);        \
    template [[host_name("t1_moe_gguf_qmv_act_" #FTAG "_" #DTAG)]]                                 \
    [[kernel]] void t1_moe_gguf_qmv_act<DTYPE, FTYPE>(                                             \
        device const DTYPE*, device const uint*, device const uint*,                               \
        device const uint*, device const uint*, device DTYPE*,                                     \
        constant T1MoeGatherParams&, device const uint*,                                           \
        device const DTYPE*, device const DTYPE*, uint3, uint, uint);

#define RX_T1_MOE_QMV_FMT(FTAG, FTYPE)                                                             \
    RX_T1_MOE_QMV_INST(FTAG, FTYPE, f32, float)                                                    \
    RX_T1_MOE_QMV_INST(FTAG, FTYPE, f16, half)                                                     \
    RX_T1_MOE_QMV_INST(FTAG, FTYPE, bf16, bfloat)

RX_T1_MOE_QMV_FMT(q8_0, T1GgufQ8_0)
RX_T1_MOE_QMV_FMT(q4_k, T1GgufQ4K)
RX_T1_MOE_QMV_FMT(q6_k, T1GgufQ6K)
RX_T1_MOE_QMV_FMT(q4_0, T1GgufQ4_0)
RX_T1_MOE_QMV_FMT(q4_1, T1GgufQ4_1)
RX_T1_MOE_QMV_FMT(q5_0, T1GgufQ5L<false>)
RX_T1_MOE_QMV_FMT(q5_1, T1GgufQ5L<true>)
RX_T1_MOE_QMV_FMT(q2_k, T1GgufQ2K)
RX_T1_MOE_QMV_FMT(q3_k, T1GgufQ3K)
RX_T1_MOE_QMV_FMT(q5_k, T1GgufQ5K)
RX_T1_MOE_QMV_FMT(iq4_nl, T1GgufIQ4NL)
RX_T1_MOE_QMV_FMT(iq4_xs, T1GgufIQ4XS)
RX_T1_MOE_QMV_FMT(iq2_xxs, T1GgufIQ2XXS)
RX_T1_MOE_QMV_FMT(iq2_xs, T1GgufIQ2XS)
RX_T1_MOE_QMV_FMT(iq2_s, T1GgufIQ2S)
RX_T1_MOE_QMV_FMT(iq3_xxs, T1GgufIQ3XXS)
RX_T1_MOE_QMV_FMT(iq3_s, T1GgufIQ3S)
RX_T1_MOE_QMV_FMT(mxfp4, T1GgufMXFP4)
RX_T1_MOE_QMV_FMT(nvfp4, T1GgufNVFP4)
RX_T1_MOE_QMV_FMT(q1_0, T1GgufQ1_0)
RX_T1_MOE_QMV_FMT(q2_0, T1GgufQ2_0)
RX_T1_MOE_QMV_FMT(ptq1_0, T1GgufPTQ1_0)
