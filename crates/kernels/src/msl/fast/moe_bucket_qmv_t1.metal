// Tier T1 bucketed coalesced K-parallel MoE GGUF QMV (`ExecMode::Fast`, sparse batches
// `FAST_GATHER_BUCKET_MIN_ROWS <= rows <= E * 4`, e.g. Qwen4-35B `B = 4` MTP `M_tot = 16`):
//   - `t1_moe_gguf_bucket_qmv_<fmt>_<dt>`: single bucketed expert matvec (`down_proj`)
//   - `t1_moe_gguf_bucket_qmv_act_<fmt>_<dt>`: fused `gate + up + SwiGLU (aux==0) | GeGLU (aux==1)`
// Consumes `moe_bucket` (`sc` in buffer(7)), streaming each active expert's quantized weights ONCE
// across up to 4 tokens per chunk in the bucket (`BN = 8`, 4 SGs, `NR = 2`, 0 SRAM, 0 barriers).
// Grid: `(ceil(N / 8), max_items, 1)`, 128 threads.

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

    for (uint m_off = 0u; m_off < len; m_off += 4u) {
        const uint chunk = min(4u, len - m_off);
        uint row_ids[4];
        long x_rows[4];
        bool aligned4[4];
        for (uint m = 0; m < chunk; ++m) {
            const uint row = rows[m_off + m];
            row_ids[m] = row;
            const uint tok = row / P.kk;
            const uint slot = row % P.kk;
            const long xr = P.x_off + long(tok) * P.x_ts + long(slot) * P.x_js;
            x_rows[m] = xr;
            aligned4[m] = contig && ((xr & 3l) == 0l);
        }

        float acc[4][NR];
        _Pragma("unroll") for (uint m = 0; m < 4u; ++m) {
            _Pragma("unroll") for (uint r = 0; r < NR; ++r) acc[m][r] = 0.0f;
        }

        for (uint seg = lane; seg < n_segs; seg += 32u) {
            const uint k0 = seg << 4;
            float xv[4][16];
            for (uint m = 0; m < chunk; ++m) {
                t1_moe_load_x16(X, x_rows[m], contig, aligned4[m], P.x_cs, k0, xv[m]);
            }
            _Pragma("unroll") for (uint r = 0; r < NR; ++r) {
                const uint col = n_base + r;
                if (col < P.n) {
                    const ulong wrow = e_col_base + col;
                    const typename F::Meta ms = F::seg(MT, wrow, k0, P.k);
                    const ulong qbase = wrow * words_per_row + ulong(seg) * W_PER_SEG;
                    _Pragma("unroll") for (uint j = 0; j < W_PER_SEG; ++j) {
                        const uint w = QS[qbase + j];
                        const typename F::Meta mw = F::word(ms, j);
                        _Pragma("unroll") for (uint ex = 0; ex < F::PER; ++ex) {
                            const float wv = F::deq(w, ex, mw);
                            const uint xi = j * F::PER + ex;
                            for (uint m = 0; m < chunk; ++m) {
                                acc[m][r] = fma(xv[m][xi], wv, acc[m][r]);
                            }
                        }
                    }
                }
            }
        }

        for (uint m = 0; m < chunk; ++m) {
            const ulong y_base = ulong(row_ids[m]) * P.n;
            _Pragma("unroll") for (uint r = 0; r < NR; ++r) {
                const float sum = simd_sum(acc[m][r]);
                const uint col = n_base + r;
                if (lane == 0u && col < P.n) {
                    Y[y_base + col] = t1_from_f32<T>(sum);
                }
            }
        }
    }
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

    for (uint m_off = 0u; m_off < len; m_off += 4u) {
        const uint chunk = min(4u, len - m_off);
        uint row_ids[4];
        long x_rows[4];
        bool aligned4[4];
        for (uint m = 0; m < chunk; ++m) {
            const uint row = rows[m_off + m];
            row_ids[m] = row;
            const uint tok = row / P.kk;
            const uint slot = row % P.kk;
            const long xr = P.x_off + long(tok) * P.x_ts + long(slot) * P.x_js;
            x_rows[m] = xr;
            aligned4[m] = contig && ((xr & 3l) == 0l);
        }

        float acc_g[4][NR];
        float acc_u[4][NR];
        _Pragma("unroll") for (uint m = 0; m < 4u; ++m) {
            _Pragma("unroll") for (uint r = 0; r < NR; ++r) {
                acc_g[m][r] = 0.0f;
                acc_u[m][r] = 0.0f;
            }
        }

        for (uint seg = lane; seg < n_segs; seg += 32u) {
            const uint k0 = seg << 4;
            float xv[4][16];
            for (uint m = 0; m < chunk; ++m) {
                t1_moe_load_x16(X, x_rows[m], contig, aligned4[m], P.x_cs, k0, xv[m]);
            }
            _Pragma("unroll") for (uint r = 0; r < NR; ++r) {
                const uint col = n_base + r;
                if (col < P.n) {
                    const ulong wrow = e_col_base + col;
                    const ulong qbase = wrow * words_per_row + ulong(seg) * W_PER_SEG;
                    const typename F::Meta mg = F::seg(G_MT, wrow, k0, P.k);
                    const typename F::Meta mu = F::seg(U_MT, wrow, k0, P.k);
                    _Pragma("unroll") for (uint j = 0; j < W_PER_SEG; ++j) {
                        const uint wg = G_QS[qbase + j];
                        const uint wu = U_QS[qbase + j];
                        const typename F::Meta mwg = F::word(mg, j);
                        const typename F::Meta mwu = F::word(mu, j);
                        _Pragma("unroll") for (uint ex = 0; ex < F::PER; ++ex) {
                            const float vg = F::deq(wg, ex, mwg);
                            const float vu = F::deq(wu, ex, mwu);
                            const uint xi = j * F::PER + ex;
                            for (uint m = 0; m < chunk; ++m) {
                                const float xval = xv[m][xi];
                                acc_g[m][r] = fma(xval, vg, acc_g[m][r]);
                                acc_u[m][r] = fma(xval, vu, acc_u[m][r]);
                            }
                        }
                    }
                }
            }
        }

        for (uint m = 0; m < chunk; ++m) {
            const ulong y_base = ulong(row_ids[m]) * P.n;
            _Pragma("unroll") for (uint r = 0; r < NR; ++r) {
                const float g = simd_sum(acc_g[m][r]);
                const float u = simd_sum(acc_u[m][r]);
                const uint col = n_base + r;
                if (lane == 0u && col < P.n) {
                    float act;
                    if (P.aux != 0u) {
                        const float inner = 0.7978845608028654f * (g + 0.044715f * g * g * g);
                        act = 0.5f * g * (1.0f + fast::tanh(clamp(inner, -15.0f, 15.0f)));
                    } else {
                        act = (g >= -80.0f) ? (g / (1.0f + fast::exp(-g))) : 0.0f;
                    }
                    Y[y_base + col] = t1_from_f32<T>(act * u);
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
