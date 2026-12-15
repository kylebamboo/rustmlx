// Tier T1 coalesced K-parallel GGUF QMV (`ExecMode::Fast`, `M in 1..7`, `K % 32 == 0`).
// Replaces T2 `gguf_qmatvec` (which strides 32 lanes across 32 different rows with SRAM staging
// and TG barriers for SEG=256 bit-exactness) with 100% coalesced 128-byte K-streaming:
//   - 128 threads (4 SGs), NR = 2 output columns/SG = 8 columns/TG, 0 SRAM, 0 TG barriers
//   - Lane `lane` streams 16-element GGUF sub-segments `seg = lane, lane + 32, ...` -> all 32
//     lanes read one contiguous 256-512B span per weight row
//   - M == 1 reuses `x[16]` across NR=2 rows in registers; M in 2..7 dequantizes each weight
//     sub-segment once into registers and dots against all M activation rows.

template <typename T, typename F>
[[kernel]] void t1_gguf_qmv(
    device const T*          A  [[buffer(0)]],
    device const uint*       QS [[buffer(1)]],
    device const uint*       MT [[buffer(2)]],
    device T*                C  [[buffer(3)]],
    constant T1GgufParams&   p  [[buffer(4)]],
    uint3                    tg [[threadgroup_position_in_grid]],
    uint                     sg_id [[simdgroup_index_in_threadgroup]],
    uint                     lane  [[thread_index_in_simdgroup]]
) {
    constexpr uint NR = 2;
    constexpr uint W_PER_SEG = 16u / F::PER;
    const uint n_base = (tg.x * 4u + sg_id) * NR;
    const uint b = tg.z;
    if (n_base >= p.n || b >= p.batch) return;

    const uint n_segs = p.k / 16u;
    const ulong words_per_row = ulong(p.k / F::PER);

    if (p.m == 1u) {
        const long a_row = p.a_off + long(b) * p.a_bs;
        const bool contig = (p.a_cs == 1);
        float acc[NR];
        _Pragma("unroll") for (uint r = 0; r < NR; ++r) acc[r] = 0.0f;

        for (uint seg = lane; seg < n_segs; seg += 32u) {
            const uint k0 = seg * 16u;
            float xv[16];
            if (contig) {
                device const T* ap = A + a_row + k0;
                _Pragma("unroll") for (uint i = 0; i < 16u; ++i) xv[i] = t1_to_f32(ap[i]);
            } else {
                _Pragma("unroll") for (uint i = 0; i < 16u; ++i) {
                    xv[i] = t1_to_f32(A[a_row + long(k0 + i) * p.a_cs]);
                }
            }
            _Pragma("unroll") for (uint r = 0; r < NR; ++r) {
                const uint col = n_base + r;
                if (col < p.n) {
                    const typename F::Meta ms = F::seg(MT, ulong(col), k0, p.k);
                    const ulong qbase = ulong(col) * words_per_row + ulong(seg) * W_PER_SEG;
                    _Pragma("unroll") for (uint j = 0; j < W_PER_SEG; ++j) {
                        const uint w = QS[qbase + j];
                        const typename F::Meta mw = F::word(ms, j);
                        _Pragma("unroll") for (uint e = 0; e < F::PER; ++e) {
                            acc[r] = fma(xv[j * F::PER + e], F::deq(w, e, mw), acc[r]);
                        }
                    }
                }
            }
        }
        _Pragma("unroll") for (uint r = 0; r < NR; ++r) {
            const float sum = simd_sum(acc[r]);
            const uint col = n_base + r;
            if (lane == 0u && col < p.n) {
                C[ulong(b) * p.n + col] = t1_from_f32<T>(sum);
            }
        }
        return;
    }

    // M in 2..7: dequantize each 16-elem weight sub-segment once and dot across all M rows.
    // Fully unroll the M loop with compile-time indices so `acc` stays in registers (no stack spill).
    if (p.m <= 4u) {
        constexpr uint M4 = 4;
        const uint m_cnt = p.m;
        const long a_b = p.a_off + long(b) * p.a_bs;
        const bool contig = (p.a_cs == 1);
        float acc[NR][M4];
        _Pragma("unroll") for (uint r = 0; r < NR; ++r) {
            _Pragma("unroll") for (uint m = 0; m < M4; ++m) acc[r][m] = 0.0f;
        }
        for (uint seg = lane; seg < n_segs; seg += 32u) {
            const uint k0 = seg * 16u;
            _Pragma("unroll") for (uint r = 0; r < NR; ++r) {
                const uint col = n_base + r;
                if (col < p.n) {
                    const typename F::Meta ms = F::seg(MT, ulong(col), k0, p.k);
                    const ulong qbase = ulong(col) * words_per_row + ulong(seg) * W_PER_SEG;
                    float wv[16];
                    _Pragma("unroll") for (uint j = 0; j < W_PER_SEG; ++j) {
                        const uint w = QS[qbase + j];
                        const typename F::Meta mw = F::word(ms, j);
                        _Pragma("unroll") for (uint e = 0; e < F::PER; ++e) {
                            wv[j * F::PER + e] = F::deq(w, e, mw);
                        }
                    }
                    _Pragma("unroll") for (uint m = 0; m < M4; ++m) {
                        if (m < m_cnt) {
                            const long a_row = a_b + long(m) * p.a_rs;
                            float s = acc[r][m];
                            if (contig) {
                                device const T* ap = A + a_row + k0;
                                _Pragma("unroll") for (uint i = 0; i < 16u; ++i) s = fma(t1_to_f32(ap[i]), wv[i], s);
                            } else {
                                _Pragma("unroll") for (uint i = 0; i < 16u; ++i) {
                                    s = fma(t1_to_f32(A[a_row + long(k0 + i) * p.a_cs]), wv[i], s);
                                }
                            }
                            acc[r][m] = s;
                        }
                    }
                }
            }
        }
        _Pragma("unroll") for (uint r = 0; r < NR; ++r) {
            const uint col = n_base + r;
            _Pragma("unroll") for (uint m = 0; m < M4; ++m) {
                if (m < m_cnt) {
                    const float sum = simd_sum(acc[r][m]);
                    if (lane == 0u && col < p.n) {
                        C[(ulong(b) * p.m + m) * p.n + col] = t1_from_f32<T>(sum);
                    }
                }
            }
        }
        return;
    }

    constexpr uint MAX_M = 7;
    const uint m_cnt = min(p.m, MAX_M);
    const long a_b = p.a_off + long(b) * p.a_bs;
    const bool contig = (p.a_cs == 1);
    float acc[NR][MAX_M];
    _Pragma("unroll") for (uint r = 0; r < NR; ++r) {
        _Pragma("unroll") for (uint m = 0; m < MAX_M; ++m) acc[r][m] = 0.0f;
    }

    for (uint seg = lane; seg < n_segs; seg += 32u) {
        const uint k0 = seg * 16u;
        _Pragma("unroll") for (uint r = 0; r < NR; ++r) {
            const uint col = n_base + r;
            if (col < p.n) {
                const typename F::Meta ms = F::seg(MT, ulong(col), k0, p.k);
                const ulong qbase = ulong(col) * words_per_row + ulong(seg) * W_PER_SEG;
                float wv[16];
                _Pragma("unroll") for (uint j = 0; j < W_PER_SEG; ++j) {
                    const uint w = QS[qbase + j];
                    const typename F::Meta mw = F::word(ms, j);
                    _Pragma("unroll") for (uint e = 0; e < F::PER; ++e) {
                        wv[j * F::PER + e] = F::deq(w, e, mw);
                    }
                }
                _Pragma("unroll") for (uint m = 0; m < MAX_M; ++m) {
                    if (m < m_cnt) {
                        const long a_row = a_b + long(m) * p.a_rs;
                        float s = acc[r][m];
                        if (contig) {
                            device const T* ap = A + a_row + k0;
                            _Pragma("unroll") for (uint i = 0; i < 16u; ++i) s = fma(t1_to_f32(ap[i]), wv[i], s);
                        } else {
                            _Pragma("unroll") for (uint i = 0; i < 16u; ++i) {
                                s = fma(t1_to_f32(A[a_row + long(k0 + i) * p.a_cs]), wv[i], s);
                            }
                        }
                        acc[r][m] = s;
                    }
                }
            }
        }
    }

    _Pragma("unroll") for (uint r = 0; r < NR; ++r) {
        const uint col = n_base + r;
        _Pragma("unroll") for (uint m = 0; m < MAX_M; ++m) {
            if (m < m_cnt) {
                const float sum = simd_sum(acc[r][m]);
                if (lane == 0u && col < p.n) {
                    C[(ulong(b) * p.m + m) * p.n + col] = t1_from_f32<T>(sum);
                }
            }
        }
    }
}

// Fused dense GGUF `[gate; up]` + SwiGLU (p.m == 0) | GeGLU (p.m != 0) for T=1 decode:
// Weight `QS/MT` has `[2 * p.n, p.k]` rows (rows `0..p.n` = gate, rows `p.n..2*p.n` = up).
// Reads `xv[16]` once in registers across both gate and up, eliminating the `[1, 2*N]` write+read
// and the standalone SwiGLU/GeGLU dispatch.
template <typename T, typename F>
[[kernel]] void t1_gguf_qmv_act(
    device const T*          A  [[buffer(0)]],
    device const uint*       QS [[buffer(1)]],
    device const uint*       MT [[buffer(2)]],
    device T*                C  [[buffer(3)]],
    constant T1GgufParams&   p  [[buffer(4)]],
    uint3                    tg [[threadgroup_position_in_grid]],
    uint                     sg_id [[simdgroup_index_in_threadgroup]],
    uint                     lane  [[thread_index_in_simdgroup]]
) {
    constexpr uint NR = 2;
    constexpr uint W_PER_SEG = 16u / F::PER;
    const uint n_base = (tg.x * 4u + sg_id) * NR;
    const uint b = tg.z;
    if (n_base >= p.n || b >= p.batch) return;

    const uint n_segs = p.k / 16u;
    const ulong words_per_row = ulong(p.k / F::PER);
    const long a_row = p.a_off + long(b) * p.a_bs;
    const bool contig = (p.a_cs == 1);

    float acc_g[NR];
    float acc_u[NR];
    _Pragma("unroll") for (uint r = 0; r < NR; ++r) {
        acc_g[r] = 0.0f;
        acc_u[r] = 0.0f;
    }

    for (uint seg = lane; seg < n_segs; seg += 32u) {
        const uint k0 = seg * 16u;
        float xv[16];
        if (contig) {
            device const T* ap = A + a_row + k0;
            _Pragma("unroll") for (uint i = 0; i < 16u; ++i) xv[i] = t1_to_f32(ap[i]);
        } else {
            _Pragma("unroll") for (uint i = 0; i < 16u; ++i) {
                xv[i] = t1_to_f32(A[a_row + long(k0 + i) * p.a_cs]);
            }
        }
        _Pragma("unroll") for (uint r = 0; r < NR; ++r) {
            const uint col = n_base + r;
            if (col < p.n) {
                const ulong g_row = ulong(col);
                const ulong u_row = ulong(col + p.n);
                const typename F::Meta mg = F::seg(MT, g_row, k0, p.k);
                const typename F::Meta mu = F::seg(MT, u_row, k0, p.k);
                const ulong gbase = g_row * words_per_row + ulong(seg) * W_PER_SEG;
                const ulong ubase = u_row * words_per_row + ulong(seg) * W_PER_SEG;
                _Pragma("unroll") for (uint j = 0; j < W_PER_SEG; ++j) {
                    const uint wg = QS[gbase + j];
                    const uint wu = QS[ubase + j];
                    const typename F::Meta mwg = F::word(mg, j);
                    const typename F::Meta mwu = F::word(mu, j);
                    _Pragma("unroll") for (uint e = 0; e < F::PER; ++e) {
                        const float xval = xv[j * F::PER + e];
                        acc_g[r] = fma(xval, F::deq(wg, e, mwg), acc_g[r]);
                        acc_u[r] = fma(xval, F::deq(wu, e, mwu), acc_u[r]);
                    }
                }
            }
        }
    }

    _Pragma("unroll") for (uint r = 0; r < NR; ++r) {
        const float g = simd_sum(acc_g[r]);
        const float u = simd_sum(acc_u[r]);
        const uint col = n_base + r;
        if (lane == 0u && col < p.n) {
            float act;
            if (p.m != 0u) {
                const float inner = 0.7978845608028654f * (g + 0.044715f * g * g * g);
                act = 0.5f * g * (1.0f + fast::tanh(clamp(inner, -15.0f, 15.0f)));
            } else {
                act = (g >= -80.0f) ? (g / (1.0f + fast::exp(-g))) : 0.0f;
            }
            C[ulong(b) * p.n + col] = t1_from_f32<T>(act * u);
        }
    }
}

#define RX_T1_GGUF_QMV_INST(FTAG, FTYPE, DTAG, DTYPE)                                              \
    template [[host_name("t1_gguf_qmv_" #FTAG "_" #DTAG)]]                                         \
    [[kernel]] void t1_gguf_qmv<DTYPE, FTYPE>(                                                     \
        device const DTYPE*, device const uint*, device const uint*, device DTYPE*,                \
        constant T1GgufParams&, uint3, uint, uint);                                                \
    template [[host_name("t1_gguf_qmv_act_" #FTAG "_" #DTAG)]]                                     \
    [[kernel]] void t1_gguf_qmv_act<DTYPE, FTYPE>(                                                 \
        device const DTYPE*, device const uint*, device const uint*, device DTYPE*,                \
        constant T1GgufParams&, uint3, uint, uint);

#define RX_T1_GGUF_QMV_FMT(FTAG, FTYPE)                                                            \
    RX_T1_GGUF_QMV_INST(FTAG, FTYPE, f32, float)                                                   \
    RX_T1_GGUF_QMV_INST(FTAG, FTYPE, f16, half)                                                    \
    RX_T1_GGUF_QMV_INST(FTAG, FTYPE, bf16, bfloat)

RX_T1_GGUF_QMV_FMT(q8_0, T1GgufQ8_0)
RX_T1_GGUF_QMV_FMT(q4_k, T1GgufQ4K)
RX_T1_GGUF_QMV_FMT(q6_k, T1GgufQ6K)
RX_T1_GGUF_QMV_FMT(q4_0, T1GgufQ4_0)
RX_T1_GGUF_QMV_FMT(q4_1, T1GgufQ4_1)
RX_T1_GGUF_QMV_FMT(q5_0, T1GgufQ5L<false>)
RX_T1_GGUF_QMV_FMT(q5_1, T1GgufQ5L<true>)
RX_T1_GGUF_QMV_FMT(q2_k, T1GgufQ2K)
RX_T1_GGUF_QMV_FMT(q3_k, T1GgufQ3K)
RX_T1_GGUF_QMV_FMT(q5_k, T1GgufQ5K)
RX_T1_GGUF_QMV_FMT(iq4_nl, T1GgufIQ4NL)
RX_T1_GGUF_QMV_FMT(iq4_xs, T1GgufIQ4XS)
RX_T1_GGUF_QMV_FMT(iq2_xxs, T1GgufIQ2XXS)
RX_T1_GGUF_QMV_FMT(iq2_xs, T1GgufIQ2XS)
RX_T1_GGUF_QMV_FMT(iq2_s, T1GgufIQ2S)
RX_T1_GGUF_QMV_FMT(iq3_xxs, T1GgufIQ3XXS)
RX_T1_GGUF_QMV_FMT(iq3_s, T1GgufIQ3S)
