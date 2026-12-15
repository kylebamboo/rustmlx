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

    // M in 2..7: dequantize each 16-elem weight sub-segment once and dot across all M rows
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
                for (uint m = 0; m < m_cnt; ++m) {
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

    _Pragma("unroll") for (uint r = 0; r < NR; ++r) {
        const uint col = n_base + r;
        for (uint m = 0; m < m_cnt; ++m) {
            const float sum = simd_sum(acc[r][m]);
            if (lane == 0u && col < p.n) {
                C[(ulong(b) * p.m + m) * p.n + col] = t1_from_f32<T>(sum);
            }
        }
    }
}

#define RX_T1_GGUF_QMV_INST(FTAG, FTYPE, DTAG, DTYPE)                                              \
    template [[host_name("t1_gguf_qmv_" #FTAG "_" #DTAG)]]                                         \
    [[kernel]] void t1_gguf_qmv<DTYPE, FTYPE>(                                                     \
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
