// Tier T1 fused GGUF simdgroup_matrix GEMM (`ExecMode::Fast`).
// Computes `C [batch, M, N] = A [batch, M, K] @ dequant(W [N, K])^T` in one pass with zero
// intermediate global-memory dequantization buffer:
//   - 128 threads (4 simdgroups, 2x2 layout), BN = 64, BK = 32, BM in {32, 64}
//   - Each thread dequantizes one 16-element GGUF sub-segment directly into `Bs[64][40]` (`half`)
//   - `simdgroup_half8x8` x `simdgroup_half8x8` -> `simdgroup_float8x8` accumulators
//   - Hardware transpose on `Bs` via `simdgroup_load(..., true)`.

struct T1GgufParams {
    uint m, n, k, batch;
    long a_bs, a_rs, a_cs, a_off;
};

template <typename T>
static inline void t1_gguf_store_tile(
    simdgroup_float8x8 acc,
    device T* C,
    ulong c_base,
    uint tile_m,
    uint tile_n,
    uint m_total,
    uint n_total,
    threadgroup float* cs,
    uint lane
) {
    simdgroup_store(acc, cs, 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    _Pragma("unroll") for (uint idx = lane; idx < 64u; idx += 32u) {
        const uint lr = idx >> 3;
        const uint lc = idx & 7u;
        const uint gm = tile_m + lr;
        const uint gn = tile_n + lc;
        if (gm < m_total && gn < n_total) {
            C[c_base + ulong(gm) * n_total + gn] = t1_from_f32<T>(cs[idx]);
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
}

template <>
inline void t1_gguf_store_tile<float>(
    simdgroup_float8x8 acc,
    device float* C,
    ulong c_base,
    uint tile_m,
    uint tile_n,
    uint m_total,
    uint n_total,
    threadgroup float* cs,
    uint lane
) {
    if (tile_m + 8u <= m_total && tile_n + 8u <= n_total) {
        simdgroup_store(acc, C + c_base + ulong(tile_m) * n_total + tile_n, n_total);
        return;
    }
    simdgroup_store(acc, cs, 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    _Pragma("unroll") for (uint idx = lane; idx < 64u; idx += 32u) {
        const uint lr = idx >> 3;
        const uint lc = idx & 7u;
        const uint gm = tile_m + lr;
        const uint gn = tile_n + lc;
        if (gm < m_total && gn < n_total) {
            C[c_base + ulong(gm) * n_total + gn] = cs[idx];
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
}

template <typename T, typename F, uint BM>
[[kernel]] void t1_gguf_mm(
    device const T*          A  [[buffer(0)]],
    device const uint*       QS [[buffer(1)]],
    device const uint*       MT [[buffer(2)]],
    device T*                C  [[buffer(3)]],
    constant T1GgufParams&   p  [[buffer(4)]],
    uint3                    tg [[threadgroup_position_in_grid]],
    uint                     tid [[thread_index_in_threadgroup]],
    uint                     sg_id [[simdgroup_index_in_threadgroup]],
    uint                     lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BN = 64;
    constexpr uint BK = 32;
    constexpr uint STRIDE = 40; // +8 half padding for bank-conflict-free 8x8 simdgroup loads
    constexpr uint TM = BM / 16; // 4 for BM=64, 2 for BM=32
    constexpr uint TN = 4;       // 32 cols per SG

    const uint n0 = tg.x * BN;
    const uint m0 = tg.y * BM;
    const uint b = tg.z;
    if (m0 >= p.m || n0 >= p.n || b >= p.batch) return;

    const long a_base = p.a_off + long(b) * p.a_bs;
    const ulong c_base = (ulong(b) * p.m) * p.n;
    const bool a_contig = (p.a_cs == 1);

    // Keep single-buffered 10 KiB SRAM (As + Bs) so M3 Ultra sustains 3 TGs/core occupancy
    threadgroup half As[BM][STRIDE];
    threadgroup half Bs[BN][STRIDE];
    threadgroup float Cs[4][64];

    const uint sg_m = (sg_id >> 1) * (TM * 8);
    const uint sg_n = (sg_id & 1) * (TN * 8);

    simdgroup_float8x8 acc[TM][TN];
    _Pragma("unroll") for (uint i = 0; i < TM; ++i) {
        _Pragma("unroll") for (uint j = 0; j < TN; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const uint a_r0 = tid >> 5;   // 0..3
    const uint a_c  = tid & 31u;  // 0..31 (coalesced across 32 lanes)
    const uint b_n  = tid >> 1;   // 0..63 (one column per pair of threads)
    const uint b_sh = tid & 1u;   // 0 or 1 (16-element sub-segment within BK=32)
    const uint col  = n0 + b_n;
    const ulong qs_row = ulong(col) * (p.k / F::PER);

    typename F::SB sb;
    for (uint k0 = 0; k0 < p.k; k0 += BK) {
        // Stage A tile [BM, 32] into half SRAM
        const uint gk = k0 + a_c;
        const bool k_ok = gk < p.k;
        _Pragma("unroll") for (uint r = a_r0; r < BM; r += 4) {
            const uint gm = m0 + r;
            half v = half(0.0h);
            if (gm < p.m && k_ok) {
                const long idx_a = a_contig
                    ? (a_base + long(gm) * p.a_rs + long(gk))
                    : (a_base + long(gm) * p.a_rs + long(gk) * p.a_cs);
                v = half(t1_to_f32(A[idx_a]));
            }
            As[r][a_c] = v;
        }

        // Dequantize one 16-element GGUF sub-segment per thread directly into Bs[64][40]
        const uint k_seg = k0 + b_sh * 16u;
        if (col < p.n && k_seg < p.k) {
            if ((k0 & 255u) == 0u) {
                sb = F::load_sb(MT, col, k_seg, p.k);
            }
            const typename F::Meta seg_m = F::seg_sb(MT, col, k_seg, p.k, sb);
            const ulong wi = qs_row + k_seg / F::PER;
            _Pragma("unroll") for (uint jj = 0; jj < 16u / F::PER; ++jj) {
                const uint w = QS[wi + jj];
                const typename F::Meta mw = F::word(seg_m, jj);
                const uint dst = b_sh * 16u + jj * F::PER;
                _Pragma("unroll") for (uint e = 0; e < F::PER; ++e) {
                    Bs[b_n][dst + e] = half(F::deq(w, e, mw));
                }
            }
        } else {
            const uint dst = b_sh * 16u;
            _Pragma("unroll") for (uint i = 0; i < 16u; ++i) {
                Bs[b_n][dst + i] = half(0.0h);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4 K-steps of 8 each using hardware 8x8 half->float matrix multiply-accumulate
        _Pragma("unroll") for (uint ks = 0; ks < BK; ks += 8) {
            simdgroup_half8x8 ma[TM];
            simdgroup_half8x8 mb[TN];
            _Pragma("unroll") for (uint i = 0; i < TM; ++i) {
                simdgroup_load(ma[i], &As[sg_m + i * 8][ks], STRIDE);
            }
            _Pragma("unroll") for (uint j = 0; j < TN; ++j) {
                simdgroup_load(mb[j], &Bs[sg_n + j * 8][ks], STRIDE, ulong2(0, 0), true);
            }
            _Pragma("unroll") for (uint i = 0; i < TM; ++i) {
                _Pragma("unroll") for (uint j = 0; j < TN; ++j) {
                    simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Epilogue: direct simdgroup_store on interior f32 tiles (0 barriers), staged on edge/16-bit
    _Pragma("unroll") for (uint i = 0; i < TM; ++i) {
        const uint tile_m = m0 + sg_m + i * 8;
        if (tile_m >= p.m) break;
        _Pragma("unroll") for (uint j = 0; j < TN; ++j) {
            const uint tile_n = n0 + sg_n + j * 8;
            if (tile_n >= p.n) break;
            t1_gguf_store_tile<T>(acc[i][j], C, c_base, tile_m, tile_n, p.m, p.n, &Cs[sg_id][0], lane);
        }
    }
}

#define RX_T1_GGUF_DT(NAME, F, T, DTAG)                                                            \
    template [[host_name("t1_gguf_mm64_" #NAME "_" #DTAG)]]                                        \
    [[kernel]] void t1_gguf_mm<T, F, 64>(                                                          \
        device const T*, device const uint*, device const uint*, device T*,                        \
        constant T1GgufParams&, uint3, uint, uint, uint);                                          \
    template [[host_name("t1_gguf_mm32_" #NAME "_" #DTAG)]]                                        \
    [[kernel]] void t1_gguf_mm<T, F, 32>(                                                          \
        device const T*, device const uint*, device const uint*, device T*,                        \
        constant T1GgufParams&, uint3, uint, uint, uint);

#define RX_T1_GGUF_INST(NAME, F)                                                                   \
    RX_T1_GGUF_DT(NAME, F, float, f32)                                                             \
    RX_T1_GGUF_DT(NAME, F, half, f16)                                                              \
    RX_T1_GGUF_DT(NAME, F, bfloat, bf16)

RX_T1_GGUF_INST(q8_0,   T1GgufQ8_0)
RX_T1_GGUF_INST(q4_k,   T1GgufQ4K)
RX_T1_GGUF_INST(q6_k,   T1GgufQ6K)
RX_T1_GGUF_INST(q4_0,   T1GgufQ4_0)
RX_T1_GGUF_INST(q4_1,   T1GgufQ4_1)
RX_T1_GGUF_INST(q5_0,   T1GgufQ5L<false>)
RX_T1_GGUF_INST(q5_1,   T1GgufQ5L<true>)
RX_T1_GGUF_INST(q2_k,   T1GgufQ2K)
RX_T1_GGUF_INST(q3_k,   T1GgufQ3K)
RX_T1_GGUF_INST(q5_k,   T1GgufQ5K)
RX_T1_GGUF_INST(iq4_nl, T1GgufIQ4NL)
RX_T1_GGUF_INST(iq4_xs, T1GgufIQ4XS)
RX_T1_GGUF_INST(iq2_xxs, T1GgufIQ2XXS)
RX_T1_GGUF_INST(iq2_xs,  T1GgufIQ2XS)
RX_T1_GGUF_INST(iq2_s,   T1GgufIQ2S)
RX_T1_GGUF_INST(iq3_xxs, T1GgufIQ3XXS)
RX_T1_GGUF_INST(iq3_s,   T1GgufIQ3S)
