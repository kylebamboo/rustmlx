// Tier T1 batched MoE simdgroup_matrix GEMM (`ExecMode::Fast`).
// Consumes the existing deterministic `moe_bucket` tile list (`sc`) with zero extra sorting:
//   - `t1_moe_gguf_mm{32,64}_<fmt>_<dt>`: fused GGUF expert dequant -> half SRAM -> simdgroup_half8x8
//   - `t1_moe_dense_mm{32,64}_<tag>`: dense expert weights -> half SRAM -> simdgroup_half8x8
// Grid: `(ceil(N / 64), max_items, 1)`, `256` threads (8 SGs, `mm64`, `BK=64`) or `128` threads (4 SGs, `mm32`, `BK=32`).

struct T1MoeGatherParams {
    long x_ts, x_js, x_cs, x_off;
    long w_es, w_ns, w_ks, w_off;
    uint t, kk, n, k;
    uint e, idx_off, max_items, aux;
};

// Stored rows between consecutive experts of a GGUF weight: `w_es` (set by the host from the weight's strides) when
// it is a view that skips rows (the gate or up half of a fused gate_up stack), else the expert's own `own_rows`.
static inline uint t1_gg_exp_rows(constant T1MoeGatherParams& P, uint own_rows) {
    return P.w_es != 0 ? uint(P.w_es) : own_rows;
}

static inline bool t1_moe_load_item(
    device const uint* sc,
    constant T1MoeGatherParams& P,
    uint it,
    thread uint& e_out,
    thread device const uint*& rows_out,
    thread uint& len_out
) {
    if (it >= sc[0]) return false;
    device const uint* items = sc + 1;
    e_out = items[3u * it];
    const uint start = items[3u * it + 1u];
    len_out = items[3u * it + 2u];
    rows_out = items + 3u * P.max_items + start;
    return len_out > 0u;
}

template <typename OutT>
static inline void t1_moe_fill_nan(
    device OutT* Y,
    device const uint* rows,
    uint len,
    uint n0,
    uint n_total,
    uint tid,
    uint nt
) {
    const float qnan = as_type<float>(0x7fc00000u);
    for (uint r = 0; r < len; ++r) {
        const ulong base = ulong(rows[r]) * n_total;
        for (uint c = tid; c < 64u; c += nt) {
            if (n0 + c < n_total) Y[base + n0 + c] = t1_from_f32<OutT>(qnan);
        }
    }
}

template <typename T, typename F, uint BM, uint BK, uint NSG>
[[kernel]] void t1_moe_gguf_mm(
    device const T*             A  [[buffer(0)]],
    device const uint*          QS [[buffer(1)]],
    device const uint*          MT [[buffer(2)]],
    device T*                   Y  [[buffer(4)]],
    constant T1MoeGatherParams& P  [[buffer(5)]],
    device const uint*          sc [[buffer(7)]],
    uint3                       tg [[threadgroup_position_in_grid]],
    uint                        tid [[thread_index_in_threadgroup]],
    uint                        sg_id [[simdgroup_index_in_threadgroup]],
    uint                        lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BN = 64u;
    constexpr uint NT = NSG * 32u;
    constexpr uint STRIDE = BK + 8u;
    constexpr uint TM = (BM / (NSG / 2u)) / 8u; // 2 for both (BM=64,NSG=8) and (BM=32,NSG=4)
    constexpr uint TN = 4u;                     // 8 accumulators/SG (zero spills)
    constexpr uint BK4 = BK >> 2;
    constexpr uint BK4_SHIFT = (BK == 64u) ? 4u : 3u;
    constexpr uint BK_SHIFT = (BK == 64u) ? 6u : 5u;
    constexpr uint SEG_SHIFT = (BK == 64u) ? 2u : 1u;

    uint e, len;
    device const uint* rows;
    if (!t1_moe_load_item(sc, P, tg.y, e, rows, len)) return;
    const uint n0 = tg.x * BN;
    if (n0 >= P.n) return;
    if (e >= P.e) {
        t1_moe_fill_nan<T>(Y, rows, len, n0, P.n, tid, NT);
        return;
    }

    const uint b_n  = tid >> SEG_SHIFT;
    const uint b_sh = tid & ((1u << SEG_SHIFT) - 1u);
    const uint col_local = n0 + b_n;
    const ulong col_global = ulong(e) * ulong(t1_gg_exp_rows(P, P.n)) + ulong(col_local);

    // Hybrid len < 4 coalesced K-streaming micro-path (e.g. M=4..8 MTP/SpecDec verify):
    // NSG SGs split the 64 output cols (8 cols/SG for mm64, 16 cols/SG for mm32).
    if (len < 4u) {
        constexpr uint W_PER_SEG = 16u / F::PER;
        constexpr uint COLS_PER_SG = 64u / NSG;
        const uint n_segs = P.k >> 4;
        const ulong e_col_base = ulong(e) * ulong(t1_gg_exp_rows(P, P.n));
        const bool contig = (P.x_cs == 1);
        long a_base[3];
        uint out_row[3];
        _Pragma("unroll") for (uint r = 0; r < 3u; ++r) {
            if (r < len) {
                const uint rid = rows[r];
                out_row[r] = rid;
                a_base[r] = P.x_off + long(rid / P.kk) * P.x_ts + long(rid % P.kk) * P.x_js;
            } else {
                out_row[r] = 0u;
                a_base[r] = 0;
            }
        }
        const uint sg_c0 = n0 + sg_id * COLS_PER_SG;
        for (uint c_off = 0u; c_off < COLS_PER_SG; ++c_off) {
            const uint col_l = sg_c0 + c_off;
            if (col_l >= P.n) break;
            const ulong wrow = e_col_base + ulong(col_l);
            float acc_s[3] = {0.0f, 0.0f, 0.0f};
            for (uint seg = lane; seg < n_segs; seg += 32u) {
                const uint k0 = seg << 4;
                const typename F::Meta ms = F::seg(MT, wrow, k0, P.k);
                const ulong qbase = T1QL<F>::at(wrow, k0, P.k);
                uint ws[W_PER_SEG];
                t1_load_seg_words_shared<W_PER_SEG>(QS, qbase, ws);
                float wv[16];
                _Pragma("unroll") for (uint j = 0; j < W_PER_SEG; ++j) {
                    const uint w = ws[j];
                    const typename F::Meta mw = F::word(ms, j);
                    _Pragma("unroll") for (uint q = 0; q < F::PER; ++q) {
                        wv[j * F::PER + q] = F::deq(w, q, mw);
                    }
                }
                _Pragma("unroll") for (uint r = 0; r < 3u; ++r) {
                    if (r < len) {
                        float s = acc_s[r];
                        if (contig && ((a_base[r] & 3l) == 0l)) {
                            device const vec<T, 4>* vp = reinterpret_cast<device const vec<T, 4>*>(A + a_base[r] + k0);
                            _Pragma("unroll") for (uint q = 0; q < 4u; ++q) {
                                const float4 fv = float4(vp[q]);
                                const float4 w4 = float4(wv[q * 4u + 0u], wv[q * 4u + 1u], wv[q * 4u + 2u], wv[q * 4u + 3u]);
                                s += dot(fv, w4);
                            }
                        } else if (contig) {
                            device const T* ap = A + a_base[r] + k0;
                            _Pragma("unroll") for (uint i = 0; i < 16u; ++i) s = fma(t1_to_f32(ap[i]), wv[i], s);
                        } else {
                            _Pragma("unroll") for (uint i = 0; i < 16u; ++i) {
                                s = fma(t1_to_f32(A[a_base[r] + long(k0 + i) * P.x_cs]), wv[i], s);
                            }
                        }
                        acc_s[r] = s;
                    }
                }
            }
            _Pragma("unroll") for (uint r = 0; r < 3u; ++r) {
                if (r < len) {
                    const float tot = simd_sum(acc_s[r]);
                    if (lane == 0u) Y[ulong(out_row[r]) * P.n + col_l] = t1_from_f32<T>(tot);
                }
            }
        }
        return;
    }

    threadgroup union {
        struct {
            alignas(16) half As[BM][STRIDE];
            alignas(16) half Bs[BN][STRIDE];
        } ab;
        alignas(16) float Cs[BM][BN];
    } smem;
    threadgroup long row_base[BM];

    // Precompute A row base offsets once (avoids rid/kk div/mod inside the K-loop)
    if (tid < len) {
        const uint rid = rows[tid];
        row_base[tid] = P.x_off + long(rid / P.kk) * P.x_ts + long(rid % P.kk) * P.x_js;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup); // row_base ready

    const uint sg_m = (sg_id >> 1) * (TM * 8u);
    const uint sg_n = (sg_id & 1u) * (TN * 8u);
    const bool a_contig = (P.x_cs == 1);

    simdgroup_float8x8 acc[TM][TN];
    _Pragma("unroll") for (uint i = 0; i < TM; ++i) {
        _Pragma("unroll") for (uint j = 0; j < TN; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    typename F::SB sb;
    for (uint k0 = 0; k0 < P.k; k0 += BK) {
        const bool full_k = (k0 + BK <= P.k);
        if (full_k && a_contig) {
            _Pragma("unroll") for (uint vidx = tid; vidx < BM * BK4; vidx += NT) {
                const uint r = vidx >> BK4_SHIFT;
                const uint c4 = (vidx & (BK4 - 1u)) << 2;
                half4 hv = half4(0.0h);
                if (r < len) {
                    const long rb = row_base[r];
                    if ((rb & 3l) == 0l) {
                        const vec<T, 4> av = *(device const vec<T, 4>*)(A + rb + long(k0 + c4));
                        hv = half4(float4(av));
                    } else {
                        device const T* ap = A + rb + long(k0 + c4);
                        hv = half4(half(t1_to_f32(ap[0])), half(t1_to_f32(ap[1])),
                                   half(t1_to_f32(ap[2])), half(t1_to_f32(ap[3])));
                    }
                }
                *(threadgroup half4*)(&smem.ab.As[r][c4]) = hv;
            }
        } else {
            _Pragma("unroll") for (uint idx = tid; idx < BM * BK; idx += NT) {
                const uint r = idx >> BK_SHIFT;
                const uint c = idx & (BK - 1u);
                const uint gk = k0 + c;
                half v = half(0.0h);
                if (r < len && gk < P.k) {
                    v = half(t1_to_f32(A[row_base[r] + long(gk) * P.x_cs]));
                }
                smem.ab.As[r][c] = v;
            }
        }

        const uint k_seg = k0 + (b_sh << 4u);
        if (col_local < P.n && k_seg < P.k) {
            if ((k0 & 255u) == 0u) {
                sb = F::load_sb(MT, col_global, k_seg, P.k);
            }
            const typename F::Meta seg_m = F::seg_sb(MT, col_global, k_seg, P.k, sb);
            const ulong wi = T1QL<F>::at(col_global, k_seg, P.k);
            constexpr uint W_PER_SEG = 16u / F::PER;
            uint ws[W_PER_SEG];
            t1_load_seg_words_shared<W_PER_SEG>(QS, wi, ws);
            _Pragma("unroll") for (uint jj = 0; jj < W_PER_SEG; ++jj) {
                const typename F::Meta mw = F::word(seg_m, jj);
                F::deq_word_half4(ws[jj], mw, &smem.ab.Bs[b_n][(b_sh << 4u) + jj * F::PER]);
            }
        } else {
            const uint dst = b_sh << 4u;
            _Pragma("unroll") for (uint i = 0; i < 16u; i += 4u) {
                *(threadgroup half4*)(&smem.ab.Bs[b_n][dst + i]) = half4(0.0h);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup); // As & Bs ready

        _Pragma("unroll") for (uint ks = 0; ks < BK; ks += 8) {
            simdgroup_half8x8 ma[TM];
            simdgroup_half8x8 mb[TN];
            _Pragma("unroll") for (uint i = 0; i < TM; ++i) {
                simdgroup_load(ma[i], &smem.ab.As[sg_m + i * 8][ks], STRIDE);
            }
            _Pragma("unroll") for (uint j = 0; j < TN; ++j) {
                simdgroup_load(mb[j], &smem.ab.Bs[sg_n + j * 8][ks], STRIDE, ulong2(0, 0), true);
            }
            _Pragma("unroll") for (uint i = 0; i < TM; ++i) {
                _Pragma("unroll") for (uint j = 0; j < TN; ++j) {
                    simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup); // finish reading As & Bs
    }

    // Single-barrier coalesced vec4 epilogue via aliased smem.Cs[BM][BN]
    _Pragma("unroll") for (uint i = 0; i < TM; ++i) {
        _Pragma("unroll") for (uint j = 0; j < TN; ++j) {
            simdgroup_store(acc[i][j], &smem.Cs[sg_m + i * 8][sg_n + j * 8], BN);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup); // Cs visible to all threads
    if ((n0 + BN <= P.n) && ((P.n & 3u) == 0u)) {
        constexpr uint BN4 = BN >> 2; // 16
        _Pragma("unroll") for (uint vidx = tid; vidx < BM * BN4; vidx += NT) {
            const uint r = vidx >> 4;
            const uint c = (vidx & 15u) << 2;
            if (r < len) {
                const float4 fv = *(threadgroup const float4*)(&smem.Cs[r][c]);
                *(device vec<T, 4>*)(Y + ulong(rows[r]) * P.n + n0 + c) = vec<T, 4>(fv);
            }
        }
    } else {
        _Pragma("unroll") for (uint idx = tid; idx < BM * BN; idx += NT) {
            const uint r = idx >> 6;
            const uint c = idx & 63u;
            if (r < len && (n0 + c) < P.n) {
                Y[ulong(rows[r]) * P.n + n0 + c] = t1_from_f32<T>(smem.Cs[r][c]);
            }
        }
    }
}

template <typename InT, typename OutT, uint BM, uint BK, uint NSG>
[[kernel]] void t1_moe_dense_mm(
    device const InT*           A  [[buffer(0)]],
    device const InT*           W  [[buffer(1)]],
    device OutT*                Y  [[buffer(4)]],
    constant T1MoeGatherParams& P  [[buffer(5)]],
    device const uint*          sc [[buffer(7)]],
    uint3                       tg [[threadgroup_position_in_grid]],
    uint                        tid [[thread_index_in_threadgroup]],
    uint                        sg_id [[simdgroup_index_in_threadgroup]],
    uint                        lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BN = 64u;
    constexpr uint NT = NSG * 32u;
    constexpr uint STRIDE = BK + 8u;
    constexpr uint TM = (BM / (NSG / 2u)) / 8u;
    constexpr uint TN = 4u;
    constexpr uint BK4 = BK >> 2;
    constexpr uint BK4_SHIFT = (BK == 64u) ? 4u : 3u;
    constexpr uint BK_SHIFT = (BK == 64u) ? 6u : 5u;

    uint e, len;
    device const uint* rows;
    if (!t1_moe_load_item(sc, P, tg.y, e, rows, len)) return;
    const uint n0 = tg.x * BN;
    if (n0 >= P.n) return;
    if (e >= P.e) {
        t1_moe_fill_nan<OutT>(Y, rows, len, n0, P.n, tid, NT);
        return;
    }

    alignas(16) threadgroup half As[BM][STRIDE];
    alignas(16) threadgroup half Bs[BN][STRIDE];
    threadgroup float Cs[NSG][64];
    threadgroup long row_base[BM];

    if (tid < len) {
        const uint rid = rows[tid];
        row_base[tid] = P.x_off + long(rid / P.kk) * P.x_ts + long(rid % P.kk) * P.x_js;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint sg_m = (sg_id >> 1) * (TM * 8u);
    const uint sg_n = (sg_id & 1u) * (TN * 8u);

    simdgroup_float8x8 acc[TM][TN];
    _Pragma("unroll") for (uint i = 0; i < TM; ++i) {
        _Pragma("unroll") for (uint j = 0; j < TN; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const long w_ebase = P.w_off + long(e) * P.w_es;
    const bool a_contig = (P.x_cs == 1);
    const bool w_contig = (P.w_ks == 1);
    const bool w_vec4 = w_contig && ((w_ebase & 3l) == 0l) && ((P.w_ns & 3l) == 0l);
    const bool full_n = (n0 + BN <= P.n);

    for (uint k0 = 0; k0 < P.k; k0 += BK) {
        const bool full_k = (k0 + BK <= P.k);
        if (full_k && a_contig) {
            _Pragma("unroll") for (uint vidx = tid; vidx < BM * BK4; vidx += NT) {
                const uint r = vidx >> BK4_SHIFT;
                const uint c4 = (vidx & (BK4 - 1u)) << 2;
                half4 hv = half4(0.0h);
                if (r < len) {
                    const long rb = row_base[r];
                    if ((rb & 3l) == 0l) {
                        const vec<InT, 4> av = *(device const vec<InT, 4>*)(A + rb + long(k0 + c4));
                        hv = half4(float4(av));
                    } else {
                        device const InT* ap = A + rb + long(k0 + c4);
                        hv = half4(half(t1_to_f32(ap[0])), half(t1_to_f32(ap[1])),
                                   half(t1_to_f32(ap[2])), half(t1_to_f32(ap[3])));
                    }
                }
                *(threadgroup half4*)(&As[r][c4]) = hv;
            }
        } else {
            _Pragma("unroll") for (uint idx = tid; idx < BM * BK; idx += NT) {
                const uint r = idx >> BK_SHIFT;
                const uint c = idx & (BK - 1u);
                const uint gk = k0 + c;
                half v = half(0.0h);
                if (r < len && gk < P.k) {
                    v = half(t1_to_f32(A[row_base[r] + long(gk) * P.x_cs]));
                }
                As[r][c] = v;
            }
        }

        if (full_k && full_n && w_vec4) {
            _Pragma("unroll") for (uint vidx = tid; vidx < BN * BK4; vidx += NT) {
                const uint bn = vidx >> BK4_SHIFT;
                const uint c4 = (vidx & (BK4 - 1u)) << 2;
                const vec<InT, 4> wv = *(device const vec<InT, 4>*)(W + w_ebase + long(n0 + bn) * P.w_ns + long(k0 + c4));
                *(threadgroup half4*)(&Bs[bn][c4]) = half4(float4(wv));
            }
        } else {
            _Pragma("unroll") for (uint idx = tid; idx < BN * BK; idx += NT) {
                const uint bn = idx >> BK_SHIFT;
                const uint c = idx & (BK - 1u);
                const uint gn = n0 + bn;
                const uint gk = k0 + c;
                half v = half(0.0h);
                if (gn < P.n && gk < P.k) {
                    v = half(t1_to_f32(W[w_ebase + long(gn) * P.w_ns + long(gk) * P.w_ks]));
                }
                Bs[bn][c] = v;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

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

    _Pragma("unroll") for (uint i = 0; i < TM; ++i) {
        const uint tile_r = sg_m + i * 8;
        if (tile_r >= len) break;
        _Pragma("unroll") for (uint j = 0; j < TN; ++j) {
            const uint tile_n = n0 + sg_n + j * 8;
            if (tile_n >= P.n) break;
            simdgroup_store(acc[i][j], &Cs[sg_id][0], 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            _Pragma("unroll") for (uint idx = lane; idx < 64u; idx += 32u) {
                const uint lr = idx >> 3;
                const uint lc = idx & 7u;
                const uint r = tile_r + lr;
                const uint gn = tile_n + lc;
                if (r < len && gn < P.n) {
                    Y[ulong(rows[r]) * P.n + gn] = t1_from_f32<OutT>(Cs[sg_id][idx]);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

#define RX_T1_MOE_GGUF_DT(NAME, F, T, DTAG)                                                        \
    template [[host_name("t1_moe_gguf_mm64_" #NAME "_" #DTAG)]]                                    \
    [[kernel]] void t1_moe_gguf_mm<T, F, 64, 64, 8>(                                               \
        device const T*, device const uint*, device const uint*, device T*,                        \
        constant T1MoeGatherParams&, device const uint*, uint3, uint, uint, uint);                 \
    template [[host_name("t1_moe_gguf_mm32_" #NAME "_" #DTAG)]]                                    \
    [[kernel]] void t1_moe_gguf_mm<T, F, 32, 32, 4>(                                               \
        device const T*, device const uint*, device const uint*, device T*,                        \
        constant T1MoeGatherParams&, device const uint*, uint3, uint, uint, uint);

#define RX_T1_MOE_GGUF_INST(NAME, F)                                                               \
    RX_T1_MOE_GGUF_DT(NAME, F, float, f32)                                                         \
    RX_T1_MOE_GGUF_DT(NAME, F, half, f16)                                                          \
    RX_T1_MOE_GGUF_DT(NAME, F, bfloat, bf16)

RX_T1_MOE_GGUF_INST(q8_0,   T1GgufQ8_0)
RX_T1_MOE_GGUF_INST(q4_k,   T1GgufQ4K)
RX_T1_MOE_GGUF_INST(q6_k,   T1GgufQ6K)
RX_T1_MOE_GGUF_INST(q4_0,   T1GgufQ4_0)
RX_T1_MOE_GGUF_INST(q4_1,   T1GgufQ4_1)
RX_T1_MOE_GGUF_INST(q5_0,   T1GgufQ5L<false>)
RX_T1_MOE_GGUF_INST(q5_1,   T1GgufQ5L<true>)
RX_T1_MOE_GGUF_INST(q2_k,   T1GgufQ2K)
RX_T1_MOE_GGUF_INST(q3_k,   T1GgufQ3K)
RX_T1_MOE_GGUF_INST(q5_k,   T1GgufQ5K)
RX_T1_MOE_GGUF_INST(iq4_nl, T1GgufIQ4NL)
RX_T1_MOE_GGUF_INST(iq4_xs, T1GgufIQ4XS)
RX_T1_MOE_GGUF_INST(iq2_xxs, T1GgufIQ2XXS)
RX_T1_MOE_GGUF_INST(iq2_xs,  T1GgufIQ2XS)
RX_T1_MOE_GGUF_INST(iq2_s,   T1GgufIQ2S)
RX_T1_MOE_GGUF_INST(iq3_xxs, T1GgufIQ3XXS)
RX_T1_MOE_GGUF_INST(iq3_s,   T1GgufIQ3S)
RX_T1_MOE_GGUF_INST(mxfp4, T1GgufMXFP4)
RX_T1_MOE_GGUF_INST(nvfp4, T1GgufNVFP4)
RX_T1_MOE_GGUF_INST(q1_0, T1GgufQ1_0)
RX_T1_MOE_GGUF_INST(q2_0, T1GgufQ2_0)
RX_T1_MOE_GGUF_INST(ptq1_0, T1GgufPTQ1_0)

#define RX_T1_MOE_DENSE_INST(TAG, IN_T, OUT_T)                                                     \
    template [[host_name("t1_moe_dense_mm64_" #TAG)]]                                              \
    [[kernel]] void t1_moe_dense_mm<IN_T, OUT_T, 64, 64, 8>(                                       \
        device const IN_T*, device const IN_T*, device OUT_T*,                                     \
        constant T1MoeGatherParams&, device const uint*, uint3, uint, uint, uint);                 \
    template [[host_name("t1_moe_dense_mm32_" #TAG)]]                                              \
    [[kernel]] void t1_moe_dense_mm<IN_T, OUT_T, 32, 32, 4>(                                       \
        device const IN_T*, device const IN_T*, device OUT_T*,                                     \
        constant T1MoeGatherParams&, device const uint*, uint3, uint, uint, uint);

RX_T1_MOE_DENSE_INST(f32, float, float)
RX_T1_MOE_DENSE_INST(f16, half, half)
RX_T1_MOE_DENSE_INST(bf16, bfloat, bfloat)
RX_T1_MOE_DENSE_INST(f16_f32, half, float)
RX_T1_MOE_DENSE_INST(bf16_f32, bfloat, float)
