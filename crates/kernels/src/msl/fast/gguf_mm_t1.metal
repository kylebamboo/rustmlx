// Tier T1 fused GGUF simdgroup_matrix GEMM (`ExecMode::Fast`).
// Computes `C [batch, M, N] = A [batch, M, K] @ dequant(W [N, K])^T` in one pass with zero
// intermediate global-memory dequantization buffer:
//   - `mm64`: 256 threads (8 simdgroups, 4x2 layout), BM = 64, BN = 64, BK = 64
//   - `mm32`: 128 threads (4 simdgroups, 2x2 layout), BM = 32, BN = 64, BK = 32
//   - `mm16`: 128 threads (4 simdgroups, 2x2 layout), BM = 16, BN = 32, BK = 64
//   - Each thread dequantizes one 16-element GGUF sub-segment directly into `Bs[BN][BK+8]` (`half`)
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

template <typename T, typename F, uint BM, uint BN, uint BK, uint NSG>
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
    constexpr uint NT = NSG * 32u;
    constexpr uint STRIDE = BK + 8u; // +8 half padding for bank-conflict-free 8x8 simdgroup loads
    constexpr uint SG_N = (BN >= 16u) ? 2u : 1u;
    constexpr uint SG_M = NSG / SG_N;
    constexpr uint TM = (BM / SG_M) / 8u; // 2 for mm64/mm32, 1 for mm16
    constexpr uint TN = (BN / SG_N) / 8u; // 4 for BN=64, 2 for BN=32
    constexpr uint BK4 = BK >> 2;
    constexpr uint BK4_SHIFT = (BK == 128u) ? 5u : ((BK == 64u) ? 4u : 3u);
    constexpr uint BK_SHIFT  = (BK == 128u) ? 7u : ((BK == 64u) ? 6u : 5u);
    constexpr uint SEG_SHIFT = (BK == 128u) ? 3u : ((BK == 64u) ? 2u : 1u);

    const uint n0 = tg.x * BN;
    const uint m0 = tg.y * BM;
    const uint b = tg.z;
    if (m0 >= p.m || n0 >= p.n || b >= p.batch) return;

    const long a_base = p.a_off + long(b) * p.a_bs;
    const ulong c_base = (ulong(b) * p.m) * p.n;
    const bool a_contig = (p.a_cs == 1);
    const bool full_m = (m0 + BM <= p.m);
    const bool a_vec4 = a_contig && ((a_base & 3l) == 0l) && ((p.a_rs & 3l) == 0l);

    threadgroup union {
        struct {
            alignas(16) half As[BM][STRIDE];
            alignas(16) half Bs[BN][STRIDE];
        } ab;
        alignas(16) float Cs[BM][BN];
    } smem;

    const uint sg_m = ((SG_N == 2u) ? (sg_id >> 1) : sg_id) * (TM * 8u);
    const uint sg_n = ((SG_N == 2u) ? (sg_id & 1u) : 0u) * (TN * 8u);

    simdgroup_float8x8 acc[TM][TN];
    _Pragma("unroll") for (uint i = 0; i < TM; ++i) {
        _Pragma("unroll") for (uint j = 0; j < TN; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const uint b_n  = tid >> SEG_SHIFT;                  // 0..BN-1 (one column per BK/16 threads)
    const uint b_sh = tid & ((1u << SEG_SHIFT) - 1u);    // 0..BK/16-1 (8 for BK=128, 4 for 64, 2 for 32)
    const uint col  = n0 + b_n;
    const ulong qs_row = ulong(col) * (p.k / F::PER);

    typename F::SB sb;
    for (uint k0 = 0; k0 < p.k; k0 += BK) {
        const bool full_k = (k0 + BK <= p.k);
        // Stage A tile [BM, BK] into half SRAM (branchless vec4 on interior tiles; per-row vec4 on tail tiles)
        if (full_m && full_k && a_vec4) {
            _Pragma("unroll") for (uint vidx = tid; vidx < BM * BK4; vidx += NT) {
                const uint r = vidx >> BK4_SHIFT;
                const uint c4 = (vidx & (BK4 - 1u)) << 2;
                const vec<T, 4> av = *(device const vec<T, 4>*)(A + a_base + long(m0 + r) * p.a_rs + long(k0 + c4));
                *(threadgroup half4*)(&smem.ab.As[r][c4]) = half4(float4(av));
            }
        } else if (full_k && a_vec4) {
            _Pragma("unroll") for (uint vidx = tid; vidx < BM * BK4; vidx += NT) {
                const uint r = vidx >> BK4_SHIFT;
                const uint c4 = (vidx & (BK4 - 1u)) << 2;
                const uint gm = m0 + r;
                half4 hv = half4(0.0h);
                if (gm < p.m) {
                    const vec<T, 4> av = *(device const vec<T, 4>*)(A + a_base + long(gm) * p.a_rs + long(k0 + c4));
                    hv = half4(float4(av));
                }
                *(threadgroup half4*)(&smem.ab.As[r][c4]) = hv;
            }
        } else {
            _Pragma("unroll") for (uint idx = tid; idx < BM * BK; idx += NT) {
                const uint r = idx >> BK_SHIFT;
                const uint c = idx & (BK - 1u);
                const uint gm = m0 + r;
                const uint gk = k0 + c;
                half v = half(0.0h);
                if (gm < p.m && gk < p.k) {
                    const long idx_a = a_contig
                        ? (a_base + long(gm) * p.a_rs + long(gk))
                        : (a_base + long(gm) * p.a_rs + long(gk) * p.a_cs);
                    v = half(t1_to_f32(A[idx_a]));
                }
                smem.ab.As[r][c] = v;
            }
        }

        // Dequantize one 16-element GGUF sub-segment per thread directly into Bs[BN][STRIDE]
        const uint k_seg = k0 + (b_sh << 4u);
        if (col < p.n && k_seg < p.k) {
            if ((k0 & 255u) == 0u) {
                sb = F::load_sb(MT, col, k_seg, p.k);
            }
            const typename F::Meta seg_m = F::seg_sb(MT, col, k_seg, p.k, sb);
            const ulong wi = qs_row + k_seg / F::PER;
            _Pragma("unroll") for (uint jj = 0; jj < 16u / F::PER; ++jj) {
                const uint w = QS[wi + jj];
                const typename F::Meta mw = F::word(seg_m, jj);
                const uint dst = (b_sh << 4u) + jj * F::PER;
                _Pragma("unroll") for (uint e = 0; e < F::PER; e += 4u) {
                    *(threadgroup half4*)(&smem.ab.Bs[b_n][dst + e]) = half4(
                        half(F::deq(w, e,      mw)),
                        half(F::deq(w, e + 1u, mw)),
                        half(F::deq(w, e + 2u, mw)),
                        half(F::deq(w, e + 3u, mw))
                    );
                }
            }
        } else {
            const uint dst = b_sh << 4u;
            _Pragma("unroll") for (uint i = 0; i < 16u; i += 4u) {
                *(threadgroup half4*)(&smem.ab.Bs[b_n][dst + i]) = half4(0.0h);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup); // As & Bs ready

        // BK / 8 K-steps of 8 each using hardware 8x8 half->float matrix multiply-accumulate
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
    if (full_m && (n0 + BN <= p.n) && ((c_base & 3ul) == 0ul) && ((p.n & 3u) == 0u)) {
        constexpr uint BN4 = BN >> 2;
        constexpr uint BN4_SHIFT = (BN == 64u) ? 4u : 3u;
        _Pragma("unroll") for (uint vidx = tid; vidx < BM * BN4; vidx += NT) {
            const uint r = vidx >> BN4_SHIFT;
            const uint c = (vidx & (BN4 - 1u)) << 2;
            const float4 fv = *(threadgroup const float4*)(&smem.Cs[r][c]);
            *(device vec<T, 4>*)(C + c_base + ulong(m0 + r) * p.n + n0 + c) = vec<T, 4>(fv);
        }
    } else {
        constexpr uint BN_SHIFT = (BN == 64u) ? 6u : 5u;
        _Pragma("unroll") for (uint idx = tid; idx < BM * BN; idx += NT) {
            const uint r = idx >> BN_SHIFT;
            const uint c = idx & (BN - 1u);
            const uint gm = m0 + r;
            const uint gn = n0 + c;
            if (gm < p.m && gn < p.n) {
                C[c_base + ulong(gm) * p.n + gn] = t1_from_f32<T>(smem.Cs[r][c]);
            }
        }
    }
}

// Fused `[M, K] @ [2*N, K]^T` + SwiGLU (`p.batch == 0`) / GeGLU (`p.batch != 0`) using
// `BM=16, BN=16, BK=64, NSG=4` `simdgroup_matrix` tiles. Threads 0..63 dequantize `W_gate` into
// `Bs[0..15]` and threads 64..127 dequantize `W_up` into `Bs[16..31]` in parallel (2 barriers/K-tile,
// 2x threadgroup occupancy on N=512 shared experts, and `As` loaded once per K-step).
template <typename T, typename F>
[[kernel]] void t1_gguf_mm16_act(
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
    constexpr uint BM = 16u;
    constexpr uint BN = 16u;
    constexpr uint BK = 64u;
    constexpr uint NSG = 4u;
    constexpr uint NT = NSG * 32u;
    constexpr uint STRIDE = BK + 8u;
    constexpr uint BK4 = BK >> 2;

    const uint n0 = tg.x * BN;
    const uint m0 = tg.y * BM;
    if (m0 >= p.m || n0 >= p.n) return;

    const bool is_geglu = (p.batch != 0u);
    const long a_base = p.a_off;
    const bool full_m = (m0 + BM <= p.m);
    const bool a_vec4 = ((a_base & 3l) == 0l) && ((p.a_rs & 3l) == 0l);

    alignas(16) threadgroup half As[BM][STRIDE];
    alignas(16) threadgroup half Bs[2u * BN][STRIDE];
    threadgroup float Cs_g[NSG][64];
    threadgroup float Cs_u[NSG][64];

    const uint sg_m = (sg_id >> 1) * 8u;
    const uint sg_n = (sg_id & 1u) * 8u;

    simdgroup_float8x8 acc_g = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc_u = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint b_row = tid >> 2;      // 0..15 = gate, 16..31 = up
    const uint b_sh  = tid & 3u;
    const bool is_up = (b_row >= BN);
    const uint col_local = n0 + (b_row & (BN - 1u));
    const bool valid_col = (col_local < p.n);
    const uint col_w = is_up ? (p.n + col_local) : col_local;
    const ulong qs_row = ulong(col_w) * (p.k / F::PER);

    typename F::SB sb;
    for (uint k0 = 0; k0 < p.k; k0 += BK) {
        const bool full_k = (k0 + BK <= p.k);
        if (full_m && full_k && a_vec4) {
            _Pragma("unroll") for (uint vidx = tid; vidx < BM * BK4; vidx += NT) {
                const uint r = vidx >> 4;
                const uint c4 = (vidx & (BK4 - 1u)) << 2;
                const vec<T, 4> av = *(device const vec<T, 4>*)(A + a_base + long(m0 + r) * p.a_rs + long(k0 + c4));
                *(threadgroup half4*)(&As[r][c4]) = half4(float4(av));
            }
        } else {
            _Pragma("unroll") for (uint idx = tid; idx < BM * BK; idx += NT) {
                const uint r = idx >> 6;
                const uint c = idx & (BK - 1u);
                const uint gm = m0 + r;
                const uint gk = k0 + c;
                half v = half(0.0h);
                if (gm < p.m && gk < p.k) {
                    v = half(t1_to_f32(A[a_base + long(gm) * p.a_rs + long(gk)]));
                }
                As[r][c] = v;
            }
        }

        // Parallel dequant: Bs[0..15] = W_gate, Bs[16..31] = W_up
        const uint k_seg = k0 + (b_sh << 4u);
        if (valid_col && k_seg < p.k) {
            if ((k0 & 255u) == 0u) {
                sb = F::load_sb(MT, col_w, k_seg, p.k);
            }
            const typename F::Meta seg_m = F::seg_sb(MT, col_w, k_seg, p.k, sb);
            const ulong wi = qs_row + k_seg / F::PER;
            constexpr uint W_PER_SEG = 16u / F::PER;
            uint ws[W_PER_SEG];
            t1_load_seg_words_shared<W_PER_SEG>(QS, wi, ws);
            _Pragma("unroll") for (uint jj = 0; jj < W_PER_SEG; ++jj) {
                const typename F::Meta mw = F::word(seg_m, jj);
                const uint dst = (b_sh << 4u) + jj * F::PER;
                F::deq_word_half4(ws[jj], mw, &Bs[b_row][dst]);
            }
        } else {
            const uint dst = b_sh << 4u;
            _Pragma("unroll") for (uint i = 0; i < 16u; i += 4u) {
                *(threadgroup half4*)(&Bs[b_row][dst + i]) = half4(0.0h);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        _Pragma("unroll") for (uint ks = 0; ks < BK; ks += 8) {
            simdgroup_half8x8 ma, mb_g, mb_u;
            simdgroup_load(ma, &As[sg_m][ks], STRIDE);
            simdgroup_load(mb_g, &Bs[sg_n][ks], STRIDE, ulong2(0, 0), true);
            simdgroup_load(mb_u, &Bs[BN + sg_n][ks], STRIDE, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc_g, ma, mb_g, acc_g);
            simdgroup_multiply_accumulate(acc_u, ma, mb_u, acc_u);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint tile_m = m0 + sg_m;
    const uint tile_n = n0 + sg_n;
    if (tile_m < p.m && tile_n < p.n) {
        simdgroup_store(acc_g, &Cs_g[sg_id][0], 8);
        simdgroup_store(acc_u, &Cs_u[sg_id][0], 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        _Pragma("unroll") for (uint idx = lane; idx < 64u; idx += 32u) {
            const uint lr = idx >> 3;
            const uint lc = idx & 7u;
            const uint gm = tile_m + lr;
            const uint gn = tile_n + lc;
            if (gm < p.m && gn < p.n) {
                const float g = Cs_g[sg_id][idx];
                const float u = Cs_u[sg_id][idx];
                float act;
                if (is_geglu) {
                    const float inner = 0.7978845608028654f * (g + 0.044715f * g * g * g);
                    act = 0.5f * g * (1.0f + fast::tanh(clamp(inner, -15.0f, 15.0f)));
                } else {
                    act = (g >= -80.0f) ? (g / (1.0f + fast::exp(-g))) : 0.0f;
                }
                C[ulong(gm) * p.n + gn] = t1_from_f32<T>(act * u);
            }
        }
    }
}

// Split-K `mm16` (`BM=16, BN=32, BK=64, NSG=4`) for narrow-N / large-K projections (e.g., Qwen4
// HcMixer `[16, 8192] @ [260, 8192]^T` and `out_proj [16, 4096] @ [2048, 4096]^T`). Splits `K` on
// 256-element GGUF super-block boundaries into `1 << split_shift` partial `float` outputs reduced
// by `t1_gguf_sk_reduce_<dt>`.
template <typename T, typename F>
[[kernel]] void t1_gguf_mm16_sk(
    device const T*          A  [[buffer(0)]],
    device const uint*       QS [[buffer(1)]],
    device const uint*       MT [[buffer(2)]],
    device float*            P  [[buffer(3)]],
    constant T1GgufParams&   p  [[buffer(4)]],
    constant uint&           split_shift [[buffer(5)]],
    uint3                    tg [[threadgroup_position_in_grid]],
    uint                     tid [[thread_index_in_threadgroup]],
    uint                     sg_id [[simdgroup_index_in_threadgroup]],
    uint                     lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 16u;
    constexpr uint BN = 32u;
    constexpr uint BK = 64u;
    constexpr uint NSG = 4u;
    constexpr uint NT = NSG * 32u;
    constexpr uint STRIDE = BK + 8u;
    constexpr uint TN = 2u;
    constexpr uint BK4 = BK >> 2;

    const uint splits = 1u << split_shift;
    const uint b = tg.z >> split_shift;
    const uint s = tg.z & (splits - 1u);
    const uint n0 = tg.x * BN;
    const uint m0 = tg.y * BM;
    if (m0 >= p.m || n0 >= p.n || b >= p.batch) return;

    const uint n_sb = p.k >> 8;
    const uint sb_per_split = (n_sb + splits - 1u) >> split_shift;
    const uint sb_start = s * sb_per_split;
    const uint sb_end = min(sb_start + sb_per_split, n_sb);
    const uint k_start = sb_start << 8u;
    const uint k_end = sb_end << 8u;

    const long a_base = p.a_off + long(b) * p.a_bs;
    const ulong p_base = (ulong(s) * p.batch + b) * p.m * p.n;
    const bool a_contig = (p.a_cs == 1);
    const bool full_m = (m0 + BM <= p.m);
    const bool a_vec4 = a_contig && ((a_base & 3l) == 0l) && ((p.a_rs & 3l) == 0l);

    alignas(16) threadgroup half As[BM][STRIDE];
    alignas(16) threadgroup half Bs[BN][STRIDE];
    threadgroup float Cs[NSG][64];

    const uint sg_m = (sg_id >> 1) * 8u;
    const uint sg_n = (sg_id & 1u) * (TN * 8u);

    simdgroup_float8x8 acc[TN];
    _Pragma("unroll") for (uint j = 0; j < TN; ++j) {
        acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const uint b_n  = tid >> 2;
    const uint b_sh = tid & 3u;
    const uint col  = n0 + b_n;
    const ulong qs_row = ulong(col) * (p.k / F::PER);

    typename F::SB sb;
    for (uint k0 = k_start; k0 < k_end; k0 += BK) {
        if (a_vec4) {
            _Pragma("unroll") for (uint vidx = tid; vidx < BM * BK4; vidx += NT) {
                const uint r = vidx >> 4;
                const uint c4 = (vidx & (BK4 - 1u)) << 2;
                const uint gm = m0 + r;
                half4 hv = half4(0.0h);
                if (full_m || gm < p.m) {
                    const vec<T, 4> av = *(device const vec<T, 4>*)(A + a_base + long(gm) * p.a_rs + long(k0 + c4));
                    hv = half4(float4(av));
                }
                *(threadgroup half4*)(&As[r][c4]) = hv;
            }
        } else {
            _Pragma("unroll") for (uint idx = tid; idx < BM * BK; idx += NT) {
                const uint r = idx >> 6;
                const uint c = idx & (BK - 1u);
                const uint gm = m0 + r;
                const uint gk = k0 + c;
                half v = half(0.0h);
                if (gm < p.m) {
                    const long idx_a = a_contig
                        ? (a_base + long(gm) * p.a_rs + long(gk))
                        : (a_base + long(gm) * p.a_rs + long(gk) * p.a_cs);
                    v = half(t1_to_f32(A[idx_a]));
                }
                As[r][c] = v;
            }
        }

        const uint k_seg = k0 + (b_sh << 4u);
        if (col < p.n) {
            if ((k0 & 255u) == 0u) {
                sb = F::load_sb(MT, col, k_seg, p.k);
            }
            const typename F::Meta seg_m = F::seg_sb(MT, col, k_seg, p.k, sb);
            const ulong wi = qs_row + k_seg / F::PER;
            constexpr uint W_PER_SEG = 16u / F::PER;
            uint ws[W_PER_SEG];
            t1_load_seg_words_shared<W_PER_SEG>(QS, wi, ws);
            _Pragma("unroll") for (uint jj = 0; jj < W_PER_SEG; ++jj) {
                const typename F::Meta mw = F::word(seg_m, jj);
                const uint dst = (b_sh << 4u) + jj * F::PER;
                F::deq_word_half4(ws[jj], mw, &Bs[b_n][dst]);
            }
        } else {
            const uint dst = b_sh << 4u;
            _Pragma("unroll") for (uint i = 0; i < 16u; i += 4u) {
                *(threadgroup half4*)(&Bs[b_n][dst + i]) = half4(0.0h);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        _Pragma("unroll") for (uint ks = 0; ks < BK; ks += 8) {
            simdgroup_half8x8 ma;
            simdgroup_load(ma, &As[sg_m][ks], STRIDE);
            _Pragma("unroll") for (uint j = 0; j < TN; ++j) {
                simdgroup_half8x8 mb;
                simdgroup_load(mb, &Bs[sg_n + j * 8][ks], STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc[j], ma, mb, acc[j]);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint tile_m = m0 + sg_m;
    if (tile_m >= p.m) return;
    _Pragma("unroll") for (uint j = 0; j < TN; ++j) {
        const uint tile_n = n0 + sg_n + j * 8;
        if (tile_n >= p.n) break;
        t1_gguf_store_tile<float>(acc[j], P, p_base, tile_m, tile_n, p.m, p.n, &Cs[sg_id][0], lane);
    }
}

template <typename T>
[[kernel]] void t1_gguf_sk_reduce(
    device const float* P      [[buffer(0)]],
    device T*           C      [[buffer(1)]],
    constant uint&      total  [[buffer(2)]],
    constant uint&      splits [[buffer(3)]],
    uint                gid    [[thread_position_in_grid]]
) {
    if (gid >= total) return;
    float acc = 0.0f;
    for (uint s = 0u; s < splits; ++s) {
        acc += P[ulong(s) * total + gid];
    }
    C[gid] = t1_from_f32<T>(acc);
}

template [[host_name("t1_gguf_sk_reduce_f32")]]
[[kernel]] void t1_gguf_sk_reduce<float>(device const float*, device float*, constant uint&, constant uint&, uint);
template [[host_name("t1_gguf_sk_reduce_f16")]]
[[kernel]] void t1_gguf_sk_reduce<half>(device const float*, device half*, constant uint&, constant uint&, uint);
template [[host_name("t1_gguf_sk_reduce_bf16")]]
[[kernel]] void t1_gguf_sk_reduce<bfloat>(device const float*, device bfloat*, constant uint&, constant uint&, uint);

#define RX_T1_GGUF_DT(NAME, F, T, DTAG)                                                            \
    template [[host_name("t1_gguf_mm64_" #NAME "_" #DTAG)]]                                        \
    [[kernel]] void t1_gguf_mm<T, F, 64, 64, 64, 8>(                                               \
        device const T*, device const uint*, device const uint*, device T*,                        \
        constant T1GgufParams&, uint3, uint, uint, uint);                                          \
    template [[host_name("t1_gguf_mm32_" #NAME "_" #DTAG)]]                                        \
    [[kernel]] void t1_gguf_mm<T, F, 32, 64, 32, 4>(                                               \
        device const T*, device const uint*, device const uint*, device T*,                        \
        constant T1GgufParams&, uint3, uint, uint, uint);                                          \
    template [[host_name("t1_gguf_mm16_" #NAME "_" #DTAG)]]                                        \
    [[kernel]] void t1_gguf_mm<T, F, 16, 32, 64, 4>(                                               \
        device const T*, device const uint*, device const uint*, device T*,                        \
        constant T1GgufParams&, uint3, uint, uint, uint);                                          \
    template [[host_name("t1_gguf_mm16_sk_" #NAME "_" #DTAG)]]                                     \
    [[kernel]] void t1_gguf_mm16_sk<T, F>(                                                         \
        device const T*, device const uint*, device const uint*, device float*,                    \
        constant T1GgufParams&, constant uint&, uint3, uint, uint, uint);                          \
    template [[host_name("t1_gguf_mm16_act_" #NAME "_" #DTAG)]]                                    \
    [[kernel]] void t1_gguf_mm16_act<T, F>(                                                        \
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
