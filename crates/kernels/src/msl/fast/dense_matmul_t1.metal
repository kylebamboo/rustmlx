// Tier T1 dense GEMM using Apple Silicon 8x8 hardware `simdgroup_matrix` units.
// Supports arbitrary (batch, M, N, K) shapes, strided/transposed A & B views, and
// f16 / bf16 / f32 inputs + mixed (f16,f16)->f32 / (bf16,bf16)->f32 outputs.

struct T1DenseParams {
    uint m, n, k, batch;
    long a_bs, a_rs, a_cs, a_off;
    long b_bs, b_rs, b_cs, b_off;
};

template <typename In, typename Stage, typename Out, uint BM, uint BN, uint BK, uint NSG>
kernel void t1_dense_mm_impl(
    device const In* A [[buffer(0)]],
    device const In* B [[buffer(1)]],
    device Out* C [[buffer(2)]],
    constant T1DenseParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint m0 = tgid.y * BM;
    const uint n0 = tgid.x * BN;
    const uint bz = tgid.z;
    if (m0 >= p.m || n0 >= p.n || bz >= p.batch) return;

    constexpr uint NT = NSG * 32u;
    constexpr uint A_STRIDE = BK + 8u;
    constexpr uint B_STRIDE = BN + 8u;
    alignas(16) threadgroup Stage As[BM * A_STRIDE];
    alignas(16) threadgroup Stage Bs[BK * B_STRIDE];
    threadgroup float Cs[NSG][64];

    constexpr uint SG_N_CNT = (BN >= 16u) ? 2u : 1u;
    constexpr uint SG_M_CNT = NSG / SG_N_CNT;
    const uint sg_r = (SG_N_CNT == 2u) ? (sg >> 1) : sg;
    const uint sg_c = (SG_N_CNT == 2u) ? (sg & 1u) : 0u;
    constexpr uint SG_M = BM / SG_M_CNT; // 16 for mm64/mm32, 8 for mm16
    constexpr uint SG_N = BN / SG_N_CNT; // 32 for mm64/mm32, 8 for mm16
    constexpr uint TM = SG_M / 8;        // 2 for mm64/mm32, 1 for mm16
    constexpr uint TN = SG_N / 8;        // 4 for mm64/mm32, 1 for mm16
    constexpr uint BN4 = BN >> 2;
    constexpr uint BN4_SHIFT = (BN == 64u) ? 4u : 1u;
    constexpr uint BN_SHIFT = (BN == 64u) ? 6u : 3u;

    simdgroup_matrix<float, 8, 8> acc[TM][TN];
    _Pragma("unroll") for (uint mi = 0; mi < TM; ++mi) {
        _Pragma("unroll") for (uint ni = 0; ni < TN; ++ni) {
            acc[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const long a_base = p.a_off + long(bz) * p.a_bs;
    const long b_base = p.b_off + long(bz) * p.b_bs;
    const bool full_m = (m0 + BM <= p.m);
    const bool full_n = (n0 + BN <= p.n);
    const bool a_row_contig = (p.a_cs == 1);
    const bool b_row_contig = (p.b_cs == 1);
    const bool b_col_contig = (p.b_rs == 1);
    const bool a_vec4 = a_row_contig && ((a_base & 3l) == 0l) && ((p.a_rs & 3l) == 0l);
    const bool b_row_vec4 = b_row_contig && ((b_base & 3l) == 0l) && ((p.b_rs & 3l) == 0l);
    const bool b_col_vec4 = b_col_contig && ((b_base & 3l) == 0l) && ((p.b_cs & 3l) == 0l);

    for (uint k0 = 0; k0 < p.k; k0 += BK) {
        const bool full_k = (k0 + BK <= p.k);

        // Cooperative load A tile [BM, BK] (BK=32)
        if (full_m && full_k && a_vec4) {
            _Pragma("unroll") for (uint vidx = tid; vidx < BM * 8u; vidx += NT) {
                const uint r = vidx >> 3;
                const uint c4 = (vidx & 7u) << 2;
                const vec<In, 4> v = *(device const vec<In, 4>*)(A + a_base + long(m0 + r) * p.a_rs + long(k0 + c4));
                *(threadgroup vec<Stage, 4>*)(As + r * A_STRIDE + c4) = vec<Stage, 4>(v);
            }
        } else if (full_m && full_k && a_row_contig) {
            _Pragma("unroll") for (uint idx = tid; idx < BM * BK; idx += NT) {
                const uint r = idx >> 5;
                const uint c = idx & 31u;
                As[r * A_STRIDE + c] = Stage(A[a_base + long(m0 + r) * p.a_rs + long(k0 + c)]);
            }
        } else {
            _Pragma("unroll") for (uint idx = tid; idx < BM * BK; idx += NT) {
                const uint r = idx >> 5;
                const uint c = idx & 31u;
                const uint gr = m0 + r;
                const uint gc = k0 + c;
                Stage v = Stage(0.0f);
                if (gr < p.m && gc < p.k) {
                    v = Stage(A[a_base + long(gr) * p.a_rs + long(gc) * p.a_cs]);
                }
                As[r * A_STRIDE + c] = v;
            }
        }

        // Cooperative load B tile [BK, BN] (BK=32, BN=64 or 8)
        if (full_k && full_n && b_row_vec4) {
            _Pragma("unroll") for (uint vidx = tid; vidx < BK * BN4; vidx += NT) {
                const uint r = vidx >> BN4_SHIFT;
                const uint c4 = (vidx & (BN4 - 1u)) << 2;
                const vec<In, 4> v = *(device const vec<In, 4>*)(B + b_base + long(k0 + r) * p.b_rs + long(n0 + c4));
                *(threadgroup vec<Stage, 4>*)(Bs + r * B_STRIDE + c4) = vec<Stage, 4>(v);
            }
        } else if (full_k && full_n && b_col_vec4) {
            // Common transposed-weight layout `W.t()`: B[k, n] = W[n, k] (`b_rs == 1`, `b_cs == K`)
            _Pragma("unroll") for (uint vidx = tid; vidx < BN * 8u; vidx += NT) {
                const uint c = vidx >> 3;
                const uint r4 = (vidx & 7u) << 2;
                const vec<In, 4> v = *(device const vec<In, 4>*)(B + b_base + long(n0 + c) * p.b_cs + long(k0 + r4));
                const vec<Stage, 4> sv = vec<Stage, 4>(v);
                Bs[(r4 + 0u) * B_STRIDE + c] = sv[0];
                Bs[(r4 + 1u) * B_STRIDE + c] = sv[1];
                Bs[(r4 + 2u) * B_STRIDE + c] = sv[2];
                Bs[(r4 + 3u) * B_STRIDE + c] = sv[3];
            }
        } else if (full_k && full_n && b_row_contig) {
            _Pragma("unroll") for (uint idx = tid; idx < BK * BN; idx += NT) {
                const uint r = idx >> BN_SHIFT;
                const uint c = idx & (BN - 1u);
                Bs[r * B_STRIDE + c] = Stage(B[b_base + long(k0 + r) * p.b_rs + long(n0 + c)]);
            }
        } else if (full_k && full_n && b_col_contig) {
            _Pragma("unroll") for (uint idx = tid; idx < BK * BN; idx += NT) {
                const uint c = idx >> 5;
                const uint r = idx & 31u;
                Bs[r * B_STRIDE + c] = Stage(B[b_base + long(n0 + c) * p.b_cs + long(k0 + r)]);
            }
        } else {
            _Pragma("unroll") for (uint idx = tid; idx < BK * BN; idx += NT) {
                const uint r = idx >> BN_SHIFT;
                const uint c = idx & (BN - 1u);
                const uint gr = k0 + r;
                const uint gc = n0 + c;
                Stage v = Stage(0.0f);
                if (gr < p.k && gc < p.n) {
                    v = Stage(B[b_base + long(gr) * p.b_rs + long(gc) * p.b_cs]);
                }
                Bs[r * B_STRIDE + c] = v;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint a_sg_r = sg_r * SG_M;
        const uint b_sg_c = sg_c * SG_N;
        _Pragma("unroll") for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_matrix<Stage, 8, 8> ma[TM];
            simdgroup_matrix<Stage, 8, 8> mb[TN];
            _Pragma("unroll") for (uint mi = 0; mi < TM; ++mi) {
                simdgroup_load(ma[mi], As + (a_sg_r + mi * 8) * A_STRIDE + kk, A_STRIDE);
            }
            _Pragma("unroll") for (uint ni = 0; ni < TN; ++ni) {
                simdgroup_load(mb[ni], Bs + kk * B_STRIDE + (b_sg_c + ni * 8), B_STRIDE);
            }
            _Pragma("unroll") for (uint mi = 0; mi < TM; ++mi) {
                _Pragma("unroll") for (uint ni = 0; ni < TN; ++ni) {
                    simdgroup_multiply_accumulate(acc[mi][ni], ma[mi], mb[ni], acc[mi][ni]);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Epilogue: direct simdgroup_store on interior f32 tiles (0 barriers), staged via Cs[sg] otherwise
    device Out* c_batch = C + ulong(bz) * ulong(p.m) * ulong(p.n);
    const uint sg_m0 = m0 + sg_r * SG_M;
    const uint sg_n0 = n0 + sg_c * SG_N;
    _Pragma("unroll") for (uint mi = 0; mi < TM; ++mi) {
        const uint r0 = sg_m0 + mi * 8;
        if (r0 >= p.m) continue;
        _Pragma("unroll") for (uint ni = 0; ni < TN; ++ni) {
            const uint c0 = sg_n0 + ni * 8;
            if (c0 >= p.n) continue;
            if (sizeof(Out) == 4 && r0 + 8 <= p.m && c0 + 8 <= p.n) {
                simdgroup_store(acc[mi][ni], reinterpret_cast<device float*>(c_batch) + ulong(r0) * ulong(p.n) + ulong(c0), p.n);
                continue;
            }
            simdgroup_store(acc[mi][ni], Cs[sg], 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            // 32 lanes write 64 elements (2 per lane)
            const uint e0 = lane;
            const uint e1 = lane + 32;
            const uint r_a = r0 + (e0 >> 3);
            const uint c_a = c0 + (e0 & 7);
            if (r_a < p.m && c_a < p.n) {
                c_batch[ulong(r_a) * ulong(p.n) + ulong(c_a)] = t1_from_f32<Out>(Cs[sg][e0]);
            }
            const uint r_b = r0 + (e1 >> 3);
            const uint c_b = c0 + (e1 & 7);
            if (r_b < p.m && c_b < p.n) {
                c_batch[ulong(r_b) * ulong(p.n) + ulong(c_b)] = t1_from_f32<Out>(Cs[sg][e1]);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

#ifdef RX_T1_BF16_SIMDGROUP
using T1Bf16Stage = bfloat;
#else
using T1Bf16Stage = float;
#endif

// Standard 64x64x32 tiles (`M >= 32`, 8 SGs / 256 threads -> 8 accumulators/SG)
RX_INSTANTIATE("t1_dense_mm64_f16",      t1_dense_mm_impl, half,   half,        half,   64, 64, 32, 8)
RX_INSTANTIATE("t1_dense_mm64_f16_f32",  t1_dense_mm_impl, half,   half,        float,  64, 64, 32, 8)
RX_INSTANTIATE("t1_dense_mm64_bf16",     t1_dense_mm_impl, bfloat, T1Bf16Stage, bfloat, 64, 64, 32, 8)
RX_INSTANTIATE("t1_dense_mm64_bf16_f32", t1_dense_mm_impl, bfloat, T1Bf16Stage, float,  64, 64, 32, 8)
RX_INSTANTIATE("t1_dense_mm64_f32",      t1_dense_mm_impl, float,  float,       float,  64, 64, 32, 8)

// Small-M 32x64x32 tiles (`17 <= M < 32`, 4 SGs / 128 threads -> 8 accumulators/SG)
RX_INSTANTIATE("t1_dense_mm32_f16",      t1_dense_mm_impl, half,   half,        half,   32, 64, 32, 4)
RX_INSTANTIATE("t1_dense_mm32_f16_f32",  t1_dense_mm_impl, half,   half,        float,  32, 64, 32, 4)
RX_INSTANTIATE("t1_dense_mm32_bf16",     t1_dense_mm_impl, bfloat, T1Bf16Stage, bfloat, 32, 64, 32, 4)
RX_INSTANTIATE("t1_dense_mm32_bf16_f32", t1_dense_mm_impl, bfloat, T1Bf16Stage, float,  32, 64, 32, 4)
RX_INSTANTIATE("t1_dense_mm32_f32",      t1_dense_mm_impl, float,  float,       float,  32, 64, 32, 4)

// Narrow-N / Small-M 16x8x32 tiles (`8 <= M <= 16`, 2 SGs / 64 threads -> 1 accumulator/SG, 8x grid)
RX_INSTANTIATE("t1_dense_mm16_f16",      t1_dense_mm_impl, half,   half,        half,   16, 8,  32, 2)
RX_INSTANTIATE("t1_dense_mm16_f16_f32",  t1_dense_mm_impl, half,   half,        float,  16, 8,  32, 2)
RX_INSTANTIATE("t1_dense_mm16_bf16",     t1_dense_mm_impl, bfloat, T1Bf16Stage, bfloat, 16, 8,  32, 2)
RX_INSTANTIATE("t1_dense_mm16_bf16_f32", t1_dense_mm_impl, bfloat, T1Bf16Stage, float,  16, 8,  32, 2)
RX_INSTANTIATE("t1_dense_mm16_f32",      t1_dense_mm_impl, float,  float,       float,  16, 8,  32, 2)

// Split-K 16x8x32 dense GEMM for narrow-N / large-K projections (e.g. Qwen4 MoE router gates
// `[16, 2048] @ [257, 2048]^T`). Splits `K` on 32-element tile boundaries into `1 << split_shift`
// float partials `[splits, batch, M, N]` reduced by `t1_dense_sk_reduce_<out>`.
template <typename In, typename Stage>
kernel void t1_dense_mm16_sk_impl(
    device const In* A [[buffer(0)]],
    device const In* B [[buffer(1)]],
    device float* P [[buffer(2)]],
    constant T1DenseParams& p [[buffer(3)]],
    constant uint& split_shift [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 16u;
    constexpr uint BN = 8u;
    constexpr uint BK = 32u;
    constexpr uint NSG = 2u;
    constexpr uint NT = NSG * 32u;
    constexpr uint A_STRIDE = BK + 8u;
    constexpr uint B_STRIDE = BN + 8u;

    const uint splits = 1u << split_shift;
    const uint bz = tgid.z >> split_shift;
    const uint s = tgid.z & (splits - 1u);
    const uint m0 = tgid.y * BM;
    const uint n0 = tgid.x * BN;
    if (m0 >= p.m || n0 >= p.n || bz >= p.batch) return;

    const uint n_k32 = (p.k + 31u) >> 5;
    const uint k32_per = (n_k32 + splits - 1u) >> split_shift;
    const uint k32_start = s * k32_per;
    const uint k_start = min(k32_start, n_k32) << 5u;
    const uint k_end = min(min(k32_start + k32_per, n_k32) << 5u, p.k);

    alignas(16) threadgroup Stage As[BM * A_STRIDE];
    alignas(16) threadgroup Stage Bs[BK * B_STRIDE];
    threadgroup float Cs[NSG][64];

    simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const long a_base = p.a_off + long(bz) * p.a_bs;
    const long b_base = p.b_off + long(bz) * p.b_bs;
    const bool full_m = (m0 + BM <= p.m);
    const bool full_n = (n0 + BN <= p.n);
    const bool a_row_contig = (p.a_cs == 1);
    const bool b_row_contig = (p.b_cs == 1);
    const bool b_col_contig = (p.b_rs == 1);
    const bool a_vec4 = a_row_contig && ((a_base & 3l) == 0l) && ((p.a_rs & 3l) == 0l);
    const bool b_row_vec4 = b_row_contig && ((b_base & 3l) == 0l) && ((p.b_rs & 3l) == 0l);
    const bool b_col_vec4 = b_col_contig && ((b_base & 3l) == 0l) && ((p.b_cs & 3l) == 0l);

    for (uint k0 = k_start; k0 < k_end; k0 += BK) {
        const bool full_k = (k0 + BK <= p.k);

        if (full_m && full_k && a_vec4) {
            _Pragma("unroll") for (uint vidx = tid; vidx < BM * 8u; vidx += NT) {
                const uint r = vidx >> 3;
                const uint c4 = (vidx & 7u) << 2;
                const vec<In, 4> v = *(device const vec<In, 4>*)(A + a_base + long(m0 + r) * p.a_rs + long(k0 + c4));
                *(threadgroup vec<Stage, 4>*)(As + r * A_STRIDE + c4) = vec<Stage, 4>(v);
            }
        } else {
            _Pragma("unroll") for (uint idx = tid; idx < BM * BK; idx += NT) {
                const uint r = idx >> 5;
                const uint c = idx & 31u;
                const uint gr = m0 + r;
                const uint gc = k0 + c;
                Stage v = Stage(0.0f);
                if (gr < p.m && gc < p.k) {
                    v = Stage(A[a_base + long(gr) * p.a_rs + long(gc) * p.a_cs]);
                }
                As[r * A_STRIDE + c] = v;
            }
        }

        if (full_k && full_n && b_row_vec4) {
            _Pragma("unroll") for (uint vidx = tid; vidx < BK * 2u; vidx += NT) {
                const uint r = vidx >> 1;
                const uint c4 = (vidx & 1u) << 2;
                const vec<In, 4> v = *(device const vec<In, 4>*)(B + b_base + long(k0 + r) * p.b_rs + long(n0 + c4));
                *(threadgroup vec<Stage, 4>*)(Bs + r * B_STRIDE + c4) = vec<Stage, 4>(v);
            }
        } else if (full_k && full_n && b_col_vec4) {
            _Pragma("unroll") for (uint vidx = tid; vidx < BN * 8u; vidx += NT) {
                const uint c = vidx >> 3;
                const uint r4 = (vidx & 7u) << 2;
                const vec<In, 4> v = *(device const vec<In, 4>*)(B + b_base + long(n0 + c) * p.b_cs + long(k0 + r4));
                const vec<Stage, 4> sv = vec<Stage, 4>(v);
                Bs[(r4 + 0u) * B_STRIDE + c] = sv[0];
                Bs[(r4 + 1u) * B_STRIDE + c] = sv[1];
                Bs[(r4 + 2u) * B_STRIDE + c] = sv[2];
                Bs[(r4 + 3u) * B_STRIDE + c] = sv[3];
            }
        } else {
            _Pragma("unroll") for (uint idx = tid; idx < BK * BN; idx += NT) {
                const uint r = idx >> 3;
                const uint c = idx & 7u;
                const uint gr = k0 + r;
                const uint gc = n0 + c;
                Stage v = Stage(0.0f);
                if (gr < p.k && gc < p.n) {
                    v = Stage(B[b_base + long(gr) * p.b_rs + long(gc) * p.b_cs]);
                }
                Bs[r * B_STRIDE + c] = v;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint a_sg_r = sg * 8u;
        _Pragma("unroll") for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_matrix<Stage, 8, 8> ma;
            simdgroup_matrix<Stage, 8, 8> mb;
            simdgroup_load(ma, As + a_sg_r * A_STRIDE + kk, A_STRIDE);
            simdgroup_load(mb, Bs + kk * B_STRIDE, B_STRIDE);
            simdgroup_multiply_accumulate(acc, ma, mb, acc);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float* p_batch = P + (ulong(s) * ulong(p.batch) + ulong(bz)) * ulong(p.m) * ulong(p.n);
    const uint r0 = m0 + sg * 8u;
    if (r0 >= p.m) return;
    if (r0 + 8u <= p.m && n0 + 8u <= p.n) {
        simdgroup_store(acc, p_batch + ulong(r0) * ulong(p.n) + ulong(n0), p.n);
        return;
    }
    simdgroup_store(acc, Cs[sg], 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const uint e0 = lane;
    const uint e1 = lane + 32u;
    const uint r_a = r0 + (e0 >> 3);
    const uint c_a = n0 + (e0 & 7u);
    if (r_a < p.m && c_a < p.n) {
        p_batch[ulong(r_a) * ulong(p.n) + ulong(c_a)] = Cs[sg][e0];
    }
    const uint r_b = r0 + (e1 >> 3);
    const uint c_b = n0 + (e1 & 7u);
    if (r_b < p.m && c_b < p.n) {
        p_batch[ulong(r_b) * ulong(p.n) + ulong(c_b)] = Cs[sg][e1];
    }
}

template <typename Out>
kernel void t1_dense_sk_reduce(
    device const float* P [[buffer(0)]],
    device Out* C [[buffer(1)]],
    constant uint& total [[buffer(2)]],
    constant uint& splits [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= total) return;
    float acc = 0.0f;
    for (uint s = 0u; s < splits; ++s) {
        acc += P[ulong(s) * ulong(total) + ulong(gid)];
    }
    C[gid] = t1_from_f32<Out>(acc);
}

template [[host_name("t1_dense_mm16_sk_f16")]]
kernel void t1_dense_mm16_sk_impl<half, half>(
    device const half*, device const half*, device float*, constant T1DenseParams&, constant uint&, uint3, uint, uint, uint);
template [[host_name("t1_dense_mm16_sk_bf16")]]
kernel void t1_dense_mm16_sk_impl<bfloat, T1Bf16Stage>(
    device const bfloat*, device const bfloat*, device float*, constant T1DenseParams&, constant uint&, uint3, uint, uint, uint);
template [[host_name("t1_dense_mm16_sk_f32")]]
kernel void t1_dense_mm16_sk_impl<float, float>(
    device const float*, device const float*, device float*, constant T1DenseParams&, constant uint&, uint3, uint, uint, uint);

template [[host_name("t1_dense_sk_reduce_f16")]]
kernel void t1_dense_sk_reduce<half>(device const float*, device half*, constant uint&, constant uint&, uint);
template [[host_name("t1_dense_sk_reduce_bf16")]]
kernel void t1_dense_sk_reduce<bfloat>(device const float*, device bfloat*, constant uint&, constant uint&, uint);
template [[host_name("t1_dense_sk_reduce_f32")]]
kernel void t1_dense_sk_reduce<float>(device const float*, device float*, constant uint&, constant uint&, uint);
