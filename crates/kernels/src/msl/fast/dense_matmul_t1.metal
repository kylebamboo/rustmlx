// Tier T1 dense GEMM using Apple Silicon 8x8 hardware `simdgroup_matrix` units.
// Supports arbitrary (batch, M, N, K) shapes, strided/transposed A & B views, and
// f16 / bf16 / f32 inputs + mixed (f16,f16)->f32 / (bf16,bf16)->f32 outputs.

struct T1DenseParams {
    uint m, n, k, batch;
    long a_bs, a_rs, a_cs, a_off;
    long b_bs, b_rs, b_cs, b_off;
};

template <typename In, typename Stage, typename Out, uint BM, uint BN, uint BK>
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

    constexpr uint A_STRIDE = BK + 8;
    constexpr uint B_STRIDE = BN + 8;
    threadgroup Stage As[BM * A_STRIDE];
    threadgroup Stage Bs[BK * B_STRIDE];
    threadgroup float Cs[4][64];

    const uint sg_r = sg >> 1;      // 0..1
    const uint sg_c = sg & 1;       // 0..1
    constexpr uint SG_M = BM / 2;   // 32 (BM=64) or 16 (BM=32)
    constexpr uint SG_N = BN / 2;   // 32 (BN=64)
    constexpr uint TM = SG_M / 8;   // 4 or 2
    constexpr uint TN = SG_N / 8;   // 4

    simdgroup_matrix<float, 8, 8> acc[TM][TN];
    for (uint mi = 0; mi < TM; ++mi) {
        for (uint ni = 0; ni < TN; ++ni) {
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

    for (uint k0 = 0; k0 < p.k; k0 += BK) {
        const bool full_k = (k0 + BK <= p.k);

        // Cooperative load A tile [BM, BK] (128 threads)
        if (full_m && full_k && a_row_contig) {
            for (uint idx = tid; idx < BM * BK; idx += 128) {
                uint r = idx / BK;
                uint c = idx % BK;
                As[r * A_STRIDE + c] = Stage(A[a_base + long(m0 + r) * p.a_rs + long(k0 + c)]);
            }
        } else {
            for (uint idx = tid; idx < BM * BK; idx += 128) {
                uint r = idx / BK;
                uint c = idx % BK;
                uint gr = m0 + r;
                uint gc = k0 + c;
                Stage v = Stage(0.0f);
                if (gr < p.m && gc < p.k) {
                    v = Stage(A[a_base + long(gr) * p.a_rs + long(gc) * p.a_cs]);
                }
                As[r * A_STRIDE + c] = v;
            }
        }

        // Cooperative load B tile [BK, BN] (128 threads)
        if (full_k && full_n && b_row_contig) {
            for (uint idx = tid; idx < BK * BN; idx += 128) {
                uint r = idx / BN;
                uint c = idx % BN;
                Bs[r * B_STRIDE + c] = Stage(B[b_base + long(k0 + r) * p.b_rs + long(n0 + c)]);
            }
        } else if (full_k && full_n && b_col_contig) {
            // Common transposed-weight layout `W.t()`: B[k, n] = W[n, k] (`b_rs == 1`, `b_cs == K`)
            for (uint idx = tid; idx < BK * BN; idx += 128) {
                uint c = idx / BK;
                uint r = idx % BK;
                Bs[r * B_STRIDE + c] = Stage(B[b_base + long(n0 + c) * p.b_cs + long(k0 + r)]);
            }
        } else {
            for (uint idx = tid; idx < BK * BN; idx += 128) {
                uint r = idx / BN;
                uint c = idx % BN;
                uint gr = k0 + r;
                uint gc = n0 + c;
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

// Standard 64x64x32 tiles (`M >= 32`)
RX_INSTANTIATE("t1_dense_mm64_f16",      t1_dense_mm_impl, half,   half,        half,   64, 64, 32)
RX_INSTANTIATE("t1_dense_mm64_f16_f32",  t1_dense_mm_impl, half,   half,        float,  64, 64, 32)
RX_INSTANTIATE("t1_dense_mm64_bf16",     t1_dense_mm_impl, bfloat, T1Bf16Stage, bfloat, 64, 64, 32)
RX_INSTANTIATE("t1_dense_mm64_bf16_f32", t1_dense_mm_impl, bfloat, T1Bf16Stage, float,  64, 64, 32)
RX_INSTANTIATE("t1_dense_mm64_f32",      t1_dense_mm_impl, float,  float,       float,  64, 64, 32)

// Small-M 32x64x32 tiles (`8 <= M < 32`)
RX_INSTANTIATE("t1_dense_mm32_f16",      t1_dense_mm_impl, half,   half,        half,   32, 64, 32)
RX_INSTANTIATE("t1_dense_mm32_f16_f32",  t1_dense_mm_impl, half,   half,        float,  32, 64, 32)
RX_INSTANTIATE("t1_dense_mm32_bf16",     t1_dense_mm_impl, bfloat, T1Bf16Stage, bfloat, 32, 64, 32)
RX_INSTANTIATE("t1_dense_mm32_bf16_f32", t1_dense_mm_impl, bfloat, T1Bf16Stage, float,  32, 64, 32)
RX_INSTANTIATE("t1_dense_mm32_f32",      t1_dense_mm_impl, float,  float,       float,  32, 64, 32)
