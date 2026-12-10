// Affine group quantisation (MLX format). Twin of crates/reference/src/quant.rs.
//   w[n, k] = R(fma(scale[n, k/group], q[n, k], bias[n, k/group]))   R = round to dtype T
// quantized_matmul(x, w) := matmul(x, dequantize(w).T): the fused kernel is the tiled matmul
// with the B tile dequantised on the fly, so it equals the unfused graph bit for bit.

template <typename T>
static inline float rx_dequant(device const uint* wq, device const typename T::bits* s,
                               device const typename T::bits* b, uint n, uint k, uint K,
                               uint group, uint bits) {
    uint per = 32 / bits;
    uint w = wq[ulong(n) * (K * bits / 32) + k / per];
    float q = float((w >> ((k % per) * bits)) & ((1u << bits) - 1u)); // exact (< 256)
    uint g = n * (K / group) + k / group;
    return T::load(T::store(fma(T::load(s[g]), q, T::load(b[g]))));
}

// y [N, K] = dequantised weights
template <typename T>
[[kernel]] void dequantize(device const uint*             wq [[buffer(0)]],
                           device const typename T::bits* s  [[buffer(1)]],
                           device const typename T::bits* b  [[buffer(2)]],
                           device typename T::bits*       y  [[buffer(3)]],
                           constant uint& n_rows [[buffer(4)]],
                           constant uint& K      [[buffer(5)]],
                           constant uint& group  [[buffer(6)]],
                           constant uint& bits   [[buffer(7)]],
                           uint i [[thread_position_in_grid]]) {
    if (i >= n_rows * K) return;
    y[i] = T::store(rx_dequant<T>(wq, s, b, i / K, i % K, K, group, bits));
}

// Y [batch, M, N] = X [batch, M, K] @ dequantize(W [N, K]).T
template <typename T>
[[kernel]] void qmatmul(device const typename T::bits* A  [[buffer(0)]],
                        device const uint*             WQ [[buffer(1)]],
                        device const typename T::bits* S  [[buffer(2)]],
                        device const typename T::bits* Bz [[buffer(3)]],
                        device typename T::bits*       C  [[buffer(4)]],
                        constant RxMatmulParams&       P  [[buffer(5)]],
                        constant uint&             group  [[buffer(6)]],
                        constant uint&              bits  [[buffer(7)]],
                        uint3 tg [[threadgroup_position_in_grid]],
                        uint3 lt [[thread_position_in_threadgroup]]) {
    threadgroup float As[RX_MM_T][RX_MM_T];
    threadgroup float Bs[RX_MM_T][RX_MM_T];
    const uint row0 = tg.y * RX_MM_T, col0 = tg.x * RX_MM_T, bz = tg.z;
    const long a_base = P.a_off + long(bz) * P.a_bs;
    const uint tid = lt.y * RX_MM_W + lt.x;

    float acc[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
    for (uint k0 = 0; k0 < P.k; k0 += RX_MM_T) {
        for (uint e = tid; e < RX_MM_T * RX_MM_T; e += RX_MM_W * RX_MM_W) {
            uint r = e / RX_MM_T, c = e % RX_MM_T;
            uint gr = row0 + r, gk = k0 + c;
            As[r][c] = (gr < P.m && gk < P.k) ? T::load(A[a_base + long(gr) * P.a_rs + long(gk) * P.a_cs]) : 0.0f;
            uint gk2 = k0 + r, gn = col0 + c;
            Bs[r][c] = (gk2 < P.k && gn < P.n) ? rx_dequant<T>(WQ, S, Bz, gn, gk2, P.k, group, bits) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint kmax = min(RX_MM_T, P.k - k0);
        for (uint kk = 0; kk < kmax; ++kk) {
            for (uint i = 0; i < 2; ++i) {
                for (uint j = 0; j < 2; ++j) {
                    acc[i][j] = fma(As[lt.y + i * RX_MM_W][kk], Bs[kk][lt.x + j * RX_MM_W], acc[i][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = 0; i < 2; ++i) {
        for (uint j = 0; j < 2; ++j) {
            uint r = row0 + lt.y + i * RX_MM_W, c = col0 + lt.x + j * RX_MM_W;
            if (r < P.m && c < P.n) C[(ulong(bz) * P.m + r) * P.n + c] = T::store(acc[i][j]);
        }
    }
}

#define RX_INST_QUANT(TN, T)                                    \
    RX_INSTANTIATE("dequantize_" #TN, dequantize, T)            \
    RX_INSTANTIATE("qmatmul_" #TN, qmatmul, T)

RX_INST_QUANT(f32, RxF32)
RX_INST_QUANT(f16, RxF16)
RX_INST_QUANT(bf16, RxBF16)
