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

// Matrix-vector form for few rows (decode): Y [rows, N], rows = batch * M. Bit-identical
// to qmatmul: each output is the same single FMA chain over k = 0..K-1 (fma(x, w, acc),
// k order, one store), with w = R(fma(scale, q, bias)) exactly as rx_dequant. Only the
// scheduling differs. With few rows there are only N independent chains, so the serial
// chain must carry as little work as possible:
// - a threadgroup is 1 consumer simdgroup (lane = one of 32 output columns) plus
//   RX_QMV_NP producer simdgroups;
// - producers dequantise the next RX_QMV_CH-element chunk of those 32 weight rows (and the
//   x chunk) into a double-buffered threadgroup tile, keeping their device loads two
//   chunks ahead in registers (latency hiding);
// - the consumer runs only the chain: per element one tile load and one FMA.
// The tile holds dtype bits (the dequantised value is exactly R(...)), so threadgroup
// memory is fixed and K is unbounded. Grid: (ceil(N / 32), rows); 32 * (1 + NP) threads.
// (Measured on M3 Ultra: 4 producers and 64-element chunks were best among {2,4,8} x {64,128}.)
#define RX_QMV_NP 4
template <typename T, uint BITS, uint GROUP>
[[kernel]] void qmatvec(device const typename T::bits* A  [[buffer(0)]],
                        device const uint*             WQ [[buffer(1)]],
                        device const typename T::bits* S  [[buffer(2)]],
                        device const typename T::bits* Bz [[buffer(3)]],
                        device typename T::bits*       C  [[buffer(4)]],
                        constant RxMatmulParams&       P  [[buffer(5)]],
                        uint3 tg  [[threadgroup_position_in_grid]],
                        uint3 lt  [[thread_position_in_threadgroup]]) {
    typedef typename T::bits Bits;
    constexpr uint RX_QMV_CH = 64u;
    constexpr uint PER = 32u / BITS, MASK = (1u << BITS) - 1u;
    constexpr uint WPC = RX_QMV_CH / PER;              // packed words per row per chunk
    constexpr uint NPL = 32u * RX_QMV_NP;              // producer lanes
    constexpr uint JPL = (32u * WPC + NPL - 1u) / NPL; // word jobs per producer lane
    threadgroup Bits  tile[2][RX_QMV_CH][32];
    threadgroup float xs[2][RX_QMV_CH];

    const uint tid = lt.x;
    const bool consumer = tid < 32u;
    const uint plane = tid - 32u;                       // producer lane (valid if !consumer)
    const uint n0 = tg.x * 32u, r = tg.y, bz = r / P.m, i = r % P.m;
    const long a_base = P.a_off + long(bz) * P.a_bs + long(i) * P.a_rs;
    const uint K = P.k, wpr = K / PER, gpr = K / GROUP;
    const uint nch = (K + RX_QMV_CH - 1u) / RX_QMV_CH;

    // producer register sets (two chunks in flight)
    uint  wA[JPL], wB[JPL];
    float sA[JPL], bA[JPL], sB[JPL], bB[JPL];
    float xA = 0.0f, xB = 0.0f;

#define RX_QMV_LOAD(W, SS, BB, XV, c)                                                       \
    if (!consumer) {                                                                        \
        for (uint jj = 0; jj < JPL; ++jj) {                                                 \
            const uint j = plane + jj * NPL, o = j / WPC, w = j % WPC; \
            const uint col = n0 + o, k = (c) * RX_QMV_CH + w * PER;                         \
            const bool ok = j < 32u * WPC && col < P.n && (c) < nch && k < K;               \
            W[jj]  = ok ? WQ[ulong(col) * wpr + k / PER] : 0u;                              \
            SS[jj] = ok ? T::load(S[ulong(col) * gpr + k / GROUP]) : 0.0f;                  \
            BB[jj] = ok ? T::load(Bz[ulong(col) * gpr + k / GROUP]) : 0.0f;                 \
        }                                                                                   \
        const uint kx = (c) * RX_QMV_CH + plane;                                            \
        XV = (plane < RX_QMV_CH && (c) < nch && kx < K) ? T::load(A[a_base + long(kx) * P.a_cs]) : 0.0f; \
    }
#define RX_QMV_FILL(W, SS, BB, XV, slot)                                                    \
    if (!consumer) {                                                                        \
        for (uint jj = 0; jj < JPL; ++jj) {                                                 \
            const uint j = plane + jj * NPL, o = j / WPC, w = j % WPC; \
            if (j < 32u * WPC) {                                                            \
                for (uint e = 0; e < PER; ++e) {                                            \
                    const float q = float((W[jj] >> (e * BITS)) & MASK); /* exact */        \
                    tile[slot][w * PER + e][o] = T::store(fma(SS[jj], q, BB[jj]));          \
                }                                                                           \
            }                                                                               \
        }                                                                                   \
        if (plane < RX_QMV_CH) xs[slot][plane] = XV;                                        \
    }

    float acc = 0.0f;
    // the chain over one chunk: w = T::load(tile bits) == R(fma(s, q, b)) as in rx_dequant
// Full chunks take a constant-trip path whose loads are issued RX_QMV_U ahead of the FMAs
// that use them (the FMAs themselves stay in k order); a partial last chunk is scalar.
#define RX_QMV_U 16
#define RX_QMV_CONSUME(slot, c)                                                             \
    if (consumer && (c) < nch) {                                                            \
        const uint kmax = min(uint(RX_QMV_CH), K - (c) * RX_QMV_CH);                        \
        if (kmax == RX_QMV_CH) {                                                            \
            for (uint e0 = 0; e0 < RX_QMV_CH; e0 += RX_QMV_U) {                             \
                float xv[RX_QMV_U], wv[RX_QMV_U];                                           \
                for (uint u = 0; u < RX_QMV_U; ++u) {                                       \
                    xv[u] = xs[slot][e0 + u];                                               \
                    wv[u] = T::load(tile[slot][e0 + u][tid]);                               \
                }                                                                           \
                for (uint u = 0; u < RX_QMV_U; ++u) acc = fma(xv[u], wv[u], acc);           \
            }                                                                               \
        } else {                                                                            \
            for (uint e = 0; e < kmax; ++e) acc = fma(xs[slot][e], T::load(tile[slot][e][tid]), acc); \
        }                                                                                   \
    }

    RX_QMV_LOAD(wA, sA, bA, xA, 0u)
    RX_QMV_LOAD(wB, sB, bB, xB, 1u)
    RX_QMV_FILL(wA, sA, bA, xA, 0)
    RX_QMV_LOAD(wA, sA, bA, xA, 2u)
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint c = 0; c < nch; c += 2) {
        // consumer: chunk c (slot 0); producers: chunk c+1 -> slot 1, prefetch c+3
        RX_QMV_CONSUME(0, c)
        if (c + 1 < nch) { RX_QMV_FILL(wB, sB, bB, xB, 1) }
        RX_QMV_LOAD(wB, sB, bB, xB, c + 3u)
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // consumer: chunk c+1 (slot 1); producers: chunk c+2 -> slot 0, prefetch c+4
        RX_QMV_CONSUME(1, c + 1)
        if (c + 2 < nch) { RX_QMV_FILL(wA, sA, bA, xA, 0) }
        RX_QMV_LOAD(wA, sA, bA, xA, c + 4u)
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#undef RX_QMV_LOAD
#undef RX_QMV_FILL
#undef RX_QMV_CONSUME
    if (consumer && n0 + tid < P.n) C[ulong(r) * P.n + n0 + tid] = T::store(acc);
}

#define RX_INST_QUANT(TN, T)                                    \
    RX_INSTANTIATE("dequantize_" #TN, dequantize, T)            \
    RX_INSTANTIATE("qmatmul_" #TN, qmatmul, T)                  \
    RX_INSTANTIATE("qmatvec4_32_" #TN, qmatvec, T, 4, 32)       \
    RX_INSTANTIATE("qmatvec4_64_" #TN, qmatvec, T, 4, 64)       \
    RX_INSTANTIATE("qmatvec4_128_" #TN, qmatvec, T, 4, 128)     \
    RX_INSTANTIATE("qmatvec8_32_" #TN, qmatvec, T, 8, 32)       \
    RX_INSTANTIATE("qmatvec8_64_" #TN, qmatvec, T, 8, 64)       \
    RX_INSTANTIATE("qmatvec8_128_" #TN, qmatvec, T, 8, 128)

RX_INST_QUANT(f32, RxF32)
RX_INST_QUANT(f16, RxF16)
RX_INST_QUANT(bf16, RxBF16)
