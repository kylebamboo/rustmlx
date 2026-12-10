// Tiled matmul. Twin of crates/reference/src/linalg.rs.
// Each output is one FMA chain in k order starting from +0 (the T2 contract). Tiles are
// staged through threadgroup memory as exactly-widened f32; each thread walks k strictly in
// order across tiles and stops at K (no fma against padding), so tiling never changes bits.

constant constexpr uint RX_MM_T = 32;   // output tile is 32x32, k tile is 32
constant constexpr uint RX_MM_W = 16;   // 16x16 = 256 threads, 2x2 outputs each

// Must match `kernels::MatmulParams::to_bytes`.
struct RxMatmulParams {
    long a_rs, a_cs, a_bs, a_off;   // A strides (row, col, batch) and offset, in elements
    long b_rs, b_cs, b_bs, b_off;   // B strides (row, col, batch) and offset
    uint m, n, k, batch;
};

// Epilogue visitor: receives each output's linear row-major index and its stored bits
// (already rounded to T). The plain kernel stores; fused kernels run an elementwise chain.
template <typename T>
struct RxStoreEpi {
    device typename T::bits* y;
    void operator()(ulong i, typename T::bits v) const thread { y[i] = v; }
};

template <typename T, typename Epi>
inline void rx_matmul_body(device const typename T::bits* A,
                           device const typename T::bits* B,
                           constant RxMatmulParams&       P,
                           uint3 tg, uint3 lt,
                           threadgroup float (*As)[RX_MM_T],
                           threadgroup float (*Bs)[RX_MM_T],
                           thread const Epi& epi) {
    const uint row0 = tg.y * RX_MM_T, col0 = tg.x * RX_MM_T, bz = tg.z;
    const long a_base = P.a_off + long(bz) * P.a_bs;
    const long b_base = P.b_off + long(bz) * P.b_bs;
    const uint tid = lt.y * RX_MM_W + lt.x;

    float acc[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
    for (uint k0 = 0; k0 < P.k; k0 += RX_MM_T) {
        // cooperative load: 256 threads x 4 elements per tile
        for (uint e = tid; e < RX_MM_T * RX_MM_T; e += RX_MM_W * RX_MM_W) {
            uint r = e / RX_MM_T, c = e % RX_MM_T;
            uint gr = row0 + r, gk = k0 + c;
            As[r][c] = (gr < P.m && gk < P.k) ? T::load(A[a_base + long(gr) * P.a_rs + long(gk) * P.a_cs]) : 0.0f;
            uint gk2 = k0 + r, gc = col0 + c;
            Bs[r][c] = (gk2 < P.k && gc < P.n) ? T::load(B[b_base + long(gk2) * P.b_rs + long(gc) * P.b_cs]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint kmax = min(RX_MM_T, P.k - k0);  // never fma against padding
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
            if (r < P.m && c < P.n) epi((ulong(bz) * P.m + r) * P.n + c, T::store(acc[i][j]));
        }
    }
}

template <typename T>
[[kernel]] void matmul(device const typename T::bits* A [[buffer(0)]],
                       device const typename T::bits* B [[buffer(1)]],
                       device typename T::bits*       C [[buffer(2)]],
                       constant RxMatmulParams&       P [[buffer(3)]],
                       uint3 tg [[threadgroup_position_in_grid]],
                       uint3 lt [[thread_position_in_threadgroup]]) {
    threadgroup float As[RX_MM_T][RX_MM_T];  // [row][k]
    threadgroup float Bs[RX_MM_T][RX_MM_T];  // [k][col]
    RxStoreEpi<T> epi{C};
    rx_matmul_body<T>(A, B, P, tg, lt, As, Bs, epi);
}

RX_INSTANTIATE("matmul_f32", matmul, RxF32)
RX_INSTANTIATE("matmul_f16", matmul, RxF16)
RX_INSTANTIATE("matmul_bf16", matmul, RxBF16)

kernel void matmul_params_size(device uint* y [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (i == 0) y[0] = uint(sizeof(RxMatmulParams));
}
