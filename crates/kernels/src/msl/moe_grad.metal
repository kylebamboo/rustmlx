// Bucketed weight-gradient kernel for `GatherMatmul` VJP (`Prim::GatherMatmulDw`):
//
//   dW[e, n, k] = Out::store( sum_{p = cnt[e]..cnt[e+1], m = order[p]} T::load(T::store(T::load(g[m, n]) * T::load(x[m, k]))) )
//
// where `cnt` and `order` are `moe_bucket`'s stable ascending-`m` partition of routed `(token, slot)`
// rows `m = 0 .. T*kk - 1` into buckets `0..E` (bucket `E` holds out-of-range indices `>= E`, which
// receive no weight gradient).
//
// Contract (docs/FP_CONTRACT_MOE_LORA.md):
// - Identical 0-ULP bit-for-bit to `gather_matmul_dw_chunked` (`outer = g * x` rounded to `T`, then
//   `scatter_add_rows` accumulating in ascending `m` order in f32 from `+0.0f` and rounding once to `T`),
//   while eliminating the `[c, N*K]` outer-product intermediate buffer and 66-dispatch bitonic sort.
// - Each threadgroup of `16 x 16 = 256` threads (`RX_TG`) owns a `BN x BK` (`64 x 64`) tile of `(N, K)`
//   for expert `e = tg.z`, staging `BM = 16` routed rows of `g[m, n0..n0+64]` and `x[m, k0..k0+64]` in
//   threadgroup memory (`8 KiB` total) per barrier and stepping `4 x 4` outputs per thread.

constant constexpr uint RX_DW_BM = 16u;
constant constexpr uint RX_DW_WX = 16u;
constant constexpr uint RX_DW_WY = 16u;
constant constexpr uint RX_DW_RN = 4u;
constant constexpr uint RX_DW_RK = 4u;
constant constexpr uint RX_DW_BN = RX_DW_WY * RX_DW_RN; // 64
constant constexpr uint RX_DW_BK = RX_DW_WX * RX_DW_RK; // 64
constant constexpr uint RX_DW_NT = RX_DW_WX * RX_DW_WY; // 256 == RX_TG

template <typename T>
[[kernel]] void gather_matmul_dw(device const typename T::bits* G   [[buffer(0)]],
                                 device const typename T::bits* X   [[buffer(1)]],
                                 device typename T::bits*       DW  [[buffer(4)]],
                                 constant RxGatherParams&       P   [[buffer(5)]],
                                 device const uint*             sc  [[buffer(7)]],
                                 uint3 tg [[threadgroup_position_in_grid]],
                                 uint3 lt [[thread_position_in_threadgroup]]) {
    threadgroup float gs[RX_DW_BM][RX_DW_BN];
    threadgroup float xs[RX_DW_BM][RX_DW_BK];

    const uint e = tg.z;
    if (e >= P.e) return;
    const uint n0 = tg.y * RX_DW_BN;
    const uint k0 = tg.x * RX_DW_BK;
    const uint tid = lt.y * RX_DW_WX + lt.x;

    const uint R = P.t * P.kk;
    device const uint* items = sc + 1;
    device const uint* order = items + 3u * P.max_items;
    device const uint* cnt = order + R;
    const uint p_start = cnt[e];
    const uint p_end = (e + 1u <= P.e) ? cnt[e + 1u] : R;

    // P.w_ts/js/cs holds G's [T, kk, N] strides (`w_es = g_ts, w_ns = g_js, w_ks = g_ns, w_off = g_off`).
    float acc[RX_DW_RN][RX_DW_RK];
    _Pragma("unroll") for (uint ni = 0; ni < RX_DW_RN; ++ni)
        _Pragma("unroll") for (uint ki = 0; ki < RX_DW_RK; ++ki) acc[ni][ki] = 0.0f;

    for (uint p0 = p_start; p0 < p_end; p0 += RX_DW_BM) {
        const uint plen = min(RX_DW_BM, p_end - p0);
        // 256 threads load 16 * 64 = 1024 elements of G and 1024 elements of X (4 per thread each).
        _Pragma("unroll") for (uint q = 0; q < (RX_DW_BM * RX_DW_BN) / RX_DW_NT; ++q) {
            const uint idx_flat = tid + q * RX_DW_NT;
            const uint r = idx_flat / RX_DW_BN, c = idx_flat % RX_DW_BN;
            float gv = 0.0f, xv = 0.0f;
            if (r < plen) {
                const uint rr = order[p0 + r], t = rr / P.kk, j = rr % P.kk;
                if (n0 + c < P.n) {
                    gv = T::load(G[P.w_off + long(t) * P.w_es + long(j) * P.w_ns + long(n0 + c) * P.w_ks]);
                }
                if (k0 + c < P.k) {
                    xv = T::load(X[P.x_off + long(t) * P.x_ts + long(j) * P.x_js + long(k0 + c) * P.x_cs]);
                }
            }
            gs[r][c] = gv;
            xs[r][c] = xv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint r = 0; r < plen; ++r) {
            float g_reg[RX_DW_RN], x_reg[RX_DW_RK];
            _Pragma("unroll") for (uint ni = 0; ni < RX_DW_RN; ++ni) g_reg[ni] = gs[r][lt.y * RX_DW_RN + ni];
            _Pragma("unroll") for (uint ki = 0; ki < RX_DW_RK; ++ki) x_reg[ki] = xs[r][lt.x * RX_DW_RK + ki];
            _Pragma("unroll") for (uint ni = 0; ni < RX_DW_RN; ++ni) {
                _Pragma("unroll") for (uint ki = 0; ki < RX_DW_RK; ++ki) {
                    // Match `outer = (g * x) rounded to T` then accumulated in f32 from +0.0f.
                    const float prod_t = T::load(T::store(rx_flush(g_reg[ni]) * rx_flush(x_reg[ki])));
                    acc[ni][ki] = acc[ni][ki] + prod_t;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const ulong e_base = ulong(e) * ulong(P.n) * ulong(P.k);
    _Pragma("unroll") for (uint ni = 0; ni < RX_DW_RN; ++ni) {
        const uint gn = n0 + lt.y * RX_DW_RN + ni;
        if (gn < P.n) {
            _Pragma("unroll") for (uint ki = 0; ki < RX_DW_RK; ++ki) {
                const uint gk = k0 + lt.x * RX_DW_RK + ki;
                if (gk < P.k) {
                    DW[e_base + ulong(gn) * ulong(P.k) + ulong(gk)] = T::store(acc[ni][ki]);
                }
            }
        }
    }
}

RX_INSTANTIATE("gather_matmul_dw_f32", gather_matmul_dw, RxF32)
RX_INSTANTIATE("gather_matmul_dw_f16", gather_matmul_dw, RxF16)
RX_INSTANTIATE("gather_matmul_dw_bf16", gather_matmul_dw, RxBF16)

// Coalesced multi-token MoE combine: Out[t, d] = R_T(sum_{j=0..k-1} fma(W[t, j], Y[t, j, d], acc))
// from +0.0f (`Prim::MoeCombine` for `T > 4`, 0-ULP identical to `matmul(W [T, 1, k], Y [T, k, D])`).
template <typename T>
[[kernel]] void moe_combine(device const typename T::bits* W       [[buffer(0)]],
                            device const typename T::bits* Y       [[buffer(1)]],
                            device typename T::bits*       Out     [[buffer(2)]],
                            constant uint&                 n_tok   [[buffer(3)]],
                            constant uint&                 k_slots [[buffer(4)]],
                            constant uint&                 d_dim   [[buffer(5)]],
                            uint gid [[thread_position_in_grid]]) {
    if (gid >= n_tok * d_dim) return;
    const uint t = gid / d_dim, d = gid % d_dim;
    device const typename T::bits* w_row = W + ulong(t) * k_slots;
    device const typename T::bits* y_base = Y + ulong(t) * k_slots * d_dim + d;
    float acc = 0.0f;
    for (uint j = 0; j < k_slots; ++j) {
        acc = fma(T::load(w_row[j]), T::load(y_base[ulong(j) * d_dim]), acc);
    }
    Out[gid] = T::store(acc);
}

RX_INSTANTIATE("moe_combine_f32", moe_combine, RxF32)
RX_INSTANTIATE("moe_combine_f16", moe_combine, RxF16)
RX_INSTANTIATE("moe_combine_bf16", moe_combine, RxBF16)
