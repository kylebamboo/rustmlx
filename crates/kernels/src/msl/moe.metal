// Mixture of experts (docs/FP_CONTRACT.md "Mixture of experts"). Twin of
// crates/reference/src/moe.rs (top-k) and the CPU stream of the gathered matmul.
//
// - moe_topk: per row, the k entries first in the selection order (larger first, flushed,
//   -0 == +0, ties to the lower index, NaN last), written in ascending index order.
// - gather_qmatvec / gather_qmatmul / gather_matmul: y[t, j, :] = x[t, j, :] @ W[idx[t, j]]^T
//   for packed experts W [E, N, K] (MLX-quantised or dense). Every output is defined as
//   quantized_matmul's (segmented chains over f32 weights) / matmul's (one chain); only the
//   schedule differs. An index
//   >= E gives a row of the canonical NaN. Buffers bound are fixed (never one per expert).

// Must match `kernels::GatherParams::to_bytes`.
struct RxGatherParams {
    long x_ts, x_js, x_cs, x_off;   // x [T, kk, K]: token, slot and k strides; offset (elements)
    long w_es, w_ns, w_ks, w_off;   // dense W: expert, output-column and contraction strides; offset
    uint t, kk, n, k;               // tokens, slots, outputs N, contraction K
    uint e, idx_off, max_items, pad;
};

// ---- top-k --------------------------------------------------------------------------------

constant constexpr uint RX_MOE_MAX_E = 4096;  // experts per row (threadgroup keys)

static inline uint rx_desc_key(float x) {
    return rx_sort_key(as_type<float>(as_type<uint>(x) ^ 0x80000000u)); // key of -x (sign flip)
}

// One threadgroup (RX_TG threads) per row: rank of e = entries before it; selected if rank < K;
// its output slot = selected entries with a lower index.
template <typename T>
[[kernel]] void moe_topk(device const typename T::bits* x [[buffer(0)]],
                         device uint*                   y [[buffer(1)]],
                         constant uint&                 E [[buffer(2)]],
                         constant uint&                 K [[buffer(3)]],
                         constant uint&             x_off [[buffer(4)]],
                         uint row [[threadgroup_position_in_grid]],
                         uint tid [[thread_position_in_threadgroup]]) {
    threadgroup uint keys[RX_MOE_MAX_E];
    threadgroup uchar sel[RX_MOE_MAX_E];
    for (uint e = tid; e < E; e += RX_TG) keys[e] = rx_desc_key(T::load(x[x_off + ulong(row) * E + e]));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < E; e += RX_TG) {
        const uint ke = keys[e];
        uint rank = 0;
        for (uint j = 0; j < E; ++j) {
            const uint kj = keys[j];
            rank += (kj < ke || (kj == ke && j < e)) ? 1u : 0u;
        }
        sel[e] = rank < K ? 1 : 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < E; e += RX_TG) {
        if (sel[e] == 0) continue;
        uint pos = 0;
        for (uint j = 0; j < e; ++j) pos += sel[j];
        y[ulong(row) * K + pos] = e;
    }
}
RX_INSTANTIATE("moe_topk_f32", moe_topk, RxF32)
RX_INSTANTIATE("moe_topk_f16", moe_topk, RxF16)
RX_INSTANTIATE("moe_topk_bf16", moe_topk, RxBF16)

// ---- decode: one (token, slot) row per threadgroup row ------------------------------------

// Grid (ceil(N / 32), T * kk); 32 * nsg threads. The qmatvec schedule on the
// row's expert only.
template <typename T, uint BITS, uint GROUP>
[[kernel]] void gather_qmatvec(device const typename T::bits* A   [[buffer(0)]],
                               device const uint*             WQ  [[buffer(1)]],
                               device const typename T::bits* S   [[buffer(2)]],
                               device const typename T::bits* Bz  [[buffer(3)]],
                               device typename T::bits*       C   [[buffer(4)]],
                               constant RxGatherParams&       P   [[buffer(5)]],
                               device const uint*             idx [[buffer(6)]],
                               uint3 tg [[threadgroup_position_in_grid]],
                               uint3 lt [[thread_position_in_threadgroup]],
                               uint3 tpg [[threads_per_threadgroup]]) {
    threadgroup RxQmvSmem<typename T::bits> sm;
    const uint r = tg.y, t = r / P.kk, j = r % P.kk, n0 = tg.x * 32u;
    const uint e = idx[P.idx_off + r];
    if (e >= P.e) { // uniform over the threadgroup
        if (lt.x < 32u && n0 + lt.x < P.n) C[ulong(r) * P.n + n0 + lt.x] = T::store(as_type<float>(CANONICAL_NAN_F32));
        return;
    }
    const ulong wpr = P.k * BITS / 32u, gpr = P.k / GROUP, rows = ulong(e) * P.n;
    const long a_base = P.x_off + long(t) * P.x_ts + long(j) * P.x_js;
    rx_qmatvec_row<T, BITS, GROUP>(A, a_base, P.x_cs, WQ + rows * wpr, S + rows * gpr, Bz + rows * gpr, P.n, P.k, C, ulong(r) * P.n, n0, lt.x, tpg.x / 32u, sm);
}

// ---- prefill: rows bucketed by expert, then tiles per (expert, row block) ------------------

// Scratch layout (u32): [0] item count; items (expert, start, len) x max_items; order [R]
// (row ids grouped by expert, ascending within each); counts [E + 1] (bucket E: indices >= E).
// One threadgroup of RX_TG threads; deterministic (no atomics): thread b owns buckets b,
// b + RX_TG, ...; thread 0 writes the prefix and the items.
[[kernel]] void moe_bucket(device const uint* idx [[buffer(0)]],
                           device uint*       sc  [[buffer(1)]],
                           constant RxGatherParams& P [[buffer(2)]],
                           constant uint&     BM  [[buffer(3)]],
                           uint tid [[thread_position_in_threadgroup]]) {
    const uint R = P.t * P.kk, E = P.e;
    device uint* items = sc + 1;
    device uint* order = items + 3u * P.max_items;
    device uint* cnt = order + R;
    for (uint b = tid; b <= E; b += RX_TG) {
        uint c = 0;
        for (uint r = 0; r < R; ++r) c += min(idx[P.idx_off + r], E) == b ? 1u : 0u;
        cnt[b] = c;
    }
    threadgroup_barrier(mem_flags::mem_device);
    if (tid == 0) {
        uint off = 0, n = 0;
        for (uint b = 0; b <= E; ++b) {
            const uint c = cnt[b];
            for (uint s = 0; s < c; s += BM) {
                items[3u * n] = b;
                items[3u * n + 1u] = off + s;
                items[3u * n + 2u] = min(BM, c - s);
                ++n;
            }
            cnt[b] = off;
            off += c;
        }
        sc[0] = n;
    }
    threadgroup_barrier(mem_flags::mem_device);
    for (uint b = tid; b <= E; b += RX_TG) {
        uint p = cnt[b];
        for (uint r = 0; r < R; ++r) {
            if (min(idx[P.idx_off + r], E) == b) order[p++] = r;
        }
    }
}

// A tile loader over listed rows of x: local row x is x's row rows[x] = t * kk + j.
template <typename T, typename C, uint X>
struct RxGatherRowsTile {
    enum : uint { LD = X * C::BK / C::NT };
    device const typename T::bits* p;
    device const uint* rows;
    constant RxGatherParams& P;
    uint lim_mn;
    float r[LD];
    void fetch(uint mn0, uint k0, uint tid) thread {
        _Pragma("unroll") for (uint q = 0; q < LD; ++q) {
            const uint e = tid + q * C::NT, x = e / C::BK, kq = e % C::BK;
            const uint g = mn0 + x, gk = k0 + kq;
            float v = 0.0f;
            if (g < lim_mn && gk < P.k) {
                const uint rr = rows[g], t = rr / P.kk, j = rr % P.kk;
                v = T::load(p[P.x_off + long(t) * P.x_ts + long(j) * P.x_js + long(gk) * P.x_cs]);
            }
            r[q] = v;
        }
    }
    void commit(threadgroup float (*S)[X], uint tid) const thread {
        _Pragma("unroll") for (uint q = 0; q < LD; ++q) {
            const uint e = tid + q * C::NT;
            S[e % C::BK][e / C::BK] = r[q];
        }
    }
};

// Epilogue: local row r of the item is output row rows[r]; one rounding to T.
template <typename T>
struct RxGatherEpi {
    device typename T::bits* y;
    device const uint* rows;
    uint n;
    void operator()(uint r, uint c, float acc) const thread { y[ulong(rows[r]) * n + c] = T::store(acc); }
};

// The item of threadgroup row tg.y, or false if past the count. Rows of the invalid bucket
// (index >= E) are written as canonical NaN here.
template <typename T, typename C>
static inline bool rx_gather_item(device const uint* sc, constant RxGatherParams& P, device typename T::bits* Y,
                                  uint3 tg, uint3 lt, thread uint& e, thread device const uint*& rows, thread uint& len) {
    const uint it = tg.y;
    if (it >= sc[0]) return false;
    device const uint* items = sc + 1;
    e = items[3u * it];
    rows = items + 3u * P.max_items + items[3u * it + 1u];
    len = items[3u * it + 2u];
    if (e < P.e) return true;
    const uint tid = lt.y * C::WX + lt.x, col0 = tg.x * C::BN;
    for (uint q = tid; q < len * C::BN; q += C::NT) {
        const uint rl = q / C::BN, c = col0 + q % C::BN;
        if (c < P.n) Y[ulong(rows[rl]) * P.n + c] = T::store(as_type<float>(CANONICAL_NAN_F32));
    }
    return false;
}

// Grid (ceil(N / BN), max_items); WX x WY threads. Item = (expert, up to BM rows).
template <typename T, uint BITS, uint GROUP, typename C>
[[kernel]] void gather_qmatmul(device const typename T::bits* A  [[buffer(0)]],
                               device const uint*             WQ [[buffer(1)]],
                               device const typename T::bits* S  [[buffer(2)]],
                               device const typename T::bits* Bz [[buffer(3)]],
                               device typename T::bits*       Y  [[buffer(4)]],
                               constant RxGatherParams&       P  [[buffer(5)]],
                               device const uint*             sc [[buffer(7)]],
                               uint3 tg [[threadgroup_position_in_grid]],
                               uint3 lt [[thread_position_in_threadgroup]]) {
    threadgroup RxMmSmem<C> sm;
    uint e, len;
    device const uint* rows;
    if (!rx_gather_item<T, C>(sc, P, Y, tg, lt, e, rows, len)) return;
    const ulong wpr = P.k * BITS / 32u, gpr = P.k / GROUP, nr = ulong(e) * P.n;
    RxGatherRowsTile<T, C, C::BM> la{A, rows, P, len};
    RxQuantTile<T, C, BITS, GROUP> lb{WQ + nr * wpr, S + nr * gpr, Bz + nr * gpr, P.n, P.k};
    RxGatherEpi<T> epi{Y, rows, P.n};
    rx_mm_tiles<T, C, false, RX_QSEG>(la, lb, len, P.n, P.k, 0, tg.x * C::BN, lt, sm, epi);
}

// Dense experts: W any strided view (output-column stride w_ns, contraction stride w_ks, so
// the transposed product x @ W_e used by the backward pass is the same kernel).
template <typename T, typename C>
[[kernel]] void gather_matmul(device const typename T::bits* A  [[buffer(0)]],
                              device const typename T::bits* W  [[buffer(1)]],
                              device typename T::bits*       Y  [[buffer(4)]],
                              constant RxGatherParams&       P  [[buffer(5)]],
                              device const uint*             sc [[buffer(7)]],
                              uint3 tg [[threadgroup_position_in_grid]],
                              uint3 lt [[thread_position_in_threadgroup]]) {
    threadgroup RxMmSmem<C> sm;
    uint e, len;
    device const uint* rows;
    if (!rx_gather_item<T, C>(sc, P, Y, tg, lt, e, rows, len)) return;
    RxGatherRowsTile<T, C, C::BM> la{A, rows, P, len};
    RxStridedTile<T, C, C::BN> lb = rx_strided_tile<T, C, C::BN>(W, P.w_off + long(e) * P.w_es, P.w_ns, P.w_ks, P.n, P.k, true);
    RxGatherEpi<T> epi{Y, rows, P.n};
    rx_mm_tiles<T, C, false>(la, lb, len, P.n, P.k, 0, tg.x * C::BN, lt, sm, epi);
}

#define RX_INST_GATHER_Q(TN, T, BITS, GROUP)                                                              \
    RX_INSTANTIATE("gather_qmatvec" #BITS "_" #GROUP "_" #TN, gather_qmatvec, T, BITS, GROUP)             \
    RX_INSTANTIATE("gather_qmatmul" #BITS "_" #GROUP "_" #TN, gather_qmatmul, T, BITS, GROUP, RxMmBig)         \
    RX_INSTANTIATE("gather_qmatmul_small" #BITS "_" #GROUP "_" #TN, gather_qmatmul, T, BITS, GROUP, RxMmSmall)
#define RX_INST_GATHER(TN, T)                                    \
    RX_INSTANTIATE("gather_matmul_" #TN, gather_matmul, T, RxMmBig) \
    RX_INST_GATHER_Q(TN, T, 4, 32)                               \
    RX_INST_GATHER_Q(TN, T, 4, 64)                               \
    RX_INST_GATHER_Q(TN, T, 4, 128)                              \
    RX_INST_GATHER_Q(TN, T, 8, 32)                               \
    RX_INST_GATHER_Q(TN, T, 8, 64)                               \
    RX_INST_GATHER_Q(TN, T, 8, 128)

RX_INST_GATHER(f32, RxF32)
RX_INST_GATHER(f16, RxF16)
RX_INST_GATHER(bf16, RxBF16)

kernel void gather_params_size(device uint* y [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (i == 0) y[0] = uint(sizeof(RxGatherParams));
}
