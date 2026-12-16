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
    uint e, idx_off, max_items, aux; // aux: kernel-specific (the SwiGLU kernel: bits of -1.0)
};

// ---- top-k --------------------------------------------------------------------------------

constant constexpr uint RX_MOE_MAX_E = 4096;  // experts per row (threadgroup keys)

static inline uint rx_desc_key(float x) {
    return rx_sort_key(as_type<float>(as_type<uint>(x) ^ 0x80000000u)); // key of -x (sign flip)
}

// One threadgroup (RX_TG threads) per row: O(E log^2 E) bitonic sort of `(keys[e], e)` over
// `npow2 <= RX_MOE_MAX_E`, followed by ascending-index compaction via `rx_tg_excl_scan_u32`.
// Caller writes `keys[0..E)` before calling (no barrier required beforehand).
static inline void rx_topk_keys(threadgroup uint* keys, threadgroup ushort* idx, threadgroup uint* sg_sums,
                                uint E, uint K, uint tid, uint lane, uint sg, device uint* y) {
    if (E == 0u || K == 0u) return;
    if (K >= E) {
        for (uint e = tid; e < E; e += RX_TG) y[e] = e;
        return;
    }
    const uint npow2 = rx_next_pow2(E);
    for (uint e = tid; e < npow2; e += RX_TG) {
        if (e < E) {
            idx[e] = ushort(e);
        } else {
            keys[e] = 0xffffffffu;
            idx[e] = ushort(0xffffu);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    rx_bitonic_u32_u16(keys, idx, npow2, tid);
    for (uint e = tid; e < E; e += RX_TG) keys[e] = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = tid; r < K; r += RX_TG) keys[idx[r]] = 1u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint out_off = 0u;
    for (uint base = 0u; base < E; base += RX_TG) {
        const uint e = base + tid;
        const uint flag = e < E ? keys[e] : 0u;
        uint chunk_sum = 0u;
        const uint pos = rx_tg_excl_scan_u32(flag, lane, sg, sg_sums, chunk_sum);
        if (flag != 0u) y[out_off + pos] = e;
        out_off += chunk_sum;
    }
}

template <typename T>
[[kernel]] void moe_topk(device const typename T::bits* x [[buffer(0)]],
                         device uint*                   y [[buffer(1)]],
                         constant uint&                 E [[buffer(2)]],
                         constant uint&                 K [[buffer(3)]],
                         constant uint&             x_off [[buffer(4)]],
                         uint row  [[threadgroup_position_in_grid]],
                         uint tid  [[thread_position_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint sg   [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint keys[RX_MOE_MAX_E];
    threadgroup ushort idx[RX_MOE_MAX_E];
    threadgroup uint sg_sums[RX_TG / RX_SIMD];
    for (uint e = tid; e < E; e += RX_TG) keys[e] = rx_desc_key(T::load(x[x_off + ulong(row) * E + e]));
    rx_topk_keys(keys, idx, sg_sums, E, K, tid, lane, sg, y + ulong(row) * K);
}

// ---- fused routing (FP_CONTRACT.md "Mixture of experts", steps 2-4) -------------------------
// One threadgroup per row of router logits l [T, E] (T = the logits' dtype, row-major from
// x_off). p = softmax(f32(l)) with softmax_rows' exact ops (the same strided per-thread
// loops, the same max and sum trees, p_i = F32(exp(x_i - m) / s)), then
//  - moe_route_topk: idx = top_k(p, K) (moe_topk on p): U32 [T, K];
//  - moe_route_weights (inputs l and that idx): w_j = p[idx_j]; with `norm`,
//    s = F32(tree-sum of w) (sum_rows' tree) and w_j = F32(w_j / s); stored once as W.
// Equal bit for bit to the unfused ops (moe::route_ops): replaces 3-5 dispatches per layer.
template <typename T>
static inline void rx_route_softmax(device const typename T::bits* xr, uint E, uint t, uint lane, uint sg,
                                    threadgroup float* partial, thread float& m, thread float& s) {
    m = -INFINITY;
    for (uint i = t; i < E; i += RX_TG) m = rx_max(m, rx_flush(T::load(xr[i])));
    m = rx_tg_max(m, partial, lane, sg);
    s = 0.0f;
    for (uint i = t; i < E; i += RX_TG) s = s + rx_exp(T::load(xr[i]) - m);
    s = rx_tg_sum(s, partial, lane, sg);
}

template <typename T>
[[kernel]] void moe_route_topk(device const typename T::bits* x [[buffer(0)]],
                               device uint*                   y [[buffer(1)]],
                               constant uint&                 E [[buffer(2)]],
                               constant uint&                 K [[buffer(3)]],
                               constant uint&             x_off [[buffer(4)]],
                               uint row  [[threadgroup_position_in_grid]],
                               uint tid  [[thread_position_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg   [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partial[RX_TG / RX_SIMD];
    threadgroup uint keys[RX_MOE_MAX_E];
    threadgroup ushort idx[RX_MOE_MAX_E];
    threadgroup uint sg_sums[RX_TG / RX_SIMD];
    device const typename T::bits* xr = x + x_off + ulong(row) * E;
    float m, s;
    rx_route_softmax<T>(xr, E, tid, lane, sg, partial, m, s);
    for (uint e = tid; e < E; e += RX_TG) keys[e] = rx_desc_key(RxF32::load(RxF32::store(rx_exp(T::load(xr[e]) - m) / s)));
    rx_topk_keys(keys, idx, sg_sums, E, K, tid, lane, sg, y + ulong(row) * K);
}

template <typename T, typename W>
[[kernel]] void moe_route_weights(device const typename T::bits* x    [[buffer(0)]],
                                  device const uint*             idx  [[buffer(1)]],
                                  device typename W::bits*       y    [[buffer(2)]],
                                  constant uint&                 E    [[buffer(3)]],
                                  constant uint&                 K    [[buffer(4)]],
                                  constant uint&             x_off    [[buffer(5)]],
                                  constant uint&              norm    [[buffer(6)]],
                                  uint row  [[threadgroup_position_in_grid]],
                                  uint tid  [[thread_position_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint sg   [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partial[RX_TG / RX_SIMD];
    device const typename T::bits* xr = x + x_off + ulong(row) * E;
    device const uint* ir = idx + ulong(row) * K;
    float m, s;
    rx_route_softmax<T>(xr, E, tid, lane, sg, partial, m, s);
    float sw = 1.0f;
    if (norm != 0u) { // uniform
        float acc = 0.0f;
        for (uint j = tid; j < K; j += RX_TG) acc = acc + RxF32::load(RxF32::store(rx_exp(T::load(xr[ir[j]]) - m) / s));
        sw = RxF32::load(RxF32::store(rx_tg_sum(acc, partial, lane, sg)));
    }
    for (uint j = tid; j < K; j += RX_TG) {
        const float p = RxF32::load(RxF32::store(rx_exp(T::load(xr[ir[j]]) - m) / s));
        y[ulong(row) * K + j] = W::store(norm != 0u ? RxF32::load(RxF32::store(p / sw)) : p);
    }
}

#define RX_INST_ROUTE(TN, T)                                                          \
    RX_INSTANTIATE("moe_route_topk_" #TN, moe_route_topk, T)                          \
    RX_INSTANTIATE("moe_route_weights_" #TN "_f32", moe_route_weights, T, RxF32)      \
    RX_INSTANTIATE("moe_route_weights_" #TN "_f16", moe_route_weights, T, RxF16)      \
    RX_INSTANTIATE("moe_route_weights_" #TN "_bf16", moe_route_weights, T, RxBF16)
RX_INST_ROUTE(f32, RxF32)
RX_INST_ROUTE(f16, RxF16)
RX_INST_ROUTE(bf16, RxBF16)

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

// Decode gate + up + SwiGLU of an MLX-affine quantised MoE layer in one dispatch: grid
// (ceil(N / 32), T * kk); 32 * nsg threads. Mirrors `gather_gguf_qmatvec_swiglu`: stages x once,
// runs both `RxQmvAffine` folds through `rx_qmv_rows`, rounds each to T, then applies
// `rx_swiglu_f32` and rounds to T (bit-identical to `swiglu(gather_qmatvec(gate), gather_qmatvec(up))`).
template <typename T, uint BITS, uint GROUP>
[[kernel]] void gather_qmatvec_swiglu(device const typename T::bits* A   [[buffer(0)]],
                                      device const uint*             GW  [[buffer(1)]],
                                      device const typename T::bits* GS  [[buffer(2)]],
                                      device const typename T::bits* GB  [[buffer(3)]],
                                      device typename T::bits*       C   [[buffer(4)]],
                                      constant RxGatherParams&       P   [[buffer(5)]],
                                      device const uint*             idx [[buffer(6)]],
                                      device const uint*             UW  [[buffer(7)]],
                                      device const typename T::bits* US  [[buffer(8)]],
                                      device const typename T::bits* UB  [[buffer(9)]],
                                      uint3 tg [[threadgroup_position_in_grid]],
                                      uint3 lt [[thread_position_in_threadgroup]],
                                      uint3 tpg [[threads_per_threadgroup]]) {
    threadgroup RxQmvSmem<typename T::bits> sm;
    const uint r = tg.y, t = r / P.kk, j = r % P.kk, n0 = tg.x * 32u;
    const uint e = idx[P.idx_off + r];
    const bool out = lt.x < 32u && n0 + lt.x < P.n;
    if (e >= P.e) { // uniform over the threadgroup: swiglu(NaN, NaN) is the canonical NaN
        if (out) C[ulong(r) * P.n + n0 + lt.x] = T::store(as_type<float>(CANONICAL_NAN_F32));
        return;
    }
    const ulong wpr = P.k * BITS / 32u, gpr = P.k / GROUP, rows = ulong(e) * P.n;
    const long a_base = P.x_off + long(t) * P.x_ts + long(j) * P.x_js;
    const RxQmvAffine<T, BITS, GROUP> src[2] = {
        {GW + rows * wpr, GS + rows * gpr, GB + rows * gpr, P.k},
        {UW + rows * wpr, US + rows * gpr, UB + rows * gpr, P.k},
    };
    float tot[2];
    rx_qmv_rows<T, RxQmvAffine<T, BITS, GROUP>, 2>(A, a_base, P.x_cs, src, P.n, P.k, n0, lt.x, tpg.x / 32u, sm, tot);
    if (out) C[ulong(r) * P.n + n0 + lt.x] = T::store(rx_swiglu_f32(T::load(T::store(tot[0])), T::load(T::store(tot[1])), as_type<float>(P.aux)));
}

// ---- prefill: rows bucketed by expert, then tiles per (expert, row block) ------------------

// Scratch layout (u32): [0] item count; items (expert, start, len) x max_items; order [R]
// (row ids grouped by expert, ascending within each); counts [E + 1] (bucket E: indices >= E);
// then RX_TG / 32 per-simdgroup histograms [E + 1] (working space). One threadgroup of RX_TG
// threads; deterministic, no atomics. Simdgroup s owns the s-th contiguous range of rows and
// walks it 32 rows at a time: a lane's rank among the step's lanes with the same bucket comes
// from 32 shuffles, and only the last such lane adds to the bucket's count, so every count and
// position is a plain sum. Then a prefix over the simdgroups per bucket, thread 0 writes the
// bucket starts and the items, and each simdgroup places its rows in order. (M3 Ultra,
// Qwen3-30B-A3B prefill, 128 experts: the previous one-thread-per-bucket scan over every row
// took 0.72 ms per gathered matmul at 512 tokens and 2.9 ms at 2048: 13-14 % of prefill.)
static inline void rx_bucket_step(uint b, uint lane, thread uint& before, thread uint& same) {
    before = 0;
    same = 0;
    for (ushort j = 0; j < RX_SIMD; ++j) {
        if (simd_shuffle(b, j) == b) {
            ++same;
            before += j < lane ? 1u : 0u;
        }
    }
}

[[kernel]] void moe_bucket(device const uint* idx [[buffer(0)]],
                           device uint*       sc  [[buffer(1)]],
                           constant RxGatherParams& P [[buffer(2)]],
                           constant uint&     BM  [[buffer(3)]],
                           constant uint4&    gx  [[buffer(4)]],
                           uint tid  [[thread_position_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint sg   [[simdgroup_index_in_threadgroup]]) {
    const uint R = P.t * P.kk, E = P.e, NB = E + 1u, NSG = RX_TG / RX_SIMD;
    device uint* items = sc + 1;
    device uint* order = items + 3u * P.max_items;
    device uint* cnt = order + R;
    device uint* hist = cnt + NB + sg * NB; // this simdgroup's counts, then its running starts
    device uint* ind = cnt + NB * (1u + NSG); // 4 x MTLDispatchThreadgroupsIndirectArguments
    const uint span = (R + NSG - 1u) / NSG, lo = min(sg * span, R), hi = min(lo + span, R);
    for (uint b = lane; b < NB; b += RX_SIMD) hist[b] = 0;
    simdgroup_barrier(mem_flags::mem_device);
    for (uint r0 = lo; r0 < hi; r0 += RX_SIMD) {
        const uint r = r0 + lane;
        const uint b = r < hi ? min(idx[P.idx_off + r], E) : 0xffffffffu;
        uint before, same;
        rx_bucket_step(b, lane, before, same);
        if (r < hi && before + 1u == same) hist[b] += same;
        simdgroup_barrier(mem_flags::mem_device);
    }
    threadgroup_barrier(mem_flags::mem_device);
    for (uint b = tid; b < NB; b += RX_TG) { // exclusive prefix over the simdgroups
        uint c = 0;
        for (uint s = 0; s < NSG; ++s) {
            const uint v = cnt[NB + s * NB + b];
            cnt[NB + s * NB + b] = c;
            c += v;
        }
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
        for (uint j = 0; j < 4u; ++j) {
            ind[3u * j + 0u] = gx[j];
            ind[3u * j + 1u] = n;
            ind[3u * j + 2u] = 1u;
        }
    }
    threadgroup_barrier(mem_flags::mem_device);
    for (uint r0 = lo; r0 < hi; r0 += RX_SIMD) {
        const uint r = r0 + lane;
        const uint b = r < hi ? min(idx[P.idx_off + r], E) : 0xffffffffu;
        uint before, same;
        rx_bucket_step(b, lane, before, same);
        if (r < hi) order[cnt[b] + hist[b] + before] = r;
        simdgroup_barrier(mem_flags::mem_device);
        if (r < hi && before + 1u == same) hist[b] += same;
        simdgroup_barrier(mem_flags::mem_device);
    }
}

// A tile loader over listed rows of x: local row x is x's row rows[x] = t * kk + j.
// When `x` is 4-element aligned along unit-stride K (`x_cs == 1` and `4 | x_off, x_ts, x_js, K`),
// each thread stages 4 consecutive K elements per load via one vector `V4` read and one `rows[g]`
// lookup + integer division instead of four.
template <typename T, typename C, uint X>
struct RxGatherRowsTile {
    enum : uint { LD = X * C::BK / C::NT, LDV = LD / 4 };
    static_assert(LD % 4 == 0 && C::BK % 4 == 0, "vector row gather needs 4 | LD, BK");
    typedef vec<typename T::bits, 4> V4;
    device const typename T::bits* p;
    device const uint* rows;
    constant RxGatherParams& P;
    uint lim_mn;
    float r[LD];
    inline bool is_vec() const thread {
        return P.x_cs == 1 && (((ulong(P.x_off) | ulong(P.x_ts) | ulong(P.x_js)) & 3ul) == 0ul) && ((P.k & 3u) == 0u);
    }
    void fetch(uint mn0, uint k0, uint tid) thread {
        if (is_vec()) {
            _Pragma("unroll") for (uint q = 0; q < LDV; ++q) {
                const uint c = tid + q * C::NT, x = c / (C::BK / 4), kq = (c % (C::BK / 4)) * 4;
                const uint g = mn0 + x, gk = k0 + kq;
                if (g < lim_mn && gk < P.k) {
                    const uint rr = rows[g], t = rr / P.kk, j = rr % P.kk;
                    const V4 v = *(device const V4*)(p + P.x_off + long(t) * P.x_ts + long(j) * P.x_js + long(gk));
                    _Pragma("unroll") for (uint i = 0; i < 4; ++i) r[4 * q + i] = T::load(v[i]);
                } else {
                    _Pragma("unroll") for (uint i = 0; i < 4; ++i) r[4 * q + i] = 0.0f;
                }
            }
        } else {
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
    }
    void commit(threadgroup float (*S)[X], uint tid) const thread {
        if (is_vec()) {
            _Pragma("unroll") for (uint q = 0; q < LDV; ++q) {
                const uint c = tid + q * C::NT, x = c / (C::BK / 4), kq = (c % (C::BK / 4)) * 4;
                _Pragma("unroll") for (uint i = 0; i < 4; ++i) S[kq + i][x] = r[4 * q + i];
            }
        } else {
            _Pragma("unroll") for (uint q = 0; q < LD; ++q) {
                const uint e = tid + q * C::NT;
                S[e % C::BK][e / C::BK] = r[q];
            }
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
template <typename T, uint BITS, uint GROUP, typename C, bool PF = false>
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
    rx_mm_tiles<T, C, PF, RX_QSEG>(la, lb, len, P.n, P.k, 0, tg.x * C::BN, lt, sm, epi);
}

// Transposed gathered MLX-quantised experts (`dx[r] = g[r] @ dequantize(W[idx[r]])`, SEG = 0):
// P.n = K_w (output columns), P.k = N_w (contraction length).
template <typename T, uint BITS, uint GROUP, typename C>
[[kernel]] void gather_qmatmul_t(device const typename T::bits* A  [[buffer(0)]],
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
    const uint n_rows = P.k, k_cols = P.n;
    const ulong wpr = k_cols * BITS / 32u, gpr = k_cols / GROUP, nr = ulong(e) * n_rows;
    RxGatherRowsTile<T, C, C::BM> la{A, rows, P, len};
    RxQuantTileT<T, C, BITS, GROUP> lb{WQ + nr * wpr, S + nr * gpr, Bz + nr * gpr, n_rows, k_cols};
    RxGatherEpi<T> epi{Y, rows, k_cols};
    rx_mm_tiles<T, C, false, 0>(la, lb, len, k_cols, n_rows, 0, tg.x * C::BN, lt, sm, epi);
}

// Dense experts: W any strided view (output-column stride w_ns, contraction stride w_ks, so
// the transposed product x @ W_e used by the backward pass is the same kernel).
// Decode / small-row (`rows <= GATHER_QMV_MAX_ROWS`) uses `gather_matvec1` / `gather_matvec1n`
// (exact SEG=0 single FMA chain from +0.0f, zero `moe_bucket` launch, 100% live tile utilization).
template <typename T, typename Cf, typename Out = T>
[[kernel]] void gather_matvec(device const typename T::bits* A   [[buffer(0)]],
                              device const typename T::bits* W   [[buffer(1)]],
                              device typename Out::bits*     Y   [[buffer(4)]],
                              constant RxGatherParams&       P   [[buffer(5)]],
                              device const uint*             idx [[buffer(6)]],
                              uint3 tg [[threadgroup_position_in_grid]],
                              uint3 lt [[thread_position_in_threadgroup]]) {
    threadgroup RxMvSmem<Cf> sm;
    const uint r = tg.y, t = r / P.kk, j = r % P.kk, n0 = tg.x * Cf::C;
    const uint e = idx[P.idx_off + r];
    if (e >= P.e) {
        if (lt.x < Cf::C && n0 + lt.x < P.n) Y[ulong(r) * P.n + n0 + lt.x] = Out::store(as_type<float>(CANONICAL_NAN_F32));
        return;
    }
    RxMatmulParams mp;
    mp.a_rs = 0; mp.a_cs = P.x_cs; mp.a_bs = 0;
    mp.a_off = P.x_off + long(t) * P.x_ts + long(j) * P.x_js;
    mp.b_rs = P.w_ks; mp.b_cs = P.w_ns; mp.b_bs = 0;
    mp.b_off = P.w_off + long(e) * P.w_es;
    mp.m = 1u; mp.n = P.n; mp.k = P.k; mp.batch = 1u;
    const RxMvBufSrc<T> asrc{A};
    const RxStoreEpi<Out> epi{Y + ulong(r) * P.n};
    rx_matvec_body_cfg<T, Cf, RxMvBufSrc<T>, RxStoreEpi<Out>, Out>(asrc, W, mp, uint3(tg.x, 0u, 0u), lt, sm, epi);
}

template <typename T, typename C, bool PF = false, typename Out = T>
[[kernel]] void gather_matmul(device const typename T::bits* A  [[buffer(0)]],
                              device const typename T::bits* W  [[buffer(1)]],
                              device typename Out::bits*     Y  [[buffer(4)]],
                              constant RxGatherParams&       P  [[buffer(5)]],
                              device const uint*             sc [[buffer(7)]],
                              uint3 tg [[threadgroup_position_in_grid]],
                              uint3 lt [[thread_position_in_threadgroup]]) {
    threadgroup RxMmSmem<C> sm;
    uint e, len;
    device const uint* rows;
    if (!rx_gather_item<Out, C>(sc, P, Y, tg, lt, e, rows, len)) return;
    RxGatherRowsTile<T, C, C::BM> la{A, rows, P, len};
    RxStridedTile<T, C, C::BN> lb = rx_strided_tile<T, C, C::BN>(W, P.w_off + long(e) * P.w_es, P.w_ns, P.w_ks, P.n, P.k, true);
    RxGatherEpi<Out> epi{Y, rows, P.n};
    rx_mm_tiles<T, C, PF>(la, lb, len, P.n, P.k, 0, tg.x * C::BN, lt, sm, epi);
}

RX_INSTANTIATE("gather_matvec1_f32", gather_matvec, RxF32, RxMv<RxF32, 1>)
RX_INSTANTIATE("gather_matvec1_f16", gather_matvec, RxF16, RxMv<RxF16, 1>)
RX_INSTANTIATE("gather_matvec1_bf16", gather_matvec, RxBF16, RxMv<RxBF16, 1>)
RX_INSTANTIATE("gather_matvec1_f16_f32", gather_matvec, RxF16, RxMv<RxF16, 1>, RxF32)
RX_INSTANTIATE("gather_matvec1_bf16_f32", gather_matvec, RxBF16, RxMv<RxBF16, 1>, RxF32)
RX_INSTANTIATE("gather_matvec1n_f32", gather_matvec, RxF32, RxMvCfg<RxF32, 8, 1024, 256, 1>)
RX_INSTANTIATE("gather_matvec1n_f16", gather_matvec, RxF16, RxMvCfg<RxF16, 8, 1024, 256, 1>)
RX_INSTANTIATE("gather_matvec1n_bf16", gather_matvec, RxBF16, RxMvCfg<RxBF16, 8, 1024, 256, 1>)
RX_INSTANTIATE("gather_matvec1n_f16_f32", gather_matvec, RxF16, RxMvCfg<RxF16, 8, 1024, 256, 1>, RxF32)
RX_INSTANTIATE("gather_matvec1n_bf16_f32", gather_matvec, RxBF16, RxMvCfg<RxBF16, 8, 1024, 256, 1>, RxF32)
RX_INSTANTIATE("gather_matmul_f16_f32", gather_matmul, RxF16, RxMmBig, false, RxF32)
RX_INSTANTIATE("gather_matmul_bf16_f32", gather_matmul, RxBF16, RxMmBig, false, RxF32)
RX_INSTANTIATE("gather_matmul_small_f16_f32", gather_matmul, RxF16, RxMmSmall, true, RxF32)
RX_INSTANTIATE("gather_matmul_small_bf16_f32", gather_matmul, RxBF16, RxMmSmall, true, RxF32)

// Opt-in segmented split-K dense experts (docs/FP_CONTRACT_DENSE_SPLIT_K.md): decode
// (`gather_seg_matvec`, T * kk <= GATHER_QMV_MAX_ROWS) and bucketed prefill (`gather_seg_matmul`).
template <typename T, typename Out = T>
[[kernel]] void gather_seg_matvec(device const typename T::bits* A   [[buffer(0)]],
                                  device const typename T::bits* W   [[buffer(1)]],
                                  device typename Out::bits*     C   [[buffer(4)]],
                                  constant RxGatherParams&       P   [[buffer(5)]],
                                  device const uint*             idx [[buffer(6)]],
                                  uint3 tg [[threadgroup_position_in_grid]],
                                  uint3 lt [[thread_position_in_threadgroup]]) {
    threadgroup RxSegMatvecSmem<T, 1> sm;
    const uint r = tg.y, t = r / P.kk, j = r % P.kk, n0 = tg.x * RX_SEG_MV_COLS;
    const uint e = idx[P.idx_off + r];
    if (e >= P.e) {
        if (lt.x < RX_SEG_MV_COLS && n0 + lt.x < P.n) C[ulong(r) * P.n + n0 + lt.x] = Out::store(as_type<float>(CANONICAL_NAN_F32));
        return;
    }
    const RxMvBufSrc<T> asrc{A};
    const RxStoreEpi<Out> epi{C};
    const long a0 = P.x_off + long(t) * P.x_ts + long(j) * P.x_js;
    const long boff = P.w_off + long(e) * P.w_es;
    rx_seg_matvec_body_cfg<T, 1, RxMvBufSrc<T>, RxStoreEpi<Out>, Out>(
        asrc, a0, 0, P.x_cs, W, boff, P.w_ns, P.w_ks, 1u, P.n, P.k, n0, ulong(r) * P.n, lt.x, false, sm, epi);
}

template <typename T, typename C, bool PF = false, typename Out = T>
[[kernel]] void gather_seg_matmul(device const typename T::bits* A  [[buffer(0)]],
                                  device const typename T::bits* W  [[buffer(1)]],
                                  device typename Out::bits*     Y  [[buffer(4)]],
                                  constant RxGatherParams&       P  [[buffer(5)]],
                                  device const uint*             sc [[buffer(7)]],
                                  uint3 tg [[threadgroup_position_in_grid]],
                                  uint3 lt [[thread_position_in_threadgroup]]) {
    threadgroup RxMmSmem<C> sm;
    uint e, len;
    device const uint* rows;
    if (!rx_gather_item<Out, C>(sc, P, Y, tg, lt, e, rows, len)) return;
    RxGatherRowsTile<T, C, C::BM> la{A, rows, P, len};
    RxStridedTile<T, C, C::BN> lb = rx_strided_tile<T, C, C::BN>(W, P.w_off + long(e) * P.w_es, P.w_ns, P.w_ks, P.n, P.k, true);
    RxGatherEpi<Out> epi{Y, rows, P.n};
    rx_mm_tiles<T, C, PF, RX_QSEG>(la, lb, len, P.n, P.k, 0, tg.x * C::BN, lt, sm, epi);
}

RX_INSTANTIATE("gather_seg_matvec_f32", gather_seg_matvec, RxF32)
RX_INSTANTIATE("gather_seg_matvec_f16", gather_seg_matvec, RxF16)
RX_INSTANTIATE("gather_seg_matvec_bf16", gather_seg_matvec, RxBF16)
RX_INSTANTIATE("gather_seg_matvec_f16_f32", gather_seg_matvec, RxF16, RxF32)
RX_INSTANTIATE("gather_seg_matvec_bf16_f32", gather_seg_matvec, RxBF16, RxF32)
RX_INSTANTIATE("gather_seg_matmul_f32", gather_seg_matmul, RxF32, RxMmSeg64, false)
RX_INSTANTIATE("gather_seg_matmul_f16", gather_seg_matmul, RxF16, RxMmSeg64, false)
RX_INSTANTIATE("gather_seg_matmul_bf16", gather_seg_matmul, RxBF16, RxMmSeg64, false)
RX_INSTANTIATE("gather_seg_matmul_f16_f32", gather_seg_matmul, RxF16, RxMmSeg64, false, RxF32)
RX_INSTANTIATE("gather_seg_matmul_bf16_f32", gather_seg_matmul, RxBF16, RxMmSeg64, false, RxF32)
RX_INSTANTIATE("gather_seg_matmul_small_f32", gather_seg_matmul, RxF32, RxMmSmall, true)
RX_INSTANTIATE("gather_seg_matmul_small_f16", gather_seg_matmul, RxF16, RxMmSmall, true)
RX_INSTANTIATE("gather_seg_matmul_small_bf16", gather_seg_matmul, RxBF16, RxMmSmall, true)
RX_INSTANTIATE("gather_seg_matmul_small_f16_f32", gather_seg_matmul, RxF16, RxMmSmall, true, RxF32)
RX_INSTANTIATE("gather_seg_matmul_small_bf16_f32", gather_seg_matmul, RxBF16, RxMmSmall, true, RxF32)

#define RX_INST_GATHER_Q(TN, T, BITS, GROUP)                                                                        \
    RX_INSTANTIATE("gather_qmatvec" #BITS "_" #GROUP "_" #TN, gather_qmatvec, T, BITS, GROUP)                       \
    RX_INSTANTIATE("gather_qmatvec_swiglu" #BITS "_" #GROUP "_" #TN, gather_qmatvec_swiglu, T, BITS, GROUP)         \
    RX_INSTANTIATE("gather_qmatmul" #BITS "_" #GROUP "_" #TN, gather_qmatmul, T, BITS, GROUP, RxMmSeg64, false)     \
    RX_INSTANTIATE("gather_qmatmul_small" #BITS "_" #GROUP "_" #TN, gather_qmatmul, T, BITS, GROUP, RxMmSmall, false) \
    RX_INSTANTIATE("gather_qmatmul_t" #BITS "_" #GROUP "_" #TN, gather_qmatmul_t, T, BITS, GROUP, RxMmBig)          \
    RX_INSTANTIATE("gather_qmatmul_t_small" #BITS "_" #GROUP "_" #TN, gather_qmatmul_t, T, BITS, GROUP, RxMmSmall)
#define RX_INST_GATHER(TN, T)                                                 \
    RX_INSTANTIATE("gather_matmul_" #TN, gather_matmul, T, RxMmBig, false)    \
    RX_INSTANTIATE("gather_matmul_small_" #TN, gather_matmul, T, RxMmSmall, true) \
    RX_INST_GATHER_Q(TN, T, 4, 32)                                            \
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
