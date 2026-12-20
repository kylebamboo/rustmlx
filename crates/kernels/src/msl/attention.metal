// Fused scaled dot-product attention. Twin of crates/reference/src/attention.rs: equal, op for
// op, to softmax((q @ k^T) * scale + mask) @ v built from the unfused kernels, including
// the dtype rounding of every intermediate (R = T::load(T::store(.))).
// One threadgroup (256 threads) per query row; q/o row-major [B, H, Tq, D]; k/v [B, Hkv, Tk, D]
// with rows contiguous and heads kv_hs elements apart (views of a cache buffer); D <= 512.
// KV: the storage type of K and V (T, or f16/bf16 under f32 T: a 16-bit KV cache store,
// docs/FP_CONTRACT_KV_DTYPE.md), widened exactly by KV::load where T would load them.
// Three passes over keys (max, sum, output) recompute scores: same inputs and ops -> same
// bits, so there is no context-length limit from threadgroup memory.

// Must match `kernels::AttnParams::to_bytes`.
#define RX_ATTN_MAX_D 512u
struct RxAttnParams {
    uint b, h, hkv, tq, tk, d, offset, window, masked;
    float scale; // already rounded to the dtype on the host
    uint kv_hs;  // elements between KV heads (>= tk * d: K/V may be views of a cache buffer)
};

template <typename T>
static inline float rx_round(float x) { return T::load(T::store(x)); }

static inline bool rx_attn_visible(uint i, uint j, constant RxAttnParams& P) {
    if (P.masked == 1u) {
        uint pos = P.offset + i;
        return j <= pos && (P.window == 0u || pos - j < P.window);
    }
    // P.masked == 2u: symmetric bidirectional sliding window |i - j| <= P.window
    uint dist = (i >= j) ? (i - j) : (j - i);
    return dist <= P.window;
}

template <typename T, typename KV>
static inline float rx_attn_score(device const typename T::bits* q, device const typename KV::bits* k,
                                  uint j, uint i, constant RxAttnParams& P) {
    float acc = 0.0f;
    for (uint dd = 0; dd < P.d; ++dd) acc = fma(T::load(q[dd]), KV::load(k[ulong(j) * P.d + dd]), acc);
    float s = rx_round<T>(acc);
    s = rx_round<T>(s * P.scale);
    if (P.masked != 0u) {
        bool vis = rx_attn_visible(i, j, P);
        s = rx_round<T>(s + (vis ? 0.0f : -INFINITY));
    }
    return s;
}

template <typename T, typename KV>
[[kernel]] void attention(device const typename T::bits* Q [[buffer(0)]],
                          device const typename KV::bits* K [[buffer(1)]],
                          device const typename KV::bits* V [[buffer(2)]],
                          device typename T::bits*       O [[buffer(3)]],
                          constant RxAttnParams&         P [[buffer(4)]],
                          uint row  [[threadgroup_position_in_grid]],
                          uint t    [[thread_position_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint sg   [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partial[RX_TG / RX_SIMD];
    threadgroup float pblk[RX_TG];
    const uint i = row % P.tq;
    const uint h = (row / P.tq) % P.h;
    const uint b = row / (P.tq * P.h);
    const uint hk = h / (P.h / P.hkv);
    device const typename T::bits* q = Q + ulong(row) * P.d;
    device const typename KV::bits* k = K + (ulong(b) * P.hkv + hk) * ulong(P.kv_hs);
    device const typename KV::bits* v = V + (ulong(b) * P.hkv + hk) * ulong(P.kv_hs);

    float m = -INFINITY;
    for (uint j = t; j < P.tk; j += RX_TG) m = rx_max(m, rx_flush(rx_attn_score<T, KV>(q, k, j, i, P)));
    m = rx_tg_max(m, partial, lane, sg);

    float s = 0.0f;
    for (uint j = t; j < P.tk; j += RX_TG) s = s + rx_exp(rx_attn_score<T, KV>(q, k, j, i, P) - m);
    s = rx_tg_sum(s, partial, lane, sg);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint j0 = 0; j0 < P.tk; j0 += RX_TG) {
        uint j = j0 + t;
        pblk[t] = j < P.tk ? rx_round<T>(rx_exp(rx_attn_score<T, KV>(q, k, j, i, P) - m) / s) : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint jmax = min(RX_TG, P.tk - j0); // never fma against padding
        if (t < P.d) {
            for (uint jj = 0; jj < jmax; ++jj) acc0 = fma(pblk[jj], KV::load(v[ulong(j0 + jj) * P.d + t]), acc0);
        }
        if (t + RX_TG < P.d) {
            for (uint jj = 0; jj < jmax; ++jj) acc1 = fma(pblk[jj], KV::load(v[ulong(j0 + jj) * P.d + t + RX_TG]), acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (t < P.d) O[ulong(row) * P.d + t] = T::store(acc0);
    if (t + RX_TG < P.d) O[ulong(row) * P.d + t + RX_TG] = T::store(acc1);
}

RX_INSTANTIATE("attention_f32", attention, RxF32, RxF32)
RX_INSTANTIATE("attention_f16", attention, RxF16, RxF16)
RX_INSTANTIATE("attention_bf16", attention, RxBF16, RxBF16)
RX_INSTANTIATE("attention_f32_kvf16", attention, RxF32, RxF16)
RX_INSTANTIATE("attention_f32_kvbf16", attention, RxF32, RxBF16)

// ---------------------------------------------------------------------------------------
// Decode schedule (few query rows): the same computation as `attention` in three stages,
// with the dtype-rounded scores and probabilities stored as dtype bits in a scratch
// buffer [rows, Tk]. Storing an already-rounded value is exact, and every stage repeats
// the fused kernel's ops in the same order, so the result is bit-identical; only the
// parallelism differs: scores use rows * Tk threads instead of one threadgroup per row,
// and P @ V one serial chain per output element.
// Row passes: a dispatch covers rows r0 .. r0 + n (row = (b * H + h) * Tq + i), scratch row
// r - r0, so the scratch stays under the decode cap (docs/FP_CONTRACT_ATTENTION_SCRATCH.md).
// Rows never interact, so the passes change no bit; a row past the cap runs `attention`.

// Stage 1: S[row, j] = score (the full rounding sequence of rx_attn_score). One thread per
// (key, query row): Tk * rows-way parallel. (Sharing each key across a GQA group's rows in
// one thread was measured slower: parallelism matters more than the repeated reads, which
// the cache absorbs.) Grid (Tk, rows).
template <typename T, typename KV>
[[kernel]] void attn_scores(device const typename T::bits* Q [[buffer(0)]],
                            device const typename KV::bits* K [[buffer(1)]],
                            device typename T::bits*       S [[buffer(2)]],
                            constant RxAttnParams&         P [[buffer(3)]],
                            constant uint&                r0 [[buffer(4)]],
                            uint3 gid [[thread_position_in_grid]],
                            uint3 lt  [[thread_position_in_threadgroup]],
                            uint3 tpg [[threads_per_threadgroup]]) {
    threadgroup typename T::bits qs[RX_ATTN_MAX_D];
    const uint j = gid.x, row = r0 + gid.y;
    for (uint dd = lt.x; dd < P.d; dd += tpg.x) qs[dd] = Q[ulong(row) * P.d + dd];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (j >= P.tk) return;
    const uint i = row % P.tq, h = (row / P.tq) % P.h, b = row / (P.tq * P.h);
    const uint hk = h / (P.h / P.hkv);
    device const typename KV::bits* k = K + (ulong(b) * P.hkv + hk) * ulong(P.kv_hs) + ulong(j) * P.d;
    float acc = 0.0f;
    for (uint dd = 0; dd < P.d; ++dd) acc = fma(T::load(qs[dd]), KV::load(k[dd]), acc);
    float s = rx_round<T>(acc);
    s = rx_round<T>(s * P.scale);
    if (P.masked != 0u) {
        bool vis = rx_attn_visible(i, j, P);
        s = rx_round<T>(s + (vis ? 0.0f : -INFINITY));
    }
    S[ulong(gid.y) * P.tk + j] = T::store(s);
}

// Stage 2: per row, the fused kernel's max and sum (same per-thread strided order, same
// tree), then S[row, j] <- R(exp(s - m) / sum) in place. One threadgroup (RX_TG) per row.
// KV (here and in attn_softmax_mm) is unused: one pipeline name per (T, KV) for every stage.
template <typename T, typename KV>
[[kernel]] void attn_softmax(device typename T::bits* S [[buffer(0)]],
                             constant RxAttnParams&   P [[buffer(1)]],
                             uint row  [[threadgroup_position_in_grid]],
                             uint t    [[thread_position_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint sg   [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partial[RX_TG / RX_SIMD];
    device typename T::bits* s_row = S + ulong(row) * P.tk;
    float m = -INFINITY;
    for (uint j = t; j < P.tk; j += RX_TG) m = rx_max(m, rx_flush(T::load(s_row[j])));
    m = rx_tg_max(m, partial, lane, sg);
    float s = 0.0f;
    for (uint j = t; j < P.tk; j += RX_TG) s = s + rx_exp(T::load(s_row[j]) - m);
    s = rx_tg_sum(s, partial, lane, sg);
    for (uint j = t; j < P.tk; j += RX_TG) s_row[j] = T::store(rx_exp(T::load(s_row[j]) - m) / s);
}

// Stage 3: O[row, dd] = chain over j of fma(p_j, v[j, dd], acc), j order as in the fused
// kernel. One thread per (row, dd). Few rows means few chains, each Tk long and bound by
// memory round trips, so each step issues RX_PV_U key loads before the FMAs that use them.
// Grid (d, rows).
#define RX_PV_U 32 // measured on M3 Ultra: 16 / 32 / 64 -> 536 / 473 / 1330 us at 8k keys (64 spills)
template <typename T, typename KV>
[[kernel]] void attn_pv(device const typename T::bits* S [[buffer(0)]],
                        device const typename KV::bits* V [[buffer(1)]],
                        device typename T::bits*       O [[buffer(2)]],
                        constant RxAttnParams&         P [[buffer(3)]],
                        constant uint&                r0 [[buffer(4)]],
                        uint3 gid [[thread_position_in_grid]]) {
    const uint dd = gid.x, row = r0 + gid.y;
    if (dd >= P.d) return;
    const uint h = (row / P.tq) % P.h, b = row / (P.tq * P.h);
    const uint hk = h / (P.h / P.hkv);
    device const typename T::bits* p = S + ulong(gid.y) * P.tk;
    device const typename KV::bits* v = V + (ulong(b) * P.hkv + hk) * ulong(P.kv_hs) + dd;
    float acc = 0.0f;
    uint j = 0;
    for (; j + RX_PV_U <= P.tk; j += RX_PV_U) {
        float pv[RX_PV_U], vv[RX_PV_U];
        for (uint u = 0; u < RX_PV_U; ++u) {
            pv[u] = T::load(p[j + u]);
            vv[u] = KV::load(v[ulong(j + u) * P.d]);
        }
        for (uint u = 0; u < RX_PV_U; ++u) acc = fma(pv[u], vv[u], acc);
    }
    for (; j < P.tk; ++j) acc = fma(T::load(p[j]), KV::load(v[ulong(j) * P.d]), acc);
    O[ulong(row) * P.d + dd] = T::store(acc);
}

// ---------------------------------------------------------------------------------------
// Prefill schedule (many query rows): the same three stages, run per chunk of `tc` query
// rows starting at query i0 (the scratch holds [B, H, tc, Tk] scores), with stages 1 and 3
// on the tiled matmul core (matmul.metal). Per (batch, KV head) the G = H / Hkv query heads
// sharing it form G * tc matrix rows r = g * tc + il (query head hk * G + g, query i0 + il).
// - Stage 1: S = Q K^T: each score is the dot chain over d = 0..D-1 from +0, stored once
//   (R), then the scale and mask steps of rx_attn_score on that value. Same ops, same order.
// - Stage 2: per row, the max / sum / divide of attn_softmax (same per-thread strided
//   order, same tree).
// - Stage 3: O = P V: each output is the chain over keys j = 0..Tk-1 from +0 of
//   fma(p_j, v_jd, acc), stored once, as in the fused kernel.
// Grid (ceil(N / BN), ceil(G * tc / BM), B * Hkv); N = Tk (stage 1) or D. Stage 1 runs RxMmBig
// tiles; stage 3 the tile `pv_tile` picks (eval/attention.rs: RxMmBig, or RxMmSmall when the
// big tile leaves few threadgroups), whose rows nest in RxMmBig's 64-row tiles (stage 2 writes
// p up to the last key of the 64-row tile holding the row). Neither choice nor the query rows
// per chunk (`pass_rows`) changes a chain: every output is the same chain in key order.
//
// Causal skip. Keys after a query's position (j > pos) are masked. When the per-call
// predicate `safe` holds (attn_bound_*: Q, K, V finite, and D * max|q| * max|k| and that
// times |scale| below a dtype limit far from overflow), every unmasked-path score
// R(R(dot) * scale) is finite, so every masked score is exactly R(finite + -inf) = -inf.
// Then, exactly:
// - stage 1 need not compute a tile whose keys are all masked for all its rows (nothing
//   reads those scores, below);
// - stage 2: the max loop may stop at pos (rx_max(m, -inf) = m), and with m finite the sum
//   loop too (each skipped term is rx_exp(-inf - m) = +0, and s + +0 = s); every masked
//   p is R(+0 / s) = +0 and is written as such without reading its score. A row with
//   m = -inf (no visible key) is NaN throughout, as the full computation gives;
// - stage 3 may stop a tile's chains after the tile's last visible key: every skipped step
//   is fma(+0, v, acc) with v finite, which returns acc, except that -0 becomes +0 as soon
//   as a skipped v has its sign bit clear (+0 * v = +0, and -0 + +0 = +0). That case is
//   rare (a chain underflowing to -0) and is patched exactly by scanning the skipped v.
// Without `safe`, nothing is skipped.

// Largest query index within the chunk (il) among tile rows [row0, row0 + bm) ∩ [0, rows).
static inline uint rx_attn_il_max(uint row0, uint bm, uint rows, uint tc) {
    const uint r_last = min(row0 + bm, rows) - 1u;
    return (row0 / tc != r_last / tc) ? tc - 1u : r_last % tc;
}

// The causal-skip predicate, stage 1 of 2: per threadgroup, the largest |x| bit pattern
// (abs bits as uint order magnitudes, with inf and NaN above every finite value) of Q, K, V.
// Integer maxima: exact and order-free. Grid (RX_ATTN_BOUND_TG), RX_TG threads.
#define RX_ATTN_BOUND_TG 256u
template <typename T, typename KV>
[[kernel]] void attn_bound_part(device const typename T::bits* Q [[buffer(0)]],
                                device const typename KV::bits* K [[buffer(1)]],
                                device const typename KV::bits* V [[buffer(2)]],
                                device uint*                   part [[buffer(3)]],
                                constant RxAttnParams&         P [[buffer(4)]],
                                uint g    [[threadgroup_position_in_grid]],
                                uint t    [[thread_position_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint sg   [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint red[3][RX_TG / RX_SIMD];
    const uint stride = RX_ATTN_BOUND_TG * RX_TG, first = g * RX_TG + t;
    const ulong nq = ulong(P.b) * P.h * P.tq * P.d;
    const ulong head = ulong(P.tk) * P.d, nkv = ulong(P.b) * P.hkv * head;
    uint mq = 0u, mk = 0u, mv = 0u;
    for (ulong e = first; e < nq; e += stride) mq = max(mq, as_type<uint>(T::load(Q[e])) & 0x7fffffffu);
    for (ulong e = first; e < nkv; e += stride) {
        const ulong at = (e / head) * P.kv_hs + e % head;
        mk = max(mk, as_type<uint>(KV::load(K[at])) & 0x7fffffffu);
        mv = max(mv, as_type<uint>(KV::load(V[at])) & 0x7fffffffu);
    }
    mq = simd_max(mq);
    mk = simd_max(mk);
    mv = simd_max(mv);
    if (lane == 0) {
        red[0][sg] = mq;
        red[1][sg] = mk;
        red[2][sg] = mv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < 3) {
        uint m = 0u;
        for (uint i = 0; i < RX_TG / RX_SIMD; ++i) m = max(m, red[t][i]);
        part[g * 3 + t] = m;
    }
}

// Stage 2 of 2: flag[0] = 1 iff `safe` (see above). One threadgroup of RX_TG threads.
// limit: 1e37 (f32, bf16) or 16384 (f16): with D <= 512 the chain grows by at most
// (1 + 2^-24)^512 and each rounding by one part in 2^8, so every score stays finite.
[[kernel]] void attn_bound_final(device const uint* part [[buffer(0)]],
                                 device uint*       flag [[buffer(1)]],
                                 constant RxAttnParams& P [[buffer(2)]],
                                 constant float& limit [[buffer(3)]],
                                 uint t    [[thread_position_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint sg   [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint red[3][RX_TG / RX_SIMD];
    uint m[3] = {0u, 0u, 0u};
    for (uint g = t; g < RX_ATTN_BOUND_TG; g += RX_TG)
        for (uint i = 0; i < 3; ++i) m[i] = max(m[i], part[g * 3 + i]);
    for (uint i = 0; i < 3; ++i) {
        m[i] = simd_max(m[i]);
        if (lane == 0) red[i][sg] = m[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
        uint q = 0u, k = 0u, v = 0u;
        for (uint i = 0; i < RX_TG / RX_SIMD; ++i) {
            q = max(q, red[0][i]);
            k = max(k, red[1][i]);
            v = max(v, red[2][i]);
        }
        const uint fin = 0x7f7fffffu;  // largest finite magnitude
        const float qk = (float(P.d) * as_type<float>(q)) * as_type<float>(k);
        const float sc = as_type<float>(as_type<uint>(P.scale) & 0x7fffffffu);
        // NaN products compare false: not safe
        const bool safe = q <= fin && k <= fin && v <= fin && qk < limit && qk * sc < limit;
        flag[0] = safe ? 1u : 0u;
    }
}

// A loader over the chunk's query rows: row r -> Q row ((bz * G + g) * Tq + i0 + il), k = d.
// With `vec` (Q bound 4-element aligned, D % 4 == 0) reads are 4-element vectors along d.
template <typename T, typename C>
struct RxAttnQTile {
    enum : uint { LD = C::BM * C::BK / C::NT, LDV = LD / 4 };
    typedef vec<typename T::bits, 4> V4;
    device const typename T::bits* q;  // query (b, hk * G, i0) row
    uint tc, rows, d;
    ulong gs;                          // elements between query heads (Tq * D)
    bool vec;
    float v[LD];

    void fetch(uint row0, uint k0, uint tid) thread {
        if (vec) {
            _Pragma("unroll") for (uint qq = 0; qq < LDV; ++qq) {
                const uint c = tid + qq * C::NT, gr = row0 + c / (C::BK / 4), gk = k0 + (c % (C::BK / 4)) * 4;
                const bool ok = gr < rows && gk < d;
                const V4 x = ok ? *(device const V4*)(q + ulong(gr / tc) * gs + ulong(gr % tc) * d + gk) : V4(0);
                _Pragma("unroll") for (uint i = 0; i < 4; ++i) v[4 * qq + i] = ok ? T::load(x[i]) : 0.0f;
            }
        } else {
            _Pragma("unroll") for (uint qq = 0; qq < LD; ++qq) {
                const uint e = tid + qq * C::NT;
                const uint gr = row0 + e / C::BK, gk = k0 + e % C::BK;
                v[qq] = (gr < rows && gk < d) ? T::load(q[ulong(gr / tc) * gs + ulong(gr % tc) * d + gk]) : 0.0f;
            }
        }
    }
    void commit(threadgroup float (*S)[C::BM], uint tid) const thread {
        if (vec) {
            _Pragma("unroll") for (uint qq = 0; qq < LDV; ++qq) {
                const uint c = tid + qq * C::NT, x = c / (C::BK / 4), kq = (c % (C::BK / 4)) * 4;
                _Pragma("unroll") for (uint i = 0; i < 4; ++i) S[kq + i][x] = v[4 * qq + i];
            }
        } else {
            _Pragma("unroll") for (uint qq = 0; qq < LD; ++qq) {
                const uint e = tid + qq * C::NT;
                S[e % C::BK][e / C::BK] = v[qq];
            }
        }
    }
};

template <typename T>
struct RxAttnScoreEpi {
    device typename T::bits* s;        // scratch rows of this (b, hk): [G * tc, Tk]
    constant RxAttnParams& P;
    uint tc, i0;
    void operator()(uint r, uint j, float acc) const thread {
        float x = rx_round<T>(acc);    // R(dot chain)
        x = rx_round<T>(x * P.scale);
        if (P.masked != 0u) {
            const uint i = i0 + r % tc;
            const bool vis = rx_attn_visible(i, j, P);
            x = rx_round<T>(x + (vis ? 0.0f : -INFINITY));
        }
        s[ulong(r) * P.tk + j] = T::store(x);
    }
};

template <typename T, typename KV>
[[kernel]] void attn_scores_mm(device const typename T::bits* Q [[buffer(0)]],
                               device const typename KV::bits* K [[buffer(1)]],
                               device typename T::bits*       S [[buffer(2)]],
                               constant RxAttnParams&         P [[buffer(3)]],
                               constant uint&                i0 [[buffer(4)]],
                               constant uint&                tc [[buffer(5)]],
                               device const uint*          flag [[buffer(6)]],
                               constant uint&           aligned [[buffer(7)]],
                               uint3 tg [[threadgroup_position_in_grid]],
                               uint3 lt [[thread_position_in_threadgroup]]) {
    typedef RxMmBig C;
    threadgroup RxMmSmem<C> sm;
    const uint G = P.h / P.hkv, bz = tg.z, b = bz / P.hkv, hk = bz % P.hkv;
    const uint rows = G * tc, row0 = tg.y * C::BM, col0 = tg.x * C::BN;
    // every key of the tile after every row's position: not needed (see Causal skip)
    if (P.masked == 1u && flag[0] != 0 && col0 > P.offset + i0 + rx_attn_il_max(row0, C::BM, rows, tc)) return;
    // `aligned` bits: Q, K, V bound at 4-element-aligned offsets (vector reads allowed)
    RxAttnQTile<T, C> la{Q + ((ulong(b) * P.h + hk * G) * P.tq + i0) * P.d, tc, rows, P.d, ulong(P.tq) * P.d,
                         (aligned & 1u) != 0 && (P.d & 3u) == 0};
    // K^T as the B operand: column j = key j, k index = d (unit stride)
    RxStridedTile<KV, C, C::BN> lb = rx_strided_tile<KV, C, C::BN>(K, long(bz) * P.kv_hs, long(P.d), 1, P.tk, P.d, (aligned & 2u) != 0);
    RxAttnScoreEpi<T> epi{S + ulong(bz) * rows * P.tk, P, tc, i0};
    rx_mm_tiles<T, C, false>(la, lb, rows, P.tk, P.d, row0, col0, lt, sm, epi);
}

// Stage 2 for a chunk: rows (b * H + h) * tc + il. With the causal skip, the loops over keys
// stop at the row's position (see Causal skip); otherwise this is attn_softmax.
template <typename T, typename KV>
[[kernel]] void attn_softmax_mm(device typename T::bits* S [[buffer(0)]],
                                constant RxAttnParams&   P [[buffer(1)]],
                                constant uint&          i0 [[buffer(2)]],
                                constant uint&          tc [[buffer(3)]],
                                device const uint*    flag [[buffer(4)]],
                                uint row  [[threadgroup_position_in_grid]],
                                uint t    [[thread_position_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint sg   [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partial[RX_TG / RX_SIMD];
    device typename T::bits* s_row = S + ulong(row) * P.tk;
    const bool skip = P.masked == 1u && flag[0] != 0;
    const uint lim = skip ? min(P.tk, P.offset + i0 + row % tc + 1u) : P.tk;
    // p is written up to the last key stage 3 reads for this row: its tile's kend
    const uint G = P.h / P.hkv, r = ((row / tc) % G) * tc + row % tc;
    const uint wlim = skip ? min(P.tk, P.offset + i0 + rx_attn_il_max(r - r % RxMmBig::BM, RxMmBig::BM, G * tc, tc) + 1u) : P.tk;
    float m = -INFINITY;
    for (uint j = t; j < lim; j += RX_TG) m = rx_max(m, rx_flush(T::load(s_row[j])));
    m = rx_tg_max(m, partial, lane, sg);
    if (skip && m == -INFINITY) {  // no visible key: NaN throughout (as computed in full)
        for (uint j = t; j < wlim; j += RX_TG) s_row[j] = T::store(as_type<float>(CANONICAL_NAN_F32));
        return;
    }
    float s = 0.0f;
    for (uint j = t; j < lim; j += RX_TG) s = s + rx_exp(T::load(s_row[j]) - m);
    s = rx_tg_sum(s, partial, lane, sg);
    for (uint j = t; j < wlim; j += RX_TG) s_row[j] = j < lim ? T::store(rx_exp(T::load(s_row[j]) - m) / s) : T::store(0.0f);
}

template <typename T, typename KV>
struct RxAttnOutEpi {
    device typename T::bits* o;        // output row of query head hk * G, query i0
    device const typename KV::bits* v; // V of this (b, hk) (for the -0 patch)
    uint tc, d, kend, tk;
    ulong gs;                          // Tq * D
    void operator()(uint r, uint c, float acc) const thread {
        if (as_type<uint>(acc) == 0x80000000u) {
            // -0 after the last computed key: the skipped steps fma(+0, v_j, -0) give +0
            // from the first v_j with a clear sign bit on (see Causal skip)
            for (uint j = kend; j < tk; ++j) {
                if ((as_type<uint>(KV::load(v[ulong(j) * d + c])) >> 31) == 0u) {
                    acc = 0.0f;
                    break;
                }
            }
        }
        o[ulong(r / tc) * gs + ulong(r % tc) * d + c] = T::store(acc);
    }
};

template <typename T, typename C, typename KV>
[[kernel]] void attn_pv_mm(device const typename T::bits* S [[buffer(0)]],
                           device const typename KV::bits* V [[buffer(1)]],
                           device typename T::bits*       O [[buffer(2)]],
                           constant RxAttnParams&         P [[buffer(3)]],
                           constant uint&                i0 [[buffer(4)]],
                           constant uint&                tc [[buffer(5)]],
                           device const uint*          flag [[buffer(6)]],
                           constant uint&           aligned [[buffer(7)]],
                           uint3 tg [[threadgroup_position_in_grid]],
                           uint3 lt [[thread_position_in_threadgroup]]) {
    // stage 2 writes p up to the kend of the RxMmBig row tile holding the row: a P·V tile must
    // nest in it, so that its own kend is never past that one
    static_assert(RxMmBig::BM % C::BM == 0, "P.V tile rows must nest in the 64-row tile");
    threadgroup RxMmSmem<C> sm;
    const uint G = P.h / P.hkv, bz = tg.z, b = bz / P.hkv, hk = bz % P.hkv;
    const uint rows = G * tc, row0 = tg.y * C::BM, col0 = tg.x * C::BN;
    // chains stop after the tile's last visible key (see Causal skip)
    const bool skip = P.masked == 1u && flag[0] != 0;
    const uint kend = skip ? min(P.tk, P.offset + i0 + rx_attn_il_max(row0, C::BM, rows, tc) + 1u) : P.tk;
    device const typename KV::bits* v = V + ulong(bz) * P.kv_hs;
    RxStridedTile<T, C, C::BM> la = rx_strided_tile<T, C, C::BM>(S, long(bz) * rows * P.tk, long(P.tk), 1, rows, P.tk, true);
    RxStridedTile<KV, C, C::BN> lb = rx_strided_tile<KV, C, C::BN>(V, long(bz) * P.kv_hs, 1, long(P.d), P.d, P.tk, (aligned & 4u) != 0);
    RxAttnOutEpi<T, KV> epi{O + ((ulong(b) * P.h + hk * G) * P.tq + i0) * P.d, v, tc, P.d, kend, P.tk, ulong(P.tq) * P.d};
    rx_mm_tiles<T, C, false>(la, lb, rows, P.d, kend, row0, col0, lt, sm, epi);
}

// Per (T, KV): names "<stage>_<T>" when KV = T, else "<stage>_f32_kv<KV>" (a 16-bit KV store
// under f32 activations).
#define RX_INST_ATTN_KV(N, T, KV)                                      \
    RX_INSTANTIATE("attn_scores_" N, attn_scores, T, KV)               \
    RX_INSTANTIATE("attn_softmax_" N, attn_softmax, T, KV)             \
    RX_INSTANTIATE("attn_softmax_mm_" N, attn_softmax_mm, T, KV)       \
    RX_INSTANTIATE("attn_pv_" N, attn_pv, T, KV)                       \
    RX_INSTANTIATE("attn_scores_mm_" N, attn_scores_mm, T, KV)         \
    RX_INSTANTIATE("attn_bound_part_" N, attn_bound_part, T, KV)       \
    RX_INSTANTIATE("attn_pv_mm_" N, attn_pv_mm, T, RxMmBig, KV)        \
    RX_INSTANTIATE("attn_pv_mm_small_" N, attn_pv_mm, T, RxMmSmall, KV)
RX_INST_ATTN_KV("f32", RxF32, RxF32)
RX_INST_ATTN_KV("f16", RxF16, RxF16)
RX_INST_ATTN_KV("bf16", RxBF16, RxBF16)
RX_INST_ATTN_KV("f32_kvf16", RxF32, RxF16)
RX_INST_ATTN_KV("f32_kvbf16", RxF32, RxBF16)

kernel void attn_params_size(device uint* y [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (i == 0) y[0] = uint(sizeof(RxAttnParams));
}
