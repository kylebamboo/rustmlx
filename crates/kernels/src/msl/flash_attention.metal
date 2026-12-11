// Opt-in flash attention. Twin of crates/reference/src/flash_attention.rs; the definition is
// pinned in docs/FP_CONTRACT.md, "Flash attention (opt-in)": blocks of RX_FL_B keys (one
// simdgroup lane per key), segments of RX_FL_S keys, an online softmax per segment in block
// order, then segment partials merged in ascending order. Layouts as attention.metal (q/o
// [B, H, Tq, D] row-major; k/v [B, Hkv, Tk, D] rows contiguous, heads kv_hs apart; D <= 256).
//
// One body serves both schedules. A threadgroup (RX_FL_NT threads, 8 simdgroups) owns up to
// R rows of one (b, kv head) GQA group (row r = g * Tq + i: query head hk * G + g, query i),
// so the group's query heads share every K and V read. Per segment:
//   1. scores of the segment's 128 keys for every row -> ps (thread t: key t % 128, rows
//      t / 128 + 2k, one K read feeding all its rows' dot chains);
//   2. one simdgroup per row: per block, max / skip / rescale / exp / butterfly sum
//      (steps 2.1-2.7, 2.9), then the segment merge coefficients (step 3);
//   3. each thread owns outputs (row, d): the block chains of step 2.8, then step 3.
// Decode writes each segment's (m, l, o) as exact f32 partials and `flash_combine` merges
// them (or, with one segment, applies the merge itself); prefill runs all segments of the
// rows in one threadgroup and merges in registers.

#define RX_FL_B 32u
#define RX_FL_S 128u
#define RX_FL_NB (RX_FL_S / RX_FL_B)
#define RX_FL_NT 256u
#define RX_FL_SG (RX_FL_NT / RX_SIMD)

static inline float rx_fl_simd_max(float v) {
    v = rx_max(v, simd_shuffle_xor(v, 16));
    v = rx_max(v, simd_shuffle_xor(v, 8));
    v = rx_max(v, simd_shuffle_xor(v, 4));
    v = rx_max(v, simd_shuffle_xor(v, 2));
    v = rx_max(v, simd_shuffle_xor(v, 1));
    return v;
}

static inline float rx_fl_simd_sum(float v) {
    v = v + simd_shuffle_xor(v, 16);
    v = v + simd_shuffle_xor(v, 8);
    v = v + simd_shuffle_xor(v, 4);
    v = v + simd_shuffle_xor(v, 2);
    v = v + simd_shuffle_xor(v, 1);
    return v;
}

static inline bool rx_fl_visible(constant RxAttnParams& P, uint pos, uint j) {
    return P.masked == 0 || (j <= pos && (P.window == 0 || pos - j < P.window));
}

// The visible keys of a row at query position `pos`: [lo, hi) (a contiguous range).
static inline uint2 rx_fl_vis_range(constant RxAttnParams& P, uint pos) {
    if (P.masked == 0) return uint2(0u, P.tk);
    const uint lo = (P.window != 0 && pos + 1u > P.window) ? pos + 1u - P.window : 0u;
    return uint2(lo, min(pos + 1u, P.tk));
}

// Per-dispatch constants beyond RxAttnParams. Must match `rustmlx::flash` (FlashDispatch).
struct RxFlashParams {
    uint nseg;   // ceil(Tk / RX_FL_S)
    uint mode;   // 0: write segment partials (decode, nseg > 1); 1: final output
};

template <typename T, uint R>
static void rx_fl_body(device const typename T::bits* Q, device const typename T::bits* K,
                       device const typename T::bits* V, device typename T::bits* O, device float* part,
                       constant RxAttnParams& P, constant RxFlashParams& F,
                       uint seg_lo, uint seg_hi, uint chunk, uint bz, uint t, uint lane, uint sg,
                       threadgroup float (*qs)[256], threadgroup float (*ps)[RX_FL_S],
                       threadgroup float (*al)[RX_FL_NB], threadgroup float* mg) {
    // mg per row: [0] merge a, [1] merge c, [2] merge skip (0/1), [3] L, [4] segment m, [5] segment l
    const uint G = P.h / P.hkv, rows = G * P.tq, b = bz / P.hkv, hk = bz % P.hkv;
    const uint r0 = chunk * R, nr = min(R, rows - r0), D = P.d;
    device const typename T::bits* kb = K + ulong(bz) * P.kv_hs;
    device const typename T::bits* vb = V + ulong(bz) * P.kv_hs;
    // global output row of chunk row r
    #define RX_FL_GROW(r) ((ulong(b) * P.h + hk * G + (r0 + (r)) / P.tq) * P.tq + (r0 + (r)) % P.tq)

    for (uint e = t; e < nr * D; e += RX_FL_NT) qs[e / D][e % D] = T::load(Q[RX_FL_GROW(e / D) * D + e % D]);
    // running merge state of the rows this simdgroup owns (rows sg + 8k)
    float Mr[R / RX_FL_SG], Lr[R / RX_FL_SG];
    for (uint k = 0; k < R / RX_FL_SG; ++k) {
        Mr[k] = -INFINITY;
        Lr[k] = 0.0f;
        if (lane == 0 && sg + RX_FL_SG * k < R) mg[(sg + RX_FL_SG * k) * 6 + 3] = 0.0f;
    }
    // this thread's outputs: e = t + RX_FL_NT * k -> (row e / D, dim e % D)
    constexpr uint KO = R * 256u / RX_FL_NT;
    float Og[KO];
    for (uint k = 0; k < KO; ++k) Og[k] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint seg = seg_lo; seg < seg_hi; ++seg) {
        const uint js = seg * RX_FL_S;
        // 1. scores: key js + t % S for rows t / S + 2k (masked or past Tk: -inf, not computed)
        {
            const uint jj = t % RX_FL_S, j = js + jj, rb = t / RX_FL_S;
            constexpr uint KS = R * RX_FL_S / RX_FL_NT;
            float acc[KS];
            bool vis[KS];
            bool any = false;
            for (uint k = 0; k < KS; ++k) {
                const uint r = rb + 2u * k;
                vis[k] = r < nr && j < P.tk && rx_fl_visible(P, P.offset + (r0 + r) % P.tq, j);
                any = any || vis[k];
                acc[k] = 0.0f;
            }
            if (any) {
                device const typename T::bits* kr = kb + ulong(j) * D;
                for (uint dd = 0; dd < D; ++dd) {
                    const float kv = T::load(kr[dd]);
                    for (uint k = 0; k < KS; ++k) acc[k] = fma(qs[rb + 2u * k][dd], kv, acc[k]);
                }
            }
            for (uint k = 0; k < KS; ++k) {
                const uint r = rb + 2u * k;
                if (r >= R) continue;
                float s = -INFINITY;
                if (vis[k]) {
                    s = rx_round<T>(acc[k]);
                    s = rx_round<T>(s * P.scale);
                    // masked modes: R(s + +0), i.e. -0 -> +0 (spelled out: no reliance on the
                    // compiler keeping a literal + 0)
                    if (P.masked != 0) s = rx_round<T>(s == 0.0f ? 0.0f : s);
                    s = rx_flush(s);
                }
                ps[r][jj] = s;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // 2. online softmax over the segment's blocks, one simdgroup per row
        for (uint k = 0; k < R / RX_FL_SG; ++k) {
            const uint r = sg + RX_FL_SG * k;
            if (r >= nr) continue;
            float m = -INFINITY, l = 0.0f;
            for (uint blk = 0; blk < RX_FL_NB; ++blk) {
                const uint j = js + blk * RX_FL_B + lane;
                const float s = ps[r][blk * RX_FL_B + lane];  // -inf past Tk
                const float mb = rx_fl_simd_max(s);
                if (mb == -INFINITY) {                         // skipped (also blocks past Tk)
                    if (lane == 0) al[r][blk] = as_type<float>(0xffffffffu);
                    continue;
                }
                const float mn = rx_max(m, mb);
                const float a = rx_exp(m - mn);
                const float p = j < P.tk ? rx_exp(s - mn) : 0.0f;
                ps[r][blk * RX_FL_B + lane] = p;
                l = fma(l, a, rx_fl_simd_sum(p));
                if (lane == 0) al[r][blk] = a;
                m = mn;
            }
            // step 3 coefficients for this segment
            if (lane == 0) {
                mg[r * 6 + 4] = m;
                mg[r * 6 + 5] = l;
                if (m == -INFINITY) {
                    mg[r * 6 + 2] = 1.0f;
                } else {
                    const float mn = rx_max(Mr[k], m);
                    const float a = rx_exp(Mr[k] - mn), c = rx_exp(m - mn);
                    Lr[k] = fma(Lr[k], a, l * c);
                    Mr[k] = mn;
                    mg[r * 6 + 0] = a;
                    mg[r * 6 + 1] = c;
                    mg[r * 6 + 2] = 0.0f;
                    mg[r * 6 + 3] = Lr[k];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // 3. block chains (step 2.8), then the merge (step 3)
        {
            float Os[KO];
            const uint nk = min(P.tk - js, RX_FL_S);
            if (RX_FL_NT % D == 0) {
                // every output of this thread has dim t % D: one V load feeds all its rows
                const uint dd = t % D, rb = t / D, rs = RX_FL_NT / D;
                uint2 vr_[KO];
                for (uint k = 0; k < KO; ++k) {
                    Os[k] = 0.0f;
                    vr_[k] = rx_fl_vis_range(P, P.offset + (r0 + rb + rs * k) % P.tq);
                }
                for (uint blk = 0; blk < RX_FL_NB && blk * RX_FL_B < nk; ++blk) {
                    const uint jb = js + blk * RX_FL_B, je = min(nk - blk * RX_FL_B, RX_FL_B);
                    bool live[KO];
                    uint lo = je, hi = 0;  // union of the live rows' visible keys in this block
                    for (uint k = 0; k < KO; ++k) {
                        const uint r = rb + rs * k;
                        live[k] = r < nr && as_type<uint>(al[r][blk]) != 0xffffffffu;
                        if (live[k]) {
                            Os[k] = Os[k] * al[r][blk];
                            lo = min(lo, max(vr_[k].x, jb) - jb);
                            hi = max(hi, min(vr_[k].y, jb + je) - jb);
                        }
                    }
                    device const typename T::bits* vr = vb + ulong(jb) * D + dd;
                    for (uint jj = lo; jj < hi; ++jj) {
                        const float v = T::load(vr[ulong(jj) * D]);
                        for (uint k = 0; k < KO; ++k)
                            if (live[k] && jb + jj >= vr_[k].x && jb + jj < vr_[k].y) Os[k] = fma(ps[rb + rs * k][blk * RX_FL_B + jj], v, Os[k]);
                    }
                }
            } else {
                for (uint k = 0; k < KO; ++k) {
                    const uint e = t + RX_FL_NT * k, r = e / D, dd = e % D;
                    float o = 0.0f;
                    if (r < nr) {
                        const uint2 vv = rx_fl_vis_range(P, P.offset + (r0 + r) % P.tq);
                        for (uint blk = 0; blk < RX_FL_NB && blk * RX_FL_B < nk; ++blk) {
                            if (as_type<uint>(al[r][blk]) == 0xffffffffu) continue;
                            o = o * al[r][blk];
                            const uint jb = js + blk * RX_FL_B, je = min(nk - blk * RX_FL_B, RX_FL_B);
                            const uint lo = max(vv.x, jb), hi = min(vv.y, jb + je);
                            device const typename T::bits* vr = vb + ulong(jb) * D + dd;
                            for (uint j = lo; j < hi; ++j) o = fma(ps[r][j - js], T::load(vr[ulong(j - jb) * D]), o);
                        }
                    }
                    Os[k] = o;
                }
            }
            for (uint k = 0; k < KO; ++k) {
                const uint e = t + RX_FL_NT * k, r = e / D, dd = e % D;
                if (r >= nr) continue;
                if (F.mode == 0) {
                    device float* pp = part + (RX_FL_GROW(r) * F.nseg + seg) * (D + 2);
                    if (dd == 0) {
                        pp[0] = mg[r * 6 + 4];
                        pp[1] = mg[r * 6 + 5];
                    }
                    pp[2 + dd] = Os[k];
                } else if (mg[r * 6 + 2] == 0.0f) {
                    Og[k] = fma(Og[k], mg[r * 6 + 0], Os[k] * mg[r * 6 + 1]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (F.mode != 0) {
        for (uint k = 0; k < KO; ++k) {
            const uint e = t + RX_FL_NT * k, r = e / D, dd = e % D;
            if (r < nr) O[RX_FL_GROW(r) * D + dd] = T::store(Og[k] / mg[r * 6 + 3]);
        }
    }
    #undef RX_FL_GROW
}

#define RX_FL_TG_MEM(R)                         \
    threadgroup float qs[R][256];               \
    threadgroup float ps[R][RX_FL_S];           \
    threadgroup float al[R][RX_FL_NB];          \
    threadgroup float mg[R * 6];

// Decode: grid (nseg, ceil(G * Tq / 8), B * Hkv) threadgroups of RX_FL_NT. Threadgroup x
// computes segment x; mode 0 writes its partial, mode 1 (nseg == 1) the final rows.
template <typename T>
[[kernel]] void flash_decode(device const typename T::bits* Q [[buffer(0)]],
                             device const typename T::bits* K [[buffer(1)]],
                             device const typename T::bits* V [[buffer(2)]],
                             device typename T::bits*       O [[buffer(3)]],
                             constant RxAttnParams&         P [[buffer(4)]],
                             constant RxFlashParams&        F [[buffer(5)]],
                             device float*               part [[buffer(6)]],
                             uint3 tg  [[threadgroup_position_in_grid]],
                             uint3 lt  [[thread_position_in_threadgroup]]) {
    RX_FL_TG_MEM(8)
    // 1-D threadgroups of 32-wide simdgroups (the pipeline cache enforces width 32)
    const uint t = lt.x;
    rx_fl_body<T, 8>(Q, K, V, O, part, P, F, tg.x, tg.x + 1, tg.y, tg.z, t, t % RX_SIMD, t / RX_SIMD, qs, ps, al, mg);
}

// Step 3 and 4 over decode partials: one thread per (dim, output row); grid (D, B * H * Tq).
template <typename T>
[[kernel]] void flash_combine(device const float*      part [[buffer(0)]],
                              device typename T::bits* O    [[buffer(1)]],
                              constant RxAttnParams&   P    [[buffer(2)]],
                              constant RxFlashParams&  F    [[buffer(3)]],
                              uint2 gid [[thread_position_in_grid]]) {
    const uint dd = gid.x, row = gid.y;
    if (dd >= P.d) return;
    float M = -INFINITY, L = 0.0f, Ov = 0.0f;
    for (uint s = 0; s < F.nseg; ++s) {
        device const float* pp = part + (ulong(row) * F.nseg + s) * (P.d + 2);
        const float m = pp[0];
        if (m == -INFINITY) continue;
        const float mn = rx_max(M, m);
        const float a = rx_exp(M - mn), c = rx_exp(m - mn);
        L = fma(L, a, pp[1] * c);
        Ov = fma(Ov, a, pp[2 + dd] * c);
        M = mn;
    }
    O[ulong(row) * P.d + dd] = T::store(Ov / L);
}

// Prefill: grid (ceil(G * Tq / 16), B * Hkv) threadgroups of RX_FL_NT; all segments in order,
// from the first one a sliding window lets any row of the chunk see to the last one at or
// before its last position (the others have m = -inf for every row: step 3 skips them).
template <typename T>
[[kernel]] void flash_prefill(device const typename T::bits* Q [[buffer(0)]],
                              device const typename T::bits* K [[buffer(1)]],
                              device const typename T::bits* V [[buffer(2)]],
                              device typename T::bits*       O [[buffer(3)]],
                              constant RxAttnParams&         P [[buffer(4)]],
                              constant RxFlashParams&        F [[buffer(5)]],
                              uint2 tg  [[threadgroup_position_in_grid]],
                              uint2 lt  [[thread_position_in_threadgroup]]) {
    RX_FL_TG_MEM(16)
    const uint t = lt.x, lane = t % RX_SIMD, sg = t / RX_SIMD;
    uint lo = 0, hi = F.nseg;
    if (P.masked != 0) {
        const uint rows = (P.h / P.hkv) * P.tq, r0 = tg.x * 16u, r1 = min(r0 + 16u, rows) - 1u;
        const bool wrap = r0 / P.tq != r1 / P.tq;
        const uint pmin = P.offset + (wrap ? 0u : r0 % P.tq), pmax = P.offset + (wrap ? P.tq - 1u : r1 % P.tq);
        hi = min(hi, pmax / RX_FL_S + 1u);
        if (P.window != 0 && pmin + 1u > P.window) lo = min(hi, (pmin + 1u - P.window) / RX_FL_S);
    }
    rx_fl_body<T, 16>(Q, K, V, O, (device float*)nullptr, P, F, lo, hi, tg.x, tg.y, t, lane, sg, qs, ps, al, mg);
}

#define RX_INST_FLASH(TN, T)                                \
    RX_INSTANTIATE("flash_decode_" #TN, flash_decode, T)    \
    RX_INSTANTIATE("flash_combine_" #TN, flash_combine, T)  \
    RX_INSTANTIATE("flash_prefill_" #TN, flash_prefill, T)
RX_INST_FLASH(f32, RxF32)
RX_INST_FLASH(f16, RxF16)
RX_INST_FLASH(bf16, RxBF16)
