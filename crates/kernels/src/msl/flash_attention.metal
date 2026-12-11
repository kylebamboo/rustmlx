// Opt-in flash attention. Twin of crates/reference/src/flash_attention.rs; the definition is
// pinned in docs/FP_CONTRACT.md, "Flash attention (opt-in)": blocks of RX_FL_B keys (one
// simdgroup lane per key), segments of RX_FL_S keys, an online softmax per segment in block
// order, then segment partials merged in ascending order. Layouts as attention.metal (q/o
// [B, H, Tq, D] row-major; k/v [B, Hkv, Tk, D] rows contiguous, heads kv_hs apart; D <= 256).
//
// One body serves both schedules. A threadgroup (RX_FL_NT = 128 threads, 4 simdgroups) owns
// up to R rows of one (b, kv head) GQA group (row r = g * Tq + i: query head hk * G + g,
// query i), so the group's query heads share every K and V read. Per segment:
//   1. scores of the segment's 128 keys for every row -> ps (thread t: key t, all rows: one
//      K row read feeds R dot chains);
//   2. one simdgroup per row: per block, max / skip / rescale / exp / butterfly sum
//      (steps 2.1-2.7, 2.9), then the segment merge coefficients (step 3);
//   3. thread t owns dims t (and t + 128) of every row: the block chains of step 2.8 (one V
//      read feeds R value chains), then step 3.
// Decode writes each segment's (m, l, o) as exact f32 partials and `flash_combine` merges
// them (or, with one segment, applies the merge itself); prefill runs all segments of the
// rows in one threadgroup and merges in registers.
//
// Speed without changing an op: every chain keeps its order; K and V values are loaded in
// batches ahead of the FMAs that consume them (a chain step waits only on its FMA); the
// per-row loops have compile-time bounds so their state stays in registers; in a block every
// live row sees in full, every row's chain runs without predicates and the skipped rows are
// restored afterwards; the combine loads each batch of partials before its merges.
// Measured on M3 Ultra (H 32, Hkv 8, D 128, bf16, Tq 1): 128 threads with one key / one dim
// per thread beat 256 threads (which loaded each K row and V element twice); per-FMA
// predicates and per-FMA threadgroup reads of p in the chains were the main costs.

#define RX_FL_B 32u
#define RX_FL_S 128u
#define RX_FL_NB (RX_FL_S / RX_FL_B)
#define RX_FL_NT 128u  // = RX_FL_S: one key per thread
#define RX_FL_SG (RX_FL_NT / RX_SIMD)
#define RX_FL_SKIP 0xffffffffu  // al[r][blk] bits of a skipped block (never an exp result:
                                // rx_exp returns the canonical NaN 0x7fc00000)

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

// The visible keys of a row at query position `pos`: [x, y) (a contiguous range).
static inline uint2 rx_fl_vis_range(constant RxAttnParams& P, uint pos) {
    if (P.masked == 0) return uint2(0u, P.tk);
    const uint lo = (P.window != 0 && pos + 1u > P.window) ? pos + 1u - P.window : 0u;
    return uint2(lo, min(pos + 1u, P.tk));
}

// Per-dispatch constants beyond RxAttnParams. Mirrors `kernels::FlashParams` (layout checked by
// flash_params_layout below).
struct RxFlashParams {
    uint nseg;   // ceil(Tk / RX_FL_S)
    uint mode;   // 0: write segment partials (decode, nseg > 1); 1: final output
};

// R rows per threadgroup; DC = ceil(D / 128) output dims per thread (dims t and t + 128).
// Thread t owns key js + t of every segment (scores of all R rows: one K row read feeds R
// dot chains) and dims t + 128 c (all R rows: one V read feeds R value chains).
template <typename T, uint R, uint DC>
static void rx_fl_body(device const typename T::bits* Q, device const typename T::bits* K,
                       device const typename T::bits* V, device typename T::bits* O, device float* part,
                       constant RxAttnParams& P, constant RxFlashParams& F,
                       uint seg_lo, uint seg_hi, uint chunk, uint bz, uint t,
                       threadgroup float (*qs)[256], threadgroup float (*ps)[RX_FL_S],
                       threadgroup float (*al)[RX_FL_NB], threadgroup float* mg) {
    // mg per row: [0] merge a, [1] merge c, [2] merge skip (0/1), [3] L, [4] segment m, [5] segment l
    constexpr uint KR = (R + RX_FL_SG - 1) / RX_FL_SG; // rows per simdgroup (rows sg + 4k)
    constexpr uint KU = R <= 4 ? 16u : 8u;             // K elements per load batch
    const uint lane = t % RX_SIMD, sg = t / RX_SIMD;   // 1-D threadgroup, 32-wide simdgroups
    const uint G = P.h / P.hkv, rows = G * P.tq, b = bz / P.hkv, hk = bz % P.hkv;
    const uint r0 = chunk * R, nr = min(R, rows - r0), D = P.d;
    device const typename T::bits* kb = K + ulong(bz) * P.kv_hs;
    device const typename T::bits* vb = V + ulong(bz) * P.kv_hs;
    // global output row of chunk row r
    #define RX_FL_GROW(r) ((ulong(b) * P.h + hk * G + (r0 + (r)) / P.tq) * P.tq + (r0 + (r)) % P.tq)
    #define RX_FL_POS(r) (P.offset + (r0 + (r)) % P.tq)

    for (uint e = t; e < nr * D; e += RX_FL_NT) qs[e / D][e % D] = T::load(Q[RX_FL_GROW(e / D) * D + e % D]);
    // running merge state (M, L) of the rows this simdgroup owns
    float Mr[KR], Lr[KR];
    _Pragma("unroll") for (uint k = 0; k < KR; ++k) {
        Mr[k] = -INFINITY;
        Lr[k] = 0.0f;
        if (lane == 0 && sg + RX_FL_SG * k < R) mg[(sg + RX_FL_SG * k) * 6 + 3] = 0.0f;
    }
    uint2 vis_r[R];  // visible key range of each row
    float Og[R][DC];
    _Pragma("unroll") for (uint r = 0; r < R; ++r) {
        vis_r[r] = rx_fl_vis_range(P, RX_FL_POS(r));
        _Pragma("unroll") for (uint c = 0; c < DC; ++c) Og[r][c] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint seg = seg_lo; seg < seg_hi; ++seg) {
        const uint js = seg * RX_FL_S;
        // 1. scores of key js + t for every row (masked or past Tk: -inf, not computed)
        {
            const uint j = js + t;
            float acc[R];
            bool vis[R];
            bool any = false;
            _Pragma("unroll") for (uint r = 0; r < R; ++r) {
                vis[r] = r < nr && j >= vis_r[r].x && j < vis_r[r].y;
                any = any || vis[r];
                acc[r] = 0.0f;
            }
            if (any) {
                device const typename T::bits* kr = kb + ulong(j) * D;
                const uint dfull = D - D % KU;
                for (uint d0 = 0; d0 < dfull; d0 += KU) {
                    float kv[KU];
                    _Pragma("unroll") for (uint u = 0; u < KU; ++u) kv[u] = T::load(kr[d0 + u]);
                    _Pragma("unroll") for (uint u = 0; u < KU; ++u) {
                        _Pragma("unroll") for (uint r = 0; r < R; ++r) acc[r] = fma(qs[r][d0 + u], kv[u], acc[r]);
                    }
                }
                for (uint dd = dfull; dd < D; ++dd) {
                    const float kv = T::load(kr[dd]);
                    _Pragma("unroll") for (uint r = 0; r < R; ++r) acc[r] = fma(qs[r][dd], kv, acc[r]);
                }
            }
            _Pragma("unroll") for (uint r = 0; r < R; ++r) {
                float s = -INFINITY;
                if (vis[r]) {
                    s = rx_round<T>(acc[r]);
                    s = rx_round<T>(s * P.scale);
                    // masked modes: R(s + +0), i.e. -0 -> +0 (spelled out: no reliance on the
                    // compiler keeping a literal + 0)
                    if (P.masked != 0) s = rx_round<T>(s == 0.0f ? 0.0f : s);
                    s = rx_flush(s);
                }
                ps[r][t] = s;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // 2. online softmax over the segment's blocks, one simdgroup per row
        _Pragma("unroll") for (uint k = 0; k < KR; ++k) {
            const uint r = sg + RX_FL_SG * k;
            if (r >= nr) continue;
            float m = -INFINITY, l = 0.0f;
            for (uint blk = 0; blk < RX_FL_NB; ++blk) {
                const uint j = js + blk * RX_FL_B + lane;
                const float s = ps[r][blk * RX_FL_B + lane];  // -inf past Tk
                const float mb = rx_fl_simd_max(s);
                if (mb == -INFINITY) {                         // skipped (also blocks past Tk)
                    if (lane == 0) al[r][blk] = as_type<float>(RX_FL_SKIP);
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
        // 3. block chains (step 2.8) for dims t + 128 c, then the merge (step 3)
        const uint nk = min(P.tk - js, RX_FL_S);
        _Pragma("unroll") for (uint c = 0; c < DC; ++c) {
            const uint dd = t + RX_FL_NT * c;
            if (dd >= D) break;
            float Os[R];
            _Pragma("unroll") for (uint r = 0; r < R; ++r) Os[r] = 0.0f;
            device const typename T::bits* vc = vb + dd;
            for (uint blk = 0; blk < RX_FL_NB && blk * RX_FL_B < nk; ++blk) {
                const uint jb = js + blk * RX_FL_B, je = min(nk - blk * RX_FL_B, RX_FL_B);
                // Skipped rows (and rows past nr) run the unconditional chains on don't-care
                // values and are restored afterwards: no predicate in the hot loop.
                bool live[R];
                float keep[R];
                bool full = true;  // every live row sees every key of the block
                _Pragma("unroll") for (uint r = 0; r < R; ++r) {
                    live[r] = r < nr && as_type<uint>(al[r][blk]) != RX_FL_SKIP;
                    keep[r] = Os[r];
                    Os[r] = Os[r] * al[r][blk];
                    full = full && (!live[r] || (vis_r[r].x <= jb && vis_r[r].y >= jb + je));
                }
                for (uint h0 = 0; h0 < je; h0 += 16u) {
                    float vv[16];
                    _Pragma("unroll") for (uint u = 0; u < 16u; ++u) vv[u] = h0 + u < je ? T::load(vc[ulong(jb + h0 + u) * D]) : 0.0f;
                    if (full && h0 + 16u <= je) {
                        _Pragma("unroll") for (uint u = 0; u < 16u; ++u) {
                            _Pragma("unroll") for (uint r = 0; r < R; ++r) Os[r] = fma(ps[r][blk * RX_FL_B + h0 + u], vv[u], Os[r]);
                        }
                    } else {
                        _Pragma("unroll") for (uint u = 0; u < 16u; ++u) {
                            const uint j = jb + h0 + u;
                            _Pragma("unroll") for (uint r = 0; r < R; ++r)
                                if (h0 + u < je && j >= vis_r[r].x && j < vis_r[r].y) Os[r] = fma(ps[r][blk * RX_FL_B + h0 + u], vv[u], Os[r]);
                        }
                    }
                }
                _Pragma("unroll") for (uint r = 0; r < R; ++r) Os[r] = live[r] ? Os[r] : keep[r];
            }
            _Pragma("unroll") for (uint r = 0; r < R; ++r) {
                if (r >= nr) continue;
                if (F.mode == 0) {
                    device float* pp = part + (RX_FL_GROW(r) * F.nseg + seg) * (D + 2);
                    if (dd == 0) {
                        pp[0] = mg[r * 6 + 4];
                        pp[1] = mg[r * 6 + 5];
                    }
                    pp[2 + dd] = Os[r];
                } else if (mg[r * 6 + 2] == 0.0f) {
                    Og[r][c] = fma(Og[r][c], mg[r * 6 + 0], Os[r] * mg[r * 6 + 1]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (F.mode != 0) {
        _Pragma("unroll") for (uint c = 0; c < DC; ++c) {
            const uint dd = t + RX_FL_NT * c;
            _Pragma("unroll") for (uint r = 0; r < R; ++r)
                if (r < nr && dd < D) O[RX_FL_GROW(r) * D + dd] = T::store(Og[r][c] / mg[r * 6 + 3]);
        }
    }
    #undef RX_FL_GROW
    #undef RX_FL_POS
}

#define RX_FL_TG_MEM(R)                         \
    threadgroup float qs[R][256];               \
    threadgroup float ps[R][RX_FL_S];           \
    threadgroup float al[R][RX_FL_NB];          \
    threadgroup float mg[R * 6];

// Decode: grid (nseg, ceil(G * Tq / R), B * Hkv) threadgroups of RX_FL_NT. Threadgroup x
// computes segment x; mode 0 writes its partial, mode 1 (nseg == 1) the final rows.
template <typename T, uint R, uint DC>
[[kernel]] void flash_decode(device const typename T::bits* Q [[buffer(0)]],
                             device const typename T::bits* K [[buffer(1)]],
                             device const typename T::bits* V [[buffer(2)]],
                             device typename T::bits*       O [[buffer(3)]],
                             constant RxAttnParams&         P [[buffer(4)]],
                             constant RxFlashParams&        F [[buffer(5)]],
                             device float*               part [[buffer(6)]],
                             uint3 tg [[threadgroup_position_in_grid]],
                             uint3 lt [[thread_position_in_threadgroup]]) {
    RX_FL_TG_MEM(R)
    rx_fl_body<T, R, DC>(Q, K, V, O, part, P, F, tg.x, tg.x + 1, tg.y, tg.z, lt.x, qs, ps, al, mg);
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
    device const float* base = part + ulong(row) * F.nseg * (P.d + 2);
    // segments in order; each batch's partials are loaded before the dependent merges
    for (uint s0 = 0; s0 < F.nseg; s0 += 8u) {
        float pm[8], pl[8], po[8];
        _Pragma("unroll") for (uint u = 0; u < 8u; ++u) {
            const bool in = s0 + u < F.nseg;
            device const float* pp = base + ulong(s0 + u) * (P.d + 2);
            pm[u] = in ? pp[0] : -INFINITY;  // past the last segment: skipped as m = -inf
            pl[u] = in ? pp[1] : 0.0f;
            po[u] = in ? pp[2 + dd] : 0.0f;
        }
        _Pragma("unroll") for (uint u = 0; u < 8u; ++u) {
            const float m = pm[u];
            if (m == -INFINITY) continue;
            const float mn = rx_max(M, m);
            const float a = rx_exp(M - mn), c = rx_exp(m - mn);
            L = fma(L, a, pl[u] * c);
            Ov = fma(Ov, a, po[u] * c);
            M = mn;
        }
    }
    O[ulong(row) * P.d + dd] = T::store(Ov / L);
}

// Prefill: grid (ceil(G * Tq / R), B * Hkv) threadgroups of RX_FL_NT; all segments in order,
// from the first one a sliding window lets any row of the chunk see to the last one at or
// before its last position (the others have m = -inf for every row: step 3 skips them).
template <typename T, uint R, uint DC>
[[kernel]] void flash_prefill(device const typename T::bits* Q [[buffer(0)]],
                              device const typename T::bits* K [[buffer(1)]],
                              device const typename T::bits* V [[buffer(2)]],
                              device typename T::bits*       O [[buffer(3)]],
                              constant RxAttnParams&         P [[buffer(4)]],
                              constant RxFlashParams&        F [[buffer(5)]],
                              uint2 tg [[threadgroup_position_in_grid]],
                              uint2 lt [[thread_position_in_threadgroup]]) {
    RX_FL_TG_MEM(R)
    uint lo = 0, hi = F.nseg;
    if (P.masked != 0) {
        const uint rows = (P.h / P.hkv) * P.tq, r0 = tg.x * R, r1 = min(r0 + R, rows) - 1u;
        const bool wrap = r0 / P.tq != r1 / P.tq;
        const uint pmin = P.offset + (wrap ? 0u : r0 % P.tq), pmax = P.offset + (wrap ? P.tq - 1u : r1 % P.tq);
        hi = min(hi, pmax / RX_FL_S + 1u);
        if (P.window != 0 && pmin + 1u > P.window) lo = min(hi, (pmin + 1u - P.window) / RX_FL_S);
    }
    rx_fl_body<T, R, DC>(Q, K, V, O, (device float*)nullptr, P, F, lo, hi, tg.x, tg.y, lt.x, qs, ps, al, mg);
}

// Names: flash_{decode,prefill}_r{R}_d{DC}_{dt}; the host picks R and DC = ceil(D / 128)
// (any R gives the same bits).
#define RX_INST_FLASH_RD(TN, T, R, DC)                                                   \
    RX_INSTANTIATE("flash_decode_r" #R "_d" #DC "_" #TN, flash_decode, T, R, DC)         \
    RX_INSTANTIATE("flash_prefill_r" #R "_d" #DC "_" #TN, flash_prefill, T, R, DC)
#define RX_INST_FLASH(TN, T)                                \
    RX_INST_FLASH_RD(TN, T, 1, 1)                           \
    RX_INST_FLASH_RD(TN, T, 1, 2)                           \
    RX_INST_FLASH_RD(TN, T, 2, 1)                           \
    RX_INST_FLASH_RD(TN, T, 2, 2)                           \
    RX_INST_FLASH_RD(TN, T, 4, 1)                           \
    RX_INST_FLASH_RD(TN, T, 4, 2)                           \
    RX_INST_FLASH_RD(TN, T, 8, 1)                           \
    RX_INST_FLASH_RD(TN, T, 8, 2)                           \
    RX_INSTANTIATE("flash_combine_" #TN, flash_combine, T)
RX_INST_FLASH(f32, RxF32)
RX_INST_FLASH(f16, RxF16)
RX_INST_FLASH(bf16, RxBF16)

// Echoes sizeof and the fields in declaration order: the kernels unit test checks
// FlashParams::to_bytes against the compiler's layout.
kernel void flash_params_layout(constant RxFlashParams& P [[buffer(0)]], device uint* y [[buffer(1)]],
                                uint i [[thread_position_in_grid]]) {
    if (i == 0) { y[0] = uint(sizeof(RxFlashParams)); y[1] = P.nseg; y[2] = P.mode; }
}
