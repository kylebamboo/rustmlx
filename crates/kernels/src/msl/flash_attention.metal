// Opt-in flash attention. Twin of crates/reference/src/flash_attention.rs; the definition is
// pinned in docs/FP_CONTRACT.md, "Flash attention (opt-in)": blocks of RX_FL_B keys (one
// simdgroup lane per key), segments of RX_FL_S keys, an online softmax per segment in block
// order, then segment partials merged in ascending order. Layouts as attention.metal (q/o
// [B, H, Tq, D] row-major; k/v [B, Hkv, Tk, D] rows contiguous, heads kv_hs apart; D <= 512).
//
// Decode body (rx_fl_body; the tiled prefill is below). A threadgroup (RX_FL_NT = 128 threads) owns
// up to R rows of one (b, kv head) GQA group (row r = g * Tq + i: query head hk * G + g,
// query i), so the group's query heads share every K and V read. Per segment:
//   1. scores of the segment's 128 keys for every row -> ps (thread t: key t, all rows: one
//      K row read feeds R dot chains);
//   2. one simdgroup per row: per block, max / skip / rescale / exp / butterfly sum
//      (steps 2.1-2.7, 2.9), then the segment merge coefficients (step 3);
//   3. thread t owns dims t + 128 c (c < DC) of every row: the block chains of step 2.8 (one V
//      read feeds R value chains), then step 3.
// Decode writes each segment's (m, l, o) as exact f32 partials and `flash_combine` merges
// them (or, with one segment, applies the merge itself).
//
// Speed without changing an op: every chain keeps its order; K and V values are loaded in
// batches ahead of the FMAs that consume them (a chain step waits only on its FMA); the
// per-row loops have compile-time bounds so their state stays in registers; in a block every
// live row sees in full, every row's chain runs without predicates and the skipped rows are
// restored afterwards; the combine loads each batch of partials before its merges.
// Decode schedule, measured on M3 Ultra (H 32, Hkv 8, D 128, bf16, Tq 1): 128 threads with one
// key / one dim per thread beat 256 threads (which loaded each K row and V element twice);
// per-FMA predicates and per-FMA threadgroup reads of p in the chains were the main costs.
// The prefill schedule (below) instead tiles registers (the dense matmul's register-blocking
// lesson, docs/MATMUL_TUNING.md): 16 rows per threadgroup of 256 threads (128 for f32 with
// D <= 128); a score thread runs 4 rows x 1 or 2 keys (each K value feeds 4 chains, each q read
// 1 or 2), a value thread 2 or 4 rows x 4 dims (each V value feeds 2 or 4 chains, each p read 4).

#define RX_FL_B 32u
#define RX_FL_S 128u
#define RX_FL_NB (RX_FL_S / RX_FL_B)
#define RX_FL_NT 128u  // = RX_FL_S: one key per thread
#define RX_FL_SG (RX_FL_NT / RX_SIMD)
// threadgroup q row width for DC = ceil(D / 128) dims per thread (DC 1, 2: 256; DC 4: 512)
#define RX_FL_QW(DC) ((DC) > 2u ? 128u * (DC) : 256u)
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

// Per-dispatch constants beyond RxAttnParams. Mirrors `kernels::FlashParams` (layout checked by
// flash_params_layout below).
struct RxFlashParams {
    uint nseg;   // decode: partials per row (dispatched segments); prefill: ceil(Tk / RX_FL_S)
    uint mode;   // 0: write segment partials (decode, nseg > 1); 1: final output; 2: prefill
                 // running every segment (a test knob: the skipped segments change nothing)
    uint sinks;  // KV cache (docs/FP_CONTRACT_FLASH_KV.md): sinks S, ring rows R (0: none)
    uint ring;
    uint nsk;    // decode: dispatched segment x is x (x < nsk) or wseg + x - nsk
    uint wseg;
    uint row_len;  // K/V storage elements per key row (D; packed rows: their u32 words)
    uint group;    // packed rows: values per group
};

// The visible keys of a row at query position `pos`: j < v.x (the sinks), or v.y <= j < v.z
// (the causal / sliding-window run). Blocks and segments stay over key positions.
static inline uint3 rx_fl_vis_range(constant RxAttnParams& P, constant RxFlashParams& F, uint pos) {
    if (P.masked == 0) return uint3(0u, 0u, P.tk);
    const uint hi = min(pos + 1u, P.tk);
    const uint lo = (P.window != 0 && pos + 1u > P.window) ? pos + 1u - P.window : 0u;
    return uint3(min(F.sinks, hi), lo, hi);
}
static inline bool rx_fl_vis(uint3 v, uint j) { return j < v.x || (j >= v.y && j < v.z); }
// every key of [a, b) (b > a) is visible
static inline bool rx_fl_covers(uint3 v, uint a, uint b) { return b <= v.x || (v.y <= a && b <= v.z); }
// storage row of key position j: sinks at their own rows, then a ring of F.ring rows
static inline uint rx_fl_row(constant RxFlashParams& F, uint j) {
    return (F.ring == 0u || j < F.sinks) ? j : F.sinks + (j - F.sinks) % F.ring;
}

// K/V row readers (KS): value dd of a key row, `at`, or N consecutive values from d0, `run` (d0 a
// multiple of N; N divides the group). RxFlDense: D dtype values. RxFlQ8: a packed 8-bit row of
// the quantised cache (docs/FP_CONTRACT_FLASH_KV.md "Flash + quantised"): D / 4 value words, then
// per group (s | b << 16) for 16-bit dtypes or (s, b) for f32; value k = R(fma(s, q_k, b)),
// exactly reference::kvcache::dequant_at.
// KV: the storage type of the rows (T, or f16/bf16 under f32 T: a 16-bit KV store widened
// exactly, docs/FP_CONTRACT_KV_DTYPE.md).
template <typename T, typename KV = T>
struct RxFlDense {
    typedef typename KV::bits elem;
    static float at(device const elem* row, uint dd, constant RxAttnParams& P, constant RxFlashParams& F) { return KV::load(row[dd]); }
    template <uint N>
    static void run(device const elem* row, uint d0, thread float* x, constant RxAttnParams& P, constant RxFlashParams& F) {
        _Pragma("unroll") for (uint u = 0; u < N; ++u) x[u] = KV::load(row[d0 + u]);
    }
};

template <typename T>
struct RxFlQ8 {
    typedef uint elem;
    static void param(device const uint* row, uint vw, uint g, thread float& s, thread float& b) {
        if (sizeof(typename T::bits) == 4) {
            s = T::load(typename T::bits(row[vw + 2u * g]));
            b = T::load(typename T::bits(row[vw + 2u * g + 1u]));
        } else {
            const uint w = row[vw + g];
            s = T::load(typename T::bits(w & 0xffffu));
            b = T::load(typename T::bits(w >> 16));
        }
    }
    static float at(device const uint* row, uint dd, constant RxAttnParams& P, constant RxFlashParams& F) {
        float s, b;
        param(row, P.d / 4u, dd / F.group, s, b);
        return rx_round<T>(fma(s, float((row[dd / 4u] >> (8u * (dd % 4u))) & 255u), b));
    }
    template <uint N>
    static void run(device const uint* row, uint d0, thread float* x, constant RxAttnParams& P, constant RxFlashParams& F) {
        float s, b;
        param(row, P.d / 4u, d0 / F.group, s, b);
        _Pragma("unroll") for (uint w = 0; w < N / 4u; ++w) {
            const uint word = row[d0 / 4u + w];
            _Pragma("unroll") for (uint u = 0; u < 4u; ++u) x[4u * w + u] = rx_round<T>(fma(s, float((word >> (8u * u)) & 255u), b));
        }
    }
};

// R rows per threadgroup; DC output dims per thread (dims t + 128 c, c < DC; DC 1, 2 or 4:
// D <= 512, docs/FP_CONTRACT_FLASH_KV.md "Head dims above 256").
// Thread t owns key js + t of every segment (scores of all R rows: one K row read feeds R
// dot chains) and dims t + 128 c (all R rows: one V read feeds R value chains).
template <typename T, typename KS, uint R, uint DC>
static void rx_fl_body(device const typename T::bits* Q, device const typename KS::elem* K,
                       device const typename KS::elem* V, device typename T::bits* O, device float* part,
                       constant RxAttnParams& P, constant RxFlashParams& F,
                       uint seg_lo, uint seg_hi, uint pslot, uint chunk, uint bz, uint t,
                       threadgroup float (*qs)[RX_FL_QW(DC)], threadgroup float (*ps)[RX_FL_S],
                       threadgroup float (*al)[RX_FL_NB], threadgroup float* mg, threadgroup uint* rw) {
    // mg per row: [0] merge a, [1] merge c, [2] merge skip (0/1), [3] L, [4] segment m, [5] segment l
    constexpr uint KR = (R + RX_FL_SG - 1) / RX_FL_SG; // rows per simdgroup (rows sg + 4k)
    // 8-element K/V load batches (KU = 8, Phase 3 VU = 8 with unpredicated full-block path):
    // 16-element batches + predicated Phase 3 half->float loads crossed a register-occupancy cliff
    // on M3 Ultra (`bench_flash 32 8 30 --f32 --kv-dtype=all`), making f16 KV slower than f32.
    // At Tq 1 Tk 8192 / 32768 (median us, same bits): f16 280.3 -> 77.9 / 502.9 -> 241.8 (2.1x,
    // now faster than bf16), bf16 97.8 -> 81.3 / 294.3 -> 253.3, f32 163.7 -> 90.3 / 518.3 -> 404.6.
    constexpr uint KU = 8u;
    const uint lane = t % RX_SIMD, sg = t / RX_SIMD;   // 1-D threadgroup, 32-wide simdgroups
    const uint G = P.h / P.hkv, rows = G * P.tq, b = bz / P.hkv, hk = bz % P.hkv;
    const uint r0 = chunk * R, nr = min(R, rows - r0), D = P.d;
    device const typename KS::elem* kb = K + ulong(bz) * P.kv_hs;
    device const typename KS::elem* vb = V + ulong(bz) * P.kv_hs;
    const uint RL = F.row_len;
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
    uint3 vis_r[R];  // visible keys of each row
    float Og[R][DC];
    _Pragma("unroll") for (uint r = 0; r < R; ++r) {
        vis_r[r] = rx_fl_vis_range(P, F, RX_FL_POS(r));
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
                vis[r] = r < nr && rx_fl_vis(vis_r[r], j);
                any = any || vis[r];
                acc[r] = 0.0f;
            }
            const uint jr = rx_fl_row(F, min(j, P.tk - 1u));  // a key past Tk is never visible
            rw[t] = jr;
            if (any) {
                device const typename KS::elem* kr = kb + ulong(jr) * RL;
                const uint dfull = D - D % KU;
                for (uint d0 = 0; d0 < dfull; d0 += KU) {
                    float kv[KU];
                    KS::template run<KU>(kr, d0, kv, P, F);
                    _Pragma("unroll") for (uint u = 0; u < KU; ++u) {
                        _Pragma("unroll") for (uint r = 0; r < R; ++r) acc[r] = fma(qs[r][d0 + u], kv[u], acc[r]);
                    }
                }
                for (uint dd = dfull; dd < D; ++dd) {
                    const float kv = KS::at(kr, dd, P, F);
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
            for (uint blk = 0; blk < RX_FL_NB && blk * RX_FL_B < nk; ++blk) {
                const uint jb = js + blk * RX_FL_B, je = min(nk - blk * RX_FL_B, RX_FL_B);
                // Skipped rows (and rows past nr) run the unconditional chains on don't-care
                // values and are restored afterwards: no predicate in the hot loop.
                bool live[R];
                float keep[R];
                bool full = true;  // every live row sees every key of the block
                bool anyl = false;
                _Pragma("unroll") for (uint r = 0; r < R; ++r) {
                    live[r] = r < nr && as_type<uint>(al[r][blk]) != RX_FL_SKIP;
                    anyl = anyl || live[r];
                    keep[r] = Os[r];
                    Os[r] = Os[r] * al[r][blk];
                    full = full && (!live[r] || rx_fl_covers(vis_r[r], jb, jb + je));
                }
                if (!anyl) {  // no row sees the block (e.g. a gap block): its V is never read
                    _Pragma("unroll") for (uint r = 0; r < R; ++r) Os[r] = keep[r];
                    continue;
                }
                if (full && je == RX_FL_B) {
                    for (uint h0 = 0; h0 < RX_FL_B; h0 += 8u) {
                        float vv[8];
                        _Pragma("unroll") for (uint u = 0; u < 8u; ++u) vv[u] = KS::at(vb + ulong(rw[blk * RX_FL_B + h0 + u]) * RL, dd, P, F);
                        _Pragma("unroll") for (uint u = 0; u < 8u; ++u) {
                            _Pragma("unroll") for (uint r = 0; r < R; ++r) Os[r] = fma(ps[r][blk * RX_FL_B + h0 + u], vv[u], Os[r]);
                        }
                    }
                } else {
                    for (uint u = 0; u < je; ++u) {
                        const uint j = jb + u;
                        const float v = KS::at(vb + ulong(rw[blk * RX_FL_B + u]) * RL, dd, P, F);
                        _Pragma("unroll") for (uint r = 0; r < R; ++r)
                            if (rx_fl_vis(vis_r[r], j)) Os[r] = fma(ps[r][blk * RX_FL_B + u], v, Os[r]);
                    }
                }
                _Pragma("unroll") for (uint r = 0; r < R; ++r) Os[r] = live[r] ? Os[r] : keep[r];
            }
            _Pragma("unroll") for (uint r = 0; r < R; ++r) {
                if (r >= nr) continue;
                if (F.mode == 0) {
                    device float* pp = part + (RX_FL_GROW(r) * F.nseg + pslot) * (D + 2);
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

#define RX_FL_TG_MEM(R, DC)                     \
    threadgroup float qs[R][RX_FL_QW(DC)];      \
    threadgroup float ps[R][RX_FL_S];           \
    threadgroup float al[R][RX_FL_NB];          \
    threadgroup float mg[R * 6];                \
    threadgroup uint rw[RX_FL_S];

// Decode: grid (nseg, ceil(G * Tq / R), B * Hkv) threadgroups of RX_FL_NT. Threadgroup x
// computes segment x (x < nsk) or wseg + x - nsk (a KV cache's sink segments, then its window's:
// the others are skipped by step 3 for every row); mode 0 writes its partial to slot x, mode 1
// (nseg == 1) the final rows.
template <typename T, typename KS, uint R, uint DC>
[[kernel]] void flash_decode(device const typename T::bits* Q [[buffer(0)]],
                             device const typename KS::elem* K [[buffer(1)]],
                             device const typename KS::elem* V [[buffer(2)]],
                             device typename T::bits*       O [[buffer(3)]],
                             constant RxAttnParams&         P [[buffer(4)]],
                             constant RxFlashParams&        F [[buffer(5)]],
                             device float*               part [[buffer(6)]],
                             uint3 tg [[threadgroup_position_in_grid]],
                             uint3 lt [[thread_position_in_threadgroup]]) {
    RX_FL_TG_MEM(R, DC)
    const uint seg = tg.x < F.nsk ? tg.x : F.wseg + (tg.x - F.nsk);
    rx_fl_body<T, KS, R, DC>(Q, K, V, O, part, P, F, seg, seg + 1, tg.x, tg.y, tg.z, lt.x, qs, ps, al, mg, rw);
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


// Decode & combine instantiations (prefill instantiations live in flash_attention_prefill.metal).
#define RX_INST_FLASH_RD(TN, Q, T, KS, R, DC) \
    RX_INSTANTIATE("flash_decode" Q "_r" #R "_d" #DC "_" #TN, flash_decode, T, KS, R, DC)
#define RX_INST_FLASH_DEC_KS(TN, Q, T, KS) \
    RX_INST_FLASH_RD(TN, Q, T, KS, 1, 1)   \
    RX_INST_FLASH_RD(TN, Q, T, KS, 1, 2)   \
    RX_INST_FLASH_RD(TN, Q, T, KS, 2, 1)   \
    RX_INST_FLASH_RD(TN, Q, T, KS, 2, 2)   \
    RX_INST_FLASH_RD(TN, Q, T, KS, 4, 1)   \
    RX_INST_FLASH_RD(TN, Q, T, KS, 4, 2)   \
    RX_INST_FLASH_RD(TN, Q, T, KS, 8, 1)   \
    RX_INST_FLASH_RD(TN, Q, T, KS, 8, 2)   \
    RX_INST_FLASH_RD(TN, Q, T, KS, 1, 4)   \
    RX_INST_FLASH_RD(TN, Q, T, KS, 2, 4)   \
    RX_INST_FLASH_RD(TN, Q, T, KS, 4, 4)   \
    RX_INST_FLASH_RD(TN, Q, T, KS, 8, 4)
#define RX_INST_FLASH_DEC(TN, T)                        \
    RX_INST_FLASH_DEC_KS(TN, "", T, RxFlDense<T>)       \
    RX_INST_FLASH_DEC_KS(TN, "_q8", T, RxFlQ8<T>)       \
    RX_INSTANTIATE("flash_combine_" #TN, flash_combine, T)
RX_INST_FLASH_DEC(f32, RxF32)
RX_INST_FLASH_DEC(f16, RxF16)
RX_INST_FLASH_DEC(bf16, RxBF16)
typedef RxFlDense<RxF32, RxF16> RxFlDenseF32KvF16;
typedef RxFlDense<RxF32, RxBF16> RxFlDenseF32KvBF16;
RX_INST_FLASH_DEC_KS(f32_kvf16, "", RxF32, RxFlDenseF32KvF16)
RX_INST_FLASH_DEC_KS(f32_kvbf16, "", RxF32, RxFlDenseF32KvBF16)

// Echoes sizeof and the fields in declaration order: the kernels unit test checks
// FlashParams::to_bytes against the compiler's layout.
kernel void flash_params_layout(constant RxFlashParams& P [[buffer(0)]], device uint* y [[buffer(1)]],
                                uint i [[thread_position_in_grid]]) {
    if (i == 0) {
        y[0] = uint(sizeof(RxFlashParams));
        y[1] = P.nseg; y[2] = P.mode; y[3] = P.sinks; y[4] = P.ring; y[5] = P.nsk; y[6] = P.wseg;
        y[7] = P.row_len; y[8] = P.group;
    }
}
