// Tiled FlashAttention prefill schedule (concatenated immediately after flash_attention.metal).

// Prefill (Tq > 4): a register-tiled schedule of the same steps. Grid (ceil(G * Tq / R),
// B * Hkv) threadgroups of NT threads (RX_FT_NT = 256; RX_FT_NT_F32 = 128 for f32 Q and K/V with D <= 128) and
// R = 16 rows of one GQA group. Each segment is processed in chunks of KC = 64 keys (2 whole
// blocks), so the scores fit in threadgroup memory:
//   1. scores: thread (qy, kx) runs the dot chains of rows 4 qy .. 4 qy + 3 against R * KC / (4 NT)
//      keys of the chunk (each chain in d order: one K element feeds 4 rows' chains);
//   2. one simdgroup per row: steps 2.1-2.7 and 2.9 for the chunk's blocks in order (lane = key,
//      the decode body's code), then, after the segment's last chunk, the step 3 coefficients;
//   3. thread (ry, dx) owns PR = R * DP / (4 NT) rows and dims 4 dx .. 4 dx + 3: the block chains
//      of step 2.8 (each in key order), then, after the last chunk, step 3.
// A thread's segment partials o and merged O stay in registers. Segments run from the first one a
// sliding window lets any row see to the last one at or before the last row's position (the others
// have m = -inf for every row: step 3 skips them). Every chain keeps the definition's order, so the
// bits equal the decode schedule's and the reference's for any tile.
// Sweeps on M3 Ultra (Tq 2048 at depth 0 / 32k / 64k, H 32 / Hkv 8 / D 128; PERFORMANCE.md, "Flash
// attention (opt-in)"): bf16 is fastest with 256 threads (2 rows x 4 dims per value thread), f32
// with 128 (4 rows x 4 dims; 256 threads were 17% slower than the earlier 8-row schedule there);
// 32 or 8 rows, 64 threads, 32- or 128-key chunks, 8 or 16 rows per score thread were slower;
// vector K/V loads (vec4: same, vec2: slower) and a max_total_threads_per_threadgroup bound
// changed nothing. Head dims 257..512 (DC = 4, DP = 512) take R = 8 rows and one 128-key chunk
// per segment (RX_FT_R_WIDE, RX_FT_KC_WIDE): 16 rows of 512 dims would need 32 KiB of q tile
// alone, the threadgroup memory limit (docs/FP_CONTRACT_FLASH_KV.md "Head dims above 256"). Threadgroup tiles are plain float arrays written one element per thread: a
// float4-typed tile written per component by different threads compiles to a 16-byte
// read-modify-write and loses updates.
#define RX_FT_NT 256      // threads; f32 Q and K/V with D <= 128: RX_FT_NT_F32
#define RX_FT_NT_F32 128
#define RX_FT_R 16
#define RX_FT_KC 64u
#define RX_FT_R_WIDE 8
#define RX_FT_KC_WIDE 128u

#define RX_FT_TG_MEM(R, DP, KC)  \
    threadgroup float qs[R][DP]; \
    threadgroup float ps[R][KC]; \
    threadgroup float al[R][RX_FL_NB]; \
    threadgroup float mg[R * 6];     \
    threadgroup uint rw[KC];

template <typename T, typename KS, uint R, uint DC, uint NT, uint KC>
static void rx_ft_body(device const typename T::bits* Q, device const typename KS::elem* K,
                       device const typename KS::elem* V, device typename T::bits* O,
                       constant RxAttnParams& P, constant RxFlashParams& F, uint2 tg, uint2 lt,
                       threadgroup float (*qs)[128u * DC], threadgroup float (*ps)[KC],
                       threadgroup float (*al)[RX_FL_NB], threadgroup float* mg, threadgroup uint* rw) {
    constexpr uint DP = 128u * DC;                  // padded head dim
    constexpr uint QR = 4u;                         // rows per score thread
    constexpr uint SK = R * KC / (QR * NT);         // keys per score thread
    constexpr uint KH = KC / SK;                    // a score thread's keys: kx + KH h
    constexpr uint NCH = RX_FL_S / KC;              // chunks per segment
    constexpr uint BPC = KC / RX_FL_B;              // blocks per chunk
    constexpr uint NSG = NT / RX_SIMD;
    constexpr uint KR = R / NSG;                    // softmax rows per simdgroup (rows sg + NSG k)
    constexpr uint DX = DP / 4u;                    // dim quads
    constexpr uint PR = R * DX / NT;                // rows per value thread (4 dims each)
    constexpr uint QU = 8u;                         // d values per K load batch
    static_assert((R / PR) * DX == NT && (R / QR) * KH == NT && NCH * KC == RX_FL_S && KR * NSG == R, "tiles");
    // mg per row as rx_fl_body: a, c, skip, L, segment m, segment l

    const uint t = lt.x, lane = t % RX_SIMD, sg = t / RX_SIMD;
    const uint G = P.h / P.hkv, rows = G * P.tq, bz = tg.y, b = bz / P.hkv, hk = bz % P.hkv;
    const uint r0 = tg.x * R, nr = min(R, rows - r0), D = P.d, TK = P.tk;
    device const typename KS::elem* kb = K + ulong(bz) * P.kv_hs;
    device const typename KS::elem* vb = V + ulong(bz) * P.kv_hs;
    const uint RL = F.row_len;
    #define RX_FT_GROW(r) ((ulong(b) * P.h + hk * G + (r0 + (r)) / P.tq) * P.tq + (r0 + (r)) % P.tq)
    #define RX_FT_POS(r) (P.offset + (r0 + (r)) % P.tq)

    // segments run: [0, nsk) (a KV cache's sinks), then [lo, hi); nsk <= lo <= hi
    uint lo = 0, hi = F.nseg, nsk = 0;
    if (P.masked != 0 && F.mode != 2u) {
        const uint r1 = r0 + nr - 1u;
        const bool wrap = r0 / P.tq != r1 / P.tq;
        const uint pmin = P.offset + (wrap ? 0u : r0 % P.tq), pmax = P.offset + (wrap ? P.tq - 1u : r1 % P.tq);
        hi = min(hi, pmax / RX_FL_S + 1u);
        if (P.window != 0 && pmin + 1u > P.window) lo = min(hi, (pmin + 1u - P.window) / RX_FL_S);
        nsk = min(lo, (min(F.sinks, pmax + 1u) + RX_FL_S - 1u) / RX_FL_S);
    }

    for (uint e = t; e < R * DP; e += NT) {
        const uint r = e / DP, dd = e % DP;
        qs[r][dd] = (r < nr && dd < D) ? T::load(Q[RX_FT_GROW(r) * D + dd]) : 0.0f;
    }
    float Mr[KR], Lr[KR], ms[KR], ls[KR];
    _Pragma("unroll") for (uint k = 0; k < KR; ++k) {
        Mr[k] = -INFINITY;
        Lr[k] = 0.0f;
        if (lane == 0) mg[(sg + NSG * k) * 6 + 3] = 0.0f;
    }
    // score thread (qy, kx): rows 4 qy + i; value thread (ry, dx): rows PR ry + i, dims 4 dx + c
    const uint kx = t % KH, qy = t / KH, dx = t % DX, ry = t / DX, d0 = 4u * dx;
    uint3 qvis[QR], pvis[PR];
    bool prow[PR];
    float Og[PR][4], Os[PR][4];
    _Pragma("unroll") for (uint i = 0; i < QR; ++i)
        qvis[i] = QR * qy + i < nr ? rx_fl_vis_range(P, F, RX_FT_POS(QR * qy + i)) : uint3(0u);
    _Pragma("unroll") for (uint i = 0; i < PR; ++i) {
        prow[i] = PR * ry + i < nr;
        pvis[i] = prow[i] ? rx_fl_vis_range(P, F, RX_FT_POS(PR * ry + i)) : uint3(0u);
        _Pragma("unroll") for (uint c = 0; c < 4; ++c) Og[i][c] = 0.0f;
    }
    const bool dact = d0 < D;  // this value thread owns at least one dim
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint seg = nsk > 0u ? 0u : lo; seg < hi; seg = seg + 1u == nsk ? lo : seg + 1u) {
        const uint js = seg * RX_FL_S;
        const uint nch = min(NCH, (TK - js + KC - 1u) / KC);  // chunks holding keys < Tk
        _Pragma("unroll") for (uint k = 0; k < KR; ++k) {
            ms[k] = -INFINITY;
            ls[k] = 0.0f;
        }
        _Pragma("unroll") for (uint i = 0; i < PR; ++i)
            _Pragma("unroll") for (uint c = 0; c < 4; ++c) Os[i][c] = 0.0f;
        for (uint ch = 0; ch < nch; ++ch) {
            const uint jc = js + ch * KC;
            for (uint e = t; e < KC; e += NT) rw[e] = rx_fl_row(F, min(jc + e, TK - 1u));
            // 1. scores (masked or past Tk: -inf, not computed)
            {
                bool vk[QR][SK];
                bool any = false;
                float ac[QR][SK];
                device const typename KS::elem* kr[SK];
                _Pragma("unroll") for (uint h = 0; h < SK; ++h) {
                    const uint j = jc + kx + KH * h;
                    // a key past Tk is never visible; its row is clamped in range and discarded
                    kr[h] = kb + ulong(rx_fl_row(F, min(j, TK - 1u))) * RL;
                    _Pragma("unroll") for (uint i = 0; i < QR; ++i) {
                        vk[i][h] = rx_fl_vis(qvis[i], j);
                        any = any || vk[i][h];
                        ac[i][h] = 0.0f;
                    }
                }
                if (any) {
                    const uint dfull = D - D % QU;
                    for (uint dq = 0; dq < dfull; dq += QU) {
                        float x[SK][QU];
                        _Pragma("unroll") for (uint h = 0; h < SK; ++h)
                            KS::template run<QU>(kr[h], dq, x[h], P, F);
                        _Pragma("unroll") for (uint u = 0; u < QU; ++u) {
                            _Pragma("unroll") for (uint i = 0; i < QR; ++i) {
                                const float q = qs[QR * qy + i][dq + u];
                                _Pragma("unroll") for (uint h = 0; h < SK; ++h) ac[i][h] = fma(q, x[h][u], ac[i][h]);
                            }
                        }
                    }
                    for (uint dd = dfull; dd < D; ++dd) {
                        float x[SK];
                        _Pragma("unroll") for (uint h = 0; h < SK; ++h) x[h] = KS::at(kr[h], dd, P, F);
                        _Pragma("unroll") for (uint i = 0; i < QR; ++i)
                            _Pragma("unroll") for (uint h = 0; h < SK; ++h) ac[i][h] = fma(qs[QR * qy + i][dd], x[h], ac[i][h]);
                    }
                }
                _Pragma("unroll") for (uint i = 0; i < QR; ++i) {
                    _Pragma("unroll") for (uint h = 0; h < SK; ++h) {
                        float s = -INFINITY;
                        if (vk[i][h]) {
                            s = rx_round<T>(ac[i][h]);
                            s = rx_round<T>(s * P.scale);
                            if (P.masked != 0) s = rx_round<T>(s == 0.0f ? 0.0f : s);  // R(s + +0)
                            s = rx_flush(s);
                        }
                        ps[QR * qy + i][kx + KH * h] = s;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // 2. online softmax over the chunk's blocks, one simdgroup per row
            _Pragma("unroll") for (uint k = 0; k < KR; ++k) {
                const uint r = sg + NSG * k;
                if (r >= nr) continue;
                float m = ms[k], l = ls[k];
                for (uint bb = 0; bb < BPC; ++bb) {
                    const uint blk = ch * BPC + bb, j = jc + bb * RX_FL_B + lane;
                    const float s = ps[r][bb * RX_FL_B + lane];  // -inf past Tk
                    const float mb = rx_fl_simd_max(s);
                    if (mb == -INFINITY) {  // skipped (also blocks past Tk)
                        if (lane == 0) al[r][blk] = as_type<float>(RX_FL_SKIP);
                        continue;
                    }
                    const float mn = rx_max(m, mb);
                    const float a = rx_exp(m - mn);
                    const float p = j < TK ? rx_exp(s - mn) : 0.0f;
                    ps[r][bb * RX_FL_B + lane] = p;
                    l = fma(l, a, rx_fl_simd_sum(p));
                    if (lane == 0) al[r][blk] = a;
                    m = mn;
                }
                ms[k] = m;
                ls[k] = l;
                if (ch + 1u == nch && lane == 0) {  // step 3 coefficients for this segment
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
            // 3. block chains (step 2.8) of PR rows x 4 dims
            for (uint bb = 0; bb < BPC && dact; ++bb) {
                const uint blk = ch * BPC + bb, jb = jc + bb * RX_FL_B;
                if (jb >= TK) break;
                const uint je = min(TK - jb, RX_FL_B);
                bool live[PR];
                bool full = je == RX_FL_B;  // every live row sees every key of the block
                bool anyl = false;
                _Pragma("unroll") for (uint i = 0; i < PR; ++i) {
                    const float a = al[PR * ry + i][blk];
                    live[i] = prow[i] && as_type<uint>(a) != RX_FL_SKIP;
                    anyl = anyl || live[i];
                    full = full && (!live[i] || rx_fl_covers(pvis[i], jb, jb + je));
                    _Pragma("unroll") for (uint c = 0; c < 4; ++c) Os[i][c] = live[i] ? Os[i][c] * a : Os[i][c];
                }
                if (!anyl) continue;  // none of this thread's rows sees the block: no V read
                threadgroup const uint* rb = rw + bb * RX_FL_B;  // storage rows of the block's keys
                const uint dn = min(D - d0, 4u);
                if (full && dn == 4u) {
                    for (uint h0 = 0; h0 < RX_FL_B; h0 += 4u) {
                        float vv[4][4], pp[PR][4];
                        _Pragma("unroll") for (uint u = 0; u < 4; ++u)
                            KS::template run<4>(vb + ulong(rb[h0 + u]) * RL, d0, vv[u], P, F);
                        _Pragma("unroll") for (uint i = 0; i < PR; ++i) {
                            _Pragma("unroll") for (uint u = 0; u < 4; ++u) pp[i][u] = ps[PR * ry + i][bb * RX_FL_B + h0 + u];
                        }
                        _Pragma("unroll") for (uint u = 0; u < 4; ++u)
                            _Pragma("unroll") for (uint i = 0; i < PR; ++i) {
                                if (!live[i]) continue;  // a skipped row's partial is unchanged
                                _Pragma("unroll") for (uint c = 0; c < 4; ++c) Os[i][c] = fma(pp[i][u], vv[u][c], Os[i][c]);
                            }
                    }
                } else {
                    for (uint u = 0; u < je; ++u) {
                        const uint j = jb + u;
                        float vv[4];
                        _Pragma("unroll") for (uint c = 0; c < 4; ++c) vv[c] = c < dn ? KS::at(vb + ulong(rb[u]) * RL, d0 + c, P, F) : 0.0f;
                        _Pragma("unroll") for (uint i = 0; i < PR; ++i) {
                            if (!live[i] || !rx_fl_vis(pvis[i], j)) continue;
                            const float p = ps[PR * ry + i][bb * RX_FL_B + u];
                            _Pragma("unroll") for (uint c = 0; c < 4; ++c) Os[i][c] = fma(p, vv[c], Os[i][c]);
                        }
                    }
                }
            }
            if (ch + 1u == nch) {  // step 3: merge the segment
                _Pragma("unroll") for (uint i = 0; i < PR; ++i) {
                    const uint r = PR * ry + i;
                    if (!prow[i] || mg[r * 6 + 2] != 0.0f) continue;
                    const float a = mg[r * 6 + 0], c = mg[r * 6 + 1];
                    _Pragma("unroll") for (uint cc = 0; cc < 4; ++cc) Og[i][cc] = fma(Og[i][cc], a, Os[i][cc] * c);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    _Pragma("unroll") for (uint i = 0; i < PR; ++i) {
        const uint r = PR * ry + i;
        if (!prow[i]) continue;
        _Pragma("unroll") for (uint c = 0; c < 4; ++c)
            if (d0 + c < D) O[RX_FT_GROW(r) * D + d0 + c] = T::store(Og[i][c] / mg[r * 6 + 3]);
    }
    #undef RX_FT_GROW
    #undef RX_FT_POS
}

#define RX_FT_ARGS                                              \
    device const typename T::bits* Q [[buffer(0)]],             \
    device const typename KS::elem* K [[buffer(1)]],            \
    device const typename KS::elem* V [[buffer(2)]],            \
    device typename T::bits*       O [[buffer(3)]],             \
    constant RxAttnParams&         P [[buffer(4)]],             \
    constant RxFlashParams&        F [[buffer(5)]],             \
    uint2 tg [[threadgroup_position_in_grid]],                  \
    uint2 lt [[thread_position_in_threadgroup]]

template <typename T, typename KS, uint R, uint DC, uint NT, uint KC>
[[kernel]] void flash_prefill(RX_FT_ARGS) {
    RX_FT_TG_MEM(R, 128u * DC, KC)
    rx_ft_body<T, KS, R, DC, NT, KC>(Q, K, V, O, P, F, tg, lt, qs, ps, al, mg, rw);
}


// Prefill instantiations: flash_prefill{,_q8}_r16_t{128,256}_d{1,2}_{dt}, flash_prefill{,_q8}_r8_t256_d4_{dt}.
#define RX_FT_STR2(x) #x
#define RX_FT_STR(x) RX_FT_STR2(x)
#define RX_INST_FLASH_PRE_KS(TN, Q, T, KS, NT1) \
    RX_INSTANTIATE("flash_prefill" Q "_r" RX_FT_STR(RX_FT_R) "_t" RX_FT_STR(NT1) "_d1_" #TN, flash_prefill, T, KS, RX_FT_R, 1, NT1, RX_FT_KC) \
    RX_INSTANTIATE("flash_prefill" Q "_r" RX_FT_STR(RX_FT_R) "_t" RX_FT_STR(RX_FT_NT) "_d2_" #TN, flash_prefill, T, KS, RX_FT_R, 2, RX_FT_NT, RX_FT_KC) \
    RX_INSTANTIATE("flash_prefill" Q "_r" RX_FT_STR(RX_FT_R_WIDE) "_t" RX_FT_STR(RX_FT_NT) "_d4_" #TN, flash_prefill, T, KS, RX_FT_R_WIDE, 4, RX_FT_NT, RX_FT_KC_WIDE)
#define RX_INST_FLASH_PRE(TN, T, NT1)                   \
    RX_INST_FLASH_PRE_KS(TN, "", T, RxFlDense<T>, NT1)  \
    RX_INST_FLASH_PRE_KS(TN, "_q8", T, RxFlQ8<T>, NT1)
RX_INST_FLASH_PRE(f32, RxF32, RX_FT_NT_F32)
RX_INST_FLASH_PRE(f16, RxF16, RX_FT_NT)
RX_INST_FLASH_PRE(bf16, RxBF16, RX_FT_NT)
RX_INST_FLASH_PRE_KS(f32_kvf16, "", RxF32, RxFlDenseF32KvF16, RX_FT_NT)
RX_INST_FLASH_PRE_KS(f32_kvbf16, "", RxF32, RxFlDenseF32KvBF16, RX_FT_NT)
