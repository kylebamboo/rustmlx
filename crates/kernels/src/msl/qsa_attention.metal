// Indirect-indexed QSA sparse GQA attention (docs/FP_CONTRACT_QWEN4.md §3.5).
// Equal, op for op and 0-ULP bit for bit, to `sparse_gqa_attention_gathered` over compacted
// ascending selected key indices `key_idx` [B, Tq, max_keys] and per-query counts `counts` [B, Tq],
// without materialising `[Tq, max_keys, D]` `TakeRows` K/V copies or host selection masks.

// Must match `kernels::QsaAttnParams::to_bytes`.
struct RxQsaAttnParams {
    uint b, h, hkv, tq, max_keys, cap, d;
    uint kv_bs, kv_hs; // elements between batches and KV heads in K/V
    uint q_i0, q_c;    // query chunk start `i0` and count `c` in this scratch pass
    uint g0, gc;       // GQA head-group slice base `g0` and slice width `gc` (`1 <= gc <= 8`)
    float scale;       // already rounded to T on the host
};

// Stage 1: S[((b * H + h) * q_c + il) * max_keys + m] = R_T(R_T(dot(q, K[idx])) * scale)
// for `0 <= m < counts[b, i]`, sharing each `K[idx]` load across `gc_cur <= 8` query heads.
// Dispatched as 3-D `(ceil(max_keys / RX_TG), B * Hkv * q_c, ceil(G / gc))` threadgroups of `RX_TG`.
// Each simdgroup cooperatively stages 16-column slices of its 32 selected K rows into padded
// threadgroup SRAM (`kt[8][32][17]`) via two 16-lane coalesced cache-sector reads per step, cutting
// L2/DRAM cache-line transactions 16x while accumulating `dd = 0..P.d-1` in exact `dot_chain` order.
template <typename T, typename KV>
[[kernel]] void qsa_scores(device const typename T::bits*  Q       [[buffer(0)]],
                           device const typename KV::bits* K       [[buffer(1)]],
                           device const uint*              key_idx [[buffer(2)]],
                           device const uint*              counts  [[buffer(3)]],
                           device typename T::bits*        S       [[buffer(4)]],
                           constant RxQsaAttnParams&       P       [[buffer(5)]],
                           uint3 tg   [[threadgroup_position_in_grid]],
                           uint3 lt   [[thread_position_in_threadgroup]],
                           uint  lane [[thread_index_in_simdgroup]],
                           uint  sg   [[simdgroup_index_in_threadgroup]]) {
    threadgroup typename T::bits qs[8][256];
    threadgroup typename KV::bits kt[RX_TG / RX_SIMD][RX_SIMD][17];
    const uint G = P.h / P.hkv;
    const uint g_base = P.g0 + tg.z * P.gc;
    if (g_base >= G) return;
    const uint gc_cur = min(P.gc, G - g_base);
    const uint tid = lt.x;
    const uint m = tg.x * RX_TG + tid;
    const uint q_grp = tg.y;
    const uint il = q_grp % P.q_c;
    const uint bhk = q_grp / P.q_c;
    const uint hk = bhk % P.hkv;
    const uint b = bhk / P.hkv;
    const uint i = P.q_i0 + il;

    for (uint g = 0u; g < gc_cur; ++g) {
        const uint h = hk * G + g_base + g;
        device const typename T::bits* q_ptr = Q + ((ulong(b) * P.h + h) * P.tq + i) * P.d;
        for (uint dd = tid; dd < P.d; dd += RX_TG) {
            qs[g][dd] = q_ptr[dd];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint cnt = min(counts[ulong(b) * P.tq + i], P.max_keys);
    if (tg.x * RX_TG + sg * RX_SIMD >= cnt) return; // uniform over simdgroup `sg`
    const bool valid_m = m < cnt;
    const uint idx = valid_m ? key_idx[(ulong(b) * P.tq + i) * P.max_keys + m] : P.cap;
    const bool valid_k = valid_m && (idx < P.cap);
    device const typename KV::bits* k_base = K + ulong(b) * P.kv_bs + ulong(hk) * P.kv_hs;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const uint sub_k = lane >> 4;
    const uint sub_d = lane & 15u;
    for (uint dd0 = 0u; dd0 < P.d; dd0 += 16u) {
        const uint d_chunk = min(16u, P.d - dd0);
        _Pragma("unroll") for (uint step = 0u; step < 16u; ++step) {
            const uint k0 = simd_shuffle(idx, ushort(2u * step));
            const uint k1 = simd_shuffle(idx, ushort(2u * step + 1u));
            const uint k_idx = sub_k == 0u ? k0 : k1;
            kt[sg][2u * step + sub_k][sub_d] = (k_idx < P.cap && sub_d < d_chunk)
                ? k_base[ulong(k_idx) * P.d + dd0 + sub_d]
                : typename KV::bits(0);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (valid_k) {
            if (d_chunk == 16u) {
                _Pragma("unroll") for (uint dr = 0u; dr < 16u; ++dr) {
                    const float kv = KV::load(kt[sg][lane][dr]);
                    const uint dd = dd0 + dr;
                    _Pragma("unroll") for (uint g = 0u; g < 8u; ++g) {
                        if (g < gc_cur) acc[g] = fma(T::load(qs[g][dd]), kv, acc[g]);
                    }
                }
            } else {
                for (uint dr = 0u; dr < d_chunk; ++dr) {
                    const float kv = KV::load(kt[sg][lane][dr]);
                    const uint dd = dd0 + dr;
                    _Pragma("unroll") for (uint g = 0u; g < 8u; ++g) {
                        if (g < gc_cur) acc[g] = fma(T::load(qs[g][dd]), kv, acc[g]);
                    }
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (!valid_m) return;
    if (!valid_k) {
        _Pragma("unroll") for (uint g = 0u; g < 8u; ++g) {
            if (g < gc_cur) {
                const uint h = hk * G + g_base + g;
                S[((ulong(b) * P.h + h) * P.q_c + il) * P.max_keys + m] = T::store(as_type<float>(CANONICAL_NAN_F32));
            }
        }
        return;
    }
    _Pragma("unroll") for (uint g = 0u; g < 8u; ++g) {
        if (g < gc_cur) {
            float s = rx_round<T>(acc[g]);
            s = rx_round<T>(s * P.scale);
            const uint h = hk * G + g_base + g;
            S[((ulong(b) * P.h + h) * P.q_c + il) * P.max_keys + m] = T::store(s);
        }
    }
}

// Stage 2: per `(b, h, il)` row (`B * H * q_c` threadgroups of `RX_TG` threads), exact 256-lane
// softmax over `0..counts[b, i]` in place.
template <typename T>
[[kernel]] void qsa_softmax(device typename T::bits*  S      [[buffer(0)]],
                            device const uint*        counts [[buffer(1)]],
                            constant RxQsaAttnParams& P      [[buffer(2)]],
                            uint row  [[threadgroup_position_in_grid]],
                            uint t    [[thread_position_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint sg   [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partial[RX_TG / RX_SIMD];
    const uint il = row % P.q_c;
    const uint b = row / (P.h * P.q_c);
    const uint i = P.q_i0 + il;
    const uint cnt = min(counts[ulong(b) * P.tq + i], P.max_keys);
    if (cnt == 0) return;
    device typename T::bits* s_row = S + ulong(row) * P.max_keys;
    float m = -INFINITY;
    for (uint j = t; j < cnt; j += RX_TG) m = rx_max(m, rx_flush(T::load(s_row[j])));
    m = rx_tg_max(m, partial, lane, sg);
    float s = 0.0f;
    for (uint j = t; j < cnt; j += RX_TG) s = s + rx_exp(T::load(s_row[j]) - m);
    s = rx_tg_sum(s, partial, lane, sg);
    for (uint j = t; j < cnt; j += RX_TG) s_row[j] = T::store(rx_exp(T::load(s_row[j]) - m) / s);
}

// Stage 3: O[b, h, i, dd] = dot_chain(m = 0..cnt-1, p[m], V[idx[m], dd]).
// 32-lane single-simdgroup (`MTLSize(RX_SIMD, 1, 1)`) over 3-D threadgroup grid
// `(ceil(d / 32), B * Hkv * q_c, ceil(G / gc))`: coalesces `key_idx` and `S` across 32 keys
// via `simd_shuffle`, coalesces `V[idx, dd_base .. dd_base + 32]` into one cache line per key,
// and expands decode occupancy from 2 TGs to >= 128 TGs while preserving exact `m = 0..cnt-1`
// `dot_chain` order (`0-ULP`).
template <typename T, typename KV>
[[kernel]] void qsa_pv(device const typename T::bits*  S       [[buffer(0)]],
                       device const typename KV::bits* V       [[buffer(1)]],
                       device const uint*              key_idx [[buffer(2)]],
                       device const uint*              counts  [[buffer(3)]],
                       device typename T::bits*        O       [[buffer(4)]],
                       constant RxQsaAttnParams&       P       [[buffer(5)]],
                       uint3 tg   [[threadgroup_position_in_grid]],
                       uint  lane [[thread_index_in_simdgroup]]) {
    const uint dd = tg.x * RX_SIMD + lane;
    const uint q_grp = tg.y;
    const uint G = P.h / P.hkv;
    const uint g_base = P.g0 + tg.z * P.gc;
    if (q_grp >= P.b * P.hkv * P.q_c || g_base >= G) return;
    const uint gc_cur = min(P.gc, G - g_base);
    const uint il = q_grp % P.q_c;
    const uint bhk = q_grp / P.q_c;
    const uint hk = bhk % P.hkv;
    const uint b = bhk / P.hkv;
    const uint i = P.q_i0 + il;
    const uint cnt = min(counts[ulong(b) * P.tq + i], P.max_keys);
    if (cnt == 0u) {
        if (dd < P.d) {
            for (uint g = 0u; g < gc_cur; ++g) {
                const uint h = hk * G + g_base + g;
                O[((ulong(b) * P.h + h) * P.tq + i) * P.d + dd] = T::store(as_type<float>(CANONICAL_NAN_F32));
            }
        }
        return;
    }
    device const uint* idx_row = key_idx + (ulong(b) * P.tq + i) * P.max_keys;
    device const typename KV::bits* v_head = V + ulong(b) * P.kv_bs + ulong(hk) * P.kv_hs;
    const ulong p_stride = ulong(P.q_c) * P.max_keys;
    device const typename T::bits* p0 = S + ((ulong(b) * P.h + hk * G + g_base) * P.q_c + il) * P.max_keys;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (gc_cur == 1u) {
        for (uint m0 = 0u; m0 < cnt; m0 += RX_SIMD) {
            const uint m_lane = m0 + lane;
            const uint idx_lane = m_lane < cnt ? idx_row[m_lane] : 0u;
            const float p0_lane = m_lane < cnt ? T::load(p0[m_lane]) : 0.0f;
            const uint chunk = min(uint(RX_SIMD), cnt - m0);
            if (chunk == RX_SIMD) {
                // Compile-time immediate `simd_shuffle` lanes + 16-way independent V load prefetch
                // hide memory latency at 128-simdgroup decode occupancy while folding `u = 0..31`
                // in exact `dot_chain` order (`0-ULP`).
                _Pragma("unroll") for (uint half_c = 0u; half_c < 2u; ++half_c) {
                    uint idx_b[16];
                    float p_b[16];
                    _Pragma("unroll") for (uint u = 0u; u < 16u; ++u) {
                        const ushort sl = ushort(half_c * 16u + u);
                        idx_b[u] = simd_shuffle(idx_lane, sl);
                        p_b[u] = simd_shuffle(p0_lane, sl);
                    }
                    if (dd < P.d) {
                        float vv_b[16];
                        _Pragma("unroll") for (uint u = 0u; u < 16u; ++u) {
                            vv_b[u] = idx_b[u] < P.cap
                                ? KV::load(v_head[ulong(idx_b[u]) * P.d + dd])
                                : as_type<float>(CANONICAL_NAN_F32);
                        }
                        _Pragma("unroll") for (uint u = 0u; u < 16u; ++u) {
                            acc[0] = fma(p_b[u], vv_b[u], acc[0]);
                        }
                    }
                }
            } else {
                for (uint u = 0u; u < chunk; ++u) {
                    const uint idx = simd_shuffle(idx_lane, ushort(u));
                    const float p0_u = simd_shuffle(p0_lane, ushort(u));
                    if (dd < P.d) {
                        const float vv = idx < P.cap ? KV::load(v_head[ulong(idx) * P.d + dd])
                                                     : as_type<float>(CANONICAL_NAN_F32);
                        acc[0] = fma(p0_u, vv, acc[0]);
                    }
                }
            }
        }
    } else {
        for (uint m0 = 0u; m0 < cnt; m0 += RX_SIMD) {
            const uint m_lane = m0 + lane;
            const uint idx_lane = m_lane < cnt ? idx_row[m_lane] : 0u;
            float p_lane[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            if (m_lane < cnt) {
                _Pragma("unroll") for (uint g = 0u; g < 8u; ++g) {
                    if (g < gc_cur) p_lane[g] = T::load(p0[ulong(g) * p_stride + m_lane]);
                }
            }
            const uint chunk = min(uint(RX_SIMD), cnt - m0);
            if (chunk == RX_SIMD) {
                _Pragma("unroll") for (uint batch = 0u; batch < 4u; ++batch) {
                    uint idx_b[8];
                    _Pragma("unroll") for (uint u = 0u; u < 8u; ++u) {
                        idx_b[u] = simd_shuffle(idx_lane, ushort(batch * 8u + u));
                    }
                    float vv_b[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                    if (dd < P.d) {
                        _Pragma("unroll") for (uint u = 0u; u < 8u; ++u) {
                            vv_b[u] = idx_b[u] < P.cap
                                ? KV::load(v_head[ulong(idx_b[u]) * P.d + dd])
                                : as_type<float>(CANONICAL_NAN_F32);
                        }
                    }
                    _Pragma("unroll") for (uint u = 0u; u < 8u; ++u) {
                        const ushort sl = ushort(batch * 8u + u);
                        _Pragma("unroll") for (uint g = 0u; g < 8u; ++g) {
                            const float pg = g < gc_cur ? simd_shuffle(p_lane[g], sl) : 0.0f;
                            if (dd < P.d && g < gc_cur) acc[g] = fma(pg, vv_b[u], acc[g]);
                        }
                    }
                }
            } else {
                for (uint u = 0u; u < chunk; ++u) {
                    const uint idx = simd_shuffle(idx_lane, ushort(u));
                    float p_u[8];
                    _Pragma("unroll") for (uint g = 0u; g < 8u; ++g) {
                        p_u[g] = g < gc_cur ? simd_shuffle(p_lane[g], ushort(u)) : 0.0f;
                    }
                    if (dd < P.d) {
                        const float vv = idx < P.cap ? KV::load(v_head[ulong(idx) * P.d + dd])
                                                     : as_type<float>(CANONICAL_NAN_F32);
                        _Pragma("unroll") for (uint g = 0u; g < 8u; ++g) {
                            if (g < gc_cur) acc[g] = fma(p_u[g], vv, acc[g]);
                        }
                    }
                }
            }
        }
    }
    if (dd < P.d) {
        _Pragma("unroll") for (uint g = 0u; g < 8u; ++g) {
            if (g < gc_cur) {
                const uint h = hk * G + g_base + g;
                O[((ulong(b) * P.h + h) * P.tq + i) * P.d + dd] = T::store(acc[g]);
            }
        }
    }
}

// Wide 256-thread (`8` simdgroups covering `D <= 256` in one TG) Stage 3 for multi-query prefill
// (`gc_cur > 1`): stages `idx_s[32]` and `p_s[8][32]` once per 32-key step across all 8 `dd` tiles,
// eliminating 7/8 of `key_idx` / `S` global memory reads and all `simd_shuffle` broadcasts (`0-ULP`).
template <typename T, typename KV>
[[kernel]] void qsa_pv_wide(device const typename T::bits*  S       [[buffer(0)]],
                            device const typename KV::bits* V       [[buffer(1)]],
                            device const uint*              key_idx [[buffer(2)]],
                            device const uint*              counts  [[buffer(3)]],
                            device typename T::bits*        O       [[buffer(4)]],
                            constant RxQsaAttnParams&       P       [[buffer(5)]],
                            uint3 tg   [[threadgroup_position_in_grid]],
                            uint  lane [[thread_index_in_simdgroup]],
                            uint  sg   [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint idx_s[RX_SIMD];
    threadgroup float p_s[8][RX_SIMD];
    const uint dd = sg * RX_SIMD + lane;
    const uint q_grp = tg.y;
    const uint G = P.h / P.hkv;
    const uint g_base = P.g0 + tg.z * P.gc;
    if (q_grp >= P.b * P.hkv * P.q_c || g_base >= G) return;
    const uint gc_cur = min(P.gc, G - g_base);
    const uint il = q_grp % P.q_c;
    const uint bhk = q_grp / P.q_c;
    const uint hk = bhk % P.hkv;
    const uint b = bhk / P.hkv;
    const uint i = P.q_i0 + il;
    const uint cnt = min(counts[ulong(b) * P.tq + i], P.max_keys);
    if (cnt == 0u) {
        if (dd < P.d) {
            for (uint g = 0u; g < gc_cur; ++g) {
                const uint h = hk * G + g_base + g;
                O[((ulong(b) * P.h + h) * P.tq + i) * P.d + dd] = T::store(as_type<float>(CANONICAL_NAN_F32));
            }
        }
        return;
    }
    device const uint* idx_row = key_idx + (ulong(b) * P.tq + i) * P.max_keys;
    device const typename KV::bits* v_head = V + ulong(b) * P.kv_bs + ulong(hk) * P.kv_hs;
    const ulong p_stride = ulong(P.q_c) * P.max_keys;
    device const typename T::bits* p0 = S + ((ulong(b) * P.h + hk * G + g_base) * P.q_c + il) * P.max_keys;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint m0 = 0u; m0 < cnt; m0 += RX_SIMD) {
        const uint m_lane = m0 + lane;
        if (sg == 0u) idx_s[lane] = m_lane < cnt ? idx_row[m_lane] : 0u;
        if (sg < gc_cur) p_s[sg][lane] = m_lane < cnt ? T::load(p0[ulong(sg) * p_stride + m_lane]) : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint chunk = min(uint(RX_SIMD), cnt - m0);
        if (dd < P.d) {
            if (chunk == RX_SIMD) {
                _Pragma("unroll") for (uint batch = 0u; batch < 4u; ++batch) {
                    float vv_b[8];
                    _Pragma("unroll") for (uint u = 0u; u < 8u; ++u) {
                        const uint idx = idx_s[batch * 8u + u];
                        vv_b[u] = idx < P.cap ? KV::load(v_head[ulong(idx) * P.d + dd])
                                              : as_type<float>(CANONICAL_NAN_F32);
                    }
                    _Pragma("unroll") for (uint u = 0u; u < 8u; ++u) {
                        const uint mu = batch * 8u + u;
                        _Pragma("unroll") for (uint g = 0u; g < 8u; ++g) {
                            if (g < gc_cur) acc[g] = fma(p_s[g][mu], vv_b[u], acc[g]);
                        }
                    }
                }
            } else {
                for (uint u = 0u; u < chunk; ++u) {
                    const uint idx = idx_s[u];
                    const float vv = idx < P.cap ? KV::load(v_head[ulong(idx) * P.d + dd])
                                                 : as_type<float>(CANONICAL_NAN_F32);
                    _Pragma("unroll") for (uint g = 0u; g < 8u; ++g) {
                        if (g < gc_cur) acc[g] = fma(p_s[g][u], vv, acc[g]);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (dd < P.d) {
        _Pragma("unroll") for (uint g = 0u; g < 8u; ++g) {
            if (g < gc_cur) {
                const uint h = hk * G + g_base + g;
                O[((ulong(b) * P.h + h) * P.tq + i) * P.d + dd] = T::store(acc[g]);
            }
        }
    }
}

// Single-simdgroup (`32` keys/TG) Stage 1 decode/verify kernel (`gc_cur <= 8`, `D <= 256`):
// expands key-tile parallelism 8x so all GQA heads share one scattered `K[idx]` load (`gc = G`)
// while saturating all 80 GPU cores (`0-ULP` identical `dot_chain` to `qsa_scores`).
template <typename T, typename KV>
[[kernel]] void qsa_scores_k32(device const typename T::bits*  Q       [[buffer(0)]],
                               device const typename KV::bits* K       [[buffer(1)]],
                               device const uint*              key_idx [[buffer(2)]],
                               device const uint*              counts  [[buffer(3)]],
                               device typename T::bits*        S       [[buffer(4)]],
                               constant RxQsaAttnParams&       P       [[buffer(5)]],
                               uint3 tg   [[threadgroup_position_in_grid]],
                               uint  lane [[thread_index_in_simdgroup]]) {
    threadgroup typename T::bits qs[8][256];
    threadgroup typename KV::bits kt[RX_SIMD][17];
    const uint G = P.h / P.hkv, g_base = P.g0 + tg.z * P.gc;
    if (g_base >= G) return;
    const uint gc_cur = min(P.gc, G - g_base);
    const uint m = tg.x * RX_SIMD + lane, q_grp = tg.y;
    const uint il = q_grp % P.q_c, bhk = q_grp / P.q_c, hk = bhk % P.hkv, b = bhk / P.hkv;
    const uint i = P.q_i0 + il;
    const uint cnt = min(counts[ulong(b) * P.tq + i], P.max_keys);
    if (tg.x * RX_SIMD >= cnt) return;
    for (uint g = 0u; g < gc_cur; ++g) {
        device const typename T::bits* q_ptr = Q + ((ulong(b) * P.h + hk * G + g_base + g) * P.tq + i) * P.d;
        for (uint dd = lane; dd < P.d; dd += RX_SIMD) qs[g][dd] = q_ptr[dd];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const bool valid_m = m < cnt;
    const uint idx = valid_m ? key_idx[(ulong(b) * P.tq + i) * P.max_keys + m] : P.cap;
    const bool valid_k = valid_m && (idx < P.cap);
    device const typename KV::bits* k_base = K + ulong(b) * P.kv_bs + ulong(hk) * P.kv_hs;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const uint sub_k = lane >> 4, sub_d = lane & 15u;
    for (uint dd0 = 0u; dd0 < P.d; dd0 += 16u) {
        const uint d_chunk = min(16u, P.d - dd0);
        _Pragma("unroll") for (uint step = 0u; step < 16u; ++step) {
            const uint k0 = simd_shuffle(idx, ushort(2u * step));
            const uint k1 = simd_shuffle(idx, ushort(2u * step + 1u));
            const uint k_idx = sub_k == 0u ? k0 : k1;
            kt[2u * step + sub_k][sub_d] = (k_idx < P.cap && sub_d < d_chunk)
                ? k_base[ulong(k_idx) * P.d + dd0 + sub_d]
                : typename KV::bits(0);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (valid_k) {
            for (uint dr = 0u; dr < d_chunk; ++dr) {
                const float kv = KV::load(kt[lane][dr]);
                const uint dd = dd0 + dr;
                _Pragma("unroll") for (uint g = 0u; g < 8u; ++g) {
                    if (g < gc_cur) acc[g] = fma(T::load(qs[g][dd]), kv, acc[g]);
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (!valid_m) return;
    _Pragma("unroll") for (uint g = 0u; g < 8u; ++g) {
        if (g < gc_cur) {
            const float out_s = valid_k ? rx_round<T>(rx_round<T>(acc[g]) * P.scale) : as_type<float>(CANONICAL_NAN_F32);
            S[((ulong(b) * P.h + hk * G + g_base + g) * P.q_c + il) * P.max_keys + m] = T::store(out_s);
        }
    }
}

// 256-thread (`8` simdgroups) producer-consumer Stage 3 decode/verify kernel (`G == 8, D % 4 == 0`,
// `MTLSize(256, 1, 1)` over `(D / 4, B * Hkv * q_c, 1)`): all 8 simdgroups burst-gather 128
// scattered `V[idx, d0..d0+3]` rows and `8 x 128` `S` probabilities in parallel into 6.2 KiB of
// conflict-free SRAM (`30x` fewer serial DRAM latency stalls), while simdgroup 0 executes the
// exact sequential `0-ULP` FMA chain `u = 0..cnt-1`.
template <typename T, typename KV>
[[kernel]] void qsa_pv_g8(device const typename T::bits*  S       [[buffer(0)]],
                          device const typename KV::bits* V       [[buffer(1)]],
                          device const uint*              key_idx [[buffer(2)]],
                          device const uint*              counts  [[buffer(3)]],
                          device typename T::bits*        O       [[buffer(4)]],
                          constant RxQsaAttnParams&       P       [[buffer(5)]],
                          uint3 tg [[threadgroup_position_in_grid]],
                          uint3 lt [[thread_position_in_threadgroup]]) {
    threadgroup float vs[128][4];
    alignas(16) threadgroup float ps[8][132];
    const uint tid = lt.x, sg = tid >> 5, lane = tid & 31u;
    const uint d0 = tg.x * 4u, q_grp = tg.y;
    if (q_grp >= P.b * P.hkv * P.q_c || d0 >= P.d) return;
    const uint il = q_grp % P.q_c, bhk = q_grp / P.q_c, hk = bhk % P.hkv, b = bhk / P.hkv;
    const uint i = P.q_i0 + il;
    const uint cnt = min(counts[ulong(b) * P.tq + i], P.max_keys);
    if (cnt == 0u) {
        if (tid < 32u) {
            const uint g = tid >> 2, sub = tid & 3u;
            O[((ulong(b) * P.h + (hk * 8u + g)) * P.tq + i) * P.d + d0 + sub] =
                T::store(as_type<float>(CANONICAL_NAN_F32));
        }
        return;
    }
    device const uint* idx_row = key_idx + (ulong(b) * P.tq + i) * P.max_keys;
    device const typename KV::bits* v_head = V + ulong(b) * P.kv_bs + ulong(hk) * P.kv_hs;
    device const typename T::bits* p_sg = S + ((ulong(b) * P.h + (hk * 8u + sg)) * P.q_c + il) * P.max_keys;
    const uint k0 = tid >> 2, k1 = k0 + 64u, d_sub = tid & 3u;
    float acc = 0.0f;
    for (uint m0 = 0u; m0 < cnt; m0 += 128u) {
        const uint chunk = min(128u, cnt - m0);
        float v0 = 0.0f, v1 = 0.0f;
        if (k0 < chunk) {
            const uint idx0 = idx_row[m0 + k0];
            v0 = idx0 < P.cap ? KV::load(v_head[ulong(idx0) * P.d + d0 + d_sub])
                              : as_type<float>(CANONICAL_NAN_F32);
        }
        if (k1 < chunk) {
            const uint idx1 = idx_row[m0 + k1];
            v1 = idx1 < P.cap ? KV::load(v_head[ulong(idx1) * P.d + d0 + d_sub])
                              : as_type<float>(CANONICAL_NAN_F32);
        }
        const float p0 = lane < chunk ? T::load(p_sg[m0 + lane]) : 0.0f;
        const float p1 = lane + 32u < chunk ? T::load(p_sg[m0 + lane + 32u]) : 0.0f;
        const float p2 = lane + 64u < chunk ? T::load(p_sg[m0 + lane + 64u]) : 0.0f;
        const float p3 = lane + 96u < chunk ? T::load(p_sg[m0 + lane + 96u]) : 0.0f;
        vs[k0][d_sub] = v0;
        vs[k1][d_sub] = v1;
        ps[sg][lane] = p0;
        ps[sg][lane + 32u] = p1;
        ps[sg][lane + 64u] = p2;
        ps[sg][lane + 96u] = p3;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 32u) {
            const uint g = tid >> 2, sub = tid & 3u;
            if (chunk == 128u) {
                _Pragma("unroll") for (uint u = 0u; u < 128u; u += 4u) {
                    const float4 pv = *(threadgroup const float4*)&ps[g][u];
                    acc = fma(pv.x, vs[u][sub], acc);
                    acc = fma(pv.y, vs[u + 1u][sub], acc);
                    acc = fma(pv.z, vs[u + 2u][sub], acc);
                    acc = fma(pv.w, vs[u + 3u][sub], acc);
                }
            } else {
                for (uint u = 0u; u < chunk; ++u) {
                    acc = fma(ps[g][u], vs[u][sub], acc);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid < 32u) {
        const uint g = tid >> 2, sub = tid & 3u;
        O[((ulong(b) * P.h + (hk * 8u + g)) * P.tq + i) * P.d + d0 + sub] = T::store(acc);
    }
}

#define RX_INST_QSA_KV(N, T, KV)                                   \
    RX_INSTANTIATE("qsa_scores_" N, qsa_scores, T, KV)             \
    RX_INSTANTIATE("qsa_scores_k32_" N, qsa_scores_k32, T, KV)     \
    RX_INSTANTIATE("qsa_pv_" N, qsa_pv, T, KV)                     \
    RX_INSTANTIATE("qsa_pv_g8_" N, qsa_pv_g8, T, KV)               \
    RX_INSTANTIATE("qsa_pv_wide_" N, qsa_pv_wide, T, KV)

RX_INST_QSA_KV("f32", RxF32, RxF32)
RX_INST_QSA_KV("f16", RxF16, RxF16)
RX_INST_QSA_KV("bf16", RxBF16, RxBF16)
RX_INST_QSA_KV("f32_kvf16", RxF32, RxF16)
RX_INST_QSA_KV("f32_kvbf16", RxF32, RxBF16)

RX_INSTANTIATE("qsa_softmax_f32", qsa_softmax, RxF32)
RX_INSTANTIATE("qsa_softmax_f16", qsa_softmax, RxF16)
RX_INSTANTIATE("qsa_softmax_bf16", qsa_softmax, RxBF16)

kernel void qsa_attn_params_layout(constant RxQsaAttnParams& P [[buffer(0)]],
                                   device uint*              y [[buffer(1)]],
                                   uint i [[thread_position_in_grid]]) {
    if (i == 0) {
        y[0] = uint(sizeof(RxQsaAttnParams));
        y[1] = P.b; y[2] = P.h; y[3] = P.hkv; y[4] = P.tq; y[5] = P.max_keys; y[6] = P.cap; y[7] = P.d;
        y[8] = P.kv_bs; y[9] = P.kv_hs; y[10] = P.q_i0; y[11] = P.q_c; y[12] = P.g0; y[13] = P.gc;
        y[14] = as_type<uint>(P.scale);
    }
}
