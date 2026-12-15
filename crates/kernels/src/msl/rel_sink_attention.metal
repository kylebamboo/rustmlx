// Fused Inkling 2 relative-position + dynamic zero-sink + causal/SWA GQA attention
// (docs/FP_CONTRACT_INKLING2.md §2.3).
// Twin of `reference::inkling2::rel_sink_attention_row`: equal, op for op and 0-ULP bit for bit,
// to the unfused graph:
//   qk      = f32(R_T(dot_chain_d(q_d, k_jd))) * rsqrt(f32(D))
//   score_j = (qk + rel_table[b, h, i, min(pq - j, E)]) + 0.0f   for visible keys j in [w0, pq_end]
//   probs   = R_T(softmax_row([0.0f (sink at lane 0), -inf..., score_{w0..=pq_end}, -inf...])[1..])
//   o_d     = T::store(dot_chain_{l = 0..n_vis-1}(probs[l], v_{w0 + l, d}))
// Reads 16-bit BF16/F16 KV stores in place over only the visible key window `[w0 ..= min(pq, tk-1)]`
// (`<= W_swa` keys on SWA layers!) with zero host bucket/mask uploads and zero `[B, H, Tq, Tk]` expansion.

// Must match `kernels::RelSinkAttnParams::to_bytes`.
struct RxRelSinkAttnParams {
    uint b, h, hkv, tq, tk, d;
    uint offset, window, extent, max_vis;
    uint kv_bs, kv_hs;
    uint q_i0, q_c;
    uint g0, gc;
    uint scale_bits;
};

struct RxRelSinkVis {
    uint pq, w0, n_vis;
};

static inline RxRelSinkVis rx_rel_sink_vis(uint i, constant RxRelSinkAttnParams& P) {
    RxRelSinkVis v;
    v.pq = P.offset + i;
    v.w0 = (P.window != 0u && v.pq + 1u > P.window) ? (v.pq + 1u - P.window) : 0u;
    if (P.tk == 0u || v.w0 >= P.tk) {
        v.n_vis = 0u;
    } else {
        const uint pq_end = min(v.pq, P.tk - 1u);
        v.n_vis = pq_end >= v.w0 ? (pq_end - v.w0 + 1u) : 0u;
    }
    return v;
}

// Stage 1: S[((b * H + h) * q_c + il) * max_vis + l] = F32 visible score of key `pk = w0 + l`,
// sharing each `K[pk]` read across `gc_cur <= 8` GQA query heads via `kt[8][32][17]` coalesced
// 16-column threadgroup staging (`dd = 0..P.d-1` in exact `dot_chain` order).
// Grid: `(ceil(max_vis / RX_TG), B * Hkv * q_c, ceil(G / gc))` threadgroups of `RX_TG` threads.
template <typename T, typename KV>
[[kernel]] void rel_sink_scores(device const typename T::bits*  Q   [[buffer(0)]],
                                device const typename KV::bits* K   [[buffer(1)]],
                                device const float*             RT  [[buffer(2)]],
                                device float*                   S   [[buffer(3)]],
                                constant RxRelSinkAttnParams&   P   [[buffer(4)]],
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
    const uint l = tg.x * RX_TG + tid;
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

    const RxRelSinkVis vis = rx_rel_sink_vis(i, P);
    if (tg.x * RX_TG + sg * RX_SIMD >= vis.n_vis) return; // uniform over simdgroup `sg`
    const bool valid_l = l < vis.n_vis;
    const uint pk = valid_l ? (vis.w0 + l) : P.tk;
    device const typename KV::bits* k_base = K + ulong(b) * P.kv_bs + ulong(hk) * P.kv_hs;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const uint sub_k = lane >> 4;
    const uint sub_d = lane & 15u;
    for (uint dd0 = 0u; dd0 < P.d; dd0 += 16u) {
        const uint d_chunk = min(16u, P.d - dd0);
        _Pragma("unroll") for (uint step = 0u; step < 16u; ++step) {
            const uint k0 = simd_shuffle(pk, ushort(2u * step));
            const uint k1 = simd_shuffle(pk, ushort(2u * step + 1u));
            const uint k_idx = sub_k == 0u ? k0 : k1;
            kt[sg][2u * step + sub_k][sub_d] = (k_idx < P.tk && sub_d < d_chunk)
                ? k_base[ulong(k_idx) * P.d + dd0 + sub_d]
                : typename KV::bits(0);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (valid_l) {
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
    if (!valid_l) return;
    const float scale = as_type<float>(P.scale_bits);
    const uint dist = vis.pq - pk;
    const uint bucket = dist < P.extent ? dist : P.extent;
    const uint rt_width = P.extent + 1u;
    _Pragma("unroll") for (uint g = 0u; g < 8u; ++g) {
        if (g < gc_cur) {
            const uint h = hk * G + g_base + g;
            const float dot_t = rx_round<T>(acc[g]);
            const float qk = dot_t * scale;
            const float rb = RT[((ulong(b) * P.h + h) * P.tq + i) * rt_width + bucket];
            // Explicit `+ 0.0f` matches `scores + tile.vis_mask` (`vis_mask = +0.0f` on visible keys:
            // `-0.0f + +0.0f = +0.0f` under IEEE-754 RNE).
            const float s = (qk + rb) + 0.0f;
            S[((ulong(b) * P.h + h) * P.q_c + il) * P.max_vis + l] = s;
        }
    }
}

// Stage 2: per `(b, h, il)` row (`B * H * q_c` threadgroups of `RX_TG` threads), exact 256-lane
// zero-sink softmax with column `0` = `0.0f` sink and visible key `pk = w0 + l` placed at tree
// column `pk + 1` (`first_l = (t + 256 - (w0 + 1) % 256) % 256`), then `rx_round<T>(prob)` stored
// back into `S` in `F32`.
template <typename T>
[[kernel]] void rel_sink_softmax(device float*                 S [[buffer(0)]],
                                 constant RxRelSinkAttnParams& P [[buffer(1)]],
                                 uint row  [[threadgroup_position_in_grid]],
                                 uint t    [[thread_position_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint sg   [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partial[RX_TG / RX_SIMD];
    const uint il = row % P.q_c;
    const uint i = P.q_i0 + il;
    const RxRelSinkVis vis = rx_rel_sink_vis(i, P);
    if (vis.n_vis == 0u) return;
    device float* s_row = S + ulong(row) * P.max_vis;

    float m = (t == 0u) ? 0.0f : -INFINITY;
    for (uint l = t; l < vis.n_vis; l += RX_TG) {
        m = rx_max(m, rx_flush(s_row[l]));
    }
    m = rx_tg_max(m, partial, lane, sg);

    float sum = (t == 0u) ? rx_exp(0.0f - m) : 0.0f;
    const uint first_l = (t + RX_TG - ((vis.w0 + 1u) % RX_TG)) % RX_TG;
    for (uint l = first_l; l < vis.n_vis; l += RX_TG) {
        sum = sum + rx_exp(s_row[l] - m);
    }
    sum = rx_tg_sum(sum, partial, lane, sg);

    for (uint l = t; l < vis.n_vis; l += RX_TG) {
        s_row[l] = rx_round<T>(rx_exp(s_row[l] - m) / sum);
    }
}

// Stage 3: O[b, h, i, dd] = T::store(dot_chain(l = 0..n_vis-1, probs[l], V[w0 + l, dd])).
// 32-lane single-simdgroup (`MTLSize(RX_SIMD, 1, 1)`) over 3-D threadgroup grid
// `(ceil(d / 32), B * Hkv * q_c, ceil(G / gc))` with 16-way V load prefetching.
template <typename T, typename KV>
[[kernel]] void rel_sink_pv(device const float*             S [[buffer(0)]],
                            device const typename KV::bits* V [[buffer(1)]],
                            device typename T::bits*        O [[buffer(2)]],
                            constant RxRelSinkAttnParams&   P [[buffer(3)]],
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
    const RxRelSinkVis vis = rx_rel_sink_vis(i, P);
    if (vis.n_vis == 0u) {
        if (dd < P.d) {
            for (uint g = 0u; g < gc_cur; ++g) {
                const uint h = hk * G + g_base + g;
                O[((ulong(b) * P.h + h) * P.tq + i) * P.d + dd] = T::store(0.0f);
            }
        }
        return;
    }
    device const typename KV::bits* v_win = V + ulong(b) * P.kv_bs + ulong(hk) * P.kv_hs + ulong(vis.w0) * P.d;
    const ulong p_stride = ulong(P.q_c) * P.max_vis;
    device const float* p0 = S + ((ulong(b) * P.h + hk * G + g_base) * P.q_c + il) * P.max_vis;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (gc_cur == 1u) {
        for (uint l0 = 0u; l0 < vis.n_vis; l0 += RX_SIMD) {
            const uint l_lane = l0 + lane;
            const float p0_lane = l_lane < vis.n_vis ? p0[l_lane] : 0.0f;
            const uint chunk = min(uint(RX_SIMD), vis.n_vis - l0);
            if (chunk == RX_SIMD) {
                _Pragma("unroll") for (uint half_c = 0u; half_c < 2u; ++half_c) {
                    float p_b[16];
                    _Pragma("unroll") for (uint u = 0u; u < 16u; ++u) {
                        p_b[u] = simd_shuffle(p0_lane, ushort(half_c * 16u + u));
                    }
                    if (dd < P.d) {
                        float vv_b[16];
                        const ulong base_row = ulong(l0 + half_c * 16u);
                        _Pragma("unroll") for (uint u = 0u; u < 16u; ++u) {
                            vv_b[u] = KV::load(v_win[(base_row + u) * P.d + dd]);
                        }
                        _Pragma("unroll") for (uint u = 0u; u < 16u; ++u) {
                            acc[0] = fma(p_b[u], vv_b[u], acc[0]);
                        }
                    }
                }
            } else {
                for (uint u = 0u; u < chunk; ++u) {
                    const float p0_u = simd_shuffle(p0_lane, ushort(u));
                    if (dd < P.d) {
                        const float vv = KV::load(v_win[ulong(l0 + u) * P.d + dd]);
                        acc[0] = fma(p0_u, vv, acc[0]);
                    }
                }
            }
        }
    } else {
        for (uint l0 = 0u; l0 < vis.n_vis; l0 += RX_SIMD) {
            const uint l_lane = l0 + lane;
            float p_lane[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            if (l_lane < vis.n_vis) {
                _Pragma("unroll") for (uint g = 0u; g < 8u; ++g) {
                    if (g < gc_cur) p_lane[g] = p0[ulong(g) * p_stride + l_lane];
                }
            }
            const uint chunk = min(uint(RX_SIMD), vis.n_vis - l0);
            if (chunk == RX_SIMD) {
                _Pragma("unroll") for (uint batch = 0u; batch < 4u; ++batch) {
                    float vv_b[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                    if (dd < P.d) {
                        const ulong base_row = ulong(l0 + batch * 8u);
                        _Pragma("unroll") for (uint u = 0u; u < 8u; ++u) {
                            vv_b[u] = KV::load(v_win[(base_row + u) * P.d + dd]);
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
                    float p_u[8];
                    _Pragma("unroll") for (uint g = 0u; g < 8u; ++g) {
                        p_u[g] = g < gc_cur ? simd_shuffle(p_lane[g], ushort(u)) : 0.0f;
                    }
                    if (dd < P.d) {
                        const float vv = KV::load(v_win[ulong(l0 + u) * P.d + dd]);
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

// Single-simdgroup (`32` keys/TG) Stage 1 decode kernel (`gc_cur <= 8, D <= 256`): expands key-tile
// parallelism 8x so all GQA query heads share one `K` load (`gc = G`) across all 80 GPU cores.
template <typename T, typename KV>
[[kernel]] void rel_sink_scores_k32(device const typename T::bits*  Q  [[buffer(0)]],
                                    device const typename KV::bits* K  [[buffer(1)]],
                                    device const float*             RT [[buffer(2)]],
                                    device float*                   S  [[buffer(3)]],
                                    constant RxRelSinkAttnParams&   P  [[buffer(4)]],
                                    uint3 tg   [[threadgroup_position_in_grid]],
                                    uint  lane [[thread_index_in_simdgroup]]) {
    threadgroup typename T::bits qs[8][256];
    const uint G = P.h / P.hkv, g_base = P.g0 + tg.z * P.gc;
    if (g_base >= G) return;
    const uint gc_cur = min(P.gc, G - g_base);
    const uint l = tg.x * RX_SIMD + lane, q_grp = tg.y;
    const uint il = q_grp % P.q_c, bhk = q_grp / P.q_c, hk = bhk % P.hkv, b = bhk / P.hkv;
    const uint i = P.q_i0 + il;
    const RxRelSinkVis vis = rx_rel_sink_vis(i, P);
    if (tg.x * RX_SIMD >= vis.n_vis) return;
    for (uint g = 0u; g < gc_cur; ++g) {
        device const typename T::bits* q_ptr = Q + ((ulong(b) * P.h + hk * G + g_base + g) * P.tq + i) * P.d;
        for (uint dd = lane; dd < P.d; dd += RX_SIMD) qs[g][dd] = q_ptr[dd];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (l >= vis.n_vis) return;
    const uint pk = vis.w0 + l;
    device const typename KV::bits* k_row = K + ulong(b) * P.kv_bs + ulong(hk) * P.kv_hs + ulong(pk) * P.d;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint dd = 0u; dd < P.d; ++dd) {
        const float kv = KV::load(k_row[dd]);
        _Pragma("unroll") for (uint g = 0u; g < 8u; ++g) {
            if (g < gc_cur) acc[g] = fma(T::load(qs[g][dd]), kv, acc[g]);
        }
    }
    const float scale = as_type<float>(P.scale_bits);
    const uint dist = (P.offset + i) - pk;
    const uint bucket = dist < P.extent ? dist : P.extent;
    const uint rt_width = P.extent + 1u;
    _Pragma("unroll") for (uint g = 0u; g < 8u; ++g) {
        if (g < gc_cur) {
            const uint h = hk * G + g_base + g;
            const float qk = rx_round<T>(acc[g]) * scale;
            const float rb = RT[((ulong(b) * P.h + h) * P.tq + i) * rt_width + bucket];
            S[((ulong(b) * P.h + h) * P.q_c + il) * P.max_vis + l] = (qk + rb) + 0.0f;
        }
    }
}

// Wide 256-thread (`8` simdgroups covering `D <= 256` in one TG) Stage 3 for multi-query prefill
// (`gc_cur > 1`): stages `p_s[8][32]` once per 32-key step across all 8 `dd` tiles (`0-ULP`).
template <typename T, typename KV>
[[kernel]] void rel_sink_pv_wide(device const float*             S [[buffer(0)]],
                                 device const typename KV::bits* V [[buffer(1)]],
                                 device typename T::bits*        O [[buffer(2)]],
                                 constant RxRelSinkAttnParams&   P [[buffer(3)]],
                                 uint3 tg   [[threadgroup_position_in_grid]],
                                 uint  lane [[thread_index_in_simdgroup]],
                                 uint  sg   [[simdgroup_index_in_threadgroup]]) {
    threadgroup float p_s[8][RX_SIMD];
    const uint dd = sg * RX_SIMD + lane, q_grp = tg.y, G = P.h / P.hkv, g_base = P.g0 + tg.z * P.gc;
    if (q_grp >= P.b * P.hkv * P.q_c || g_base >= G) return;
    const uint gc_cur = min(P.gc, G - g_base);
    const uint il = q_grp % P.q_c, bhk = q_grp / P.q_c, hk = bhk % P.hkv, b = bhk / P.hkv;
    const uint i = P.q_i0 + il;
    const RxRelSinkVis vis = rx_rel_sink_vis(i, P);
    if (vis.n_vis == 0u) {
        if (dd < P.d) {
            for (uint g = 0u; g < gc_cur; ++g) {
                O[((ulong(b) * P.h + hk * G + g_base + g) * P.tq + i) * P.d + dd] = T::store(0.0f);
            }
        }
        return;
    }
    device const typename KV::bits* v_win = V + ulong(b) * P.kv_bs + ulong(hk) * P.kv_hs + ulong(vis.w0) * P.d;
    const ulong p_stride = ulong(P.q_c) * P.max_vis;
    device const float* p0 = S + ((ulong(b) * P.h + hk * G + g_base) * P.q_c + il) * P.max_vis;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint l0 = 0u; l0 < vis.n_vis; l0 += RX_SIMD) {
        const uint l_lane = l0 + lane;
        if (sg < gc_cur) p_s[sg][lane] = l_lane < vis.n_vis ? p0[ulong(sg) * p_stride + l_lane] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint chunk = min(uint(RX_SIMD), vis.n_vis - l0);
        if (dd < P.d) {
            if (chunk == RX_SIMD) {
                _Pragma("unroll") for (uint batch = 0u; batch < 4u; ++batch) {
                    float vv_b[8];
                    const ulong base_row = ulong(l0 + batch * 8u);
                    _Pragma("unroll") for (uint u = 0u; u < 8u; ++u) {
                        vv_b[u] = KV::load(v_win[(base_row + u) * P.d + dd]);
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
                    const float vv = KV::load(v_win[ulong(l0 + u) * P.d + dd]);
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
                O[((ulong(b) * P.h + hk * G + g_base + g) * P.tq + i) * P.d + dd] = T::store(acc[g]);
            }
        }
    }
}

#define RX_INST_REL_SINK_KV(N, T, KV)                                           \
    RX_INSTANTIATE("rel_sink_scores_" N, rel_sink_scores, T, KV)                \
    RX_INSTANTIATE("rel_sink_scores_k32_" N, rel_sink_scores_k32, T, KV)        \
    RX_INSTANTIATE("rel_sink_pv_" N, rel_sink_pv, T, KV)                        \
    RX_INSTANTIATE("rel_sink_pv_wide_" N, rel_sink_pv_wide, T, KV)

RX_INST_REL_SINK_KV("f32", RxF32, RxF32)
RX_INST_REL_SINK_KV("f16", RxF16, RxF16)
RX_INST_REL_SINK_KV("bf16", RxBF16, RxBF16)
RX_INST_REL_SINK_KV("f32_kvf16", RxF32, RxF16)
RX_INST_REL_SINK_KV("f32_kvbf16", RxF32, RxBF16)

RX_INSTANTIATE("rel_sink_softmax_f32", rel_sink_softmax, RxF32)
RX_INSTANTIATE("rel_sink_softmax_f16", rel_sink_softmax, RxF16)
RX_INSTANTIATE("rel_sink_softmax_bf16", rel_sink_softmax, RxBF16)

kernel void rel_sink_attn_params_layout(constant RxRelSinkAttnParams& P [[buffer(0)]],
                                        device uint*                  y [[buffer(1)]],
                                        uint i [[thread_position_in_grid]]) {
    if (i == 0) {
        y[0] = uint(sizeof(RxRelSinkAttnParams));
        y[1] = P.b; y[2] = P.h; y[3] = P.hkv; y[4] = P.tq; y[5] = P.tk; y[6] = P.d;
        y[7] = P.offset; y[8] = P.window; y[9] = P.extent; y[10] = P.max_vis;
        y[11] = P.kv_bs; y[12] = P.kv_hs; y[13] = P.q_i0; y[14] = P.q_c;
        y[15] = P.g0; y[16] = P.gc; y[17] = P.scale_bits;
    }
}
