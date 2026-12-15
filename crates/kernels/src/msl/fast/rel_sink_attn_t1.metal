// Tier T1 simdgroup_matrix Inkling 2 relative-position + dynamic zero-sink Flash prefill
// (`ExecMode::Fast`, `Tq >= 16`, `D in {64, 128, 256}`).
// Mirrors `flash_attn_t1.metal` (`BR = 32, BC = 32, DC = 64`, `128` threads = 4 SGs) with:
//   - in-register `RT[b, h, gq, min(q_abs - k_pos, extent)]` bias added after `scale * Q.K`
//   - exact online dynamic zero-sink softmax via `m_row = 0.0f, l_row = 1.0f` initialization.

struct T1RelSinkParams {
    uint b, h, hkv, tq;
    uint tk, d, offset, window;
    uint extent, _pad0;
    float scale, _pad1;
    ulong kv_hs;
    ulong k_off;
    ulong v_off;
    ulong rt_off;
};

template <typename QT, typename KVT, uint D>
[[kernel]] void t1_attn_rel_sink_prefill(
    device const QT*          Q  [[buffer(0)]],
    device const KVT*         K  [[buffer(1)]],
    device const KVT*         V  [[buffer(2)]],
    device const float*       RT [[buffer(3)]],
    device QT*                O  [[buffer(4)]],
    constant T1RelSinkParams& P  [[buffer(5)]],
    uint3                     tg [[threadgroup_position_in_grid]],
    uint                      tid [[thread_index_in_threadgroup]],
    uint                      sg_id [[simdgroup_index_in_threadgroup]],
    uint                      lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BR = 32;
    constexpr uint BC = 32;
    constexpr uint DC = 64;
    constexpr uint Q_STRIDE = D + 8;
    constexpr uint KV_STRIDE = DC + 8;
    constexpr uint DB = D / 8;
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float NEG_LARGE = -3.402823466e+38f;

    const uint q0 = tg.x * BR;
    const uint bh = tg.y;
    const uint b = bh / P.h;
    const uint h = bh % P.h;
    if (b >= P.b || q0 >= P.tq) return;

    const uint kv_h = h / (P.h / P.hkv);
    const ulong q_base = (ulong(bh) * P.tq) * D;
    const ulong k_base = P.k_off + ulong(b * P.hkv + kv_h) * P.kv_hs;
    const ulong v_base = P.v_off + ulong(b * P.hkv + kv_h) * P.kv_hs;
    const ulong rt_stride = ulong(P.extent) + 1ul;
    const ulong rt_base = P.rt_off + (ulong(bh) * P.tq) * rt_stride;

    threadgroup half Qs[BR][Q_STRIDE];
    threadgroup half KVs[BC][KV_STRIDE];
    threadgroup float Ss[BR][BC];
    threadgroup half Ps[BR][BC + 8];

    for (uint idx = tid; idx < BR * D; idx += 128u) {
        const uint r = idx / D;
        const uint c = idx % D;
        const uint gq = q0 + r;
        Qs[r][c] = (gq < P.tq) ? half(t1_to_f32(Q[q_base + ulong(gq) * D + c])) : half(0.0h);
    }

    // Dynamic zero-sink initialization: implicit sink at score 0.0 with zero V contribution
    const uint sg_r0 = sg_id * 8u;
    float m_row[8];
    float l_row[8];
    _Pragma("unroll") for (uint r = 0; r < 8u; ++r) {
        m_row[r] = 0.0f;
        l_row[r] = 1.0f;
    }

    simdgroup_float8x8 o_acc[DB];
    _Pragma("unroll") for (uint db = 0; db < DB; ++db) {
        o_acc[db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const uint q_last = min(q0 + BR - 1u, P.tq - 1u);
    const uint k_end = min(P.tk, P.offset + q_last + 1u);
    uint k_start = 0u;
    if (P.window > 0u && P.offset + q0 + 1u > P.window) {
        k_start = (P.offset + q0 + 1u - P.window) & ~31u;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = k_start; k0 < k_end; k0 += BC) {
        simdgroup_float8x8 s_acc[4];
        _Pragma("unroll") for (uint j = 0; j < 4u; ++j) {
            s_acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

        for (uint d0 = 0; d0 < D; d0 += DC) {
            for (uint idx = tid; idx < BC * DC; idx += 128u) {
                const uint r = idx / DC;
                const uint c = idx % DC;
                const uint gk = k0 + r;
                KVs[r][c] = (gk < P.tk) ? half(t1_to_f32(K[k_base + ulong(gk) * D + d0 + c])) : half(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            _Pragma("unroll") for (uint ds = 0; ds < DC; ds += 8u) {
                simdgroup_half8x8 mq;
                simdgroup_load(mq, &Qs[sg_r0][d0 + ds], Q_STRIDE);
                _Pragma("unroll") for (uint j = 0; j < 4u; ++j) {
                    simdgroup_half8x8 mk;
                    simdgroup_load(mk, &KVs[j * 8u][ds], KV_STRIDE, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(s_acc[j], mq, mk, s_acc[j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        _Pragma("unroll") for (uint j = 0; j < 4u; ++j) {
            simdgroup_store(s_acc[j], &Ss[sg_r0][j * 8u], BC);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        float alpha[8];
        bool need_rescale = false;
        const uint k_pos = k0 + lane;
        const bool k_in = k_pos < P.tk;
        _Pragma("unroll") for (uint r = 0; r < 8u; ++r) {
            const uint gq = q0 + sg_r0 + r;
            bool valid = k_in && (gq < P.tq);
            uint q_abs = 0u;
            if (valid) {
                q_abs = P.offset + gq;
                valid = (k_pos <= q_abs);
                if (valid && P.window > 0u) {
                    valid = (k_pos + P.window > q_abs);
                }
            }
            const bool any_valid = simd_any(valid);
            if (!any_valid) {
                alpha[r] = 1.0f;
                Ps[sg_r0 + r][lane] = half(0.0h);
                continue;
            }
            float val = NEG_LARGE;
            if (valid) {
                const uint dist = min(q_abs - k_pos, P.extent);
                val = Ss[sg_r0 + r][lane] * P.scale + RT[rt_base + ulong(gq) * rt_stride + dist];
            }
            const float rmax = simd_max(val);
            const float new_m = max(m_row[r], rmax);
            const float a = fast::exp2((m_row[r] - new_m) * LOG2E);
            const float p = valid ? fast::exp2((val - new_m) * LOG2E) : 0.0f;
            const float rsum = simd_sum(p);
            l_row[r] = l_row[r] * a + rsum;
            m_row[r] = new_m;
            alpha[r] = a;
            if (a != 1.0f) {
                need_rescale = true;
            }
            Ps[sg_r0 + r][lane] = half(p);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (need_rescale) {
            _Pragma("unroll") for (uint db = 0; db < DB; db += 4u) {
                _Pragma("unroll") for (uint j = 0; j < 4u; ++j) {
                    simdgroup_store(o_acc[db + j], &Ss[sg_r0][j * 8u], BC);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                _Pragma("unroll") for (uint lr = 0; lr < 8u; ++lr) {
                    Ss[sg_r0 + lr][lane] *= alpha[lr];
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                _Pragma("unroll") for (uint j = 0; j < 4u; ++j) {
                    simdgroup_load(o_acc[db + j], &Ss[sg_r0][j * 8u], BC);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        for (uint d0 = 0; d0 < D; d0 += DC) {
            for (uint idx = tid; idx < BC * DC; idx += 128u) {
                const uint r = idx / DC;
                const uint c = idx % DC;
                const uint gk = k0 + r;
                KVs[r][c] = (gk < P.tk) ? half(t1_to_f32(V[v_base + ulong(gk) * D + d0 + c])) : half(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            _Pragma("unroll") for (uint ks = 0; ks < BC; ks += 8u) {
                simdgroup_half8x8 mp;
                simdgroup_load(mp, &Ps[sg_r0][ks], BC + 8);
                _Pragma("unroll") for (uint j = 0; j < DC / 8u; ++j) {
                    simdgroup_half8x8 mv;
                    simdgroup_load(mv, &KVs[ks][j * 8u], KV_STRIDE);
                    simdgroup_multiply_accumulate(o_acc[(d0 / 8u) + j], mp, mv, o_acc[(d0 / 8u) + j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    _Pragma("unroll") for (uint db = 0; db < DB; ++db) {
        simdgroup_store(o_acc[db], &Ss[sg_r0][0], BC);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        _Pragma("unroll") for (uint idx = lane; idx < 64u; idx += 32u) {
            const uint lr = idx >> 3;
            const uint lc = idx & 7u;
            const uint gq = q0 + sg_r0 + lr;
            if (gq < P.tq) {
                const float out_v = Ss[sg_r0 + lr][lc] / l_row[lr];
                O[q_base + ulong(gq) * D + db * 8u + lc] = t1_from_f32<QT>(out_v);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#define RX_T1_RELSINK_INST(DTAG, QT, KVT, D)                                                       \
    template [[host_name("t1_attn_rel_sink_prefill_d" #D "_" #DTAG)]]                              \
    [[kernel]] void t1_attn_rel_sink_prefill<QT, KVT, D>(                                          \
        device const QT*, device const KVT*, device const KVT*, device const float*,               \
        device QT*, constant T1RelSinkParams&, uint3, uint, uint, uint);

#define RX_T1_RELSINK_ALL_D(DTAG, QT, KVT)                                                         \
    RX_T1_RELSINK_INST(DTAG, QT, KVT, 64)                                                          \
    RX_T1_RELSINK_INST(DTAG, QT, KVT, 128)                                                         \
    RX_T1_RELSINK_INST(DTAG, QT, KVT, 256)

RX_T1_RELSINK_ALL_D(f32, float, float)
RX_T1_RELSINK_ALL_D(f16, half, half)
RX_T1_RELSINK_ALL_D(bf16, bfloat, bfloat)
RX_T1_RELSINK_ALL_D(f32_kvf16, float, half)
RX_T1_RELSINK_ALL_D(f32_kvbf16, float, bfloat)
