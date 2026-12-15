// Tier T1 GQA-head-tiled simdgroup_matrix Qwen4 QSA sparse attention (`ExecMode::Fast`).
// All G query heads sharing one `(b, hk, i)` query share ONE indirect `key_idx[b, i, 0..cnt]`
// gather per `BC = 32` key block:
//   - 128 threads (4 SGs), 8 query heads per TG (`G <= 8`, or tiled in 8-head slices)
//   - Each SG computes 1 of the 4 key sub-blocks (`8` keys/SG) of `Q [8, D] @ K^T [D, 32]`
//   - Online `fast::exp2` softmax across `32` keys, then `P [8, 32] @ V [32, D]` with each SG
//     owning `D / 4` head dimensions (`10.6 KiB` SRAM at `D = 256`, zero score scratch buffer).

struct T1QsaAttnParams {
    uint b, h, hkv, tq;
    uint d, max_keys, cap, _pad;
    float scale, _pad2;
    ulong kv_hs;
    ulong k_off;
    ulong v_off;
    ulong idx_off;
    ulong cnt_off;
};

template <typename QT, typename KVT, uint D>
[[kernel]] void t1_attn_qsa(
    device const QT*          Q       [[buffer(0)]],
    device const KVT*         K       [[buffer(1)]],
    device const KVT*         V       [[buffer(2)]],
    device const uint*        key_idx [[buffer(3)]],
    device const uint*        counts  [[buffer(4)]],
    device QT*                O       [[buffer(5)]],
    constant T1QsaAttnParams& P       [[buffer(6)]],
    uint3                     tg      [[threadgroup_position_in_grid]],
    uint                      tid     [[thread_index_in_threadgroup]],
    uint                      sg_id   [[simdgroup_index_in_threadgroup]],
    uint                      lane    [[thread_index_in_simdgroup]]
) {
    constexpr uint BG = 8;
    constexpr uint BC = 32;
    constexpr uint DC = 64;
    constexpr uint Q_STRIDE = D + 8;
    constexpr uint KV_STRIDE = DC + 8;
    constexpr uint D_PER_SG = D / 4;
    constexpr uint DB_SG = D_PER_SG / 8;
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float NEG_LARGE = -3.402823466e+38f;

    const uint qi = tg.x;
    const uint bhk = tg.y;
    const uint b = bhk / P.hkv;
    const uint hk = bhk % P.hkv;
    const uint G = P.h / P.hkv;
    const uint g0 = tg.z * BG;
    if (b >= P.b || qi >= P.tq || g0 >= G) return;
    const uint g_cur = min(BG, G - g0);

    const uint cnt = min(counts[P.cnt_off + ulong(b) * P.tq + qi], P.max_keys);
    const ulong idx_base = P.idx_off + (ulong(b) * P.tq + qi) * P.max_keys;
    const ulong k_base = P.k_off + ulong(bhk) * P.kv_hs;
    const ulong v_base = P.v_off + ulong(bhk) * P.kv_hs;

    threadgroup half Qs[BG][Q_STRIDE];
    threadgroup half KVs[BC][KV_STRIDE];
    threadgroup float Ss[BG][BC];
    threadgroup float Otmp[4][8][8];
    threadgroup half Ps[BG][BC + 8];
    threadgroup uint idx_s[BC];

    // Stage Q [g_cur <= 8, D] into half SRAM once
    for (uint idx = tid; idx < BG * D; idx += 128u) {
        const uint gr = idx / D;
        const uint c = idx % D;
        if (gr < g_cur) {
            const uint h = hk * G + g0 + gr;
            const ulong q_pos = ((ulong(b) * P.h + h) * P.tq + qi) * D + c;
            Qs[gr][c] = half(t1_to_f32(Q[q_pos]));
        } else {
            Qs[gr][c] = half(0.0h);
        }
    }

    float m_row[8];
    float l_row[8];
    _Pragma("unroll") for (uint r = 0; r < 8u; ++r) {
        m_row[r] = NEG_LARGE;
        l_row[r] = 0.0f;
    }

    simdgroup_float8x8 o_acc[DB_SG];
    _Pragma("unroll") for (uint db = 0; db < DB_SG; ++db) {
        o_acc[db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const uint d_sg_off = sg_id * D_PER_SG;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0; k0 < cnt; k0 += BC) {
        if (tid < BC) {
            const uint m = k0 + tid;
            const uint kp = (m < cnt) ? key_idx[idx_base + m] : 0xffffffffu;
            idx_s[tid] = (kp < P.cap) ? kp : 0xffffffffu;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Q [8, D] @ K_blk^T [D, 32]: SG `sg_id` computes 8x8 block for keys [sg_id*8 .. +7]
        simdgroup_float8x8 s_acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint d0 = 0; d0 < D; d0 += DC) {
            for (uint idx = tid; idx < BC * DC; idx += 128u) {
                const uint r = idx / DC;
                const uint c = idx % DC;
                const uint kp = idx_s[r];
                KVs[r][c] = (kp != 0xffffffffu) ? half(t1_to_f32(K[k_base + ulong(kp) * D + d0 + c])) : half(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            _Pragma("unroll") for (uint ds = 0; ds < DC; ds += 8u) {
                simdgroup_half8x8 mq;
                simdgroup_half8x8 mk;
                simdgroup_load(mq, &Qs[0][d0 + ds], Q_STRIDE);
                simdgroup_load(mk, &KVs[sg_id * 8u][ds], KV_STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s_acc, mq, mk, s_acc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(s_acc, &Ss[0][sg_id * 8u], BC);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Online softmax across 32 keys (all 4 SGs track identical m_row/l_row/alpha)
        float alpha[8];
        bool need_rescale = false;
        const bool k_valid = (k0 + lane < cnt) && (idx_s[lane] != 0xffffffffu);
        _Pragma("unroll") for (uint r = 0; r < 8u; ++r) {
            const bool valid = k_valid && (r < g_cur);
            const bool any_valid = simd_any(valid);
            const float prev_l = l_row[r];
            if (!any_valid) {
                alpha[r] = 1.0f;
                if (sg_id == 0u) Ps[r][lane] = half(0.0h);
                continue;
            }
            const float val = valid ? (Ss[r][lane] * P.scale) : NEG_LARGE;
            const float rmax = simd_max(val);
            const float new_m = (prev_l > 0.0f) ? max(m_row[r], rmax) : rmax;
            const float a = (prev_l > 0.0f) ? fast::exp2((m_row[r] - new_m) * LOG2E) : 0.0f;
            const float p = valid ? fast::exp2((val - new_m) * LOG2E) : 0.0f;
            const float rsum = simd_sum(p);
            l_row[r] = prev_l * a + rsum;
            m_row[r] = new_m;
            alpha[r] = a;
            if (a != 1.0f && prev_l > 0.0f) {
                need_rescale = true;
            }
            if (sg_id == 0u) Ps[r][lane] = half(p);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (need_rescale) {
            _Pragma("unroll") for (uint db = 0; db < DB_SG; ++db) {
                simdgroup_store(o_acc[db], &Otmp[sg_id][0][0], 8);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                _Pragma("unroll") for (uint idx = lane; idx < 64u; idx += 32u) {
                    const uint lr = idx >> 3;
                    const uint lc = idx & 7u;
                    Otmp[sg_id][lr][lc] *= alpha[lr];
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                simdgroup_load(o_acc[db], &Otmp[sg_id][0][0], 8);
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        // Accumulate O += P [8, 32] @ V_blk [32, D] in DC=64 slices
        for (uint d0 = 0; d0 < D; d0 += DC) {
            for (uint idx = tid; idx < BC * DC; idx += 128u) {
                const uint r = idx / DC;
                const uint c = idx % DC;
                const uint kp = idx_s[r];
                KVs[r][c] = (kp != 0xffffffffu) ? half(t1_to_f32(V[v_base + ulong(kp) * D + d0 + c])) : half(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (d_sg_off >= d0 && d_sg_off < d0 + DC) {
                const uint c_off = d_sg_off - d0;
                _Pragma("unroll") for (uint ks = 0; ks < BC; ks += 8u) {
                    simdgroup_half8x8 mp;
                    simdgroup_load(mp, &Ps[0][ks], BC + 8);
                    _Pragma("unroll") for (uint j = 0; j < DB_SG; ++j) {
                        simdgroup_half8x8 mv;
                        simdgroup_load(mv, &KVs[ks][c_off + j * 8u], KV_STRIDE);
                        simdgroup_multiply_accumulate(o_acc[j], mp, mv, o_acc[j]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Epilogue: normalize by l_row (or canonical NaN when cnt == 0, matching qsa_attention.metal)
    _Pragma("unroll") for (uint db = 0; db < DB_SG; ++db) {
        simdgroup_store(o_acc[db], &Otmp[sg_id][0][0], 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        _Pragma("unroll") for (uint idx = lane; idx < 64u; idx += 32u) {
            const uint lr = idx >> 3;
            const uint lc = idx & 7u;
            if (lr < g_cur) {
                const uint h = hk * G + g0 + lr;
                const float denom = l_row[lr];
                const float out_v = (denom > 0.0f) ? (Otmp[sg_id][lr][lc] / denom) : as_type<float>(0x7fc00000u);
                const ulong o_pos = ((ulong(b) * P.h + h) * P.tq + qi) * D + d_sg_off + db * 8u + lc;
                O[o_pos] = t1_from_f32<QT>(out_v);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#define RX_T1_QSA_INST(DTAG, QT, KVT, D)                                                           \
    template [[host_name("t1_attn_qsa_d" #D "_" #DTAG)]]                                           \
    [[kernel]] void t1_attn_qsa<QT, KVT, D>(                                                       \
        device const QT*, device const KVT*, device const KVT*, device const uint*,                \
        device const uint*, device QT*, constant T1QsaAttnParams&, uint3, uint, uint, uint);

#define RX_T1_QSA_ALL_D(DTAG, QT, KVT)                                                             \
    RX_T1_QSA_INST(DTAG, QT, KVT, 64)                                                              \
    RX_T1_QSA_INST(DTAG, QT, KVT, 128)                                                             \
    RX_T1_QSA_INST(DTAG, QT, KVT, 256)

RX_T1_QSA_ALL_D(f32, float, float)
RX_T1_QSA_ALL_D(f16, half, half)
RX_T1_QSA_ALL_D(bf16, bfloat, bfloat)
RX_T1_QSA_ALL_D(f32_kvf16, float, half)
RX_T1_QSA_ALL_D(f32_kvbf16, float, bfloat)
