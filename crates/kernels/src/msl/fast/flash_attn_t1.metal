// Tier T1 simdgroup_matrix Flash Attention prefill (`ExecMode::Fast`).
// Computes `O [B, H, Tq, D] = softmax(scale * Q @ K^T + mask) @ V` using hardware
// `simdgroup_half8x8` x `simdgroup_half8x8` -> `simdgroup_float8x8` and `fast::exp2` online
// softmax.
//   - 128 threads (4 simdgroups), Br = 32 query rows (8 per SG), Bc = 32 key/value rows
//   - Supports GQA (H % Hkv == 0), causal mask + offset, sliding window, and strided KV head views
//   - Head dimensions D in {64, 128, 256}, Q/O in {f32, f16, bf16}, KV in {Q's dtype, f16, bf16}.

struct T1FlashAttnParams {
    uint b, h, hkv, tq;
    uint tk, d, offset, window;
    uint causal, _pad;
    float scale;
    float _pad2;
    ulong kv_hs;
    ulong k_off;
    ulong v_off;
};

template <typename QT, typename KVT, uint D>
[[kernel]] void t1_attn_flash_prefill(
    device const QT*            Q [[buffer(0)]],
    device const KVT*           K [[buffer(1)]],
    device const KVT*           V [[buffer(2)]],
    device QT*                  O [[buffer(3)]],
    constant T1FlashAttnParams& P [[buffer(4)]],
    uint3                       tg [[threadgroup_position_in_grid]],
    uint                        tid [[thread_index_in_threadgroup]],
    uint                        sg_id [[simdgroup_index_in_threadgroup]],
    uint                        lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BR = 32;
    constexpr uint BC = 32;
    constexpr uint DC = 64; // K/V staging chunk along D
    constexpr uint Q_STRIDE = D + 8;
    constexpr uint KV_STRIDE = DC + 8;
    constexpr uint DB = D / 8;
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float NEG_LARGE = -3.402823466e+38f; // finite sentinel safe under math_mode(fast)

    const uint q0 = tg.x * BR;
    const uint bh = tg.y;
    const uint b = bh / P.h;
    const uint h = bh % P.h;
    if (b >= P.b || q0 >= P.tq) return;

    const uint kv_h = h / (P.h / P.hkv);
    const ulong q_base = (ulong(bh) * P.tq) * D;
    const ulong k_base = P.k_off + ulong(b * P.hkv + kv_h) * P.kv_hs;
    const ulong v_base = P.v_off + ulong(b * P.hkv + kv_h) * P.kv_hs;

    threadgroup half Qs[BR][Q_STRIDE];
    threadgroup half KVs[BC][KV_STRIDE];
    threadgroup float Ss[BR][BC];
    threadgroup half Ps[BR][BC + 8];

    // Stage Q [32, D] into half SRAM once for the entire K/V loop
    for (uint idx = tid; idx < BR * D; idx += 128u) {
        const uint r = idx / D;
        const uint c = idx % D;
        const uint gq = q0 + r;
        Qs[r][c] = (gq < P.tq) ? half(t1_to_f32(Q[q_base + ulong(gq) * D + c])) : half(0.0h);
    }

    const uint sg_r0 = sg_id * 8u;
    float m_row[8];
    float l_row[8];
    _Pragma("unroll") for (uint r = 0; r < 8u; ++r) {
        m_row[r] = NEG_LARGE;
        l_row[r] = 0.0f;
    }

    simdgroup_float8x8 o_acc[DB];
    _Pragma("unroll") for (uint db = 0; db < DB; ++db) {
        o_acc[db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    // Causal & sliding-window key range bounds
    const uint q_last = min(q0 + BR - 1u, P.tq - 1u);
    const uint k_end = (P.causal != 0u) ? min(P.tk, P.offset + q_last + 1u) : P.tk;
    uint k_start = 0u;
    if (P.causal != 0u && P.window > 0u && P.offset + q0 + 1u > P.window) {
        k_start = (P.offset + q0 + 1u - P.window) & ~31u;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = k_start; k0 < k_end; k0 += BC) {
        simdgroup_float8x8 s_acc[4];
        _Pragma("unroll") for (uint j = 0; j < 4u; ++j) {
            s_acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

        // Compute S = Q_sg [8, D] @ K_blk^T [D, 32] in DC=64 slices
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

        // Store S tile [8, 32] for this SG into Ss[sg_r0..sg_r0+7][0..31]
        _Pragma("unroll") for (uint j = 0; j < 4u; ++j) {
            simdgroup_store(s_acc[j], &Ss[sg_r0][j * 8u], BC);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // Online softmax across 32 keys (one lane per key column) for each of the SG's 8 rows.
        // Uses finite NEG_LARGE sentinel + prev_l > 0.0f tracking (safe under fp math_mode(fast)).
        float alpha[8];
        bool need_rescale = false;
        const uint k_pos = k0 + lane;
        const bool k_in = k_pos < P.tk;
        _Pragma("unroll") for (uint r = 0; r < 8u; ++r) {
            const uint gq = q0 + sg_r0 + r;
            bool valid = k_in && (gq < P.tq);
            if (valid && P.causal != 0u) {
                const uint q_abs = P.offset + gq;
                valid = (k_pos <= q_abs);
                if (valid && P.window > 0u) {
                    valid = (k_pos + P.window > q_abs);
                }
            }
            const bool any_valid = simd_any(valid);
            const float prev_l = l_row[r];
            if (!any_valid) {
                alpha[r] = 1.0f;
                Ps[sg_r0 + r][lane] = half(0.0h);
                continue;
            }
            const float val = valid ? (Ss[sg_r0 + r][lane] * P.scale) : NEG_LARGE;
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
            Ps[sg_r0 + r][lane] = half(p);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // Rescale previous O accumulators 4 tiles at a time via Ss[sg_r0..sg_r0+7][0..31] (4x fewer barriers)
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

        // Accumulate O += P_sg [8, 32] @ V_blk [32, D] in DC=64 slices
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

    // Epilogue: normalize by l_row and store to O [B, H, Tq, D]
    const float qnan = as_type<float>(0x7fc00000u);
    _Pragma("unroll") for (uint db = 0; db < DB; ++db) {
        simdgroup_store(o_acc[db], &Ss[sg_r0][0], BC);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        _Pragma("unroll") for (uint idx = lane; idx < 64u; idx += 32u) {
            const uint lr = idx >> 3;
            const uint lc = idx & 7u;
            const uint gq = q0 + sg_r0 + lr;
            if (gq < P.tq) {
                const float denom = l_row[lr];
                const float out_v = (denom > 0.0f) ? (Ss[sg_r0 + lr][lc] / denom) : qnan;
                O[q_base + ulong(gq) * D + db * 8u + lc] = t1_from_f32<QT>(out_v);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#define RX_T1_FLASH_INST(DTAG, QT, KVT, D)                                                         \
    template [[host_name("t1_attn_flash_prefill_d" #D "_" #DTAG)]]                                 \
    [[kernel]] void t1_attn_flash_prefill<QT, KVT, D>(                                             \
        device const QT*, device const KVT*, device const KVT*, device QT*,                        \
        constant T1FlashAttnParams&, uint3, uint, uint, uint);

#define RX_T1_FLASH_ALL_D(DTAG, QT, KVT)                                                           \
    RX_T1_FLASH_INST(DTAG, QT, KVT, 64)                                                            \
    RX_T1_FLASH_INST(DTAG, QT, KVT, 128)                                                           \
    RX_T1_FLASH_INST(DTAG, QT, KVT, 256)

RX_T1_FLASH_ALL_D(f32, float, float)
RX_T1_FLASH_ALL_D(f16, half, half)
RX_T1_FLASH_ALL_D(bf16, bfloat, bfloat)
RX_T1_FLASH_ALL_D(f32_kvf16, float, half)
RX_T1_FLASH_ALL_D(f32_kvbf16, float, bfloat)

// D = 512 specialization (e.g. Gemma 4 global layers): BR = 16 query rows, 128 threads (4 SGs
// arranged 2x2: sg_m in {0, 1} owns 8 rows, sg_d in {0, 1} owns 256 head dims -> 32 o_acc/SG,
// 26.0 KiB SRAM < 32 KiB limit).
template <typename QT, typename KVT>
[[kernel]] void t1_attn_flash_prefill_d512(
    device const QT*            Q [[buffer(0)]],
    device const KVT*           K [[buffer(1)]],
    device const KVT*           V [[buffer(2)]],
    device QT*                  O [[buffer(3)]],
    constant T1FlashAttnParams& P [[buffer(4)]],
    uint3                       tg [[threadgroup_position_in_grid]],
    uint                        tid [[thread_index_in_threadgroup]],
    uint                        sg_id [[simdgroup_index_in_threadgroup]],
    uint                        lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BR = 16;
    constexpr uint BC = 32;
    constexpr uint D = 512;
    constexpr uint DC = 64;
    constexpr uint Q_STRIDE = D + 8;
    constexpr uint KV_STRIDE = DC + 8;
    constexpr uint DB_HALF = 32; // 256 dims / 8 per SG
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

    threadgroup half Qs[BR][Q_STRIDE];
    threadgroup half KVs[BC][KV_STRIDE];
    threadgroup float Ss0[BR][BC];
    threadgroup float Ss1[BR][BC];
    threadgroup half Ps[BR][BC + 8];

    for (uint idx = tid; idx < BR * D; idx += 128u) {
        const uint r = idx / D;
        const uint c = idx % D;
        const uint gq = q0 + r;
        Qs[r][c] = (gq < P.tq) ? half(t1_to_f32(Q[q_base + ulong(gq) * D + c])) : half(0.0h);
    }

    const uint sg_m = sg_id >> 1;      // 0 or 1 (rows 0..7 or 8..15)
    const uint sg_d = sg_id & 1u;      // 0 or 1 (dims 0..255 or 256..511)
    const uint sg_r0 = sg_m * 8u;
    const uint d_off = sg_d * 256u;

    float m_row[8];
    float l_row[8];
    _Pragma("unroll") for (uint r = 0; r < 8u; ++r) {
        m_row[r] = NEG_LARGE;
        l_row[r] = 0.0f;
    }

    simdgroup_float8x8 o_acc[DB_HALF];
    _Pragma("unroll") for (uint db = 0; db < DB_HALF; ++db) {
        o_acc[db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const uint q_last = min(q0 + BR - 1u, P.tq - 1u);
    const uint k_end = (P.causal != 0u) ? min(P.tk, P.offset + q_last + 1u) : P.tk;
    uint k_start = 0u;
    if (P.causal != 0u && P.window > 0u && P.offset + q0 + 1u > P.window) {
        k_start = (P.offset + q0 + 1u - P.window) & ~31u;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = k_start; k0 < k_end; k0 += BC) {
        simdgroup_float8x8 s_acc[4];
        _Pragma("unroll") for (uint j = 0; j < 4u; ++j) {
            s_acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

        // Cooperative Q @ K^T: sg_d=0 accumulates d=0..255, sg_d=1 accumulates d=256..511
        for (uint d0 = 0; d0 < D; d0 += DC) {
            for (uint idx = tid; idx < BC * DC; idx += 128u) {
                const uint r = idx / DC;
                const uint c = idx % DC;
                const uint gk = k0 + r;
                KVs[r][c] = (gk < P.tk) ? half(t1_to_f32(K[k_base + ulong(gk) * D + d0 + c])) : half(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if ((d0 < 256u) == (sg_d == 0u)) {
                _Pragma("unroll") for (uint ds = 0; ds < DC; ds += 8u) {
                    simdgroup_half8x8 mq;
                    simdgroup_load(mq, &Qs[sg_r0][d0 + ds], Q_STRIDE);
                    _Pragma("unroll") for (uint j = 0; j < 4u; ++j) {
                        simdgroup_half8x8 mk;
                        simdgroup_load(mk, &KVs[j * 8u][ds], KV_STRIDE, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(s_acc[j], mq, mk, s_acc[j]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (sg_d == 0u) {
            _Pragma("unroll") for (uint j = 0; j < 4u; ++j) {
                simdgroup_store(s_acc[j], &Ss0[sg_r0][j * 8u], BC);
            }
        } else {
            _Pragma("unroll") for (uint j = 0; j < 4u; ++j) {
                simdgroup_store(s_acc[j], &Ss1[sg_r0][j * 8u], BC);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float alpha[8];
        bool need_rescale = false;
        const uint k_pos = k0 + lane;
        const bool k_in = k_pos < P.tk;
        _Pragma("unroll") for (uint r = 0; r < 8u; ++r) {
            const uint gq = q0 + sg_r0 + r;
            bool valid = k_in && (gq < P.tq);
            if (valid && P.causal != 0u) {
                const uint q_abs = P.offset + gq;
                valid = (k_pos <= q_abs);
                if (valid && P.window > 0u) {
                    valid = (k_pos + P.window > q_abs);
                }
            }
            const bool any_valid = simd_any(valid);
            const float prev_l = l_row[r];
            if (!any_valid) {
                alpha[r] = 1.0f;
                if (sg_d == 0u) Ps[sg_r0 + r][lane] = half(0.0h);
                continue;
            }
            const float raw_s = Ss0[sg_r0 + r][lane] + Ss1[sg_r0 + r][lane];
            const float val = valid ? (raw_s * P.scale) : NEG_LARGE;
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
            if (sg_d == 0u) Ps[sg_r0 + r][lane] = half(p);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (need_rescale) {
            threadgroup float (*dst_s)[BC] = (sg_d == 0u) ? Ss0 : Ss1;
            _Pragma("unroll") for (uint db = 0; db < DB_HALF; db += 4u) {
                _Pragma("unroll") for (uint j = 0; j < 4u; ++j) {
                    simdgroup_store(o_acc[db + j], &dst_s[sg_r0][j * 8u], BC);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                _Pragma("unroll") for (uint lr = 0; lr < 8u; ++lr) {
                    dst_s[sg_r0 + lr][lane] *= alpha[lr];
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                _Pragma("unroll") for (uint j = 0; j < 4u; ++j) {
                    simdgroup_load(o_acc[db + j], &dst_s[sg_r0][j * 8u], BC);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        // Accumulate O += P @ V: sg_d=0 handles d=0..255, sg_d=1 handles d=256..511
        for (uint d0 = 0; d0 < D; d0 += DC) {
            for (uint idx = tid; idx < BC * DC; idx += 128u) {
                const uint r = idx / DC;
                const uint c = idx % DC;
                const uint gk = k0 + r;
                KVs[r][c] = (gk < P.tk) ? half(t1_to_f32(V[v_base + ulong(gk) * D + d0 + c])) : half(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if ((d0 < 256u) == (sg_d == 0u)) {
                const uint local_d = d0 - d_off;
                _Pragma("unroll") for (uint ks = 0; ks < BC; ks += 8u) {
                    simdgroup_half8x8 mp;
                    simdgroup_load(mp, &Ps[sg_r0][ks], BC + 8);
                    _Pragma("unroll") for (uint j = 0; j < DC / 8u; ++j) {
                        simdgroup_half8x8 mv;
                        simdgroup_load(mv, &KVs[ks][j * 8u], KV_STRIDE);
                        simdgroup_multiply_accumulate(o_acc[(local_d / 8u) + j], mp, mv, o_acc[(local_d / 8u) + j]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const float qnan = as_type<float>(0x7fc00000u);
    threadgroup float (*dst_s)[BC] = (sg_d == 0u) ? Ss0 : Ss1;
    _Pragma("unroll") for (uint db = 0; db < DB_HALF; ++db) {
        simdgroup_store(o_acc[db], &dst_s[sg_r0][0], BC);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        _Pragma("unroll") for (uint idx = lane; idx < 64u; idx += 32u) {
            const uint lr = idx >> 3;
            const uint lc = idx & 7u;
            const uint gq = q0 + sg_r0 + lr;
            if (gq < P.tq) {
                const float denom = l_row[lr];
                const float out_v = (denom > 0.0f) ? (dst_s[sg_r0 + lr][lc] / denom) : qnan;
                O[q_base + ulong(gq) * D + d_off + db * 8u + lc] = t1_from_f32<QT>(out_v);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#define RX_T1_FLASH_D512_INST(DTAG, QT, KVT)                                                       \
    template [[host_name("t1_attn_flash_prefill_d512_" #DTAG)]]                                    \
    [[kernel]] void t1_attn_flash_prefill_d512<QT, KVT>(                                           \
        device const QT*, device const KVT*, device const KVT*, device QT*,                        \
        constant T1FlashAttnParams&, uint3, uint, uint, uint);

RX_T1_FLASH_D512_INST(f32, float, float)
RX_T1_FLASH_D512_INST(f16, half, half)
RX_T1_FLASH_D512_INST(bf16, bfloat, bfloat)
RX_T1_FLASH_D512_INST(f32_kvf16, float, half)
RX_T1_FLASH_D512_INST(f32_kvbf16, float, bfloat)
