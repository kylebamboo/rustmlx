// Tier T1 simdgroup_matrix asymmetric Flash Attention prefill (`ExecMode::Fast`) for non-absorbed
// MLA (`DK = 192, DV = 128`, e.g. DeepSeek-V2/V3/R1, GLM-4.7-Flash, Kimi-K2).
// Computes `O [B, H, Tq, DV] = softmax(scale * Q @ K^T + mask) @ V` using hardware
// `simdgroup_half8x8` x `simdgroup_half8x8` -> `simdgroup_float8x8` and `fast::exp2` online
// softmax:
//   - 128 threads (4 simdgroups), BR = 32 query rows (8 per SG), BC = 32 key/value rows
//   - Each SG owns 8 Q rows and full DV = 128 (16 o_acc tiles/SG, 23.5 KiB SRAM < 32 KiB)
//   - Vectorized 4-element global loads for Q, K, and V (requires 4-element aligned rows/offsets).

struct T1FlashAttnAsymParams {
    uint b, h, hkv, tq;
    uint tk, dk, dv, offset;
    uint causal, window;
    float scale;
    float _pad2;
    ulong k_hs;
    ulong v_hs;
    ulong k_off;
    ulong v_off;
};

template <typename T>
inline half4 t1_mla_load_half4(device const T* p) {
    return half4(
        half(t1_to_f32(p[0])),
        half(t1_to_f32(p[1])),
        half(t1_to_f32(p[2])),
        half(t1_to_f32(p[3]))
    );
}
template <> inline half4 t1_mla_load_half4<half>(device const half* p) {
    return *(device const half4*)p;
}
template <> inline half4 t1_mla_load_half4<float>(device const float* p) {
    return half4(*(device const float4*)p);
}
template <> inline half4 t1_mla_load_half4<bfloat>(device const bfloat* p) {
    return half4(float4(*(device const bfloat4*)p));
}

template <typename QT, typename KVT, uint DK, uint DV>
[[kernel]] void t1_attn_flash_prefill_asym(
    device const QT*                Q [[buffer(0)]],
    device const KVT*               K [[buffer(1)]],
    device const KVT*               V [[buffer(2)]],
    device QT*                      O [[buffer(3)]],
    constant T1FlashAttnAsymParams& P [[buffer(4)]],
    uint3                           tg [[threadgroup_position_in_grid]],
    uint                            tid [[thread_index_in_threadgroup]],
    uint                            sg_id [[simdgroup_index_in_threadgroup]],
    uint                            lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BR = 32;
    constexpr uint BC = 32;
    constexpr uint DC = 64;
    constexpr uint Q_STRIDE = DK + 8;
    constexpr uint KV_STRIDE = DC + 8;
    constexpr uint DVB = DV >> 3;
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float NEG_LARGE = -3.402823466e+38f;

    const uint q0 = tg.x * BR;
    const uint bh = tg.y;
    const uint b = bh / P.h;
    const uint h = bh % P.h;
    if (b >= P.b || q0 >= P.tq) return;

    const uint kv_h = h / (P.h / P.hkv);
    const ulong q_base = ulong(bh) * P.tq * DK;
    const ulong o_base = ulong(bh) * P.tq * DV;
    const ulong k_base = P.k_off + ulong(b * P.hkv + kv_h) * P.k_hs;
    const ulong v_base = P.v_off + ulong(b * P.hkv + kv_h) * P.v_hs;

    threadgroup half Qs[BR][Q_STRIDE];
    threadgroup half KVs[BC][KV_STRIDE];
    threadgroup float Ss[BR][BC];
    threadgroup half Ps[BR][BC + 8];

    // Stage Q [32, DK] into half SRAM once using vectorized 4-element loads (128 = 32 rows x 4).
    const uint ld_r = tid >> 2;
    const uint ld_c4 = tid & 3u;
    {
        const uint gq = q0 + ld_r;
        const bool in_q = gq < P.tq;
        device const QT* qp = Q + q_base + ulong(gq) * DK;
        for (uint c4 = ld_c4; c4 < (DK >> 2); c4 += 4u) {
            const uint c = c4 << 2;
            const half4 v4 = in_q ? t1_mla_load_half4(qp + c) : half4(0.0h);
            *(threadgroup half4*)&Qs[ld_r][c] = v4;
        }
    }

    const uint sg_r0 = sg_id << 3;
    float m_row[8];
    float l_row[8];
    _Pragma("unroll") for (uint r = 0; r < 8u; ++r) {
        m_row[r] = NEG_LARGE;
        l_row[r] = 0.0f;
    }

    simdgroup_float8x8 o_acc[DVB];
    _Pragma("unroll") for (uint db = 0; db < DVB; ++db) {
        o_acc[db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const uint q_last = min(q0 + BR - 1u, P.tq - 1u);
    const uint k_end = (P.causal != 0u) ? min(P.tk, P.offset + q_last + 1u) : P.tk;
    uint k_start = 0u;
    if (P.causal != 0u && P.window > 0u && P.offset + q0 + 1u > P.window) {
        k_start = (P.offset + q0 + 1u - P.window) & ~31u;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup); // Qs visible to all SGs

    for (uint k0 = k_start; k0 < k_end; k0 += BC) {
        simdgroup_float8x8 s_acc[4];
        _Pragma("unroll") for (uint j = 0; j < 4u; ++j) {
            s_acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

        const uint gk = k0 + ld_r;
        const bool in_k = gk < P.tk;

        // S = Q_sg [8, DK] @ K_blk^T [DK, 32] in DC = 64 slices.
        for (uint d0 = 0u; d0 < DK; d0 += DC) {
            device const KVT* kp = K + k_base + ulong(gk) * DK + d0;
            _Pragma("unroll") for (uint c4 = ld_c4; c4 < (DC >> 2); c4 += 4u) {
                const uint c = c4 << 2;
                const half4 v4 = in_k ? t1_mla_load_half4(kp + c) : half4(0.0h);
                *(threadgroup half4*)&KVs[ld_r][c] = v4;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup); // KVs ready for MMA

            _Pragma("unroll") for (uint ds = 0u; ds < DC; ds += 8u) {
                simdgroup_half8x8 mq;
                simdgroup_load(mq, &Qs[sg_r0][d0 + ds], Q_STRIDE);
                _Pragma("unroll") for (uint j = 0; j < 4u; ++j) {
                    simdgroup_half8x8 mk;
                    simdgroup_load(mk, &KVs[j << 3][ds], KV_STRIDE, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(s_acc[j], mq, mk, s_acc[j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup); // finish reading KVs before overwrite
        }

        // Store S tile [8, 32] into Ss.
        _Pragma("unroll") for (uint j = 0; j < 4u; ++j) {
            simdgroup_store(s_acc[j], &Ss[sg_r0][j << 3], BC);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup); // Ss visible to lanes

        // Online softmax across 32 keys.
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
                    valid = (q_abs < P.window || k_pos > q_abs - P.window);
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
        simdgroup_barrier(mem_flags::mem_threadgroup); // Ps ready for P@V

        // Rescale previous O accumulators 4 tiles at a time via Ss.
        if (need_rescale) {
            _Pragma("unroll") for (uint db = 0; db < DVB; db += 4u) {
                _Pragma("unroll") for (uint j = 0; j < 4u; ++j) {
                    simdgroup_store(o_acc[db + j], &Ss[sg_r0][j << 3], BC);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup); // o_acc stored to Ss
                _Pragma("unroll") for (uint lr = 0; lr < 8u; ++lr) {
                    Ss[sg_r0 + lr][lane] *= alpha[lr];
                }
                simdgroup_barrier(mem_flags::mem_threadgroup); // Ss rescaled
                _Pragma("unroll") for (uint j = 0; j < 4u; ++j) {
                    simdgroup_load(o_acc[db + j], &Ss[sg_r0][j << 3], BC);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup); // o_acc reloaded
            }
        }

        // Accumulate O += P_sg [8, 32] @ V_blk [32, DV] in DC = 64 slices.
        for (uint d0 = 0u; d0 < DV; d0 += DC) {
            device const KVT* vp = V + v_base + ulong(gk) * DV + d0;
            _Pragma("unroll") for (uint c4 = ld_c4; c4 < (DC >> 2); c4 += 4u) {
                const uint c = c4 << 2;
                const half4 v4 = in_k ? t1_mla_load_half4(vp + c) : half4(0.0h);
                *(threadgroup half4*)&KVs[ld_r][c] = v4;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup); // V slice ready in KVs

            _Pragma("unroll") for (uint ks = 0u; ks < BC; ks += 8u) {
                simdgroup_half8x8 mp;
                simdgroup_load(mp, &Ps[sg_r0][ks], BC + 8);
                _Pragma("unroll") for (uint j = 0; j < (DC >> 3); ++j) {
                    simdgroup_half8x8 mv;
                    simdgroup_load(mv, &KVs[ks][j << 3], KV_STRIDE);
                    simdgroup_multiply_accumulate(o_acc[(d0 >> 3) + j], mp, mv, o_acc[(d0 >> 3) + j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup); // finish reading KVs before overwrite
        }
    }

    // Epilogue: normalize by l_row and store to O [B, H, Tq, DV] 4 tiles (32 cols) at a time.
    const float qnan = as_type<float>(0x7fc00000u); // lint:allow
    _Pragma("unroll") for (uint db = 0; db < DVB; db += 4u) {
        _Pragma("unroll") for (uint j = 0; j < 4u; ++j) {
            simdgroup_store(o_acc[db + j], &Ss[sg_r0][j << 3], BC);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup); // o_acc visible in Ss
        const uint col = (db << 3) + lane;
        _Pragma("unroll") for (uint lr = 0; lr < 8u; ++lr) {
            const uint gq = q0 + sg_r0 + lr;
            if (gq < P.tq) {
                const float denom = l_row[lr];
                const float out_v = (denom > 0.0f) ? (Ss[sg_r0 + lr][lane] / denom) : qnan;
                O[o_base + ulong(gq) * DV + col] = t1_from_f32<QT>(out_v);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup); // finish reading Ss before next 4 tiles
    }
}

#define RX_T1_FLASH_ASYM_INST(DTAG, QT, KVT, DK, DV)                                               \
    template [[host_name("t1_attn_flash_prefill_dk" #DK "_dv" #DV "_" #DTAG)]]                     \
    [[kernel]] void t1_attn_flash_prefill_asym<QT, KVT, DK, DV>(                                   \
        device const QT*, device const KVT*, device const KVT*, device QT*,                        \
        constant T1FlashAttnAsymParams&, uint3, uint, uint, uint);

RX_T1_FLASH_ASYM_INST(f32, float, float, 192, 128)
RX_T1_FLASH_ASYM_INST(f16, half, half, 192, 128)
RX_T1_FLASH_ASYM_INST(bf16, bfloat, bfloat, 192, 128)
RX_T1_FLASH_ASYM_INST(f32_kvf16, float, half, 192, 128)
RX_T1_FLASH_ASYM_INST(f32_kvbf16, float, bfloat, 192, 128)
