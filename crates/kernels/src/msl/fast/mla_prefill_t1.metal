// Tier T1 Q-tiled `simdgroup_matrix` FlashMLA Prefill (`ExecMode::Fast`, `tq > 16`).
// Depends on `struct T1MlaParams` declared earlier in `mla_attn_t1.metal` (`FAST_SOURCES` order).
// Mirrors `flash_attn_t1.metal` (D=512 path) for single-head compressed latent KV (`H_kv = 1`,
// `KV_lat: [B, 1, Tk, Dk]`, `V = KV_lat[..., :Dv]`, `Dv <= 512`, `Dv <= Dk <= 576`):
//   - BR = 16 query rows / TG, BC = 32 key rows / tile, 128 threads (4 SGs: 2x Q-rows, 2x D-halves)
//   - Hardware 8x8 `simdgroup_matrix` for BOTH `Q @ K_lat^T` (full Dk) and `P @ C_kv` (Dv only)
//   - Online FlashAttention softmax in SRAM (31.75 KiB total SRAM, ZERO P_scores DRAM scratch)

template <typename QT, typename KVT>
[[kernel]] void t1_attn_mla_prefill(
    device const QT*      Q      [[buffer(0)]],
    device const KVT*     KV_lat [[buffer(1)]],
    device QT*            O      [[buffer(2)]],
    constant T1MlaParams& P      [[buffer(3)]],
    uint3                 tg     [[threadgroup_position_in_grid]],
    uint                  tid    [[thread_index_in_threadgroup]],
    uint                  sg_id  [[simdgroup_index_in_threadgroup]],
    uint                  lane   [[thread_index_in_simdgroup]]
) {
    constexpr uint BR = 16u;
    constexpr uint BC = 32u;
    constexpr uint DC_HALF = 64u;
    constexpr uint DC = 128u;
    constexpr uint MAX_DK = 576u;
    constexpr uint Q_STRIDE = MAX_DK + 8u;   // 584 (multiple of 4)
    constexpr uint KV_STRIDE = DC + 4u;      // 132 (multiple of 4, bank-conflict padded)
    constexpr uint DB_HALF = 32u;            // 32 * 8 = 256 dims per sg_d
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float NEG_LARGE = -3.402823466e+38f;

    const uint q0 = tg.x * BR;
    const uint h = tg.y;
    const uint b = tg.z;
    if (q0 >= P.tq || h >= P.h || b >= P.b) return;

    const ulong bh = ulong(b) * P.h + h;
    const ulong q_base = P.q_off + bh * P.tq * P.dk;
    const ulong kv_base = P.kv_off + ulong(b) * P.kv_bs;
    const ulong o_base = bh * P.tq * P.dv;

    // 31.75 KiB total SRAM (< 32 KiB Apple Silicon limit)
    alignas(16) threadgroup half  Qs[BR][Q_STRIDE];      // 16 * 584 * 2 = 18,688 B
    alignas(16) threadgroup half  KVs[BC][KV_STRIDE];    // 32 * 132 * 2 =  8,448 B
    threadgroup float Ss0[BR][BC];           // 16 *  32 * 4 =  2,048 B
    threadgroup float Ss1[BR][BC];           // 16 *  32 * 4 =  2,048 B
    threadgroup half  Ps[BR][BC + 8u];       // 16 *  40 * 2 =  1,280 B

    const uint dk_pad = (P.dk + DC_HALF - 1u) & ~(DC_HALF - 1u);
    const uint dv_half_pad = min(256u, (P.dv + DC_HALF - 1u) & ~(DC_HALF - 1u));
    const bool kv_vec4 = ((kv_base & 3ul) == 0ul) && ((P.dk & 3u) == 0u);
    const bool q_vec4 = ((q_base & 3ul) == 0ul) && ((P.dk & 3u) == 0u);

    // Load Q[q0..q0+16, 0..dk_pad] once into SRAM (vec4 fast path on aligned rows).
    if (q_vec4 && q0 + BR <= P.tq && dk_pad == P.dk) {
        const uint dk4 = P.dk >> 2;
        for (uint vidx = tid; vidx < BR * dk4; vidx += 128u) {
            const uint r = vidx / dk4;
            const uint c4 = (vidx - r * dk4) << 2;
            const vec<QT, 4> qv = *(device const vec<QT, 4>*)(Q + q_base + ulong(q0 + r) * P.dk + c4);
            *(threadgroup half4*)(&Qs[r][c4]) = half4(float4(qv));
        }
    } else {
        for (uint idx = tid; idx < BR * dk_pad; idx += 128u) {
            const uint r = idx / dk_pad;
            const uint c = idx - r * dk_pad;
            const uint gq = q0 + r;
            Qs[r][c] = (gq < P.tq && c < P.dk)
                ? half(t1_to_f32(Q[q_base + ulong(gq) * P.dk + c]))
                : half(0.0h);
        }
    }

    const uint sg_m = sg_id >> 1;      // 0 or 1 (rows 0..7 or 8..15)
    const uint sg_d = sg_id & 1u;      // 0 or 1 (D-half)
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
    const uint k_end = (P.causal != 0u)
        ? uint(min(ulong(P.tk), ulong(P.offset) + ulong(q_last) + 1ul))
        : P.tk;

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0u; k0 < k_end; k0 += BC) {
        simdgroup_float8x8 s_acc[4];
        _Pragma("unroll") for (uint j = 0; j < 4u; ++j) {
            s_acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

        // Cooperative Q @ K_lat^T: load 128 dims/step; sg_d=0 computes [d0..d0+64) and sg_d=1
        // computes [d0+64..d0+128) in parallel (100% SG utilization, half the barriers).
        const bool full_k = (k0 + BC <= P.tk);
        for (uint d0 = 0u; d0 < dk_pad; d0 += DC) {
            if (kv_vec4 && full_k && d0 + DC <= P.dk) {
                // 32 rows * 32 vec4s = 1024 vec4s -> 8 vec4 loads/thread
                _Pragma("unroll") for (uint vidx = tid; vidx < BC * 32u; vidx += 128u) {
                    const uint r = vidx >> 5;
                    const uint c4 = (vidx & 31u) << 2;
                    const vec<KVT, 4> kv = *(device const vec<KVT, 4>*)(KV_lat + kv_base + ulong(k0 + r) * P.dk + d0 + c4);
                    *(threadgroup half4*)(&KVs[r][c4]) = half4(float4(kv));
                }
            } else {
                for (uint idx = tid; idx < BC * DC; idx += 128u) {
                    const uint r = idx >> 7;
                    const uint c = idx & 127u;
                    const uint gk = k0 + r;
                    const uint gc = d0 + c;
                    KVs[r][c] = (gk < P.tk && gc < P.dk)
                        ? half(t1_to_f32(KV_lat[kv_base + ulong(gk) * P.dk + gc]))
                        : half(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint d_sg = d0 + sg_d * DC_HALF;
            if (d_sg < dk_pad) {
                const uint kv_col = sg_d * DC_HALF;
                _Pragma("unroll") for (uint ds = 0u; ds < DC_HALF; ds += 8u) {
                    simdgroup_half8x8 mq;
                    simdgroup_load(mq, &Qs[sg_r0][d_sg + ds], Q_STRIDE);
                    _Pragma("unroll") for (uint j = 0; j < 4u; ++j) {
                        simdgroup_half8x8 mk;
                        simdgroup_load(mk, &KVs[j * 8u][kv_col + ds], KV_STRIDE, ulong2(0, 0), true);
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
                valid = (ulong(k_pos) <= ulong(P.offset) + ulong(gq));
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
            _Pragma("unroll") for (uint db = 0u; db < DB_HALF; db += 4u) {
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

        // Accumulate O += P @ C_kv: load [d0..d0+64) into KVs[..][0..64) and [256+d0..256+d0+64)
        // into KVs[..][64..128) so sg_d=0 and sg_d=1 compute both D-halves simultaneously.
        for (uint d0 = 0u; d0 < dv_half_pad; d0 += DC_HALF) {
            if (kv_vec4 && full_k && d0 + DC_HALF <= P.dv && 256u + d0 + DC_HALF <= P.dv) {
                // First half: [d0..d0+64) -> KVs[r][0..64), second half: [256+d0..256+d0+64) -> KVs[r][64..128)
                _Pragma("unroll") for (uint vidx = tid; vidx < BC * 16u; vidx += 128u) {
                    const uint r = vidx >> 4;
                    const uint c4 = (vidx & 15u) << 2;
                    const ulong row_off = kv_base + ulong(k0 + r) * P.dk;
                    const vec<KVT, 4> kv0 = *(device const vec<KVT, 4>*)(KV_lat + row_off + d0 + c4);
                    const vec<KVT, 4> kv1 = *(device const vec<KVT, 4>*)(KV_lat + row_off + 256u + d0 + c4);
                    *(threadgroup half4*)(&KVs[r][c4]) = half4(float4(kv0));
                    *(threadgroup half4*)(&KVs[r][DC_HALF + c4]) = half4(float4(kv1));
                }
            } else {
                for (uint idx = tid; idx < BC * DC_HALF; idx += 128u) {
                    const uint r = idx >> 6;
                    const uint c = idx & 63u;
                    const uint gk = k0 + r;
                    const uint gc0 = d0 + c;
                    const uint gc1 = 256u + d0 + c;
                    KVs[r][c] = (gk < P.tk && gc0 < P.dv)
                        ? half(t1_to_f32(KV_lat[kv_base + ulong(gk) * P.dk + gc0]))
                        : half(0.0h);
                    KVs[r][DC_HALF + c] = (gk < P.tk && gc1 < P.dv)
                        ? half(t1_to_f32(KV_lat[kv_base + ulong(gk) * P.dk + gc1]))
                        : half(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (d_off + d0 < P.dv) {
                const uint kv_col = sg_d * DC_HALF;
                _Pragma("unroll") for (uint ks = 0u; ks < BC; ks += 8u) {
                    simdgroup_half8x8 mp;
                    simdgroup_load(mp, &Ps[sg_r0][ks], BC + 8u);
                    _Pragma("unroll") for (uint j = 0; j < DC_HALF / 8u; ++j) {
                        simdgroup_half8x8 mv;
                        simdgroup_load(mv, &KVs[ks][kv_col + j * 8u], KV_STRIDE);
                        simdgroup_multiply_accumulate(o_acc[(d0 >> 3) + j], mp, mv, o_acc[(d0 >> 3) + j]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const float qnan = as_type<float>(0x7fc00000u);
    threadgroup float (*dst_s)[BC] = (sg_d == 0u) ? Ss0 : Ss1;
    _Pragma("unroll") for (uint db = 0u; db < DB_HALF; ++db) {
        if (d_off + db * 8u >= P.dv) break;
        simdgroup_store(o_acc[db], &dst_s[sg_r0][0], BC);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        _Pragma("unroll") for (uint idx = lane; idx < 64u; idx += 32u) {
            const uint lr = idx >> 3;
            const uint lc = idx & 7u;
            const uint gq = q0 + sg_r0 + lr;
            const uint gc = d_off + db * 8u + lc;
            if (gq < P.tq && gc < P.dv) {
                const float denom = l_row[lr];
                const float out_v = (denom > 0.0f) ? (dst_s[sg_r0 + lr][lc] / denom) : qnan;
                O[o_base + ulong(gq) * P.dv + gc] = t1_from_f32<QT>(out_v);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#define RX_T1_MLA_PREFILL_PAIR(TAG, QT, KVT)                                                       \
    template [[host_name("t1_attn_mla_prefill_" #TAG)]]                                            \
    [[kernel]] void t1_attn_mla_prefill<QT, KVT>(                                                  \
        device const QT*, device const KVT*, device QT*, constant T1MlaParams&,                    \
        uint3, uint, uint, uint);

RX_T1_MLA_PREFILL_PAIR(f32, float, float)
RX_T1_MLA_PREFILL_PAIR(f16, half, half)
RX_T1_MLA_PREFILL_PAIR(bf16, bfloat, bfloat)
RX_T1_MLA_PREFILL_PAIR(f32_f16, float, half)
RX_T1_MLA_PREFILL_PAIR(f32_bf16, float, bfloat)
