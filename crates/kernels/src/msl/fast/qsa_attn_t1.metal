// Tier T1 GQA-head-tiled simdgroup_matrix Qwen4 QSA sparse attention (`ExecMode::Fast`).
// All G query heads sharing one `(b, hk, qi)` query share ONE indirect `key_idx[b, qi, 0..cnt]`
// gather per `BC = 16` key block:
//   - 128 threads (4 SGs), 8 query heads per TG (`G <= 8`, or tiled in 8-head slices)
//   - Full-D `vec4` coalesced staging (`Qs[8][D+8]` + `KVs[16][D+8]` = 14.3 KiB at D=256 <= 16 KiB)
//   - Q@K^T splits D/2 across SG pairs (zero `d0` sub-tile loop); P@V runs all 4 SGs in parallel
//   - Optional Split-K (`t1_attn_qsa_splitk` + `t1_attn_qsa_reduce`) saturates all CUs at low Tq.

struct T1QsaAttnParams {
    uint b, h, hkv, tq;
    uint d, max_keys, cap, n_splits;
    float scale, _pad2;
    ulong kv_hs;
    ulong k_off;
    ulong v_off;
    ulong idx_off;
    ulong cnt_off;
};

template <typename T>
inline half4 t1_qsa_load_half4(device const T* ptr) {
    return half4(float4(*(device const vec<T, 4>*)ptr));
}

template <>
inline half4 t1_qsa_load_half4<half>(device const half* ptr) {
    return *(device const half4*)ptr;
}

template <uint D, uint BC>
struct T1QsaSram {
    half Qs[8][D + 8];
    half KVs[BC][D + 8];
    float Ss[8][BC];
    float Otmp[4][8][8];
    half Ps[8][BC + 8];
    uint idx_s[BC];
};

template <typename QT, typename KVT, uint D, uint BC, bool SPLIT_K>
inline void t1_attn_qsa_impl(
    device const QT*              Q,
    device const KVT*             K,
    device const KVT*             V,
    device const uint*            key_idx,
    device const uint*            counts,
    device QT*                    O,
    device float*                 O_part,
    device float2*                ML_part,
    constant T1QsaAttnParams&     P,
    threadgroup T1QsaSram<D, BC>& smem,
    uint3                         tg,
    uint                          tid,
    uint                          sg_id,
    uint                          lane
) {
    constexpr uint BG = 8;
    constexpr uint D4 = D / 4;
    constexpr uint Q_STRIDE = D + 8;
    constexpr uint KV_STRIDE = D + 8;
    constexpr uint D_PER_SG = D / 4;
    constexpr uint DB_SG = D_PER_SG / 8;
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float NEG_LARGE = -3.402823466e+38f;

    const uint qi = SPLIT_K ? (tg.x / P.n_splits) : tg.x;
    const uint sp = SPLIT_K ? (tg.x % P.n_splits) : 0u;
    const uint bhk = tg.y;
    const uint b = bhk / P.hkv;
    const uint hk = bhk % P.hkv;
    const uint G = P.h / P.hkv;
    const uint g0 = tg.z * BG;
    if (b >= P.b || qi >= P.tq || g0 >= G) return;
    const uint g_cur = min(BG, G - g0);

    const uint cnt = min(counts[P.cnt_off + ulong(b) * P.tq + qi], P.max_keys);
    uint k_start = 0u;
    uint k_end = cnt;
    if (SPLIT_K) {
        const uint n_blks = (cnt + BC - 1u) / BC;
        const uint b0 = (n_blks * sp) / P.n_splits;
        const uint b1 = (n_blks * (sp + 1u)) / P.n_splits;
        k_start = b0 * BC;
        k_end = min(cnt, b1 * BC);
        if (k_start >= k_end) {
            if (tid < g_cur) {
                const uint h = hk * G + g0 + tid;
                const ulong ml_pos = ((ulong(b) * P.h + h) * P.tq + qi) * P.n_splits + sp;
                ML_part[ml_pos] = float2(NEG_LARGE, 0.0f);
            }
            return;
        }
    }

    const ulong idx_base = P.idx_off + (ulong(b) * P.tq + qi) * P.max_keys;
    const ulong k_base = P.k_off + ulong(bhk) * P.kv_hs;
    const ulong v_base = P.v_off + ulong(bhk) * P.kv_hs;

    threadgroup auto& Qs = smem.Qs;
    threadgroup auto& KVs = smem.KVs;
    threadgroup auto& Ss = smem.Ss;
    threadgroup auto& Otmp = smem.Otmp;
    threadgroup auto& Ps = smem.Ps;
    threadgroup auto& idx_s = smem.idx_s;

    // Stage Q [g_cur <= 8, D] into half SRAM once with vec4 loads.
    for (uint idx = tid; idx < BG * D4; idx += 128u) {
        const uint gr = idx / D4;
        const uint c4 = idx % D4;
        if (gr < g_cur) {
            const uint h = hk * G + g0 + gr;
            const ulong q_pos = ((ulong(b) * P.h + h) * P.tq + qi) * D + c4 * 4u;
            *(threadgroup half4*)(&Qs[gr][c4 * 4u]) = t1_qsa_load_half4(Q + q_pos);
        } else {
            *(threadgroup half4*)(&Qs[gr][c4 * 4u]) = half4(0.0h);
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
    const uint k_sg = (sg_id >> 1) * 8u;
    const uint d_half_off = (sg_id & 1u) * (D / 2u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = k_start; k0 < k_end; k0 += BC) {
        if (tid < BC) {
            const uint m = k0 + tid;
            const uint kp = (m < k_end) ? key_idx[idx_base + m] : 0xffffffffu;
            idx_s[tid] = (kp < P.cap) ? kp : 0xffffffffu;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Load K [BC=16, D] in one coalesced vec4 pass.
        for (uint idx = tid; idx < BC * D4; idx += 128u) {
            const uint r = idx / D4;
            const uint c4 = idx % D4;
            const uint kp = idx_s[r];
            *(threadgroup half4*)(&KVs[r][c4 * 4u]) = (kp != 0xffffffffu)
                ? t1_qsa_load_half4(K + k_base + ulong(kp) * D + c4 * 4u)
                : half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Q [8, D] @ K^T [D, BC]:
        //   - BC == 32 (prefill): each SG owns 8 keys directly (zero Split-D reduction barrier!)
        //   - BC == 16 (Split-K): SG pairs split D/2 for keys [0..7] and [8..15] (<= 16 KiB SRAM)
        simdgroup_float8x8 s_acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        if (BC == 32u) {
            _Pragma("unroll") for (uint ds = 0; ds < D; ds += 8u) {
                simdgroup_half8x8 mq;
                simdgroup_half8x8 mk;
                simdgroup_load(mq, &Qs[0][ds], Q_STRIDE);
                simdgroup_load(mk, &KVs[sg_id * 8u][ds], KV_STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s_acc, mq, mk, s_acc);
            }
            simdgroup_store(s_acc, &Ss[0][sg_id * 8u], BC);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            _Pragma("unroll") for (uint ds = 0; ds < D / 2u; ds += 8u) {
                simdgroup_half8x8 mq;
                simdgroup_half8x8 mk;
                simdgroup_load(mq, &Qs[0][d_half_off + ds], Q_STRIDE);
                simdgroup_load(mk, &KVs[k_sg][d_half_off + ds], KV_STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s_acc, mq, mk, s_acc);
            }
            simdgroup_store(s_acc, &Otmp[sg_id][0][0], 8);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint sr = tid >> 4;
            const uint sc = tid & 15u;
            const uint bsg = (sc >> 3) * 2u;
            const uint lc = sc & 7u;
            Ss[sr][sc] = Otmp[bsg][sr][lc] + Otmp[bsg + 1u][sr][lc];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Online softmax across BC=16 keys (lanes 0..15 valid; all 4 SGs track m_row/l_row/alpha).
        float alpha[8];
        bool need_rescale = false;
        const bool k_valid = (lane < BC) && (k0 + lane < k_end) && (idx_s[lane] != 0xffffffffu);
        _Pragma("unroll") for (uint r = 0; r < 8u; ++r) {
            const bool valid = k_valid && (r < g_cur);
            const bool any_valid = simd_any(valid);
            const float prev_l = l_row[r];
            if (!any_valid) {
                alpha[r] = 1.0f;
                if (sg_id == 0u && lane < BC) Ps[r][lane] = half(0.0h);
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
            if (sg_id == 0u && lane < BC) Ps[r][lane] = half(p);
        }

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

        // Load V [BC=16, D] in one coalesced vec4 pass; barrier also publishes Ps.
        for (uint idx = tid; idx < BC * D4; idx += 128u) {
            const uint r = idx / D4;
            const uint c4 = idx % D4;
            const uint kp = idx_s[r];
            *(threadgroup half4*)(&KVs[r][c4 * 4u]) = (kp != 0xffffffffu)
                ? t1_qsa_load_half4(V + v_base + ulong(kp) * D + c4 * 4u)
                : half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Accumulate O += P [8, 16] @ V [16, D]: all 4 SGs run in parallel over D/4 cols each.
        _Pragma("unroll") for (uint ks = 0; ks < BC; ks += 8u) {
            simdgroup_half8x8 mp;
            simdgroup_load(mp, &Ps[0][ks], BC + 8);
            _Pragma("unroll") for (uint j = 0; j < DB_SG; ++j) {
                simdgroup_half8x8 mv;
                simdgroup_load(mv, &KVs[ks][d_sg_off + j * 8u], KV_STRIDE);
                simdgroup_multiply_accumulate(o_acc[j], mp, mv, o_acc[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Epilogue: direct normalized write (n_splits==1) or partial (O_part, ML_part) write (SPLIT_K).
    if (SPLIT_K) {
        if (sg_id == 0u && lane < g_cur) {
            const uint h = hk * G + g0 + lane;
            const ulong ml_pos = ((ulong(b) * P.h + h) * P.tq + qi) * P.n_splits + sp;
            ML_part[ml_pos] = float2(m_row[lane], l_row[lane]);
        }
        _Pragma("unroll") for (uint db = 0; db < DB_SG; ++db) {
            simdgroup_store(o_acc[db], &Otmp[sg_id][0][0], 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            _Pragma("unroll") for (uint idx = lane; idx < 64u; idx += 32u) {
                const uint lr = idx >> 3;
                const uint lc = idx & 7u;
                if (lr < g_cur) {
                    const uint h = hk * G + g0 + lr;
                    const ulong o_pos = (((ulong(b) * P.h + h) * P.tq + qi) * P.n_splits + sp) * D
                        + d_sg_off + db * 8u + lc;
                    O_part[o_pos] = Otmp[sg_id][lr][lc];
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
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
}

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
    threadgroup T1QsaSram<D, 32> smem;
    t1_attn_qsa_impl<QT, KVT, D, 32, false>(Q, K, V, key_idx, counts, O, nullptr, nullptr, P, smem, tg, tid, sg_id, lane);
}

template <typename QT, typename KVT, uint D>
[[kernel]] void t1_attn_qsa_splitk(
    device const QT*          Q       [[buffer(0)]],
    device const KVT*         K       [[buffer(1)]],
    device const KVT*         V       [[buffer(2)]],
    device const uint*        key_idx [[buffer(3)]],
    device const uint*        counts  [[buffer(4)]],
    device float*             O_part  [[buffer(5)]],
    device float2*            ML_part [[buffer(6)]],
    constant T1QsaAttnParams& P       [[buffer(7)]],
    uint3                     tg      [[threadgroup_position_in_grid]],
    uint                      tid     [[thread_index_in_threadgroup]],
    uint                      sg_id   [[simdgroup_index_in_threadgroup]],
    uint                      lane    [[thread_index_in_simdgroup]]
) {
    threadgroup T1QsaSram<D, 16> smem;
    t1_attn_qsa_impl<QT, KVT, D, 16, true>(Q, K, V, key_idx, counts, nullptr, O_part, ML_part, P, smem, tg, tid, sg_id, lane);
}

template <typename QT>
[[kernel]] void t1_attn_qsa_reduce(
    device const float*       O_part  [[buffer(0)]],
    device const float2*      ML_part [[buffer(1)]],
    device QT*                O       [[buffer(2)]],
    constant T1QsaAttnParams& P       [[buffer(3)]],
    uint3                     tg      [[threadgroup_position_in_grid]],
    uint                      tid     [[thread_index_in_threadgroup]]
) {
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float NEG_LARGE = -3.402823466e+38f;

    const uint qi = tg.x;
    const uint bh = tg.y;
    const uint b = bh / P.h;
    if (b >= P.b || qi >= P.tq || tid >= P.d) return;

    const ulong ml_base = (ulong(bh) * P.tq + qi) * P.n_splits;
    const ulong o_pos = (ulong(bh) * P.tq + qi) * P.d + tid;
    float max_m = NEG_LARGE;
    bool any_valid = false;
    for (uint sp = 0; sp < P.n_splits; ++sp) {
        const float2 ml = ML_part[ml_base + sp];
        if (isnan(ml.x) || isnan(ml.y)) {
            O[o_pos] = t1_from_f32<QT>(as_type<float>(0x7fc00000u));
            return;
        }
        if (ml.y > 0.0f) {
            max_m = any_valid ? max(max_m, ml.x) : ml.x;
            any_valid = true;
        }
    }

    if (!any_valid) {
        O[o_pos] = t1_from_f32<QT>(as_type<float>(0x7fc00000u));
        return;
    }

    float denom = 0.0f;
    float acc = 0.0f;
    const ulong op_base = ml_base * P.d + tid;
    for (uint sp = 0; sp < P.n_splits; ++sp) {
        const float2 ml = ML_part[ml_base + sp];
        if (ml.y > 0.0f) {
            const float w = fast::exp2((ml.x - max_m) * LOG2E);
            denom += ml.y * w;
            acc += O_part[op_base + ulong(sp) * P.d] * w;
        }
    }
    const float out_v = (denom > 0.0f) ? (acc / denom) : as_type<float>(0x7fc00000u);
    O[o_pos] = t1_from_f32<QT>(out_v);
}

#define RX_T1_QSA_INST(DTAG, QT, KVT, D)                                                           \
    template [[host_name("t1_attn_qsa_d" #D "_" #DTAG)]]                                           \
    [[kernel]] void t1_attn_qsa<QT, KVT, D>(                                                       \
        device const QT*, device const KVT*, device const KVT*, device const uint*,                \
        device const uint*, device QT*, constant T1QsaAttnParams&, uint3, uint, uint, uint);       \
    template [[host_name("t1_attn_qsa_splitk_d" #D "_" #DTAG)]]                                    \
    [[kernel]] void t1_attn_qsa_splitk<QT, KVT, D>(                                                \
        device const QT*, device const KVT*, device const KVT*, device const uint*,                \
        device const uint*, device float*, device float2*, constant T1QsaAttnParams&,              \
        uint3, uint, uint, uint);

#define RX_T1_QSA_ALL_D(DTAG, QT, KVT)                                                             \
    RX_T1_QSA_INST(DTAG, QT, KVT, 64)                                                              \
    RX_T1_QSA_INST(DTAG, QT, KVT, 128)                                                             \
    RX_T1_QSA_INST(DTAG, QT, KVT, 256)

RX_T1_QSA_ALL_D(f32, float, float)
RX_T1_QSA_ALL_D(f16, half, half)
RX_T1_QSA_ALL_D(bf16, bfloat, bfloat)
RX_T1_QSA_ALL_D(f32_kvf16, float, half)
RX_T1_QSA_ALL_D(f32_kvbf16, float, bfloat)

template [[host_name("t1_attn_qsa_reduce_f32")]]
[[kernel]] void t1_attn_qsa_reduce<float>(
    device const float*, device const float2*, device float*, constant T1QsaAttnParams&, uint3, uint);
template [[host_name("t1_attn_qsa_reduce_f16")]]
[[kernel]] void t1_attn_qsa_reduce<half>(
    device const float*, device const float2*, device half*, constant T1QsaAttnParams&, uint3, uint);
template [[host_name("t1_attn_qsa_reduce_bf16")]]
[[kernel]] void t1_attn_qsa_reduce<bfloat>(
    device const float*, device const float2*, device bfloat*, constant T1QsaAttnParams&, uint3, uint);
