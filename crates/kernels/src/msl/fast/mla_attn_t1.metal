// Tier T1 Split-K register-resident Multi-head Latent Attention (`ExecMode::Fast`).
// Operates directly on the compressed single-head latent KV cache (`H_kv = 1`, `K_lat: [B, 1, Tk, Dk]`,
// `V = K_lat[..., :Dv]`) for any `1 <= Dv <= 512`, `Dv <= Dk <= 640`, with zero `P_scores` scratch
// buffer and skipping the `Dk - Dv` RoPE tail during `P @ C_kv`.

struct T1MlaParams {
    uint  b;
    uint  h;
    uint  tq;
    uint  tk;
    uint  dk;
    uint  dv;
    uint  offset;
    uint  causal;
    uint  splits;
    float scale;
    ulong kv_bs;
    ulong q_off;
    ulong kv_off;
};

template <typename QT, typename KVT>
[[kernel]] void t1_attn_mla_splitk(
    device const QT*      Q        [[buffer(0)]],
    device const KVT*     KV_lat   [[buffer(1)]],
    device float*         partials [[buffer(2)]],
    constant T1MlaParams& P        [[buffer(3)]],
    uint3                 tg       [[threadgroup_position_in_grid]],
    uint                  tid      [[thread_index_in_threadgroup]],
    uint                  sg_id    [[simdgroup_index_in_threadgroup]],
    uint                  lane     [[thread_index_in_simdgroup]]
) {
    constexpr uint MAX_DK = 640u;
    constexpr uint MAX_DV = 512u;
    constexpr uint MAX_EPT = MAX_DV / 32u; // 16
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float NEG_LARGE = -3.402823466e+38f;

    const uint sp = tg.x;
    const uint row = tg.y;
    const uint rows = P.b * P.h * P.tq;
    if (sp >= P.splits || row >= rows) return;

    const uint qi = row % P.tq;
    const uint bh = row / P.tq;
    const uint b = bh / P.h;

    const uint k_end = (P.causal != 0u) ? uint(min(ulong(P.tk), ulong(P.offset) + ulong(qi) + 1ul)) : P.tk;
    const uint chunk = (k_end + P.splits - 1u) / P.splits;
    const uint k_lo = sp * chunk;
    const uint k_hi = min(k_end, k_lo + chunk);

    const ulong part_stride = ulong(P.dv) + 2ul;
    device float* p_out = partials + (ulong(row) * P.splits + sp) * part_stride;

    if (k_lo >= k_hi) {
        if (sg_id == 0u && lane == 0u) {
            p_out[0] = NEG_LARGE;
            p_out[1] = 0.0f;
        }
        return;
    }

    // Stage Q[row, 0..dk] into SRAM once (2.5 KiB max), shared across all 4 simdgroups.
    alignas(16) threadgroup float Qs[MAX_DK];
    const ulong q_base = P.q_off + ulong(row) * P.dk;
    for (uint dd = tid; dd < P.dk; dd += 128u) {
        Qs[dd] = t1_to_f32(Q[q_base + dd]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong kv_base = P.kv_off + ulong(b) * P.kv_bs;
    const bool vec4_ok = ((P.dk & 3u) == 0u) && ((P.dv & 3u) == 0u) && ((kv_base & 3ul) == 0ul);
    float m_sg = NEG_LARGE;
    float l_sg = 0.0f;

    // Merge 4 simdgroups in SRAM (8 KiB max at Dv=512, 1 barrier).
    threadgroup float M_s[4];
    threadgroup float L_s[4];
    alignas(16) threadgroup float O_s[4][MAX_DV];

    if (vec4_ok) {
        const uint dv4 = P.dv >> 2;
        const uint dk4 = P.dk >> 2;
        threadgroup const float4* qs4 = reinterpret_cast<threadgroup const float4*>(Qs);
        float4 o4[4] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};
        const bool full_dv = (dv4 == 128u);
        const bool rope16 = ((dk4 - dv4) == 16u);
        const uint i0 = lane;
        const uint i1 = lane + 32u;
        const uint i2 = lane + 64u;
        const uint i3 = lane + 96u;
        const uint ir = dv4 + lane;
        for (uint kp = k_lo + sg_id; kp < k_hi; kp += 4u) {
            device const vec<KVT, 4>* kv4 =
                reinterpret_cast<device const vec<KVT, 4>*>(KV_lat + kv_base + ulong(kp) * P.dk);
            // Issue all 4 K_lat vector loads (+ RoPE tail) back-to-back before dot accumulation.
            const vec<KVT, 4> r0 = (full_dv || i0 < dv4) ? kv4[i0] : vec<KVT, 4>(0);
            const vec<KVT, 4> r1 = (full_dv || i1 < dv4) ? kv4[i1] : vec<KVT, 4>(0);
            const vec<KVT, 4> r2 = (full_dv || i2 < dv4) ? kv4[i2] : vec<KVT, 4>(0);
            const vec<KVT, 4> r3 = (full_dv || i3 < dv4) ? kv4[i3] : vec<KVT, 4>(0);
            const vec<KVT, 4> rr = (rope16 && lane < 16u) ? kv4[ir] : vec<KVT, 4>(0);

            const float4 cv0 = float4(r0);
            const float4 cv1 = float4(r1);
            const float4 cv2 = float4(r2);
            const float4 cv3 = float4(r3);

            float d0 = (full_dv || i0 < dv4) ? dot(qs4[i0], cv0) : 0.0f;
            float d1 = (full_dv || i1 < dv4) ? dot(qs4[i1], cv1) : 0.0f;
            if (full_dv || i2 < dv4) d0 += dot(qs4[i2], cv2);
            if (full_dv || i3 < dv4) d1 += dot(qs4[i3], cv3);
            float d = d0 + d1;
            if (rope16) {
                if (lane < 16u) {
                    d += dot(qs4[ir], float4(rr));
                }
            } else {
                for (uint idx = dv4 + lane; idx < dk4; idx += 32u) {
                    d += dot(qs4[idx], float4(kv4[idx]));
                }
            }
            const float score = simd_sum(d) * P.scale;
            const float new_m = (l_sg > 0.0f) ? max(m_sg, score) : score;
            const float a = (l_sg > 0.0f) ? fast::exp2((m_sg - new_m) * LOG2E) : 0.0f;
            const float p = fast::exp2((score - new_m) * LOG2E);
            l_sg = l_sg * a + p;
            m_sg = new_m;
            const float4 pv = float4(p);
            o4[0] = fma(pv, cv0, o4[0] * a);
            o4[1] = fma(pv, cv1, o4[1] * a);
            o4[2] = fma(pv, cv2, o4[2] * a);
            o4[3] = fma(pv, cv3, o4[3] * a);
        }
        if (lane == 0u) {
            M_s[sg_id] = m_sg;
            L_s[sg_id] = l_sg;
        }
        threadgroup float4* os4 = reinterpret_cast<threadgroup float4*>(O_s[sg_id]);
        _Pragma("unroll") for (uint i = 0; i < 4u; ++i) {
            const uint idx = lane + i * 32u;
            if (idx < dv4) os4[idx] = o4[i];
        }
    } else {
        float o_sg[MAX_EPT];
        _Pragma("unroll") for (uint i = 0; i < MAX_EPT; ++i) o_sg[i] = 0.0f;
        for (uint kp = k_lo + sg_id; kp < k_hi; kp += 4u) {
            device const KVT* k_ptr = KV_lat + kv_base + ulong(kp) * P.dk;
            float dot_v = 0.0f;
            for (uint dd = lane; dd < P.dk; dd += 32u) {
                dot_v = fma(Qs[dd], t1_to_f32(k_ptr[dd]), dot_v);
            }
            const float score = simd_sum(dot_v) * P.scale;
            const float new_m = (l_sg > 0.0f) ? max(m_sg, score) : score;
            const float a = (l_sg > 0.0f) ? fast::exp2((m_sg - new_m) * LOG2E) : 0.0f;
            const float p = fast::exp2((score - new_m) * LOG2E);
            l_sg = l_sg * a + p;
            m_sg = new_m;

            // Accumulate P @ C_kv only for dd < dv (skipping the Dk - Dv RoPE tail).
            _Pragma("unroll") for (uint i = 0; i < MAX_EPT; ++i) {
                const uint dd = lane + i * 32u;
                if (dd < P.dv) {
                    o_sg[i] = fma(p, t1_to_f32(k_ptr[dd]), o_sg[i] * a);
                }
            }
        }
        if (lane == 0u) {
            M_s[sg_id] = m_sg;
            L_s[sg_id] = l_sg;
        }
        _Pragma("unroll") for (uint i = 0; i < MAX_EPT; ++i) {
            const uint dd = lane + i * 32u;
            if (dd < P.dv) O_s[sg_id][dd] = o_sg[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float m_tot = NEG_LARGE;
        _Pragma("unroll") for (uint s = 0; s < 4u; ++s) {
            if (L_s[s] > 0.0f) m_tot = max(m_tot, M_s[s]);
        }
        float w_s[4];
        float l_tot = 0.0f;
        _Pragma("unroll") for (uint s = 0; s < 4u; ++s) {
            w_s[s] = (L_s[s] > 0.0f) ? fast::exp2((M_s[s] - m_tot) * LOG2E) : 0.0f;
            l_tot += L_s[s] * w_s[s];
        }
        if (lane == 0u) {
            p_out[0] = m_tot;
            p_out[1] = l_tot;
        }
        _Pragma("unroll") for (uint i = 0; i < MAX_EPT; ++i) {
            const uint dd = lane + i * 32u;
            if (dd < P.dv) {
                float acc = 0.0f;
                _Pragma("unroll") for (uint s = 0; s < 4u; ++s) {
                    acc = fma(w_s[s], O_s[s][dd], acc);
                }
                p_out[2u + dd] = acc;
            }
        }
    }
}

// Merges the per-split partials of one row: 8 simdgroups each fold every 8th split for the same 32 output
// columns, then simdgroup 0 adds the 8 results in fixed order (deterministic).
template <typename QT>
[[kernel]] void t1_attn_mla_reduce(
    device const float*   partials [[buffer(0)]],
    device QT*            O        [[buffer(1)]],
    constant T1MlaParams& P        [[buffer(2)]],
    uint3                 tg       [[threadgroup_position_in_grid]],
    uint                  sg_id    [[simdgroup_index_in_threadgroup]],
    uint                  lane     [[thread_index_in_simdgroup]]
) {
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float NEG_LARGE = -3.402823466e+38f;
    constexpr uint NSG = 8u;

    const uint d_idx = tg.x * 32u + lane;
    const uint row = tg.y;
    const uint rows = P.b * P.h * P.tq;
    if (row >= rows) return; // uniform across the threadgroup: the barrier below is safe

    const ulong part_stride = ulong(P.dv) + 2ul;
    const ulong base = ulong(row) * P.splits * part_stride;

    float mx = NEG_LARGE;
    for (uint s = lane; s < P.splits; s += 32u) {
        if (partials[base + ulong(s) * part_stride + 1ul] > 0.0f) {
            mx = max(mx, partials[base + ulong(s) * part_stride]);
        }
    }
    const float m_tot = simd_max(mx);
    float l_acc = 0.0f;
    float o_acc = 0.0f;
    const bool in_range = d_idx < P.dv;
    for (uint s = sg_id; s < P.splits; s += NSG) {
        const ulong po = base + ulong(s) * part_stride;
        const float ls = partials[po + 1ul];
        if (ls > 0.0f) {
            const float w = fast::exp2((partials[po] - m_tot) * LOG2E);
            l_acc += ls * w;
            if (in_range) o_acc = fma(w, partials[po + 2ul + d_idx], o_acc);
        }
    }
    threadgroup float L_r[NSG];
    threadgroup float O_r[NSG][32];
    if (lane == 0u) L_r[sg_id] = l_acc;
    O_r[sg_id][lane] = o_acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u && in_range) {
        float l_tot = 0.0f;
        float o_tot = 0.0f;
        _Pragma("unroll") for (uint i = 0; i < NSG; ++i) {
            l_tot += L_r[i];
            o_tot += O_r[i][lane];
        }
        const float out_v = (l_tot > 0.0f) ? (o_tot / l_tot) : as_type<float>(0x7fc00000u);
        O[ulong(row) * P.dv + d_idx] = t1_from_f32<QT>(out_v);
    }
}

#define RX_T1_MLA_PAIR(TAG, QT, KVT)                                                               \
    template [[host_name("t1_attn_mla_splitk_" #TAG)]]                                             \
    [[kernel]] void t1_attn_mla_splitk<QT, KVT>(                                                   \
        device const QT*, device const KVT*, device float*, constant T1MlaParams&,                 \
        uint3, uint, uint, uint);

#define RX_T1_MLA_RED(TAG, QT)                                                                     \
    template [[host_name("t1_attn_mla_reduce_" #TAG)]]                                             \
    [[kernel]] void t1_attn_mla_reduce<QT>(                                                        \
        device const float*, device QT*, constant T1MlaParams&, uint3, uint, uint);

RX_T1_MLA_PAIR(f32, float, float)
RX_T1_MLA_PAIR(f16, half, half)
RX_T1_MLA_PAIR(bf16, bfloat, bfloat)
RX_T1_MLA_PAIR(f32_f16, float, half)
RX_T1_MLA_PAIR(f32_bf16, float, bfloat)

RX_T1_MLA_RED(f32, float)
RX_T1_MLA_RED(f16, half)
RX_T1_MLA_RED(bf16, bfloat)
