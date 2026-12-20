// Tier T1 register-resident Split-K FlashDecoding (`ExecMode::Fast`, `Tq <= 4`, `D in {64,128,256,512}`):
//   - Pass 1: `t1_attn_flash_decode_d{D}_{dt}` (dense KV) and `t1_attn_flash_decode_q8_d{D}_{dt}`
//     (packed KvQuant::Q8 U32 rows dequantized directly in registers — zero kv_dequantize copy!)
//   - Pass 2: `t1_attn_flash_decode_reduce_{dt}` (deterministic ascending log-sum-exp merge)
// Zero global `P_scores` scratch buffer, zero threadgroup barriers inside the K/V loop.

struct T1FlashDecodeParams {
    uint b, h, hkv, tq;
    uint tk, d, offset, window;
    uint causal, splits, row_words, group;
    float scale, _pad;
    ulong kv_hs;
    ulong k_off;
    ulong v_off;
    ulong q_off;
};

template <typename QT>
static inline void t1_q8_sb(device const uint* row, uint vw, uint g, thread float& s, thread float& b);

template <>
inline void t1_q8_sb<float>(device const uint* row, uint vw, uint g, thread float& s, thread float& b) {
    s = as_type<float>(row[vw + 2u * g]);
    b = as_type<float>(row[vw + 2u * g + 1u]);
}

template <>
inline void t1_q8_sb<half>(device const uint* row, uint vw, uint g, thread float& s, thread float& b) {
    const uint pb = row[vw + g];
    s = float(as_type<half>(ushort(pb & 0xffffu)));
    b = float(as_type<half>(ushort(pb >> 16)));
}

template <>
inline void t1_q8_sb<bfloat>(device const uint* row, uint vw, uint g, thread float& s, thread float& b) {
    const uint pb = row[vw + g];
    s = float(as_type<bfloat>(ushort(pb & 0xffffu)));
    b = float(as_type<bfloat>(ushort(pb >> 16)));
}

template <typename QT>
static inline float t1_q8_at(device const uint* row, uint dd, uint d_total, uint group) {
    const uint vw = d_total >> 2;
    const uint g = dd / group;
    const uint word = row[dd >> 2];
    const float q = float((word >> ((dd & 3u) * 8u)) & 0xffu);
    float s, b;
    t1_q8_sb<QT>(row, vw, g, s, b);
    return fma(s, q, b);
}

template <typename QT, typename KVT, uint D, bool IS_Q8>
[[kernel]] void t1_attn_flash_decode_impl(
    device const QT*              Q        [[buffer(0)]],
    device const KVT*             K        [[buffer(1)]],
    device const KVT*             V        [[buffer(2)]],
    device float*                 partials [[buffer(3)]],
    constant T1FlashDecodeParams& P        [[buffer(4)]],
    uint3                         tg       [[threadgroup_position_in_grid]],
    uint                          sg_id    [[simdgroup_index_in_threadgroup]],
    uint                          lane     [[thread_index_in_simdgroup]]
) {
    constexpr uint EPT = D / 32u; // elements per lane (2, 4, 8, 16)
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float NEG_LARGE = -3.402823466e+38f;

    const uint sp = tg.x;
    const uint row = tg.y;
    const uint rows = P.b * P.h * P.tq;
    if (sp >= P.splits || row >= rows) return;

    const uint qi = row % P.tq;
    const uint bh = row / P.tq;
    const uint b = bh / P.h;
    const uint h = bh % P.h;
    const uint kv_h = h / (P.h / P.hkv);

    const uint k_end = (P.causal != 0u) ? min(P.tk, P.offset + qi + 1u) : P.tk;
    uint k_start = 0u;
    if (P.causal != 0u && P.window > 0u && P.offset + qi + 1u > P.window) {
        k_start = P.offset + qi + 1u - P.window;
    }

    const uint vis = (k_end > k_start) ? (k_end - k_start) : 0u;
    const uint chunk = (vis + P.splits - 1u) / P.splits;
    const uint k_lo = k_start + sp * chunk;
    const uint k_hi = min(k_end, k_lo + chunk);

    const ulong part_stride = ulong(D) + 2ul;
    device float* p_out = partials + (ulong(row) * P.splits + sp) * part_stride;

    if (k_lo >= k_hi) {
        if (sg_id == 0u && lane == 0u) {
            p_out[0] = NEG_LARGE;
            p_out[1] = 0.0f;
        }
        return;
    }

    const ulong q_base = P.q_off + ulong(row) * D;
    const ulong kv_head_idx = ulong(b * P.hkv + kv_h);
    const ulong k_base = P.k_off + kv_head_idx * P.kv_hs;
    const ulong v_base = P.v_off + kv_head_idx * P.kv_hs;
    const ulong row_stride = IS_Q8 ? ulong(P.row_words) : ulong(D);

    float m_sg = NEG_LARGE;
    float l_sg = 0.0f;

    // Merge 4 simdgroups in SRAM (8 KiB max at D=512, 1 barrier)
    threadgroup float M_s[4];
    threadgroup float L_s[4];
    alignas(16) threadgroup float O_s[4][D];

    const bool vec4_ok = (!IS_Q8) && (EPT >= 4u) && ((q_base & 3ul) == 0ul)
        && ((k_base & 3ul) == 0ul) && ((v_base & 3ul) == 0ul);
    if (vec4_ok) {
        constexpr uint V4 = (EPT >= 4u) ? (EPT / 4u) : 1u;
        device const vec<QT, 4>* q_ptr4 = reinterpret_cast<device const vec<QT, 4>*>(Q + q_base);
        float4 q4[V4];
        float4 o4[V4];
        _Pragma("unroll") for (uint i = 0; i < V4; ++i) {
            q4[i] = float4(q_ptr4[lane + i * 32u]);
            o4[i] = float4(0.0f);
        }
        for (uint kp = k_lo + sg_id; kp < k_hi; kp += 4u) {
            device const vec<KVT, 4>* k4 =
                reinterpret_cast<device const vec<KVT, 4>*>(K + k_base + ulong(kp) * D);
            device const vec<KVT, 4>* v4 =
                reinterpret_cast<device const vec<KVT, 4>*>(V + v_base + ulong(kp) * D);
            vec<KVT, 4> kr[V4];
            _Pragma("unroll") for (uint i = 0; i < V4; ++i) kr[i] = k4[lane + i * 32u];
            float d = 0.0f;
            _Pragma("unroll") for (uint i = 0; i < V4; ++i) d += dot(q4[i], float4(kr[i]));
            const float score = simd_sum(d) * P.scale;
            const float new_m = (l_sg > 0.0f) ? max(m_sg, score) : score;
            const float a = (l_sg > 0.0f) ? fast::exp2((m_sg - new_m) * LOG2E) : 0.0f;
            const float p = fast::exp2((score - new_m) * LOG2E);
            l_sg = l_sg * a + p;
            m_sg = new_m;
            vec<KVT, 4> vr[V4];
            _Pragma("unroll") for (uint i = 0; i < V4; ++i) vr[i] = v4[lane + i * 32u];
            const float4 pv = float4(p);
            _Pragma("unroll") for (uint i = 0; i < V4; ++i) o4[i] = fma(pv, float4(vr[i]), o4[i] * a);
        }
        if (lane == 0u) {
            M_s[sg_id] = m_sg;
            L_s[sg_id] = l_sg;
        }
        threadgroup float4* os4 = reinterpret_cast<threadgroup float4*>(O_s[sg_id]);
        _Pragma("unroll") for (uint i = 0; i < V4; ++i) os4[lane + i * 32u] = o4[i];
    } else {
        float qv[EPT];
        float o_sg[EPT];
        _Pragma("unroll") for (uint i = 0; i < EPT; ++i) {
            qv[i] = t1_to_f32(Q[q_base + lane + i * 32u]);
            o_sg[i] = 0.0f;
        }
        for (uint kp = k_lo + sg_id; kp < k_hi; kp += 4u) {
            const ulong k_row = k_base + ulong(kp) * row_stride;
            const ulong v_row = v_base + ulong(kp) * row_stride;
            float dot_v = 0.0f;
            _Pragma("unroll") for (uint i = 0; i < EPT; ++i) {
                const uint dd = lane + i * 32u;
                float kv;
                if (IS_Q8) {
                    kv = t1_q8_at<QT>(reinterpret_cast<device const uint*>(K + k_row), dd, D, P.group);
                } else {
                    kv = t1_to_f32(K[k_row + dd]);
                }
                dot_v = fma(qv[i], kv, dot_v);
            }
            const float score = simd_sum(dot_v) * P.scale;
            const float new_m = (l_sg > 0.0f) ? max(m_sg, score) : score;
            const float a = (l_sg > 0.0f) ? fast::exp2((m_sg - new_m) * LOG2E) : 0.0f;
            const float p = fast::exp2((score - new_m) * LOG2E);
            l_sg = l_sg * a + p;
            m_sg = new_m;
            _Pragma("unroll") for (uint i = 0; i < EPT; ++i) {
                const uint dd = lane + i * 32u;
                float vv;
                if (IS_Q8) {
                    vv = t1_q8_at<QT>(reinterpret_cast<device const uint*>(V + v_row), dd, D, P.group);
                } else {
                    vv = t1_to_f32(V[v_row + dd]);
                }
                o_sg[i] = fma(p, vv, o_sg[i] * a);
            }
        }
        if (lane == 0u) {
            M_s[sg_id] = m_sg;
            L_s[sg_id] = l_sg;
        }
        _Pragma("unroll") for (uint i = 0; i < EPT; ++i) {
            O_s[sg_id][lane + i * 32u] = o_sg[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float m_tot = NEG_LARGE;
        bool any_nan = false;
        _Pragma("unroll") for (uint s = 0; s < 4u; ++s) {
            if (isnan(M_s[s]) || isnan(L_s[s])) any_nan = true;
            if (L_s[s] > 0.0f) m_tot = max(m_tot, M_s[s]);
        }
        float w_s[4];
        float l_tot = 0.0f;
        _Pragma("unroll") for (uint s = 0; s < 4u; ++s) {
            w_s[s] = (L_s[s] > 0.0f) ? fast::exp2((M_s[s] - m_tot) * LOG2E) : 0.0f;
            l_tot += L_s[s] * w_s[s];
        }
        if (lane == 0u) {
            p_out[0] = any_nan ? as_type<float>(0x7fc00000u) : m_tot;
            p_out[1] = any_nan ? as_type<float>(0x7fc00000u) : l_tot;
        }
        _Pragma("unroll") for (uint i = 0; i < EPT; ++i) {
            const uint dd = lane + i * 32u;
            float acc = 0.0f;
            _Pragma("unroll") for (uint s = 0; s < 4u; ++s) {
                acc = fma(w_s[s], O_s[s][dd], acc);
            }
            p_out[2u + dd] = acc;
        }
    }
}

template <typename QT>
[[kernel]] void t1_attn_flash_decode_reduce(
    device const float*           partials [[buffer(0)]],
    device QT*                    O        [[buffer(1)]],
    constant T1FlashDecodeParams& P        [[buffer(2)]],
    uint3                         tg       [[threadgroup_position_in_grid]],
    uint                          lane     [[thread_index_in_simdgroup]]
) {
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float NEG_LARGE = -3.402823466e+38f;

    const uint d_idx = tg.x * 32u + lane;
    const uint row = tg.y;
    const uint rows = P.b * P.h * P.tq;
    if (d_idx >= P.d || row >= rows) return;

    const ulong part_stride = ulong(P.d) + 2ul;
    const ulong base = ulong(row) * P.splits * part_stride;

    float m_tot = NEG_LARGE;
    for (uint s = 0; s < P.splits; ++s) {
        const ulong po = base + ulong(s) * part_stride;
        const float ms = partials[po];
        const float ls = partials[po + 1ul];
        if (isnan(ms) || isnan(ls)) {
            O[ulong(row) * P.d + d_idx] = t1_from_f32<QT>(as_type<float>(0x7fc00000u));
            return;
        }
        if (ls > 0.0f) {
            m_tot = max(m_tot, ms);
        }
    }
    float l_tot = 0.0f;
    float o_tot = 0.0f;
    for (uint s = 0; s < P.splits; ++s) {
        const ulong po = base + ulong(s) * part_stride;
        const float ls = partials[po + 1ul];
        if (ls > 0.0f) {
            const float w = fast::exp2((partials[po] - m_tot) * LOG2E);
            l_tot += ls * w;
            o_tot = fma(w, partials[po + 2ul + d_idx], o_tot);
        }
    }
    const float out_v = (l_tot > 0.0f) ? (o_tot / l_tot) : as_type<float>(0x7fc00000u);
    O[ulong(row) * P.d + d_idx] = t1_from_f32<QT>(out_v);
}

// `t1_attn_flash_decode_reduce` whose output is multiplied by `sigmoid(G)` (Muse's pre-`o_proj` attention gate);
// `O` is then `[B, 1, H * D]`, the transposed layout of the single query row.
template <typename QT>
[[kernel]] void t1_attn_flash_decode_reduce_gated(
    device const float*           partials [[buffer(0)]],
    device QT*                    O        [[buffer(1)]],
    constant T1FlashDecodeParams& P        [[buffer(2)]],
    device const QT*              G        [[buffer(3)]],
    uint3                         tg       [[threadgroup_position_in_grid]],
    uint                          lane     [[thread_index_in_simdgroup]]
) {
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float NEG_LARGE = -3.402823466e+38f;

    const uint d_idx = tg.x * 32u + lane;
    const uint row = tg.y;
    const uint rows = P.b * P.h * P.tq;
    if (d_idx >= P.d || row >= rows) return;

    const ulong part_stride = ulong(P.d) + 2ul;
    const ulong base = ulong(row) * P.splits * part_stride;

    float m_tot = NEG_LARGE;
    for (uint s = 0; s < P.splits; ++s) {
        const ulong po = base + ulong(s) * part_stride;
        const float ms = partials[po];
        const float ls = partials[po + 1ul];
        if (isnan(ms) || isnan(ls)) {
            O[ulong(row) * P.d + d_idx] = t1_from_f32<QT>(as_type<float>(0x7fc00000u));
            return;
        }
        if (ls > 0.0f) {
            m_tot = max(m_tot, ms);
        }
    }
    float l_tot = 0.0f;
    float o_tot = 0.0f;
    for (uint s = 0; s < P.splits; ++s) {
        const ulong po = base + ulong(s) * part_stride;
        const float ls = partials[po + 1ul];
        if (ls > 0.0f) {
            const float w = fast::exp2((partials[po] - m_tot) * LOG2E);
            l_tot += ls * w;
            o_tot = fma(w, partials[po + 2ul + d_idx], o_tot);
        }
    }
    const float out_v = (l_tot > 0.0f) ? (o_tot / l_tot) : as_type<float>(0x7fc00000u);
    // the attention gate of the caller's next op, folded in: R(R(o) * R(sigmoid(g))) as the separate ops round
    const ulong oi = ulong(row) * P.d + d_idx;
    const float o_r = t1_to_f32(t1_from_f32<QT>(out_v));
    const float g_r = t1_to_f32(t1_from_f32<QT>(1.0f / (1.0f + precise::exp(-t1_to_f32(G[oi])))));
    O[oi] = t1_from_f32<QT>(o_r * g_r);
}

#define RX_T1_FD_INST(DTAG, QT, KVT, D)                                                            \
    template [[host_name("t1_attn_flash_decode_d" #D "_" #DTAG)]]                                  \
    [[kernel]] void t1_attn_flash_decode_impl<QT, KVT, D, false>(                                  \
        device const QT*, device const KVT*, device const KVT*, device float*,                     \
        constant T1FlashDecodeParams&, uint3, uint, uint);

#define RX_T1_FD_ALL_D(DTAG, QT, KVT)                                                              \
    RX_T1_FD_INST(DTAG, QT, KVT, 64)                                                               \
    RX_T1_FD_INST(DTAG, QT, KVT, 128)                                                              \
    RX_T1_FD_INST(DTAG, QT, KVT, 256)                                                              \
    RX_T1_FD_INST(DTAG, QT, KVT, 512)

RX_T1_FD_ALL_D(f32, float, float)
RX_T1_FD_ALL_D(f16, half, half)
RX_T1_FD_ALL_D(bf16, bfloat, bfloat)
RX_T1_FD_ALL_D(f32_kvf16, float, half)
RX_T1_FD_ALL_D(f32_kvbf16, float, bfloat)

#define RX_T1_FD_Q8_INST(DTAG, QT, D)                                                              \
    template [[host_name("t1_attn_flash_decode_q8_d" #D "_" #DTAG)]]                               \
    [[kernel]] void t1_attn_flash_decode_impl<QT, uint, D, true>(                                  \
        device const QT*, device const uint*, device const uint*, device float*,                   \
        constant T1FlashDecodeParams&, uint3, uint, uint);

#define RX_T1_FD_Q8_ALL_D(DTAG, QT)                                                                \
    RX_T1_FD_Q8_INST(DTAG, QT, 64)                                                                 \
    RX_T1_FD_Q8_INST(DTAG, QT, 128)                                                                \
    RX_T1_FD_Q8_INST(DTAG, QT, 256)                                                                \
    RX_T1_FD_Q8_INST(DTAG, QT, 512)

RX_T1_FD_Q8_ALL_D(f32, float)
RX_T1_FD_Q8_ALL_D(f16, half)
RX_T1_FD_Q8_ALL_D(bf16, bfloat)

#define RX_T1_FD_RED(DTAG, QT)                                                                     \
    template [[host_name("t1_attn_flash_decode_reduce_" #DTAG)]]                                   \
    [[kernel]] void t1_attn_flash_decode_reduce<QT>(                                               \
        device const float*, device QT*, constant T1FlashDecodeParams&, uint3, uint);

RX_T1_FD_RED(f32, float)
RX_T1_FD_RED(f16, half)
RX_T1_FD_RED(bf16, bfloat)

#define RX_T1_FD_RED_GATED(DTAG, QT)                                                               \
    template [[host_name("t1_attn_flash_decode_reduce_gated_" #DTAG)]]                             \
    [[kernel]] void t1_attn_flash_decode_reduce_gated<QT>(                                         \
        device const float*, device QT*, constant T1FlashDecodeParams&, device const QT*, uint3, uint);

RX_T1_FD_RED_GATED(f32, float)
RX_T1_FD_RED_GATED(f16, half)
RX_T1_FD_RED_GATED(bf16, bfloat)

// Zero-copy pointer-array batched Split-K FlashDecoding across B <= 16 independent slots.
// Reads Q directly from contiguous [1, H, M_tot, D] (no per-slot Copy), writes partials indexed
// by `row = qi * H + h` so `t1_attn_flash_decode_reduce` writes directly into [1, M_tot, H * D]
// (zero per-slot Transpose, zero Concat).
template <typename QT, typename KVT, uint D>
[[kernel]] void t1_attn_flash_decode_batch_impl(
    device const QT*              Q         [[buffer(0)]],
    constant ulong*               k_ptrs    [[buffer(1)]],
    constant ulong*               v_ptrs    [[buffer(2)]],
    constant ulong*               kv_hs_arr [[buffer(3)]],
    device const uint4*           meta      [[buffer(4)]],
    device float*                 partials  [[buffer(5)]],
    constant T1FlashDecodeParams& P         [[buffer(6)]],
    uint3                         tg        [[threadgroup_position_in_grid]],
    uint                          sg_id     [[simdgroup_index_in_threadgroup]],
    uint                          lane      [[thread_index_in_simdgroup]]
) {
    constexpr uint EPT = D / 32u;
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float NEG_LARGE = -3.402823466e+38f;

    const uint sp = tg.x;
    const uint row = tg.y;
    const uint rows = P.tq * P.h;
    if (sp >= P.splits || row >= rows) return;

    const uint qi = row / P.h;
    const uint h = row % P.h;
    const uint kv_h = h / (P.h / P.hkv);

    const uint4 m = meta[qi];
    const uint s_idx = m.x;
    const uint k_start = m.z;
    const uint k_end = m.w;

    const uint vis = (k_end > k_start) ? (k_end - k_start) : 0u;
    const uint chunk = (vis + P.splits - 1u) / P.splits;
    const uint k_lo = k_start + sp * chunk;
    const uint k_hi = min(k_end, k_lo + chunk);

    const ulong part_stride = ulong(D) + 2ul;
    device float* p_out = partials + (ulong(row) * P.splits + sp) * part_stride;

    if (k_lo >= k_hi) {
        if (sg_id == 0u && lane == 0u) {
            p_out[0] = NEG_LARGE;
            p_out[1] = 0.0f;
        }
        return;
    }

    const ulong q_base = P.q_off + (ulong(h) * P.tq + qi) * D;
    const ulong k_addr = k_ptrs[s_idx];
    const ulong v_addr = v_ptrs[s_idx];
    const ulong kv_hs = kv_hs_arr[s_idx];
    device const KVT* K = reinterpret_cast<device const KVT*>(k_addr);
    device const KVT* V = reinterpret_cast<device const KVT*>(v_addr);
    const ulong k_base = ulong(kv_h) * kv_hs;
    const ulong v_base = ulong(kv_h) * kv_hs;

    float m_sg = NEG_LARGE;
    float l_sg = 0.0f;

    threadgroup float M_s[4];
    threadgroup float L_s[4];
    alignas(16) threadgroup float O_s[4][D];

    constexpr ulong KV4_MASK = ulong(sizeof(vec<KVT, 4>)) - 1ul;
    const bool vec4_ok = (EPT >= 4u) && ((q_base & 3ul) == 0ul)
        && ((k_base & 3ul) == 0ul) && ((v_base & 3ul) == 0ul)
        && (((k_addr | v_addr) & KV4_MASK) == 0ul);
    if (vec4_ok) {
        constexpr uint V4 = (EPT >= 4u) ? (EPT / 4u) : 1u;
        device const vec<QT, 4>* q_ptr4 = reinterpret_cast<device const vec<QT, 4>*>(Q + q_base);
        float4 q4[V4];
        float4 o4[V4];
        _Pragma("unroll") for (uint i = 0; i < V4; ++i) {
            q4[i] = float4(q_ptr4[lane + i * 32u]);
            o4[i] = float4(0.0f);
        }
        for (uint kp = k_lo + sg_id; kp < k_hi; kp += 4u) {
            device const vec<KVT, 4>* k4 =
                reinterpret_cast<device const vec<KVT, 4>*>(K + k_base + ulong(kp) * D);
            device const vec<KVT, 4>* v4 =
                reinterpret_cast<device const vec<KVT, 4>*>(V + v_base + ulong(kp) * D);
            vec<KVT, 4> kr[V4];
            _Pragma("unroll") for (uint i = 0; i < V4; ++i) kr[i] = k4[lane + i * 32u];
            float d = 0.0f;
            _Pragma("unroll") for (uint i = 0; i < V4; ++i) d += dot(q4[i], float4(kr[i]));
            const float score = simd_sum(d) * P.scale;
            const float new_m = (l_sg > 0.0f) ? max(m_sg, score) : score;
            const float a = (l_sg > 0.0f) ? fast::exp2((m_sg - new_m) * LOG2E) : 0.0f;
            const float p = fast::exp2((score - new_m) * LOG2E);
            l_sg = l_sg * a + p;
            m_sg = new_m;
            vec<KVT, 4> vr[V4];
            _Pragma("unroll") for (uint i = 0; i < V4; ++i) vr[i] = v4[lane + i * 32u];
            const float4 pv = float4(p);
            _Pragma("unroll") for (uint i = 0; i < V4; ++i) o4[i] = fma(pv, float4(vr[i]), o4[i] * a);
        }
        if (lane == 0u) {
            M_s[sg_id] = m_sg;
            L_s[sg_id] = l_sg;
        }
        threadgroup float4* os4 = reinterpret_cast<threadgroup float4*>(O_s[sg_id]);
        _Pragma("unroll") for (uint i = 0; i < V4; ++i) os4[lane + i * 32u] = o4[i];
    } else {
        float qv[EPT];
        float o_sg[EPT];
        _Pragma("unroll") for (uint i = 0; i < EPT; ++i) {
            qv[i] = t1_to_f32(Q[q_base + lane + i * 32u]);
            o_sg[i] = 0.0f;
        }
        for (uint kp = k_lo + sg_id; kp < k_hi; kp += 4u) {
            const ulong k_row = k_base + ulong(kp) * D;
            const ulong v_row = v_base + ulong(kp) * D;
            float dot_v = 0.0f;
            _Pragma("unroll") for (uint i = 0; i < EPT; ++i) {
                dot_v = fma(qv[i], t1_to_f32(K[k_row + lane + i * 32u]), dot_v);
            }
            const float score = simd_sum(dot_v) * P.scale;
            const float new_m = (l_sg > 0.0f) ? max(m_sg, score) : score;
            const float a = (l_sg > 0.0f) ? fast::exp2((m_sg - new_m) * LOG2E) : 0.0f;
            const float p = fast::exp2((score - new_m) * LOG2E);
            l_sg = l_sg * a + p;
            m_sg = new_m;
            _Pragma("unroll") for (uint i = 0; i < EPT; ++i) {
                o_sg[i] = fma(p, t1_to_f32(V[v_row + lane + i * 32u]), o_sg[i] * a);
            }
        }
        if (lane == 0u) {
            M_s[sg_id] = m_sg;
            L_s[sg_id] = l_sg;
        }
        _Pragma("unroll") for (uint i = 0; i < EPT; ++i) {
            O_s[sg_id][lane + i * 32u] = o_sg[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float m_tot = NEG_LARGE;
        bool any_nan = false;
        _Pragma("unroll") for (uint s = 0; s < 4u; ++s) {
            if (isnan(M_s[s]) || isnan(L_s[s])) any_nan = true;
            if (L_s[s] > 0.0f) m_tot = max(m_tot, M_s[s]);
        }
        float w_s[4];
        float l_tot = 0.0f;
        _Pragma("unroll") for (uint s = 0; s < 4u; ++s) {
            w_s[s] = (L_s[s] > 0.0f) ? fast::exp2((M_s[s] - m_tot) * LOG2E) : 0.0f;
            l_tot += L_s[s] * w_s[s];
        }
        if (lane == 0u) {
            p_out[0] = any_nan ? as_type<float>(0x7fc00000u) : m_tot;
            p_out[1] = any_nan ? as_type<float>(0x7fc00000u) : l_tot;
        }
        _Pragma("unroll") for (uint i = 0; i < EPT; ++i) {
            const uint dd = lane + i * 32u;
            float acc = 0.0f;
            _Pragma("unroll") for (uint s = 0; s < 4u; ++s) {
                acc = fma(w_s[s], O_s[s][dd], acc);
            }
            p_out[2u + dd] = acc;
        }
    }
}

#define RX_T1_FDB_INST(DTAG, QT, KVT, D)                                                           \
    template [[host_name("t1_attn_flash_decode_batch_d" #D "_" #DTAG)]]                            \
    [[kernel]] void t1_attn_flash_decode_batch_impl<QT, KVT, D>(                                   \
        device const QT*, constant ulong*, constant ulong*, constant ulong*,                       \
        device const uint4*, device float*, constant T1FlashDecodeParams&, uint3, uint, uint);

#define RX_T1_FDB_ALL_D(DTAG, QT, KVT)                                                             \
    RX_T1_FDB_INST(DTAG, QT, KVT, 64)                                                              \
    RX_T1_FDB_INST(DTAG, QT, KVT, 128)                                                             \
    RX_T1_FDB_INST(DTAG, QT, KVT, 256)                                                             \
    RX_T1_FDB_INST(DTAG, QT, KVT, 512)

RX_T1_FDB_ALL_D(f32, float, float)
RX_T1_FDB_ALL_D(f16, half, half)
RX_T1_FDB_ALL_D(bf16, bfloat, bfloat)
RX_T1_FDB_ALL_D(f32_kvf16, float, half)
RX_T1_FDB_ALL_D(f32_kvbf16, float, bfloat)
