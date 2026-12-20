// Tier T1 Q4_0 matvec for M == 1 decode (`ExecMode::Fast`, contiguous activations) over the pair-interleaved rows
// of `reference::gguf` (one u32 array per row: per two 32-element blocks 9 words, the word of both f16 `d`, then
// the 4 quant words of each block; an odd last block takes 5 words; the array is bound as both QS and META).
//   - Lane `l` of a simdgroup owns blocks `l`, `l + 32`, ...: per row one 16-byte quant load and the pair's `d`
//     word (a row's lanes read contiguous 18-byte-per-block runs).
//   - A block computes `d * sum((q - 8) * x)`; the nibbles of a word are converted four at a time
//     (`w & 0x0f0f0f0f` holds the even elements, `(w >> 4) & 0x0f0f0f0f` the odd ones) and offset by 8 before
//     the product: the regrouped `sum(q * x) - 8 * sum(x)` cancels badly on the massive activations of some
//     tokens (Muse 1.5 Q4_0 decode: mean KL 7.7e-4 against the exact tier, 3e-5 for this form).
//   - NR rows per simdgroup reuse the activation registers; NSG simdgroups per threadgroup.
// Not the exact tier: the f32 sums regroup the per-element `(q - 8) * d` of the T2 kernel.

// the block's 32 activations, regrouped so that a quant word's even and odd elements are float4s
template <typename T>
static inline void t1_q40_load_x(device const vec<T, 4>* a4, uint b, thread float4 (&xe)[4][2]) {
    device const vec<T, 4>* xp = a4 + ulong(b) * 8ul;
    _Pragma("unroll") for (uint w = 0; w < 4u; ++w) {
        const float4 x0 = float4(xp[2u * w]), x1 = float4(xp[2u * w + 1u]);
        xe[w][0] = float4(x0.x, x0.z, x1.x, x1.z);
        xe[w][1] = float4(x0.y, x0.w, x1.y, x1.w);
    }
}

// one row's contribution of block `b`
static inline float t1_q40_row_dot(device const uint* row, uint b, const thread float4 (&xe)[4][2]) {
    device const uint* pair = row + 9u * (b >> 1);
    const uint h = b & 1u;
    const packed_uint4 q = *reinterpret_cast<device const packed_uint4*>(pair + 1u + 4u * h);
    float acc = 0.0f;
    _Pragma("unroll") for (uint w = 0; w < 4u; ++w) {
        const float4 lo = float4(as_type<uchar4>(q[w] & 0x0f0f0f0fu)) - 8.0f;
        const float4 hi = float4(as_type<uchar4>((q[w] >> 4) & 0x0f0f0f0fu)) - 8.0f;
        acc += dot(xe[w][0], lo) + dot(xe[w][1], hi);
    }
    const float d = float(as_type<half2>(pair[0])[h]);
    return d * acc;
}

template <typename T, uint NR, uint NSG>
[[kernel]] void t1_q40_qmv(
    device const T*          A  [[buffer(0)]],
    device const uint*       QS [[buffer(1)]],
    device const uint*       MT [[buffer(2)]],
    device T*                C  [[buffer(3)]],
    constant T1GgufParams&   p  [[buffer(4)]],
    uint3                    tg [[threadgroup_position_in_grid]],
    uint                     sg_id [[simdgroup_index_in_threadgroup]],
    uint                     lane  [[thread_index_in_simdgroup]]
) {
    const uint n_base = (tg.x * NSG + sg_id) * NR;
    const uint b = tg.z;
    if (n_base >= p.n || b >= p.batch) return;
    const uint nb = p.k >> 5;
    const ulong row_w = 9ul * (nb >> 1) + 5ul * (nb & 1u);
    device const vec<T, 4>* a4 = reinterpret_cast<device const vec<T, 4>*>(A + p.a_off + long(b) * p.a_bs);
    device const uint* rows[NR];
    _Pragma("unroll") for (uint r = 0; r < NR; ++r) {
        rows[r] = QS + ulong(min(n_base + r, p.n - 1u)) * row_w;
    }
    float acc[NR];
    _Pragma("unroll") for (uint r = 0; r < NR; ++r) acc[r] = 0.0f;
    for (uint b = lane; b < nb; b += 32u) {
        float4 xe[4][2];
        t1_q40_load_x<T>(a4, b, xe);
        _Pragma("unroll") for (uint r = 0; r < NR; ++r) acc[r] += t1_q40_row_dot(rows[r], b, xe);
    }
    _Pragma("unroll") for (uint r = 0; r < NR; ++r) {
        const float s = simd_sum(acc[r]);
        if (lane == 0u && n_base + r < p.n) C[ulong(b) * p.n + n_base + r] = t1_from_f32<T>(s);
    }
}

// Fused dense `[gate; up]` + SwiGLU (p.m == 0) | GeGLU (p.m != 0): rows `0..p.n` of the weight are
// the gate, rows `p.n..2 * p.n` the up projection; as `t1_gguf_qmv_act` with the Q4_0 row schedule.
template <typename T, uint NR, uint NSG>
[[kernel]] void t1_q40_act(
    device const T*          A  [[buffer(0)]],
    device const uint*       QS [[buffer(1)]],
    device const uint*       MT [[buffer(2)]],
    device T*                C  [[buffer(3)]],
    constant T1GgufParams&   p  [[buffer(4)]],
    uint3                    tg [[threadgroup_position_in_grid]],
    uint                     sg_id [[simdgroup_index_in_threadgroup]],
    uint                     lane  [[thread_index_in_simdgroup]]
) {
    const uint n_base = (tg.x * NSG + sg_id) * NR;
    const uint b = tg.z;
    if (n_base >= p.n || b >= p.batch) return;
    const uint nb = p.k >> 5;
    const ulong row_w = 9ul * (nb >> 1) + 5ul * (nb & 1u);
    device const vec<T, 4>* a4 = reinterpret_cast<device const vec<T, 4>*>(A + p.a_off + long(b) * p.a_bs);
    device const uint* g_rows[NR];
    device const uint* u_rows[NR];
    _Pragma("unroll") for (uint r = 0; r < NR; ++r) {
        const ulong row = ulong(min(n_base + r, p.n - 1u));
        g_rows[r] = QS + row * row_w;
        u_rows[r] = QS + (row + ulong(p.n)) * row_w;
    }
    float acc_g[NR], acc_u[NR];
    _Pragma("unroll") for (uint r = 0; r < NR; ++r) { acc_g[r] = 0.0f; acc_u[r] = 0.0f; }
    for (uint b = lane; b < nb; b += 32u) {
        float4 xe[4][2];
        t1_q40_load_x<T>(a4, b, xe);
        _Pragma("unroll") for (uint r = 0; r < NR; ++r) {
            acc_g[r] += t1_q40_row_dot(g_rows[r], b, xe);
            acc_u[r] += t1_q40_row_dot(u_rows[r], b, xe);
        }
    }
    _Pragma("unroll") for (uint r = 0; r < NR; ++r) {
        const float g = simd_sum(acc_g[r]);
        const float u = simd_sum(acc_u[r]);
        const uint col = n_base + r;
        if (lane == 0u && col < p.n) {
            float act;
            if (p.m != 0u) {
                const float inner = 0.7978845608028654f * (g + 0.044715f * g * g * g);
                act = 0.5f * g * (1.0f + fast::tanh(clamp(inner, -15.0f, 15.0f)));
            } else {
                act = (g >= -80.0f) ? (g / (1.0f + fast::exp(-g))) : 0.0f;
            }
            C[ulong(b) * p.n + col] = t1_from_f32<T>(act * u);
        }
    }
}

#define RX_T1_Q40_INST(KIND, NR, NSG, DTAG, DTYPE)                                                 \
    template [[host_name("t1_gguf_q40_" #KIND "_nr" #NR "_sg" #NSG "_" #DTAG)]]                    \
    [[kernel]] void t1_q40_##KIND<DTYPE, NR, NSG>(                                                 \
        device const DTYPE*, device const uint*, device const uint*, device DTYPE*,                \
        constant T1GgufParams&, uint3, uint, uint);

#define RX_T1_Q40_QMV_DT(NR, NSG)                                                                  \
    RX_T1_Q40_INST(qmv, NR, NSG, f32, float)                                                       \
    RX_T1_Q40_INST(qmv, NR, NSG, f16, half)                                                        \
    RX_T1_Q40_INST(qmv, NR, NSG, bf16, bfloat)

#define RX_T1_Q40_ACT_DT(NR, NSG)                                                                  \
    RX_T1_Q40_INST(act, NR, NSG, f32, float)                                                       \
    RX_T1_Q40_INST(act, NR, NSG, f16, half)                                                        \
    RX_T1_Q40_INST(act, NR, NSG, bf16, bfloat)

// the schedules `q40_schedule` (eval/fast_quant.rs) picks
RX_T1_Q40_QMV_DT(2, 2)
RX_T1_Q40_QMV_DT(2, 4)
RX_T1_Q40_QMV_DT(3, 2)
RX_T1_Q40_QMV_DT(4, 2)
RX_T1_Q40_QMV_DT(4, 1)
RX_T1_Q40_ACT_DT(2, 4)
RX_T1_Q40_ACT_DT(2, 2)
RX_T1_Q40_ACT_DT(1, 4)
