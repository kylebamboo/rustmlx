// Tier T1 Q5_K matvec for M == 1 decode (`ExecMode::Fast`, `K % 256 == 0`, contiguous activations)
// over the interleaved rows of `reference::gguf` (one u32 array per row: per 256-element super-block
// 44 words, the 4 header words `[d | dmin << 16, s0, s1, s2]`, the 8 words of fifth bits (word `j`: the
// 32 elements of sub-block `j`, element `i` at bit `i`), then the 32 quant words; the array is bound as
// both QS and META). Lane `l` owns the 32-element sub-block `l & 7` of super-block `l >> 3`; each
// element evaluates `fma(d * sc, q, -dmin * m)` before multiplying by `x` (avoiding massive-activation
// cancellation on zero weights).
// Not the exact tier: the f32 sums reassociate the 256-element chains of the T2 kernel.

// the fifth bits of 4 elements (bits 0, 2, 4, 6 of `b8`) as bit 4 of the 4 bytes of a word
static inline uint t1_q5k_hi_bytes(uint b8) {
    return ((b8 & 0x55u) * 0x00410410u) & 0x10101010u;
}

// the sub-block's 32 activations, regrouped so that each quant word's even and odd nibbles are float4s
template <typename T>
static inline void t1_q5k_load_x(device const vec<T, 4>* a4, uint sb, uint j, thread float4 (&xe)[4][2]) {
    device const vec<T, 4>* xp = a4 + (ulong(sb) * 64ul + ulong(j) * 8ul);
    _Pragma("unroll") for (uint w = 0; w < 4u; ++w) {
        const float4 xa = float4(xp[2u * w]), xb = float4(xp[2u * w + 1u]);
        xe[w][0] = float4(xa.x, xa.z, xb.x, xb.z);
        xe[w][1] = float4(xa.y, xa.w, xb.y, xb.w);
    }
}

static inline float t1_q5k_row_dot(device const uint* blk, uint j, const thread float4 (&xe)[4][2]) {
    const packed_uint4 q = *reinterpret_cast<device const packed_uint4*>(blk + 12u + j * 4u);
    const uint4 m = *reinterpret_cast<device const uint4*>(blk);
    const uint hq = blk[4u + j];
    const half2 dd = as_type<half2>(m.x);
    const uint sh = (j & 3u) << 3;
    uint sc, mn;
    if (j < 4u) {
        sc = (m.y >> sh) & 63u;
        mn = (m.z >> sh) & 63u;
    } else {
        sc = ((m.w >> sh) & 0x0fu) | (((m.y >> sh) & 0xc0u) >> 2);
        mn = (((m.w >> sh) & 0xf0u) >> 4) | (((m.z >> sh) & 0xc0u) >> 2);
    }
    const float d1 = float(dd.x) * float(sc);
    const float neg_m1 = -(float(dd.y) * float(mn));
    float acc = 0.0f;
    _Pragma("unroll") for (uint w = 0; w < 4u; ++w) {
        const uint word = q[w];
        const uint hb = hq >> (8u * w);
        const float4 qe = fma(float4(as_type<uchar4>((word & 0x0f0f0f0fu) | t1_q5k_hi_bytes(hb))), d1, neg_m1);
        const float4 qo = fma(float4(as_type<uchar4>(((word >> 4) & 0x0f0f0f0fu) | t1_q5k_hi_bytes(hb >> 1))), d1, neg_m1);
        acc += dot(xe[w][0], qe) + dot(xe[w][1], qo);
    }
    return acc;
}

template <typename T, uint NR, uint NSG>
[[kernel]] void t1_q5k_qmv(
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
    const uint nsb = p.k >> 8;
    const uint j = lane & 7u;
    device const vec<T, 4>* a4 = reinterpret_cast<device const vec<T, 4>*>(A + p.a_off + long(b) * p.a_bs);
    device const uint* rows[NR];
    _Pragma("unroll") for (uint r = 0; r < NR; ++r) {
        rows[r] = QS + ulong(min(n_base + r, p.n - 1u)) * (ulong(nsb) * 44ul);
    }
    float acc[NR];
    _Pragma("unroll") for (uint r = 0; r < NR; ++r) acc[r] = 0.0f;
    for (uint sb = lane >> 3; sb < nsb; sb += 4u) {
        float4 xe[4][2];
        t1_q5k_load_x<T>(a4, sb, j, xe);
        _Pragma("unroll") for (uint r = 0; r < NR; ++r) acc[r] += t1_q5k_row_dot(rows[r] + ulong(sb) * 44ul, j, xe);
    }
    _Pragma("unroll") for (uint r = 0; r < NR; ++r) {
        const float s = simd_sum(acc[r]);
        if (lane == 0u && n_base + r < p.n) C[ulong(b) * p.n + n_base + r] = t1_from_f32<T>(s);
    }
}

// Fused dense `[gate; up]` + SwiGLU (p.m == 0) | GeGLU (p.m != 0): rows `0..p.n` of the weight are
// the gate, rows `p.n..2 * p.n` the up projection; as `t1_gguf_qmv_act` with the Q5_K row schedule.
template <typename T, uint NR, uint NSG>
[[kernel]] void t1_q5k_act(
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
    const uint nsb = p.k >> 8;
    const uint j = lane & 7u;
    device const vec<T, 4>* a4 = reinterpret_cast<device const vec<T, 4>*>(A + p.a_off + long(b) * p.a_bs);
    device const uint* g_rows[NR];
    device const uint* u_rows[NR];
    _Pragma("unroll") for (uint r = 0; r < NR; ++r) {
        const ulong row = ulong(min(n_base + r, p.n - 1u));
        g_rows[r] = QS + row * (ulong(nsb) * 44ul);
        u_rows[r] = QS + (row + ulong(p.n)) * (ulong(nsb) * 44ul);
    }
    float acc_g[NR], acc_u[NR];
    _Pragma("unroll") for (uint r = 0; r < NR; ++r) { acc_g[r] = 0.0f; acc_u[r] = 0.0f; }
    for (uint sb = lane >> 3; sb < nsb; sb += 4u) {
        float4 xe[4][2];
        t1_q5k_load_x<T>(a4, sb, j, xe);
        _Pragma("unroll") for (uint r = 0; r < NR; ++r) {
            acc_g[r] += t1_q5k_row_dot(g_rows[r] + ulong(sb) * 44ul, j, xe);
            acc_u[r] += t1_q5k_row_dot(u_rows[r] + ulong(sb) * 44ul, j, xe);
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


#define RX_T1_Q5K_INST(KIND, NR, NSG, DTAG, DTYPE)                                                 \
    template [[host_name("t1_gguf_q5k_" #KIND "_nr" #NR "_sg" #NSG "_" #DTAG)]]                    \
    [[kernel]] void t1_q5k_##KIND<DTYPE, NR, NSG>(                                                 \
        device const DTYPE*, device const uint*, device const uint*, device DTYPE*,                \
        constant T1GgufParams&, uint3, uint, uint);

#define RX_T1_Q5K_QMV_DT(NR, NSG)                                                                  \
    RX_T1_Q5K_INST(qmv, NR, NSG, f32, float)                                                       \
    RX_T1_Q5K_INST(qmv, NR, NSG, f16, half)                                                        \
    RX_T1_Q5K_INST(qmv, NR, NSG, bf16, bfloat)

#define RX_T1_Q5K_ACT_DT(NR, NSG)                                                                  \
    RX_T1_Q5K_INST(act, NR, NSG, f32, float)                                                       \
    RX_T1_Q5K_INST(act, NR, NSG, f16, half)                                                        \
    RX_T1_Q5K_INST(act, NR, NSG, bf16, bfloat)

// the schedules `q5k_schedule` (eval/fast_quant.rs) picks
RX_T1_Q5K_QMV_DT(2, 2)
RX_T1_Q5K_ACT_DT(2, 2)
