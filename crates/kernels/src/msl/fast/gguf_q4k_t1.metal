// Tier T1 Q4_K matvec for M == 1 decode (`ExecMode::Fast`, `K % 256 == 0`, contiguous activations)
// over the interleaved rows of `reference::gguf` (one u32 array per row: per 256-element super-block
// the 4 header words `[d | dmin << 16, s0, s1, s2]`, then the 32 quant words, all the file's bytes; the
// array is bound as both QS and META).
//   - Lane `l` of a simdgroup owns half of one 64-element chunk (`c = (l & 7) >> 1`, `h = l & 1`) of
//     super-block `l >> 3`: one 16-byte quant load covers 16 low-nibble elements of sub-block `2c` and
//     16 high-nibble elements of sub-block `2c + 1`, and the 16-byte header (the same address in 8
//     lanes) holds both sub-blocks' scale / min pairs. The 8 lanes of a super-block read 144 contiguous
//     bytes with no cross-lane shuffle before the final `simd_sum`.
//   - Each element evaluates `fma(d * sc, q, -dmin * m)` before multiplying by `x` (nibbles go to floats
//     four at a time via `uchar4`): unlike the regrouped `d * sc * sum(q * x) - dmin * m * sum(x)`, a
//     massive activation over a zero-weight element cannot cancel.
//   - NR rows per simdgroup reuse the activation registers; NSG simdgroups per threadgroup.
// Not the exact tier: the f32 sums reassociate the 256-element chains of the T2 kernel.

// 16 consecutive elements = the low (sh = 0) or high (sh = 4) nibbles of `q`, scaled by (d1, neg_m1)
static inline float t1_q4k_half_dot(
    uint4 q, uint sh, float4 x0, float4 x1, float4 x2, float4 x3, float d1, float neg_m1
) {
    const float4 f0 = fma(float4(as_type<uchar4>((q.x >> sh) & 0x0f0f0f0fu)), d1, neg_m1);
    const float4 f1 = fma(float4(as_type<uchar4>((q.y >> sh) & 0x0f0f0f0fu)), d1, neg_m1);
    const float4 f2 = fma(float4(as_type<uchar4>((q.z >> sh) & 0x0f0f0f0fu)), d1, neg_m1);
    const float4 f3 = fma(float4(as_type<uchar4>((q.w >> sh) & 0x0f0f0f0fu)), d1, neg_m1);
    return (dot(x0, f0) + dot(x1, f1)) + (dot(x2, f2) + dot(x3, f3));
}

// one row's contribution of the lane's 16-byte chunk half (`c = j >> 1`, `h = j & 1`):
// x[0..4) are the 16 low-nibble activations (sub-block 2c), x[4..8) the 16 high-nibble ones (sub-block 2c + 1)
static inline float t1_q4k_row_dot(device const uint* blk, uint j, const thread float4 (&x)[8]) {
    const uint c = j >> 1;
    const uint h = j & 1u;
    const uint4 q = *reinterpret_cast<device const uint4*>(blk + 4u + c * 8u + h * 4u);
    const uint4 m = *reinterpret_cast<device const uint4*>(blk);
    const half2 dd = as_type<half2>(m.x);
    const uint sh = (c & 1u) << 4;
    uint sc0, mn0, sc1, mn1;
    if (c < 2u) {
        sc0 = (m.y >> sh) & 63u;
        mn0 = (m.z >> sh) & 63u;
        sc1 = (m.y >> (sh + 8u)) & 63u;
        mn1 = (m.z >> (sh + 8u)) & 63u;
    } else {
        const uint mw0 = m.w >> sh, my0 = m.y >> sh, mz0 = m.z >> sh;
        sc0 = (mw0 & 0x0fu) | ((my0 & 0xc0u) >> 2);
        mn0 = ((mw0 & 0xf0u) >> 4) | ((mz0 & 0xc0u) >> 2);
        sc1 = ((mw0 >> 8) & 0x0fu) | (((my0 >> 8) & 0xc0u) >> 2);
        mn1 = (((mw0 >> 8) & 0xf0u) >> 4) | (((mz0 >> 8) & 0xc0u) >> 2);
    }
    const float d = float(dd.x), dmin = float(dd.y);
    return t1_q4k_half_dot(q, 0u, x[0], x[1], x[2], x[3], d * float(sc0), -(dmin * float(mn0)))
         + t1_q4k_half_dot(q, 4u, x[4], x[5], x[6], x[7], d * float(sc1), -(dmin * float(mn1)));
}

// the lane's 32 activations (16 low-nibble + 16 high-nibble elements of chunk c = j >> 1, half h = j & 1)
template <typename T>
static inline void t1_q4k_load_x(device const vec<T, 4>* a4, uint sb, uint j, thread float4 (&x)[8]) {
    device const vec<T, 4>* xp = a4 + (ulong(sb) * 64ul + ulong(j >> 1) * 16ul + ulong(j & 1u) * 4ul);
    _Pragma("unroll") for (uint i = 0; i < 4u; ++i) {
        x[i] = float4(xp[i]);
        x[4u + i] = float4(xp[8u + i]);
    }
}

template <typename T, uint NR, uint NSG>
[[kernel]] void t1_q4k_qmv(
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
        rows[r] = QS + ulong(min(n_base + r, p.n - 1u)) * (ulong(nsb) * 36ul);
    }
    float acc[NR];
    _Pragma("unroll") for (uint r = 0; r < NR; ++r) acc[r] = 0.0f;
    for (uint sb = lane >> 3; sb < nsb; sb += 4u) {
        float4 x[8];
        t1_q4k_load_x<T>(a4, sb, j, x);
        _Pragma("unroll") for (uint r = 0; r < NR; ++r) acc[r] += t1_q4k_row_dot(rows[r] + ulong(sb) * 36ul, j, x);
    }
    _Pragma("unroll") for (uint r = 0; r < NR; ++r) {
        const float s = simd_sum(acc[r]);
        if (lane == 0u && n_base + r < p.n) C[ulong(b) * p.n + n_base + r] = t1_from_f32<T>(s);
    }
}

// Fused dense `[gate; up]` + SwiGLU (p.m == 0) | GeGLU (p.m != 0): rows `0..p.n` of the weight are
// the gate, rows `p.n..2 * p.n` the up projection; as `t1_gguf_qmv_act` with the Q4_K row schedule.
template <typename T, uint NR, uint NSG>
[[kernel]] void t1_q4k_act(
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
        g_rows[r] = QS + row * (ulong(nsb) * 36ul);
        u_rows[r] = QS + (row + ulong(p.n)) * (ulong(nsb) * 36ul);
    }
    float acc_g[NR], acc_u[NR];
    _Pragma("unroll") for (uint r = 0; r < NR; ++r) { acc_g[r] = 0.0f; acc_u[r] = 0.0f; }
    for (uint sb = lane >> 3; sb < nsb; sb += 4u) {
        float4 x[8];
        t1_q4k_load_x<T>(a4, sb, j, x);
        _Pragma("unroll") for (uint r = 0; r < NR; ++r) {
            acc_g[r] += t1_q4k_row_dot(g_rows[r] + ulong(sb) * 36ul, j, x);
            acc_u[r] += t1_q4k_row_dot(u_rows[r] + ulong(sb) * 36ul, j, x);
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


#define RX_T1_Q4K_INST(KIND, NR, NSG, DTAG, DTYPE)                                                 \
    template [[host_name("t1_gguf_q4k_" #KIND "_nr" #NR "_sg" #NSG "_" #DTAG)]]                    \
    [[kernel]] void t1_q4k_##KIND<DTYPE, NR, NSG>(                                                 \
        device const DTYPE*, device const uint*, device const uint*, device DTYPE*,                \
        constant T1GgufParams&, uint3, uint, uint);

#define RX_T1_Q4K_QMV_DT(NR, NSG)                                                                  \
    RX_T1_Q4K_INST(qmv, NR, NSG, f32, float)                                                       \
    RX_T1_Q4K_INST(qmv, NR, NSG, f16, half)                                                        \
    RX_T1_Q4K_INST(qmv, NR, NSG, bf16, bfloat)

#define RX_T1_Q4K_ACT_DT(NR, NSG)                                                                  \
    RX_T1_Q4K_INST(act, NR, NSG, f32, float)                                                       \
    RX_T1_Q4K_INST(act, NR, NSG, f16, half)                                                        \
    RX_T1_Q4K_INST(act, NR, NSG, bf16, bfloat)

// the schedules `q4k_schedule` (eval/fast_quant.rs) picks
RX_T1_Q4K_QMV_DT(2, 2)
RX_T1_Q4K_QMV_DT(3, 4)
RX_T1_Q4K_QMV_DT(6, 1)
RX_T1_Q4K_QMV_DT(6, 2)
RX_T1_Q4K_ACT_DT(2, 2)
