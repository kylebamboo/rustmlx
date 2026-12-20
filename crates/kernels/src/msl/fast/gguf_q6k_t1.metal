// Tier T1 Q6_K matvec for M == 1 decode (`ExecMode::Fast`, `K % 256 == 0`, contiguous activations)
// over the interleaved rows of `reference::gguf` (one u32 array per row: per 256-element super-block
// 53 words, the 21 header words `[d, 4 scale words, 16 words of high 2-bit pairs]`, then the 32 quant
// words; the array is bound as both QS and META).
//   - Lane `l` of a simdgroup owns one 32-element unit (`l & 7`) of super-block `l >> 3`: per row one
//     16-byte quant load, one 8-byte high-bit load, the scale word and `d`; the 8 lanes of a
//     super-block read 212 contiguous bytes (4-byte aligned only: packed loads).
//   - Per 16-element group a row computes `d * sc * (sum(q * x) - 32 * sum(x))`; the 6-bit q of four
//     elements is assembled in the bytes of one word (`(w & 0x0f0f0f0f) | hi << 4`) and converted at once.
//   - NR rows per simdgroup reuse the activation registers; NSG simdgroups per threadgroup.
// Not the exact tier: the f32 sums regroup the per-element `d * sc * (q - 32)` of the T2 kernel.

// the 4 bytes of `nb` hold, per element pair (2b, 2b + 1) of a quant word, the high bit pairs of the
// even element in bits 0..1 and of the odd element in bits 2..3
static inline uint t1_q6k_hi_nibbles(uint pairs16) {
    uint t = (pairs16 | (pairs16 << 8)) & 0x00ff00ffu;
    return (t | (t << 4)) & 0x0f0f0f0fu;
}

// sum(q * x) over one 16-element group: words `wa`, `wb` (8 elements each), `hp` the 16 high pairs
static inline float t1_q6k_group_dot(uint wa, uint wb, uint hp, const thread float4 (&xv)[4]) {
    const uint na = t1_q6k_hi_nibbles(hp & 0xffffu), nb = t1_q6k_hi_nibbles(hp >> 16);
    const float4 qa0 = float4(as_type<uchar4>((wa & 0x0f0f0f0fu) | ((na & 0x03030303u) << 4)));
    const float4 qa1 = float4(as_type<uchar4>(((wa >> 4) & 0x0f0f0f0fu) | ((na & 0x0c0c0c0cu) << 2)));
    const float4 qb0 = float4(as_type<uchar4>((wb & 0x0f0f0f0fu) | ((nb & 0x03030303u) << 4)));
    const float4 qb1 = float4(as_type<uchar4>(((wb >> 4) & 0x0f0f0f0fu) | ((nb & 0x0c0c0c0cu) << 2)));
    return (dot(xv[0], qa0) + dot(xv[1], qa1)) + (dot(xv[2], qb0) + dot(xv[3], qb1));
}

// one row's contribution of the lane's 32-element unit
static inline float t1_q6k_row_dot(device const uint* blk, uint j, const thread float4 (&xe)[2][4], const thread float (&sx)[2]) {
    const packed_uint4 q = *reinterpret_cast<device const packed_uint4*>(blk + 21u + j * 4u);
    const packed_uint2 h = *reinterpret_cast<device const packed_uint2*>(blk + 5u + j * 2u);
    const uint scw = blk[1u + (j >> 1)] >> ((j & 1u) << 4);
    const float s0 = float(as_type<char>(uchar(scw & 0xffu)));
    const float s1 = float(as_type<char>(uchar((scw >> 8) & 0xffu)));
    const float v0 = fma(-32.0f, sx[0], t1_q6k_group_dot(q[0], q[1], h[0], xe[0]));
    const float v1 = fma(-32.0f, sx[1], t1_q6k_group_dot(q[2], q[3], h[1], xe[1]));
    return float(as_type<half2>(blk[0]).x) * fma(s0, v0, s1 * v1);
}

// the lane's 32 activations, regrouped so that a quant word's even (low nibble) and odd (high nibble)
// elements are float4s, and the sum of each 16-element group
template <typename T>
static inline void t1_q6k_load_x(device const vec<T, 4>* a4, uint sb, uint j, thread float4 (&xe)[2][4], thread float (&sx)[2]) {
    device const vec<T, 4>* xp = a4 + (ulong(sb) * 64ul + ulong(j) * 8ul);
    _Pragma("unroll") for (uint g = 0; g < 2u; ++g) {
        float4 x[4];
        _Pragma("unroll") for (uint i = 0; i < 4u; ++i) x[i] = float4(xp[g * 4u + i]);
        _Pragma("unroll") for (uint w = 0; w < 2u; ++w) {
            xe[g][2u * w] = float4(x[2u * w].x, x[2u * w].z, x[2u * w + 1u].x, x[2u * w + 1u].z);
            xe[g][2u * w + 1u] = float4(x[2u * w].y, x[2u * w].w, x[2u * w + 1u].y, x[2u * w + 1u].w);
        }
        const float4 t = (x[0] + x[1]) + (x[2] + x[3]);
        sx[g] = (t.x + t.y) + (t.z + t.w);
    }
}

template <typename T, uint NR, uint NSG>
[[kernel]] void t1_q6k_qmv(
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
        rows[r] = QS + ulong(min(n_base + r, p.n - 1u)) * (ulong(nsb) * 53ul);
    }
    float acc[NR];
    _Pragma("unroll") for (uint r = 0; r < NR; ++r) acc[r] = 0.0f;
    for (uint sb = lane >> 3; sb < nsb; sb += 4u) {
        float4 xe[2][4];
        float sx[2];
        t1_q6k_load_x<T>(a4, sb, j, xe, sx);
        _Pragma("unroll") for (uint r = 0; r < NR; ++r) acc[r] += t1_q6k_row_dot(rows[r] + ulong(sb) * 53ul, j, xe, sx);
    }
    _Pragma("unroll") for (uint r = 0; r < NR; ++r) {
        const float s = simd_sum(acc[r]);
        if (lane == 0u && n_base + r < p.n) C[ulong(b) * p.n + n_base + r] = t1_from_f32<T>(s);
    }
}

// Fused dense `[gate; up]` + SwiGLU (p.m == 0) | GeGLU (p.m != 0): rows `0..p.n` of the weight are
// the gate, rows `p.n..2 * p.n` the up projection; as `t1_gguf_qmv_act` with the Q6_K row schedule.
template <typename T, uint NR, uint NSG>
[[kernel]] void t1_q6k_act(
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
        g_rows[r] = QS + row * (ulong(nsb) * 53ul);
        u_rows[r] = QS + (row + ulong(p.n)) * (ulong(nsb) * 53ul);
    }
    float acc_g[NR], acc_u[NR];
    _Pragma("unroll") for (uint r = 0; r < NR; ++r) { acc_g[r] = 0.0f; acc_u[r] = 0.0f; }
    for (uint sb = lane >> 3; sb < nsb; sb += 4u) {
        float4 xe[2][4];
        float sx[2];
        t1_q6k_load_x<T>(a4, sb, j, xe, sx);
        _Pragma("unroll") for (uint r = 0; r < NR; ++r) {
            acc_g[r] += t1_q6k_row_dot(g_rows[r] + ulong(sb) * 53ul, j, xe, sx);
            acc_u[r] += t1_q6k_row_dot(u_rows[r] + ulong(sb) * 53ul, j, xe, sx);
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

#define RX_T1_Q6K_INST(KIND, NR, NSG, DTAG, DTYPE)                                                 \
    template [[host_name("t1_gguf_q6k_" #KIND "_nr" #NR "_sg" #NSG "_" #DTAG)]]                    \
    [[kernel]] void t1_q6k_##KIND<DTYPE, NR, NSG>(                                                 \
        device const DTYPE*, device const uint*, device const uint*, device DTYPE*,                \
        constant T1GgufParams&, uint3, uint, uint);

#define RX_T1_Q6K_QMV_DT(NR, NSG)                                                                  \
    RX_T1_Q6K_INST(qmv, NR, NSG, f32, float)                                                       \
    RX_T1_Q6K_INST(qmv, NR, NSG, f16, half)                                                        \
    RX_T1_Q6K_INST(qmv, NR, NSG, bf16, bfloat)

#define RX_T1_Q6K_ACT_DT(NR, NSG)                                                                  \
    RX_T1_Q6K_INST(act, NR, NSG, f32, float)                                                       \
    RX_T1_Q6K_INST(act, NR, NSG, f16, half)                                                        \
    RX_T1_Q6K_INST(act, NR, NSG, bf16, bfloat)

// the schedules `q6k_schedule` (eval/fast_quant.rs) picks
RX_T1_Q6K_QMV_DT(2, 2)
RX_T1_Q6K_ACT_DT(2, 4)
