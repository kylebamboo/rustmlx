// Tier T1 Q4_K matvec for M == 1 decode (`ExecMode::Fast`, `K % 256 == 0`, contiguous activations)
// over the interleaved rows of `reference::gguf` (one u32 array per row: per 256-element super-block
// the 4 header words `[d | dmin << 16, s0, s1, s2]`, then the 32 quant words, all the file's bytes; the
// array is bound as both QS and META).
//   - Lane `l` of a simdgroup finishes one 32-element sub-block (`l & 7`) of super-block `l >> 3`: per
//     row one 16-byte quant load (see the lane pair below) and the 16-byte header (the same address in 8
//     lanes) cover its scale / min pair, and the 8 lanes of a super-block read 144 contiguous bytes.
//   - Per sub-block a row computes `d * sc * sum(q * x) - dmin * m * sum(x)`: nibbles go to floats as
//     bytes (`w & 0x0f0f0f0f`, `(w >> 4) & 0x0f0f0f0f`), no per-element scale or bias, and `sum(x)` is
//     shared by every row of the simdgroup.
//   - NR rows per simdgroup reuse the activation registers; NSG simdgroups per threadgroup.
// Not the exact tier: the f32 sums regroup the per-element `fma(d * sc, q, -dmin * m)` of the T2 kernel.
// The grouping is the one the kernels had before the quants were stored in the file's byte order (their results are
// bit for bit unchanged: tests/q4k_fast_golden.rs).

// The quants are the file's bytes: 64-element chunk c is 32 bytes holding elements 64c..64c+31 as their low
// nibbles and 64c+32..64c+63 as their high ones. Lane `j` (0..7) of a super-block loads bytes 16h..16h+15 of
// chunk c = j / 2, h = j % 2: ONE 16-byte quant load covers 16 elements of sub-block 2c (low nibbles) and 16 of
// sub-block 2c + 1 (high nibbles). The sub-block's sum is a chain over its four 8-element partial dots P0..P3;
// the lane pair exchanges one float2 per row (and one float4 of x sums per super-block) so lane h finishes
// sub-block 2c + h = j with the same chain, grouping and scale arithmetic as a lane loading all 32 bytes.

// 8 consecutive elements = the nibbles of two file words wa, wb (shift `sh`), x of those elements in xa, xb
static inline float t1_q4k_pair_dot(uint wa, uint wb, uint sh, float4 xa, float4 xb) {
    const float4 fa = float4(as_type<uchar4>((wa >> sh) & 0x0f0f0f0fu));
    const float4 fb = float4(as_type<uchar4>((wb >> sh) & 0x0f0f0f0fu));
    return dot(float4(xa.x, xa.z, xb.x, xb.z), float4(fa.x, fa.z, fb.x, fb.z))
         + dot(float4(xa.y, xa.w, xb.y, xb.w), float4(fa.y, fa.w, fb.y, fb.w));
}

// one row's contribution of the lane's sub-block `j`: `d * sc * dot(q, x) - dmin * m * sum(x)`; x[0..4) are
// the lane's 16 low-nibble activations (elements 64c + 16h..), x[4..8) its 16 high-nibble ones (32 later)
static inline float t1_q4k_row_dot(device const uint* blk, uint j, const thread float4 (&x)[8], float sumx) {
    const uint h = j & 1u;
    const uint4 q = *reinterpret_cast<device const uint4*>(blk + 4u + (j >> 1) * 8u + h * 4u);
    const uint4 m = *reinterpret_cast<device const uint4*>(blk);
    const float a_lo = t1_q4k_pair_dot(q.x, q.y, 0u, x[0], x[1]), b_lo = t1_q4k_pair_dot(q.z, q.w, 0u, x[2], x[3]);
    const float a_hi = t1_q4k_pair_dot(q.x, q.y, 4u, x[4], x[5]), b_hi = t1_q4k_pair_dot(q.z, q.w, 4u, x[6], x[7]);
    const float2 recv = simd_shuffle_xor(h == 0u ? float2(a_hi, b_hi) : float2(a_lo, b_lo), ushort(1));
    const float2 own = h == 0u ? float2(a_lo, b_lo) : float2(a_hi, b_hi);
    const float2 p01 = h == 0u ? own : recv, p23 = h == 0u ? recv : own;
    float dq = 0.0f;
    dq += p01.x;
    dq += p01.y;
    dq += p23.x;
    dq += p23.y;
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
    return float(dd.x) * float(sc) * dq - float(dd.y) * float(mn) * sumx;
}

// the lane's activations (see `t1_q4k_row_dot`) and the sum over its sub-block `j`'s 32 elements
template <typename T>
static inline void t1_q4k_load_x(device const vec<T, 4>* a4, uint sb, uint j, thread float4 (&x)[8], thread float& sumx) {
    device const vec<T, 4>* xp = a4 + (ulong(sb) * 64ul + ulong(j >> 1) * 16ul + ulong(j & 1u) * 4ul);
    _Pragma("unroll") for (uint i = 0; i < 4u; ++i) {
        x[i] = float4(xp[i]);
        x[4u + i] = float4(xp[8u + i]);
    }
    const bool h = (j & 1u) != 0u;
    const float4 h_lo = (x[0] + x[1]) + (x[2] + x[3]), h_hi = (x[4] + x[5]) + (x[6] + x[7]);
    const float4 recv = simd_shuffle_xor(h ? h_lo : h_hi, ushort(1));
    const float4 xs4 = h ? recv + h_hi : h_lo + recv;
    sumx = (xs4.x + xs4.y) + (xs4.z + xs4.w);
}

// The same sub-block value with one lane loading all 32 bytes of its sub-block's chunk (two 16-byte loads, no
// exchange): the fused gate/up kernel, whose four rows per super-block make the lane-pair exchange cost more
// than the second load. x[0..8) are the sub-block's 32 consecutive activations.
static inline float t1_q4k_row_dot_whole(device const uint* blk, uint j, const thread float4 (&x)[8], float sumx) {
    const device uint4* qp = reinterpret_cast<device const uint4*>(blk + 4u + (j >> 1) * 8u);
    const uint4 qa = qp[0], qb = qp[1];
    const uint4 m = *reinterpret_cast<device const uint4*>(blk);
    const uint qsh = (j & 1u) << 2;
    float dq = 0.0f;
    dq += t1_q4k_pair_dot(qa.x, qa.y, qsh, x[0], x[1]);
    dq += t1_q4k_pair_dot(qa.z, qa.w, qsh, x[2], x[3]);
    dq += t1_q4k_pair_dot(qb.x, qb.y, qsh, x[4], x[5]);
    dq += t1_q4k_pair_dot(qb.z, qb.w, qsh, x[6], x[7]);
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
    return float(dd.x) * float(sc) * dq - float(dd.y) * float(mn) * sumx;
}

template <typename T>
static inline void t1_q4k_load_x_whole(device const vec<T, 4>* a4, uint sb, uint j, thread float4 (&x)[8], thread float& sumx) {
    device const vec<T, 4>* xp = a4 + (ulong(sb) * 64ul + ulong(j) * 8ul);
    _Pragma("unroll") for (uint i = 0; i < 8u; ++i) x[i] = float4(xp[i]);
    const float4 xs4 = (x[0] + x[1]) + (x[2] + x[3]) + ((x[4] + x[5]) + (x[6] + x[7]));
    sumx = (xs4.x + xs4.y) + (xs4.z + xs4.w);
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
        float sumx;
        t1_q4k_load_x<T>(a4, sb, j, x, sumx);
        _Pragma("unroll") for (uint r = 0; r < NR; ++r) acc[r] += t1_q4k_row_dot(rows[r] + ulong(sb) * 36ul, j, x, sumx);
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
        float sumx;
        t1_q4k_load_x_whole<T>(a4, sb, j, x, sumx);
        _Pragma("unroll") for (uint r = 0; r < NR; ++r) {
            acc_g[r] += t1_q4k_row_dot_whole(g_rows[r] + ulong(sb) * 36ul, j, x, sumx);
            acc_u[r] += t1_q4k_row_dot_whole(u_rows[r] + ulong(sb) * 36ul, j, x, sumx);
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
