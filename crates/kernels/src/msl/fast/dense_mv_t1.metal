// Tier T1 decode matvec (`ExecMode::Fast`): `out[b, n] = sum_k A[b, k] * B[b, k, n]` for one activation row
// per batch entry (`M == 1`), f16 / bf16 / f32 operands, f32 accumulation, one rounding to the output type.
// The reduction over K is split across simdgroups and lanes (a fixed order, but not the T2 sequential
// chain), so results differ from the exact tier in the last bits only. Two layouts of B:
//   `nc`: B is N-contiguous (`b_cs == 1`, rows of N elements: the absorbed MLA `W_uk` / `W_uv`).
//   `kc`: B is K-contiguous (`b_rs == 1`, rows of K elements: a checkpoint `[N, K]` Linear weight); used for
//         narrow outputs (the MoE router), where the exact kernel has too few threadgroups to cover its tiles.

struct T1MvParams {
    uint n, k, batch, pad;
    long a_bs, a_off;
    long b_bs, b_rs, b_cs, b_off;
};

// 8 simdgroups x 32 lanes. A threadgroup owns 128 output columns of one batch entry; lane `l` of every
// simdgroup holds columns `4 l .. 4 l + 3` and simdgroup `s` accumulates the rows `k = s mod 8`.
template <typename T, typename OT>
[[kernel]] void t1_dense_mv_nc(
    device const T*        A [[buffer(0)]],
    device const T*        B [[buffer(1)]],
    device OT*             C [[buffer(2)]],
    constant T1MvParams&   P [[buffer(3)]],
    uint3                  tg    [[threadgroup_position_in_grid]],
    uint                   tid   [[thread_index_in_threadgroup]],
    uint                   sg_id [[simdgroup_index_in_threadgroup]],
    uint                   lane  [[thread_index_in_simdgroup]]
) {
    constexpr uint NSG = 8u;
    constexpr uint UNROLL = 4u;
    const uint batch = tg.y;
    if (batch >= P.batch) return; // uniform across the threadgroup
    const uint col0 = tg.x * 128u + lane * 4u;
    const bool active = col0 < P.n;
    device const T* a = A + P.a_off + long(batch) * P.a_bs;
    device const T* b = B + P.b_off + long(batch) * P.b_bs + col0;

    float4 acc = float4(0.0f);
    uint k = sg_id;
    for (; k + (UNROLL - 1u) * NSG < P.k; k += UNROLL * NSG) {
        float av[UNROLL];
        vec<T, 4> bv[UNROLL];
        _Pragma("unroll") for (uint u = 0u; u < UNROLL; ++u) {
            av[u] = float(a[k + u * NSG]);
            bv[u] = active ? *reinterpret_cast<device const vec<T, 4>*>(b + long(k + u * NSG) * P.b_rs)
                           : vec<T, 4>(0);
        }
        _Pragma("unroll") for (uint u = 0u; u < UNROLL; ++u) acc = fma(float4(av[u]), float4(bv[u]), acc);
    }
    for (; k < P.k; k += NSG) {
        const vec<T, 4> bv = active ? *reinterpret_cast<device const vec<T, 4>*>(b + long(k) * P.b_rs) : vec<T, 4>(0);
        acc = fma(float4(float(a[k])), float4(bv), acc);
    }

    threadgroup float4 red[NSG][32];
    red[sg_id][lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        float4 s = red[0][tid];
        _Pragma("unroll") for (uint i = 1u; i < NSG; ++i) s += red[i][tid];
        const uint c = tg.x * 128u + tid * 4u;
        if (c < P.n) {
            device OT* o = C + ulong(batch) * P.n + c;
            o[0] = OT(s.x);
            o[1] = OT(s.y);
            o[2] = OT(s.z);
            o[3] = OT(s.w);
        }
    }
}

// 4 simdgroups x 32 lanes. Simdgroup `s` of threadgroup `x` computes output column `4 x + s`: its lanes stride
// over K in steps of 8 elements (two vector loads of the row and of the activation) and a `simd_sum` merges them.
template <typename T, typename OT>
[[kernel]] void t1_dense_mv_kc(
    device const T*        A [[buffer(0)]],
    device const T*        B [[buffer(1)]],
    device OT*             C [[buffer(2)]],
    constant T1MvParams&   P [[buffer(3)]],
    uint3                  tg    [[threadgroup_position_in_grid]],
    uint                   sg_id [[simdgroup_index_in_threadgroup]],
    uint                   lane  [[thread_index_in_simdgroup]]
) {
    const uint batch = tg.y;
    const uint col = tg.x * 4u + sg_id;
    if (batch >= P.batch || col >= P.n) return;
    device const T* a = A + P.a_off + long(batch) * P.a_bs;
    device const T* b = B + P.b_off + long(batch) * P.b_bs + long(col) * P.b_cs;
    float s = 0.0f;
    for (uint k = lane * 8u; k < P.k; k += 256u) {
        const float4 x0 = float4(*reinterpret_cast<device const vec<T, 4>*>(a + k));
        const float4 x1 = float4(*reinterpret_cast<device const vec<T, 4>*>(a + k + 4u));
        const float4 w0 = float4(*reinterpret_cast<device const vec<T, 4>*>(b + k));
        const float4 w1 = float4(*reinterpret_cast<device const vec<T, 4>*>(b + k + 4u));
        s += dot(x0, w0) + dot(x1, w1);
    }
    s = simd_sum(s);
    if (lane == 0u) C[ulong(batch) * P.n + col] = OT(s);
}

RX_INSTANTIATE("t1_dense_mv_nc_f32",      t1_dense_mv_nc, float,  float)
RX_INSTANTIATE("t1_dense_mv_nc_f16",      t1_dense_mv_nc, half,   half)
RX_INSTANTIATE("t1_dense_mv_nc_f16_f32",  t1_dense_mv_nc, half,   float)
RX_INSTANTIATE("t1_dense_mv_nc_bf16",     t1_dense_mv_nc, bfloat, bfloat)
RX_INSTANTIATE("t1_dense_mv_nc_bf16_f32", t1_dense_mv_nc, bfloat, float)
RX_INSTANTIATE("t1_dense_mv_kc_f32",      t1_dense_mv_kc, float,  float)
RX_INSTANTIATE("t1_dense_mv_kc_f16",      t1_dense_mv_kc, half,   half)
RX_INSTANTIATE("t1_dense_mv_kc_f16_f32",  t1_dense_mv_kc, half,   float)
RX_INSTANTIATE("t1_dense_mv_kc_bf16",     t1_dense_mv_kc, bfloat, bfloat)
RX_INSTANTIATE("t1_dense_mv_kc_bf16_f32", t1_dense_mv_kc, bfloat, float)
