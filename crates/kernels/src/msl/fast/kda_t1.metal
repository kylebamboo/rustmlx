// Tier T1 fused Kimi Delta Attention (KDA) recurrence Metal kernels (`ExecMode::Fast`).
// Register-resident channel-wise diagonal decay alpha [B, T, Hv, Dk] with hardware `simd_sum`
// and 128-bit `float4` coalesced loads/stores when `dk % 4 == 0`.

struct T1KdaParams {
    uint b;
    uint t;
    uint hk;
    uint hv;
    uint dk;
    uint dv;
};

constant uint T1_KDA_COLS = 4;
constant uint T1_KDA_SIMD = 32;

// Vectorized float4 KDA recurrence for `dk % 4 == 0` (`NE4 = ceil(dk / 128)`).
template <uint NE4>
[[kernel]] void t1_kda_f32_vec4(device const float4*   q     [[buffer(0)]],
                                device const float4*   k     [[buffer(1)]],
                                device const float*    v     [[buffer(2)]],
                                device const float4*   alpha [[buffer(3)]],
                                device const float*    beta  [[buffer(4)]],
                                device const float4*   s_in  [[buffer(5)]],
                                device float*          out   [[buffer(6)]],
                                constant T1KdaParams&  P     [[buffer(7)]],
                                uint3 tg   [[threadgroup_position_in_grid]],
                                uint  sg   [[simdgroup_index_in_threadgroup]],
                                uint  lane [[thread_index_in_simdgroup]]) {
    const uint j = tg.x * T1_KDA_COLS + sg;
    if (j >= P.dv) return;
    const uint h = tg.y, b = tg.z;
    const uint kh = h / (P.hv / P.hk);
    const uint dk4 = P.dk >> 2;
    const ulong row4 = ((ulong(b) * P.hv + h) * P.dv + j) * dk4;
    device float4* s_out4 = (device float4*)out;
    device float* y = out + ulong(P.b) * P.hv * P.dv * P.dk;

    float4 s[NE4];
    _Pragma("unroll") for (uint e = 0; e < NE4; ++e) {
        const uint i4 = lane + T1_KDA_SIMD * e;
        s[e] = i4 < dk4 ? s_in[row4 + i4] : float4(0.0f);
    }
    for (uint t = 0; t < P.t; ++t) {
        const ulong qk4 = ((ulong(b) * P.t + t) * P.hk + kh) * dk4;
        const ulong g = (ulong(b) * P.t + t) * P.hv + h;
        const ulong a4_base = g * dk4;
        const float bt = beta[g];
        const float vj = v[g * P.dv + j];

        float4 kk[NE4], qq[NE4];
        float p = 0.0f;
        _Pragma("unroll") for (uint e = 0; e < NE4; ++e) {
            const uint i4 = lane + T1_KDA_SIMD * e;
            if (i4 < dk4) {
                kk[e] = k[qk4 + i4];
                qq[e] = q[qk4 + i4];
                s[e] = s[e] * alpha[a4_base + i4];
                p += dot(s[e], kk[e]);
            } else {
                kk[e] = float4(0.0f);
                qq[e] = float4(0.0f);
            }
        }
        const float kv = simd_sum(p);
        const float d = (vj - kv) * bt;
        const float4 dv4 = float4(d);
        float o = 0.0f;
        _Pragma("unroll") for (uint e = 0; e < NE4; ++e) {
            const uint i4 = lane + T1_KDA_SIMD * e;
            if (i4 < dk4) {
                s[e] = fma(kk[e], dv4, s[e]);
                o += dot(s[e], qq[e]);
            }
        }
        o = simd_sum(o);
        if (lane == 0) y[g * P.dv + j] = o;
    }
    _Pragma("unroll") for (uint e = 0; e < NE4; ++e) {
        const uint i4 = lane + T1_KDA_SIMD * e;
        if (i4 < dk4) s_out4[row4 + i4] = s[e];
    }
}

RX_INSTANTIATE("t1_kda_f32_vec4_e1", t1_kda_f32_vec4, 1)
RX_INSTANTIATE("t1_kda_f32_vec4_e2", t1_kda_f32_vec4, 2)

// Scalar fallback KDA recurrence for arbitrary `dk` not divisible by 4 (`NE = ceil(dk / 32)`).
template <uint NE>
[[kernel]] void t1_kda_f32_scalar(device const float*    q     [[buffer(0)]],
                                  device const float*    k     [[buffer(1)]],
                                  device const float*    v     [[buffer(2)]],
                                  device const float*    alpha [[buffer(3)]],
                                  device const float*    beta  [[buffer(4)]],
                                  device const float*    s_in  [[buffer(5)]],
                                  device float*          out   [[buffer(6)]],
                                  constant T1KdaParams&  P     [[buffer(7)]],
                                  uint3 tg   [[threadgroup_position_in_grid]],
                                  uint  sg   [[simdgroup_index_in_threadgroup]],
                                  uint  lane [[thread_index_in_simdgroup]]) {
    const uint j = tg.x * T1_KDA_COLS + sg;
    if (j >= P.dv) return;
    const uint h = tg.y, b = tg.z;
    const uint kh = h / (P.hv / P.hk);
    const ulong row = ((ulong(b) * P.hv + h) * P.dv + j) * P.dk;
    device float* y = out + ulong(P.b) * P.hv * P.dv * P.dk;

    float s[NE];
    _Pragma("unroll") for (uint e = 0; e < NE; ++e) {
        const uint i = lane + T1_KDA_SIMD * e;
        s[e] = i < P.dk ? s_in[row + i] : 0.0f;
    }
    for (uint t = 0; t < P.t; ++t) {
        const ulong qk = ((ulong(b) * P.t + t) * P.hk + kh) * P.dk;
        const ulong g = (ulong(b) * P.t + t) * P.hv + h;
        const ulong a_base = g * P.dk;
        const float bt = beta[g];
        const float vj = v[g * P.dv + j];

        float kk[NE], qq[NE];
        float p = 0.0f;
        _Pragma("unroll") for (uint e = 0; e < NE; ++e) {
            const uint i = lane + T1_KDA_SIMD * e;
            if (i < P.dk) {
                kk[e] = k[qk + i];
                qq[e] = q[qk + i];
                s[e] = s[e] * alpha[a_base + i];
                p = fma(s[e], kk[e], p);
            } else {
                kk[e] = 0.0f;
                qq[e] = 0.0f;
            }
        }
        const float kv = simd_sum(p);
        const float d = (vj - kv) * bt;
        float o = 0.0f;
        _Pragma("unroll") for (uint e = 0; e < NE; ++e) {
            const uint i = lane + T1_KDA_SIMD * e;
            if (i < P.dk) {
                s[e] = fma(kk[e], d, s[e]);
                o = fma(s[e], qq[e], o);
            }
        }
        o = simd_sum(o);
        if (lane == 0) y[g * P.dv + j] = o;
    }
    _Pragma("unroll") for (uint e = 0; e < NE; ++e) {
        const uint i = lane + T1_KDA_SIMD * e;
        if (i < P.dk) out[row + i] = s[e];
    }
}

RX_INSTANTIATE("t1_kda_f32_e1", t1_kda_f32_scalar, 1)
RX_INSTANTIATE("t1_kda_f32_e2", t1_kda_f32_scalar, 2)
RX_INSTANTIATE("t1_kda_f32_e3", t1_kda_f32_scalar, 3)
RX_INSTANTIATE("t1_kda_f32_e4", t1_kda_f32_scalar, 4)
RX_INSTANTIATE("t1_kda_f32_e5", t1_kda_f32_scalar, 5)
RX_INSTANTIATE("t1_kda_f32_e6", t1_kda_f32_scalar, 6)
RX_INSTANTIATE("t1_kda_f32_e7", t1_kda_f32_scalar, 7)
RX_INSTANTIATE("t1_kda_f32_e8", t1_kda_f32_scalar, 8)
