// Tier T1 fused Manifold-Constrained Hyper-Connections (mHC) Metal kernels (`ExecMode::Fast`).
// Fuses 4-stream (or general n <= 16 stream) pre-mix and 20-iter Sinkhorn-Knopp Birkhoff-polytope
// projection + post-sublayer doubly-stochastic stream mixing into 1 dispatch each.

struct T1MhcParams {
    uint bt;
    uint n;
    uint c;
    uint iters;
};

constant uint T1_MHC_TG = 256;
constant uint T1_MHC_MAX_N = 16;

// Pre-sublayer stream aggregation: out[tok, c] = sum_{s=0..n-1} h_pre[tok, s] * x[tok, s, c].
template <typename T>
[[kernel]] void t1_mhc_pre_mix(device const T*          x_streams [[buffer(0)]],
                               device const float*      h_pre     [[buffer(1)]],
                               device T*                out       [[buffer(2)]],
                               constant T1MhcParams&    P         [[buffer(3)]],
                               uint2 tg  [[threadgroup_position_in_grid]],
                               uint  tid [[thread_index_in_threadgroup]]) {
    const uint tok = tg.y;
    if (tok >= P.bt) return;
    threadgroup float sh_hp[T1_MHC_MAX_N];
    if (tid < P.n) {
        sh_hp[tid] = h_pre[ulong(tok) * P.n + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup); // publish h_pre weights for this token

    const uint col = tg.x * T1_MHC_TG + tid;
    if (col >= P.c) return;
    const ulong x_base = ulong(tok) * P.n * P.c + col;
    float acc = 0.0f;
    for (uint s = 0; s < P.n; ++s) {
        acc = fma(sh_hp[s], t1_to_f32(x_streams[x_base + ulong(s) * P.c]), acc);
    }
    out[ulong(tok) * P.c + col] = t1_from_f32<T>(acc);
}

RX_INSTANTIATE("t1_mhc_pre_mix_f32",  t1_mhc_pre_mix, float)
RX_INSTANTIATE("t1_mhc_pre_mix_f16",  t1_mhc_pre_mix, half)
RX_INSTANTIATE("t1_mhc_pre_mix_bf16", t1_mhc_pre_mix, bfloat)

// Fused Sinkhorn-Knopp (default 20 iters) + post-sublayer doubly-stochastic stream update:
//   H_res = sinkhorn_knopp(h_res_logits, iters)
//   out[tok, s, c] = sum_k H_res[s, k] * x[tok, k, c] + h_post[tok, s] * sub_out[tok, c]
template <typename T>
[[kernel]] void t1_mhc_sinkhorn_post(device const T*          x_streams    [[buffer(0)]],
                                     device const T*          sub_out      [[buffer(1)]],
                                     device const float*      h_res_logits [[buffer(2)]],
                                     device const float*      h_post       [[buffer(3)]],
                                     device T*                out          [[buffer(4)]],
                                     constant T1MhcParams&    P            [[buffer(5)]],
                                     uint2 tg  [[threadgroup_position_in_grid]],
                                     uint  tid [[thread_index_in_threadgroup]]) {
    const uint tok = tg.y;
    if (tok >= P.bt) return;
    const uint n = P.n;
    const uint nn = n * n;

    threadgroup float sh_hres[T1_MHC_MAX_N * T1_MHC_MAX_N];
    threadgroup float sh_hpost[T1_MHC_MAX_N];

    if (tid == 0) {
        const ulong lbase = ulong(tok) * nn;
        float mx = h_res_logits[lbase];
        for (uint idx = 1; idx < nn; ++idx) {
            mx = max(mx, h_res_logits[lbase + idx]);
        }
        for (uint idx = 0; idx < nn; ++idx) {
            sh_hres[idx] = fast::exp(h_res_logits[lbase + idx] - mx);
        }
        for (uint it = 0; it < P.iters; ++it) {
            for (uint r = 0; r < n; ++r) {
                float rsum = 1e-20f;
                const uint row = r * n;
                for (uint k = 0; k < n; ++k) rsum += sh_hres[row + k];
                const float inv = 1.0f / rsum;
                for (uint k = 0; k < n; ++k) sh_hres[row + k] *= inv;
            }
            for (uint k = 0; k < n; ++k) {
                float csum = 1e-20f;
                for (uint r = 0; r < n; ++r) csum += sh_hres[r * n + k];
                const float inv = 1.0f / csum;
                for (uint r = 0; r < n; ++r) sh_hres[r * n + k] *= inv;
            }
        }
    }
    if (tid < n) {
        sh_hpost[tid] = h_post[ulong(tok) * n + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup); // publish Sinkhorn H_res and h_post

    const uint col = tg.x * T1_MHC_TG + tid;
    if (col >= P.c) return;
    const ulong x_base = ulong(tok) * n * P.c + col;
    const float sv = t1_to_f32(sub_out[ulong(tok) * P.c + col]);

    float xv[T1_MHC_MAX_N];
    for (uint k = 0; k < n; ++k) {
        xv[k] = t1_to_f32(x_streams[x_base + ulong(k) * P.c]);
    }
    for (uint s = 0; s < n; ++s) {
        float acc = sh_hpost[s] * sv;
        const uint row = s * n;
        for (uint k = 0; k < n; ++k) {
            acc = fma(sh_hres[row + k], xv[k], acc);
        }
        out[x_base + ulong(s) * P.c] = t1_from_f32<T>(acc);
    }
}

RX_INSTANTIATE("t1_mhc_sinkhorn_post_f32",  t1_mhc_sinkhorn_post, float)
RX_INSTANTIATE("t1_mhc_sinkhorn_post_f16",  t1_mhc_sinkhorn_post, half)
RX_INSTANTIATE("t1_mhc_sinkhorn_post_bf16", t1_mhc_sinkhorn_post, bfloat)
